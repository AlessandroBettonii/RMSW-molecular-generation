"""Training and checkpoint utilities for the coordinate-only QM9 baseline.

The trainer deliberately reads only ``coords``, ``atom_mask``, ``pair_mask``
and ``atom_counts`` from a batch.  The current shared EGNN API also requires
atom/bond feature tensors; this baseline supplies zero tensors for those
arguments.  They carry no ground-truth atom, charge, or bond information.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import os
from pathlib import Path
import random
from typing import Any, Iterable, Iterator, Mapping

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW, Optimizer
from torch.optim.lr_scheduler import LambdaLR

try:
    from ..flows.coordinate_flow import CoordinateFlow, CoordinatePathConfig
    from ..models.molecular_generator import ModelState
    from .losses import coordinate_velocity_loss
except ImportError:  # Support the project's historical top-level import layout.
    from flows.coordinate_flow import CoordinateFlow, CoordinatePathConfig
    from models.molecular_generator import ModelState
    from training.losses import coordinate_velocity_loss


DEFAULT_BUCKET_SIZES = (8, 16, 24, 29)
CHECKPOINT_FORMAT_VERSION = 1



# --------------------------------------------
# Data Classes
# --------------------------------------------

@dataclass(frozen=True)
class TrainingConfig:
    """Serializable settings for the first coordinate-flow training run.

    Exactly one of ``epochs`` and ``max_optimizer_steps`` controls the run.
    The starter values mirror the project's reproducibility plan; they are not
    tuned hyperparameters.
    """

    epochs: int | None = 100
    max_optimizer_steps: int | None = None
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    warmup_fraction: float = 0.05
    min_learning_rate: float = 1e-6
    gradient_accumulation_steps: int = 1
    gradient_clip_norm: float | None = 1.0
    batch_size: int = 128
    bucket_sizes: tuple[int, ...] = DEFAULT_BUCKET_SIZES
    drop_last: bool = False
    num_workers: int = 0
    sigma_coord: float = 1.0
    seed: int = 0
    data_order_seed: int | None = None
    coordinate_augmentation_seed: int | None = None
    coordinate_seed: int | None = None
    validation_seed: int | None = None

    def __post_init__(self) -> None:
        if (self.epochs is None) == (self.max_optimizer_steps is None):
            raise ValueError("set exactly one of epochs or max_optimizer_steps")
        if self.epochs is not None and (
            not isinstance(self.epochs, int) or isinstance(self.epochs, bool) or self.epochs < 1
        ):
            raise ValueError("epochs must be a positive integer")
        if self.max_optimizer_steps is not None and (
            not isinstance(self.max_optimizer_steps, int)
            or isinstance(self.max_optimizer_steps, bool)
            or self.max_optimizer_steps < 1
        ):
            raise ValueError("max_optimizer_steps must be a positive integer")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and non-negative")
        if not math.isfinite(self.warmup_fraction) or not 0 <= self.warmup_fraction < 1:
            raise ValueError("warmup_fraction must be in [0, 1)")
        if not math.isfinite(self.min_learning_rate) or not 0 < self.min_learning_rate <= self.learning_rate:
            raise ValueError("min_learning_rate must be positive and no greater than learning_rate")
        if (
            not isinstance(self.gradient_accumulation_steps, int)
            or isinstance(self.gradient_accumulation_steps, bool)
            or self.gradient_accumulation_steps < 1
        ):
            raise ValueError("gradient_accumulation_steps must be positive")
        if self.gradient_clip_norm is not None and (
            not math.isfinite(self.gradient_clip_norm) or self.gradient_clip_norm <= 0
        ):
            raise ValueError("gradient_clip_norm must be finite and positive, or None")
        if not isinstance(self.batch_size, int) or isinstance(self.batch_size, bool) or self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        if not isinstance(self.num_workers, int) or isinstance(self.num_workers, bool) or self.num_workers < 0:
            raise ValueError("num_workers must be non-negative")
        if not self.bucket_sizes or any(
            not isinstance(size, int) or isinstance(size, bool) or size < 1 for size in self.bucket_sizes
        ):
            raise ValueError("bucket_sizes must contain positive atom-count limits")
        if any(left >= right for left, right in zip(self.bucket_sizes, self.bucket_sizes[1:])):
            raise ValueError("bucket_sizes must be strictly increasing")
        if not math.isfinite(self.sigma_coord) or self.sigma_coord <= 0:
            raise ValueError("sigma_coord must be finite and positive")
        seeds = (
            self.seed,
            self.data_order_seed,
            self.coordinate_augmentation_seed,
            self.coordinate_seed,
            self.validation_seed,
        )
        if any(seed is not None and (not isinstance(seed, int) or isinstance(seed, bool) or seed < 0) for seed in seeds):
            raise ValueError("seeds must be non-negative integers")

    @property
    def resolved_data_order_seed(self) -> int:
        return self.data_order_seed if self.data_order_seed is not None else self.seed + 211

    @property
    def resolved_coordinate_augmentation_seed(self) -> int:
        return self.coordinate_augmentation_seed if self.coordinate_augmentation_seed is not None else self.seed + 307

    @property
    def resolved_coordinate_seed(self) -> int:
        return self.coordinate_seed if self.coordinate_seed is not None else self.seed + 101

    @property
    def resolved_validation_seed(self) -> int:
        """A validation RNG seed independent from the training path RNG."""
        return self.validation_seed if self.validation_seed is not None else self.seed + 1_000_003

    def to_dict(self) -> dict[str, Any]:
        """Return a plain, checkpoint-friendly configuration mapping."""
        result = asdict(self)
        result["data_order_seed"] = self.resolved_data_order_seed
        result["coordinate_augmentation_seed"] = self.resolved_coordinate_augmentation_seed
        result["coordinate_seed"] = self.resolved_coordinate_seed
        result["validation_seed"] = self.resolved_validation_seed
        return result


# --------------------------------------------
# Utility functions
# --------------------------------------------

def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch for parameter initialization and dropout."""
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def coordinate_only_model_state(
    model: nn.Module,
    coords: torch.Tensor,
    atom_mask: torch.Tensor,
    atom_counts: torch.Tensor,
    pair_mask: torch.Tensor | None = None,
) -> ModelState:
    """Build the shared EGNN input with no ground-truth categorical labels.

    The zero-valued feature placeholders exist only because the current joint
    EGNN forward signature requires their shapes.  The model sees coordinates,
    time (passed separately), masks, and atom counts as informative inputs.
    """
    if coords.ndim != 3 or coords.shape[-1] != 3:
        raise ValueError("coords must have shape [B,N,3]")
    batch_size, n_atoms, _ = coords.shape
    if atom_mask.shape != (batch_size, n_atoms) or atom_mask.dtype != torch.bool:
        raise ValueError("atom_mask must be bool with shape [B,N]")
    if atom_counts.shape != (batch_size,):
        raise ValueError("atom_counts must have shape [B]")
    if not torch.equal(atom_mask.sum(dim=1, dtype=atom_counts.dtype), atom_counts):
        raise ValueError("atom_counts must equal atom_mask.sum(dim=1)")
    if atom_counts.device != coords.device or atom_mask.device != coords.device:
        raise ValueError("coords, atom_mask, and atom_counts must be on the same device")

    if pair_mask is None:
        pair_mask = atom_mask[:, :, None] & atom_mask[:, None, :]
        diagonal = torch.eye(n_atoms, dtype=torch.bool, device=coords.device)[None, :, :]
        pair_mask = pair_mask & ~diagonal
    if pair_mask.shape != (batch_size, n_atoms, n_atoms) or pair_mask.dtype != torch.bool:
        raise ValueError("pair_mask must be bool with shape [B,N,N]")
    if pair_mask.device != coords.device:
        raise ValueError("pair_mask and coords must be on the same device")

    config = getattr(model, "config", None)
    atom_dim = int(getattr(config, "atom_feature_dim", 5))
    bond_dim = int(getattr(config, "bond_feature_dim", 5))
    atom_features = coords.new_zeros((batch_size, n_atoms, atom_dim))
    bond_features = coords.new_zeros((batch_size, n_atoms, n_atoms, bond_dim))
    return ModelState(
        coords=coords,
        atom_features=atom_features,
        charge_features=None,
        bond_features=bond_features,
        atom_mask=atom_mask,
        atom_counts=atom_counts,
        pair_mask=pair_mask,
    )


# --------------------------------------------
# Internal functions
# --------------------------------------------

def _device_generator(device: torch.device, seed: int) -> torch.Generator:
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("coordinate-flow RNG currently supports CPU and CUDA devices")
    return torch.Generator(device=device).manual_seed(seed)


# Move tensors to the correct device and extracting the relevant data
def _prepare_batch(
    batch: Mapping[str, Any], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Move only coordinate and structural conditioning fields off a batch."""
    required = ("coords", "atom_mask", "atom_counts")
    missing = [name for name in required if name not in batch]
    if missing:
        raise ValueError(f"batch is missing required fields: {', '.join(missing)}")
    coords = batch["coords"].to(device=device, dtype=torch.float32)
    atom_mask = batch["atom_mask"].to(device=device, dtype=torch.bool)
    atom_counts = batch["atom_counts"].to(device=device, dtype=torch.long)
    pair_mask_value = batch.get("pair_mask")
    pair_mask = None if pair_mask_value is None else pair_mask_value.to(device=device, dtype=torch.bool)
    if coords.ndim != 3 or coords.shape[-1] != 3:
        raise ValueError("batch coords must have shape [B,N,3]")
    if atom_mask.shape != coords.shape[:2] or atom_counts.shape != (coords.shape[0],):
        raise ValueError("batch atom_mask/atom_counts do not match coords")
    if not bool(torch.isfinite(coords).all()):
        raise ValueError("batch coordinates contain non-finite values")
    return coords, atom_mask, atom_counts, pair_mask


def _coordinate_prediction(
    model: nn.Module,
    coords_t: torch.Tensor,
    time: torch.Tensor,
    atom_mask: torch.Tensor,
    atom_counts: torch.Tensor,
    pair_mask: torch.Tensor | None,
) -> torch.Tensor:
    state = coordinate_only_model_state(model, coords_t, atom_mask, atom_counts, pair_mask)
    prediction = model(state, time)
    velocity = getattr(prediction, "coord_velocity", None)
    if velocity is None:
        raise TypeError("model output must expose coord_velocity")
    return velocity


# generator that groups batches from a DataLoader into lists of batches
def _batch_groups(loader: Iterable[Mapping[str, Any]], group_size: int) -> Iterator[list[Mapping[str, Any]]]:
    iterator = iter(loader)
    while True:
        group: list[Mapping[str, Any]] = []
        for _ in range(group_size):
            try:
                group.append(next(iterator))
            except StopIteration:
                break
        if not group:
            return
        yield group

def _make_scheduler(optimizer: Optimizer, total_steps: int, config: TrainingConfig) -> LambdaLR:
    warmup_steps = int(math.ceil(total_steps * config.warmup_fraction))
    min_ratio = config.min_learning_rate / config.learning_rate

    def schedule(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return min(1.0, (step + 1) / warmup_steps)
        decay_steps = max(total_steps - warmup_steps, 1)
        progress = min(max((step - warmup_steps) / decay_steps, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return LambdaLR(optimizer, schedule)


def _capture_rng_state(
    generator: torch.Generator, data_loader_generator: torch.Generator | None = None
) -> dict[str, Any]:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "coordinate_generator": generator.get_state(),
    }
    if data_loader_generator is not None:
        state["data_loader_generator"] = data_loader_generator.get_state()
    return state


def _restore_rng_state(
    state: Mapping[str, Any],
    generator: torch.Generator,
    data_loader_generator: torch.Generator | None = None,
) -> None:
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch" in state:
        torch.set_rng_state(state["torch"].cpu())
    cuda_state = state.get("cuda")
    if cuda_state is not None and torch.cuda.is_available():
        if len(cuda_state) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all([value.cpu() for value in cuda_state])
    if "coordinate_generator" in state:
        generator.set_state(state["coordinate_generator"].cpu())
    if data_loader_generator is not None and "data_loader_generator" in state:
        data_loader_generator.set_state(state["data_loader_generator"].cpu())


def _model_config(model: nn.Module) -> dict[str, Any]:
    config = getattr(model, "config", None)
    if config is None:
        return {}
    if hasattr(config, "to_dict"):
        return config.to_dict()
    if hasattr(config, "__dataclass_fields__"):
        return asdict(config)
    return dict(vars(config))


# --------------------------------------------
# Training Steps
# --------------------------------------------

def train_epoch(
    model: nn.Module,
    loader: Iterable[Mapping[str, Any]],
    optimizer: Optimizer,
    *,
    device: torch.device | str,
    flow: CoordinateFlow | None = None,
    generator: torch.Generator | None = None,
    gradient_accumulation_steps: int = 1, # disabled gradient accumulation
    gradient_clip_norm: float | None = 1.0,
    scheduler: Any | None = None,
    max_optimizer_steps: int | None = None,
    skip_optimizer_steps: int = 0,
    log_interval: int = 0,
    epoch: int | None = None,
) -> dict[str, float | int]:
    """Train one pass over a batch loader using only the coordinate objective.

    Set ``log_interval`` to zero to disable optimizer-step loss messages.
    """
    device = torch.device(device)
    if gradient_accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps must be positive")
    if max_optimizer_steps is not None and max_optimizer_steps < 1:
        raise ValueError("max_optimizer_steps must be positive or None")
    if skip_optimizer_steps < 0:
        raise ValueError("skip_optimizer_steps must be non-negative")
    if log_interval < 0:
        raise ValueError("log_interval must be non-negative")
    if generator is None:
        generator = _device_generator(device, 0)
    flow = flow or CoordinateFlow()
    
    # set the model's internal training-mode flag to True
    model.train()

    loss_total = 0.0
    molecule_total = 0
    valid_atom_total = 0
    optimizer_steps = 0
    
    # If gradient accumulation enabled, it process each micro-batch separately, but accumulate gradients from all the groups
    # before performing a single parameter update.
    # This allows to simulate a larger batch size without having to keep all B molecules in memory simultaneously.
    for group_index, group in enumerate(_batch_groups(loader, gradient_accumulation_steps)):
        # On a mid-epoch resume, recreate deterministic batch order from the
        # sampler epoch and skip completed optimizer groups without consuming
        # the coordinate-path RNG stream a second time.
        if group_index < skip_optimizer_steps:
            continue
        
        # prepare each micro-batch group inside the batch. Return a list containing each micro-batch tuple 
        prepared = [_prepare_batch(batch, device) for batch in group]
        
        # compute number of molecules in whole batch
        group_molecules = sum(coords.shape[0] for coords, _, _, _ in prepared)
        
        # clear gradients of the previous run for the batch (not micro-batch)
        optimizer.zero_grad(set_to_none=True)
        
        # total loss computation for gradient accumulation
        group_loss_total = 0.0

        # for each micro-batch group
        for coords, atom_mask, atom_counts, pair_mask in prepared:
            # micro-batch size
            batch_size = coords.shape[0]
            
            # sample a time variable from uniform distribution for each molecule in the micro-batch
            time = torch.rand((batch_size,), device=device, dtype=coords.dtype, generator=generator)
            
            # sample noise for the molecules
            noise = flow.sample_noise(atom_mask, dtype=coords.dtype, generator=generator)
            
            # interpolate along the flow path
            coords_t = flow.interpolate(noise, coords, time, atom_mask)
            
            # construct the target velocity to predict
            target = flow.target_velocity(noise, coords, atom_mask)
            
            # predict (forward pass of the model)
            predicted = _coordinate_prediction(model, coords_t, time, atom_mask, atom_counts, pair_mask)
            
            # mse velocity loss computation
            loss = coordinate_velocity_loss(predicted, target, atom_mask)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("non-finite coordinate velocity loss")
            
            # weight and scale loss for the micro-batch and compute gradients
            (loss * (batch_size / group_molecules)).backward()
            
            # total loss update with the weighted value added
            loss_total += float(loss.detach()) * batch_size
            
            # logging info update
            group_loss_total += float(loss.detach()) * batch_size
            molecule_total += batch_size
            valid_atom_total += int(atom_mask.sum())

        # Gradient clipping limits the magnitude of the accumulated gradients
        if gradient_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
        
        # egnn parameters update
        optimizer.step()
        
        # update learning-rate scheduler
        if scheduler is not None:
            scheduler.step()
            
        # count optimizer steps
        optimizer_steps += 1
        
        # logging
        if log_interval and optimizer_steps % log_interval == 0:
            epoch_label = f"epoch={epoch + 1} " if epoch is not None else ""
            print(
                f"{epoch_label}iteration={optimizer_steps} "
                f"loss={group_loss_total / group_molecules:.6f}",
                flush=True,
            )
        if max_optimizer_steps is not None and optimizer_steps >= max_optimizer_steps:
            break

    # return training statistics
    return {
        "coord": loss_total / max(molecule_total, 1),
        "total": loss_total / max(molecule_total, 1),
        "molecules": molecule_total,
        "valid_atoms": valid_atom_total,
        "optimizer_steps": optimizer_steps,
    }


# --------------------------------------------
# Validation Steps: no gradient accumulation, no backward pass, no optimizer update, no scheduler update.
# --------------------------------------------

# evaluates how well the model predicts coordinate velocities on validation molecules, without updating its parameters.
@torch.no_grad()
def validate_epoch(
    model: nn.Module,
    loader: Iterable[Mapping[str, Any]],
    *,
    device: torch.device | str,
    flow: CoordinateFlow | None = None,
    seed: int = 1_000_003,
) -> dict[str, float | int]:
    """Evaluate with fixed time/noise randomness, repeatable across epochs."""
    device = torch.device(device)
    flow = flow or CoordinateFlow()
    generator = _device_generator(device, seed)
    
    # Saves whether the model was in training mode before validation started.
    was_training = model.training
    # Switch to evaluation mode (does not disable gradient computation, that's why we use also @torch.no_grad())
    model.eval()
    
    loss_total = 0.0
    molecule_total = 0
    valid_atom_total = 0
    try:
        # Iterate over the validation DataLoader (no _batch_groups here because validation doesn't need gradient accumulation)
        for batch in loader:
            coords, atom_mask, atom_counts, pair_mask = _prepare_batch(batch, device)
            batch_size = coords.shape[0]
            time = torch.rand((batch_size,), device=device, dtype=coords.dtype, generator=generator)
            noise = flow.sample_noise(atom_mask, dtype=coords.dtype, generator=generator)
            coords_t = flow.interpolate(noise, coords, time, atom_mask)
            target = flow.target_velocity(noise, coords, atom_mask)
            predicted = _coordinate_prediction(model, coords_t, time, atom_mask, atom_counts, pair_mask)
            loss = coordinate_velocity_loss(predicted, target, atom_mask)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("non-finite coordinate validation loss")
            loss_total += float(loss) * batch_size
            molecule_total += batch_size
            valid_atom_total += int(atom_mask.sum())
    
    # restore model past mode (e.g. training after eval)
    finally:
        model.train(was_training)

    if molecule_total == 0:
        raise ValueError("validation_loader yielded no molecules")
    
    mean_loss = loss_total / molecule_total
    
    return {
        # todo: change total when adding also the other loss compuations
        "coord": mean_loss,
        "total": mean_loss,
        "molecules": molecule_total,
        "valid_atoms": valid_atom_total,
    }


# --------------------------------------------
# Checkpoints
# --------------------------------------------

def save_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: Any | None,
    config: TrainingConfig,
    flow: CoordinateFlow,
    epoch: int,
    global_step: int,
    best_validation_loss: float,
    rng_state: Mapping[str, Any],
    cursor: Mapping[str, Any] | None = None,
    metrics: Mapping[str, Any] | None = None,
    run_metadata: Mapping[str, Any] | None = None,
) -> None:
    """Write an atomic, resumable checkpoint with resolved run settings."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "optimizer_config": {
            "name": type(optimizer).__name__,
            "parameter_groups": [
                {
                    "learning_rate": float(group.get("lr", config.learning_rate)),
                    "weight_decay": float(group.get("weight_decay", config.weight_decay)),
                    "parameter_count": sum(parameter.numel() for parameter in group["params"]),
                }
                for group in optimizer.param_groups
            ],
        },
        "scheduler_config": {
            "name": "linear_warmup_cosine_decay",
            "warmup_fraction": config.warmup_fraction,
            "minimum_learning_rate": config.min_learning_rate,
            "step_timing": "once after each optimizer update",
        },
        "model_config": _model_config(model),
        "training_config": config.to_dict(),
        "coordinate_path_config": asdict(flow.config),
        "objective": "coordinate_velocity_mse",
        "model_inputs": ["coords", "time", "atom_mask", "pair_mask", "atom_counts"],
        "categorical_inputs": "zero-valued placeholders; no ground-truth atom/charge/bond labels",
        "epoch": epoch,
        "global_step": global_step,
        "best_validation_loss": best_validation_loss,
        "cursor": dict(cursor or {}),
        "metrics": dict(metrics or {}),
        "rng_state": dict(rng_state),
        "run_metadata": dict(run_metadata or {}),
    }
    temporary = destination.with_name(destination.name + ".tmp")
    try:
        torch.save(checkpoint, temporary)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def load_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: Optimizer | None = None,
    scheduler: Any | None = None,
    map_location: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Restore model and optional optimizer/scheduler state from a checkpoint."""
    # Checkpoints are generated by this trainer and contain Python/NumPy RNG
    # tuples, so they must be loaded in trusted local training workflows.
    try:
        checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # PyTorch releases before the weights_only argument.
        checkpoint = torch.load(path, map_location=map_location)
    if checkpoint.get("format_version") != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(f"unsupported checkpoint format: {checkpoint.get('format_version')!r}")
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scheduler is not None and checkpoint.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    return checkpoint


# --------------------------------------------
# Coordinate Flow Matching Interface/Orchestrator
# --------------------------------------------

def fit_coordinate_flow(
    model: nn.Module,
    train_loader: Iterable[Mapping[str, Any]],
    validation_loader: Iterable[Mapping[str, Any]] | None,
    config: TrainingConfig,
    *,
    device: torch.device | str | None = None,
    checkpoint_dir: str | Path | None = None,
    resume_from: str | Path | None = None,
    optimizer: Optimizer | None = None,
    run_metadata: Mapping[str, Any] | None = None,
    log_interval: int = 10,
) -> list[dict[str, Any]]:
    """Run coordinate-only flow matching, validation, and checkpointing.

    ``train_loader`` and ``validation_loader`` should yield the project's
    collated QM9 batch dictionaries.  Training bucket samplers with
    ``set_epoch`` are advanced once per epoch.  Validation recreates its RNG
    from the same seed on every epoch, so checkpoint comparisons use identical
    path samples. Losses are printed every ``log_interval`` completed epochs;
    optimizer-step logging is disabled for this fit loop.
    """
    if log_interval < 1:
        raise ValueError("log_interval must be positive")
    if device is None:
        device = next(model.parameters()).device
        
    device = torch.device(device)
    model.to(device)
    
    if not hasattr(train_loader, "__len__"):
        raise ValueError("train_loader must have a stable length for learning-rate scheduling")
    
    loader_batches = len(train_loader)  # type: ignore[arg-type]
    if loader_batches < 1:
        raise ValueError("train_loader must contain at least one batch")
    
    # Calculate optimizer steps per epoch with upper ceiling if the loader_batches % gradient_accumulation_steps != 0
    steps_per_epoch = math.ceil(loader_batches / config.gradient_accumulation_steps)
    
    # either step or epoch based training
    total_steps = config.max_optimizer_steps or (config.epochs * steps_per_epoch)  # type: ignore[operator]
    
    # instantiates the flow object using the path configuration.
    flow = CoordinateFlow(CoordinatePathConfig(sigma_coord=config.sigma_coord))
    
    # optimizer init
    optimizer = optimizer or AdamW(
        # exclude freezed layers parameters from the optimizer
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    
    # scheduler init
    scheduler = _make_scheduler(optimizer, total_steps, config)
    
    # Initialize the random-number generators
    coordinate_generator = _device_generator(device, config.resolved_coordinate_seed)
    data_loader_generator = getattr(train_loader, "generator", None)
    if data_loader_generator is not None and not isinstance(data_loader_generator, torch.Generator):
        data_loader_generator = None
    
    
    start_epoch = 0
    resume_group = 0
    global_step = 0
    best_validation_loss = math.inf
    # Records metrics from this invocation
    history: list[dict[str, Any]] = []

    # Decide whether to start fresh or resume
    if resume_from is None:
        # Fresh run: initialize the global randomness
        seed_everything(config.seed)
        # Keep the path RNG independent from model/dropout and data-order RNGs.
        coordinate_generator.manual_seed(config.resolved_coordinate_seed)
    else:
        # resume from a checkpoint
        checkpoint = load_checkpoint(
            resume_from,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            map_location=device,
        )
        global_step = int(checkpoint["global_step"])
        best_validation_loss = float(checkpoint["best_validation_loss"])
        cursor = checkpoint.get("cursor", {})
        start_epoch = int(cursor.get("epoch", checkpoint["epoch"] + 1))
        resume_group = int(cursor.get("next_group", 0))
        rng_state = checkpoint.get("rng_state")
        if rng_state:
            _restore_rng_state(rng_state, coordinate_generator, data_loader_generator)

    # Check whether the training budget has already been reached in the checkpoint
    if config.max_optimizer_steps is not None and global_step >= config.max_optimizer_steps:
        return history

    # Require validation if checkpointing is enabled 
    # It doesn't allow checkpointing only the latest model while omitting validation.
    # Because the function saves:
    # - last.pt: the latest checkpoint.
    # - best.pt: the checkpoint with the best validation loss.
    if validation_loader is None and checkpoint_dir is not None:
        raise ValueError("validation_loader is required when checkpointing best validation weights")

    # stop = True if optimizer step limit is reached
    stop = False
    epoch_index = start_epoch
    
    # either epochs limit is configured or max_optimizer_steps
    # NOTE: is epoch-oriented on the outside, but it can enforce an optimizer-step budget that interrupts an epoch.
    # The training function can stop in the middle of an epoch.
    while config.epochs is None or epoch_index < config.epochs:
        # Advance the sampler epoch
        sampler = getattr(train_loader, "batch_sampler", None)
        if sampler is not None and hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch_index)

        # Actual training step
        epoch_train = train_epoch(
            model,
            train_loader,
            optimizer,
            device=device,
            flow=flow,
            generator=coordinate_generator,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            gradient_clip_norm=config.gradient_clip_norm,
            scheduler=scheduler,
            # remaining budget
            max_optimizer_steps=(
                config.max_optimizer_steps - global_step
                if config.max_optimizer_steps is not None
                else None
            ),
            skip_optimizer_steps=resume_group,
            log_interval=0,
            epoch=epoch_index,
        )
        # added the number of optimizer updates it performed to the cumulative global step.
        global_step += int(epoch_train["optimizer_steps"])
        
        
        epoch_completed = int(epoch_train["molecules"]) > 0 and (
            config.max_optimizer_steps is None or global_step < config.max_optimizer_steps
        )
        
        # This calculates the optimizer group at which the next continuation would start.
        # This cursor is relative to the optimizer groups in the current epoch, not a global optimizer-step counter.
        processed_groups = int(epoch_train["optimizer_steps"])
        next_group = resume_group + processed_groups
        
        # Handle reaching the optimizer-step limit
        if config.max_optimizer_steps is not None and global_step >= config.max_optimizer_steps:
            epoch_completed = next_group >= steps_per_epoch
            stop = True

        # Validate only if the epoch is completed
        validation_metrics: dict[str, float | int] | None = None
        if validation_loader is not None and epoch_completed:
            validation_metrics = validate_epoch(
                model,
                validation_loader,
                device=device,
                flow=flow,
                seed=config.resolved_validation_seed,
            )
        
        # Dictionary summarizing the current training iteration
        record: dict[str, Any] = {
            "epoch": epoch_index,
            "global_step": global_step,
            "train": epoch_train,
            "validation": validation_metrics,
            # reads the learning rate of the first optimizer parameter group.
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
        }
        # stores the current record in the list
        history.append(record)

        # Print epoch-level logs if the epoch is completed and the epoch_index is a multiple of the logging interval given
        if epoch_completed and (epoch_index + 1) % log_interval == 0:
            validation_loss = (
                f"{float(validation_metrics['total']):.6f}"
                if validation_metrics is not None
                else "n/a"
            )
            print(
                f"epoch={epoch_index + 1} "
                f"train_loss={float(epoch_train['total']):.6f} "
                f"validation_loss={validation_loss}",
                flush=True, # The log is flushed immediately.
            )

        # checks whether the validation loss is lower than the best loss seen so far.
        improved = validation_metrics is not None and float(validation_metrics["total"]) < best_validation_loss
        if improved:
            best_validation_loss = float(validation_metrics["total"])

        # checkpoint cursor construction: encodes exactly where training should continue, both if the epoch was completed or not.
        cursor = {
            "epoch": epoch_index if not epoch_completed else epoch_index + 1,
            "next_group": 0 if epoch_completed else next_group,
            "epoch_completed": epoch_completed,
        }
        if checkpoint_dir is not None:
            base_args = {
                "model": model,
                "optimizer": optimizer,
                "scheduler": scheduler,
                "config": config,
                "flow": flow,
                "epoch": epoch_index,
                "global_step": global_step,
                "best_validation_loss": best_validation_loss,
                "rng_state": _capture_rng_state(coordinate_generator, data_loader_generator),
                "cursor": cursor,
                "metrics": record,
                "run_metadata": run_metadata,
            }
            save_checkpoint(Path(checkpoint_dir) / "last.pt", **base_args)
            if improved:
                save_checkpoint(Path(checkpoint_dir) / "best.pt", **base_args)

        # Stop the training loop if the budget was reached
        if stop:
            break
        
        # Handle incomplete epochs
        if not epoch_completed:
            # If no optimizer updates were performed, the function raises an error.
            if int(epoch_train["optimizer_steps"]) == 0:
                raise RuntimeError("train_loader yielded no batches")
            # The only incomplete-epoch case is a reached optimizer-step cap through the epoch execution
            break
            
        # advance to new epoch
        epoch_index += 1
        # Resets the resume position because the next epoch starts from its first optimizer group
        resume_group = 0

    return history


__all__ = [
    "TrainingConfig",
    "coordinate_only_model_state",
    "fit_coordinate_flow",
    "load_checkpoint",
    "save_checkpoint",
    "seed_everything",
    "train_epoch",
    "validate_epoch",
]
