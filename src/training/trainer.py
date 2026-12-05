"""Training and checkpoint utilities shared by every phase's objective.

The loop, optimizer/scheduler handling, validation, checkpointing and resume
are objective-agnostic.  What a phase trains is a :mod:`training.objectives`
object: it prepares a batch, draws its path randomness from named RNG
streams, and returns a :class:`training.losses.LossReport`.

* :func:`fit_coordinate_flow` trains the Phase 2 coordinate-only baseline.
  It reads only ``coords``, ``atom_mask``, ``pair_mask`` and ``atom_counts``
  and supplies zero categorical placeholders, exactly as before objectives
  existed (same RNG order, same checkpoint fields).
* :func:`fit_joint_flow` trains Phase 4: coordinates and atom types from one
  EGNN at a shared time, with separate ``coordinate`` and ``gumbel`` streams.
* :func:`fit_molecular_flow` trains Phase 5: Phase 4 plus formal charges and
  bonds, with ``charge_gumbel`` and ``bond_gumbel`` streams.
* :func:`fit_molecular_fisher_flow` trains Fisher-Flow run 1: Phase 5's four
  fields with the categorical path on the Fisher-Rao sphere, drawing from
  ``fisher``, ``charge_fisher`` and ``bond_fisher``.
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
    from ..flows.categorical.fisher_rao_flow import FisherPathConfig
    from ..flows.categorical.gumbel_flow import GumbelPathConfig
    from ..flows.coordinate_flow import CoordinatePathConfig
    from .losses import LossTimeWeighting, LossWeights
    from .objectives import (
        CoordinateObjective,
        JointCoordinateAtomObjective,
        JointMolecularFisherObjective,
        JointMolecularObjective,
        TrainingObjective,
        coordinate_only_model_state,
    )
except ImportError:  # Support the project's historical top-level import layout.
    from flows.categorical.fisher_rao_flow import FisherPathConfig
    from flows.categorical.gumbel_flow import GumbelPathConfig
    from flows.coordinate_flow import CoordinatePathConfig
    from training.losses import LossTimeWeighting, LossWeights
    from training.objectives import (
        CoordinateObjective,
        JointCoordinateAtomObjective,
        JointMolecularFisherObjective,
        JointMolecularObjective,
        TrainingObjective,
        coordinate_only_model_state,
    )


DEFAULT_BUCKET_SIZES = (8, 16, 24, 29)
CHECKPOINT_FORMAT_VERSION = 1
GENERATOR_DEVICE_TYPES = frozenset({"cpu", "cuda", "mps"})



# --------------------------------------------
# Data Classes
# --------------------------------------------

@dataclass(frozen=True)
class TrainingConfig:
    """Serializable settings for a flow-matching training run.

    Exactly one of ``epochs`` and ``max_optimizer_steps`` controls the run.
    The starter values mirror the project's reproducibility plan; they are not
    tuned hyperparameters.

    Path randomness uses named streams with independent seeds: ``coordinate``
    (training time, then coordinate noise) and ``gumbel`` (categorical path
    noise).  Validation reseeds its own pair of streams every epoch.
    Phase 5 adds ``charge_gumbel`` and ``bond_gumbel`` with their own
    training and validation seeds; ``gumbel`` keeps its name and offset, so
    atom draws stay bitwise identical to Phase 4 at the same root seed.
    Fisher-Flow run 1 adds ``fisher``, ``charge_fisher`` and ``bond_fisher``
    (training offsets ``+801/+811/+821``, validation ``+803/+813/+823``;
    ``md/FISHER_FLOW_IMPLEMENTATION.md`` §17.4.4).

    Every seed is resolved and recorded whichever objective runs, because the
    fields belong to this config, not to the objective: a Fisher run records
    the unused Gumbel seeds and a Gumbel run the unused Fisher seeds.  Only
    the streams an objective names are ever instantiated.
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
    gumbel_seed: int | None = None
    validation_gumbel_seed: int | None = None
    charge_gumbel_seed: int | None = None
    bond_gumbel_seed: int | None = None
    validation_charge_gumbel_seed: int | None = None
    validation_bond_gumbel_seed: int | None = None
    fisher_seed: int | None = None
    charge_fisher_seed: int | None = None
    bond_fisher_seed: int | None = None
    validation_fisher_seed: int | None = None
    validation_charge_fisher_seed: int | None = None
    validation_bond_fisher_seed: int | None = None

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
            self.gumbel_seed,
            self.validation_gumbel_seed,
            self.charge_gumbel_seed,
            self.bond_gumbel_seed,
            self.validation_charge_gumbel_seed,
            self.validation_bond_gumbel_seed,
            self.fisher_seed,
            self.charge_fisher_seed,
            self.bond_fisher_seed,
            self.validation_fisher_seed,
            self.validation_charge_fisher_seed,
            self.validation_bond_fisher_seed,
        )
        if any(seed is not None and (not isinstance(seed, int) or isinstance(seed, bool) or seed < 0) for seed in seeds):
            raise ValueError("seeds must be non-negative integers")
        training = self.training_stream_seeds()
        validation = self.validation_stream_seeds()
        if len(set(training.values())) != len(training) or len(set(validation.values())) != len(validation):
            raise ValueError("path RNG streams must have distinct seeds, or their noise would be correlated")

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

    @property
    def resolved_gumbel_seed(self) -> int:
        """Training Gumbel-noise stream of the categorical path."""
        return self.gumbel_seed if self.gumbel_seed is not None else self.seed + 401

    @property
    def resolved_validation_gumbel_seed(self) -> int:
        """Fixed validation Gumbel-noise stream, reused every epoch."""
        if self.validation_gumbel_seed is not None:
            return self.validation_gumbel_seed
        return self.resolved_validation_seed + 503

    @property
    def resolved_charge_gumbel_seed(self) -> int:
        """Training Gumbel-noise stream of the formal-charge path (Phase 5)."""
        return self.charge_gumbel_seed if self.charge_gumbel_seed is not None else self.seed + 601

    @property
    def resolved_bond_gumbel_seed(self) -> int:
        """Training Gumbel-noise stream of the bond path (Phase 5)."""
        return self.bond_gumbel_seed if self.bond_gumbel_seed is not None else self.seed + 701

    @property
    def resolved_validation_charge_gumbel_seed(self) -> int:
        if self.validation_charge_gumbel_seed is not None:
            return self.validation_charge_gumbel_seed
        return self.resolved_validation_seed + 607

    @property
    def resolved_validation_bond_gumbel_seed(self) -> int:
        if self.validation_bond_gumbel_seed is not None:
            return self.validation_bond_gumbel_seed
        return self.resolved_validation_seed + 709

    @property
    def resolved_fisher_seed(self) -> int:
        """Training Fisher-prior stream of the atom-type path (Fisher-Flow run 1)."""
        return self.fisher_seed if self.fisher_seed is not None else self.seed + 801

    @property
    def resolved_charge_fisher_seed(self) -> int:
        """Training Fisher-prior stream of the formal-charge path."""
        return self.charge_fisher_seed if self.charge_fisher_seed is not None else self.seed + 811

    @property
    def resolved_bond_fisher_seed(self) -> int:
        """Training Fisher-prior stream of the bond path."""
        return self.bond_fisher_seed if self.bond_fisher_seed is not None else self.seed + 821

    @property
    def resolved_validation_fisher_seed(self) -> int:
        if self.validation_fisher_seed is not None:
            return self.validation_fisher_seed
        return self.resolved_validation_seed + 803

    @property
    def resolved_validation_charge_fisher_seed(self) -> int:
        if self.validation_charge_fisher_seed is not None:
            return self.validation_charge_fisher_seed
        return self.resolved_validation_seed + 813

    @property
    def resolved_validation_bond_fisher_seed(self) -> int:
        if self.validation_bond_fisher_seed is not None:
            return self.validation_bond_fisher_seed
        return self.resolved_validation_seed + 823

    def training_stream_seeds(self) -> dict[str, int]:
        return {
            "coordinate": self.resolved_coordinate_seed,
            "gumbel": self.resolved_gumbel_seed,
            "charge_gumbel": self.resolved_charge_gumbel_seed,
            "bond_gumbel": self.resolved_bond_gumbel_seed,
            "fisher": self.resolved_fisher_seed,
            "charge_fisher": self.resolved_charge_fisher_seed,
            "bond_fisher": self.resolved_bond_fisher_seed,
        }

    def validation_stream_seeds(self) -> dict[str, int]:
        return {
            "coordinate": self.resolved_validation_seed,
            "gumbel": self.resolved_validation_gumbel_seed,
            "charge_gumbel": self.resolved_validation_charge_gumbel_seed,
            "bond_gumbel": self.resolved_validation_bond_gumbel_seed,
            "fisher": self.resolved_validation_fisher_seed,
            "charge_fisher": self.resolved_validation_charge_fisher_seed,
            "bond_fisher": self.resolved_validation_bond_fisher_seed,
        }

    def to_dict(self) -> dict[str, Any]:
        """Return a plain, checkpoint-friendly configuration mapping."""
        result = asdict(self)
        result["data_order_seed"] = self.resolved_data_order_seed
        result["coordinate_augmentation_seed"] = self.resolved_coordinate_augmentation_seed
        result["coordinate_seed"] = self.resolved_coordinate_seed
        result["validation_seed"] = self.resolved_validation_seed
        result["gumbel_seed"] = self.resolved_gumbel_seed
        result["validation_gumbel_seed"] = self.resolved_validation_gumbel_seed
        result["charge_gumbel_seed"] = self.resolved_charge_gumbel_seed
        result["bond_gumbel_seed"] = self.resolved_bond_gumbel_seed
        result["validation_charge_gumbel_seed"] = self.resolved_validation_charge_gumbel_seed
        result["validation_bond_gumbel_seed"] = self.resolved_validation_bond_gumbel_seed
        result["fisher_seed"] = self.resolved_fisher_seed
        result["charge_fisher_seed"] = self.resolved_charge_fisher_seed
        result["bond_fisher_seed"] = self.resolved_bond_fisher_seed
        result["validation_fisher_seed"] = self.resolved_validation_fisher_seed
        result["validation_charge_fisher_seed"] = self.resolved_validation_charge_fisher_seed
        result["validation_bond_fisher_seed"] = self.resolved_validation_bond_fisher_seed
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


# --------------------------------------------
# Internal functions
# --------------------------------------------

def _device_generator(device: torch.device, seed: int) -> torch.Generator:
    if device.type not in GENERATOR_DEVICE_TYPES:
        raise ValueError(f"path RNG supports devices {sorted(GENERATOR_DEVICE_TYPES)}, got {device.type!r}")
    return torch.Generator(device=device).manual_seed(seed)


def _stream_generators(objective: TrainingObjective, device: torch.device,
                       seeds: Mapping[str, int]) -> dict[str, torch.Generator]:
    missing = [name for name in objective.streams if name not in seeds]
    if missing:
        raise ValueError(f"no seed configured for RNG stream(s): {', '.join(missing)}")
    return {name: _device_generator(device, seeds[name]) for name in objective.streams}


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
    generators: Mapping[str, torch.Generator], data_loader_generator: torch.Generator | None = None
) -> dict[str, Any]:
    """Global RNG states plus one ``<stream>_generator`` entry per path stream."""
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    for name, generator in generators.items():
        state[f"{name}_generator"] = generator.get_state()
    if data_loader_generator is not None:
        state["data_loader_generator"] = data_loader_generator.get_state()
    return state


def _restore_rng_state(
    state: Mapping[str, Any],
    generators: Mapping[str, torch.Generator],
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
    for name, generator in generators.items():
        key = f"{name}_generator"
        if key not in state:
            raise ValueError(f"checkpoint has no RNG state for stream {name!r}")
        generator.set_state(state[key].cpu())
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


# Configuration keys an objective publishes only when the option is on.  The
# loop over the current metadata cannot see such a key when the resuming run
# has the option off, so these are also compared from the checkpoint's side.
_OPTIONAL_OBJECTIVE_KEYS = ("loss_time_weighting",)


def _check_resume_objective(checkpoint: Mapping[str, Any], objective: TrainingObjective) -> None:
    """Refuse to resume a run under a different objective or path configuration.

    ``objective`` is compared first, so a resume across objectives (Gumbel
    against Fisher, whose path-configuration keys differ too) is refused with
    a message naming the objective rather than whichever key came first.
    """
    metadata = objective.metadata()
    ordered = sorted(metadata.items(), key=lambda item: item[0] != "objective")
    for key, value in ordered:
        if key in ("loss_reduction", "time_sampling", "rng_streams", "model_inputs", "categorical_inputs"):
            continue  # descriptive text, not configuration
        if checkpoint.get(key) != value:
            raise ValueError(
                f"cannot resume: checkpoint {key}={checkpoint.get(key)!r} differs from this run's {value!r}"
            )
    for key in _OPTIONAL_OBJECTIVE_KEYS:
        if checkpoint.get(key) != metadata.get(key):
            raise ValueError(
                f"cannot resume: checkpoint {key}={checkpoint.get(key)!r} differs from this run's "
                f"{metadata.get(key)!r}"
            )


def _check_resume_model(checkpoint: Mapping[str, Any], model: nn.Module) -> None:
    """Refuse to resume into a differently shaped model.

    Without this, a capacity change is only caught later by the state-dict
    load, as a tensor-shape error that does not name the setting that moved.
    """
    recorded = checkpoint.get("model_config")
    current = _model_config(model)
    if not recorded or not current:
        return
    differing = {
        key: (recorded.get(key), current[key])
        for key in current
        if key in recorded and recorded.get(key) != current[key]
    }
    if differing:
        details = ", ".join(f"{key}: checkpoint {was!r} vs this run {now!r}" for key, (was, now) in differing.items())
        raise ValueError(f"cannot resume: model configuration differs ({details})")


def _format_terms(values: Mapping[str, Any], terms: Iterable[str]) -> str:
    return " ".join(f"{name}={float(values[name]):.6f}" for name in terms)


# --------------------------------------------
# Training Steps
# --------------------------------------------

def train_epoch(
    model: nn.Module,
    loader: Iterable[Mapping[str, Any]],
    optimizer: Optimizer,
    *,
    device: torch.device | str,
    objective: TrainingObjective,
    generators: Mapping[str, torch.Generator],
    gradient_accumulation_steps: int = 1, # disabled gradient accumulation
    gradient_clip_norm: float | None = 1.0,
    scheduler: Any | None = None,
    max_optimizer_steps: int | None = None,
    skip_optimizer_steps: int = 0,
    log_interval: int = 0,
    epoch: int | None = None,
) -> dict[str, float | int]:
    """Train one pass over a batch loader with ``objective``.

    Returns the molecule-weighted mean of every loss term and of ``total``,
    plus molecule/atom counts and the number of optimizer steps.  Set
    ``log_interval`` to zero to disable optimizer-step loss messages.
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
    missing = [name for name in objective.streams if name not in generators]
    if missing:
        raise ValueError(f"missing RNG stream(s) for objective {objective.name}: {', '.join(missing)}")

    # set the model's internal training-mode flag to True
    model.train()

    term_totals = {name: 0.0 for name in (*objective.terms, "total")}
    molecule_total = 0
    valid_atom_total = 0
    valid_pair_total = 0
    optimizer_steps = 0

    # If gradient accumulation enabled, it process each micro-batch separately, but accumulate gradients from all the groups
    # before performing a single parameter update.
    # This allows to simulate a larger batch size without having to keep all B molecules in memory simultaneously.
    for group_index, group in enumerate(_batch_groups(loader, gradient_accumulation_steps)):
        # On a mid-epoch resume, recreate deterministic batch order from the
        # sampler epoch and skip completed optimizer groups without consuming
        # the path RNG streams a second time.
        if group_index < skip_optimizer_steps:
            continue

        # prepare each micro-batch of the group on the training device
        prepared = [objective.prepare_batch(batch, device) for batch in group]

        # compute number of molecules in whole batch
        group_molecules = sum(batch.size for batch in prepared)

        # clear gradients of the previous run for the batch (not micro-batch)
        optimizer.zero_grad(set_to_none=True)

        # total loss computation for gradient accumulation
        group_loss_total = 0.0

        # for each micro-batch group
        for batch in prepared:
            batch_size = batch.size

            # sample the path(s), predict (forward pass) and score
            report = objective.loss(model, batch, generators)
            values = report.as_floats()
            if not all(math.isfinite(value) for value in values.values()):
                raise FloatingPointError(f"non-finite training loss: {values}")

            # weight and scale loss for the micro-batch and compute gradients
            (report.total * (batch_size / group_molecules)).backward()

            # molecule-weighted running totals of every term
            for name in term_totals:
                term_totals[name] += values[name] * batch_size

            # logging info update
            group_loss_total += values["total"] * batch_size
            molecule_total += batch_size
            valid_atom_total += report.valid_atoms
            valid_pair_total += report.valid_pairs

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
    result: dict[str, float | int] = {
        name: total / max(molecule_total, 1) for name, total in term_totals.items()
    }
    result.update(
        molecules=molecule_total,
        valid_atoms=valid_atom_total,
        optimizer_steps=optimizer_steps,
    )
    if "bond" in objective.terms:
        result["valid_pairs"] = valid_pair_total
    return result


# --------------------------------------------
# Validation Steps: no gradient accumulation, no backward pass, no optimizer update, no scheduler update.
# --------------------------------------------

# evaluates the objective on validation molecules, without updating parameters.
@torch.no_grad()
def validate_epoch(
    model: nn.Module,
    loader: Iterable[Mapping[str, Any]],
    *,
    device: torch.device | str,
    objective: TrainingObjective,
    seeds: Mapping[str, int],
) -> dict[str, float | int]:
    """Evaluate with fixed time/path randomness, repeatable across epochs.

    Every call recreates the objective's path streams from ``seeds``, so the
    same validation molecules always see the same times and noise.
    """
    device = torch.device(device)
    generators = _stream_generators(objective, device, seeds)

    # Saves whether the model was in training mode before validation started.
    was_training = model.training
    # Switch to evaluation mode (does not disable gradient computation, that's why we use also @torch.no_grad())
    model.eval()

    term_totals = {name: 0.0 for name in (*objective.terms, "total")}
    molecule_total = 0
    valid_atom_total = 0
    valid_pair_total = 0
    try:
        # Iterate over the validation DataLoader (no _batch_groups here because validation doesn't need gradient accumulation)
        for batch in loader:
            prepared = objective.prepare_batch(batch, device)
            report = objective.loss(model, prepared, generators)
            values = report.as_floats()
            if not all(math.isfinite(value) for value in values.values()):
                raise FloatingPointError(f"non-finite validation loss: {values}")
            for name in term_totals:
                term_totals[name] += values[name] * prepared.size
            molecule_total += prepared.size
            valid_atom_total += report.valid_atoms
            valid_pair_total += report.valid_pairs

    # restore model past mode (e.g. training after eval)
    finally:
        model.train(was_training)

    if molecule_total == 0:
        raise ValueError("validation_loader yielded no molecules")

    result: dict[str, float | int] = {name: total / molecule_total for name, total in term_totals.items()}
    result.update(molecules=molecule_total, valid_atoms=valid_atom_total)
    if "bond" in objective.terms:
        result["valid_pairs"] = valid_pair_total
    return result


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
    objective: TrainingObjective,
    epoch: int,
    global_step: int,
    best_validation_loss: float,
    rng_state: Mapping[str, Any],
    cursor: Mapping[str, Any] | None = None,
    metrics: Mapping[str, Any] | None = None,
    run_metadata: Mapping[str, Any] | None = None,
) -> None:
    """Write an atomic, resumable checkpoint with resolved run settings.

    ``objective.metadata()`` contributes the objective name, its path
    configuration(s), loss weights, and a description of the model inputs.
    """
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
        **objective.metadata(),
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


def read_checkpoint(path: str | Path, map_location: torch.device | str = "cpu") -> dict[str, Any]:
    """Load a trusted project checkpoint dictionary (it holds RNG tuples, so not weights-only)."""
    try:
        checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # PyTorch releases before the weights_only argument.
        checkpoint = torch.load(path, map_location=map_location)
    if checkpoint.get("format_version") != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(f"unsupported checkpoint format: {checkpoint.get('format_version')!r}")
    return checkpoint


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
    checkpoint = read_checkpoint(path, map_location)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scheduler is not None and checkpoint.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    return checkpoint


# --------------------------------------------
# Flow Matching Interface/Orchestrator
# --------------------------------------------

def fit(
    model: nn.Module,
    train_loader: Iterable[Mapping[str, Any]],
    validation_loader: Iterable[Mapping[str, Any]] | None,
    config: TrainingConfig,
    objective: TrainingObjective,
    *,
    device: torch.device | str | None = None,
    checkpoint_dir: str | Path | None = None,
    resume_from: str | Path | None = None,
    optimizer: Optimizer | None = None,
    run_metadata: Mapping[str, Any] | None = None,
    log_interval: int = 10,
) -> list[dict[str, Any]]:
    """Run flow-matching training, validation, and checkpointing for ``objective``.

    ``train_loader`` and ``validation_loader`` should yield the project's
    collated QM9 batch dictionaries.  Training bucket samplers with
    ``set_epoch`` are advanced once per epoch.  Validation recreates its RNG
    streams from the same seeds on every epoch, so checkpoint comparisons use
    identical path samples.  Losses are printed every ``log_interval``
    completed epochs; optimizer-step logging is disabled for this fit loop.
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

    # optimizer init
    optimizer = optimizer or AdamW(
        # exclude freezed layers parameters from the optimizer
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    # scheduler init
    scheduler = _make_scheduler(optimizer, total_steps, config)

    # Initialize the random-number generators of the objective's path streams
    training_seeds = config.training_stream_seeds()
    validation_seeds = config.validation_stream_seeds()
    generators = _stream_generators(objective, device, training_seeds)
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
        # Keep the path RNGs independent from model/dropout and data-order RNGs.
        for name, generator in generators.items():
            generator.manual_seed(training_seeds[name])
    else:
        # resume from a checkpoint
        resumed_metadata = read_checkpoint(resume_from, "cpu")
        _check_resume_objective(resumed_metadata, objective)
        _check_resume_model(resumed_metadata, model)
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
            _restore_rng_state(rng_state, generators, data_loader_generator)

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
            objective=objective,
            generators=generators,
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
                objective=objective,
                seeds=validation_seeds,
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
            line = (
                f"epoch={epoch_index + 1} "
                f"train_loss={float(epoch_train['total']):.6f} "
                f"validation_loss={validation_loss}"
            )
            if len(objective.terms) > 1:
                line += f" | train {_format_terms(epoch_train, objective.terms)}"
                if validation_metrics is not None:
                    line += f" | validation {_format_terms(validation_metrics, objective.terms)}"
            if "valid_pairs" in epoch_train:
                line += f" | valid_pairs={int(epoch_train['valid_pairs'])}"
            print(line, flush=True) # The log is flushed immediately.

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
                "objective": objective,
                "epoch": epoch_index,
                "global_step": global_step,
                "best_validation_loss": best_validation_loss,
                "rng_state": _capture_rng_state(generators, data_loader_generator),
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


def fit_coordinate_flow(
    model: nn.Module,
    train_loader: Iterable[Mapping[str, Any]],
    validation_loader: Iterable[Mapping[str, Any]] | None,
    config: TrainingConfig,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """Phase 2: coordinate-only flow matching (see :func:`fit` for arguments)."""
    objective = CoordinateObjective(CoordinatePathConfig(sigma_coord=config.sigma_coord))
    return fit(model, train_loader, validation_loader, config, objective, **kwargs)


def fit_joint_flow(
    model: nn.Module,
    train_loader: Iterable[Mapping[str, Any]],
    validation_loader: Iterable[Mapping[str, Any]] | None,
    config: TrainingConfig,
    *,
    gumbel_config: GumbelPathConfig | None = None,
    loss_weights: LossWeights | None = None,
    time_weighting: LossTimeWeighting | None = None,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """Phase 4: joint coordinate and atom-type flow matching (see :func:`fit`).

    The coordinate path uses ``config.sigma_coord``; ``gumbel_config`` and
    ``loss_weights`` are stored in every checkpoint, and ``time_weighting``
    is stored too whenever it is enabled.
    """
    objective = JointCoordinateAtomObjective(
        CoordinatePathConfig(sigma_coord=config.sigma_coord), gumbel_config, loss_weights, time_weighting
    )
    return fit(model, train_loader, validation_loader, config, objective, **kwargs)


def fit_molecular_flow(
    model: nn.Module,
    train_loader: Iterable[Mapping[str, Any]],
    validation_loader: Iterable[Mapping[str, Any]] | None,
    config: TrainingConfig,
    *,
    gumbel_config: GumbelPathConfig | None = None,
    loss_weights: LossWeights | None = None,
    time_weighting: LossTimeWeighting | None = None,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """Phase 5: coordinates, atom types, formal charges and bonds (see :func:`fit`).

    One ``gumbel_config`` serves all three categorical fields.  A Phase 5
    checkpoint cannot resume a Phase 4 run or vice versa: the objective name,
    ``loss_terms`` and RNG streams differ, so start a fresh directory.
    """
    objective = JointMolecularObjective(
        CoordinatePathConfig(sigma_coord=config.sigma_coord), gumbel_config, loss_weights, time_weighting
    )
    return fit(model, train_loader, validation_loader, config, objective, **kwargs)


def fit_molecular_fisher_flow(
    model: nn.Module,
    train_loader: Iterable[Mapping[str, Any]],
    validation_loader: Iterable[Mapping[str, Any]] | None,
    config: TrainingConfig,
    *,
    fisher_config: FisherPathConfig | None = None,
    loss_weights: LossWeights | None = None,
    time_weighting: LossTimeWeighting | None = None,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """Fisher-Flow run 1: Phase 5's four fields on the Fisher-Rao categorical path (see :func:`fit`).

    One ``fisher_config`` serves all three categorical fields.  Everything
    else is :func:`fit_molecular_flow`'s: the same model, coordinate path and
    stream, batches, loss terms and reduction, so at the same seed the
    ``coordinate`` draws are bitwise Phase 5's.  The checkpoint carries
    ``fisher_path_config`` and no ``gumbel_path_config``, so a resume across
    the two four-field objectives is refused in both directions
    (``md/FISHER_FLOW_IMPLEMENTATION.md`` §18.2); start a fresh directory.
    """
    objective = JointMolecularFisherObjective(
        CoordinatePathConfig(sigma_coord=config.sigma_coord), fisher_config, loss_weights, time_weighting
    )
    return fit(model, train_loader, validation_loader, config, objective, **kwargs)


__all__ = [
    "TrainingConfig",
    "coordinate_only_model_state",
    "fit",
    "fit_coordinate_flow",
    "fit_joint_flow",
    "fit_molecular_fisher_flow",
    "fit_molecular_flow",
    "load_checkpoint",
    "read_checkpoint",
    "save_checkpoint",
    "seed_everything",
    "train_epoch",
    "validate_epoch",
]
