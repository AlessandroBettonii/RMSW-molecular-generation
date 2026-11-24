"""Training objectives: one per phase, behind one interface used by the trainer.

An objective turns a collated clean batch into a :class:`LossReport`.  It
declares the named RNG streams it consumes, so the trainer can seed, reseed
for validation, checkpoint and restore them without knowing what they are
for, and it describes itself for the checkpoint manifest.

* :class:`CoordinateObjective` is the Phase 2 coordinate-only objective.  It
  consumes the ``coordinate`` stream exactly as the original trainer did (time
  first, then coordinate noise), so coordinate-only runs are unchanged.
* :class:`JointCoordinateAtomObjective` is Phase 4: the same coordinate path
  plus the Gumbel-Softmax atom-type path at the same time, scored with
  ``w_coord * MSE + w_atom * CE`` (Eq. 11 for atoms).  Gumbel noise comes
  from its own ``gumbel`` stream.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Protocol

import torch
from torch import nn

try:
    from ..flows.categorical.gumbel_flow import GumbelPathConfig
    from ..flows.coordinate_flow import CoordinateFlow, CoordinatePathConfig
    from ..flows.joint_path import JointCoordinateAtomPath
    from ..models.molecular_generator import ModelState
    from .losses import (
        LossReport,
        LossWeights,
        categorical_cross_entropy,
        combine_losses,
        coordinate_velocity_loss,
    )
except ImportError:  # Support the project's historical top-level import layout.
    from flows.categorical.gumbel_flow import GumbelPathConfig
    from flows.coordinate_flow import CoordinateFlow, CoordinatePathConfig
    from flows.joint_path import JointCoordinateAtomPath
    from models.molecular_generator import ModelState
    from training.losses import (
        LossReport,
        LossWeights,
        categorical_cross_entropy,
        combine_losses,
        coordinate_velocity_loss,
    )


LOSS_REDUCTION = (
    "per term: mean over valid entries within each molecule (coordinates: mean of the "
    "three squared components per atom first), then equal-weight mean over molecules "
    "with at least one valid entry; epoch values are molecule-weighted means of batch values"
)


# --------------------------------------------
# Batch preparation
# --------------------------------------------

@dataclass
class PreparedBatch:
    """Clean batch fields moved to the training device."""

    coords: torch.Tensor
    atom_mask: torch.Tensor
    atom_counts: torch.Tensor
    pair_mask: torch.Tensor | None
    atom_types: torch.Tensor | None = None

    @property
    def size(self) -> int:
        return int(self.coords.shape[0])


def _prepare_structure(batch: Mapping[str, Any], device: torch.device) -> PreparedBatch:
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
    return PreparedBatch(coords, atom_mask, atom_counts, pair_mask)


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


def _prediction_field(prediction: Any, name: str, shape: tuple[int, ...]) -> torch.Tensor:
    value = getattr(prediction, name, None)
    if value is None:
        raise TypeError(f"model output must expose {name}")
    if tuple(value.shape) != shape:
        raise ValueError(f"model {name} must have shape {shape}, got {tuple(value.shape)}")
    return value


# --------------------------------------------
# Objective interface
# --------------------------------------------

class TrainingObjective(Protocol):
    """What the trainer needs from an objective."""

    name: str
    streams: tuple[str, ...]
    terms: tuple[str, ...]

    def prepare_batch(self, batch: Mapping[str, Any], device: torch.device) -> PreparedBatch: ...

    def loss(
        self, model: nn.Module, batch: PreparedBatch, generators: Mapping[str, torch.Generator]
    ) -> LossReport: ...

    def metadata(self) -> dict[str, Any]: ...


class CoordinateObjective:
    """Phase 2: coordinate velocity MSE with zero categorical placeholders."""

    name = "coordinate_velocity_mse"
    streams = ("coordinate",)
    terms = ("coord",)

    def __init__(self, coordinate_config: CoordinatePathConfig | None = None):
        self.flow = CoordinateFlow(coordinate_config)
        self.weights = LossWeights(coord=1.0)

    def prepare_batch(self, batch: Mapping[str, Any], device: torch.device) -> PreparedBatch:
        return _prepare_structure(batch, device)

    def loss(
        self, model: nn.Module, batch: PreparedBatch, generators: Mapping[str, torch.Generator]
    ) -> LossReport:
        generator = generators["coordinate"]
        coords, atom_mask = batch.coords, batch.atom_mask
        time = torch.rand((batch.size,), device=coords.device, dtype=coords.dtype, generator=generator)
        noise = self.flow.sample_noise(atom_mask, dtype=coords.dtype, generator=generator)
        coords_t = self.flow.interpolate(noise, coords, time, atom_mask)
        target = self.flow.target_velocity(noise, coords, atom_mask)
        state = coordinate_only_model_state(model, coords_t, atom_mask, batch.atom_counts, batch.pair_mask)
        velocity = _prediction_field(model(state, time), "coord_velocity", tuple(coords.shape))
        coord = coordinate_velocity_loss(velocity, target, atom_mask)
        return combine_losses(
            self.weights, coord=coord, molecules=batch.size, valid_atoms=int(atom_mask.sum())
        )

    def metadata(self) -> dict[str, Any]:
        # Keys and values match checkpoints written before objectives existed.
        return {
            "coordinate_path_config": asdict(self.flow.config),
            "objective": self.name,
            "model_inputs": ["coords", "time", "atom_mask", "pair_mask", "atom_counts"],
            "categorical_inputs": "zero-valued placeholders; no ground-truth atom/charge/bond labels",
        }


class JointCoordinateAtomObjective:
    """Phase 4: coordinates and atom types from the same EGNN at a shared time.

    ``L_total = w_coord * L_coord + w_atom * L_atom`` where ``L_coord`` is the
    coordinate-velocity MSE and ``L_atom`` the Eq. 11 cross-entropy of the
    clean atom class against ``softmax(atom_logits)``.
    """

    name = "joint_coordinate_atom"
    streams = ("coordinate", "gumbel")
    terms = ("coord", "atom")

    def __init__(
        self,
        coordinate_config: CoordinatePathConfig | None = None,
        gumbel_config: GumbelPathConfig | None = None,
        weights: LossWeights | None = None,
    ):
        self.path = JointCoordinateAtomPath(coordinate_config, gumbel_config)
        self.weights = weights or LossWeights()

    @property
    def gumbel_config(self) -> GumbelPathConfig:
        return self.path.gumbel_config

    def prepare_batch(self, batch: Mapping[str, Any], device: torch.device) -> PreparedBatch:
        prepared = _prepare_structure(batch, device)
        if "atom_types" not in batch:
            raise ValueError("batch is missing required field: atom_types")
        atom_types = batch["atom_types"].to(device=device, dtype=torch.long)
        if atom_types.shape != prepared.atom_mask.shape:
            raise ValueError("batch atom_types must have shape [B,N]")
        real = atom_types[prepared.atom_mask]
        if real.numel() and bool(((real < 0) | (real >= self.path.atom_classes)).any()):
            raise ValueError(f"atom_types on real atoms must be in [0, {self.path.atom_classes})")
        prepared.atom_types = atom_types
        return prepared

    def loss(
        self, model: nn.Module, batch: PreparedBatch, generators: Mapping[str, torch.Generator]
    ) -> LossReport:
        if batch.atom_types is None:
            raise ValueError("joint objective needs atom_types; use prepare_batch")
        noisy = self.path.sample(
            batch.coords,
            batch.atom_types,
            batch.atom_mask,
            batch.atom_counts,
            batch.pair_mask,
            coordinate_generator=generators["coordinate"],
            gumbel_generator=generators["gumbel"],
        )
        prediction = model(noisy.state, noisy.time)
        velocity = _prediction_field(prediction, "coord_velocity", tuple(batch.coords.shape))
        logits = _prediction_field(
            prediction, "atom_logits", (*batch.atom_mask.shape, self.path.atom_classes)
        )
        coord = coordinate_velocity_loss(velocity, noisy.coord_target, batch.atom_mask)
        atom = categorical_cross_entropy(logits, noisy.atom_labels, mask=batch.atom_mask)
        return combine_losses(
            self.weights,
            coord=coord,
            atom=atom,
            molecules=batch.size,
            valid_atoms=int(batch.atom_mask.sum()),
        )

    def metadata(self) -> dict[str, Any]:
        return {
            "coordinate_path_config": asdict(self.path.coordinate_config),
            "gumbel_path_config": self.gumbel_config.to_dict(),
            "loss_weights": self.weights.to_dict(),
            "loss_reduction": LOSS_REDUCTION,
            "objective": self.name,
            "loss_terms": list(self.terms),
            "time_sampling": "t ~ Uniform[0,1] per molecule, shared by coordinates and atom types, "
                             "drawn from the coordinate stream before the coordinate noise",
            "rng_streams": {
                "coordinate": "training time, then centered Gaussian coordinate noise",
                "gumbel": "Eq. 9 Gumbel noise, one K-vector per real atom",
            },
            "model_inputs": ["coords_t", "atom_features_t", "time", "atom_mask", "pair_mask", "atom_counts"],
            "categorical_inputs": "atom features are Eq. 9 Gumbel-Softmax states (no clean labels); "
                                  "charge features absent; bond features zero placeholders",
        }


__all__ = [
    "LOSS_REDUCTION",
    "CoordinateObjective",
    "JointCoordinateAtomObjective",
    "PreparedBatch",
    "TrainingObjective",
    "coordinate_only_model_state",
]
