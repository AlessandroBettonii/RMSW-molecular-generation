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
* :class:`JointMolecularObjective` is Phase 5: Phase 4 plus formal charges
  and undirected bonds on the same Gumbel-Softmax path, scored with four
  Eq. 11 / MSE terms.  Charges and bonds draw from their own
  ``charge_gumbel`` and ``bond_gumbel`` streams, so the coordinate and atom
  draws are bitwise identical to Phase 4's at the same seeds.
* :class:`JointMolecularFisherObjective` is the Fisher-Flow run 1 sibling of
  :class:`JointMolecularObjective`: the same four fields, coordinate path,
  cross-entropy terms and reduction, with the three categorical fields on the
  Fisher-Rao sphere geodesic (endpoint parameterization).  Its categorical
  draws come from ``fisher``, ``charge_fisher`` and ``bond_fisher``; the
  coordinate stream is drawn exactly as in Phase 5.

The joint objectives accept an optional :class:`training.losses.LossTimeWeighting`.
It is off by default.  When it is on, it reweights ``total`` per molecule by
its time and records ``loss_time_weighting`` in the checkpoint.  The reported
per-term values stay unweighted.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Protocol

import torch
from torch import nn

try:
    from ..flows.categorical.fisher_rao_flow import FisherPathConfig
    from ..flows.categorical.gumbel_flow import GumbelPathConfig
    from ..flows.coordinate_flow import CoordinateFlow, CoordinatePathConfig
    from ..flows.joint_path import (
        JointCoordinateAtomPath,
        JointMolecularFisherPath,
        JointMolecularPath,
        default_pair_mask,
    )
    from ..models.molecular_generator import ModelState
    from .losses import (
        LossReport,
        LossTimeWeighting,
        LossWeights,
        combine_losses,
        coordinate_velocity_loss,
        per_molecule_coordinate_velocity_loss,
        per_molecule_cross_entropy,
        reduce_terms,
    )
except ImportError:  # Support the project's historical top-level import layout.
    from flows.categorical.fisher_rao_flow import FisherPathConfig
    from flows.categorical.gumbel_flow import GumbelPathConfig
    from flows.coordinate_flow import CoordinateFlow, CoordinatePathConfig
    from flows.joint_path import (
        JointCoordinateAtomPath,
        JointMolecularFisherPath,
        JointMolecularPath,
        default_pair_mask,
    )
    from models.molecular_generator import ModelState
    from training.losses import (
        LossReport,
        LossTimeWeighting,
        LossWeights,
        combine_losses,
        coordinate_velocity_loss,
        per_molecule_coordinate_velocity_loss,
        per_molecule_cross_entropy,
        reduce_terms,
    )


LOSS_REDUCTION = (
    "per term: mean over valid entries within each molecule (coordinates: mean of the "
    "three squared components per atom first), then equal-weight mean over molecules "
    "with at least one valid entry; epoch values are molecule-weighted means of batch values"
)


def _time_weighting_metadata(weighting: LossTimeWeighting, reduction: str) -> dict[str, Any]:
    """Metadata for an enabled time weighting; nothing at all when it is off.

    Publishing no key in the default case keeps every existing checkpoint's
    metadata, and therefore its resume check, exactly as before.
    """
    if not weighting.enabled:
        return {"loss_reduction": reduction}
    return {
        "loss_reduction": reduction + "; total only: each molecule's term is multiplied by its "
                          "loss_time_weighting w(t) before the mean over molecules (not renormalized); "
                          "reported per-term values stay unweighted",
        "loss_time_weighting": weighting.to_dict(),
    }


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
    charges: torch.Tensor | None = None
    bonds: torch.Tensor | None = None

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


def _attach_atom_types(prepared: PreparedBatch, batch: Mapping[str, Any], device: torch.device,
                       atom_classes: int) -> None:
    """Move ``atom_types`` onto ``prepared``; real atoms must hold valid class IDs."""
    if "atom_types" not in batch:
        raise ValueError("batch is missing required field: atom_types")
    atom_types = batch["atom_types"].to(device=device, dtype=torch.long)
    if atom_types.shape != prepared.atom_mask.shape:
        raise ValueError("batch atom_types must have shape [B,N]")
    real = atom_types[prepared.atom_mask]
    if real.numel() and bool(((real < 0) | (real >= atom_classes)).any()):
        raise ValueError(f"atom_types on real atoms must be in [0, {atom_classes})")
    prepared.atom_types = atom_types


def _prepare_molecular_batch(
    batch: Mapping[str, Any], device: torch.device, path: JointMolecularPath | JointMolecularFisherPath
) -> PreparedBatch:
    """Four-field batch preparation, shared by the Gumbel and Fisher molecular objectives.

    ``path`` supplies only the class counts.  The label-range and bond-symmetry
    checks live here once, so the two objectives cannot disagree about what a
    valid clean batch is.
    """
    prepared = _prepare_structure(batch, device)
    _attach_atom_types(prepared, batch, device, path.atom_classes)
    missing = [name for name in ("charges", "bonds") if name not in batch]
    if missing:
        raise ValueError(f"batch is missing required fields: {', '.join(missing)}")
    mask = prepared.atom_mask
    charges = batch["charges"].to(device=device, dtype=torch.long)
    if charges.shape != mask.shape:
        raise ValueError("batch charges must have shape [B,N]")
    real = charges[mask]
    if real.numel() and bool(((real < 0) | (real >= path.charge_classes)).any()):
        raise ValueError(f"charges on real atoms must be in [0, {path.charge_classes})")
    bonds = batch["bonds"].to(device=device, dtype=torch.long)
    batch_size, nodes = mask.shape
    if bonds.shape != (batch_size, nodes, nodes):
        raise ValueError("batch bonds must have shape [B,N,N]")
    pair_mask = prepared.pair_mask if prepared.pair_mask is not None else default_pair_mask(mask)
    valid = bonds[pair_mask]
    if valid.numel() and bool(((valid < 0) | (valid >= path.bond_classes)).any()):
        raise ValueError(f"bonds on valid pairs must be in [0, {path.bond_classes})")
    # The batcher densifies bonds symmetrically, so an asymmetric clean label
    # matrix is a data-layer regression: catch it here, at the boundary.
    on_pairs = torch.where(pair_mask, bonds, torch.zeros_like(bonds))
    if not torch.equal(on_pairs, on_pairs.transpose(1, 2)):
        raise ValueError("clean bond labels must be symmetric on valid pairs")
    prepared.charges = charges
    prepared.bonds = bonds
    return prepared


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
        time_weighting: LossTimeWeighting | None = None,
    ):
        self.path = JointCoordinateAtomPath(coordinate_config, gumbel_config)
        self.weights = weights or LossWeights()
        self.time_weighting = time_weighting or LossTimeWeighting()

    @property
    def gumbel_config(self) -> GumbelPathConfig:
        return self.path.gumbel_config

    def prepare_batch(self, batch: Mapping[str, Any], device: torch.device) -> PreparedBatch:
        prepared = _prepare_structure(batch, device)
        _attach_atom_types(prepared, batch, device, self.path.atom_classes)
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
        terms, objective_terms = reduce_terms(
            {
                "coord": per_molecule_coordinate_velocity_loss(velocity, noisy.coord_target, batch.atom_mask),
                "atom": per_molecule_cross_entropy(logits, noisy.atom_labels, mask=batch.atom_mask),
            },
            noisy.time,
            self.time_weighting,
        )
        return combine_losses(
            self.weights,
            **terms,
            objective_terms=objective_terms,
            molecules=batch.size,
            valid_atoms=int(batch.atom_mask.sum()),
        )

    def metadata(self) -> dict[str, Any]:
        return {
            "coordinate_path_config": asdict(self.path.coordinate_config),
            "gumbel_path_config": self.gumbel_config.to_dict(),
            "loss_weights": self.weights.to_dict(),
            **_time_weighting_metadata(self.time_weighting, LOSS_REDUCTION),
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


class JointMolecularObjective:
    """Phase 5: coordinates, atom types, formal charges and bonds at a shared time.

    ``L_total = w_coord L_coord + w_atom L_atom + w_charge L_charge + w_bond L_bond``.
    The three categorical terms are the Eq. 11 cross-entropy of the clean
    class against ``softmax(logits)``: atoms and charges over real atoms,
    bonds over the canonical upper triangle, so each unordered pair counts
    exactly once and a one-atom molecule contributes no bond term.  The
    bond-term denominator is ``LossReport.valid_pairs``.

    No class weighting inside any term: the 88 % ``NO_BOND`` imbalance is
    reported by class-resolved diagnostics, not hidden by a weight (see
    ``md/PHASE5_PLAN.md`` §7).
    """

    name = "joint_coordinate_atom_charge_bond"
    streams = ("coordinate", "gumbel", "charge_gumbel", "bond_gumbel")
    terms = ("coord", "atom", "charge", "bond")

    def __init__(
        self,
        coordinate_config: CoordinatePathConfig | None = None,
        gumbel_config: GumbelPathConfig | None = None,
        weights: LossWeights | None = None,
        time_weighting: LossTimeWeighting | None = None,
    ):
        self.path = JointMolecularPath(coordinate_config, gumbel_config)
        self.weights = weights or LossWeights()
        self.time_weighting = time_weighting or LossTimeWeighting()

    @property
    def gumbel_config(self) -> GumbelPathConfig:
        return self.path.gumbel_config

    def prepare_batch(self, batch: Mapping[str, Any], device: torch.device) -> PreparedBatch:
        return _prepare_molecular_batch(batch, device, self.path)

    def loss(
        self, model: nn.Module, batch: PreparedBatch, generators: Mapping[str, torch.Generator]
    ) -> LossReport:
        if batch.atom_types is None or batch.charges is None or batch.bonds is None:
            raise ValueError("joint molecular objective needs atom_types, charges and bonds; use prepare_batch")
        noisy = self.path.sample(
            batch.coords,
            batch.atom_types,
            batch.charges,
            batch.bonds,
            batch.atom_mask,
            batch.atom_counts,
            batch.pair_mask,
            coordinate_generator=generators["coordinate"],
            gumbel_generator=generators["gumbel"],
            charge_generator=generators["charge_gumbel"],
            bond_generator=generators["bond_gumbel"],
        )
        assert noisy.upper_mask is not None and noisy.charge_labels is not None and noisy.bond_labels is not None
        prediction = model(noisy.state, noisy.time)
        mask = batch.atom_mask
        batch_size, nodes = mask.shape
        velocity = _prediction_field(prediction, "coord_velocity", tuple(batch.coords.shape))
        atom_logits = _prediction_field(prediction, "atom_logits", (batch_size, nodes, self.path.atom_classes))
        charge_logits = _prediction_field(prediction, "charge_logits",
                                          (batch_size, nodes, self.path.charge_classes))
        bond_logits = _prediction_field(prediction, "bond_logits",
                                        (batch_size, nodes, nodes, self.path.bond_classes))
        if not torch.allclose(bond_logits, bond_logits.transpose(1, 2)):
            raise ValueError("bond logits must be symmetric across atom pairs")
        upper = noisy.upper_mask
        terms, objective_terms = reduce_terms(
            {
                "coord": per_molecule_coordinate_velocity_loss(velocity, noisy.coord_target, mask),
                "atom": per_molecule_cross_entropy(atom_logits, noisy.atom_labels, mask=mask),
                "charge": per_molecule_cross_entropy(charge_logits, noisy.charge_labels, mask=mask),
                "bond": per_molecule_cross_entropy(bond_logits, noisy.bond_labels, mask=upper),
            },
            noisy.time,
            self.time_weighting,
        )
        return combine_losses(
            self.weights,
            **terms,
            objective_terms=objective_terms,
            molecules=batch.size,
            valid_atoms=int(mask.sum()),
            valid_pairs=int(upper.sum()),
        )

    def metadata(self) -> dict[str, Any]:
        return {
            "coordinate_path_config": asdict(self.path.coordinate_config),
            "gumbel_path_config": self.gumbel_config.to_dict(),
            "loss_weights": self.weights.to_dict(),
            **_time_weighting_metadata(
                self.time_weighting,
                LOSS_REDUCTION + "; bonds: canonical upper-triangle pairs i < j, each counted once",
            ),
            "objective": self.name,
            "loss_terms": list(self.terms),
            "time_sampling": "t ~ Uniform[0,1] per molecule, shared by all four fields, "
                             "drawn from the coordinate stream before the coordinate noise",
            "rng_streams": {
                "coordinate": "training time, then centered Gaussian coordinate noise",
                "gumbel": "Eq. 9 Gumbel noise for atom types, one K=5 vector per real atom (as in Phase 4)",
                "charge_gumbel": "Eq. 9 Gumbel noise for formal charges, one K=3 vector per real atom",
                "bond_gumbel": "Eq. 9 Gumbel noise for bonds, one K=5 vector per canonical pair i < j, "
                               "mirrored to (j, i)",
            },
            "model_inputs": ["coords_t", "atom_features_t", "charge_features_t", "bond_features_t", "time",
                             "atom_mask", "pair_mask", "atom_counts"],
            "categorical_inputs": "atom, charge and bond features are Eq. 9 Gumbel-Softmax states "
                                  "(no clean labels); bond states are bitwise symmetric with a zero diagonal",
        }


class JointMolecularFisherObjective:
    """Fisher-Flow run 1: Phase 5's four fields with the categorical path replaced.

    Everything but the categorical path is :class:`JointMolecularObjective`'s:
    the coordinate path and its stream, the batch preparation (shared helper),
    the four ``per_molecule_*`` terms (bonds over the canonical upper
    triangle), ``reduce_terms`` and ``combine_losses``.  Under the endpoint
    parameterization (Fisher-Flow App. F.6) the categorical terms are the same
    cross-entropy of the clean class against ``softmax(logits)``; only the
    state the network reads differs (``p = x_t**2`` on the Fisher-Rao sphere
    geodesic instead of the Eq. 9 Gumbel-Softmax state).  No logit clamp in the
    loss: ``FisherPathConfig.logit_clamp`` is a sampling-time setting
    (``md/FISHER_FLOW_IMPLEMENTATION.md`` §17.4.1 item 4).

    ``metadata()`` publishes ``fisher_path_config`` and never
    ``gumbel_path_config``, so a resume across the two paths is refused in
    both directions (§18.2).
    """

    name = "joint_coordinate_atom_charge_bond_fisher"
    streams = ("coordinate", "fisher", "charge_fisher", "bond_fisher")
    terms = ("coord", "atom", "charge", "bond")

    def __init__(
        self,
        coordinate_config: CoordinatePathConfig | None = None,
        fisher_config: FisherPathConfig | None = None,
        weights: LossWeights | None = None,
        time_weighting: LossTimeWeighting | None = None,
    ):
        self.path = JointMolecularFisherPath(coordinate_config, fisher_config)
        self.weights = weights or LossWeights()
        self.time_weighting = time_weighting or LossTimeWeighting()

    @property
    def fisher_config(self) -> FisherPathConfig:
        return self.path.fisher_config

    def prepare_batch(self, batch: Mapping[str, Any], device: torch.device) -> PreparedBatch:
        return _prepare_molecular_batch(batch, device, self.path)

    def loss(
        self, model: nn.Module, batch: PreparedBatch, generators: Mapping[str, torch.Generator]
    ) -> LossReport:
        if batch.atom_types is None or batch.charges is None or batch.bonds is None:
            raise ValueError("joint molecular objective needs atom_types, charges and bonds; use prepare_batch")
        noisy = self.path.sample(
            batch.coords,
            batch.atom_types,
            batch.charges,
            batch.bonds,
            batch.atom_mask,
            batch.atom_counts,
            batch.pair_mask,
            coordinate_generator=generators["coordinate"],
            fisher_generator=generators["fisher"],
            charge_fisher_generator=generators["charge_fisher"],
            bond_fisher_generator=generators["bond_fisher"],
        )
        # From here on, verbatim JointMolecularObjective.loss.
        assert noisy.upper_mask is not None and noisy.charge_labels is not None and noisy.bond_labels is not None
        prediction = model(noisy.state, noisy.time)
        mask = batch.atom_mask
        batch_size, nodes = mask.shape
        velocity = _prediction_field(prediction, "coord_velocity", tuple(batch.coords.shape))
        atom_logits = _prediction_field(prediction, "atom_logits", (batch_size, nodes, self.path.atom_classes))
        charge_logits = _prediction_field(prediction, "charge_logits",
                                          (batch_size, nodes, self.path.charge_classes))
        bond_logits = _prediction_field(prediction, "bond_logits",
                                        (batch_size, nodes, nodes, self.path.bond_classes))
        if not torch.allclose(bond_logits, bond_logits.transpose(1, 2)):
            raise ValueError("bond logits must be symmetric across atom pairs")
        upper = noisy.upper_mask
        terms, objective_terms = reduce_terms(
            {
                "coord": per_molecule_coordinate_velocity_loss(velocity, noisy.coord_target, mask),
                "atom": per_molecule_cross_entropy(atom_logits, noisy.atom_labels, mask=mask),
                "charge": per_molecule_cross_entropy(charge_logits, noisy.charge_labels, mask=mask),
                "bond": per_molecule_cross_entropy(bond_logits, noisy.bond_labels, mask=upper),
            },
            noisy.time,
            self.time_weighting,
        )
        return combine_losses(
            self.weights,
            **terms,
            objective_terms=objective_terms,
            molecules=batch.size,
            valid_atoms=int(mask.sum()),
            valid_pairs=int(upper.sum()),
        )

    def metadata(self) -> dict[str, Any]:
        network_input = (
            "p = x_t**2, the simplex image of the sphere state"
            if self.fisher_config.network_input == "simplex"
            else "the sphere state x_t itself"
        )
        prior = self.fisher_config.prior
        return {
            "coordinate_path_config": asdict(self.path.coordinate_config),
            "fisher_path_config": self.fisher_config.to_dict(),
            "loss_weights": self.weights.to_dict(),
            **_time_weighting_metadata(
                self.time_weighting,
                LOSS_REDUCTION + "; bonds: canonical upper-triangle pairs i < j, each counted once",
            ),
            "objective": self.name,
            "loss_terms": list(self.terms),
            "time_sampling": "t ~ Uniform[0,1] per molecule, shared by all four fields, "
                             "drawn from the coordinate stream before the coordinate noise",
            "rng_streams": {
                "coordinate": "training time, then centered Gaussian coordinate noise (as in Phase 5)",
                "fisher": f"Fisher prior x_0 ({prior}) for atom types, one K=5 draw per real atom",
                "charge_fisher": f"Fisher prior x_0 ({prior}) for formal charges, one K=3 draw per real atom",
                "bond_fisher": f"Fisher prior x_0 ({prior}) for bonds, one K=5 draw per canonical pair i < j, "
                               "mirrored to (j, i)",
            },
            "model_inputs": ["coords_t", "atom_features_t", "charge_features_t", "bond_features_t", "time",
                             "atom_mask", "pair_mask", "atom_counts"],
            "categorical_inputs": "atom, charge and bond features are Fisher-Rao sphere geodesic states "
                                  "from x_0 to the one-hot vertex, read as " + network_input
                                  + " (no clean labels); bond states are bitwise symmetric with a zero diagonal",
        }


__all__ = [
    "LOSS_REDUCTION",
    "CoordinateObjective",
    "JointCoordinateAtomObjective",
    "JointMolecularFisherObjective",
    "JointMolecularObjective",
    "PreparedBatch",
    "TrainingObjective",
    "coordinate_only_model_state",
]
