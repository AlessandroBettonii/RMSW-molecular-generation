"""Masked, per-molecule loss reductions for enabled modalities.

Every term is reduced the same way: first over the valid entries of each
molecule, then as an equal-weight mean over the molecules that have at least
one valid entry.  ``per_molecule_*`` helpers expose the first stage so that
evaluation code can bin losses (for example by time) without re-implementing
the reduction.  :class:`LossWeights` and :func:`combine_losses` build the
``L_total = w_coord L_coord + w_atom L_atom + w_charge L_charge + w_bond L_bond``
combination of the implementation plan and return a :class:`LossReport`.

:class:`LossTimeWeighting` optionally weights each molecule's contribution by
a function of its flow time before the mean over molecules.  It changes only
``total`` (the optimized objective); the reported per-term values stay the
unweighted means, so they remain comparable across runs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Mapping

import torch


LOSS_TERMS = ("coord", "atom", "charge", "bond")


# --------------------------------------------
# Loss composition
# --------------------------------------------

@dataclass(frozen=True)
class LossWeights:
    """Explicit weights of the total objective; stored in every checkpoint.

    The plan asks for logged, unweighted terms to begin with, so every weight
    defaults to ``1.0``.  Weights of terms that a phase does not train are
    recorded but have no effect.
    """

    coord: float = 1.0
    atom: float = 1.0
    charge: float = 1.0
    bond: float = 1.0

    def __post_init__(self) -> None:
        for name in LOSS_TERMS:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"loss weight {name} must be a number")
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"loss weight {name} must be finite and non-negative")

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


TIME_WEIGHTINGS = ("none", "flowmol")
COORD_FRAMES = ("endpoint", "velocity")


@dataclass(frozen=True)
class LossTimeWeighting:
    """Per-molecule weight of every loss term as a function of the shared time ``t``.

    ``kind="none"`` (the default) is the project's unweighted objective, and
    leaves every existing run, checkpoint and manifest unchanged.

    ``kind="flowmol"`` is the released Fisher-Flow QM9 objective
    (olsdavis/fisher-flow@8102f85, ``MoleculeModule`` with
    ``time_weighted_loss: true``, inherited from FlowMol):
    ``w(t) = clamp(alpha_t / (1 - alpha_t), clamp_min, clamp_max)`` with the
    linear schedule ``alpha_t = t`` and upstream's bounds ``0.05`` and ``1.5``.
    Upstream multiplies each atom's or bond's loss by its molecule's ``w(t)``
    and takes a plain mean, without dividing by the weights.  This class
    keeps the project's reduction: per-molecule mean first, then a plain mean
    over molecules of ``w(t_b) * L_b``.  A non-identity schedule would need
    ``alpha_t`` in place of ``t``.  Upstream draws it from its interpolant
    scheduler, and only the linear one is implemented here.

    ``coord_frame`` says how the coordinate term is weighted.  It is needed
    because upstream regresses the clean endpoint ``||x1_hat - x1||^2`` while
    this project regresses the velocity.  Under ``x_t = (1-t) z + t x`` the
    two errors are exactly related by ``x1_hat - x1 = (1-t)(v_hat - v)``.
    ``"endpoint"`` therefore multiplies the velocity MSE by ``(1-t)^2 w(t)``,
    which is upstream's coordinate term exactly.  ``"velocity"`` applies
    ``w(t)`` to the velocity MSE as it stands.  The categorical terms are the
    same clean-class cross-entropy in both codebases, so they take ``w(t)``
    unchanged.
    """

    kind: str = "none"
    clamp_min: float = 0.05
    clamp_max: float = 1.5
    coord_frame: str = "endpoint"

    def __post_init__(self) -> None:
        if self.kind not in TIME_WEIGHTINGS:
            raise ValueError(f"time weighting kind must be one of {TIME_WEIGHTINGS}, got {self.kind!r}")
        if self.coord_frame not in COORD_FRAMES:
            raise ValueError(f"coord_frame must be one of {COORD_FRAMES}, got {self.coord_frame!r}")
        for name in ("clamp_min", "clamp_max"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        if not 0 <= self.clamp_min <= self.clamp_max:
            raise ValueError("time weighting bounds must satisfy 0 <= clamp_min <= clamp_max")
        defaults = {name: field.default for name, field in self.__dataclass_fields__.items()}
        if self.kind == "none" and asdict(self) != defaults:
            raise ValueError("time weighting bounds and coord_frame only apply to kind='flowmol'")

    @property
    def enabled(self) -> bool:
        return self.kind != "none"

    def to_dict(self) -> dict[str, float | str]:
        return asdict(self)

    def weights(self, time: torch.Tensor, term: str) -> torch.Tensor:
        """``[B]`` weight of each molecule's ``term`` at its time ``t`` in ``[0, 1]``."""
        if term not in LOSS_TERMS:
            raise ValueError(f"unknown loss term {term!r}")
        time = time.detach()
        if not self.enabled:
            return torch.ones_like(time)
        # t = 1 gives inf, which the upper clamp maps to clamp_max; no NaN is possible.
        weight = (time / (1 - time)).clamp(min=self.clamp_min, max=self.clamp_max)
        if term == "coord" and self.coord_frame == "endpoint":
            weight = weight * (1 - time).square()
        return weight


@dataclass
class LossReport:
    """Per-term losses of one batch, their weighted total, and valid counts.

    A term is ``None`` when the objective does not train that modality.
    ``valid_pairs`` counts canonical upper-triangle pairs, so it is zero
    until bonds are trained; one-atom molecules never contribute a bond term.
    """

    total: torch.Tensor
    coord: torch.Tensor | None = None
    atom: torch.Tensor | None = None
    charge: torch.Tensor | None = None
    bond: torch.Tensor | None = None
    molecules: int = 0
    valid_atoms: int = 0
    valid_pairs: int = 0

    @property
    def enabled_terms(self) -> tuple[str, ...]:
        return tuple(name for name in LOSS_TERMS if getattr(self, name) is not None)

    def as_floats(self) -> dict[str, float]:
        """Detached float values of the enabled terms and of ``total``."""
        values = {name: float(getattr(self, name).detach()) for name in self.enabled_terms}
        values["total"] = float(self.total.detach())
        return values


def combine_losses(
    weights: LossWeights,
    *,
    molecules: int,
    valid_atoms: int,
    valid_pairs: int = 0,
    coord: torch.Tensor | None = None,
    atom: torch.Tensor | None = None,
    charge: torch.Tensor | None = None,
    bond: torch.Tensor | None = None,
    objective_terms: Mapping[str, torch.Tensor] | None = None,
) -> LossReport:
    """Weight the enabled terms into ``total`` and return a :class:`LossReport`.

    ``objective_terms``, when given, holds one time-weighted scalar per
    enabled term (see :func:`reduce_terms`).  ``total`` is then built from
    those, while the report keeps the unweighted ``coord``/``atom``/... values,
    so ``total`` no longer equals the weighted sum of the reported terms.
    """
    terms = {"coord": coord, "atom": atom, "charge": charge, "bond": bond}
    enabled = [(name, value) for name, value in terms.items() if value is not None]
    if not enabled:
        raise ValueError("at least one loss term must be provided")
    if objective_terms is not None and set(objective_terms) != {name for name, _ in enabled}:
        raise ValueError("objective_terms must hold exactly the enabled loss terms")
    total = None
    for name, value in enabled:
        if value.ndim != 0:
            raise ValueError(f"loss term {name} must be a scalar tensor")
        optimized = value if objective_terms is None else objective_terms[name]
        if optimized.ndim != 0:
            raise ValueError(f"objective term {name} must be a scalar tensor")
        weighted = getattr(weights, name) * optimized
        total = weighted if total is None else total + weighted
    assert total is not None
    return LossReport(
        total=total,
        coord=coord,
        atom=atom,
        charge=charge,
        bond=bond,
        molecules=molecules,
        valid_atoms=valid_atoms,
        valid_pairs=valid_pairs,
    )


def _reduce_per_molecule(values: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean of ``values`` over masked entries of each molecule, and which molecules have entries."""
    entry_dims = tuple(range(1, mask.ndim))
    if not entry_dims:
        raise ValueError("mask must include a per-molecule entry dimension")
    counts = mask.to(values.dtype).sum(dim=entry_dims)
    per_molecule = values.sum(dim=entry_dims) / counts.clamp_min(1)
    return per_molecule, counts > 0


def _mean_over_molecules(per_molecule: torch.Tensor, has_entries: torch.Tensor) -> torch.Tensor:
    if not bool(has_entries.any()):
        # A batch with no valid entries (e.g. only one-atom molecules for
        # bonds) has no loss contribution.
        return per_molecule.new_zeros(())
    return per_molecule[has_entries].mean()


def time_weighted_mean(
    per_molecule: torch.Tensor, has_entries: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    """Plain mean over molecules with entries of ``weights * per_molecule``.

    It is not normalized by the weights, matching upstream.
    """
    if weights.shape != per_molecule.shape:
        raise ValueError("weights must have one value per molecule")
    return _mean_over_molecules(weights.to(per_molecule.dtype) * per_molecule, has_entries)


def reduce_terms(
    per_molecule: Mapping[str, tuple[torch.Tensor, torch.Tensor]],
    time: torch.Tensor,
    weighting: LossTimeWeighting,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor] | None]:
    """Second reduction stage for several terms at once.

    Returns the unweighted means, which are reported, and either the
    time-weighted means that build ``total`` or ``None`` when the weighting
    is off.  The unweighted means are computed exactly as
    :func:`mse`/:func:`categorical_cross_entropy` compute them, so with
    ``kind="none"`` the result is bitwise identical to calling those.
    """
    reported = {name: _mean_over_molecules(*pair) for name, pair in per_molecule.items()}
    if not weighting.enabled:
        return reported, None
    if time.ndim != 1:
        raise ValueError("time must have shape [B]")
    optimized = {
        name: time_weighted_mean(values, has_entries, weighting.weights(time, name))
        for name, (values, has_entries) in per_molecule.items()
    }
    return reported, optimized


# --------------------------------------------
# Continuous Linear FM: Coordinates
# --------------------------------------------

def per_molecule_mse(
    predicted: torch.Tensor,
    target: torch.Tensor,
    *,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """First reduction stage of :func:`mse`: ``([B] per-molecule MSE, [B] has entries)``."""
    if predicted.shape != target.shape:
        raise ValueError("predicted and target must have the same shape")
    if predicted.ndim < 2:
        raise ValueError("predicted and target must include batch and entry dimensions")
    if mask.shape != predicted.shape[:-1] or mask.dtype != torch.bool:
        raise ValueError("mask must be bool with shape predicted.shape[:-1]")
    if predicted.device != target.device or predicted.device != mask.device:
        raise ValueError("predicted, target, and mask must be on the same device")

    # Reduce vector components first, so each real atom has equal weight.
    difference = torch.where(
        mask.unsqueeze(-1), predicted - target, torch.zeros_like(predicted)
    )
    squared_error = difference.square().mean(dim=-1)
    return _reduce_per_molecule(squared_error, mask)


def mse(
    predicted: torch.Tensor,
    target: torch.Tensor,
    *,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Compute masked MSE with the MD's per-molecule normalization.

    The mask selects entries before reduction. Any trailing feature dimensions
    (the three velocity components for coordinates) are averaged per entry,
    selected entries are averaged within each molecule, and molecules with at
    least one selected entry are averaged equally.
    """
    return _mean_over_molecules(*per_molecule_mse(predicted, target, mask=mask))


def per_molecule_coordinate_velocity_loss(
    predicted_velocity: torch.Tensor,
    target_velocity: torch.Tensor,
    atom_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """First reduction stage of :func:`coordinate_velocity_loss`."""
    if predicted_velocity.ndim != 3 or predicted_velocity.shape[-1] != 3:
        raise ValueError("coordinate velocities must have shape [B,N,3]")
    if atom_mask.shape != predicted_velocity.shape[:2]:
        raise ValueError("atom_mask must have shape [B,N]")
    return per_molecule_mse(predicted_velocity, target_velocity, mask=atom_mask)


def coordinate_velocity_loss(
    predicted_velocity: torch.Tensor,
    target_velocity: torch.Tensor,
    atom_mask: torch.Tensor,
) -> torch.Tensor:
    """Return the masked coordinate velocity prediction loss."""
    return _mean_over_molecules(
        *per_molecule_coordinate_velocity_loss(predicted_velocity, target_velocity, atom_mask)
    )


# --------------------------------------------
# Gumbel-Softmax FM: Atom types
# --------------------------------------------

def per_molecule_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """First reduction stage of :func:`categorical_cross_entropy`.

    Returns ``([B] mean NLL over masked entries, [B] has entries)``.
    """
    if logits.ndim < 2:
        raise ValueError("logits must have shape [B, ..., K]")
    if labels.shape != logits.shape[:-1]:
        raise ValueError("labels must have shape logits.shape[:-1]")
    if mask.shape != labels.shape or mask.dtype != torch.bool:
        raise ValueError("mask must be bool with shape logits.shape[:-1]")
    if logits.device != labels.device or logits.device != mask.device:
        raise ValueError("logits, labels, and mask must be on the same device")
    if labels.dtype not in (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8):
        raise ValueError("labels must have an integer dtype")

    num_classes = logits.shape[-1]
    real_labels = labels[mask]
    if real_labels.numel() and bool(((real_labels < 0) | (real_labels >= num_classes)).any()):
        raise ValueError(f"labels on masked entries must be in [0, {num_classes})")

    safe_labels = torch.where(mask, labels.long(), torch.zeros_like(labels, dtype=torch.long))
    log_probs = torch.log_softmax(logits, dim=-1)
    nll = -log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    nll = torch.where(mask, nll, torch.zeros_like(nll))
    return _reduce_per_molecule(nll, mask)


def categorical_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Masked clean-class cross-entropy with per-molecule normalization.

    This is the Gumbel-Softmax denoising objective (Tang et al., Eq. 11),
    ``-log <x_theta, e_k>`` with ``x_theta = softmax(logits)``, applied to
    each masked variable.  Entries are averaged within each molecule, then
    molecules with at least one entry are averaged equally (the project's
    reduction; the paper only states the per-token expectation).  Labels
    outside ``mask`` are padding and may hold any value.

    ``logits`` is ``[B, ..., K]``; ``labels`` and ``mask`` are ``[B, ...]``.
    For bonds, pass the canonical upper-triangle mask so each unordered pair
    counts once; a batch of one-atom molecules then has no bond entries and
    contributes zero.
    """
    return _mean_over_molecules(*per_molecule_cross_entropy(logits, labels, mask=mask))


__all__ = [
    "COORD_FRAMES",
    "LOSS_TERMS",
    "TIME_WEIGHTINGS",
    "LossReport",
    "LossTimeWeighting",
    "LossWeights",
    "categorical_cross_entropy",
    "combine_losses",
    "coordinate_velocity_loss",
    "mse",
    "per_molecule_coordinate_velocity_loss",
    "per_molecule_cross_entropy",
    "per_molecule_mse",
    "reduce_terms",
    "time_weighted_mean",
]
