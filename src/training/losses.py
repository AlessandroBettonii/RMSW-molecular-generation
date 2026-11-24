"""Masked, per-molecule loss reductions for enabled modalities.

Every term is reduced the same way: first over the valid entries of each
molecule, then as an equal-weight mean over the molecules that have at least
one valid entry.  ``per_molecule_*`` helpers expose the first stage so that
evaluation code can bin losses (for example by time) without re-implementing
the reduction.  :class:`LossWeights` and :func:`combine_losses` build the
``L_total = w_coord L_coord + w_atom L_atom + w_charge L_charge + w_bond L_bond``
combination of the implementation plan and return a :class:`LossReport`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math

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
) -> LossReport:
    """Weight the enabled terms into ``total`` and return a :class:`LossReport`."""
    terms = {"coord": coord, "atom": atom, "charge": charge, "bond": bond}
    enabled = [(name, value) for name, value in terms.items() if value is not None]
    if not enabled:
        raise ValueError("at least one loss term must be provided")
    total = None
    for name, value in enabled:
        if value.ndim != 0:
            raise ValueError(f"loss term {name} must be a scalar tensor")
        weighted = getattr(weights, name) * value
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


def coordinate_velocity_loss(
    predicted_velocity: torch.Tensor,
    target_velocity: torch.Tensor,
    atom_mask: torch.Tensor,
) -> torch.Tensor:
    """Return the masked coordinate velocity prediction loss."""
    if predicted_velocity.ndim != 3 or predicted_velocity.shape[-1] != 3:
        raise ValueError("coordinate velocities must have shape [B,N,3]")
    if atom_mask.shape != predicted_velocity.shape[:2]:
        raise ValueError("atom_mask must have shape [B,N]")
    
    return mse(predicted_velocity, target_velocity, mask=atom_mask)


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
    "LOSS_TERMS",
    "LossReport",
    "LossWeights",
    "categorical_cross_entropy",
    "combine_losses",
    "coordinate_velocity_loss",
    "mse",
    "per_molecule_cross_entropy",
    "per_molecule_mse",
]
