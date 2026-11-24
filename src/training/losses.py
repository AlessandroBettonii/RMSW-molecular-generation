"""Masked, per-molecule loss reductions for enabled modalities."""

import torch


# --------------------------------------------
# Continuous Linear FM: Coordinates
# --------------------------------------------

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
    valid = mask.to(dtype=squared_error.dtype)
    entry_dims = tuple(range(1, mask.ndim))
    if not entry_dims:
        raise ValueError("mask must include a per-molecule entry dimension")

    counts = valid.sum(dim=entry_dims)
    per_molecule = squared_error.sum(dim=entry_dims) / counts.clamp_min(1)
    has_entries = counts > 0
    if not bool(has_entries.any()):
        # A batch with no valid atoms has no loss contribution.
        return predicted.new_zeros(())
    
    return per_molecule[has_entries].mean()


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
    counts once.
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

    entry_dims = tuple(range(1, mask.ndim))
    if not entry_dims:
        raise ValueError("mask must include a per-molecule entry dimension")
    
    counts = mask.to(nll.dtype).sum(dim=entry_dims)
    per_molecule = nll.sum(dim=entry_dims) / counts.clamp_min(1)
    has_entries = counts > 0
    if not bool(has_entries.any()):
        # e.g. a batch of one-atom molecules has no bond pairs.
        return logits.new_zeros(())
    
    return per_molecule[has_entries].mean()


__all__ = ["mse", "coordinate_velocity_loss", "categorical_cross_entropy"]
