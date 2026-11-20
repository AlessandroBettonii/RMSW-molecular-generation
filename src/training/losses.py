"""Masked, per-molecule loss reductions for enabled modalities."""

import torch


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


__all__ = ["mse", "coordinate_velocity_loss"]
