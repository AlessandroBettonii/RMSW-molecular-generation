"""Coordinate-only Euler sampling, kept separate from the EGNN model."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn

try:
    from .coordinate_flow import CoordinateFlow, CoordinatePathConfig, center_coordinates
    from ..models.molecular_generator import ModelState
except ImportError:  # Support the project's historical top-level import layout.
    from flows.coordinate_flow import CoordinateFlow, CoordinatePathConfig, center_coordinates
    from models.molecular_generator import ModelState


# --------------------------------------------
# Data Classes
# --------------------------------------------

@dataclass(frozen=True)
class EulerSamplerConfig:
    """Settings for Euler integration from the centered Gaussian prior."""

    steps: int = 100
    sigma_coord: float = 1.0
    max_atoms: int = 29

    def __post_init__(self) -> None:
        if not isinstance(self.steps, int) or isinstance(self.steps, bool) or self.steps < 1:
            raise ValueError("steps must be a positive integer")
        if not math.isfinite(self.sigma_coord) or self.sigma_coord <= 0:
            raise ValueError("sigma_coord must be finite and positive")
        if not isinstance(self.max_atoms, int) or isinstance(self.max_atoms, bool) or self.max_atoms < 1:
            raise ValueError("max_atoms must be a positive integer")


@dataclass(frozen=True)
class CoordinateSamples:
    """Generated normalized coordinates and their requested atom counts."""

    coords: torch.Tensor
    atom_mask: torch.Tensor
    # number of atoms for each molecule we want to generate.
    atom_counts: torch.Tensor


# --------------------------------------------
# Internal functions
# --------------------------------------------

def _make_state(
    model: nn.Module,
    coords: torch.Tensor,
    atom_mask: torch.Tensor,
    pair_mask: torch.Tensor,
    atom_counts: torch.Tensor,
) -> ModelState:
    config = getattr(model, "config", None)
    atom_dim = int(getattr(config, "atom_feature_dim", 5))
    bond_dim = int(getattr(config, "bond_feature_dim", 5))
    return ModelState(
        coords=coords,
        atom_features=coords.new_zeros((*atom_mask.shape, atom_dim)),
        charge_features=None,
        bond_features=coords.new_zeros((*pair_mask.shape, bond_dim)),
        atom_mask=atom_mask,
        atom_counts=atom_counts,
        pair_mask=pair_mask,
    )


# --------------------------------------------
# Sampler
# --------------------------------------------

# only forward (no backward passes) => gradient tracking is off
@torch.inference_mode()
def sample_coordinates(
    model: nn.Module,
    atom_counts: torch.Tensor,
    *,
    config: EulerSamplerConfig | None = None,
    device: torch.device | str | None = None,
    generator: torch.Generator | None = None,
) -> CoordinateSamples:
    """Sample centered normalized coordinate clouds with explicit Euler steps.

    No atom identities, charges, or bond labels are sampled or passed to the
    model.  ``atom_counts`` determines only the real-atom mask and count
    embedding, matching the coordinate-only training condition.
    """
    if config is None:
        model_config = getattr(model, "config", None)
        config = EulerSamplerConfig(max_atoms=int(getattr(model_config, "max_atoms", 29)))
    if not isinstance(atom_counts, torch.Tensor) or atom_counts.ndim != 1:
        raise ValueError("atom_counts must be a one-dimensional tensor")
    if atom_counts.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
        raise ValueError("atom_counts must have an integer dtype")
    if atom_counts.numel() < 1 or bool((atom_counts < 1).any()):
        raise ValueError("atom_counts must contain at least one positive count")

    device = torch.device(device) if device is not None else next(model.parameters()).device
    
    # number of atoms for each molecule we want to generate.
    counts = atom_counts.to(device=device, dtype=torch.long)
    
    # Determine the maximum permitted number of atoms 
    model_max_atoms = int(getattr(getattr(model, "config", None), "max_atoms", config.max_atoms))
    max_atoms = min(config.max_atoms, model_max_atoms)
    
    # if at least one atom count is greater than the max possible, raise error
    if bool((counts > max_atoms).any()):
        raise ValueError(f"requested atom count exceeds max_atoms={max_atoms}")
    
    n_atoms = int(counts.max().item())
    # Construct the atom mask [N]
    positions = torch.arange(n_atoms, device=device)
    # boolean operation with double broadcastin [1, N] and [M, 1] => [B, N]
    atom_mask = positions[None, :] < counts[:, None]
    # [B, N, 1] and [B, 1, N] => [B, N, N]
    pair_mask = atom_mask[:, :, None] & atom_mask[:, None, :]
    # remove self interactions (diagonal = 0)
    pair_mask &= ~torch.eye(n_atoms, dtype=torch.bool, device=device)[None, :, :]


    if generator is None:
        if device.type not in {"cpu", "cuda"}:
            raise ValueError("coordinate-flow RNG currently supports CPU and CUDA devices")
        generator = torch.Generator(device=device)
        generator.seed()
    
    # initialize the coordinate flow object
    flow = CoordinateFlow(CoordinatePathConfig(sigma_coord=config.sigma_coord))
    
    # sample a [B,N,3] of gaussian noise 
    coords = flow.sample_noise(atom_mask, dtype=torch.float32, generator=generator)
    # for train mode reset
    was_training = model.training
    model.eval()
    
    # integration step size
    dt = 1.0 / config.steps
    
    try:
        for index in range(config.steps):
            # time tensor [B] for each molecule full of index*dt values
            time = torch.full((counts.shape[0],), index * dt, device=device, dtype=coords.dtype)
            # model input state
            state = _make_state(model, coords, atom_mask, pair_mask, counts)
            
            # predict velocity at given time (forward pass)
            prediction = model(state, time)
            velocity = getattr(prediction, "coord_velocity", None)
            if velocity is None or velocity.shape != coords.shape:
                raise TypeError("model output must expose coord_velocity with shape [B,N,3]")
            if not bool(torch.isfinite(velocity).all()):
                raise FloatingPointError(f"non-finite coordinate velocity at Euler step {index}")
            
            # Euler integration step, with centering application at every step
            coords = center_coordinates(coords + dt * velocity, atom_mask)
            if not bool(torch.isfinite(coords).all()):
                raise FloatingPointError(f"non-finite coordinates at Euler step {index}")
    finally:
        model.train(was_training)

    return CoordinateSamples(coords=coords, atom_mask=atom_mask, atom_counts=counts)


__all__ = ["CoordinateSamples", "EulerSamplerConfig", "sample_coordinates"]
