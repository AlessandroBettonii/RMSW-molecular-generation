"""Centered Gaussian coordinate flow path.

The path follows SemlaFlow's linear coordinate interpolation, with this
project's centered Gaussian prior as its source:

    z ~ N(0, sigma_coord**2 I), x_t = (1 - t) z + t x, v = x - z.

Coordinates use ``[B, N, 3]`` layout and ``atom_mask`` marks real atoms in
``[B, N]``. Padded coordinates are zero at every stage.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch


# --------------------------------------------
# Data Classes
# --------------------------------------------

@dataclass(frozen=True)
class CoordinatePathConfig:
    """Configuration for the centered (mean = 0) Gaussian coordinate prior for noise coordinate generation."""

    # NOTE: use the same sigma_coord prior for both training and generation
    sigma_coord: float = 1.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.sigma_coord) or self.sigma_coord <= 0:
            raise ValueError("sigma_coord must be a finite positive number")

# --------------------------------------------
# Internal functions
# --------------------------------------------

def _validate_mask(coords: torch.Tensor, atom_mask: torch.Tensor) -> None:
    if coords.ndim != 3 or coords.shape[-1] != 3:
        raise ValueError("coords must have shape [B,N,3]")
    if atom_mask.shape != coords.shape[:2] or atom_mask.dtype != torch.bool:
        raise ValueError("atom_mask must be bool with shape [B,N]")
    if atom_mask.device != coords.device:
        raise ValueError("atom_mask and coords must be on the same device")

def _batch_time(time: torch.Tensor | float, coords: torch.Tensor) -> torch.Tensor:
    # generate the tensor of time, if it was given as a float
    time_tensor = torch.as_tensor(time, dtype=coords.dtype, device=coords.device)
    
    # checks
    if time_tensor.ndim == 0:
        time_tensor = time_tensor.expand(coords.shape[0])
    if not bool(torch.isfinite(time_tensor).all()) or bool(((time_tensor < 0) | (time_tensor > 1)).any()):
        raise ValueError("time values must be finite and in [0,1]")
    
    # turn time tensor [B] into [B, 1, 1]: each molecule gets its own interpolation time, 
    # shared across all its atoms and coordinate dimensions.
    return time_tensor[:, None, None]


# --------------------------------------------
# Utilities
# --------------------------------------------

def center_coordinates(coords: torch.Tensor, atom_mask: torch.Tensor) -> torch.Tensor:
    """Center each point cloud over real atoms and zero all padding."""
    _validate_mask(coords, atom_mask)
    # expand the mask to match the coords [B,N,3] dimension => [B,N,1] thanks to unsqueeze(-1)
    # .to(coords.dtype) ensures that broadcasting will work, because bool will turn into float
    mask = atom_mask.unsqueeze(-1).to(coords.dtype)
    
    # Count the real atoms, summing along N dimension => [B,1,1] to broadcast
    count = mask.sum(dim=1, keepdim=True).clamp_min(1)
    
    # Compute the mean coordinate exclugding padding and summing along N
    mean = (coords * mask).sum(dim=1, keepdim=True) / count
    
    # Center the coordinates and eliminate the padded coordinates
    return (coords - mean) * mask


# --------------------------------------------
# Coordinate continuous Flow Matching
# --------------------------------------------

class CoordinateFlow:
    """Convenience API for sampling and constructing the coordinate path.
    Wrapper of the 3 following functions: groups the operations needed to construct the coordinate flow into a single object."""

    def __init__(self, config: CoordinatePathConfig | None = None):
        self.config = config or CoordinatePathConfig()

    # generates the initial noise from which the molecular coordinates will be generated
    def sample_noise(
        self,
        atom_mask: torch.Tensor,
        *,
        dtype: torch.dtype = torch.float32,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        return sample_gaussian_noise(
            atom_mask,
            sigma_coord=self.config.sigma_coord,
            dtype=dtype,
            generator=generator,
        )

    # flow matching path generation
    def interpolate(
        self,
        noise: torch.Tensor,
        clean_coords: torch.Tensor,
        time: torch.Tensor | float,
        atom_mask: torch.Tensor,
    ) -> torch.Tensor:
        return interpolate_coordinates(noise, clean_coords, time, atom_mask)

    def target_velocity(
        self,
        noise: torch.Tensor,
        clean_coords: torch.Tensor,
        atom_mask: torch.Tensor,
    ) -> torch.Tensor:
        return target_velocity(noise, clean_coords, atom_mask)


def sample_gaussian_noise(
    atom_mask: torch.Tensor,
    sigma_coord: float = 1.0,
    *,
    dtype: torch.dtype = torch.float32, # numerical precision
    generator: torch.Generator | None = None, # PyTorch random number generator
) -> torch.Tensor:
    """Sample and center independent Gaussian noise on real atoms.

    The output is ``[B,N,3]`` on the mask's device, with zero-valued padding.
    Centering makes the per-molecule noise components correlated, as required
    for samples in the centered coordinate space.
    """
    if atom_mask.ndim != 2 or atom_mask.dtype != torch.bool:
        raise ValueError("atom_mask must be bool with shape [B,N]")
    if not math.isfinite(sigma_coord) or sigma_coord <= 0:
        raise ValueError("sigma_coord must be a finite positive number")
    
    # sample random gaussian normal noise ...
    raw = torch.randn(
        # raw noise shape is [B, N] of the mask + [3] coordinates => [B,N,3]
        (*atom_mask.shape, 3),
        dtype=dtype,
        device=atom_mask.device,
        generator=generator,
    ) * sigma_coord # ... and scale by sigma
    
    # turn raw independent Gaussian samples into noise whose per-molecule mean is zero.
    # Note: it is done because molecule’s finite set of sampled atom coordinates will usually have a nonzero average
    # even though the gaussian noise distribution is zero mean
    return center_coordinates(raw, atom_mask)


def interpolate_coordinates(
    noise: torch.Tensor,
    clean_coords: torch.Tensor,
    time: torch.Tensor | float,
    atom_mask: torch.Tensor,
) -> torch.Tensor:
    """Linearly interpolate already-centered noise and clean coordinates.

    ``noise`` must come from :func:`sample_gaussian_noise`, and ``clean_coords``
    must be centered during preprocessing. Padding is zeroed on output.
    """
    # checks
    _validate_mask(clean_coords, atom_mask)
    if noise.shape != clean_coords.shape:
        raise ValueError("noise and clean_coords must have the same [B,N,3] shape")
    if noise.device != clean_coords.device or noise.dtype != clean_coords.dtype:
        raise ValueError("noise and clean_coords must have the same device and dtype")
    
    # Prepare the time variable: converts time into a shape compatible with the coordinate tensor.
    time_view = _batch_time(time, clean_coords)
    
    # not needed, just if the functions is called independently.
    #noise = center_coordinates(noise, atom_mask)
    #clean_coords = center_coordinates(clean_coords, atom_mask)
    
    # linear interpolation
    return (
        ((1 - time_view) * noise + time_view * clean_coords) # formula
        * atom_mask.unsqueeze(-1).to(clean_coords.dtype) # mask application
    )


def target_velocity(
    noise: torch.Tensor,
    clean_coords: torch.Tensor,
    atom_mask: torch.Tensor,
) -> torch.Tensor:
    """Return the path velocity for already-centered noise and clean coordinates.

    ``noise`` must come from :func:`sample_gaussian_noise`, and ``clean_coords``
    must be centered during preprocessing. Padding is zeroed on output.
    """
    # checks
    _validate_mask(clean_coords, atom_mask)
    if noise.shape != clean_coords.shape:
        raise ValueError("noise and clean_coords must have the same [B,N,3] shape")
    if noise.device != clean_coords.device or noise.dtype != clean_coords.dtype:
        raise ValueError("noise and clean_coords must have the same device and dtype")
    
    # not needed, just if the functions is called independently.
    #noise = center_coordinates(noise, atom_mask)
    #clean_coords = center_coordinates(clean_coords, atom_mask)
    
    
    # Velocity is the derivative of position with respect to time.
    # Derivative of the linear interpolation function (no time dependency due to linearity)
    return (
        (clean_coords - noise) # formula
        * atom_mask.unsqueeze(-1).to(clean_coords.dtype) # mask application
    )


__all__ = [
    "CoordinateFlow",
    "CoordinatePathConfig",
    "center_coordinates",
    "interpolate_coordinates",
    "sample_gaussian_noise",
    "target_velocity",
]
