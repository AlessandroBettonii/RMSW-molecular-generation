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
    """Configuration for the centered Gaussian coordinate prior."""

    sigma_coord: float = 1.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.sigma_coord) or self.sigma_coord <= 0:
            raise ValueError("sigma_coord must be a finite positive number")


def _validate_mask(coords: torch.Tensor, atom_mask: torch.Tensor) -> None:
    if coords.ndim != 3 or coords.shape[-1] != 3:
        raise ValueError("coords must have shape [B,N,3]")
    if atom_mask.shape != coords.shape[:2] or atom_mask.dtype != torch.bool:
        raise ValueError("atom_mask must be bool with shape [B,N]")
    if atom_mask.device != coords.device:
        raise ValueError("atom_mask and coords must be on the same device")


def center_coordinates(coords: torch.Tensor, atom_mask: torch.Tensor) -> torch.Tensor:
    """Center each point cloud over real atoms and zero all padding."""
    _validate_mask(coords, atom_mask)
    mask = atom_mask.unsqueeze(-1).to(coords.dtype)
    count = mask.sum(dim=1, keepdim=True).clamp_min(1)
    mean = (coords * mask).sum(dim=1, keepdim=True) / count
    return (coords - mean) * mask


def sample_gaussian_noise(
    atom_mask: torch.Tensor,
    sigma_coord: float = 1.0,
    *,
    dtype: torch.dtype = torch.float32,
    generator: torch.Generator | None = None,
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
    raw = torch.randn(
        (*atom_mask.shape, 3),
        dtype=dtype,
        device=atom_mask.device,
        generator=generator,
    ) * sigma_coord
    return center_coordinates(raw, atom_mask)


def _batch_time(time: torch.Tensor | float, coords: torch.Tensor) -> torch.Tensor:
    time_tensor = torch.as_tensor(time, dtype=coords.dtype, device=coords.device)
    if time_tensor.ndim == 0:
        time_tensor = time_tensor.expand(coords.shape[0])
    if time_tensor.shape != (coords.shape[0],):
        raise ValueError("time must be a scalar or have shape [B]")
    if not bool(torch.isfinite(time_tensor).all()) or bool(((time_tensor < 0) | (time_tensor > 1)).any()):
        raise ValueError("time values must be finite and in [0,1]")
    return time_tensor[:, None, None]


def interpolate_coordinates(
    noise: torch.Tensor,
    clean_coords: torch.Tensor,
    time: torch.Tensor | float,
    atom_mask: torch.Tensor,
) -> torch.Tensor:
    """Linearly interpolate centered noise and clean coordinates (Semla path)."""
    _validate_mask(clean_coords, atom_mask)
    if noise.shape != clean_coords.shape:
        raise ValueError("noise and clean_coords must have the same [B,N,3] shape")
    if noise.device != clean_coords.device or noise.dtype != clean_coords.dtype:
        raise ValueError("noise and clean_coords must have the same device and dtype")
    time_view = _batch_time(time, clean_coords)
    noise = center_coordinates(noise, atom_mask)
    clean_coords = center_coordinates(clean_coords, atom_mask)
    return ((1 - time_view) * noise + time_view * clean_coords) * atom_mask.unsqueeze(-1).to(clean_coords.dtype)


def target_velocity(
    noise: torch.Tensor,
    clean_coords: torch.Tensor,
    atom_mask: torch.Tensor,
) -> torch.Tensor:
    """Return the constant velocity of the linear noise-to-data path."""
    _validate_mask(clean_coords, atom_mask)
    if noise.shape != clean_coords.shape:
        raise ValueError("noise and clean_coords must have the same [B,N,3] shape")
    if noise.device != clean_coords.device or noise.dtype != clean_coords.dtype:
        raise ValueError("noise and clean_coords must have the same device and dtype")
    noise = center_coordinates(noise, atom_mask)
    clean_coords = center_coordinates(clean_coords, atom_mask)
    return center_coordinates(clean_coords - noise, atom_mask)


class CoordinateFlow:
    """Convenience API for sampling and constructing the coordinate path."""

    def __init__(self, config: CoordinatePathConfig | None = None):
        self.config = config or CoordinatePathConfig()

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


__all__ = [
    "CoordinateFlow",
    "CoordinatePathConfig",
    "center_coordinates",
    "interpolate_coordinates",
    "sample_gaussian_noise",
    "target_velocity",
]
