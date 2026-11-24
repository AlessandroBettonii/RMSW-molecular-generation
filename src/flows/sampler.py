"""Euler samplers, kept separate from the EGNN model.

* :func:`sample_coordinates` -- Phase 2, untyped coordinate clouds.
* :func:`sample_molecules` -- Phase 4, coordinates and atom types integrated
  on one time grid with one EGNN call per step.  Coordinates take an Euler
  step along the predicted velocity; atom types take the Gumbel-Softmax
  Algorithm 2 step with ``x_theta = softmax(atom_logits)`` from the same
  call.  Atom types are decoded by argmax at ``t = 1``.

Randomness comes from two named streams: the *coordinate* generator draws
the centered Gaussian prior, and the *categorical* generator draws the
``init="gumbel"`` start (``init="uniform"`` draws nothing).  With the same
coordinate seed, both starts therefore integrate from identical coordinate
noise, which makes the two ``init`` values a paired comparison.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from typing import Any

import torch
from torch import nn

try:
    from .categorical.base import argmax_decode, endpoint_margin, simplex_violation
    from .categorical.gumbel_flow import GumbelPathConfig, GumbelSoftmaxPath
    from .coordinate_flow import CoordinateFlow, CoordinatePathConfig, center_coordinates
    from .joint_path import joint_model_state
    from ..models.molecular_generator import ModelState
except ImportError:  # Support the project's historical top-level import layout.
    from flows.categorical.base import argmax_decode, endpoint_margin, simplex_violation
    from flows.categorical.gumbel_flow import GumbelPathConfig, GumbelSoftmaxPath
    from flows.coordinate_flow import CoordinateFlow, CoordinatePathConfig, center_coordinates
    from flows.joint_path import joint_model_state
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

def _masks_from_counts(
    model: nn.Module, atom_counts: torch.Tensor, config_max_atoms: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Validate requested counts; return ``(counts, atom_mask, pair_mask)`` on ``device``.

    The masks come from the requested counts only, never from a padded width.
    """
    if not isinstance(atom_counts, torch.Tensor) or atom_counts.ndim != 1:
        raise ValueError("atom_counts must be a one-dimensional tensor")
    if atom_counts.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
        raise ValueError("atom_counts must have an integer dtype")
    if atom_counts.numel() < 1 or bool((atom_counts < 1).any()):
        raise ValueError("atom_counts must contain at least one positive count")

    # number of atoms for each molecule we want to generate.
    counts = atom_counts.to(device=device, dtype=torch.long)

    # Determine the maximum permitted number of atoms
    model_max_atoms = int(getattr(getattr(model, "config", None), "max_atoms", config_max_atoms))
    max_atoms = min(config_max_atoms, model_max_atoms)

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
    return counts, atom_mask, pair_mask


def _fresh_generator(device: torch.device) -> torch.Generator:
    if device.type not in {"cpu", "cuda", "mps"}:
        raise ValueError("sampler RNG currently supports CPU, CUDA and MPS devices")
    generator = torch.Generator(device=device)
    generator.seed()
    return generator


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
    device = torch.device(device) if device is not None else next(model.parameters()).device
    counts, atom_mask, pair_mask = _masks_from_counts(model, atom_counts, config.max_atoms, device)
    if generator is None:
        generator = _fresh_generator(device)
    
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


# --------------------------------------------
# Joint coordinate + atom-type sampler (Phase 4)
# --------------------------------------------

@dataclass(frozen=True)
class JointSamplerConfig:
    """One Euler grid ``t_n = n / steps`` for coordinates and atom types.

    ``gumbel`` holds the categorical path and sampler settings (temperature
    schedule, ``beta``, ``SIMPLEXPROJ``, ``init``).  Its ``steps`` must equal
    ``steps`` so that a single grid is recorded; build configs with
    :meth:`build` to override the step count or ``init`` of a checkpoint's
    path configuration.
    """

    steps: int = 100
    sigma_coord: float = 1.0
    max_atoms: int = 29
    gumbel: GumbelPathConfig = field(default_factory=GumbelPathConfig)

    def __post_init__(self) -> None:
        if not isinstance(self.steps, int) or isinstance(self.steps, bool) or self.steps < 1:
            raise ValueError("steps must be a positive integer")
        if not math.isfinite(self.sigma_coord) or self.sigma_coord <= 0:
            raise ValueError("sigma_coord must be finite and positive")
        if not isinstance(self.max_atoms, int) or isinstance(self.max_atoms, bool) or self.max_atoms < 1:
            raise ValueError("max_atoms must be a positive integer")
        if not isinstance(self.gumbel, GumbelPathConfig):
            raise ValueError("gumbel must be a GumbelPathConfig")
        if self.gumbel.steps != self.steps:
            raise ValueError(
                f"gumbel.steps={self.gumbel.steps} must equal steps={self.steps}: coordinates and "
                "categorical variables share one grid (use JointSamplerConfig.build)"
            )

    @classmethod
    def build(
        cls,
        gumbel: GumbelPathConfig | None = None,
        *,
        steps: int | None = None,
        init: str | None = None,
        sigma_coord: float = 1.0,
        max_atoms: int = 29,
    ) -> "JointSamplerConfig":
        """Config from a (checkpoint) path config with an optional step/``init`` override."""
        gumbel = gumbel or GumbelPathConfig()
        steps = gumbel.steps if steps is None else steps
        gumbel = replace(gumbel, steps=steps, init=gumbel.init if init is None else init)
        return cls(steps=steps, sigma_coord=sigma_coord, max_atoms=max_atoms, gumbel=gumbel)

    @property
    def init(self) -> str:
        return self.gumbel.init

    def to_dict(self) -> dict[str, Any]:
        return {
            "steps": self.steps,
            "sigma_coord": self.sigma_coord,
            "max_atoms": self.max_atoms,
            "gumbel": self.gumbel.to_dict(),
            "grid": "t_n = n / steps, n = 0..steps-1, explicit Euler",
        }


@dataclass(frozen=True)
class GeneratedBatch:
    """Sampler output: centered normalized coordinates and decoded atom types.

    ``charges`` and ``bonds`` stay ``None`` until Phase 5 adds those fields.
    Diagnostics cover every Euler step and every real atom.
    """

    coords: torch.Tensor           # [B,N,3] centered, normalized units, zero padding
    atom_types: torch.Tensor       # [B,N] argmax classes, 0 on padding
    atom_mask: torch.Tensor        # [B,N]
    atom_counts: torch.Tensor      # [B] requested counts
    atom_state: torch.Tensor       # [B,N,K] simplex state at t = 1
    atom_margin: torch.Tensor      # [B,N] largest minus second-largest endpoint entry
    init: str                      # categorical start actually used
    steps: int
    projection_activations: int    # SIMPLEXPROJ activations over steps and atoms
    max_projection_shift: float
    max_tangency_error: float      # max |sum_i u_i| over steps and atoms
    min_entry: float               # most negative atom-state entry after any step
    max_sum_error: float           # max |sum_i x_i - 1| after any step
    charges: torch.Tensor | None = None
    bonds: torch.Tensor | None = None

    def diagnostics(self) -> dict[str, Any]:
        return {
            "init": self.init,
            "steps": self.steps,
            "projection_activations": self.projection_activations,
            "max_projection_shift": self.max_projection_shift,
            "max_tangency_error": self.max_tangency_error,
            "min_entry": self.min_entry,
            "max_sum_error": self.max_sum_error,
        }


@torch.inference_mode()
def sample_molecules(
    model: nn.Module,
    atom_counts: torch.Tensor,
    *,
    config: JointSamplerConfig | None = None,
    device: torch.device | str | None = None,
    coordinate_generator: torch.Generator | None = None,
    categorical_generator: torch.Generator | None = None,
) -> GeneratedBatch:
    """Integrate coordinates and atom types jointly from their priors to ``t = 1``.

    Coordinates start from the centered Gaussian prior (``coordinate_generator``)
    and atom types from ``config.init`` (``categorical_generator``, used only by
    ``"gumbel"``).  Each step makes one model call on the current joint state
    and updates both fields from it::

        coords <- center(coords + dt * coord_velocity)
        atoms  <- SIMPLEXPROJ(atoms + dt * u_theta(atoms; softmax(atom_logits)))

    No clean labels enter the model; charges are absent and bonds are zero
    placeholders, as in the Phase 4 training state.  Tangency (Proposition 2),
    simplex membership and zero padding are checked at every step.
    """
    if config is None:
        model_config = getattr(model, "config", None)
        config = JointSamplerConfig(max_atoms=int(getattr(model_config, "max_atoms", 29)))
    device = torch.device(device) if device is not None else next(model.parameters()).device
    counts, atom_mask, pair_mask = _masks_from_counts(model, atom_counts, config.max_atoms, device)
    model_config = getattr(model, "config", None)
    num_classes = int(getattr(model_config, "atom_classes", 5))
    feature_dim = int(getattr(model_config, "atom_feature_dim", num_classes))
    if feature_dim != num_classes:
        raise ValueError("atom_feature_dim must equal atom_classes: the model input is the atom simplex state")
    bond_dim = int(getattr(model_config, "bond_feature_dim", 5))
    if coordinate_generator is None:
        coordinate_generator = _fresh_generator(device)
    if config.init == "gumbel" and categorical_generator is None:
        categorical_generator = _fresh_generator(device)

    flow = CoordinateFlow(CoordinatePathConfig(sigma_coord=config.sigma_coord))
    path = GumbelSoftmaxPath(config.gumbel)
    coords = flow.sample_noise(atom_mask, dtype=torch.float32, generator=coordinate_generator)
    atoms = path.initial_state(atom_mask, num_classes, torch.float32, generator=categorical_generator)

    activations = 0
    max_shift = 0.0
    max_tangency = 0.0
    min_entry = 0.0
    max_sum_error = 0.0
    padding = ~atom_mask
    was_training = model.training
    model.eval()
    dt = 1.0 / config.steps
    try:
        for index in range(config.steps):
            time = torch.full((counts.shape[0],), index * dt, device=device, dtype=coords.dtype)
            state = joint_model_state(coords, atoms, atom_mask, counts, pair_mask, bond_feature_dim=bond_dim)
            prediction = model(state, time)

            velocity = getattr(prediction, "coord_velocity", None)
            if velocity is None or velocity.shape != coords.shape:
                raise TypeError("model output must expose coord_velocity with shape [B,N,3]")
            logits = getattr(prediction, "atom_logits", None)
            if logits is None or logits.shape != atoms.shape:
                raise TypeError(f"model output must expose atom_logits with shape {tuple(atoms.shape)}")
            if not bool(torch.isfinite(velocity[atom_mask]).all()):
                raise FloatingPointError(f"non-finite coordinate velocity at Euler step {index}")
            if not bool(torch.isfinite(logits[atom_mask]).all()):
                raise FloatingPointError(f"non-finite atom logits at Euler step {index}")

            # Both fields advance from the same state at t_n (simultaneous Euler).
            probabilities = torch.softmax(logits.to(atoms.dtype), dim=-1)
            step = path.euler_step(atoms, probabilities, time, dt, atom_mask)
            coords = center_coordinates(coords + dt * velocity, atom_mask)
            atoms = step.state

            if not bool(torch.isfinite(coords).all()):
                raise FloatingPointError(f"non-finite coordinates at Euler step {index}")
            if bool(atoms[padding].any()) or bool(coords[padding].any()):
                raise AssertionError(f"padding became non-zero at Euler step {index}")
            activations += step.projection_activations
            max_shift = max(max_shift, step.max_projection_shift)
            max_tangency = max(max_tangency, float(step.velocity.sum(dim=-1).abs()[atom_mask].max()))
            negative, sum_error = simplex_violation(atoms, atom_mask)
            min_entry = min(min_entry, negative)
            max_sum_error = max(max_sum_error, sum_error)
    finally:
        model.train(was_training)

    return GeneratedBatch(
        coords=coords,
        atom_types=argmax_decode(atoms, atom_mask),
        atom_mask=atom_mask,
        atom_counts=counts,
        atom_state=atoms,
        atom_margin=endpoint_margin(atoms, atom_mask),
        init=config.init,
        steps=config.steps,
        projection_activations=activations,
        max_projection_shift=max_shift,
        max_tangency_error=max_tangency,
        min_entry=min_entry,
        max_sum_error=max_sum_error,
    )


__all__ = [
    "CoordinateSamples",
    "EulerSamplerConfig",
    "GeneratedBatch",
    "JointSamplerConfig",
    "sample_coordinates",
    "sample_molecules",
]
