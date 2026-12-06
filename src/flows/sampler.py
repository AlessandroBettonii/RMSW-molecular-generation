"""Euler samplers, kept separate from the EGNN model.

* :func:`sample_coordinates` -- Phase 2, untyped coordinate clouds.
* :func:`sample_molecules` -- Phase 4/5, coordinates and the enabled
  categorical fields integrated on one time grid with one EGNN call per step.
  Coordinates take an Euler step along the predicted velocity; each
  categorical field takes the Gumbel-Softmax Algorithm 2 step with
  ``x_theta = softmax(logits)`` from the same call, and is decoded by argmax
  at ``t = 1``.  ``JointSamplerConfig.categorical_fields`` selects the fields:
  ``("atom",)`` is Phase 4 exactly; Phase 5 uses ``("atom", "charge", "bond")``.

Randomness comes from named streams: the *coordinate* generator draws the
centered Gaussian prior, and one generator per categorical field draws its
``init="gumbel"`` start (``init="uniform"`` draws nothing) -- the
*categorical* generator for atoms, as in Phase 4, plus *charge* and *bond*
generators.  With the same coordinate seed, both starts integrate from
identical coordinate noise, which makes the two ``init`` values a paired
comparison; with the same atom seed, Phase 5 starts its atoms from Phase 4's.

Bonds are one variable per unordered pair.  The start is drawn on the upper
triangle only, the velocity is computed there, and after every step the
upper triangle is copied to the lower one, so the two directed slots are
bitwise equal at all times and the reverse slot is never updated on its own.

**Fisher-Flow** (``md/FISHER_FLOW_IMPLEMENTATION.md`` §17.4.5): passing a
:class:`FisherSamplerConfig` instead of a :class:`JointSamplerConfig` keeps
the coordinate update, the grid, the one model call per step, the generator
arguments and the bond mirroring, and replaces each categorical field's
start and update.  The start is a draw from ``U(S^{K-1}_+)``; with
``p = softmax(clamp(logits))`` and ``c_n = min(1, 1/(N-n))`` each step is

* ``inference_field="mixture_logs"`` (the default since 2026-12-06,
  ``md/FISHER_FLOW_IMPLEMENTATION.md`` §28.10), map then mix:
  ``x <- renormalize(exp_x(c_n sum_k p_k log_x(e_k)))``;
* ``inference_field="eq28"`` (the paper's Eq. 28), mix then map:
  ``x <- renormalize(exp_x(c_n log_x(sqrt(p))))``.

Both share the grid, the coefficients and the argmax decoder; only the
step direction differs.  The model reads ``p = x**2``;
``GeneratedBatch`` holds the simplex ``p``, so downstream consumers read
probabilities as they do for the Gumbel path.  :class:`JointSamplerConfig`
and the Gumbel branch are unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from typing import Any, Sequence

import torch
from torch import nn

try:
    from .categorical.base import (
        argmax_decode,
        endpoint_margin,
        mirror_upper_triangle,
        simplex_violation,
        upper_pair_mask,
    )
    from .categorical.fisher_rao_flow import FisherPathConfig, FisherRaoPath, to_simplex
    from .categorical.gumbel_flow import GumbelPathConfig, GumbelSoftmaxPath
    from .coordinate_flow import CoordinateFlow, CoordinatePathConfig, center_coordinates
    from .joint_path import joint_model_state
    from ..models.molecular_generator import ModelState
except ImportError:  # Support the project's historical top-level import layout.
    from flows.categorical.base import (
        argmax_decode,
        endpoint_margin,
        mirror_upper_triangle,
        simplex_violation,
        upper_pair_mask,
    )
    from flows.categorical.fisher_rao_flow import FisherPathConfig, FisherRaoPath, to_simplex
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
# Joint coordinate + categorical sampler (Phase 4 and Phase 5)
# --------------------------------------------

CATEGORICAL_FIELDS = ("atom", "charge", "bond")
_LOGIT_NAMES = {"atom": "atom_logits", "charge": "charge_logits", "bond": "bond_logits"}


def check_trained_fields(categorical_fields: Sequence[str], trained_terms: Sequence[str]) -> None:
    """Refuse to sample a categorical field set the checkpoint was not trained on.

    ``trained_terms`` is the checkpoint's ``loss_terms``.  Integrating a head
    that was never trained produces confident garbage, and sampling a Phase 5
    model without its charge and bond states shows it inputs it never saw, so
    the two sets must match exactly.
    """
    trained = tuple(name for name in CATEGORICAL_FIELDS if name in set(trained_terms))
    requested = tuple(name for name in CATEGORICAL_FIELDS if name in set(categorical_fields))
    if trained != requested:
        raise ValueError(
            f"checkpoint trained categorical fields {list(trained)} (loss_terms={list(trained_terms)}), "
            f"but the sampler was asked for {list(requested)}; sample exactly the trained fields"
        )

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
    categorical_fields: tuple[str, ...] = ("atom",)

    def __post_init__(self) -> None:
        if not isinstance(self.steps, int) or isinstance(self.steps, bool) or self.steps < 1:
            raise ValueError("steps must be a positive integer")
        if not math.isfinite(self.sigma_coord) or self.sigma_coord <= 0:
            raise ValueError("sigma_coord must be finite and positive")
        if not isinstance(self.max_atoms, int) or isinstance(self.max_atoms, bool) or self.max_atoms < 1:
            raise ValueError("max_atoms must be a positive integer")
        if not isinstance(self.gumbel, GumbelPathConfig):
            raise ValueError("gumbel must be a GumbelPathConfig")
        fields = tuple(self.categorical_fields)
        unknown = sorted(set(fields) - set(CATEGORICAL_FIELDS))
        if unknown or len(set(fields)) != len(fields) or "atom" not in fields:
            raise ValueError(f"categorical_fields must be distinct names from {CATEGORICAL_FIELDS} "
                             f"and include 'atom', got {fields}")
        # Canonical order, so equal configs compare and serialize equally.
        object.__setattr__(self, "categorical_fields",
                           tuple(name for name in CATEGORICAL_FIELDS if name in fields))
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
        categorical_fields: Sequence[str] = ("atom",),
    ) -> "JointSamplerConfig":
        """Config from a (checkpoint) path config with an optional step/``init`` override.

        ``init`` applies to every categorical field at once: there is one
        ``GumbelPathConfig`` for all of them.
        """
        gumbel = gumbel or GumbelPathConfig()
        steps = gumbel.steps if steps is None else steps
        gumbel = replace(gumbel, steps=steps, init=gumbel.init if init is None else init)
        return cls(steps=steps, sigma_coord=sigma_coord, max_atoms=max_atoms, gumbel=gumbel,
                   categorical_fields=tuple(categorical_fields))

    @property
    def init(self) -> str:
        return self.gumbel.init

    def to_dict(self) -> dict[str, Any]:
        return {
            "steps": self.steps,
            "sigma_coord": self.sigma_coord,
            "max_atoms": self.max_atoms,
            "gumbel": self.gumbel.to_dict(),
            "categorical_fields": list(self.categorical_fields),
            "grid": "t_n = n / steps, n = 0..steps-1, explicit Euler",
        }


# The Fisher start label, as the evaluator names it (FISHER_INITIALIZATIONS):
# there is no Fisher ``init`` knob, the start is a draw from the configured prior.
FISHER_INIT = "uniform_sphere"


@dataclass(frozen=True)
class FisherSamplerConfig:
    """One grid ``t_n = n / steps`` for coordinates and Fisher-Flow categorical fields.

    The Fisher counterpart of :class:`JointSamplerConfig`; ``sample_molecules``
    dispatches on the config type.  ``fisher`` is the checkpoint's
    :class:`FisherPathConfig`, whose ``steps`` must equal ``steps``.  Build
    with :meth:`build` to override the step count or the inference field of
    a checkpoint's configuration: ``inference_field`` is an inference-time
    choice on the same checkpoint (``md/FISHER_FLOW_IMPLEMENTATION.md``
    §12.2, §28.6).
    """

    steps: int = 100
    sigma_coord: float = 1.0
    max_atoms: int = 29
    fisher: FisherPathConfig = field(default_factory=FisherPathConfig)
    categorical_fields: tuple[str, ...] = ("atom",)

    def __post_init__(self) -> None:
        if not isinstance(self.steps, int) or isinstance(self.steps, bool) or self.steps < 1:
            raise ValueError("steps must be a positive integer")
        if not math.isfinite(self.sigma_coord) or self.sigma_coord <= 0:
            raise ValueError("sigma_coord must be finite and positive")
        if not isinstance(self.max_atoms, int) or isinstance(self.max_atoms, bool) or self.max_atoms < 1:
            raise ValueError("max_atoms must be a positive integer")
        if not isinstance(self.fisher, FisherPathConfig):
            raise ValueError("fisher must be a FisherPathConfig")
        fields = tuple(self.categorical_fields)
        unknown = sorted(set(fields) - set(CATEGORICAL_FIELDS))
        if unknown or len(set(fields)) != len(fields) or "atom" not in fields:
            raise ValueError(f"categorical_fields must be distinct names from {CATEGORICAL_FIELDS} "
                             f"and include 'atom', got {fields}")
        object.__setattr__(self, "categorical_fields",
                           tuple(name for name in CATEGORICAL_FIELDS if name in fields))
        if self.fisher.steps != self.steps:
            raise ValueError(
                f"fisher.steps={self.fisher.steps} must equal steps={self.steps}: coordinates and "
                "categorical variables share one grid (use FisherSamplerConfig.build)"
            )

    @classmethod
    def build(
        cls,
        fisher: FisherPathConfig | None = None,
        *,
        steps: int | None = None,
        inference_field: str | None = None,
        sigma_coord: float = 1.0,
        max_atoms: int = 29,
        categorical_fields: Sequence[str] = ("atom",),
    ) -> "FisherSamplerConfig":
        """Config from a (checkpoint) path config with optional step / inference-field overrides."""
        fisher = fisher or FisherPathConfig()
        steps = fisher.steps if steps is None else steps
        fisher = replace(fisher, steps=steps,
                         inference_field=fisher.inference_field if inference_field is None else inference_field)
        return cls(steps=steps, sigma_coord=sigma_coord, max_atoms=max_atoms, fisher=fisher,
                   categorical_fields=tuple(categorical_fields))

    @property
    def init(self) -> str:
        return FISHER_INIT

    @property
    def inference_field(self) -> str:
        return self.fisher.inference_field

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": "fisher",
            "steps": self.steps,
            "sigma_coord": self.sigma_coord,
            "max_atoms": self.max_atoms,
            "fisher": self.fisher.to_dict(),
            "categorical_fields": list(self.categorical_fields),
            "init": self.init,
            "grid": "t_n = n / steps, n = 0..steps-1; coordinates explicit Euler, categorical fields the "
                    "Fisher-Flow step with c_n = min(coefficient_clamp, 1/(steps-n)) from the integer grid",
        }


@dataclass(frozen=True)
class GeneratedBatch:
    """Sampler output: centered normalized coordinates and decoded categorical fields.

    ``charges`` / ``bonds`` and their states and margins are ``None`` unless
    the config enables them.  The flat ``projection_activations`` ...
    ``max_sum_error`` scalars are the *atom* field's, as in Phase 4;
    ``per_field`` holds the same diagnostics for every enabled field.
    Diagnostics cover every Euler step and every variable of the field.

    Under the Fisher path (``path == "fisher"``) the ``*_state`` tensors are
    the simplex ``p = x**2`` of the sphere state, and the flat scalars are
    the sphere analogues: ``projection_activations`` / ``max_projection_shift``
    count the orthant repair (§12.4), ``max_tangency_error`` is *relative*
    (``|<x,u>| / ||u||``, §12.5), ``min_entry`` is the most negative sphere
    entry before the repair, and ``max_sum_error`` is ``|sum p - 1|``.
    ``per_field`` entries carry the Fisher diagnostics of
    :func:`merge_fisher_field_diagnostics`.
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
    charges: torch.Tensor | None = None          # [B,N] argmax charge classes, 0 on padding
    bonds: torch.Tensor | None = None            # [B,N,N] symmetric bond classes, 0 on diagonal/padding
    charge_state: torch.Tensor | None = None     # [B,N,3] simplex state at t = 1
    bond_state: torch.Tensor | None = None       # [B,N,N,5] simplex state at t = 1, bitwise symmetric
    charge_margin: torch.Tensor | None = None    # [B,N]
    bond_margin: torch.Tensor | None = None      # [B,N,N], meaningful on the upper triangle
    per_field: dict[str, dict[str, Any]] = field(default_factory=dict)
    max_bond_asymmetry: float | None = None      # max |x - x^T| of the bond state over steps; must be 0.0
    path: str = "gumbel"                         # "gumbel" or "fisher"

    def diagnostics(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "init": self.init,
            "steps": self.steps,
            "projection_activations": self.projection_activations,
            "max_projection_shift": self.max_projection_shift,
            "max_tangency_error": self.max_tangency_error,
            "min_entry": self.min_entry,
            "max_sum_error": self.max_sum_error,
            "per_field": self.per_field,
            "max_bond_asymmetry": self.max_bond_asymmetry,
        }


def _field_classes(model: nn.Module, fields: Sequence[str]) -> tuple[dict[str, int], int]:
    """Class count per enabled field and the bond feature width; the inputs must be the states."""
    model_config = getattr(model, "config", None)
    num_classes = int(getattr(model_config, "atom_classes", 5))
    feature_dim = int(getattr(model_config, "atom_feature_dim", num_classes))
    if feature_dim != num_classes:
        raise ValueError("atom_feature_dim must equal atom_classes: the model input is the atom simplex state")
    bond_dim = int(getattr(model_config, "bond_feature_dim", 5))
    classes = {"atom": num_classes}
    if "charge" in fields:
        classes["charge"] = int(getattr(model_config, "charge_classes", 3))
        if int(getattr(model_config, "charge_feature_dim", classes["charge"])) != classes["charge"]:
            raise ValueError("charge_feature_dim must equal charge_classes: the model input is the charge state")
    if "bond" in fields:
        classes["bond"] = int(getattr(model_config, "bond_classes", 5))
        if bond_dim != classes["bond"]:
            raise ValueError("bond_feature_dim must equal bond_classes: the model input is the bond state")
    return classes, bond_dim


@torch.inference_mode()
def sample_molecules(
    model: nn.Module,
    atom_counts: torch.Tensor,
    *,
    config: JointSamplerConfig | FisherSamplerConfig | None = None,
    device: torch.device | str | None = None,
    coordinate_generator: torch.Generator | None = None,
    categorical_generator: torch.Generator | None = None,
    charge_generator: torch.Generator | None = None,
    bond_generator: torch.Generator | None = None,
    trained_terms: Sequence[str] | None = None,
) -> GeneratedBatch:
    """Integrate coordinates and the enabled categorical fields jointly to ``t = 1``.

    Coordinates start from the centered Gaussian prior (``coordinate_generator``)
    and each categorical field from ``config.init``: atoms draw from
    ``categorical_generator``, charges from ``charge_generator`` and bonds
    from ``bond_generator`` (only ``"gumbel"`` draws).  Each step makes one
    model call on the current joint state and updates every field from it::

        coords <- center(coords + dt * coord_velocity)
        field  <- SIMPLEXPROJ(field + dt * u_theta(field; softmax(field_logits)))
        bonds  <- mirror(upper triangle of bonds)

    No clean labels enter the model.  With ``categorical_fields=("atom",)``
    charges are absent and bonds are zero placeholders, exactly the Phase 4
    training state.  Tangency (Proposition 2), simplex membership, zero
    padding and -- for bonds -- bitwise symmetry with a zero diagonal are
    checked after every step.

    ``trained_terms`` is the checkpoint's ``loss_terms``; when given, the
    sampler refuses a field set that differs from the trained one.

    A :class:`FisherSamplerConfig` dispatches to the Fisher-Flow branch with
    the same arguments; see :func:`_sample_molecules_fisher`.
    """
    if isinstance(config, FisherSamplerConfig):
        return _sample_molecules_fisher(
            model, atom_counts, config=config, device=device, coordinate_generator=coordinate_generator,
            categorical_generator=categorical_generator, charge_generator=charge_generator,
            bond_generator=bond_generator, trained_terms=trained_terms,
        )
    if config is None:
        model_config = getattr(model, "config", None)
        config = JointSamplerConfig(max_atoms=int(getattr(model_config, "max_atoms", 29)))
    fields = config.categorical_fields
    if trained_terms is not None:
        check_trained_fields(fields, trained_terms)
    device = torch.device(device) if device is not None else next(model.parameters()).device
    counts, atom_mask, pair_mask = _masks_from_counts(model, atom_counts, config.max_atoms, device)
    classes, bond_dim = _field_classes(model, fields)

    upper = upper_pair_mask(pair_mask)
    masks = {"atom": atom_mask, "charge": atom_mask, "bond": upper}
    generators = {"atom": categorical_generator, "charge": charge_generator, "bond": bond_generator}
    if coordinate_generator is None:
        coordinate_generator = _fresh_generator(device)
    if config.init == "gumbel":
        for name in fields:
            if generators[name] is None:
                generators[name] = _fresh_generator(device)

    flow = CoordinateFlow(CoordinatePathConfig(sigma_coord=config.sigma_coord))
    path = GumbelSoftmaxPath(config.gumbel)
    coords = flow.sample_noise(atom_mask, dtype=torch.float32, generator=coordinate_generator)
    states: dict[str, torch.Tensor] = {}
    for name in fields:
        # Bonds: one start per canonical pair, then copied, so (i,j) and (j,i) are one variable.
        start = path.initial_state(masks[name], classes[name], torch.float32, generator=generators[name])
        states[name] = mirror_upper_triangle(start, upper) if name == "bond" else start

    stats = {name: {"projection_activations": 0, "max_projection_shift": 0.0, "max_tangency_error": 0.0,
                    "min_entry": 0.0, "max_sum_error": 0.0} for name in fields}
    max_bond_asymmetry = 0.0 if "bond" in fields else None
    padding = ~atom_mask
    invalid_pairs = ~pair_mask
    was_training = model.training
    model.eval()
    dt = 1.0 / config.steps
    try:
        for index in range(config.steps):
            time = torch.full((counts.shape[0],), index * dt, device=device, dtype=coords.dtype)
            state = joint_model_state(
                coords, states["atom"], atom_mask, counts, pair_mask, bond_feature_dim=bond_dim,
                charge_features_t=states.get("charge"), bond_features_t=states.get("bond"),
            )
            prediction = model(state, time)

            velocity = getattr(prediction, "coord_velocity", None)
            if velocity is None or velocity.shape != coords.shape:
                raise TypeError("model output must expose coord_velocity with shape [B,N,3]")
            if not bool(torch.isfinite(velocity[atom_mask]).all()):
                raise FloatingPointError(f"non-finite coordinate velocity at Euler step {index}")

            # Every field advances from the same state at t_n (simultaneous Euler).
            updated: dict[str, torch.Tensor] = {}
            for name in fields:
                current, mask = states[name], masks[name]
                logits = getattr(prediction, _LOGIT_NAMES[name], None)
                if logits is None or logits.shape != current.shape:
                    raise TypeError(f"model output must expose {_LOGIT_NAMES[name]} with shape {tuple(current.shape)}")
                if not bool(torch.isfinite(logits[mask]).all()):
                    raise FloatingPointError(f"non-finite {name} logits at Euler step {index}")
                probabilities = torch.softmax(logits.to(current.dtype), dim=-1)
                step = path.euler_step(current, probabilities, time, dt, mask)
                new_state = step.state
                if name == "bond":
                    # The step only touched the upper triangle; copy it, never update (j,i) on its own.
                    new_state = mirror_upper_triangle(new_state, upper)
                    asymmetry = float((new_state - new_state.transpose(1, 2)).abs().max()) if new_state.numel() else 0.0
                    if asymmetry != 0.0:
                        raise AssertionError(f"bond state lost bitwise symmetry at Euler step {index}")
                    if bool(new_state[invalid_pairs].any()):
                        raise AssertionError(f"bond diagonal or invalid pairs became non-zero at Euler step {index}")
                    max_bond_asymmetry = max(max_bond_asymmetry or 0.0, asymmetry)
                elif bool(new_state[padding].any()):
                    raise AssertionError(f"padding of the {name} field became non-zero at Euler step {index}")
                record = stats[name]
                record["projection_activations"] += step.projection_activations
                record["max_projection_shift"] = max(record["max_projection_shift"], step.max_projection_shift)
                if bool(mask.any()):
                    tangency = float(step.velocity.sum(dim=-1).abs()[mask].max())
                    record["max_tangency_error"] = max(record["max_tangency_error"], tangency)
                negative, sum_error = simplex_violation(new_state, mask)
                record["min_entry"] = min(record["min_entry"], negative)
                record["max_sum_error"] = max(record["max_sum_error"], sum_error)
                updated[name] = new_state

            coords = center_coordinates(coords + dt * velocity, atom_mask)
            states = updated
            if not bool(torch.isfinite(coords).all()):
                raise FloatingPointError(f"non-finite coordinates at Euler step {index}")
            if bool(coords[padding].any()):
                raise AssertionError(f"padding became non-zero at Euler step {index}")
    finally:
        model.train(was_training)

    atoms = states["atom"]
    charges = charge_state = charge_margin = None
    if "charge" in fields:
        charge_state = states["charge"]
        charges = argmax_decode(charge_state, atom_mask)
        charge_margin = endpoint_margin(charge_state, atom_mask)
    bonds = bond_state = bond_margin = None
    if "bond" in fields:
        bond_state = states["bond"]
        # Decode the canonical pair once and mirror the integer class, so a decoded
        # bond can never disagree between (i,j) and (j,i); 0 = NO_BOND elsewhere.
        upper_classes = argmax_decode(bond_state, upper)
        bonds = upper_classes + upper_classes.transpose(1, 2)
        bond_margin = endpoint_margin(bond_state, upper)
    atom_stats = stats["atom"]
    return GeneratedBatch(
        coords=coords,
        atom_types=argmax_decode(atoms, atom_mask),
        atom_mask=atom_mask,
        atom_counts=counts,
        atom_state=atoms,
        atom_margin=endpoint_margin(atoms, atom_mask),
        init=config.init,
        steps=config.steps,
        projection_activations=atom_stats["projection_activations"],
        max_projection_shift=atom_stats["max_projection_shift"],
        max_tangency_error=atom_stats["max_tangency_error"],
        min_entry=atom_stats["min_entry"],
        max_sum_error=atom_stats["max_sum_error"],
        charges=charges,
        bonds=bonds,
        charge_state=charge_state,
        bond_state=bond_state,
        charge_margin=charge_margin,
        bond_margin=bond_margin,
        per_field=stats,
        max_bond_asymmetry=max_bond_asymmetry,
    )


# --------------------------------------------
# Fisher-Flow branch (md/FISHER_FLOW_IMPLEMENTATION.md §17.4.5)
# --------------------------------------------

# Counters summed across chunks; rates are recomputed from them.
_FISHER_SUMS = ("orthant_activations", "evaluations", "infeasible_states", "off_support_projections",
                "feasibility_violations", "variables", "decode_agreements")
_FISHER_MAXES = ("max_orthant_shift", "max_tangency_error", "max_norm_error", "max_sum_error",
                 "max_step_coefficient", "max_abs_logit")


def _empty_fisher_record() -> dict[str, Any]:
    record: dict[str, Any] = {name: 0 for name in _FISHER_SUMS}
    record.update({name: 0.0 for name in _FISHER_MAXES})
    record.update(min_entry=0.0, infeasible_by_decile_counts=[0] * 10, decile_evaluations=[0] * 10)
    return _finalize_fisher_record(record)


def _finalize_fisher_record(record: dict[str, Any]) -> dict[str, Any]:
    evaluations = max(1, int(record["evaluations"]))
    record["infeasible_state_rate"] = record["infeasible_states"] / evaluations
    record["feasibility_violation_rate"] = record["feasibility_violations"] / evaluations
    record["decode_agreement"] = (record["decode_agreements"] / record["variables"]) if record["variables"] else 1.0
    record["infeasible_by_decile"] = [hits / count if count else 0.0 for hits, count in
                                      zip(record["infeasible_by_decile_counts"], record["decile_evaluations"])]
    return record


def merge_fisher_field_diagnostics(total: dict[str, Any], part: dict[str, Any]) -> dict[str, Any]:
    """Merge one chunk's Fisher ``per_field`` entry into ``total`` (in place; also returned).

    Counts add, maxima take the max, ``min_entry`` the min, and the rates
    (``infeasible_state_rate``, ``feasibility_violation_rate``,
    ``decode_agreement``, ``infeasible_by_decile``) are recomputed from the
    merged counts rather than averaged.
    """
    for name in _FISHER_SUMS:
        total[name] += part[name]
    for name in _FISHER_MAXES:
        total[name] = max(total[name], part[name])
    total["min_entry"] = min(total["min_entry"], part["min_entry"])
    for name in ("infeasible_by_decile_counts", "decile_evaluations"):
        total[name] = [a + b for a, b in zip(total[name], part[name])]
    return _finalize_fisher_record(total)


def empty_fisher_field_diagnostics() -> dict[str, Any]:
    """A zero Fisher ``per_field`` entry to merge chunks into."""
    return _empty_fisher_record()


def _fisher_network_state(path: FisherRaoPath, x: torch.Tensor, mask: torch.Tensor, name: str,
                          upper: torch.Tensor) -> torch.Tensor:
    """What the model reads for one field; bonds are computed on ``upper`` and mirrored, as in training."""
    if name == "bond":
        return mirror_upper_triangle(path.network_state(x, upper), upper)
    return path.network_state(x, mask)


def _sample_molecules_fisher(
    model: nn.Module,
    atom_counts: torch.Tensor,
    *,
    config: FisherSamplerConfig,
    device: torch.device | str | None,
    coordinate_generator: torch.Generator | None,
    categorical_generator: torch.Generator | None,
    charge_generator: torch.Generator | None,
    bond_generator: torch.Generator | None,
    trained_terms: Sequence[str] | None,
) -> GeneratedBatch:
    """Fisher-Flow branch of :func:`sample_molecules` (§17.4.5).

    The coordinate prior, masks, grid, model call and coordinate update are
    the Gumbel branch's, and the generator arguments keep their roles
    (``categorical_generator`` for atoms), so with the same seeds both paths
    integrate from identical coordinate prior noise and atom counts.  Per
    field and step, on the mask only:

    1. states with no feasible class are moved onto their nearest cap when
       ``off_support_policy == "project"`` (counted either way, §14.2);
    2. the model reads ``p = x**2`` of every field from one joint state;
    3. ``x <- renormalize(step(x, softmax(gap-capped logits)))`` with the
       integer-grid coefficient, under ``config.fisher.inference_field``.

    Bonds run on the canonical upper triangle and are mirrored after every
    step; states *and* velocities are asserted exactly zero on padding, the
    diagonal and the lower triangle (C3).  Decoding is ``argmax`` of ``p``,
    bonds once per pair with the integer class mirrored.
    """
    fields = config.categorical_fields
    if trained_terms is not None:
        check_trained_fields(fields, trained_terms)
    device = torch.device(device) if device is not None else next(model.parameters()).device
    counts, atom_mask, pair_mask = _masks_from_counts(model, atom_counts, config.max_atoms, device)
    classes, bond_dim = _field_classes(model, fields)

    upper = upper_pair_mask(pair_mask)
    masks = {"atom": atom_mask, "charge": atom_mask, "bond": upper}
    generators = {"atom": categorical_generator, "charge": charge_generator, "bond": bond_generator}
    if coordinate_generator is None:
        coordinate_generator = _fresh_generator(device)
    for name in fields:  # the Fisher start always draws
        if generators[name] is None:
            generators[name] = _fresh_generator(device)

    flow = CoordinateFlow(CoordinatePathConfig(sigma_coord=config.sigma_coord))
    path = FisherRaoPath(config.fisher)
    project_off_support = config.fisher.off_support_policy == "project"
    coords = flow.sample_noise(atom_mask, dtype=torch.float32, generator=coordinate_generator)
    states: dict[str, torch.Tensor] = {}
    for name in fields:
        start = path.initial_state(masks[name], classes[name], torch.float32, generator=generators[name],
                                   init=config.init)
        states[name] = mirror_upper_triangle(start, upper) if name == "bond" else start

    stats = {name: _empty_fisher_record() for name in fields}
    masked = {name: int(masks[name].sum()) for name in fields}
    last_probabilities: dict[str, torch.Tensor] = {}
    max_bond_asymmetry = 0.0 if "bond" in fields else None
    padding = ~atom_mask
    invalid_pairs = ~pair_mask
    was_training = model.training
    model.eval()
    steps = config.steps
    dt = 1.0 / steps
    try:
        for index in range(steps):
            time = torch.full((counts.shape[0],), index * dt, device=device, dtype=coords.dtype)
            decile = min(9, (10 * index) // steps)
            # 1. support of the path, before the model reads the state (as the standalone sampler).
            for name in fields:
                record, mask = stats[name], masks[name]
                record["evaluations"] += masked[name]
                record["decile_evaluations"][decile] += masked[name]
                if not masked[name]:
                    continue
                projected, infeasible = path.project_to_support(states[name], time, mask)
                hits = int(infeasible.sum())
                record["infeasible_states"] += hits
                record["infeasible_by_decile_counts"][decile] += hits
                if project_off_support and hits:
                    states[name] = mirror_upper_triangle(projected, upper) if name == "bond" else projected
                    record["off_support_projections"] += hits

            # 2. one model call on the joint state at t_n.
            features = {name: _fisher_network_state(path, states[name], masks[name], name, upper) for name in fields}
            state = joint_model_state(
                coords, features["atom"], atom_mask, counts, pair_mask, bond_feature_dim=bond_dim,
                charge_features_t=features.get("charge"), bond_features_t=features.get("bond"),
            )
            prediction = model(state, time)

            velocity = getattr(prediction, "coord_velocity", None)
            if velocity is None or velocity.shape != coords.shape:
                raise TypeError("model output must expose coord_velocity with shape [B,N,3]")
            if not bool(torch.isfinite(velocity[atom_mask]).all()):
                raise FloatingPointError(f"non-finite coordinate velocity at Euler step {index}")

            # 3. every field advances from the same state at t_n (simultaneous update).
            coefficient = path.step_coefficient(index, steps)
            updated: dict[str, torch.Tensor] = {}
            for name in fields:
                current, mask, record = states[name], masks[name], stats[name]
                logits = getattr(prediction, _LOGIT_NAMES[name], None)
                if logits is None or logits.shape != current.shape:
                    raise TypeError(f"model output must expose {_LOGIT_NAMES[name]} with shape {tuple(current.shape)}")
                if not bool(torch.isfinite(logits[mask]).all()):
                    raise FloatingPointError(f"non-finite {name} logits at Euler step {index}")
                logits = logits.to(current.dtype)
                probabilities = path.sampling_probabilities(logits)
                if masked[name]:
                    record["max_abs_logit"] = max(record["max_abs_logit"], float(logits[mask].abs().max()))
                    feasible = path.feasible_classes(current, time, mask)
                    predicted = probabilities.argmax(dim=-1, keepdim=True)
                    record["feasibility_violations"] += int((~feasible.gather(-1, predicted).squeeze(-1) & mask).sum())
                step = path.euler_step(current, probabilities, time, dt, mask, coefficient=coefficient)
                if bool(step.velocity[~mask].any()) or bool(step.state[~mask].any()):
                    raise AssertionError(f"{name} state or field became non-zero outside its mask at step {index}")
                new_state = step.state
                if name == "bond":
                    # The step only touched the upper triangle; copy it, never update (j,i) on its own.
                    new_state = mirror_upper_triangle(new_state, upper)
                    asymmetry = float((new_state - new_state.transpose(1, 2)).abs().max()) if new_state.numel() else 0.0
                    if asymmetry != 0.0:
                        raise AssertionError(f"bond state lost bitwise symmetry at Euler step {index}")
                    if bool(new_state[invalid_pairs].any()):
                        raise AssertionError(f"bond diagonal or invalid pairs became non-zero at Euler step {index}")
                    max_bond_asymmetry = max(max_bond_asymmetry or 0.0, asymmetry)
                elif bool(new_state[padding].any()):
                    raise AssertionError(f"padding of the {name} field became non-zero at Euler step {index}")
                record["orthant_activations"] += step.orthant_activations
                record["max_orthant_shift"] = max(record["max_orthant_shift"], step.max_orthant_shift)
                record["max_tangency_error"] = max(record["max_tangency_error"], step.max_tangency_error)
                record["min_entry"] = min(record["min_entry"], step.min_entry)
                record["max_norm_error"] = max(record["max_norm_error"], step.max_norm_error)
                record["max_step_coefficient"] = max(record["max_step_coefficient"], step.coefficient)
                _, sum_error = simplex_violation(to_simplex(new_state, mask), mask)
                record["max_sum_error"] = max(record["max_sum_error"], sum_error)
                last_probabilities[name] = probabilities
                updated[name] = new_state

            coords = center_coordinates(coords + dt * velocity, atom_mask)
            states = updated
            if not bool(torch.isfinite(coords).all()):
                raise FloatingPointError(f"non-finite coordinates at Euler step {index}")
            if bool(coords[padding].any()):
                raise AssertionError(f"padding became non-zero at Euler step {index}")
    finally:
        model.train(was_training)

    simplex: dict[str, torch.Tensor] = {}
    decoded: dict[str, torch.Tensor] = {}
    margins: dict[str, torch.Tensor] = {}
    for name in fields:
        mask = masks[name]
        # The bond sphere state is bitwise symmetric, so its square on every valid pair is too.
        simplex[name] = to_simplex(states[name], pair_mask if name == "bond" else mask)
        decoded[name] = argmax_decode(simplex[name], mask)
        margins[name] = endpoint_margin(simplex[name], mask)
        record = stats[name]
        record["variables"] = masked[name]
        if masked[name] and name in last_probabilities:
            agree = decoded[name][mask] == last_probabilities[name].argmax(dim=-1)[mask]
            record["decode_agreements"] = int(agree.sum())
        _finalize_fisher_record(record)

    charges = charge_state = charge_margin = None
    if "charge" in fields:
        charges, charge_state, charge_margin = decoded["charge"], simplex["charge"], margins["charge"]
    bonds = bond_state = bond_margin = None
    if "bond" in fields:
        # Decoded once per canonical pair, then the integer class is mirrored; 0 = NO_BOND elsewhere.
        bonds = decoded["bond"] + decoded["bond"].transpose(1, 2)
        bond_state, bond_margin = simplex["bond"], margins["bond"]
    atom_stats = stats["atom"]
    return GeneratedBatch(
        coords=coords,
        atom_types=decoded["atom"],
        atom_mask=atom_mask,
        atom_counts=counts,
        atom_state=simplex["atom"],
        atom_margin=margins["atom"],
        init=config.init,
        steps=steps,
        projection_activations=atom_stats["orthant_activations"],
        max_projection_shift=atom_stats["max_orthant_shift"],
        max_tangency_error=atom_stats["max_tangency_error"],
        min_entry=atom_stats["min_entry"],
        max_sum_error=atom_stats["max_sum_error"],
        charges=charges,
        bonds=bonds,
        charge_state=charge_state,
        bond_state=bond_state,
        charge_margin=charge_margin,
        bond_margin=bond_margin,
        per_field=stats,
        max_bond_asymmetry=max_bond_asymmetry,
        path="fisher",
    )


__all__ = [
    "CATEGORICAL_FIELDS",
    "CoordinateSamples",
    "EulerSamplerConfig",
    "FISHER_INIT",
    "FisherSamplerConfig",
    "GeneratedBatch",
    "JointSamplerConfig",
    "check_trained_fields",
    "empty_fisher_field_diagnostics",
    "merge_fisher_field_diagnostics",
    "sample_coordinates",
    "sample_molecules",
]
