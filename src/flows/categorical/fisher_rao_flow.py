"""Fisher-Flow matching on the positive orthant of the sphere (Davis et al., 2024).

Implements the categorical path of *Fisher Flow Matching for Generative
Modeling over Discrete Data*, NeurIPS 2024, arXiv:2405.14664v4 (local copy
``PDF papers/3.2.Fisher.pdf``), as specified in
``md/FISHER_FLOW_IMPLEMENTATION.md``.  Equation and algorithm numbers refer to
the paper; section numbers (``§``) refer to that specification.

The simplex ``Delta^{K-1}`` with the Fisher-Rao metric is isometric (up to a
factor 2) to the positive orthant ``S^{K-1}_+`` of the unit sphere through the
sphere map ``phi(p) = sqrt(p)`` (Eq. 6).  Every state is stored on the
**unit** sphere (§6.1); Fisher-Rao lengths are twice the angles reported here.

    prior      x_0 ~ U(S^{K-1}_+)  (= Dirichlet(1/2) on the simplex, §9)
    target     x_1 = e_k           (one-hot vertex, no smoothing, §4.2 / §8)
    path       x_t = (sin((1-t)a) x_0 + sin(t a) x_1) / sin(a),  a = angle(x_0, x_1)   (Alg. 1 l. 6)
    field      u_t = d x_t / dt   (explicit form, Alg. 1 l. 7; equals log_{x_t}(x_1)/(1-t), Eq. 7)
    sampler    x <- exp_x( D kappa'(t)/(1-kappa(t)) sum_k p_k log_x(e_k) ),  p = softmax(logits)  (mixture_logs, default)
               x <- exp_x( D kappa'(t)/(1-kappa(t)) log_x( sqrt(softmax(logits)) ) )          (Eq. 28, inference_field='eq28')
    decoder    argmax                                                                       (§3.2)

Training uses the **endpoint** parameterization (App. F.6): the network emits
clean-class logits and is trained by the existing cross-entropy, so no
training loss lives here.  The velocity parameterization (Eq. 7 / Alg. 1) is
deferred by the 2026-12-01 decision (§10.3) and rejected by the config.

Departures from the paper are marked **[adaptation]**.  The most important:

* Time runs from ``t = 0`` (prior) to ``t = 1`` (data), as in Eq. 7,
  Algorithm 1 and §3.5, and as in this project's coordinate and Gumbel paths.
  The paper's §2.2 prose uses the opposite labelling (§4.1).
* The training-path velocity is the explicit geodesic derivative, never the
  ``log/(1-t)`` quotient, which loses all precision as ``t -> 1`` in float32
  **and** float64 (§7.3).
* Angles use ``atan2(||perp||, <x,y>)`` and never ``arccos`` of a clamped
  inner product, and the projection uses the raw inner product (§7.3, Trap 1).
* The network sees the simplex image ``p = x**2`` (§6.4).
* Guards derive from ``torch.finfo(dtype)`` (§12.5); the geometry runs on
  mask-selected flat tensors, never on the all-zero padding vector, which is
  not a point of the sphere (§12.5, C3).

All public tensor functions act on ``[..., K]`` with a boolean mask ``[...]``
(see :mod:`flows.categorical.base`), so atoms ``[B,N,K]`` and canonical bond
pairs ``[B,N,N,K]`` share one implementation.  Entries outside the mask stay
exactly zero, for states *and* velocities, and consume no randomness.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Callable

import torch
from torch.nn import functional as F

try:
    from .base import (
        argmax_decode,
        endpoint_margin,
        mirror_upper_triangle,
        sample_uniform_sphere,
        sphere_violation,
        validate_categorical,
        validate_labels,
    )
except ImportError:  # Support the project's historical top-level import layout.
    from flows.categorical.base import (
        argmax_decode,
        endpoint_margin,
        mirror_upper_triangle,
        sample_uniform_sphere,
        sphere_violation,
        validate_categorical,
        validate_labels,
    )


# A denoiser maps (network state [B,...,K], time [B]) to clean-class logits
# [B,...,K].  The network state is the simplex image p = x**2 by default
# (FisherPathConfig.network_input).
Denoiser = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]

# Sampler start labels, as the evaluator names them (§17.4.6).  There is no
# Fisher analogue of the Gumbel ``init`` knob (§22.2): the start is a draw
# from the configured prior.
FISHER_INITIALIZATIONS = frozenset({"uniform_sphere"})
PRIORS = frozenset({"uniform_orthant", "uniform_simplex"})
PARAMETERIZATIONS = frozenset({"endpoint"})
TRAINING_TARGETS = frozenset({"xdot_explicit", "log_over_one_minus_t"})
SCHEDULES = frozenset({"identity", "cosine"})
INFERENCE_FIELDS = frozenset({"eq28", "mixture_logs"})
ORTHANT_POLICIES = frozenset({"project", "none", "raise"})
OFF_SUPPORT_POLICIES = frozenset({"project", "allow"})
NETWORK_INPUTS = frozenset({"simplex", "sphere"})
ORACLE_FALLBACKS = frozenset({"nearest", "prior"})

# M23 (§11.3): per-variable minibatch OT relabels most of the batch.
_VARIABLE_OT_REFUSAL = (
    "OT scope 'variable' is refused: an independent assignment per variable permutes one-hot "
    "targets and relabels the batch (measured: 78% of atoms change class at B=64, 62% at B=256; "
    "md/FISHER_FLOW_IMPLEMENTATION.md §11.3). Only scope 'molecule' is coherent."
)


# --------------------------------------------
# Configuration
# --------------------------------------------

@dataclass(frozen=True)
class FisherOTConfig:
    """Minibatch optimal-transport coupling (§11), off by default **[adaptation]**.

    Only the declaration lives here.  The per-molecule coupling is not part of
    this round; ``enabled=True`` is rejected until it is implemented.
    """

    enabled: bool = False
    scope: str = "molecule"
    solver: str = "scipy_lsa"
    cost: str = "squared_fisher_rao"
    normalize_by_variable_count: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError("ot.enabled must be a bool")
        if self.scope == "variable":
            raise ValueError(_VARIABLE_OT_REFUSAL)
        if self.scope != "molecule":
            raise ValueError("ot.scope must be 'molecule'")
        if self.solver != "scipy_lsa":
            raise ValueError("ot.solver must be 'scipy_lsa' (POT is not a dependency, §11.2)")
        if self.cost != "squared_fisher_rao":
            raise ValueError("ot.cost must be 'squared_fisher_rao'")
        if not isinstance(self.normalize_by_variable_count, bool):
            raise ValueError("ot.normalize_by_variable_count must be a bool")
        if self.enabled:
            raise NotImplementedError("minibatch OT coupling is declared but not implemented (§11, off by default)")


@dataclass(frozen=True)
class FisherPathConfig:
    """Serializable Fisher-Flow path and sampler settings (§13).

    One instance applies to every categorical field (atoms, charges, bonds).
    Fields marked **[adaptation]** are values the paper does not specify.
    There is deliberately **no smoothing field**: the target is the one-hot
    vertex of Algorithm 1 (decided 2026-12-01, §8); manifests record
    ``smoothing: null``.
    """

    time_convention: str = "data_at_one"          # [adaptation] §4.1
    representation: str = "sphere_unit"           # [adaptation] §6.1
    network_input: str = "simplex"                # [adaptation] §6.4
    prior: str = "uniform_orthant"                # §3.5: U(S^d_+) = Dirichlet(1/2)
    parameterization: str = "endpoint"            # App. F.6, decided 2026-12-01 (§10.3)
    endpoint_loss: str = "cross_entropy"          # [adaptation] §10.2
    training_target: str = "xdot_explicit"        # Alg. 1 l. 7; inactive under the endpoint method
    schedule: str = "identity"                    # Eq. 28 with kappa(t) = t
    coefficient_clamp: float = 1.0                # [adaptation] §12.1
    inference_field: str = "mixture_logs"         # §12.2; default since 2026-12-06 (§28.10), was "eq28"
    steps: int = 100
    decoder: str = "argmax"                       # §3.2, nearest vertex
    renormalize: bool = True                      # [adaptation] §12.4
    orthant_policy: str = "project"               # [adaptation] §12.4
    sphere_proj_tolerance: float = 1e-6           # [adaptation] §12.4
    tangency_rtol: float = 1e-5                   # [adaptation] §12.5, float32 value (float64 uses 1e-12)
    angle_eps: float = 1e-7                       # [adaptation] §7.2
    coincidence_tol: float = 1e-12                # [adaptation] §7.2
    t_max_for_log_field: float = 0.999            # [adaptation] §7.3
    off_support_policy: str = "project"           # [adaptation] §14.2
    logit_clamp: float = 15.0                     # [adaptation] §14.3, sampling only; caps logit gaps at 2x this
    t_distribution: str = "uniform"               # the paper's t ~ U(0,1)
    ot: FisherOTConfig = field(default_factory=FisherOTConfig)  # [adaptation] §11.3
    path_name: str = "fisher_rao_v1"

    def __post_init__(self) -> None:
        if isinstance(self.ot, dict):
            object.__setattr__(self, "ot", FisherOTConfig(**self.ot))
        if not isinstance(self.ot, FisherOTConfig):
            raise ValueError("ot must be a FisherOTConfig or its dict")
        if self.time_convention != "data_at_one":
            raise ValueError("time_convention must be 'data_at_one' (prior at t=0, data at t=1; §4.1)")
        if self.representation != "sphere_unit":
            raise ValueError("representation must be 'sphere_unit' (radius-2 storage only changes units; §6.1)")
        _check_choice("network_input", self.network_input, NETWORK_INPUTS)
        _check_choice("prior", self.prior, PRIORS)
        if self.parameterization == "velocity":
            raise ValueError(
                "parameterization 'velocity' (Eq. 7 / Algorithm 1) is deferred by the 2026-12-01 decision "
                "and needs a new recorded decision before it is implemented (§10.3)"
            )
        _check_choice("parameterization", self.parameterization, PARAMETERIZATIONS)
        if self.endpoint_loss != "cross_entropy":
            raise ValueError("endpoint_loss must be 'cross_entropy' (§10.2)")
        _check_choice("training_target", self.training_target, TRAINING_TARGETS)
        _check_choice("schedule", self.schedule, SCHEDULES)
        if not math.isfinite(self.coefficient_clamp) or not 0 < self.coefficient_clamp <= 1:
            raise ValueError("coefficient_clamp must be in (0, 1]; a coefficient above 1 overshoots the target (§12.1)")
        _check_choice("inference_field", self.inference_field, INFERENCE_FIELDS)
        if not isinstance(self.steps, int) or isinstance(self.steps, bool) or self.steps < 1:
            raise ValueError("steps must be a positive integer")
        if self.decoder != "argmax":
            raise ValueError("decoder currently supports only 'argmax' (§12.3)")
        if not isinstance(self.renormalize, bool):
            raise ValueError("renormalize must be a bool")
        _check_choice("orthant_policy", self.orthant_policy, ORTHANT_POLICIES)
        for name in ("sphere_proj_tolerance", "tangency_rtol", "angle_eps", "coincidence_tol"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not math.isfinite(self.t_max_for_log_field) or not 0 < self.t_max_for_log_field < 1:
            raise ValueError("t_max_for_log_field must be in (0, 1)")
        _check_choice("off_support_policy", self.off_support_policy, OFF_SUPPORT_POLICIES)
        if not math.isfinite(self.logit_clamp) or self.logit_clamp <= 0:
            raise ValueError("logit_clamp must be finite and positive")
        if self.t_distribution != "uniform":
            raise ValueError("t_distribution must be 'uniform'; a biased t is a retraining ablation (§23.2)")
        if not isinstance(self.path_name, str) or not self.path_name:
            raise ValueError("path_name must be a non-empty string")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _check_choice(name: str, value: str, allowed: frozenset) -> None:
    if value not in allowed:
        raise ValueError(f"{name} must be one of {sorted(allowed)}, got {value!r}")


# --------------------------------------------
# Result objects
# --------------------------------------------

@dataclass
class FisherStep:
    """Result of one sampler update for one field."""

    state: torch.Tensor            # [B,...,K] sphere state after the step
    velocity: torch.Tensor         # [B,...,K] the field the step followed (zeros outside the mask)
    orthant_activations: int       # variables whose orthant repair moved an entry by > tolerance
    max_orthant_shift: float
    coefficient: float             # the step coefficient actually applied (<= coefficient_clamp)
    max_norm_error: float          # max | ||x|| - 1 | before re-normalization
    min_entry: float               # most negative entry before the orthant repair (0 if none)
    max_tangency_error: float      # max |<x,u>| / ||u|| over the masked variables


@dataclass
class FisherSamples:
    """Endpoint of the Fisher-Flow sampler for one categorical field."""

    state: torch.Tensor            # [B,...,K] simplex state p = x**2 at t = 1
    sphere_state: torch.Tensor     # [B,...,K] sphere state x at t = 1
    classes: torch.Tensor          # [B,...] argmax classes, fill value outside the mask
    margin: torch.Tensor           # [B,...] endpoint margin on p: a logit-scale proxy (§14.3), not sampler health
    mask: torch.Tensor
    steps: int
    orthant_activations: int
    max_orthant_shift: float
    max_tangency_error: float      # relative, §12.5
    min_sphere_entry: float        # most negative entry seen before any orthant repair
    max_norm_error: float          # max | ||x|| - 1 | before re-normalization
    init: str                      # the prior the start was drawn from
    max_step_coefficient: float
    infeasible_state_rate: float   # (variable, step) evaluations with no feasible class, §14.2
    infeasible_by_decile: list[float]
    off_support_projections: int   # states moved into the nearest cap (off_support_policy="project")
    feasibility_violation_rate: float  # predicted argmax outside its cap, label-free (§23.1)
    decode_agreement: float        # decoded class == argmax(last logits); 1.0 under kappa = t
    max_abs_logit: float           # before the sampling-time clamp


# --------------------------------------------
# Dtype-derived guards (§12.5)
# --------------------------------------------

def _tiny(dtype: torch.dtype) -> float:
    return torch.finfo(dtype).tiny


def _coincidence(dtype: torch.dtype, tol: float | None) -> float:
    return max(1e-12 if tol is None else tol, _tiny(dtype))


def _feasibility_tolerance(dtype: torch.dtype) -> float:
    """Slack on the cap test ``theta_k <= (1-t) pi/2``: rounding only."""
    return 1000.0 * torch.finfo(dtype).eps


# --------------------------------------------
# Maps between the simplex and the sphere (Eq. 6)
# --------------------------------------------

def to_sphere(p: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """``phi(p) = sqrt(p)`` on masked variables, zeros elsewhere.

    Rejects negative input rather than clamping it: a negative probability is
    a defect upstream, not rounding to absorb.
    """
    validate_categorical(p, mask, "p")
    if bool(mask.any()) and bool((p[mask] < 0).any()):
        raise ValueError("to_sphere received a negative probability")
    return torch.sqrt(torch.where(mask.unsqueeze(-1), p, torch.zeros_like(p)))


def to_simplex(s: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """``phi^{-1}(s) = s**2`` on masked variables, zeros elsewhere."""
    validate_categorical(s, mask, "s")
    return torch.where(mask.unsqueeze(-1), s * s, torch.zeros_like(s))


# --------------------------------------------
# Sphere geometry, ambient R^K (§6.2).  These act on flat [..., K] tensors of
# sphere points; never call them on padding (§12.5).
# --------------------------------------------

def _dot(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return (x * y).sum(dim=-1, keepdim=True)


def geodesic_angle(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Angle between unit vectors, ``atan2(||y - <x,y> x||, <x,y>)``, shape ``[...]``.

    No clamp is needed and the form is well conditioned as the angle goes to
    zero, where ``arccos`` is not (§7.2).  Fisher-Rao distance is twice this.
    """
    inner = _dot(x, y)
    perp = y - inner * x
    return torch.atan2(perp.norm(dim=-1), inner.squeeze(-1))


def log_map(x: torch.Tensor, y: torch.Tensor, *, eps: float | None = None) -> torch.Tensor:
    """``log_x(y) = (alpha / ||perp||) perp`` with ``perp = y - <x,y> x``.

    The projection uses the **raw** inner product.  Clamping it and reusing the
    clamped value destroys tangency (§7.3 Trap 1, measured error 1.000).
    Returns zero where ``||perp|| <= eps`` (coincident points).

    ``perp`` is re-orthogonalized once (classical Gram-Schmidt run twice)
    **[adaptation]**.  Without it the rounding residual ``|<x, perp>|`` stays
    at ``~1e-7`` in float32 while ``||perp||`` shrinks with the remaining
    angle, so the relative tangency reached ``3e-4`` at ``c = 0.99`` and
    ``2e-2`` at ``c = 0.999`` (``K = 3``), the effect §12.5 / M29 measures.
    """
    inner = _dot(x, y)
    perp = y - inner * x
    perp = perp - _dot(x, perp) * x
    norm = perp.norm(dim=-1, keepdim=True)
    angle = torch.atan2(norm, inner)
    tol = _coincidence(x.dtype, eps)
    safe = torch.where(norm > tol, norm, torch.ones_like(norm))
    scale = torch.where(norm > tol, angle / safe, torch.zeros_like(norm))
    return scale * perp


def exp_map(x: torch.Tensor, u: torch.Tensor, *, eps: float | None = None) -> torch.Tensor:
    """``exp_x(u) = cos(||u||) x + (sin(||u||) / ||u||) u`` for tangent ``u``."""
    norm = u.norm(dim=-1, keepdim=True)
    tol = _coincidence(x.dtype, eps)
    safe = torch.where(norm > tol, norm, torch.ones_like(norm))
    sinc = torch.where(norm > tol, torch.sin(safe) / safe, torch.ones_like(norm))
    return torch.cos(norm) * x + sinc * u


def _slerp_coefficients(angle: torch.Tensor, time: torch.Tensor, angle_eps: float):
    """Coefficients ``(a, b)`` with ``x_t = a x_0 + b x_1`` on the great circle."""
    tiny = _tiny(angle.dtype)
    big = angle > angle_eps
    safe = torch.where(big, angle, torch.ones_like(angle))
    denom = torch.sin(safe).clamp_min(tiny)
    a = torch.where(big, torch.sin((1 - time) * safe) / denom, 1 - time)
    b = torch.where(big, torch.sin(time * safe) / denom, time)
    return a, b


def geodesic(x0: torch.Tensor, x1: torch.Tensor, time: torch.Tensor, *, angle_eps: float = 1e-7) -> torch.Tensor:
    """``exp_{x0}(t log_{x0}(x1))`` in its spherical-interpolation form (Alg. 1 l. 6).

    ``time`` broadcasts against ``[..., 1]``.  Exact at both ends: at ``t = 1``
    the coefficients are ``(0, 1)`` in floating point.
    """
    angle = geodesic_angle(x0, x1).unsqueeze(-1)
    a, b = _slerp_coefficients(angle, time, angle_eps)
    return a * x0 + b * x1


def geodesic_velocity(x0: torch.Tensor, x1: torch.Tensor, time: torch.Tensor, *, angle_eps: float = 1e-7) -> torch.Tensor:
    """Explicit ``d x_t / dt = alpha (-cos((1-t)alpha) x0 + cos(t alpha) x1) / sin(alpha)``.

    Constant speed ``alpha`` and finite at ``t = 1``; this is the training-path
    velocity (§7.3).  Falls back to the chord ``x1 - x0`` for coincident points.
    """
    angle = geodesic_angle(x0, x1).unsqueeze(-1)
    tiny = _tiny(angle.dtype)
    big = angle > angle_eps
    safe = torch.where(big, angle, torch.ones_like(angle))
    scale = safe / torch.sin(safe).clamp_min(tiny)
    curved = scale * (-torch.cos((1 - time) * safe) * x0 + torch.cos(time * safe) * x1)
    return torch.where(big, curved, x1 - x0)


def project_tangent(u: torch.Tensor, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Extrinsic projection ``u - <x,u> x`` onto ``T_x S^{K-1}`` (§7.4); zeros outside the mask."""
    validate_categorical(x, mask, "x")
    if u.shape != x.shape:
        raise ValueError("u must have the same shape as x")
    out = torch.zeros_like(x)
    if bool(mask.any()):
        xs, us = x[mask], u[mask]
        out[mask] = us - _dot(xs, us) * xs
    return out


def project_to_orthant(s: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``|s|`` then re-normalize (§12.4).  Returns ``(state, per-variable max entry shift)``."""
    validate_categorical(s, mask, "s")
    state = torch.zeros_like(s)
    shift = torch.zeros(mask.shape, dtype=s.dtype, device=s.device)
    if bool(mask.any()):
        flat = s[mask]
        repaired = flat.abs()
        repaired = repaired / repaired.norm(dim=-1, keepdim=True).clamp_min(_tiny(s.dtype))
        state[mask] = repaired
        shift[mask] = (repaired - flat).abs().amax(dim=-1)
    return state, shift


# --------------------------------------------
# Appendix B, simplex side.  Verification only (§6.3): Eq. 11 divides by
# sqrt(p) and Eq. 12 by sqrt(1 - c^2), both ill conditioned on the prior.
# --------------------------------------------

def _simplex_log_map(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Eq. 12, Fisher-Rao units: ``d_FR / sqrt(1-c^2) * (sqrt(p q) - c p)``."""
    c = _dot(torch.sqrt(p), torch.sqrt(q))
    distance = 2 * torch.arccos(c.clamp(-1.0, 1.0))
    return distance / torch.sqrt(1 - c * c) * (torch.sqrt(p * q) - c * p)


def _simplex_exp_map(p: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Eq. 11: ``0.5(p + vh^2) + 0.5(p - vh^2) cos|v_p| + sqrt(p) vh sin|v_p|``."""
    v_p = v / torch.sqrt(p)
    norm = v_p.norm(dim=-1, keepdim=True)
    unit = v_p / norm
    return (0.5 * (p + unit**2) + 0.5 * (p - unit**2) * torch.cos(norm)
            + torch.sqrt(p) * unit * torch.sin(norm))


# --------------------------------------------
# The path
# --------------------------------------------

def _variable_time(time: torch.Tensor | float, mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """One time per batch item, expanded to the masked variables: ``[M, 1]``."""
    batch = mask.shape[0]
    tensor = torch.as_tensor(time, dtype=dtype, device=mask.device)
    if tensor.ndim == 0:
        tensor = tensor.expand(batch)
    if tensor.shape != (batch,):
        raise ValueError("time must be a scalar or have shape [B]")
    if not bool(torch.isfinite(tensor).all()) or bool(((tensor < 0) | (tensor > 1)).any()):
        raise ValueError("time values must be finite and in [0,1]")
    return tensor.reshape(batch, *([1] * (mask.ndim - 1))).expand(mask.shape)[mask].unsqueeze(-1)


def _scatter(values: torch.Tensor, mask: torch.Tensor, num_classes: int) -> torch.Tensor:
    out = torch.zeros((*mask.shape, num_classes), dtype=values.dtype, device=mask.device)
    out[mask] = values
    return out


class FisherRaoPath:
    """Fisher-Flow interpolant, conditional field, prior, Eq. 28 sampler and diagnostics."""

    def __init__(self, config: FisherPathConfig | None = None):
        self.config = config or FisherPathConfig()

    # ---------------- prior (§9) ----------------

    def initial_state(
        self,
        mask: torch.Tensor,
        num_classes: int,
        dtype: torch.dtype = torch.float32,
        *,
        generator: torch.Generator | None = None,
        init: str | None = None,
    ) -> torch.Tensor:
        """A prior draw per masked variable, on the sphere; zeros elsewhere.

        ``uniform_orthant`` (default) is ``U(S^{K-1}_+)``, i.e. ``Dirichlet(1/2)``;
        ``uniform_simplex`` is ``Dirichlet(1)`` mapped through ``phi`` (an
        ablation, §9.3).  Both consume exactly ``mask.sum() * K`` uniforms.
        ``init`` exists only for the evaluator's label and must be
        ``None`` or ``"uniform_sphere"``: there is no Fisher ``init`` knob (§22.2).
        """
        if init is not None and init not in FISHER_INITIALIZATIONS:
            raise ValueError(f"init must be None or one of {sorted(FISHER_INITIALIZATIONS)}")
        if self.config.prior == "uniform_orthant":
            return sample_uniform_sphere(mask, num_classes, dtype=dtype, generator=generator)
        # Dirichlet(1): normalized i.i.d. Exp(1) draws, then phi.
        if mask.dtype != torch.bool:
            raise ValueError("mask must be bool")
        count = int(mask.sum())
        uniform = torch.rand((count, num_classes), dtype=dtype, device=mask.device, generator=generator)
        exponential = -torch.log1p(-uniform)
        simplex = exponential / exponential.sum(dim=-1, keepdim=True).clamp_min(_tiny(dtype))
        return _scatter(torch.sqrt(simplex), mask, num_classes)

    # ---------------- training path (§7) ----------------

    def interpolate(
        self,
        source: torch.Tensor,
        labels: torch.Tensor,
        time: torch.Tensor | float,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Sphere-side ``x_t`` on the geodesic from ``source`` to ``e_k``; zeros outside the mask."""
        validate_categorical(source, mask, "source")
        num_classes = source.shape[-1]
        labels = validate_labels(labels, mask, num_classes)
        if not bool(mask.any()):
            return torch.zeros_like(source)
        x0 = source[mask]
        x1 = F.one_hot(labels[mask], num_classes).to(source.dtype)
        self._check_orthant_pair(x0, x1)
        t = _variable_time(time, mask, source.dtype)
        return _scatter(geodesic(x0, x1, t, angle_eps=self.config.angle_eps), mask, num_classes)

    def sample_path(
        self,
        labels: torch.Tensor,
        time: torch.Tensor | float,
        mask: torch.Tensor,
        num_classes: int,
        *,
        dtype: torch.dtype = torch.float32,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Draw ``x_0`` from the prior and return ``(x_t, x_0)``, both sphere-side."""
        source = self.initial_state(mask, num_classes, dtype, generator=generator)
        return self.interpolate(source, labels, time, mask), source

    def network_state(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """What the network reads: ``p = x**2`` (default) or ``x`` itself (§6.4)."""
        if self.config.network_input == "simplex":
            return to_simplex(x, mask)
        validate_categorical(x, mask, "x")
        return torch.where(mask.unsqueeze(-1), x, torch.zeros_like(x))

    def conditional_field(
        self,
        x_t: torch.Tensor,
        source: torch.Tensor,
        labels: torch.Tensor,
        time: torch.Tensor | float,
        mask: torch.Tensor,
        *,
        target: str | None = None,
    ) -> torch.Tensor:
        """Conditional velocity ``u_t(x_t | x_0, e_k)``; zeros outside the mask.

        ``target`` defaults to ``config.training_target``:
        ``"xdot_explicit"`` is the geodesic derivative (Alg. 1 l. 7);
        ``"log_over_one_minus_t"`` is Eq. 7's ``log_{x_t}(x_1)/(1-t)``, with
        ``t`` capped at ``t_max_for_log_field`` because the quotient loses all
        precision as ``t -> 1`` (§7.3).  Under the endpoint method no loss uses
        either; they back the tests and the deferred velocity method.
        """
        validate_categorical(x_t, mask, "x_t")
        validate_categorical(source, mask, "source")
        num_classes = x_t.shape[-1]
        labels = validate_labels(labels, mask, num_classes)
        target = self.config.training_target if target is None else target
        _check_choice("target", target, TRAINING_TARGETS)
        if not bool(mask.any()):
            return torch.zeros_like(x_t)
        x1 = F.one_hot(labels[mask], num_classes).to(x_t.dtype)
        t = _variable_time(time, mask, x_t.dtype)
        if target == "xdot_explicit":
            velocity = geodesic_velocity(source[mask], x1, t, angle_eps=self.config.angle_eps)
        else:
            remaining = 1 - t.clamp_max(self.config.t_max_for_log_field)
            velocity = log_map(x_t[mask], x1, eps=self.config.coincidence_tol) / remaining
        return _scatter(velocity, mask, num_classes)

    # ---------------- inference field (§12) ----------------

    def rate(self, time: torch.Tensor) -> torch.Tensor:
        """``kappa'(t) / (1 - kappa(t))``, with ``t`` capped at ``t_max_for_log_field``."""
        t = time.clamp_max(self.config.t_max_for_log_field)
        if self.config.schedule == "identity":
            return 1 / (1 - t)
        return math.pi * torch.tan(0.5 * math.pi * t)

    def sampling_probabilities(self, logits: torch.Tensor) -> torch.Tensor:
        """``softmax`` of the logits with every gap to the top class capped at ``2 * logit_clamp``.

        **[adaptation]** of §14.3 / §17.4.1 item 4.  The literal elementwise
        clamp to ``[-15, 15]`` is not invariant to the shift softmax ignores:
        a trained head emitting ``[164, 100, -50]`` clamps to ``[15, 15, -15]``,
        a 50/50 posterior between classes it separates by 64 nats.  On the T1
        toy that turned a near-Bayes MLP (held-out CE 0.2756 vs 0.2651) into a
        TV of 0.18-0.23 with 44 % infeasible states.  Capping the gap keeps the
        same 30-nat dynamic range (``e^-30`` floor on any class, so ``x_hat_1``
        is never an exact vertex) and changes nothing when the logits are
        shifted.  Sampling only; the training loss never sees it.
        """
        big = torch.finfo(logits.dtype).max / 4
        finite = logits.clamp(-big, big)
        gaps = finite - finite.amax(dim=-1, keepdim=True)
        return torch.softmax(gaps.clamp_min(-2 * self.config.logit_clamp), dim=-1)

    def step_coefficient(self, index: int, steps: int) -> float:
        """Eq. 28 coefficient ``min(clamp, D kappa'(t_n)/(1-kappa(t_n)))`` at ``t_n = n/N``.

        Computed from the integer grid, so under ``kappa(t) = t`` it is exactly
        ``1/(N-n)`` and the last one is exactly ``1.0`` (M10).  The cosine
        schedule's raw last coefficient is ``1.9998`` at ``N = 100`` and is
        clamped (§12.1).
        """
        if not 0 <= index < steps:
            raise ValueError("index must be in [0, steps)")
        if self.config.schedule == "identity":
            raw = 1.0 / (steps - index)
        else:
            raw = (1.0 / steps) * math.pi * math.tan(0.5 * math.pi * index / steps)
        return min(self.config.coefficient_clamp, raw)

    def raw_step_coefficient(self, index: int, steps: int) -> float:
        """The unclamped Eq. 28 coefficient, for the overshoot record (M10)."""
        if self.config.schedule == "identity":
            return 1.0 / (steps - index)
        return (1.0 / steps) * math.pi * math.tan(0.5 * math.pi * index / steps)

    def _direction(self, x: torch.Tensor, probabilities: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Flat tangent direction at ``x`` and the Eq. 28 target point (or ``None``)."""
        tol = self.config.coincidence_tol
        if self.config.inference_field == "eq28":
            target = torch.sqrt(probabilities.clamp_min(0.0))
            target = target / target.norm(dim=-1, keepdim=True)
            return log_map(x, target, eps=tol), target
        # Map, then mix: sum_k p_k log_x(e_k), O(K) log maps per variable (§12.2).
        num_classes = x.shape[-1]
        vertices = torch.eye(num_classes, dtype=x.dtype, device=x.device)
        logs = log_map(x.unsqueeze(-2).expand(*x.shape[:-1], num_classes, num_classes), vertices, eps=tol)
        mixed = (probabilities.unsqueeze(-1) * logs).sum(dim=-2)
        # Each log is tangent to rounding relative to its own length, but the weighted sum can
        # nearly cancel, so its relative residual grows (measured 1.7e-05 in float32 with a
        # diffuse posterior).  The sum is tangent in exact arithmetic; one projection removes
        # only the rounding.
        return mixed - _dot(x, mixed) * x, None

    def marginal_field(
        self,
        x_t: torch.Tensor,
        probabilities: torch.Tensor,
        time: torch.Tensor | float,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """The inference field given predicted clean-class probabilities.

        ``eq28``: ``rate(t) * log_x(sqrt(p_hat))`` (mix, then map).
        ``mixture_logs``: ``rate(t) * sum_k p_hat_k log_x(e_k)`` (map, then mix).
        The two differ by a mean angle of 13.2 deg at ``K = 5`` (M11).
        """
        validate_categorical(x_t, mask, "x_t")
        if probabilities.shape != x_t.shape:
            raise ValueError("probabilities must have the same shape as x_t")
        if not bool(mask.any()):
            return torch.zeros_like(x_t)
        t = _variable_time(time, mask, x_t.dtype)
        direction, _ = self._direction(x_t[mask], probabilities[mask])
        return _scatter(self.rate(t) * direction, mask, x_t.shape[-1])

    def tangency_error(self, u: torch.Tensor, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Relative tangency ``|<x,u>| / ||u||`` per variable (§12.5); zero where ``u = 0``."""
        validate_categorical(x, mask, "x")
        inner = _dot(x, u).squeeze(-1).abs()
        norm = u.norm(dim=-1)
        rel = torch.where(norm > 0, inner / norm.clamp_min(_tiny(u.dtype)), torch.zeros_like(norm))
        return rel * mask.to(u.dtype)

    def _tangency_rtol(self, dtype: torch.dtype) -> float:
        return 1e-12 if dtype == torch.float64 else self.config.tangency_rtol

    def retract(
        self, x: torch.Tensor, u: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, float]:
        """``exp_x(u)`` on masked variables after checking ``u`` is tangent.

        A non-tangent ``u`` is rejected rather than silently projected.
        Returns the state (not yet re-normalized) and the max relative tangency.
        """
        validate_categorical(x, mask, "x")
        if not bool(mask.any()):
            return torch.zeros_like(x), 0.0
        rel = float(self.tangency_error(u, x, mask)[mask].max())
        if rel > self._tangency_rtol(x.dtype):
            raise FloatingPointError(f"step direction is not tangent to the sphere: |<x,u>|/||u|| = {rel:.3e}")
        return _scatter(exp_map(x[mask], u[mask], eps=self.config.coincidence_tol), mask, x.shape[-1]), rel

    def euler_step(
        self,
        x_t: torch.Tensor,
        probabilities: torch.Tensor,
        time: torch.Tensor | float,
        dt: float,
        mask: torch.Tensor,
        *,
        coefficient: float | None = None,
    ) -> FisherStep:
        """One Eq. 28 update ``x <- exp_x(c log_x(x_hat_1))``, then the §12.4 repairs.

        ``c = min(coefficient_clamp, dt * rate(t))`` unless ``coefficient`` is
        given (the sampler passes :meth:`step_coefficient` from the integer
        grid).  Under ``eq28`` the update is evaluated in its equal
        spherical-interpolation form ``slerp(x, x_hat_1, c)``, exact at
        ``c = 1`` **[adaptation]**; ``mixture_logs`` uses ``exp_x``.  The
        returned ``velocity`` is ``rate(t) * direction``.
        """
        validate_categorical(x_t, mask, "x_t")
        if probabilities.shape != x_t.shape:
            raise ValueError("probabilities must have the same shape as x_t")
        num_classes = x_t.shape[-1]
        dtype = x_t.dtype
        if not bool(mask.any()):
            return FisherStep(torch.zeros_like(x_t), torch.zeros_like(x_t), 0, 0.0, 0.0, 0.0, 0.0, 0.0)
        t = _variable_time(time, mask, dtype)
        if coefficient is None:
            raw = dt * self.rate(t)
            coefficient_tensor = raw.clamp_max(self.config.coefficient_clamp)
            coefficient_value = float(coefficient_tensor.max())
        else:
            if not 0 <= coefficient <= self.config.coefficient_clamp:
                raise ValueError("coefficient must be in [0, coefficient_clamp]")
            coefficient_tensor = torch.full_like(t, coefficient)
            coefficient_value = float(coefficient)

        x = x_t[mask]
        direction, target = self._direction(x, probabilities[mask])
        rel = self.tangency_error(direction, x, torch.ones(x.shape[:-1], dtype=torch.bool, device=x.device))
        max_rel = float(rel.max())
        if max_rel > self._tangency_rtol(dtype):
            raise FloatingPointError(f"categorical field leaves the tangent space: |<x,u>|/||u|| = {max_rel:.3e}")
        if target is not None:
            state = geodesic(x, target, coefficient_tensor, angle_eps=self.config.angle_eps)
        else:
            state = exp_map(x, coefficient_tensor * direction, eps=self.config.coincidence_tol)

        norm_error = float((state.norm(dim=-1) - 1).abs().max())
        min_entry = float(state.min().clamp_max(0.0))
        activations, max_shift = 0, 0.0
        policy = self.config.orthant_policy
        if policy == "raise" and min_entry < -self.config.sphere_proj_tolerance:
            raise FloatingPointError(f"state left the positive orthant: min entry {min_entry:.3e}")
        if policy == "project":
            repaired = state.abs()
            shift = (repaired - state).abs().amax(dim=-1)
            activations = int((shift > self.config.sphere_proj_tolerance).sum())
            max_shift = float(shift.max())
            state = repaired
        if self.config.renormalize:
            state = state / state.norm(dim=-1, keepdim=True).clamp_min(_tiny(dtype))
        if not bool(torch.isfinite(state).all()):
            raise FloatingPointError("non-finite categorical state after a Fisher step")
        velocity = self.rate(t) * direction
        if not bool(torch.isfinite(velocity).all()):
            raise FloatingPointError("non-finite categorical field")
        return FisherStep(
            state=_scatter(state, mask, num_classes),
            velocity=_scatter(velocity, mask, num_classes),
            orthant_activations=activations,
            max_orthant_shift=max_shift,
            coefficient=coefficient_value,
            max_norm_error=norm_error,
            min_entry=min_entry,
            max_tangency_error=max_rel,
        )

    # ---------------- support of the path (§14.1-14.2) ----------------

    @staticmethod
    def vertex_angles(x: torch.Tensor) -> torch.Tensor:
        """``theta_k = angle(x, e_k)`` for every class, ``[..., K]``, stable near the vertex."""
        squared = x * x
        rest = (squared.sum(dim=-1, keepdim=True) - squared).clamp_min(0.0)
        return torch.atan2(torch.sqrt(rest), x)

    def feasible_classes(self, x: torch.Tensor, time: torch.Tensor | float, mask: torch.Tensor) -> torch.Tensor:
        """Classes ``k`` whose cap ``theta_k <= (1-t) pi/2`` contains ``x``; ``False`` outside the mask.

        Every state on a training geodesic lies within ``(1-t) pi/2`` of its
        target vertex, so a class outside its cap cannot be the clean class.
        For ``t > 1/2`` at most one class is feasible (§14.1).
        """
        validate_categorical(x, mask, "x")
        out = torch.zeros(x.shape, dtype=torch.bool, device=x.device)
        if not bool(mask.any()):
            return out
        t = _variable_time(time, mask, x.dtype)
        radius = (1 - t) * (0.5 * math.pi) + _feasibility_tolerance(x.dtype)
        out[mask] = self.vertex_angles(x[mask]) <= radius
        return out

    def project_to_support(
        self, x: torch.Tensor, time: torch.Tensor | float, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Move states with no feasible class onto the nearest cap boundary.

        Along the geodesic toward the nearest vertex ``e_k`` the angle to it
        falls linearly, so the move is ``slerp(x, e_k, 1 - r/theta_k)`` with
        ``r = (1-t) pi/2``.  Returns ``(state, infeasible mask)``.
        """
        feasible = self.feasible_classes(x, time, mask)
        infeasible = mask & ~feasible.any(dim=-1)
        if not bool(infeasible.any()):
            return x, infeasible
        num_classes = x.shape[-1]
        flat = x[infeasible]
        theta = self.vertex_angles(flat)
        nearest = theta.argmin(dim=-1)
        theta_k = theta.gather(-1, nearest.unsqueeze(-1))
        t = _variable_time(time, infeasible, x.dtype)
        radius = (1 - t) * (0.5 * math.pi)
        fraction = (1 - radius / theta_k).clamp(0.0, 1.0)
        vertex = F.one_hot(nearest, num_classes).to(x.dtype)
        moved = geodesic(flat, vertex, fraction, angle_eps=self.config.angle_eps)
        out = x.clone()
        out[infeasible] = moved / moved.norm(dim=-1, keepdim=True)
        return out, infeasible

    def class_log_likelihood(
        self,
        x_t: torch.Tensor,
        time: torch.Tensor | float,
        mask: torch.Tensor,
        *,
        off_support: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact ``log p(x_t | k)`` up to a ``k``-independent constant (§22.4).

        Diagnostic only (loss floors and oracle denoisers on synthetic data);
        the model never sees it.  Valid for the uniform-orthant prior and
        one-hot targets only: about the pole ``e_k`` the geodesic scales the
        polar angle by ``1 - t`` and keeps the azimuth, and the uniform measure
        is ``sin^{K-2}(theta) dtheta dsigma``, so

            log p(x_t | k) = (K-2) [log sin(theta_k/(1-t)) - log sin(theta_k)]

        for ``theta_k <= (1-t) pi/2`` and ``-inf`` otherwise.  States with no
        feasible class are off the path's support; ``off_support`` declares the
        fallback (§14.2): ``"nearest"`` makes the nearest vertex certain,
        ``"prior"`` makes the likelihood flat, ``None`` leaves ``-inf``
        everywhere.  Returns ``(log-likelihood [...,K], infeasible mask [...])``.
        """
        if self.config.prior != "uniform_orthant":
            raise ValueError("the exact likelihood is derived for the uniform-orthant prior only")
        if off_support is not None:
            _check_choice("off_support", off_support, ORACLE_FALLBACKS)
        validate_categorical(x_t, mask, "x_t")
        num_classes = x_t.shape[-1]
        dtype = x_t.dtype
        out = torch.zeros_like(x_t)
        infeasible = torch.zeros(mask.shape, dtype=torch.bool, device=x_t.device)
        if not bool(mask.any()):
            return out, infeasible
        x = x_t[mask]
        t = _variable_time(time, mask, dtype)
        remaining = (1 - t).clamp_min(_tiny(dtype))
        theta = self.vertex_angles(x)
        feasible = theta <= remaining * (0.5 * math.pi) + _feasibility_tolerance(dtype)
        scaled = (theta / remaining).clamp_max(0.5 * math.pi)
        small = theta <= math.sqrt(torch.finfo(dtype).eps)
        safe_theta = torch.where(small, torch.ones_like(theta), theta)
        safe_scaled = torch.where(small, torch.ones_like(scaled), scaled)
        ratio = torch.where(
            small,
            -torch.log(remaining).expand_as(theta),
            torch.log(torch.sin(safe_scaled)) - torch.log(torch.sin(safe_theta)),
        )
        log_likelihood = torch.where(feasible, (num_classes - 2) * ratio, torch.full_like(theta, -math.inf))
        none = ~feasible.any(dim=-1)
        if off_support == "nearest" and bool(none.any()):
            nearest = F.one_hot(theta[none].argmin(dim=-1), num_classes).bool()
            log_likelihood[none] = torch.where(nearest, 0.0, -math.inf).to(dtype)
        elif off_support == "prior" and bool(none.any()):
            log_likelihood[none] = 0.0
        out[mask] = log_likelihood
        infeasible[mask] = none
        return out, infeasible

    # ---------------- sampler (Eq. 28) ----------------

    @torch.no_grad()
    def sample(
        self,
        denoiser: Denoiser,
        mask: torch.Tensor,
        num_classes: int,
        *,
        steps: int | None = None,
        dtype: torch.dtype = torch.float32,
        fill_value: int = 0,
        generator: torch.Generator | None = None,
        init: str | None = None,
        mirror_pairs: bool = False,
    ) -> FisherSamples:
        """Eq. 28 sampler for one standalone categorical field.

        Starts from a prior draw, integrates on ``t_n = n/N`` for
        ``n = 0..N-1`` with ``x_hat_1 = sqrt(softmax(clamp(logits)))``, and
        decodes by argmax at ``t = 1``.  The denoiser reads
        :meth:`network_state`.  With ``mirror_pairs=True`` the mask is a
        canonical upper-pair mask ``[B,N,N]``: the start and every step act on
        it, then :func:`mirror_upper_triangle` copies to ``(j, i)``.  The joint
        molecular sampler calls :meth:`euler_step` directly instead.
        """
        steps = self.config.steps if steps is None else steps
        if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
            raise ValueError("steps must be a positive integer")
        if mask.ndim < 1 or mask.dtype != torch.bool:
            raise ValueError("mask must be bool with shape [B, ...]")
        if mirror_pairs and fill_value != 0:
            raise ValueError("mirror_pairs decodes NO_BOND (0) off the canonical pairs; fill_value must be 0")

        def mirror(x: torch.Tensor) -> torch.Tensor:
            return mirror_upper_triangle(x, mask) if mirror_pairs else x

        state = mirror(self.initial_state(mask, num_classes, dtype, generator=generator, init=init))
        batch = mask.shape[0]
        dt = 1.0 / steps
        masked = int(mask.sum())
        totals = dict(activations=0, shift=0.0, tangency=0.0, min_entry=0.0, norm=0.0, coefficient=0.0,
                      infeasible=0, projected=0, violations=0, logit=0.0)
        decile_hits = [0] * 10
        decile_counts = [0] * 10
        probabilities = None
        for index in range(steps):
            time = torch.full((batch,), index * dt, dtype=dtype, device=mask.device)
            if masked:
                projected, infeasible = self.project_to_support(state, time, mask)
                hits = int(infeasible.sum())
                totals["infeasible"] += hits
                decile = min(9, (10 * index) // steps)
                decile_hits[decile] += hits
                decile_counts[decile] += masked
                if self.config.off_support_policy == "project" and hits:
                    state = mirror(projected)
                    totals["projected"] += hits
            logits = denoiser(self.network_state(state, mask), time)
            if logits.shape != state.shape:
                raise ValueError(f"denoiser must return logits of shape {tuple(state.shape)}")
            logits = logits.to(dtype)
            if masked:
                finite = logits[mask][torch.isfinite(logits[mask])]
                if finite.numel():
                    totals["logit"] = max(totals["logit"], float(finite.abs().max()))
            probabilities = self.sampling_probabilities(logits)
            if masked:
                feasible = self.feasible_classes(state, time, mask)
                predicted = probabilities.argmax(dim=-1, keepdim=True)
                totals["violations"] += int((~feasible.gather(-1, predicted).squeeze(-1) & mask).sum())
            step = self.euler_step(state, probabilities, time, dt, mask,
                                   coefficient=self.step_coefficient(index, steps))
            state = mirror(step.state)
            totals["activations"] += step.orthant_activations
            totals["shift"] = max(totals["shift"], step.max_orthant_shift)
            totals["tangency"] = max(totals["tangency"], step.max_tangency_error)
            totals["min_entry"] = min(totals["min_entry"], step.min_entry)
            totals["norm"] = max(totals["norm"], step.max_norm_error)
            totals["coefficient"] = max(totals["coefficient"], step.coefficient)

        classes = argmax_decode(state, mask, fill_value)
        agreement = 1.0
        if masked and probabilities is not None:
            agreement = float((classes[mask] == probabilities.argmax(dim=-1)[mask]).double().mean())
        if mirror_pairs:
            classes = classes + classes.transpose(1, 2)
        simplex = to_simplex(state, mask)
        evaluations = max(1, masked * steps)
        return FisherSamples(
            state=simplex,
            sphere_state=state,
            classes=classes,
            margin=endpoint_margin(simplex, mask),
            mask=mask,
            steps=steps,
            orthant_activations=totals["activations"],
            max_orthant_shift=totals["shift"],
            max_tangency_error=totals["tangency"],
            min_sphere_entry=totals["min_entry"],
            max_norm_error=totals["norm"],
            init=self.config.prior,
            max_step_coefficient=totals["coefficient"],
            infeasible_state_rate=totals["infeasible"] / evaluations,
            infeasible_by_decile=[h / c if c else 0.0 for h, c in zip(decile_hits, decile_counts)],
            off_support_projections=totals["projected"],
            feasibility_violation_rate=totals["violations"] / evaluations,
            decode_agreement=agreement,
            max_abs_logit=totals["logit"],
        )

    def decode(self, x: torch.Tensor, mask: torch.Tensor, fill_value: int = 0) -> torch.Tensor:
        """Nearest vertex: ``argmax x = argmax x**2`` (§12.3)."""
        return argmax_decode(x, mask, fill_value)

    def sphere_violation(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[float, float]:
        return sphere_violation(x, mask)

    @staticmethod
    def _check_orthant_pair(x0: torch.Tensor, x1: torch.Tensor) -> None:
        """Both endpoints in the orthant means ``<x0,x1> >= 0`` and ``alpha <= pi/2`` (§7.2)."""
        if bool((_dot(x0, x1) < -1e-7).any()):
            raise ValueError("source and target must lie in the positive orthant (<x0, x1> < 0 found)")


def identifiability_bound(time: float) -> float:
    """Lower bound ``cos^2((1-t) pi/2)`` on ``p_{t,k}`` along a training geodesic (§14.1)."""
    return math.cos((1 - time) * 0.5 * math.pi) ** 2


__all__ = [
    "Denoiser",
    "FISHER_INITIALIZATIONS",
    "FisherOTConfig",
    "FisherPathConfig",
    "FisherRaoPath",
    "FisherSamples",
    "FisherStep",
    "INFERENCE_FIELDS",
    "NETWORK_INPUTS",
    "OFF_SUPPORT_POLICIES",
    "ORTHANT_POLICIES",
    "PRIORS",
    "exp_map",
    "geodesic",
    "geodesic_angle",
    "geodesic_velocity",
    "identifiability_bound",
    "log_map",
    "project_tangent",
    "project_to_orthant",
    "to_simplex",
    "to_sphere",
]
