"""Gumbel-Softmax flow matching on the simplex (Tang et al., 2025).

Reproduces Gumbel-Softmax Flow Matching, arXiv:2503.17361 (local copy
``PDF papers/3.3.Gumbel.pdf``), in its denoising parameterization.  Equation
and algorithm numbers refer to that paper:

    tau(t) = tau_max * exp(-lambda * t)                                (Eq. 8)
    g      = -log(-log(U + eps) + eps),  U ~ Uniform(0,1)^K            (Alg. 1)
    x_t    = softmax((e_k + g / beta) / tau(t))                        (Eq. 9)
    L      = E[-log <x_theta(x_t, t), e_k>]                            (Eq. 11)
    u_t(x_t | e_k) = (lambda / tau(t)) * x_{t,k} * (e_k - x_t)         (Eq. 13)
    u_theta(x_t)   = sum_k <x_theta, e_k> u_t(x_t | e_k)               (Eq. 12)
                   = (lambda / tau(t)) * (x_t * x_theta - x_t * <x_t, x_theta>)

Time runs from ``t=0`` (temperature ``tau_max``, near-uniform state) to
``t=1`` (temperature ``tau_max * exp(-lambda)``, concentrated near the target
vertex), the same direction as the coordinate path.  The network outputs
clean-class logits; ``x_theta = softmax(logits)``.  The inference field
(Eq. 13) sets the Gumbel term of Eq. 10 to zero, so it is *not* the time
derivative of the training interpolant; this module reproduces that choice
and exposes both fields so the gap can be measured.

Notes on the paper text:

* Section 2.1 and Algorithm 1 define ``g`` without ``beta`` and divide by
  ``beta`` inside the softmax (Eq. 9); Appendix G.2 folds ``1/beta`` into
  ``g``.  This module follows Algorithm 1, so ``beta`` is applied once.
* Eq. 10 as printed writes ``g_i`` where the derivative of Eq. 9 has
  ``g_i / beta``; :meth:`GumbelSoftmaxPath.path_velocity` is the exact
  derivative of Eq. 9 (the two agree when ``beta`` is folded into ``g``).
* ``SIMPLEXPROJ`` and the value of ``eps`` are not specified in the paper;
  they are marked **[adaptation]** below.
* Algorithm 2 initializes ``x_0 <- 1/V``, a single point that carries no
  per-sample randomness, so with a deterministic denoiser every sample of a
  batch follows one trajectory and decodes to one class.  Section 2.1
  instead describes ``x_0`` as a prior *distribution* over the simplex.
  Both readings are kept as ``GumbelPathConfig.init`` (``"gumbel"`` is the
  default, ``"uniform"`` the paper-faithful baseline); see
  ``md/GUMBEL_SAMPLER_INITIALIZATION.md`` for the measured comparison.

All functions act on ``[..., K]`` tensors with a boolean mask ``[...]`` (see
:mod:`flows.categorical.base`).  Entries outside the mask stay exactly zero
and draw no Gumbel noise.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Callable

import torch
from torch.nn import functional as F

try:
    from .base import (
        argmax_decode,
        batch_time,
        endpoint_margin,
        gumbel_start_state,
        project_to_simplex,
        sample_gumbel,
        simplex_violation,
        uniform_state,
        validate_categorical,
        validate_labels,
    )
except ImportError:  # Support the project's historical top-level import layout.
    from flows.categorical.base import (
        argmax_decode,
        batch_time,
        endpoint_margin,
        gumbel_start_state,
        project_to_simplex,
        sample_gumbel,
        simplex_violation,
        uniform_state,
        validate_categorical,
        validate_labels,
    )


# A denoiser maps (x_t [B,...,K], time [B]) to clean-class logits [B,...,K].
Denoiser = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]

# Sampler initializations: "uniform" is Algorithm 2 as printed, "gumbel" the
# stochastic start.  See GumbelPathConfig.init.
INITIALIZATIONS = frozenset({"gumbel", "uniform"})


# --------------------------------------------
# Data Classes
# --------------------------------------------

@dataclass(frozen=True)
class GumbelPathConfig:
    """Serializable Gumbel-Softmax path and sampler settings.

    Defaults are the paper's Appendix G.2 values.  ``gumbel_eps`` and
    ``simplex_proj_tolerance`` are **[adaptation]**: the paper uses ``eps``
    and ``SIMPLEXPROJ`` without giving a value or definition.

    ``init`` selects the sampler start and is also **[adaptation]**:

    ``"gumbel"``
        ``x_0 = softmax((g/beta) / tau_max)``, one Gumbel draw per variable.
        The project default, because the literal ``1/K`` start removes all
        per-sample randomness from the categorical process.
    ``"uniform"``
        ``x_0 = 1/K``, Algorithm 2 as printed.  The declared paper-faithful
        baseline, kept so the reproduction numbers stay on the record.

    Both are retained; ``md/GUMBEL_SAMPLER_INITIALIZATION.md`` records the
    measured comparison and the reason the default is ``"gumbel"``.
    """

    tau_max: float = 10.0
    lambda_decay: float = 3.0
    beta: float = 2.0
    gumbel_eps: float = 1e-10
    steps: int = 100
    decoder: str = "argmax"
    simplex_proj: bool = True
    # A projection that moves any entry of a variable by more than this is
    # counted as an activation.  Below it, projection only absorbs rounding.
    simplex_proj_tolerance: float = 1e-6
    init: str = "gumbel"

    def __post_init__(self) -> None:
        if not math.isfinite(self.tau_max) or self.tau_max <= 0:
            raise ValueError("tau_max must be finite and positive")
        if not math.isfinite(self.lambda_decay) or self.lambda_decay <= 0:
            raise ValueError("lambda_decay must be finite and positive")
        if not math.isfinite(self.beta) or self.beta < 1:
            raise ValueError("beta must be finite and at least 1 (Appendix G.2)")
        if not math.isfinite(self.gumbel_eps) or not 0 < self.gumbel_eps < 1e-3:
            raise ValueError("gumbel_eps must be in (0, 1e-3)")
        if not isinstance(self.steps, int) or isinstance(self.steps, bool) or self.steps < 1:
            raise ValueError("steps must be a positive integer")
        if self.decoder != "argmax":
            raise ValueError("decoder currently supports only 'argmax' (Algorithm 2)")
        if not isinstance(self.simplex_proj, bool):
            raise ValueError("simplex_proj must be a bool")
        if not math.isfinite(self.simplex_proj_tolerance) or self.simplex_proj_tolerance <= 0:
            raise ValueError("simplex_proj_tolerance must be finite and positive")
        if self.init not in INITIALIZATIONS:
            raise ValueError(
                f"init must be one of {sorted(INITIALIZATIONS)}: "
                "'gumbel' is the stochastic start, 'uniform' the paper's 1/K"
            )

    @property
    def tau_min(self) -> float:
        """Temperature at ``t = 1``: ``tau_max * exp(-lambda)``."""
        return self.tau_max * math.exp(-self.lambda_decay)

    @property
    def stochastic_start(self) -> bool:
        """Whether the sampler start consumes random numbers."""
        return self.init == "gumbel"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GumbelStep:
    """Result of one Algorithm 2 Euler step."""

    state: torch.Tensor
    velocity: torch.Tensor
    projection_activations: int
    max_projection_shift: float


@dataclass
class CategoricalSamples:
    """Endpoint of Algorithm 2 for one categorical field."""

    state: torch.Tensor            # [B,...,K] simplex state at t = 1
    classes: torch.Tensor          # [B,...] argmax classes, fill value outside the mask
    margin: torch.Tensor           # [B,...] largest minus second-largest endpoint entry
    mask: torch.Tensor             # [B,...]
    steps: int
    projection_activations: int    # SIMPLEXPROJ activations summed over steps and variables
    max_projection_shift: float
    max_tangency_error: float      # max |sum_i u_i| over steps and variables
    min_entry: float               # most negative entry seen after any step (0 if none)
    max_sum_error: float           # max |sum_i x_i - 1| seen after any step
    init: str                      # sampler initialization actually used


# --------------------------------------------
# Gumbel-Softmax path
# --------------------------------------------

def _tangency_tolerance(dtype: torch.dtype) -> float:
    if dtype == torch.float64:
        return 1e-12
    if dtype == torch.float32:
        return 1e-6
    return 1e-2


def target_win_probability(num_classes: int, beta: float) -> float:
    """``P(argmax x_t = k) = exp(beta) / (exp(beta) + K - 1)``, constant in ``t``.

    Under Eq. 9 the ranking of ``x_t`` is the ranking of ``e_k + g/beta``.
    """
    return math.exp(beta) / (math.exp(beta) + num_classes - 1)


class GumbelSoftmaxPath:
    """Gumbel-Softmax interpolant, inference field, and Algorithm 2 sampler."""

    def __init__(self, config: GumbelPathConfig | None = None):
        self.config = config or GumbelPathConfig()

    # ---------------- schedule ----------------

    def temperature(self, time: torch.Tensor | float) -> torch.Tensor:
        """Eq. 8: ``tau(t) = tau_max * exp(-lambda * t)``."""
        time = torch.as_tensor(time)
        return self.config.tau_max * torch.exp(-self.config.lambda_decay * time)

    def _rate(self, time: torch.Tensor | float, x: torch.Tensor) -> torch.Tensor:
        """``lambda / tau(t)`` broadcast to ``[B, 1, ..., 1]`` against ``x``."""
        return self.config.lambda_decay / self.temperature(batch_time(time, x))

    # ---------------- training path ----------------

    def sample_gumbel(
        self,
        mask: torch.Tensor,
        num_classes: int,
        *,
        dtype: torch.dtype = torch.float32,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """One Gumbel vector per masked variable, zeros elsewhere (Algorithm 1)."""
        return sample_gumbel(mask, num_classes, eps=self.config.gumbel_eps, dtype=dtype, generator=generator)

    def interpolate_with_noise(
        self,
        labels: torch.Tensor,
        gumbel: torch.Tensor,
        time: torch.Tensor | float,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Eq. 9 at a given Gumbel draw: ``softmax((e_k + g/beta) / tau(t))``.

        The logits are built first and passed through a log-sum-exp softmax.
        """
        validate_categorical(gumbel, mask, "gumbel")
        num_classes = gumbel.shape[-1]
        labels = validate_labels(labels, mask, num_classes)
        one_hot = F.one_hot(labels, num_classes).to(gumbel.dtype)
        tau = self.temperature(batch_time(time, gumbel))
        logits = (one_hot + gumbel / self.config.beta) / tau
        state = torch.softmax(logits, dim=-1) * mask.unsqueeze(-1).to(gumbel.dtype)
        if not bool(torch.isfinite(state).all()):
            raise FloatingPointError("non-finite Gumbel-Softmax interpolant")
        return state

    def sample_path(
        self,
        labels: torch.Tensor,
        time: torch.Tensor | float,
        mask: torch.Tensor,
        num_classes: int,
        *,
        dtype: torch.dtype = torch.float32,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Draw fresh Gumbel noise and return the Eq. 9 training state ``x_t``."""
        gumbel = self.sample_gumbel(mask, num_classes, dtype=dtype, generator=generator)
        return self.interpolate_with_noise(labels, gumbel, time, mask)

    def path_velocity(
        self,
        labels: torch.Tensor,
        gumbel: torch.Tensor,
        time: torch.Tensor | float,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Eq. 10: exact ``d x_t / dt`` of Eq. 9 with ``g`` held fixed.

        ``u_i = (lambda/tau) x_i (a_i - <x, a>)`` with ``a = e_k + g/beta``.
        Used only to measure how far the inference field (Eq. 13) is from the
        derivative of the training interpolant; the sampler never uses it.
        """
        state = self.interpolate_with_noise(labels, gumbel, time, mask)
        num_classes = gumbel.shape[-1]
        one_hot = F.one_hot(validate_labels(labels, mask, num_classes), num_classes).to(gumbel.dtype)
        logits = one_hot + gumbel / self.config.beta
        mean_logit = (state * logits).sum(dim=-1, keepdim=True)
        velocity = self._rate(time, state) * state * (logits - mean_logit)
        return velocity * mask.unsqueeze(-1).to(state.dtype)

    # ---------------- inference field ----------------

    def conditional_velocity(
        self,
        x_t: torch.Tensor,
        labels: torch.Tensor,
        time: torch.Tensor | float,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Eq. 13: ``(lambda / tau(t)) * x_{t,k} * (e_k - x_t)``."""
        validate_categorical(x_t, mask, "x_t")
        num_classes = x_t.shape[-1]
        one_hot = F.one_hot(validate_labels(labels, mask, num_classes), num_classes).to(x_t.dtype)
        target_mass = (x_t * one_hot).sum(dim=-1, keepdim=True)
        velocity = self._rate(time, x_t) * target_mass * (one_hot - x_t)
        return velocity * mask.unsqueeze(-1).to(x_t.dtype)

    def marginal_velocity(
        self,
        x_t: torch.Tensor,
        probabilities: torch.Tensor,
        time: torch.Tensor | float,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Eq. 12 in its ``O(K)`` closed form.

        ``sum_k p_k (lambda/tau) x_k (e_k - x) = (lambda/tau)(x * p - x * <x, p>)``
        where ``p = x_theta(x_t, t)`` is the predicted clean-class distribution.
        """
        validate_categorical(x_t, mask, "x_t")
        if probabilities.shape != x_t.shape:
            raise ValueError("probabilities must have the same shape as x_t")
        overlap = (x_t * probabilities).sum(dim=-1, keepdim=True)
        velocity = self._rate(time, x_t) * (x_t * probabilities - x_t * overlap)
        return velocity * mask.unsqueeze(-1).to(x_t.dtype)

    # ---------------- sampler (Algorithm 2) ----------------

    def initial_state(
        self,
        mask: torch.Tensor,
        num_classes: int,
        dtype: torch.dtype = torch.float32,
        *,
        generator: torch.Generator | None = None,
        init: str | None = None,
    ) -> torch.Tensor:
        """Sampler start for every masked variable; zeros elsewhere.

        ``init`` defaults to ``self.config.init``:

        * ``"uniform"`` -- ``1/K``, Algorithm 2 as printed, no randomness.
        * ``"gumbel"``  -- ``softmax((g/beta) / tau_max)``, one Gumbel draw
          per variable, which is the only source of per-sample variation in
          a standalone categorical field.
        """
        init = self.config.init if init is None else init
        if init == "uniform":
            return uniform_state(mask, num_classes, dtype)
        if init == "gumbel":
            return gumbel_start_state(
                mask,
                num_classes,
                beta=self.config.beta,
                tau_max=self.config.tau_max,
                eps=self.config.gumbel_eps,
                dtype=dtype,
                generator=generator,
            )
        raise ValueError(f"init must be one of {sorted(INITIALIZATIONS)}")

    def euler_step(
        self,
        x_t: torch.Tensor,
        probabilities: torch.Tensor,
        time: torch.Tensor | float,
        dt: float,
        mask: torch.Tensor,
    ) -> GumbelStep:
        """One Algorithm 2 update: ``x <- SIMPLEXPROJ(x + dt * u_theta(x))``.

        Asserts Proposition 2 (``sum_i u_i = 0``) for every masked variable.
        ``SIMPLEXPROJ`` is the Euclidean projection onto the simplex
        **[adaptation]**; a projection that moves an entry by more than
        ``simplex_proj_tolerance`` is counted as an activation.
        """
        velocity = self.marginal_velocity(x_t, probabilities, time, mask)
        tangency = velocity.sum(dim=-1).abs()
        if bool(mask.any()) and float(tangency[mask].max()) > _tangency_tolerance(velocity.dtype):
            raise FloatingPointError(
                f"categorical velocity leaves the simplex tangent space: max |sum u| = {float(tangency[mask].max()):.3e}"
            )
        mask_values = mask.unsqueeze(-1).to(x_t.dtype)
        state = x_t + dt * velocity
        activations = 0
        max_shift = 0.0
        if self.config.simplex_proj:
            projected = project_to_simplex(state)
            shift = (projected - state).abs().amax(dim=-1)
            if bool(mask.any()):
                activations = int((shift[mask] > self.config.simplex_proj_tolerance).sum())
                max_shift = float(shift[mask].max())
            state = projected
        state = state * mask_values
        if not bool(torch.isfinite(state).all()):
            raise FloatingPointError("non-finite categorical state after Euler step")
        return GumbelStep(state, velocity, activations, max_shift)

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
    ) -> CategoricalSamples:
        """Algorithm 2 for one standalone categorical field.

        Starts from :meth:`initial_state`, integrates on ``t_n = n / N`` for
        ``n = 0..N-1`` with ``x_theta = softmax(denoiser(x_t, t_n))``, and
        decodes by argmax at ``t = 1``.  The joint molecular sampler calls
        :meth:`euler_step` directly instead of this method.

        The integration itself draws no random numbers, so with
        ``init="uniform"`` the whole routine is deterministic given the
        denoiser and every sample of a batch follows one trajectory.  With
        ``init="gumbel"`` (the default) the start is the only random draw;
        pass ``generator`` to make it reproducible.
        """
        steps = self.config.steps if steps is None else steps
        if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
            raise ValueError("steps must be a positive integer")
        if mask.ndim < 1 or mask.dtype != torch.bool:
            raise ValueError("mask must be bool with shape [B, ...]")

        init = self.config.init if init is None else init
        state = self.initial_state(mask, num_classes, dtype, generator=generator, init=init)
        batch = mask.shape[0]
        dt = 1.0 / steps
        activations = 0
        max_shift = 0.0
        max_tangency = 0.0
        min_entry = 0.0
        max_sum_error = 0.0
        for index in range(steps):
            time = torch.full((batch,), index * dt, dtype=dtype, device=mask.device)
            logits = denoiser(state, time)
            if logits.shape != state.shape:
                raise ValueError(f"denoiser must return logits of shape {tuple(state.shape)}")
            probabilities = torch.softmax(logits.to(dtype), dim=-1)
            step = self.euler_step(state, probabilities, time, dt, mask)
            state = step.state
            activations += step.projection_activations
            max_shift = max(max_shift, step.max_projection_shift)
            if bool(mask.any()):
                max_tangency = max(max_tangency, float(step.velocity.sum(dim=-1).abs()[mask].max()))
            negative, sum_error = simplex_violation(state, mask)
            min_entry = min(min_entry, negative)
            max_sum_error = max(max_sum_error, sum_error)

        return CategoricalSamples(
            state=state,
            classes=argmax_decode(state, mask, fill_value),
            margin=endpoint_margin(state, mask),
            mask=mask,
            steps=steps,
            projection_activations=activations,
            max_projection_shift=max_shift,
            max_tangency_error=max_tangency,
            min_entry=min_entry,
            max_sum_error=max_sum_error,
            init=init,
        )

    def decode(self, x: torch.Tensor, mask: torch.Tensor, fill_value: int = 0) -> torch.Tensor:
        """Algorithm 2 decoder (argmax)."""
        return argmax_decode(x, mask, fill_value)

    # ---------------- diagnostics ----------------

    def class_log_likelihood(
        self, x_t: torch.Tensor, time: torch.Tensor | float, mask: torch.Tensor
    ) -> torch.Tensor:
        """Exact ``log p(x_t | k)`` under Eq. 9, up to a ``k``-independent constant.

        Diagnostic only (loss floors and oracle denoisers on synthetic data);
        the model never sees it.  With ``y = tau(t) log x_t`` one has
        ``y = e_k + g/beta + c`` for an unknown shift ``c``, and the i.i.d.
        Gumbel(0, 1/beta) noise integrated over the shift gives

            log p(x_t | k) = const - K * log sum_i exp(-beta * (y_i - delta_ik)).

        Because ``x_t -> y`` is invertible for known ``t``, the posterior over
        ``k`` given ``(x_t, t)`` does not depend on ``t``.
        """
        validate_categorical(x_t, mask, "x_t")
        num_classes = x_t.shape[-1]
        tiny = torch.finfo(x_t.dtype).tiny
        scaled_log = self.temperature(batch_time(time, x_t)) * torch.log(x_t.clamp_min(tiny))
        base = -self.config.beta * scaled_log
        shifts = self.config.beta * torch.eye(num_classes, dtype=x_t.dtype, device=x_t.device)
        # [..., k, i] = -beta * (y_i - delta_ik); log-sum-exp over i.
        log_norm = torch.logsumexp(base.unsqueeze(-2) + shifts, dim=-1)
        return -num_classes * log_norm * mask.unsqueeze(-1).to(x_t.dtype)


__all__ = [
    "INITIALIZATIONS",
    "CategoricalSamples",
    "Denoiser",
    "GumbelPathConfig",
    "GumbelSoftmaxPath",
    "GumbelStep",
    "target_win_probability",
]
