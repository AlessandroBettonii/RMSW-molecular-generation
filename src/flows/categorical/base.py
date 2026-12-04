"""Shared categorical-flow helpers: Gumbel draws, masks, simplex utilities.

Every function here acts on the last dimension ``[..., K]`` of a tensor and
takes a boolean mask ``[...]`` selecting the categorical variables that take
part in the process.  Atoms (``[B,N,K]`` with ``atom_mask``) and canonical
bond pairs (``[B,N,N,K]`` with :func:`upper_pair_mask`) therefore share one
implementation.  Entries outside the mask are kept at exactly zero.

Bonds are one variable per *unordered* pair.  Path construction, velocities
and integration act on the upper triangle only, and
:func:`mirror_upper_triangle` copies those values to the lower triangle, so
the two directed slots are always exact copies, never independent draws.
"""

from __future__ import annotations

import math

import torch


# --------------------------------------------
# Validation
# --------------------------------------------

def validate_categorical(x: torch.Tensor, mask: torch.Tensor, name: str = "x") -> None:
    """Check that ``x`` is ``[..., K]`` with a matching boolean ``mask`` ``[...]``."""
    if x.ndim < 2:
        raise ValueError(f"{name} must have shape [B, ..., K]")
    if mask.dtype != torch.bool or mask.shape != x.shape[:-1]:
        raise ValueError(f"mask must be bool with shape {tuple(x.shape[:-1])} matching {name}[..., K]")
    if mask.device != x.device:
        raise ValueError(f"mask and {name} must be on the same device")
    if x.shape[-1] < 2:
        raise ValueError("categorical variables need at least two classes")


def validate_labels(labels: torch.Tensor, mask: torch.Tensor, num_classes: int) -> torch.Tensor:
    """Return labels with masked-out entries replaced by class 0.

    Labels outside ``mask`` are padding placeholders and may hold any value;
    they are never used as targets.  Labels inside ``mask`` must be valid IDs.
    """
    if labels.dtype not in (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8):
        raise ValueError("labels must have an integer dtype")
    if labels.shape != mask.shape or mask.dtype != torch.bool:
        raise ValueError("labels and mask must have the same shape, with a bool mask")
    labels = labels.long()
    real = labels[mask]
    if real.numel() and bool(((real < 0) | (real >= num_classes)).any()):
        raise ValueError(f"labels on real entries must be in [0, {num_classes})")
    return torch.where(mask, labels, torch.zeros_like(labels))


def batch_time(time: torch.Tensor | float, x: torch.Tensor) -> torch.Tensor:
    """Broadcast one time per batch item to ``[B, 1, ..., 1]`` matching ``x``."""
    time_tensor = torch.as_tensor(time, dtype=x.dtype, device=x.device)
    if time_tensor.ndim == 0:
        time_tensor = time_tensor.expand(x.shape[0])
    if time_tensor.shape != (x.shape[0],):
        raise ValueError("time must be a scalar or have shape [B]")
    if not bool(torch.isfinite(time_tensor).all()) or bool(((time_tensor < 0) | (time_tensor > 1)).any()):
        raise ValueError("time values must be finite and in [0,1]")
    return time_tensor.reshape(x.shape[0], *([1] * (x.ndim - 1)))


# --------------------------------------------
# Masks and bond symmetry
# --------------------------------------------

def upper_pair_mask(pair_mask: torch.Tensor) -> torch.Tensor:
    """Canonical unordered pairs: ``pair_mask & triu(ones(N,N), diagonal=1)``."""
    if pair_mask.ndim != 3 or pair_mask.shape[1] != pair_mask.shape[2] or pair_mask.dtype != torch.bool:
        raise ValueError("pair_mask must be bool with shape [B,N,N]")
    nodes = pair_mask.shape[1]
    upper = torch.ones((nodes, nodes), dtype=torch.bool, device=pair_mask.device).triu(diagonal=1)
    return pair_mask & upper[None, :, :]


def mirror_upper_triangle(x: torch.Tensor, upper_mask: torch.Tensor) -> torch.Tensor:
    """Copy upper-triangle entries to the lower triangle and zero everything else.

    ``x`` is ``[B,N,N,K]``.  The result holds ``x[:,i,j]`` at both ``(i,j)``
    and ``(j,i)`` for every canonical pair, and zeros on the diagonal and on
    pairs outside ``upper_mask``.  It is a copy, not an average, so the two
    slots are bitwise identical.
    """
    if x.ndim != 4 or x.shape[1] != x.shape[2]:
        raise ValueError("pair tensor must have shape [B,N,N,K]")
    if upper_mask.shape != x.shape[:3] or upper_mask.dtype != torch.bool:
        raise ValueError("upper_mask must be bool with shape [B,N,N]")
    if bool((upper_mask & upper_mask.transpose(1, 2)).any()):
        raise ValueError("upper_mask must not select both (i,j) and (j,i)")
    upper = torch.where(upper_mask.unsqueeze(-1), x, torch.zeros_like(x))
    return upper + upper.transpose(1, 2)


# --------------------------------------------
# G: Gumbel noise
# --------------------------------------------

def sample_gumbel(
    mask: torch.Tensor,
    num_classes: int,
    *,
    eps: float,
    dtype: torch.dtype = torch.float32,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Draw one i.i.d. Gumbel vector per masked variable (Algorithm 1).

    ``g = -log(-log(U + eps) + eps)`` with ``U ~ Uniform(0,1)^K``.  Exactly
    ``mask.sum() * K`` uniforms are consumed, in row-major order of the masked
    entries, so padding, diagonal pairs and lower-triangle bond slots draw
    nothing and padded width does not change the random stream.  Returns
    ``[*mask.shape, K]`` with zeros outside the mask.
    """
    if mask.dtype != torch.bool:
        raise ValueError("mask must be bool")
    if not isinstance(num_classes, int) or num_classes < 2:
        raise ValueError("num_classes must be an integer of at least 2")
    if not eps > 0:
        raise ValueError("eps must be positive")
    count = int(mask.sum())
    uniform = torch.rand((count, num_classes), dtype=dtype, device=mask.device, generator=generator)
    draws = -torch.log(-torch.log(uniform + eps) + eps)
    gumbel = torch.zeros((*mask.shape, num_classes), dtype=dtype, device=mask.device)
    gumbel[mask] = draws
    return gumbel


# --------------------------------------------
# F: Uniform draws on the positive orthant of the unit sphere
# --------------------------------------------

def sample_uniform_sphere(
    mask: torch.Tensor,
    num_classes: int,
    *,
    dtype: torch.dtype = torch.float32,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """One uniform draw on ``S^{K-1}_+`` per masked variable; zeros elsewhere.

    ``s = h / ||h||`` with ``h_i = sqrt(2) * erfinv(U_i)``, ``U ~ Uniform(0,1)^K``,
    so ``h`` is ``K`` i.i.d. half-normals and ``s`` is uniform on the positive
    orthant of the unit sphere.  
    
    Why does this correspond to a Dirichlet distribution?
    On the simplex, ``p = s**2`` is exactly ``Dirichlet(1/2, ..., 1/2)``, the Jeffreys prior and the Fisher-Rao volume
    measure (Fisher-Flow §3.2 / §3.5, ``md/FISHER_FLOW_IMPLEMENTATION.md`` §9).

    Mirrors :func:`sample_gumbel`'s draw-count contract: exactly
    ``mask.sum() * K`` uniforms in one call, in row-major order of the masked
    entries, so padding, diagonal pairs, lower-triangle bond slots and padded
    width consume nothing.  The inverse-CDF route is used instead of ``randn``
    because ``randn`` consumes the CPU normal stream in cached pairs.
    """
    if mask.dtype != torch.bool:
        raise ValueError("mask must be bool")
    if not isinstance(num_classes, int) or num_classes < 2:
        raise ValueError("num_classes must be an integer of at least 2")
    
    count = int(mask.sum())
    
    # "inverse transform sampling method": To generate random numbers following a particular distribution, you can:
    #   1. Generate a uniform random number between 0 and 1.
    #   2. Apply the inverse cumulative distribution function (inverse CDF) of your desired distribution.
    
    # 1) Generate num_classes-independent uniform random variables
    uniform = torch.rand((count, num_classes), dtype=dtype, device=mask.device, generator=generator)
    
    # 2) Transform uniform variables into half-normal variables (positive-only Normal Distribution)
    # using the .erfinv based on the "inverse transform sampling method".
    # For a half-normal distribution, a convenient experssion is: sqrt{2} * erf^{-1}(U)
    half_normal = torch.erfinv(uniform.clamp(0.0, 1.0 - 2.0**-24)) * math.sqrt(2.0)
    
    # 3) Compute the norm
    norm = half_normal.norm(dim=-1, keepdim=True)
    if count and bool((norm == 0).any()):
        raise FloatingPointError("all-zero half-normal draw; cannot normalize onto the sphere")
    
    # 4) Apply mask and normalize every categorical value => Project them onto the unit sphere
    state = torch.zeros((*mask.shape, num_classes), dtype=dtype, device=mask.device)
    state[mask] = half_normal / norm
    
    return state


def sphere_violation(s: torch.Tensor, mask: torch.Tensor) -> tuple[float, float]:
    """Return ``(most negative entry, largest | ||s||_2 - 1 |)`` over masked variables."""
    validate_categorical(s, mask, "s")
    if not bool(mask.any()):
        return 0.0, 0.0
    real = s[mask]
    return float(real.min().clamp_max(0.0)), float((real.norm(dim=-1) - 1.0).abs().max())


# --------------------------------------------
# Simplex utilities
# --------------------------------------------

def project_to_simplex(x: torch.Tensor) -> torch.Tensor:
    """Euclidean projection of each ``[..., K]`` vector onto the probability simplex.

    Solves ``argmin_w ||w - x||_2`` subject to ``w >= 0`` and ``sum(w) = 1``
    with the sort-based method (Held et al. 1974; Duchi et al. 2008).  A point
    already in the simplex is returned unchanged up to rounding.
    """
    if x.shape[-1] < 1:
        raise ValueError("x must have a non-empty class dimension")
    num_classes = x.shape[-1]
    sorted_x, _ = torch.sort(x, dim=-1, descending=True)
    cumulative = sorted_x.cumsum(dim=-1) - 1.0
    ranks = torch.arange(1, num_classes + 1, dtype=x.dtype, device=x.device)
    support = sorted_x - cumulative / ranks > 0
    # The condition holds on a prefix of the sorted entries; its length is rho.
    rho = support.sum(dim=-1, keepdim=True).clamp_min(1)
    threshold = cumulative.gather(-1, rho - 1) / rho.to(x.dtype)
    return (x - threshold).clamp_min(0.0)


def simplex_violation(x: torch.Tensor, mask: torch.Tensor) -> tuple[float, float]:
    """Return ``(most negative entry, largest |sum - 1|)`` over masked variables."""
    validate_categorical(x, mask)
    if not bool(mask.any()):
        return 0.0, 0.0
    real = x[mask]
    return float(real.min().clamp_max(0.0)), float((real.sum(dim=-1) - 1.0).abs().max())


def endpoint_margin(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Largest minus second-largest entry per variable; zero outside the mask."""
    validate_categorical(x, mask)
    top_two = x.topk(2, dim=-1).values
    return (top_two[..., 0] - top_two[..., 1]) * mask.to(x.dtype)


def argmax_decode(x: torch.Tensor, mask: torch.Tensor, fill_value: int = 0) -> torch.Tensor:
    """Algorithm 2 decoder: ``argmax`` per masked variable, ``fill_value`` elsewhere.

    The default fill value ``0`` matches the clean-batch padding convention
    and the ``NO_BOND`` class on the bond diagonal and padded pairs.
    """
    validate_categorical(x, mask)
    classes = x.argmax(dim=-1)
    return torch.where(mask, classes, torch.full_like(classes, fill_value))


# --------------------------------------------
# Initial Generative States
# --------------------------------------------

# UNIFORM INITIALIZATION (No randomness)
def uniform_state(mask: torch.Tensor, num_classes: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """``1/K`` on every masked variable and zero elsewhere (Algorithm 2 start)."""
    if mask.dtype != torch.bool:
        raise ValueError("mask must be bool")
    if not isinstance(num_classes, int) or num_classes < 2:
        raise ValueError("num_classes must be an integer of at least 2")
    state = torch.full((*mask.shape, num_classes), 1.0 / num_classes, dtype=dtype, device=mask.device)
    return state * mask.unsqueeze(-1).to(dtype)

# GUMBEL-BASED STOCHASTIC INITIALIZATION
def gumbel_start_state(
    mask: torch.Tensor,
    num_classes: int,
    *,
    beta: float,
    tau_max: float,
    eps: float,
    dtype: torch.dtype = torch.float32,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Stochastic sampler start ``softmax((g / beta) / tau_max)``; zeros outside the mask.

    This is the training interpolant of Eq. 9 at ``t = 0`` with the clean
    one-hot term dropped, so it needs no label and no class-frequency prior.
    It is the Gumbel-start variant of the Algorithm 2 initialization
    **[adaptation]**: Algorithm 2 writes ``x_0 <- 1/V`` (see
    :func:`uniform_state`), which carries no per-sample randomness, while
    Section 2.1 of the paper describes ``x_0`` as a prior distribution over
    the simplex with "equal probability of sampling x near any vertex".  The
    training path never presents exactly ``1/K`` either: at ``tau_max = 10``
    its states deviate from uniform by ~0.022 on average.  Both starts are
    retained; see ``md/GUMBEL_SAMPLER_INITIALIZATION.md`` for the measured
    comparison.

    Draws exactly ``mask.sum() * num_classes`` uniforms through
    :func:`sample_gumbel`, so padding and lower-triangle bond slots consume
    no randomness and padded width does not change the stream.
    """
    if not beta >= 1:
        raise ValueError("beta must be at least 1")
    if not tau_max > 0:
        raise ValueError("tau_max must be positive")
    gumbel = sample_gumbel(mask, num_classes, eps=eps, dtype=dtype, generator=generator)
    state = torch.softmax(gumbel / (beta * tau_max), dim=-1)
    return state * mask.unsqueeze(-1).to(dtype)


__all__ = [
    "argmax_decode",
    "batch_time",
    "endpoint_margin",
    "gumbel_start_state",
    "mirror_upper_triangle",
    "project_to_simplex",
    "sample_gumbel",
    "sample_uniform_sphere",
    "simplex_violation",
    "sphere_violation",
    "uniform_state",
    "upper_pair_mask",
    "validate_categorical",
    "validate_labels",
]
