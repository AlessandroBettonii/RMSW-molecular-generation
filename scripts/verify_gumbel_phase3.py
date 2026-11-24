"""Phase 3 measured checks for Gumbel-Softmax flow matching on synthetic data.

Records the values requested by the "Phase 3 verification" table of
``md/EGNN_AND_GUMBEL_IMPLEMENTATION.md``:

1. Numerical checks of the path (boundary, numerics, velocity identities,
   finite differences, target-win rate, oracle endpoint).
2. Synthetic recovery for one variable with a known imbalanced law, and for
   several correlated variables with a known joint table.

Each synthetic case uses two denoisers:

* the exact Bayes posterior ``p(k | x_t)`` under Eq. 9 (no training error), which
  isolates the behaviour of the path and Algorithm 2 sampler; and
* a small MLP trained with the Eq. 11 cross-entropy on Eq. 9 states, which
  tests the training objective end to end against the exact loss floor.

The generated argmax law is compared with the true law by total variation at
``N_steps`` in ``{25, 50, 100, 200}``.  Results go to a JSON file.

Usage::

    python scripts/verify_gumbel_phase3.py --output outputs/phase3/gumbel_synthetic.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
import platform
import sys
import time as wallclock

import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from flows.categorical.gumbel_flow import (  # noqa: E402
    GumbelPathConfig,
    GumbelSoftmaxPath,
    target_win_probability,
)
from training.losses import categorical_cross_entropy  # noqa: E402

STEP_COUNTS = (25, 50, 100, 200)
SINGLE_LAW = (0.50, 0.35, 0.08, 0.05, 0.02)
# Both retained sampler initializations: the project default first, then the
# paper-faithful baseline.  See md/GUMBEL_SAMPLER_INITIALIZATION.md.
SAMPLER_INITS = ("gumbel", "uniform")


# --------------------------------------------
# Synthetic laws
# --------------------------------------------

def correlated_joint_table(num_classes: int = 3, num_variables: int = 3) -> torch.Tensor:
    """A strongly coupled joint law over ``K**V`` configurations (float64)."""
    table = torch.full((num_classes,) * num_variables, 0.05 / num_classes**num_variables, dtype=torch.float64)
    table[0, 0, 0] += 0.40
    table[1, 1, 0] += 0.25
    table[2, 0, 1] += 0.15
    table[0, 2, 2] += 0.10
    table[1, 2, 1] += 0.05
    return table / table.sum()


class SyntheticLaw:
    """A categorical law over ``V`` variables with ``K`` classes each."""

    def __init__(self, table: torch.Tensor):
        self.table = table / table.sum()
        self.num_variables = table.ndim
        self.num_classes = table.shape[0]
        self.configs = torch.tensor(
            list(itertools.product(range(self.num_classes), repeat=self.num_variables)), dtype=torch.long
        )
        self.flat = self.table.reshape(-1)

    def sample(self, count: int, generator: torch.Generator) -> torch.Tensor:
        index = torch.multinomial(self.flat, count, replacement=True, generator=generator)
        return self.configs[index]

    def config_index(self, labels: torch.Tensor) -> torch.Tensor:
        index = torch.zeros(labels.shape[0], dtype=torch.long)
        for variable in range(self.num_variables):
            index = index * self.num_classes + labels[:, variable]
        return index

    def empirical(self, labels: torch.Tensor) -> torch.Tensor:
        counts = torch.bincount(self.config_index(labels), minlength=self.flat.numel()).double()
        return counts / counts.sum()

    def marginals(self) -> list[list[float]]:
        dims = range(self.num_variables)
        if self.num_variables == 1:
            return [self.table.tolist()]
        return [
            self.table.sum(dim=tuple(d for d in dims if d != v)).tolist() for v in dims
        ]


def bayes_denoiser(path: GumbelSoftmaxPath, law: SyntheticLaw):
    """Exact per-variable posterior marginals ``p(k_v | x_t)`` (log-probabilities)."""
    log_joint = torch.log(law.flat)
    configs = law.configs  # [C, V]

    def denoiser(x_t: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        x64 = x_t.double()
        mask = torch.ones(x64.shape[:-1], dtype=torch.bool)
        log_likelihood = path.class_log_likelihood(x64, time.double(), mask)  # [B, V, K]
        per_config = torch.stack(
            [log_likelihood[:, v, configs[:, v]] for v in range(law.num_variables)], dim=0
        ).sum(0)  # [B, C]
        joint = log_joint[None, :] + per_config
        marginals = []
        for v in range(law.num_variables):
            member = torch.nn.functional.one_hot(configs[:, v], law.num_classes).bool()  # [C, K]
            scores = joint[:, :, None].masked_fill(~member[None], float("-inf"))
            marginals.append(torch.logsumexp(scores, dim=1))
        log_posterior = torch.stack(marginals, dim=1)
        return (log_posterior - torch.logsumexp(log_posterior, dim=-1, keepdim=True)).to(x_t.dtype)

    return denoiser


class MLPDenoiser(nn.Module):
    """Clean-class logits from the concatenated simplex states and time."""

    def __init__(self, num_variables: int, num_classes: int, hidden: int = 256, time_features: int = 16):
        super().__init__()
        self.num_variables = num_variables
        self.num_classes = num_classes
        self.time_features = time_features
        self.net = nn.Sequential(
            nn.Linear(num_variables * num_classes + time_features, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, num_variables * num_classes),
        )

    def forward(self, x_t: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        half = self.time_features // 2
        frequencies = torch.exp(torch.arange(half, dtype=x_t.dtype) * (-math.log(1000.0) / max(half - 1, 1)))
        angles = time[:, None] * frequencies[None, :] * 100.0
        features = torch.cat((x_t.flatten(1), angles.sin(), angles.cos()), dim=-1)
        return self.net(features).view(-1, self.num_variables, self.num_classes)


# --------------------------------------------
# Measurements
# --------------------------------------------

def total_variation(p: torch.Tensor, q: torch.Tensor) -> float:
    return 0.5 * float((p - q).abs().sum())


def noisy_batch(path, law, count, generator, dtype=torch.float32):
    labels = law.sample(count, generator)
    time = torch.rand(count, generator=generator, dtype=dtype)
    mask = torch.ones(labels.shape, dtype=torch.bool)
    x_t = path.sample_path(labels, time, mask, law.num_classes, dtype=dtype, generator=generator)
    return labels, time, mask, x_t


def loss_floor(path, law, seed: int, count: int = 200_000) -> dict:
    """Eq. 11 value of the exact posterior: the best achievable loss."""
    generator = torch.Generator().manual_seed(seed)
    denoiser = bayes_denoiser(path, law)
    by_time = {}
    for t in (0.0, 0.25, 0.5, 0.75, 1.0):
        labels = law.sample(count, generator)
        mask = torch.ones(labels.shape, dtype=torch.bool)
        time = torch.full((count,), t, dtype=torch.float64)
        x_t = path.sample_path(labels, time, mask, law.num_classes, dtype=torch.float64, generator=generator)
        by_time[f"{t:.2f}"] = float(categorical_cross_entropy(denoiser(x_t, time), labels, mask=mask))
    labels, time, mask, x_t = noisy_batch(path, law, count, generator, torch.float64)
    entropy = -float(torch.xlogy(law.flat, law.flat).sum())
    marginal_entropy = sum(
        -sum(p * math.log(p) for p in m if p > 0) for m in law.marginals()
    ) / law.num_variables
    return {
        "uniform_time": float(categorical_cross_entropy(denoiser(x_t, time), labels, mask=mask)),
        "by_time": by_time,
        "prior_only_loss": marginal_entropy,
        "joint_entropy_nats": entropy,
        "monte_carlo_draws": count,
    }


def generation(path, law, denoiser, num_samples: int, *, init: str, seed: int) -> dict:
    """Algorithm 2 generation from one of the two retained starts.

    ``init="uniform"`` is Algorithm 2's printed ``x_0 <- 1/K`` and draws no
    randomness, so every sample follows one trajectory.  ``init="gumbel"``
    draws ``softmax((g/beta)/tau_max)`` per variable.
    """
    results = {}
    mask = torch.ones(num_samples, law.num_variables, dtype=torch.bool)
    for steps in STEP_COUNTS:
        samples = path.sample(denoiser, mask, law.num_classes, steps=steps, init=init,
                              generator=torch.Generator().manual_seed(seed))
        generated = law.empirical(samples.classes)
        distinct = int((generated > 0).sum())
        top = torch.topk(generated, k=min(3, distinct))
        results[str(steps)] = {
            "init": samples.init,
            "total_variation": total_variation(generated, law.flat),
            "distinct_outcomes": distinct,
            "support_size": int(law.flat.numel()),
            "top_generated": [
                {"config": law.configs[i].tolist(), "generated": float(p), "true": float(law.flat[i])}
                for p, i in zip(top.values, top.indices)
            ],
            "endpoint_margin_mean": float(samples.margin.mean()),
            "endpoint_margin_min": float(samples.margin.min()),
            "endpoint_state_example": samples.state[0].tolist(),
            "projection_activations": samples.projection_activations,
            "max_projection_shift": samples.max_projection_shift,
            "max_tangency_error": samples.max_tangency_error,
            "max_sum_error": samples.max_sum_error,
            "min_entry": samples.min_entry,
        }
    return results


def train_mlp(path, law, *, seed: int, steps: int, batch_size: int, floor: float) -> tuple[MLPDenoiser, dict]:
    torch.manual_seed(seed)
    model = MLPDenoiser(law.num_variables, law.num_classes)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=1e-5)
    train_generator = torch.Generator().manual_seed(seed + 1)
    held_out = noisy_batch(path, law, 50_000, torch.Generator().manual_seed(seed + 2))
    history = []
    started = wallclock.time()
    for step in range(1, steps + 1):
        labels, time, mask, x_t = noisy_batch(path, law, batch_size, train_generator)
        loss = categorical_cross_entropy(model(x_t, time), labels, mask=mask)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        if step % max(steps // 10, 1) == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                labels_h, time_h, mask_h, x_h = held_out
                held = float(categorical_cross_entropy(model(x_h, time_h), labels_h, mask=mask_h))
            model.train()
            history.append({"step": step, "train_loss": float(loss), "held_out_loss": held})
    model.eval()
    with torch.no_grad():
        labels_h, time_h, mask_h, x_h = held_out
        held_bayes = float(categorical_cross_entropy(
            bayes_denoiser(path, law)(x_h.double(), time_h.double()), labels_h, mask=mask_h))
    final = history[-1]["held_out_loss"]
    return model, {
        "optimizer": "AdamW(lr=1e-3, weight_decay=0) with cosine decay to 1e-5",
        "steps": steps,
        "batch_size": batch_size,
        "seed": seed,
        "history": history,
        "held_out_loss": final,
        "held_out_bayes_loss": held_bayes,
        "gap_to_bayes_on_held_out": final - held_bayes,
        "uniform_time_floor": floor,
        "train_seconds": round(wallclock.time() - started, 1),
    }


def numerical_checks(path: GumbelSoftmaxPath, seed: int) -> dict:
    generator = torch.Generator().manual_seed(seed)
    out: dict = {}

    boundary = {}
    for k in (5, 3):
        mask = torch.ones(20_000, 1, dtype=torch.bool)
        labels = torch.randint(0, k, (20_000, 1), generator=generator)
        x0 = path.sample_path(labels, 0.0, mask, k, dtype=torch.float64, generator=generator)
        deviation = (x0 - 1.0 / k).abs().amax(-1)
        boundary[f"K={k}"] = {"per_draw_mean": float(deviation.mean()), "sample_max": float(deviation.max())}
    out["interpolant_boundary_max_abs_dev_from_uniform"] = boundary

    finite = {}
    for t in (0.0, 1.0):
        mask = torch.ones(100_000, 1, dtype=torch.bool)
        labels = torch.randint(0, 5, (100_000, 1), generator=generator)
        state = path.sample_path(labels, t, mask, 5, dtype=torch.float32, generator=generator)
        finite[f"t={t}"] = {
            "all_finite": bool(torch.isfinite(state).all()),
            "min_entry": float(state.min()),
            "max_sum_error": float((state.sum(-1) - 1).abs().max()),
        }
    out["float32_softmax_numerics"] = finite

    x = torch.softmax(torch.randn(4096, 1, 5, generator=generator, dtype=torch.float64) * 2, -1)
    p = torch.softmax(torch.randn(4096, 1, 5, generator=generator, dtype=torch.float64) * 2, -1)
    mask = torch.ones(4096, 1, dtype=torch.bool)
    time = torch.rand(4096, generator=generator, dtype=torch.float64)
    class_sum = sum(
        p[..., k:k + 1] * path.conditional_velocity(x, torch.full((4096, 1), k), time, mask) for k in range(5)
    )
    vectorized = path.marginal_velocity(x, p, time, mask)
    out["velocity_equivalence_max_abs_diff_float64"] = float((vectorized - class_sum).abs().max())
    out["tangency_max_abs_sum_float64"] = float(vectorized.sum(-1).abs().max())
    v32 = path.marginal_velocity(x.float(), p.float(), time.float(), mask)
    out["tangency_max_abs_sum_float32"] = float(v32.sum(-1).abs().max())

    step = 1e-5
    labels = torch.randint(0, 5, (2048, 1), generator=generator)
    mask = torch.ones(2048, 1, dtype=torch.bool)
    zero = torch.zeros(2048, 1, 5, dtype=torch.float64)
    gumbel = path.sample_gumbel(mask, 5, dtype=torch.float64, generator=generator)
    t = 0.6
    fd13 = (path.interpolate_with_noise(labels, zero, t + step, mask)
            - path.interpolate_with_noise(labels, zero, t - step, mask)) / (2 * step)
    eq13_clean = path.conditional_velocity(path.interpolate_with_noise(labels, zero, t, mask), labels, t, mask)
    fd10 = (path.interpolate_with_noise(labels, gumbel, t + step, mask)
            - path.interpolate_with_noise(labels, gumbel, t - step, mask)) / (2 * step)
    eq10 = path.path_velocity(labels, gumbel, t, mask)
    x_noisy = path.interpolate_with_noise(labels, gumbel, t, mask)
    eq13_noisy = path.conditional_velocity(x_noisy, labels, t, mask)
    gap = (eq13_noisy - eq10).abs().amax(-1)
    out["eq13_vs_finite_difference_of_noise_free_path"] = float((eq13_clean - fd13).abs().max())
    out["eq10_vs_finite_difference_of_eq9_fixed_noise"] = float((eq10 - fd10).abs().max())
    out["eq13_minus_eq10_at_same_x_t"] = {
        "t": t, "K": 5, "draws": 2048,
        "per_draw_max_abs_mean": float(gap.mean()),
        "per_draw_max_abs_median": float(gap.median()),
        "per_draw_max_abs_max": float(gap.max()),
        "relative_to_eq10_norm_mean": float(
            ((eq13_noisy - eq10).norm(dim=-1) / eq10.norm(dim=-1).clamp_min(1e-12)).mean()),
    }

    win = {}
    for k in (5, 3):
        expected = target_win_probability(k, path.config.beta)
        rates = {}
        for t in (0.0, 0.5, 1.0):
            mask = torch.ones(200_000, 1, dtype=torch.bool)
            labels = torch.randint(0, k, (200_000, 1), generator=generator)
            state = path.sample_path(labels, t, mask, k, generator=generator)
            rates[f"t={t}"] = float((state.argmax(-1) == labels).double().mean())
        win[f"K={k}"] = {"analytic": expected, "monte_carlo_200k": rates}
    out["target_win_rate"] = win

    oracle = {}
    for k in (5, 3):
        def one_hot(x, _t):
            logits = torch.full_like(x, float("-inf"))
            logits[..., 0] = 0.0
            return logits
        samples = path.sample(one_hot, torch.ones(1, 1, dtype=torch.bool), k, dtype=torch.float64)
        oracle[f"K={k}"] = {
            "endpoint": samples.state[0, 0].tolist(),
            "margin": float(samples.margin[0, 0]),
            "argmax_correct": int(samples.classes[0, 0]) == 0,
            "projection_activations": samples.projection_activations,
            "max_projection_shift": samples.max_projection_shift,
        }
    out["oracle_one_hot_endpoint_N100"] = oracle
    out["euler_rate_bound_dt_lambda_over_tau_at_t1"] = (
        path.config.lambda_decay / path.config.tau_min / path.config.steps)
    return out


def run_case(name, path, law, args, seed) -> dict:
    print(f"[{name}] loss floor", flush=True)
    floor = loss_floor(path, law, seed)
    print(f"[{name}] Bayes-oracle generation (both starts)", flush=True)
    denoiser = bayes_denoiser(path, law)
    oracle = {
        init: generation(path, law, denoiser, args.num_samples, init=init, seed=seed + 1)
        for init in SAMPLER_INITS
    }
    print(f"[{name}] training MLP denoiser ({args.train_steps} steps)", flush=True)
    model, training = train_mlp(path, law, seed=seed, steps=args.train_steps,
                                batch_size=args.batch_size, floor=floor["uniform_time"])
    with torch.no_grad():
        trained = {
            init: generation(path, law, model, args.num_samples, init=init, seed=seed + 2)
            for init in SAMPLER_INITS
        }
    return {
        "law": {
            "num_variables": law.num_variables,
            "num_classes": law.num_classes,
            "table": law.flat.tolist(),
            "configs": law.configs.tolist(),
            "marginals": law.marginals(),
        },
        "loss_floor": floor,
        "bayes_oracle_generation": oracle,
        "trained_mlp": training,
        "trained_mlp_generation": trained,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--num-samples", type=int, default=4096)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "outputs/phase3/gumbel_synthetic_verification.json")
    args = parser.parse_args()

    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    config = GumbelPathConfig()
    path = GumbelSoftmaxPath(config)
    report = {
        "description": "Phase 3 Gumbel-Softmax flow matching: numerical checks and synthetic recovery",
        "paper": "Tang et al. 2025, arXiv:2503.17361 (PDF papers/3.3.Gumbel.pdf)",
        "gumbel_path_config": config.to_dict(),
        "seed": args.seed,
        "environment": {"torch": torch.__version__, "python": platform.python_version()},
        "sampler": (
            "Algorithm 2: Euler on t_n = n/N, SIMPLEXPROJ, argmax. Both starts are "
            "reported per case: init='gumbel' (default, x0 = softmax((g/beta)/tau_max)) "
            "and init='uniform' (paper-faithful baseline, x0 = 1/K)."
        ),
        "sampler_inits": list(SAMPLER_INITS),
    }
    print("[numerical checks]", flush=True)
    report["numerical_checks"] = numerical_checks(path, args.seed)
    single = SyntheticLaw(torch.tensor(SINGLE_LAW, dtype=torch.float64))
    report["synthetic_single_variable"] = run_case("single", path, single, args, args.seed + 10)
    correlated = SyntheticLaw(correlated_joint_table())
    report["synthetic_correlated_variables"] = run_case("correlated", path, correlated, args, args.seed + 20)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(f"wrote {args.output}")

    for case in ("synthetic_single_variable", "synthetic_correlated_variables"):
        result = report[case]
        print(f"\n== {case}")
        print(f"   loss floor (uniform t): {result['loss_floor']['uniform_time']:.4f}  "
              f"by t: {result['loss_floor']['by_time']}  prior-only: {result['loss_floor']['prior_only_loss']:.4f}")
        print(f"   trained MLP held-out loss: {result['trained_mlp']['held_out_loss']:.4f}  "
              f"(Bayes on same set {result['trained_mlp']['held_out_bayes_loss']:.4f})")
        for label in ("bayes_oracle_generation", "trained_mlp_generation"):
            for init in SAMPLER_INITS:
                row = ", ".join(
                    f"N={s}: TV={v['total_variation']:.3f} distinct={v['distinct_outcomes']}/{v['support_size']}"
                    for s, v in result[label][init].items()
                )
                print(f"   {label} [init={init}]: {row}")


if __name__ == "__main__":
    main()
