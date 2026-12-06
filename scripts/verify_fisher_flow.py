"""Gate C-b measured checks for Fisher-Flow (endpoint parameterization) on synthetic data.

Implements step 3 of ``md/FISHER_FLOW_IMPLEMENTATION.md`` §17.4.9 and the
Tier-4 comparison of §22.4:

1. Numerical records of the path (§15 rows that are records rather than
   unit-test assertions): source-to-vertex angles (M22, re-measured for the
   implemented vertex target), identifiability (M30), the Eq. 28 step
   coefficients (M10), prior moments (M7/M26), the map-then-mix angle (M11).
2. The two Phase 3 toys, with the same laws, estimator, sample count and step
   counts as ``scripts/verify_gumbel_phase3.py``: T1 (one ``K = 5`` variable)
   and T2 (three correlated ``K = 3`` variables).  Exact-oracle and trained-MLP
   rows, cross-entropy floors by ``t`` (§14.4) and the Monte-Carlo floor of the
   total-variation estimator.
3. The rare-class recovery toys at the QM9 laws (§17.4.7 item 2), on **both**
   paths: one ``K = 3`` variable at the charge law and one ``K = 5`` variable
   at the all-pairs bond law.  Every class's generated frequency is reported,
   not only total variation, together with the I14 per-``t``-bin floors for
   both paths (§17.4.7 item 1).  This is the stop gate of §17.4.9 step 3.

Oracle rows sample in float64: the float32 sampler projects off-support
states onto a cap boundary that a float64 oracle can read as just outside it.
MLP rows sample in float32, the dtype of a real run.

Usage::

    python scripts/verify_fisher_flow.py --output outputs/fisher/fisher_synthetic_verification.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import platform
import sys
import time as wallclock

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from flows.categorical.base import sample_uniform_sphere  # noqa: E402
from flows.categorical.fisher_rao_flow import (  # noqa: E402
    FisherPathConfig,
    FisherRaoPath,
    geodesic,
    geodesic_angle,
    identifiability_bound,
    log_map,
)
from flows.categorical.gumbel_flow import GumbelPathConfig, GumbelSoftmaxPath  # noqa: E402
from training.losses import categorical_cross_entropy  # noqa: E402
from verify_gumbel_phase3 import (  # noqa: E402
    SINGLE_LAW,
    MLPDenoiser,
    SyntheticLaw,
    bayes_denoiser as gumbel_bayes_denoiser,
    correlated_joint_table,
    total_variation,
)

FISHER_STEP_COUNTS = (25, 50, 100, 200, 500)
RARE_STEP_COUNTS = (25, 50, 100, 200)
# PHASE5_PLAN.md §5.1, train split.  Charge classes are (-1, 0, +1); bond
# classes are (NO_BOND, SINGLE, DOUBLE, TRIPLE, AROMATIC) over all i < j pairs.
CHARGE_LAW = (0.00388, 0.98539, 0.01073)
BOND_LAW = (0.88200, 0.10685, 0.00380, 0.00179, 0.00558)
T_BINS = 10
SEEDS = {"generation": 0, "mlp_init": 100, "mlp_train": 101, "mlp_held_out": 102}


# --------------------------------------------
# Denoisers
# --------------------------------------------

def fisher_bayes_denoiser(path: FisherRaoPath, law: SyntheticLaw, fallback: str = "nearest"):
    """Exact posterior marginals ``p(k_v | x_t)`` under the Fisher path (§22.4).

    The denoiser reads the network state ``p = x**2`` and recovers ``x`` as
    ``sqrt(p)``.  ``fallback`` is the declared off-support choice (§14.2).
    """
    log_joint = torch.log(law.flat)
    configs = law.configs

    def denoiser(state: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        x = torch.sqrt(state.double().clamp_min(0.0))
        mask = torch.ones(x.shape[:-1], dtype=torch.bool)
        log_likelihood, _ = path.class_log_likelihood(x, time.double(), mask, off_support=fallback)
        per_config = torch.stack(
            [log_likelihood[:, v, configs[:, v]] for v in range(law.num_variables)], dim=0
        ).sum(0)
        joint = log_joint[None, :] + per_config
        marginals = []
        for v in range(law.num_variables):
            member = torch.nn.functional.one_hot(configs[:, v], law.num_classes).bool()
            scores = joint[:, :, None].masked_fill(~member[None], float("-inf"))
            marginals.append(torch.logsumexp(scores, dim=1))
        log_posterior = torch.stack(marginals, dim=1)
        return (log_posterior - torch.logsumexp(log_posterior, dim=-1, keepdim=True)).to(state.dtype)

    return denoiser


def gumbel_oracle(path: GumbelSoftmaxPath, law: SyntheticLaw):
    return gumbel_bayes_denoiser(path, law)


# --------------------------------------------
# Batches, floors, training
# --------------------------------------------

def noisy_batch(path, law: SyntheticLaw, count: int, generator: torch.Generator,
                dtype=torch.float32, time: torch.Tensor | None = None):
    """``(labels, time, mask, network state)`` for either path."""
    labels = law.sample(count, generator)
    if time is None:
        time = torch.rand(count, generator=generator, dtype=dtype)
    mask = torch.ones(labels.shape, dtype=torch.bool)
    if isinstance(path, FisherRaoPath):
        x_t, _ = path.sample_path(labels, time, mask, law.num_classes, dtype=dtype, generator=generator)
        state = path.network_state(x_t, mask)
    else:
        state = path.sample_path(labels, time, mask, law.num_classes, dtype=dtype, generator=generator)
    return labels, time, mask, state


def oracle_for(path, law: SyntheticLaw, fallback: str = "nearest"):
    if isinstance(path, FisherRaoPath):
        return fisher_bayes_denoiser(path, law, fallback)
    return gumbel_oracle(path, law)


def loss_floors(path, law: SyntheticLaw, seed: int, count: int = 200_000, bin_count: int = 100_000) -> dict:
    """Cross-entropy of the exact posterior: at fixed ``t``, per ``t`` bin, and at uniform ``t``."""
    generator = torch.Generator().manual_seed(seed)
    denoiser = oracle_for(path, law)

    def value(time: torch.Tensor, n: int) -> float:
        labels, time, mask, state = noisy_batch(path, law, n, generator, torch.float64, time)
        return float(categorical_cross_entropy(denoiser(state, time), labels, mask=mask))

    fixed = {f"{t:.2f}": value(torch.full((count,), t, dtype=torch.float64), count)
             for t in (0.0, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9)}
    bins = []
    for index in range(T_BINS):
        low = index / T_BINS
        time = low + torch.rand(bin_count, generator=generator, dtype=torch.float64) / T_BINS
        bins.append({"t_bin": [low, low + 1 / T_BINS], "floor": value(time, bin_count)})
    uniform = value(torch.rand(count, generator=generator, dtype=torch.float64), count)
    marginal_entropy = sum(
        -sum(p * math.log(p) for p in m if p > 0) for m in law.marginals()
    ) / law.num_variables
    return {
        "uniform_time": uniform,
        "by_time": fixed,
        "by_t_bin": bins,
        "context_free_marginal_entropy": marginal_entropy,
        "monte_carlo_draws": count,
    }


def train_mlp(path, law: SyntheticLaw, *, steps: int, batch_size: int) -> tuple[MLPDenoiser, dict]:
    """The Gumbel script's MLP and recipe, trained on this path's states with Eq. 11 / CE."""
    torch.manual_seed(SEEDS["mlp_init"])
    model = MLPDenoiser(law.num_variables, law.num_classes)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=1e-5)
    train_generator = torch.Generator().manual_seed(SEEDS["mlp_train"])
    held_out = noisy_batch(path, law, 50_000, torch.Generator().manual_seed(SEEDS["mlp_held_out"]))
    history = []
    max_logit = 0.0
    started = wallclock.time()
    for step in range(1, steps + 1):
        labels, time, mask, state = noisy_batch(path, law, batch_size, train_generator)
        logits = model(state, time)
        loss = categorical_cross_entropy(logits, labels, mask=mask)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError(f"non-finite training loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        max_logit = max(max_logit, float(logits.detach().abs().max()))
        if step % max(steps // 10, 1) == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                labels_h, time_h, mask_h, state_h = held_out
                held = float(categorical_cross_entropy(model(state_h, time_h), labels_h, mask=mask_h))
            model.train()
            history.append({"step": step, "train_loss": float(loss), "held_out_loss": held,
                            "max_abs_logit_so_far": max_logit})
    model.eval()
    with torch.no_grad():
        labels_h, time_h, mask_h, state_h = held_out
        bayes = float(categorical_cross_entropy(
            oracle_for(path, law)(state_h.double(), time_h.double()), labels_h, mask=mask_h))
    return model, {
        "optimizer": "AdamW(lr=1e-3, weight_decay=0) with cosine decay to 1e-5",
        "steps": steps,
        "batch_size": batch_size,
        "seeds": {k: SEEDS[k] for k in ("mlp_init", "mlp_train", "mlp_held_out")},
        "history": history,
        "held_out_loss": history[-1]["held_out_loss"],
        "held_out_bayes_loss": bayes,
        "gap_to_bayes_on_held_out": history[-1]["held_out_loss"] - bayes,
        "max_abs_training_logit": max_logit,
        "train_seconds": round(wallclock.time() - started, 1),
    }


# --------------------------------------------
# Generation
# --------------------------------------------

def generate(path, law: SyntheticLaw, denoiser, num_samples: int, step_counts, dtype) -> dict:
    results = {}
    mask = torch.ones(num_samples, law.num_variables, dtype=torch.bool)
    for steps in step_counts:
        generator = torch.Generator().manual_seed(SEEDS["generation"])
        started = wallclock.time()
        samples = path.sample(denoiser, mask, law.num_classes, steps=steps, dtype=dtype, generator=generator)
        generated = law.empirical(samples.classes)
        row = {
            "total_variation": total_variation(generated, law.flat),
            "distinct_outcomes": int((generated > 0).sum()),
            "support_size": int(law.flat.numel()),
            "sampler_dtype": str(dtype),
            "seconds": round(wallclock.time() - started, 2),
            "endpoint_margin_mean": float(samples.margin.mean()),
            "endpoint_margin_median": float(samples.margin.median()),
            "endpoint_near_ties_below_1e-3": int((samples.margin < 1e-3).sum()),
        }
        if law.num_variables == 1:
            row["generated_frequency"] = generated.tolist()
            row["law"] = law.flat.tolist()
            row["generated_over_law"] = (generated / law.flat).tolist()
        if isinstance(path, FisherRaoPath):
            row.update({
                "endpoint_margin_label": "logit-scale proxy, not sampler health (§14.3)",
                "infeasible_state_rate": samples.infeasible_state_rate,
                "infeasible_by_decile": samples.infeasible_by_decile,
                "off_support_projections": samples.off_support_projections,
                "feasibility_violation_rate": samples.feasibility_violation_rate,
                "decode_agreement": samples.decode_agreement,
                "orthant_activations": samples.orthant_activations,
                "min_sphere_entry": samples.min_sphere_entry,
                "max_norm_error": samples.max_norm_error,
                "max_tangency_error_relative": samples.max_tangency_error,
                "max_step_coefficient": samples.max_step_coefficient,
                "max_abs_logit": samples.max_abs_logit,
            })
        else:
            row.update({
                "init": samples.init,
                "projection_activations": samples.projection_activations,
                "max_tangency_error": samples.max_tangency_error,
            })
        results[str(steps)] = row
    return results


def monte_carlo_tv_floor(law: SyntheticLaw, n: int, replicates: int = 400, seed: int = 7) -> float:
    generator = torch.Generator().manual_seed(seed)
    values = [total_variation(law.empirical(law.sample(n, generator)), law.flat) for _ in range(replicates)]
    return sum(values) / len(values)


# --------------------------------------------
# Numerical records
# --------------------------------------------

def numerical_records(path: FisherRaoPath, seed: int) -> dict:
    generator = torch.Generator().manual_seed(seed)
    out: dict = {}

    angles = {}
    for k in (5, 3):
        n = 300_000
        mask = torch.ones(n, dtype=torch.bool)
        x0 = sample_uniform_sphere(mask, k, dtype=torch.float64, generator=generator)
        x1 = torch.nn.functional.one_hot(torch.randint(0, k, (n,), generator=generator), k).double()
        alpha = geodesic_angle(x0, x1)
        angles[f"K={k}"] = {"mean_alpha": float(alpha.mean()), "mean_d_FR": float(2 * alpha.mean()),
                            "max_alpha": float(alpha.max()), "min_alpha": float(alpha.min()),
                            "half_pi": math.pi / 2, "draws": n}
    out["M22_source_to_vertex_angle"] = angles

    identifiability = {}
    for k in (5, 3):
        rows = {}
        n = 200_000
        for t in (0.0, 0.1, 0.2, 0.3, 0.4, 0.49, 0.5, 0.6, 0.95):
            mask = torch.ones(n, dtype=torch.bool)
            labels = torch.randint(0, k, (n,), generator=generator)
            x_t, _ = path.sample_path(labels, t, mask, k, dtype=torch.float64, generator=generator)
            p = x_t * x_t
            feasible = path.feasible_classes(x_t, t, mask)
            rows[f"{t:.2f}"] = {
                "P(argmax x_t = k)": float((p.argmax(-1) == labels).double().mean()),
                "mean_feasible_classes": float(feasible.sum(-1).double().mean()),
                "min_p_tk": float(p.gather(-1, labels[:, None]).min()),
                "bound_cos2": identifiability_bound(t),
            }
        identifiability[f"K={k}"] = rows
    out["M30_identifiability"] = identifiability

    coefficients = {}
    for schedule in ("identity", "cosine"):
        scheduled = FisherRaoPath(FisherPathConfig(schedule=schedule))
        coefficients[schedule] = {
            "raw_last_three": [scheduled.raw_step_coefficient(i, 100) for i in (97, 98, 99)],
            "clamped_last_three": [scheduled.step_coefficient(i, 100) for i in (97, 98, 99)],
        }
    out["M10_step_coefficients_N100"] = coefficients

    prior = {}
    for k in (5, 3):
        n = 400_000
        mask = torch.ones(n, dtype=torch.bool)
        s = sample_uniform_sphere(mask, k, dtype=torch.float64, generator=generator)
        p = s * s
        a = 0.5
        theory_var = a * (k * a - a) / ((k * a) ** 2 * (k * a + 1))
        prior[f"K={k}"] = {
            "mean_p_i": float(p.mean()), "var_p_i": float(p.var()), "var_theory": theory_var,
            "max_sum_error": float((p.sum(-1) - 1).abs().max()),
            "mean_max_p": float(p.max(-1).values.mean()), "mean_min_p": float(p.min(-1).values.mean()),
            "P(min p < 1e-6)": float((p.min(-1).values < 1e-6).double().mean()),
            "mean_dispersion_linf_from_uniform": float((p - 1 / k).abs().amax(-1).mean()),
        }
    out["M7_M26_M42_prior"] = prior

    mix = {}
    for k in (5, 3):
        n = 20_000
        mask = torch.ones(n, dtype=torch.bool)
        x = sample_uniform_sphere(mask, k, dtype=torch.float64, generator=generator)
        p_hat = torch.distributions.Dirichlet(torch.full((k,), 0.7, dtype=torch.float64)).sample((n,))
        eq28 = log_map(x, torch.sqrt(p_hat))
        vertices = torch.eye(k, dtype=torch.float64)
        mixture = (p_hat.unsqueeze(-1) * log_map(x.unsqueeze(-2).expand(n, k, k), vertices)).sum(-2)
        cosine = (eq28 * mixture).sum(-1) / (eq28.norm(dim=-1) * mixture.norm(dim=-1)).clamp_min(1e-300)
        mix[f"K={k}"] = {"mean_angle_deg": float(torch.rad2deg(torch.arccos(cosine.clamp(-1, 1))).mean()),
                         "mean_norm_mixture": float(mixture.norm(dim=-1).mean()),
                         "mean_norm_eq28": float(eq28.norm(dim=-1).mean()),
                         "note": "p_hat ~ Dirichlet(0.7), no smoothing; the §15 M11 values used eps = 1e-3"}
    out["M11_map_then_mix_vs_mix_then_map"] = mix

    convexity = {}
    for k in (5, 3):
        n = 5_000
        mask = torch.ones(n, dtype=torch.bool)
        x0 = sample_uniform_sphere(mask, k, dtype=torch.float64, generator=generator)
        x1 = sample_uniform_sphere(mask, k, dtype=torch.float64, generator=generator)
        grid = torch.linspace(0, 1, 101, dtype=torch.float64)
        worst = min(float(geodesic(x0, x1, torch.full((n, 1), float(t), dtype=torch.float64)).min()) for t in grid)
        convexity[f"K={k}"] = worst
    out["M12_min_entry_on_orthant_geodesics"] = convexity
    return out


# --------------------------------------------
# Cases
# --------------------------------------------

def fisher_toy(name: str, law: SyntheticLaw, args, seed: int) -> dict:
    # The unlabelled rows are the eq28 field, pinned: the default became mixture_logs on 2026-12-06 (§28.10).
    path = FisherRaoPath(FisherPathConfig(inference_field="eq28"))
    allow = FisherRaoPath(FisherPathConfig(off_support_policy="allow", inference_field="eq28"))
    print(f"[{name}] Fisher floors", flush=True)
    floors = loss_floors(path, law, seed)
    print(f"[{name}] Fisher oracle generation", flush=True)
    oracle = {
        "policy=project (default), fallback=nearest": generate(
            path, law, fisher_bayes_denoiser(path, law, "nearest"), args.num_samples, FISHER_STEP_COUNTS, torch.float64),
        "policy=allow, fallback=nearest": generate(
            allow, law, fisher_bayes_denoiser(allow, law, "nearest"), args.num_samples, FISHER_STEP_COUNTS, torch.float64),
        "policy=allow, fallback=prior": generate(
            allow, law, fisher_bayes_denoiser(allow, law, "prior"), args.num_samples, FISHER_STEP_COUNTS, torch.float64),
    }
    mixture = FisherRaoPath(FisherPathConfig(inference_field="mixture_logs"))
    oracle["inference_field=mixture_logs, policy=project"] = generate(
        mixture, law, fisher_bayes_denoiser(mixture, law, "nearest"), args.num_samples, FISHER_STEP_COUNTS,
        torch.float64)
    print(f"[{name}] Fisher MLP ({args.train_steps} steps)", flush=True)
    model, training = train_mlp(path, law, steps=args.train_steps, batch_size=args.batch_size)
    with torch.no_grad():
        trained = generate(path, law, model, args.num_samples, FISHER_STEP_COUNTS, torch.float32)
        trained_mixture = generate(mixture, law, model, args.num_samples, FISHER_STEP_COUNTS, torch.float32)
    return {"floors": floors, "oracle_generation": oracle, "trained_mlp": training, "trained_mlp_generation": trained,
            "trained_mlp_generation_mixture_logs": trained_mixture}


def rare_class_case(name: str, law: SyntheticLaw, args, seed: int) -> dict:
    out = {"law": law.flat.tolist()}
    for label, path in (("fisher", FisherRaoPath(FisherPathConfig(inference_field="eq28"))),
                        ("gumbel", GumbelSoftmaxPath(GumbelPathConfig()))):
        print(f"[{name}/{label}] floors", flush=True)
        floors = loss_floors(path, law, seed)
        print(f"[{name}/{label}] oracle generation", flush=True)
        oracle = generate(path, law, oracle_for(path, law), args.num_samples, RARE_STEP_COUNTS, torch.float64)
        print(f"[{name}/{label}] MLP ({args.train_steps} steps)", flush=True)
        model, training = train_mlp(path, law, steps=args.train_steps, batch_size=args.batch_size)
        with torch.no_grad():
            if label == "fisher":
                trained = generate(path, law, model, args.num_samples, RARE_STEP_COUNTS, torch.float32)
            else:
                # The Gumbel sampler asserts |sum u| < 1e-6 absolutely in float32, and on the
                # bond law the trained MLP's field reached 1.013e-06 (R13 / §12.5 on the Gumbel
                # side).  gumbel_flow.py is frozen, so its MLP rows integrate in float64.
                def float64_model(state, time, _model=model):
                    return _model(state.float(), time.float()).double()

                trained = generate(path, law, float64_model, args.num_samples, RARE_STEP_COUNTS, torch.float64)
                training["generation_dtype_note"] = (
                    "float64 sampler: the float32 Gumbel tangency assertion (absolute 1e-6) fired at 1.013e-06")
        out[label] = {"floors": floors, "oracle_generation": oracle, "trained_mlp": training,
                      "trained_mlp_generation": trained}
        if label == "fisher":
            mixture = FisherRaoPath(FisherPathConfig(inference_field="mixture_logs"))
            out[label]["oracle_generation_mixture_logs"] = generate(
                mixture, law, fisher_bayes_denoiser(mixture, law), args.num_samples, RARE_STEP_COUNTS, torch.float64)
            with torch.no_grad():
                out[label]["trained_mlp_generation_mixture_logs"] = generate(
                    mixture, law, model, args.num_samples, RARE_STEP_COUNTS, torch.float32)
    return out


def rare_class_verdict(case: dict) -> dict:
    """Which classes below 2% of the law are generated at all, per path and denoiser (§17.4.9 step 3)."""
    law = case["law"]
    rare = [k for k, p in enumerate(law) if p < 0.02]
    verdict = {}
    for label in ("fisher", "gumbel"):
        for kind in ("oracle_generation", "trained_mlp_generation"):
            at_100 = case[label][kind]["100"]["generated_frequency"]
            verdict[f"{label}/{kind}"] = {
                "rare_classes": rare,
                "generated_at_N100": [at_100[k] for k in rare],
                "law": [law[k] for k in rare],
                "all_rare_classes_generated": all(at_100[k] > 0 for k in rare),
            }
    return verdict


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--num-samples", type=int, default=20_000)
    parser.add_argument("--cases", nargs="+", choices=("T1", "T2", "charge", "bond"),
                        default=["T1", "T2", "charge", "bond"])
    parser.add_argument("--output", type=Path,
                        default=PROJECT_ROOT / "outputs/fisher/fisher_synthetic_verification.json")
    args = parser.parse_args()

    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    config = FisherPathConfig(inference_field="eq28")  # gate C-b was recorded on eq28 (§28.10)
    report = {
        "description": "Fisher-Flow (endpoint) gate C-b: numerical records, T1/T2 toys, rare-class recovery",
        "paper": "Davis et al. 2024, arXiv:2405.14664v4 (PDF papers/3.2.Fisher.pdf)",
        "specification": "md/FISHER_FLOW_IMPLEMENTATION.md §17.4.7, §17.4.9 step 3, §22.4",
        "fisher_path_config": config.to_dict(),
        "smoothing": None,
        "gumbel_path_config": GumbelPathConfig().to_dict(),
        "seeds": {"root": args.seed, **SEEDS, "T1_floors": args.seed + 10, "T2_floors": args.seed + 20,
                  "charge_floors": args.seed + 30, "bond_floors": args.seed + 40},
        "num_samples": args.num_samples,
        "environment": {"torch": torch.__version__, "python": platform.python_version()},
        "estimator": "0.5 sum_c |p_hat(c) - p(c)| over the full joint configuration table, argmax decode",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save() -> None:  # after every case, so a late failure keeps the earlier results
        args.output.write_text(json.dumps(report, indent=2))

    print("[numerical records]", flush=True)
    report["numerical_records"] = numerical_records(FisherRaoPath(config), args.seed)
    save()

    cases = set(args.cases)
    single = SyntheticLaw(torch.tensor(SINGLE_LAW, dtype=torch.float64))
    correlated = SyntheticLaw(correlated_joint_table())
    report["monte_carlo_tv_floor"] = {
        "T1": monte_carlo_tv_floor(single, args.num_samples),
        "T2": monte_carlo_tv_floor(correlated, args.num_samples),
    }
    if "T1" in cases:
        report["T1_single_variable"] = fisher_toy("T1", single, args, args.seed + 10)
        save()
    if "T2" in cases:
        report["T2_correlated_variables"] = fisher_toy("T2", correlated, args, args.seed + 20)
        save()

    charge = SyntheticLaw(torch.tensor(CHARGE_LAW, dtype=torch.float64))
    bond = SyntheticLaw(torch.tensor(BOND_LAW, dtype=torch.float64))
    if "charge" in cases:
        report["rare_class_charge_law"] = rare_class_case("charge", charge, args, args.seed + 30)
        save()
    if "bond" in cases:
        report["rare_class_bond_law"] = rare_class_case("bond", bond, args, args.seed + 40)
        save()
    report["rare_class_gate"] = {
        name: rare_class_verdict(report[key])
        for name, key in (("charge", "rare_class_charge_law"), ("bond", "rare_class_bond_law")) if key in report
    }
    save()
    print(f"wrote {args.output}")

    print(f"\nMonte-Carlo TV floor: {report['monte_carlo_tv_floor']}")
    for case in ("T1_single_variable", "T2_correlated_variables"):
        if case in report:
            result = report[case]
            print(f"\n== {case}  floor(uniform t) {result['floors']['uniform_time']:.4f}  by t {result['floors']['by_time']}")
            for variant, rows in result["oracle_generation"].items():
                print(f"   oracle [{variant}]: " + ", ".join(
                    f"N={s}: {v['total_variation']:.4f}" for s, v in rows.items()))
            print("   trained MLP: " + ", ".join(
                f"N={s}: {v['total_variation']:.4f}" for s, v in result["trained_mlp_generation"].items())
                + f"  (held-out CE {result['trained_mlp']['held_out_loss']:.4f}, "
                  f"Bayes {result['trained_mlp']['held_out_bayes_loss']:.4f})")
    for case in ("rare_class_charge_law", "rare_class_bond_law"):
        if case not in report:
            continue
        result = report[case]
        print(f"\n== {case}  law {['%.5f' % p for p in result['law']]}")
        for label in ("fisher", "gumbel"):
            for kind in ("oracle_generation", "trained_mlp_generation"):
                row = ", ".join(
                    f"N={s}: [{' '.join('%.5f' % p for p in v['generated_frequency'])}]"
                    for s, v in result[label][kind].items())
                print(f"   {label} {kind}: {row}")
    print("\nrare-class gate:", json.dumps(report["rare_class_gate"], indent=1))


if __name__ == "__main__":
    main()
