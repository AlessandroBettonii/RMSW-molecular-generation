"""Phase 4 evaluation of a joint coordinate + atom-type checkpoint.

Two questions from the implementation plan:

1. **Does joint training destabilize either modality?**  On validation
   molecules, with the fixed validation streams, report the coordinate and
   atom losses overall and per time bin.  If ``--coordinate-checkpoint`` is
   given, the coordinate-only model is scored on the *same* ``(t, z)`` draws,
   so the coordinate comparison is paired.  The atom loss is put against two
   context-free references computed on the same Gumbel draws:

   * ``marginal`` -- ``-log pi_k`` with training-split class frequencies ``pi``
     (a denoiser that ignores its input);
   * ``own_state_posterior`` -- the exact Bayes loss of a denoiser that sees
     only that atom's own noisy simplex state and ``t`` (Eq. 9 likelihood,
     training-frequency prior).  The model sees the whole molecule, so loss
     below this line means it uses molecular context.

   Sampled geometry is compared with QM9 as in Phase 2, for the joint model
   and (if given) the coordinate-only model on identical prior noise.

3. **Are the samples chemically plausible?**  Distance-based stability in the
   EDM convention (``evaluation/stability_metrics``), reported for the samples
   and for the reference set, which calibrates the metric.  Pooled geometry
   distances can match QM9 closely while stability is near zero, so the
   report also includes per-element-pair distances and a noise-tolerance
   ladder: real reference geometries perturbed by Gaussian noise of a known
   sigma, scored with their true types.  Matching the model's atom stability
   to a rung of that ladder turns the metric into an effective coordinate
   error in angstrom.

2. **Do coordinate and count context supply diversity from a 1/K start?**
   Sample the same checkpoint with ``init="gumbel"`` and ``init="uniform"``,
   with identical atom counts and identical coordinate prior noise, and
   report the generated atom-type distribution, distinct-sample counts
   (overall and per atom count, against training molecules with the same
   count histogram), endpoint margins, and how often the two starts decode to
   the same atom types.

Example::

    python scripts/evaluate_joint.py checkpoints/joint-coord-atom/best.pt \\
        --coordinate-checkpoint checkpoints/release/coordinate_baseline_B_batch32_3M_best.pt \\
        --num-samples 1000 --device cpu --output outputs/phase4/joint_eval.json
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import platform
import sys
import time as wallclock

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
for module_path in (SRC, SRC / "data", SRC / "data" / "batching"):
    sys.path.insert(0, str(module_path))

from batching.batcher import collate_molecules  # noqa: E402
from evaluation.categorical_metrics import (  # noqa: E402
    ATOM_SYMBOLS,
    class_counts,
    diversity_summary,
    frequencies,
    margin_summary,
    molecule_compositions,
    total_variation,
    type_conditioned_neighbours,
)
from evaluation.point_cloud_metrics import (  # noqa: E402
    GeometryCheckConfig,
    compare_to_reference,
    point_cloud_statistics,
    strip_raw,
)
from evaluation.stability_metrics import (  # noqa: E402
    connectivity_rate,
    pair_distance_summary,
    stability_summary,
)
from flows.atom_count_prior import EmpiricalCountPrior  # noqa: E402
from flows.categorical.gumbel_flow import INITIALIZATIONS, GumbelPathConfig  # noqa: E402
from flows.joint_path import JointCoordinateAtomPath  # noqa: E402
from flows.coordinate_flow import CoordinatePathConfig  # noqa: E402
from flows.sampler import EulerSamplerConfig, JointSamplerConfig, sample_coordinates, sample_molecules  # noqa: E402
from models.molecular_generator import EGNNConfig, MolecularGenerator  # noqa: E402
from qm9_bucket_sampler import BucketBatchSampler  # noqa: E402
from qm9_data_loader import DEFAULT_QM9_DATA_DIR, load_qm9_split  # noqa: E402
from qm9_preprocessing import COORD_SCALE, encode_atoms, preprocess_molecule  # noqa: E402
from training.losses import per_molecule_cross_entropy, per_molecule_mse  # noqa: E402
from training.objectives import coordinate_only_model_state  # noqa: E402
from training.trainer import load_checkpoint, read_checkpoint  # noqa: E402

JOINT_OBJECTIVE = "joint_coordinate_atom"
COORDINATE_OBJECTIVE = "coordinate_velocity_mse"
CATEGORICAL_SEED_OFFSET = 1_000_000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path, help="joint coordinate + atom-type checkpoint")
    parser.add_argument("--coordinate-checkpoint", type=Path,
                        help="optional coordinate-only checkpoint scored on the same draws and prior noise")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_QM9_DATA_DIR)
    parser.add_argument("--num-samples", type=int, default=1000)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--inits", nargs="+", choices=sorted(INITIALIZATIONS), default=["gumbel", "uniform"])
    parser.add_argument("--batch-size", type=int, default=250, help="sampling chunk size")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--validation-molecules", type=int,
                        help="cap on validation molecules (default: all, which reproduces the checkpoint's "
                             "validation metrics when --validation-batch-size matches training)")
    parser.add_argument("--validation-batch-size", type=int,
                        help="default: the checkpoint's training batch size")
    parser.add_argument("--skip-validation", action="store_true",
                        help="sample only, leaving validation_losses null (for sampler sweeps over one checkpoint)")
    parser.add_argument("--train-subset", type=int,
                        help="use only the first N training molecules -- the same molecules "
                             "train_joint_baseline.py --max-train-molecules N trains on -- for the atom-count "
                             "prior, the class frequencies and every reference set (default: the full split)")
    parser.add_argument("--validation-split", choices=("val", "train"), default="val",
                        help="split the fixed-draw losses are scored on; 'train' with --train-subset gives the "
                             "per-time loss on the molecules an overfit run memorized")
    parser.add_argument("--reference-molecules", type=int, default=5000)
    parser.add_argument("--tie-tolerance", type=float, default=1e-3)
    parser.add_argument("--time-bins", type=int, default=10)
    parser.add_argument("--connectivity-thresholds", type=float, nargs="+", default=[1.6, 1.8],
                        help="distances (Å) at which type-agnostic single-fragment rate is reported")
    parser.add_argument("--pair-distance-cutoff", type=float, default=2.0,
                        help="upper distance (Å) for the per-element-pair distance summary")
    parser.add_argument("--noise-tolerance-sigmas", type=float, nargs="*",
                        default=[0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.20],
                        help="Gaussian sigmas (Å) for the reference noise-tolerance ladder; empty to skip")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "outputs" / "phase4" / "joint_eval.json")
    parser.add_argument("--save-samples", type=Path, help="optional .pt file with generated samples (Å)")
    args = parser.parse_args()
    for name in ("num_samples", "steps", "batch_size", "reference_molecules", "time_bins"):
        if getattr(args, name) < 1:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.train_subset is not None and args.train_subset < 1:
        raise ValueError("--train-subset must be positive")
    if args.seed < 0 or not args.tie_tolerance > 0:
        raise ValueError("seed must be non-negative and tie tolerance positive")
    if not args.pair_distance_cutoff > 0 or any(value <= 0 for value in args.connectivity_thresholds):
        raise ValueError("--pair-distance-cutoff and --connectivity-thresholds must be positive")
    if any(value < 0 for value in args.noise_tolerance_sigmas):
        raise ValueError("--noise-tolerance-sigmas must be non-negative")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but unavailable: {args.device}")
    args.inits = list(dict.fromkeys(args.inits))
    return args


# --------------------------------------------
# Loading
# --------------------------------------------

def _load_model(path: Path, objective: str, device: str) -> tuple[MolecularGenerator, dict]:
    metadata = read_checkpoint(path)
    if metadata.get("objective") != objective:
        raise ValueError(f"{path} has objective {metadata.get('objective')!r}, expected {objective!r}")
    model = MolecularGenerator(EGNNConfig(**metadata["model_config"])).to(device)
    load_checkpoint(path, model=model, map_location="cpu")
    model.eval()
    return model, metadata


def _atom_classes(raw) -> torch.Tensor:
    return encode_atoms(getattr(raw, "atomic_numbers"))


def _padded(clouds: list[torch.Tensor], classes: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n = max(cloud.shape[0] for cloud in clouds)
    coords = torch.zeros((len(clouds), n, 3), dtype=torch.float64)
    types = torch.zeros((len(clouds), n), dtype=torch.long)
    mask = torch.zeros((len(clouds), n), dtype=torch.bool)
    for index, (cloud, cls) in enumerate(zip(clouds, classes)):
        coords[index, : cloud.shape[0]] = cloud
        types[index, : cloud.shape[0]] = cls
        mask[index, : cloud.shape[0]] = True
    return coords, types, mask


def _reference(split, indices: list[int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Centered source-unit (Å) coordinates, classes and mask of selected molecules."""
    clouds, classes = [], []
    for index in indices:
        coords = split[index].coords.to(torch.float64)
        clouds.append(coords - coords.mean(dim=0, keepdim=True))
        classes.append(_atom_classes(split[index]))
    return _padded(clouds, classes)


# --------------------------------------------
# 1. Validation losses on fixed draws
# --------------------------------------------

def _bin_means(times: torch.Tensor, values: dict[str, torch.Tensor], bins: int) -> list[dict]:
    edges = torch.linspace(0, 1, bins + 1, dtype=torch.float64)
    index = torch.clamp((times * bins).long(), max=bins - 1)
    rows = []
    for b in range(bins):
        selected = index == b
        row = {"t_low": float(edges[b]), "t_high": float(edges[b + 1]), "molecules": int(selected.sum())}
        for name, value in values.items():
            row[name] = float(value[selected].mean()) if bool(selected.any()) else None
        rows.append(row)
    return rows


@torch.no_grad()
def validation_losses(model, coordinate_model, val_molecules, metadata, train_frequencies, args) -> dict:
    training = metadata["training_config"]
    batch_size = args.validation_batch_size or int(training["batch_size"])
    sampler = BucketBatchSampler(val_molecules, batch_size, bucket_sizes=tuple(training["bucket_sizes"]),
                                 shuffle=False, drop_last=False, seed=int(training["validation_seed"]) + 1)
    loader = DataLoader(val_molecules, batch_sampler=sampler, collate_fn=collate_molecules)
    device = torch.device(args.device)
    coordinate_generator = torch.Generator(device=device).manual_seed(int(training["validation_seed"]))
    gumbel_generator = torch.Generator(device=device).manual_seed(int(training["validation_gumbel_seed"]))
    path = JointCoordinateAtomPath(CoordinatePathConfig(**metadata["coordinate_path_config"]),
                                   GumbelPathConfig(**metadata["gumbel_path_config"]))
    log_prior = torch.log(train_frequencies.to(device=device, dtype=torch.float32))

    collected: dict[str, list[torch.Tensor]] = {"time": [], "coord": [], "atom": [], "atom_marginal": [],
                                                 "atom_own_state_posterior": [], "atom_accuracy": []}
    if coordinate_model is not None:
        collected["coord_coordinate_only"] = []
    for batch in loader:
        coords = batch["coords"].to(device)
        mask = batch["atom_mask"].to(device)
        counts = batch["atom_counts"].to(device)
        pair_mask = batch["pair_mask"].to(device)
        labels = batch["atom_types"].to(device)
        noisy = path.sample(coords, labels, mask, counts, pair_mask,
                            coordinate_generator=coordinate_generator, gumbel_generator=gumbel_generator)
        prediction = model(noisy.state, noisy.time)
        coord, _ = per_molecule_mse(prediction.coord_velocity, noisy.coord_target, mask=mask)
        atom, _ = per_molecule_cross_entropy(prediction.atom_logits, labels, mask=mask)
        marginal, _ = per_molecule_cross_entropy(log_prior.expand(*mask.shape, -1), labels, mask=mask)
        likelihood = path.atoms.class_log_likelihood(noisy.state.atom_features, noisy.time, mask)
        own_state, _ = per_molecule_cross_entropy(likelihood + log_prior, labels, mask=mask)
        correct = ((prediction.atom_logits.argmax(-1) == labels) & mask).sum(1).float() / counts.float()
        for name, value in (("time", noisy.time), ("coord", coord), ("atom", atom), ("atom_marginal", marginal),
                            ("atom_own_state_posterior", own_state), ("atom_accuracy", correct)):
            collected[name].append(value.double().cpu())
        if coordinate_model is not None:
            state = coordinate_only_model_state(coordinate_model, noisy.state.coords, mask, counts, pair_mask)
            baseline = coordinate_model(state, noisy.time).coord_velocity
            value, _ = per_molecule_mse(baseline, noisy.coord_target, mask=mask)
            collected["coord_coordinate_only"].append(value.double().cpu())

    values = {name: torch.cat(parts) for name, parts in collected.items()}
    times = values.pop("time")
    return {
        "molecules": int(times.numel()),
        "batch_size": batch_size,
        "streams": {"coordinate_seed": int(training["validation_seed"]),
                    "gumbel_seed": int(training["validation_gumbel_seed"])},
        "overall": {name: float(value.mean()) for name, value in values.items()},
        "checkpoint_validation_metrics": (metadata.get("metrics") or {}).get("validation"),
        "by_time": _bin_means(times, values, args.time_bins),
    }


# --------------------------------------------
# 2. Sampling
# --------------------------------------------

def _chunks(counts: torch.Tensor, batch_size: int):
    order = torch.argsort(counts, stable=True)
    for chunk_index, start in enumerate(range(0, counts.numel(), batch_size)):
        yield chunk_index, order[start:start + batch_size]


def generate(model, counts: torch.Tensor, config: JointSamplerConfig, args) -> dict:
    """Chunk ``k`` uses coordinate seed ``seed + k`` and categorical seed ``seed + 1e6 + k``."""
    device = torch.device(args.device)
    n = int(counts.max())
    coords = torch.zeros((counts.numel(), n, 3), dtype=torch.float64)
    types = torch.zeros((counts.numel(), n), dtype=torch.long)
    margin = torch.zeros((counts.numel(), n), dtype=torch.float64)
    diagnostics = {"projection_activations": 0, "max_projection_shift": 0.0, "max_tangency_error": 0.0,
                   "min_entry": 0.0, "max_sum_error": 0.0}
    started = wallclock.perf_counter()
    for chunk_index, chunk in _chunks(counts, args.batch_size):
        out = sample_molecules(
            model, counts[chunk], config=config, device=device,
            coordinate_generator=torch.Generator(device=device).manual_seed(args.seed + chunk_index),
            categorical_generator=torch.Generator(device=device).manual_seed(
                args.seed + CATEGORICAL_SEED_OFFSET + chunk_index),
        )
        width = out.coords.shape[1]
        coords[chunk, :width] = out.coords.double().cpu() * COORD_SCALE
        types[chunk, :width] = out.atom_types.cpu()
        margin[chunk, :width] = out.atom_margin.double().cpu()
        diagnostics["projection_activations"] += out.projection_activations
        for key in ("max_projection_shift", "max_tangency_error", "max_sum_error"):
            diagnostics[key] = max(diagnostics[key], getattr(out, key))
        diagnostics["min_entry"] = min(diagnostics["min_entry"], out.min_entry)
    mask = torch.arange(n)[None, :] < counts[:, None]
    return {"coords": coords, "types": types, "margin": margin, "mask": mask,
            "seconds": wallclock.perf_counter() - started, "diagnostics": diagnostics}


def generate_coordinate_only(model, counts: torch.Tensor, sigma: float, max_atoms: int, args) -> dict:
    device = torch.device(args.device)
    config = EulerSamplerConfig(steps=args.steps, sigma_coord=sigma, max_atoms=max_atoms)
    coords = torch.zeros((counts.numel(), int(counts.max()), 3), dtype=torch.float64)
    for chunk_index, chunk in _chunks(counts, args.batch_size):
        out = sample_coordinates(model, counts[chunk], config=config, device=device,
                                 generator=torch.Generator(device=device).manual_seed(args.seed + chunk_index))
        coords[chunk, : out.coords.shape[1]] = out.coords.double().cpu() * COORD_SCALE
    return {"coords": coords, "mask": torch.arange(coords.shape[1])[None, :] < counts[:, None]}


def chemistry_report(coords: torch.Tensor, types: torch.Tensor, mask: torch.Tensor, args) -> dict:
    """Stability, type-agnostic connectivity and per-element-pair distances."""
    report = stability_summary(coords, types, mask)
    report["geometric_connectivity"] = {
        f"{threshold:g}": connectivity_rate(coords, mask, threshold)
        for threshold in args.connectivity_thresholds
    }
    report["pair_distances"] = pair_distance_summary(coords, types, mask, cutoff=args.pair_distance_cutoff)
    return report


def noise_tolerance_ladder(coords: torch.Tensor, types: torch.Tensor, mask: torch.Tensor, args) -> list[dict]:
    """Stability of the reference geometries under added Gaussian coordinate noise.

    The atom types stay correct and no bond information is used, so this
    isolates how accurate coordinates must be for the metric to pass.  Reading
    the model's atom stability off this ladder gives an effective coordinate
    error in angstrom.
    """
    generator = torch.Generator().manual_seed(args.seed)
    rows = []
    for sigma in [0.0] + [float(value) for value in args.noise_tolerance_sigmas]:
        noise = torch.randn(coords.shape, generator=generator, dtype=coords.dtype) * sigma
        summary = stability_summary(coords + noise * mask.unsqueeze(-1), types, mask)
        rows.append({"sigma_angstrom": sigma,
                     "atom_stability": summary["atom_stability"],
                     "molecule_stability": summary["molecule_stability"],
                     "connected_rate": summary["connected_rate"]})
    return rows


def matched_count_reference(train_counts: torch.Tensor, counts: torch.Tensor, generator) -> list[int]:
    """Training indices with the same atom-count histogram as ``counts``."""
    indices: list[int] = []
    for count, n in sorted(Counter(counts.tolist()).items()):
        pool = torch.nonzero(train_counts == count).flatten()
        pick = pool[torch.randperm(pool.numel(), generator=generator)[:n]] if pool.numel() >= n else \
            pool[torch.randint(pool.numel(), (n,), generator=generator)]
        indices.extend(pick.tolist())
    return indices


# --------------------------------------------
# Report
# --------------------------------------------

def _fmt(value, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    geometry = GeometryCheckConfig()

    model, metadata = _load_model(args.checkpoint, JOINT_OBJECTIVE, args.device)
    model_config = model.config
    print(f"Joint checkpoint: {model_config.num_layers} layers, hidden {model_config.hidden_dim}, "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters, "
          f"step {metadata.get('global_step')}", flush=True)
    gumbel = GumbelPathConfig(**metadata["gumbel_path_config"])
    sigma = float(metadata["coordinate_path_config"]["sigma_coord"])
    coordinate_model, coordinate_metadata = None, None
    if args.coordinate_checkpoint is not None:
        coordinate_model, coordinate_metadata = _load_model(args.coordinate_checkpoint, COORDINATE_OBJECTIVE,
                                                            args.device)
        if float(coordinate_metadata["coordinate_path_config"]["sigma_coord"]) != sigma:
            raise ValueError("coordinate-only checkpoint uses a different sigma_coord")
        # A capacity or budget mismatch does not invalidate the run, but it does
        # mean "coord_coordinate_only" is no longer a matched comparison, so say so
        # rather than let the number be read as one.
        coordinate_model_config = coordinate_metadata.get("model_config") or {}
        capacity = {key: getattr(model_config, key) for key in ("num_layers", "hidden_dim")}
        other = {key: coordinate_model_config.get(key) for key in ("num_layers", "hidden_dim")}
        if coordinate_model_config and other != capacity:
            print(f"WARNING: capacity mismatch -- joint {capacity} vs coordinate-only {other}. "
                  "The coordinate comparison is NOT matched; train a coordinate-only baseline at "
                  "this capacity for a paired number.", flush=True)
        joint_steps, other_steps = metadata.get("global_step"), coordinate_metadata.get("global_step")
        if joint_steps != other_steps:
            print(f"WARNING: budget mismatch -- joint at step {joint_steps} vs coordinate-only at "
                  f"{other_steps}. The coordinate comparison is NOT budget-matched.", flush=True)

    print("Loading QM9 train/val splits ...", flush=True)
    train = load_qm9_split("train", args.data_dir)
    if args.train_subset is not None:
        # Same selection as train_joint_baseline.py's --max-train-molecules: the
        # first N in file order.  QM9's file order is roughly by size, so this is
        # a small-molecule subset, and sampling sizes from the full split would
        # ask an overfit model for molecules it never saw.
        train = [train[i] for i in range(min(len(train), args.train_subset))]
        print(f"Training reference restricted to the first {len(train)} molecules (--train-subset).", flush=True)
    val = load_qm9_split("val", args.data_dir)
    train_classes = [_atom_classes(train[i]) for i in range(len(train))]
    train_counts = torch.tensor([c.numel() for c in train_classes])
    train_type_counts = torch.bincount(torch.cat(train_classes), minlength=len(ATOM_SYMBOLS))
    train_frequencies = frequencies(train_type_counts)
    prior = EmpiricalCountPrior.from_counts(train_counts.tolist(), source="train")
    if prior.max_count > model_config.max_atoms:
        raise ValueError(f"training counts reach {prior.max_count} > model max_atoms {model_config.max_atoms}")

    # ---- 1. validation losses ----
    validation = None
    if args.skip_validation:
        print("Skipping validation losses (--skip-validation).", flush=True)
    else:
        source = val if args.validation_split == "val" else train
        val_count = len(source) if args.validation_molecules is None else min(len(source), args.validation_molecules)
        print(f"Scoring {val_count} {args.validation_split} molecules on fixed draws ...", flush=True)
        val_molecules = [preprocess_molecule(source[i], training=False) for i in range(val_count)]
        validation = validation_losses(model, coordinate_model, val_molecules, metadata, train_frequencies, args)

    # ---- reference sets ----
    rng = torch.Generator().manual_seed(args.seed)
    counts = prior.sample(args.num_samples, generator=rng)
    ref_indices = torch.randperm(len(train), generator=rng)[: args.reference_molecules].tolist()
    ref_coords, ref_types, ref_mask = _reference(train, ref_indices)
    reference_geometry = point_cloud_statistics(ref_coords, ref_mask, geometry)
    reference_neighbours = type_conditioned_neighbours(ref_coords, ref_types, ref_mask)
    print(f"Scoring chemistry of {len(ref_indices)} reference molecules ...", flush=True)
    reference_chemistry = chemistry_report(ref_coords, ref_types, ref_mask, args)
    noise_ladder = noise_tolerance_ladder(ref_coords, ref_types, ref_mask, args)
    matched = matched_count_reference(train_counts, counts, rng)
    _, matched_types, matched_mask = _reference(train, matched)
    reference_diversity = diversity_summary(matched_types, matched_mask)

    # ---- 2. sampling from both starts on identical counts and coordinate noise ----
    samples: dict[str, dict] = {}
    for init in args.inits:
        config = JointSamplerConfig.build(gumbel, steps=args.steps, init=init, sigma_coord=sigma,
                                          max_atoms=model_config.max_atoms)
        print(f"Sampling {args.num_samples} molecules, init={init}, {args.steps} steps ...", flush=True)
        samples[init] = generate(model, counts, config, args)
    coordinate_only = None
    if coordinate_model is not None:
        print("Sampling the coordinate-only model on the same counts and prior noise ...", flush=True)
        coordinate_only = generate_coordinate_only(coordinate_model, counts, sigma, model_config.max_atoms, args)

    results: dict[str, dict] = {}
    for init, out in samples.items():
        type_counts = class_counts(out["types"], out["mask"])
        stats = point_cloud_statistics(out["coords"], out["mask"], geometry)
        results[init] = {
            "seconds": out["seconds"],
            "sampler_diagnostics": out["diagnostics"],
            "atom_type_counts": dict(zip(ATOM_SYMBOLS, type_counts.tolist())),
            "atom_type_frequencies": dict(zip(ATOM_SYMBOLS, frequencies(type_counts).tolist())),
            "atom_type_tv_to_train": total_variation(frequencies(type_counts), train_frequencies),
            "diversity": diversity_summary(out["types"], out["mask"]),
            "endpoint_margin": margin_summary(out["margin"], out["mask"], args.tie_tolerance),
            "type_conditioned_neighbours": type_conditioned_neighbours(out["coords"], out["types"], out["mask"]),
            "geometry": strip_raw(stats),
            "geometry_vs_reference": compare_to_reference(stats, reference_geometry),
            "chemistry": chemistry_report(out["coords"], out["types"], out["mask"], args),
        }
    paired = None
    if len(samples) == 2:
        a, b = (samples[init] for init in args.inits)
        mask = a["mask"]
        same_atoms = ((a["types"] == b["types"]) & mask).sum().item() / mask.sum().item()
        same_sequences = ((a["types"] == b["types"]) | ~mask).all(dim=1).double().mean().item()
        same_compositions = sum(x == y for x, y in zip(molecule_compositions(a["types"], mask),
                                                       molecule_compositions(b["types"], mask))) / mask.shape[0]
        paired = {"inits": args.inits, "identical_atom_fraction": same_atoms,
                  "identical_sequence_fraction": same_sequences,
                  "identical_composition_fraction": same_compositions}
    coordinate_only_report = None
    if coordinate_only is not None:
        stats = point_cloud_statistics(coordinate_only["coords"], coordinate_only["mask"], geometry)
        # No atom types, so only the type-agnostic connectivity applies here.
        coordinate_only_report = {
            "geometry": strip_raw(stats),
            "geometry_vs_reference": compare_to_reference(stats, reference_geometry),
            "geometric_connectivity": {
                f"{threshold:g}": connectivity_rate(coordinate_only["coords"], coordinate_only["mask"], threshold)
                for threshold in args.connectivity_thresholds
            },
        }

    report = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_global_step": metadata.get("global_step"),
        "checkpoint_best_validation_loss": metadata.get("best_validation_loss"),
        "checkpoint_training_config": metadata.get("training_config"),
        "checkpoint_run_metadata": metadata.get("run_metadata"),
        # Recorded so a results file states the capacity it was produced at:
        # num_layers and hidden_dim are swept, so the JSON must be self-describing.
        "checkpoint_model_config": metadata.get("model_config"),
        "checkpoint_model_parameter_count": sum(p.numel() for p in model.parameters()),
        "gumbel_path_config": metadata["gumbel_path_config"],
        "loss_weights": metadata.get("loss_weights"),
        "coordinate_checkpoint": str(args.coordinate_checkpoint) if args.coordinate_checkpoint else None,
        "coordinate_checkpoint_global_step": coordinate_metadata.get("global_step") if coordinate_metadata else None,
        "units": "angstrom (normalized coordinates x COORD_SCALE)",
        "coordinate_scale": COORD_SCALE,
        "sigma_coord": sigma,
        "seed": args.seed,
        "sampling_streams": {"coordinate": "seed + chunk", "categorical": f"seed + {CATEGORICAL_SEED_OFFSET} + chunk",
                             "atom_counts": "seed (training-split empirical prior)"},
        "steps": args.steps,
        "num_samples": args.num_samples,
        "device": args.device,
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "count_prior": prior.to_dict(),
        # null = full training split; N = the first N molecules, as trained on with --max-train-molecules N.
        "train_subset": args.train_subset,
        "train_atom_type_frequencies": dict(zip(ATOM_SYMBOLS, train_frequencies.tolist())),
        "validation_split": None if validation is None else args.validation_split,
        "validation_losses": validation,
        "reference": {
            "split": "train" if args.train_subset is None else f"train[:{len(train)}]",
            "geometry_molecules": len(ref_indices),
            "geometry": strip_raw(reference_geometry),
            "type_conditioned_neighbours": reference_neighbours,
            "matched_count_diversity": reference_diversity,
            "chemistry": reference_chemistry,
            "noise_tolerance": noise_ladder,
        },
        "generated": results,
        "paired_inits": paired,
        "coordinate_only_samples": coordinate_only_report,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    if args.save_samples is not None:
        args.save_samples.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"counts": counts, "units": "angstrom", "seed": args.seed,
                    "samples": {init: {k: out[k] for k in ("coords", "types", "margin", "mask")}
                                for init, out in samples.items()},
                    "coordinate_only": coordinate_only}, args.save_samples)

    # ---- console summary ----
    if validation is not None:
        overall = validation["overall"]
        print(f"\nFixed-draw losses on the {args.validation_split} split "
              f"({validation['molecules']} molecules)")
        print(f"  coord MSE: joint {overall['coord']:.4f}"
              + (f" | coordinate-only {overall['coord_coordinate_only']:.4f}"
                 if "coord_coordinate_only" in overall else ""))
        print(f"  atom CE:   joint {overall['atom']:.4f} | own-state posterior "
              f"{overall['atom_own_state_posterior']:.4f}"
              f" | marginal {overall['atom_marginal']:.4f} | accuracy {overall['atom_accuracy']:.4f}")
        print("  by t:   " + " ".join(f"[{row['t_low']:.1f}) c={_fmt(row['coord'], 2)} a={_fmt(row['atom'], 2)}"
                                      for row in validation["by_time"]))
    print(f"\nTrain atom-type frequencies: "
          + " ".join(f"{s}={p:.3f}" for s, p in zip(ATOM_SYMBOLS, train_frequencies.tolist())))
    print(f"\nReference chemistry ({reference_chemistry['molecules']} train molecules, metric calibration):"
          f" atom {reference_chemistry['atom_stability']:.3f} | molecule "
          f"{reference_chemistry['molecule_stability']:.3f} | connected {reference_chemistry['connected_rate']:.3f}")
    if len(noise_ladder) > 1:
        print("Noise tolerance of the reference geometries (true types, no bond information):")
        print("  " + " ".join(f"σ={row['sigma_angstrom']:.2f}:{row['atom_stability']:.3f}/"
                              f"{row['molecule_stability']:.3f}" for row in noise_ladder))
        print("  (σ Å : atom stability / molecule stability — read the model's atom stability off this ladder)")
    print(f"Matched-count training reference: {reference_diversity['distinct_compositions']} distinct compositions"
          f" of {reference_diversity['samples']} (excess over counts "
          f"{reference_diversity['excess_distinct_compositions']}), within-count modal share "
          f"{reference_diversity['within_count_modal_share']:.3f}")
    for init, value in results.items():
        diversity, margin = value["diversity"], value["endpoint_margin"]
        freqs = " ".join(f"{s}={p:.3f}" for s, p in value["atom_type_frequencies"].items())
        h = value["type_conditioned_neighbours"]["H"]
        print(f"\ninit={init}: {freqs} | TV {value['atom_type_tv_to_train']:.3f}")
        print(f"  distinct compositions {diversity['distinct_compositions']}/{diversity['samples']}"
              f" (excess over counts {diversity['excess_distinct_compositions']})"
              f" | distinct sequences {diversity['distinct_sequences']}"
              f" | within-count modal share {diversity['within_count_modal_share']:.3f}")
        print(f"  margin mean {margin['mean']:.3f} min {margin['min']:.2e} near-ties {margin['near_ties']}"
              f" | SIMPLEXPROJ {value['sampler_diagnostics']['projection_activations']}"
              f" | max tangency {value['sampler_diagnostics']['max_tangency_error']:.1e}")
        if h.get("atoms"):
            print(f"  H nearest neighbour: median {h['nn_distance_median']:.3f} Å, "
                  f"H-H {h['nn_type_fraction']['H']:.3f} (train H-H "
                  f"{reference_neighbours['H']['nn_type_fraction']['H']:.3f})")
        checks = value["geometry"]["checks"]
        vs = value["geometry_vs_reference"]
        print(f"  geometry pass {checks['all_pass_rate']:.3f} | W1 pair {vs['pair_distance']['wasserstein_1']:.3f}"
              f" | TV NN {vs['nearest_neighbour_distance']['total_variation']:.3f} | {value['seconds']:.0f}s")
        chemistry = value["chemistry"]
        print(f"  stability: atom {chemistry['atom_stability']:.3f} | molecule {chemistry['molecule_stability']:.4f}"
              f" | connected {chemistry['connected_rate']:.3f}"
              f" | H parity {chemistry['hydrogen_parity_rate']:.3f}"
              f" | over/under-valent {chemistry['over_valent_atom_fraction']:.3f}/"
              f"{chemistry['under_valent_atom_fraction']:.3f}")
        print("  single fragment at: "
              + " ".join(f"{t}Å={r:.3f}" for t, r in chemistry["geometric_connectivity"].items()))
        print("  pair distances (median [q25-q75] Å, reference in brackets):")
        for pair, stats_pair in list(chemistry["pair_distances"].items())[:6]:
            ref_pair = reference_chemistry["pair_distances"].get(pair)
            reference_text = (f"  ref {ref_pair['median']:.3f} [{ref_pair['q25']:.3f}-{ref_pair['q75']:.3f}]"
                              if ref_pair else "  ref n/a")
            print(f"    {pair:>5s} {stats_pair['median']:.3f} "
                  f"[{stats_pair['q25']:.3f}-{stats_pair['q75']:.3f}]"
                  f" x{stats_pair['per_molecule']:.2f}/mol{reference_text}")
    if coordinate_only_report is not None:
        checks = coordinate_only_report["geometry"]["checks"]
        vs = coordinate_only_report["geometry_vs_reference"]
        print(f"\ncoordinate-only: geometry pass {checks['all_pass_rate']:.3f}"
              f" | W1 pair {vs['pair_distance']['wasserstein_1']:.3f}"
              f" | TV NN {vs['nearest_neighbour_distance']['total_variation']:.3f}")
        print("  single fragment at: "
              + " ".join(f"{t}Å={r:.3f}" for t, r in coordinate_only_report["geometric_connectivity"].items()))
    if paired is not None:
        print(f"\nPaired {paired['inits'][0]} vs {paired['inits'][1]}: identical atoms "
              f"{paired['identical_atom_fraction']:.3f}, sequences {paired['identical_sequence_fraction']:.3f}, "
              f"compositions {paired['identical_composition_fraction']:.3f}")
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
