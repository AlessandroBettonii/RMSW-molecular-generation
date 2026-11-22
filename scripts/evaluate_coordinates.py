"""Phase 2 evaluation: sample coordinate clouds and compare them with QM9.

For each requested Euler step count, draws ``--num-samples`` clouds whose atom
counts come from the training-split empirical count prior, converts them to
Å with the fixed preprocessing scale, and reports:

* finite / centering / overlap / isolated-atom checks;
* radius of gyration (pooled and per atom count);
* all-pair and nearest-neighbour distance distributions;
* distribution distances (1-Wasserstein, histogram total variation) to a
  training-split reference;
* integration stability: per-molecule RMSD to the finest step count.  Every
  step count starts from the *same* initial noise, so differences come only
  from the integrator.

Two baselines put the numbers in scale: the centered Gaussian prior itself
(what "the model did nothing" looks like) and held-out validation molecules
(what "indistinguishable from QM9" looks like).

Example::

    python scripts/evaluate_coordinates.py checkpoints/coordinate-only/best.pt \\
        --num-samples 1000 --steps 50 100 200 --device cuda:0 \\
        --output outputs/phase2/coordinate_eval.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
for module_path in (SRC, SRC / "data"):
    sys.path.insert(0, str(module_path))

from evaluation.point_cloud_metrics import (  # noqa: E402
    GeometryCheckConfig,
    compare_to_reference,
    point_cloud_statistics,
    strip_raw,
)
from flows.atom_count_prior import EmpiricalCountPrior  # noqa: E402
from flows.coordinate_flow import sample_gaussian_noise  # noqa: E402
from flows.sampler import EulerSamplerConfig, sample_coordinates  # noqa: E402
from models.molecular_generator import EGNNConfig, MolecularGenerator  # noqa: E402
from qm9_data_loader import DEFAULT_QM9_DATA_DIR, load_qm9_split  # noqa: E402
from qm9_preprocessing import COORD_SCALE  # noqa: E402
from training.trainer import load_checkpoint  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_QM9_DATA_DIR)
    parser.add_argument("--num-samples", type=int, default=1000)
    parser.add_argument("--steps", type=int, nargs="+", default=[50, 100, 200])
    parser.add_argument("--reference-molecules", type=int, default=10000,
                        help="random training molecules used as the reference distribution")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "outputs" / "phase2" / "coordinate_eval.json")
    parser.add_argument("--save-samples", type=Path, help="optional .pt file with the generated clouds (Å)")
    args = parser.parse_args()
    if args.num_samples < 1 or args.batch_size < 1 or args.reference_molecules < 1 or args.seed < 0:
        raise ValueError("num-samples, batch-size and reference-molecules must be positive; seed non-negative")
    if any(step < 1 for step in args.steps):
        raise ValueError("steps must be positive")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but unavailable: {args.device}")
    args.steps = sorted(set(args.steps))
    return args


def _read_checkpoint(path: Path) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _pad(clouds: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    n = max(cloud.shape[0] for cloud in clouds)
    coords = torch.zeros((len(clouds), n, 3), dtype=torch.float64)
    mask = torch.zeros((len(clouds), n), dtype=torch.bool)
    for index, cloud in enumerate(clouds):
        coords[index, : cloud.shape[0]] = cloud
        mask[index, : cloud.shape[0]] = True
    return coords, mask


def _reference_clouds(split, indices: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """Centered source-unit (Å) coordinates of the selected molecules."""
    clouds = []
    for index in indices:
        coords = split[index].coords.to(torch.float64)
        clouds.append(coords - coords.mean(dim=0, keepdim=True))
    return _pad(clouds)


def _generate(model, counts: torch.Tensor, steps: int, sigma: float, max_atoms: int,
              args: argparse.Namespace) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Sample in count-sorted chunks; chunk ``k`` always uses seed ``seed + k``."""
    order = torch.argsort(counts, stable=True)
    config = EulerSamplerConfig(steps=steps, sigma_coord=sigma, max_atoms=max_atoms)
    device = torch.device(args.device)
    coords = torch.zeros((counts.numel(), int(counts.max()), 3), dtype=torch.float64)
    started = time.perf_counter()
    for chunk_index, start in enumerate(range(0, counts.numel(), args.batch_size)):
        chunk = order[start:start + args.batch_size]
        generator = torch.Generator(device=device).manual_seed(args.seed + chunk_index)
        samples = sample_coordinates(model, counts[chunk], config=config, device=device, generator=generator)
        width = samples.coords.shape[1]
        coords[chunk, :width] = samples.coords.double().cpu() * COORD_SCALE
    elapsed = time.perf_counter() - started
    mask = torch.arange(coords.shape[1])[None, :] < counts[:, None]
    return coords, mask, elapsed


def _prior_clouds(counts: torch.Tensor, sigma: float, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    mask = torch.arange(int(counts.max()))[None, :] < counts[:, None]
    noise = sample_gaussian_noise(mask, sigma_coord=sigma, dtype=torch.float64,
                                  generator=torch.Generator().manual_seed(seed))
    return noise * COORD_SCALE, mask


def _rmsd(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.unsqueeze(-1).to(a.dtype)
    return torch.sqrt(((a - b) * m).square().sum(dim=(1, 2)) / mask.sum(dim=1))


def _row(name: str, comparison: dict, stats: dict) -> str:
    def fmt(value):
        return "   n/a" if value is None else f"{value:6.3f}"
    return (f"{name:>14} | pass {stats['checks']['all_pass_rate']:5.3f} | "
            f"Rg {stats['radius_of_gyration']['mean']:5.2f} | "
            f"NN med {stats['nearest_neighbour_distance']['median']:5.2f} | "
            f"W1 pair {fmt(comparison['pair_distance']['wasserstein_1'])} | "
            f"W1 NN {fmt(comparison['nearest_neighbour_distance']['wasserstein_1'])} | "
            f"TV NN {fmt(comparison['nearest_neighbour_distance']['total_variation'])} | "
            f"Rg|d| per-count {fmt(comparison['radius_of_gyration_count_weighted_abs_difference'])}")


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    geometry = GeometryCheckConfig()

    metadata = _read_checkpoint(args.checkpoint)
    model_config = EGNNConfig(**metadata["model_config"])
    model = MolecularGenerator(model_config).to(args.device)
    load_checkpoint(args.checkpoint, model=model, map_location="cpu")
    sigma = float(metadata.get("coordinate_path_config", {}).get("sigma_coord", 1.0))

    print("Loading QM9 train/val splits ...", flush=True)
    train = load_qm9_split("train", args.data_dir)
    val = load_qm9_split("val", args.data_dir)
    train_counts = [int(train[i].atomic_numbers.numel()) for i in range(len(train))]
    prior = EmpiricalCountPrior.from_counts(train_counts, source="train")
    if prior.max_count > model_config.max_atoms:
        raise ValueError(f"training counts reach {prior.max_count} > model max_atoms {model_config.max_atoms}")

    rng = torch.Generator().manual_seed(args.seed)
    counts = prior.sample(args.num_samples, generator=rng)
    ref_indices = torch.randperm(len(train), generator=rng)[: args.reference_molecules].tolist()
    val_indices = torch.randperm(len(val), generator=rng)[: args.num_samples].tolist()

    reference = point_cloud_statistics(*_reference_clouds(train, ref_indices), geometry)
    validation = point_cloud_statistics(*_reference_clouds(val, val_indices), geometry)
    noise = point_cloud_statistics(*_prior_clouds(counts, sigma, args.seed), geometry)

    results: dict[str, dict] = {}
    finest_coords, finest_mask = None, None
    generated: dict[int, torch.Tensor] = {}
    for steps in args.steps:
        print(f"Sampling {args.num_samples} clouds with {steps} Euler steps ...", flush=True)
        coords, mask, elapsed = _generate(model, counts, steps, sigma, model_config.max_atoms, args)
        stats = point_cloud_statistics(coords, mask, geometry)
        results[str(steps)] = {"seconds": elapsed, "statistics": stats,
                               "vs_reference": compare_to_reference(stats, reference)}
        generated[steps] = coords
        finest_coords, finest_mask = coords, mask

    finest = args.steps[-1]
    for steps in args.steps:
        rmsd = _rmsd(generated[steps], finest_coords, finest_mask)
        rmsd = rmsd[torch.isfinite(rmsd)]
        results[str(steps)]["rmsd_to_finest_steps"] = {
            "finest_steps": finest,
            "mean": float(rmsd.mean()) if rmsd.numel() else None,
            "median": float(rmsd.median()) if rmsd.numel() else None,
            "max": float(rmsd.max()) if rmsd.numel() else None,
            "units": "angstrom",
        }

    report = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_global_step": metadata.get("global_step"),
        "checkpoint_best_validation_loss": metadata.get("best_validation_loss"),
        "training_molecules_seen": metadata.get("run_metadata", {}).get("train_molecule_count"),
        "units": "angstrom (normalized coordinates x COORD_SCALE)",
        "coordinate_scale": COORD_SCALE,
        "sigma_coord": sigma,
        "seed": args.seed,
        "num_samples": args.num_samples,
        "count_prior": prior.to_dict(),
        "geometry_checks": geometry.__dict__,
        "reference": {"split": "train", "molecules": len(ref_indices), "statistics": strip_raw(reference)},
        "baselines": {
            "gaussian_prior": {"statistics": strip_raw(noise), "vs_reference": compare_to_reference(noise, reference)},
            "validation_split": {"statistics": strip_raw(validation),
                                 "vs_reference": compare_to_reference(validation, reference)},
        },
        "generated": {
            steps: {**value, "statistics": strip_raw(value["statistics"])} for steps, value in results.items()
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))

    if args.save_samples is not None:
        args.save_samples.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"counts": counts, "coords_by_steps": generated, "units": "angstrom",
                    "seed": args.seed}, args.save_samples)

    print()
    print(f"Reference: {len(ref_indices)} train molecules | Rg {reference['radius_of_gyration']['mean']:.2f} Å "
          f"| NN median {reference['nearest_neighbour_distance']['median']:.2f} Å")
    print(_row("val (ceiling)", report["baselines"]["validation_split"]["vs_reference"], validation))
    print(_row("noise (floor)", report["baselines"]["gaussian_prior"]["vs_reference"], noise))
    for steps, value in results.items():
        print(_row(f"{steps} steps", value["vs_reference"], value["statistics"]))
    print()
    for steps, value in results.items():
        r = value["rmsd_to_finest_steps"]
        print(f"{steps:>5} steps: {value['seconds']:6.1f}s | RMSD to {finest} steps "
              f"mean {r['mean']:.3f} Å, max {r['max']:.3f} Å")
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
