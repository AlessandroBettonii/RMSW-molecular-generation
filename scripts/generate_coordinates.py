"""Generate centered coordinate clouds from a coordinate-only checkpoint.

Example::

    ./.venv/bin/python scripts/generate_coordinates.py \
        checkpoints/coordinate-only/best.pt --counts 9 18 27 --steps 100

For Phase 2 evaluation against QM9 (count prior, distances, step sweep) use
``scripts/evaluate_coordinates.py`` instead.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from flows.sampler import EulerSamplerConfig, sample_coordinates
from models.molecular_generator import EGNNConfig, MolecularGenerator
from training.trainer import load_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--counts", type=int, nargs="+", required=True,
                        help="requested atom count for each generated cloud")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=Path("generated-coordinate-clouds.pt"))
    return parser.parse_args()


def _read_checkpoint(path: Path) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def main() -> None:
    args = parse_args()
    if args.steps < 1 or args.seed < 0:
        raise ValueError("steps must be positive and seed must be non-negative")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but unavailable: {args.device}")

    checkpoint_metadata = _read_checkpoint(args.checkpoint)
    model_config = EGNNConfig(**checkpoint_metadata["model_config"])
    model = MolecularGenerator(model_config).to(args.device)
    load_checkpoint(args.checkpoint, model=model, map_location="cpu")
    path_config = checkpoint_metadata.get("coordinate_path_config", {})
    sampler_config = EulerSamplerConfig(
        steps=args.steps,
        sigma_coord=float(path_config.get("sigma_coord", 1.0)),
        max_atoms=model_config.max_atoms,
    )
    generator = torch.Generator(device=torch.device(args.device)).manual_seed(args.seed)
    samples = sample_coordinates(
        model,
        torch.tensor(args.counts, dtype=torch.long),
        config=sampler_config,
        device=args.device,
        generator=generator,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "coords": samples.coords.cpu(),
            "atom_mask": samples.atom_mask.cpu(),
            "atom_counts": samples.atom_counts.cpu(),
            "coordinate_scale": 1.723299503326416,
            "coordinate_units": "normalized project coordinates",
            "sampler": {"name": "explicit_euler", "steps": sampler_config.steps,
                        "sigma_coord": sampler_config.sigma_coord, "seed": args.seed},
        },
        args.output,
    )
    print(f"Saved {len(args.counts)} coordinate cloud(s) to {args.output}")


if __name__ == "__main__":
    main()
