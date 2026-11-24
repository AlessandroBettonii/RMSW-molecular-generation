"""Train the Phase 4 joint coordinate + atom-type QM9 flow-matching model.

One EGNN predicts the coordinate velocity and clean atom-type logits from the
noisy joint state at a shared time.  Coordinates use the centered Gaussian
linear path; atom types use the Gumbel-Softmax path (Tang et al., 2025) with
the paper's Appendix G.2 defaults.  The model never sees clean labels.

Example (the coordinate release recipe, for a matched comparison)::

    python scripts/train_joint_baseline.py \\
        --device cuda:0 \\
        --checkpoint-dir "$PWD/checkpoints/joint/coord_atom_B32_3M" \\
        --batch-size 32 --learning-rate 1e-4 --max-optimizer-steps 93750 \\
        --log-interval 1

With the same ``--seed`` and ``--batch-size`` as a coordinate-only run, the
validation coordinate loss is computed on the identical validation times and
coordinate noise, because the Gumbel noise uses its own RNG stream.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import platform
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
for module_path in (SRC, SRC / "data", SRC / "data" / "batching"):
    sys.path.insert(0, str(module_path))

from batching.batcher import collate_molecules  # noqa: E402
from flows.categorical.gumbel_flow import INITIALIZATIONS, GumbelPathConfig  # noqa: E402
from models.molecular_generator import EGNNConfig, MolecularGenerator  # noqa: E402
from qm9_bucket_sampler import BucketBatchSampler  # noqa: E402
from qm9_data_loader import DEFAULT_QM9_DATA_DIR, load_qm9_split  # noqa: E402
from qm9_preprocessing import preprocess_molecule  # noqa: E402
from training.losses import LossWeights  # noqa: E402
from training.trainer import TrainingConfig, fit_joint_flow, seed_everything  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_QM9_DATA_DIR)
    parser.add_argument("--checkpoint-dir", type=Path, default=PROJECT_ROOT / "checkpoints" / "joint-coord-atom")
    # training hyper parameters
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--max-optimizer-steps", type=int)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    # model capacity (defaults are the EGNNConfig defaults, i.e. the Phase 2/4 baseline)
    parser.add_argument("--num-layers", type=int, default=EGNNConfig.num_layers,
                        help=f"EGNN message-passing layers (default: {EGNNConfig.num_layers})")
    parser.add_argument("--hidden-dim", type=int, default=EGNNConfig.hidden_dim,
                        help=f"EGNN hidden width (default: {EGNNConfig.hidden_dim})")
    # paths and objective
    parser.add_argument("--sigma-coord", type=float, default=1.0)
    parser.add_argument("--tau-max", type=float, default=10.0, help="Gumbel path tau_max (Appendix G.2)")
    parser.add_argument("--lambda-decay", type=float, default=3.0, help="Gumbel path lambda (Appendix G.2)")
    parser.add_argument("--beta", type=float, default=2.0, help="Gumbel noise scale beta (Appendix G.2)")
    parser.add_argument("--sampler-init", choices=sorted(INITIALIZATIONS), default="gumbel",
                        help="default categorical sampler start recorded in the checkpoint (inference only)")
    parser.add_argument("--coord-weight", type=float, default=1.0)
    parser.add_argument("--atom-weight", type=float, default=1.0)
    # hardware configuration
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    # Reproducibility and resuming
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hash-sources", action="store_true", help="record SHA-256 of the .smol splits")
    # Dataset size limitations
    parser.add_argument("--max-train-molecules", type=int, help="optional cap for a short initial run")
    parser.add_argument("--max-validation-molecules", type=int, help="optional cap for a short initial run")
    # Logging
    parser.add_argument("--log-interval", type=int, default=10,
                        help="print train and validation losses every N completed epochs (default: 10)")
    return parser.parse_args()


def _prepare_split(split: str, data_dir: Path, *, training: bool, seed: int, limit: int | None):
    raw = load_qm9_split(split, data_dir)
    indices = range(min(len(raw), limit)) if limit is not None else range(len(raw))
    # NumPy random number generator for coordinates rotations (data augmentation).
    rng = np.random.default_rng(seed) if training else None
    prepared = [preprocess_molecule(raw[index], training=training, rng=rng) for index in indices]
    return raw, prepared


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    if args.batch_size < 1 or args.epochs < 1 or args.num_workers < 0:
        raise ValueError("batch size and epochs must be positive; workers must be non-negative")
    if args.num_layers < 1 or args.hidden_dim < 1:
        raise ValueError("--num-layers and --hidden-dim must be positive")
    if args.log_interval < 1:
        raise ValueError("--log-interval must be positive")
    if args.max_optimizer_steps is not None and args.max_optimizer_steps < 1:
        raise ValueError("--max-optimizer-steps must be positive")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but unavailable: {args.device}")
    if args.device.startswith("mps") and not torch.backends.mps.is_available():
        raise RuntimeError("MPS device requested but unavailable")
    for name in ("max_train_molecules", "max_validation_molecules"):
        value = getattr(args, name)
        if value is not None and value < 1:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")

    config = TrainingConfig(
        epochs=None if args.max_optimizer_steps is not None else args.epochs,
        max_optimizer_steps=args.max_optimizer_steps,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        sigma_coord=args.sigma_coord,
        seed=args.seed,
        learning_rate=args.learning_rate,
    )
    gumbel_config = GumbelPathConfig(
        tau_max=args.tau_max, lambda_decay=args.lambda_decay, beta=args.beta, init=args.sampler_init
    )
    loss_weights = LossWeights(coord=args.coord_weight, atom=args.atom_weight)

    seed_everything(args.seed)

    train_raw, train_molecules = _prepare_split(
        "train", args.data_dir, training=True, seed=config.resolved_coordinate_augmentation_seed,
        limit=args.max_train_molecules,
    )
    val_raw, validation_molecules = _prepare_split(
        "val", args.data_dir, training=False, seed=config.resolved_validation_seed,
        limit=args.max_validation_molecules,
    )

    # Same bucketing and loader seeding as the coordinate-only script, so the
    # validation batches (and hence the fixed validation draws) match it.
    train_sampler = BucketBatchSampler(
        train_molecules, args.batch_size, bucket_sizes=config.bucket_sizes, shuffle=True,
        drop_last=config.drop_last, seed=config.resolved_data_order_seed,
    )
    validation_sampler = BucketBatchSampler(
        validation_molecules, args.batch_size, bucket_sizes=config.bucket_sizes, shuffle=False,
        drop_last=False, seed=config.resolved_validation_seed + 1,
    )
    train_loader = DataLoader(
        train_molecules, batch_sampler=train_sampler, collate_fn=collate_molecules,
        num_workers=config.num_workers,
        generator=torch.Generator().manual_seed(config.resolved_data_order_seed + 1),
    )
    validation_loader = DataLoader(
        validation_molecules, batch_sampler=validation_sampler, collate_fn=collate_molecules,
        num_workers=config.num_workers,
        generator=torch.Generator().manual_seed(config.resolved_validation_seed + 2),
    )

    model = MolecularGenerator(EGNNConfig(
        max_atoms=config.bucket_sizes[-1], num_layers=args.num_layers, hidden_dim=args.hidden_dim,
    )).to(args.device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(f"EGNN: {args.num_layers} layers, hidden {args.hidden_dim}, "
          f"{parameter_count / 1e6:.2f}M parameters", flush=True)

    run_metadata = {
        "phase": "4: joint coordinates + atom types",
        "dataset": "QM9",
        "train_source": str(train_raw.source_path),
        "validation_source": str(val_raw.source_path),
        "train_molecule_count": len(train_molecules),
        "validation_molecule_count": len(validation_molecules),
        "split_provenance": "existing project splits; provenance is provisional",
        "coordinate_augmentation": "seeded random rotation for train; deterministic validation preprocessing",
        "data_order_seed": config.resolved_data_order_seed,
        "coordinate_augmentation_seed": config.resolved_coordinate_augmentation_seed,
        "data_loader_worker_seed": config.resolved_data_order_seed + 1,
        "device": str(args.device),
        "model_parameter_count": parameter_count,
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
    }
    if args.hash_sources:
        run_metadata["train_sha256"] = _sha256(train_raw.source_path)
        run_metadata["validation_sha256"] = _sha256(val_raw.source_path)

    fit_joint_flow(
        model,
        train_loader,
        validation_loader,
        config,
        gumbel_config=gumbel_config,
        loss_weights=loss_weights,
        device=args.device,
        checkpoint_dir=args.checkpoint_dir,
        resume_from=args.resume_from,
        log_interval=args.log_interval,
        run_metadata=run_metadata,
    )


if __name__ == "__main__":
    main()
