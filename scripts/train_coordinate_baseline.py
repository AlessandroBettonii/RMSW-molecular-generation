"""Train the coordinate-only QM9 flow-matching baseline.

Example::

    CUDA_VISIBLE_DEVICES=0 python scripts/train_coordinate_baseline.py \
        --device cuda:0 \
        --data-dir "$PWD/data/qm9/smol" \
        --checkpoint-dir "$PWD/checkpoints/coordinate-trial" \
        --batch-size 32 \
        --num-workers 0 \
        --epochs 30 \
        --max-train-molecules 5000 \
        --max-validation-molecules 1000 \
        --log-interval 10
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
for module_path in (SRC, SRC / "data", SRC / "data" / "batching"):
    sys.path.insert(0, str(module_path))

from batching.batcher import collate_molecules  # noqa: E402
from models.molecular_generator import EGNNConfig, MolecularGenerator  # noqa: E402
from qm9_bucket_sampler import BucketBatchSampler  # noqa: E402
from qm9_data_loader import DEFAULT_QM9_DATA_DIR, load_qm9_split  # noqa: E402
from qm9_preprocessing import preprocess_molecule  # noqa: E402
from training.trainer import TrainingConfig, fit_coordinate_flow, seed_everything  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_QM9_DATA_DIR)
    parser.add_argument("--checkpoint-dir", type=Path, default=PROJECT_ROOT / "checkpoints" / "coordinate-only")
    # training hyper parameters
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--max-optimizer-steps", type=int)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--sigma-coord", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    # model capacity (defaults are the EGNNConfig defaults, i.e. the Phase 2 baseline)
    parser.add_argument("--num-layers", type=int, default=EGNNConfig.num_layers,
                        help=f"EGNN message-passing layers (default: {EGNNConfig.num_layers})")
    parser.add_argument("--hidden-dim", type=int, default=EGNNConfig.hidden_dim,
                        help=f"EGNN hidden width (default: {EGNNConfig.hidden_dim})")
    # hardware configuration
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    # Reproducibility and resuming
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    # Dataset size limitations
    parser.add_argument("--max-train-molecules", type=int, help="optional cap for a short initial run")
    parser.add_argument("--max-validation-molecules", type=int, help="optional cap for a short initial run")
    # Logging
    parser.add_argument(
        "--log-interval",
        type=int,
        default=10,
        help="print train and validation losses every N completed epochs (default: 10)",
    )
    return parser.parse_args()


def _prepare_split(split: str, data_dir: Path, *, training: bool, seed: int, limit: int | None):
    raw = load_qm9_split(split, data_dir)
    # Select the molecules (limit=None, all molecules are selected)
    indices = range(min(len(raw), limit)) if limit is not None else range(len(raw))
    # NumPy random number generator for coordinates rotations (data augmentation.)
    rng = np.random.default_rng(seed) if training else None
    # Preprocessing pipeline to every selected molecule
    prepared = [preprocess_molecule(raw[index], training=training, rng=rng) for index in indices]
    
    return raw, prepared

"""
def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
"""


def main() -> None:
    args = parse_args()
    
    # validate arguments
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
    if args.max_train_molecules is not None and args.max_train_molecules < 1:
        raise ValueError("--max-train-molecules must be positive")
    if args.max_validation_molecules is not None and args.max_validation_molecules < 1:
        raise ValueError("--max-validation-molecules must be positive")

    # create training configuration
    config = TrainingConfig(
        # either epoch based or optimizer-step based training
        epochs=None if args.max_optimizer_steps is not None else args.epochs,
        max_optimizer_steps=args.max_optimizer_steps,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        sigma_coord=args.sigma_coord,
        seed=args.seed,
        learning_rate=args.learning_rate,
    )
    
    # seed everything for reproducibility
    seed_everything(args.seed)
    
    # prepare train and validation split, retrieving both raw and preprocessed molecules
    train_raw, train_molecules = _prepare_split(
        "train", args.data_dir, training=True, seed=config.resolved_coordinate_augmentation_seed,
        limit=args.max_train_molecules,
    )
    val_raw, validation_molecules = _prepare_split(
        "val", args.data_dir, training=False, seed=config.resolved_validation_seed,
        limit=args.max_validation_molecules,
    )
    
    # Bucket-per-number-of-atoms generation
    train_sampler = BucketBatchSampler(
        train_molecules,
        args.batch_size,
        bucket_sizes=config.bucket_sizes,
        shuffle=True,
        drop_last=config.drop_last,
        seed=config.resolved_data_order_seed,
    )
    validation_sampler = BucketBatchSampler(
        validation_molecules,
        args.batch_size,
        bucket_sizes=config.bucket_sizes,
        shuffle=False,
        drop_last=False,
        seed=config.resolved_validation_seed + 1,
    )
    
    # Data Loaders
    train_loader_generator = torch.Generator().manual_seed(config.resolved_data_order_seed + 1)
    validation_loader_generator = torch.Generator().manual_seed(config.resolved_validation_seed + 2)
    train_loader = DataLoader(
        train_molecules,
        batch_sampler=train_sampler,
        collate_fn=collate_molecules,
        num_workers=config.num_workers,
        generator=train_loader_generator,
    )
    validation_loader = DataLoader(
        validation_molecules,
        batch_sampler=validation_sampler,
        collate_fn=collate_molecules,
        num_workers=config.num_workers,
        generator=validation_loader_generator,
    )

    # Model generation
    model = MolecularGenerator(EGNNConfig(
        max_atoms=config.bucket_sizes[-1], num_layers=args.num_layers, hidden_dim=args.hidden_dim,
    )).to(args.device)
    print(f"EGNN: {args.num_layers} layers, hidden {args.hidden_dim}, "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters", flush=True)

    # Model training
    fit_coordinate_flow(
        model,
        train_loader,
        validation_loader,
        config,
        device=args.device,
        checkpoint_dir=args.checkpoint_dir,
        resume_from=args.resume_from,
        log_interval=args.log_interval,
        run_metadata={
            "dataset": "QM9",
            "train_source": str(train_raw.source_path),
            "validation_source": str(val_raw.source_path),
            #"train_sha256": _sha256(train_raw.source_path),
            #"validation_sha256": _sha256(val_raw.source_path),
            "train_molecule_count": len(train_molecules),
            "validation_molecule_count": len(validation_molecules),
            "split_provenance": "existing project splits; provenance is provisional",
            "coordinate_augmentation": "seeded random rotation for train; deterministic validation preprocessing",
            "data_order_seed": config.resolved_data_order_seed,
            "coordinate_augmentation_seed": config.resolved_coordinate_augmentation_seed,
            "data_loader_worker_seed": config.resolved_data_order_seed + 1,
        },
    )


if __name__ == "__main__":
    main()
