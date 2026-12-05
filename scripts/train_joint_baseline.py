"""Train the joint QM9 flow-matching model: Phase 4 (``--fields coord-atom``), Phase 5 (``--fields all``)
or Fisher-Flow run 1 (``--path fisher --fields all``).

One EGNN predicts the coordinate velocity and clean categorical logits from
the noisy joint state at a shared time.  Coordinates use the centered
Gaussian linear path; atom types -- and, with ``--fields all``, formal
charges and undirected bonds -- use the Gumbel-Softmax path (Tang et al.,
2025) with the paper's Appendix G.2 defaults, one config for every field.
The model never sees clean labels.

``--fields coord-atom`` (the default) is exactly the Phase 4 objective, so
every existing recipe and checkpoint is unaffected.  ``--fields all`` trains
four terms; a Phase 5 run must start a fresh checkpoint directory, because
the trainer refuses to resume across objectives.  At startup it prints the
training class frequencies of all three categorical fields with their
context-free cross-entropy references, and records them in ``run_metadata``.

Phase 5 example (the capacity recipe proposed for gate G1)::

    python scripts/train_joint_baseline.py --fields all \\
        --device cuda:0 --checkpoint-dir "$PWD/checkpoints/joint/full_L9H256_3M" \\
        --batch-size 32 --learning-rate 1e-4 --max-optimizer-steps 93750 \\
        --num-layers 9 --hidden-dim 256 --log-interval 1

Example (the coordinate release recipe, for a matched comparison)::

    python scripts/train_joint_baseline.py \\
        --device cuda:0 \\
        --checkpoint-dir "$PWD/checkpoints/joint/coord_atom_B32_3M" \\
        --batch-size 32 --learning-rate 1e-4 --max-optimizer-steps 93750 \\
        --log-interval 1

With the same ``--seed`` and ``--batch-size`` as a coordinate-only run, the
validation coordinate loss is computed on the identical validation times and
coordinate noise, because the Gumbel noise uses its own RNG stream.

``--path fisher`` (``md/FISHER_FLOW_IMPLEMENTATION.md`` §17.4.6) replaces the
categorical path of all three fields with Fisher-Flow (``FisherPathConfig``
defaults) and is accepted only with ``--fields all``.  It is Phase 5's run
with one change, so it refuses everything that would make it a second change:
the Gumbel-only flags (``--tau-max``, ``--lambda-decay``, ``--beta``,
``--sampler-init``), any loss weight other than ``1.0`` and any
``--time-weighting`` other than ``none``.  The model is built after
``seed_everything(seed)`` and before anything path-specific, so its initial
parameters equal the Gumbel run's at the same seed.  Use a fresh
``--checkpoint-dir``: the trainer refuses to resume across the two paths.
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
from evaluation.categorical_metrics import (  # noqa: E402
    ATOM_SYMBOLS,
    BOND_SYMBOLS,
    CHARGE_SYMBOLS,
    bonded_frequencies,
    entropy,
    frequencies,
)
from flows.categorical.fisher_rao_flow import FisherPathConfig  # noqa: E402
from flows.categorical.gumbel_flow import INITIALIZATIONS, GumbelPathConfig, target_win_probability  # noqa: E402
from models.molecular_generator import EGNNConfig, MolecularGenerator  # noqa: E402
from qm9_bucket_sampler import BucketBatchSampler  # noqa: E402
from qm9_data_loader import DEFAULT_QM9_DATA_DIR, load_qm9_split  # noqa: E402
from qm9_preprocessing import preprocess_molecule  # noqa: E402
from training.losses import COORD_FRAMES, TIME_WEIGHTINGS, LossTimeWeighting, LossWeights  # noqa: E402
from training.trainer import (  # noqa: E402
    TrainingConfig,
    fit_joint_flow,
    fit_molecular_fisher_flow,
    fit_molecular_flow,
    seed_everything,
)

# Gumbel path flags.  Their parser default is None so that ``--path fisher`` can
# tell an explicit value from the default; ``gumbel_settings`` fills these in.
GUMBEL_DEFAULTS = {"tau_max": 10.0, "lambda_decay": 3.0, "beta": 2.0, "sampler_init": "gumbel"}
LOSS_WEIGHT_FLAGS = ("coord_weight", "atom_weight", "charge_weight", "bond_weight")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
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
    parser.add_argument("--path", choices=("gumbel", "fisher"), default="gumbel",
                        help="categorical path: gumbel (Phase 4/5, default) or fisher (Fisher-Flow run 1; "
                             "needs --fields all)")
    parser.add_argument("--tau-max", type=float,
                        help=f"Gumbel path tau_max (Appendix G.2; default {GUMBEL_DEFAULTS['tau_max']}); gumbel only")
    parser.add_argument("--lambda-decay", type=float,
                        help=f"Gumbel path lambda (Appendix G.2; default {GUMBEL_DEFAULTS['lambda_decay']}); "
                             "gumbel only")
    parser.add_argument("--beta", type=float,
                        help=f"Gumbel noise scale beta (Appendix G.2; default {GUMBEL_DEFAULTS['beta']}); gumbel only")
    parser.add_argument("--sampler-init", choices=sorted(INITIALIZATIONS),
                        help="default categorical sampler start recorded in the checkpoint (inference only; "
                             f"default {GUMBEL_DEFAULTS['sampler_init']}); gumbel only")
    parser.add_argument("--fields", choices=("coord-atom", "all"), default="coord-atom",
                        help="coord-atom: Phase 4 objective (default); all: Phase 5, adding formal charges and bonds")
    parser.add_argument("--coord-weight", type=float, default=1.0)
    parser.add_argument("--atom-weight", type=float, default=1.0)
    parser.add_argument("--charge-weight", type=float, default=1.0, help="Phase 5 only (--fields all)")
    parser.add_argument("--bond-weight", type=float, default=1.0, help="Phase 5 only (--fields all)")
    parser.add_argument("--time-weighting", choices=TIME_WEIGHTINGS, default="none",
                        help="per-molecule loss weight w(t); 'flowmol' is the released Fisher-Flow QM9 "
                             "objective, clamp(t/(1-t), 0.05, 1.5)")
    parser.add_argument("--time-weighting-coord-frame", choices=COORD_FRAMES,
                        help="with --time-weighting flowmol: 'endpoint' (default) weights the coordinate "
                             "velocity MSE by (1-t)^2 w(t), upstream's endpoint term exactly; 'velocity' "
                             "weights it by w(t)")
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
    return parser.parse_args(argv)


def gumbel_settings(args: argparse.Namespace) -> dict:
    """The Gumbel path flags with their defaults filled in."""
    return {name: default if getattr(args, name) is None else getattr(args, name)
            for name, default in GUMBEL_DEFAULTS.items()}


def check_fisher_arguments(args: argparse.Namespace) -> None:
    """Refuse every ``--path fisher`` setting that would make run 1 differ from Phase 5 twice.

    Enforces ``md/FISHER_FLOW_IMPLEMENTATION.md`` §26 item 15 (c) in code: the
    Fisher run is paired with Phase 5 at all loss weights ``1.0`` and no time
    weighting, and nothing Gumbel-specific is accepted silently.
    """
    if args.path != "fisher":
        return
    if args.fields != "all":
        raise ValueError("--path fisher needs --fields all: run 1 is the four-field Phase 5 comparison "
                         "(the coordinate + atom Fisher objective is not implemented)")
    given = [f"--{name.replace('_', '-')}" for name in GUMBEL_DEFAULTS if getattr(args, name) is not None]
    if given:
        raise ValueError(f"Gumbel-path flag(s) {', '.join(given)} are refused under --path fisher")
    weights = [f"--{name.replace('_', '-')}={getattr(args, name)}" for name in LOSS_WEIGHT_FLAGS
               if getattr(args, name) != 1.0]
    if weights:
        raise ValueError(f"--path fisher keeps every loss weight at 1.0 (paired with Phase 5); got {', '.join(weights)}")
    if args.time_weighting != "none" or args.time_weighting_coord_frame is not None:
        raise ValueError("--path fisher keeps --time-weighting none (paired with Phase 5)")


def build_model(args: argparse.Namespace, max_atoms: int) -> MolecularGenerator:
    """The EGNN of every joint run; built right after ``seed_everything`` and data preparation."""
    return MolecularGenerator(EGNNConfig(
        max_atoms=max_atoms, num_layers=args.num_layers, hidden_dim=args.hidden_dim,
    )).to(args.device)


def _prepare_split(split: str, data_dir: Path, *, training: bool, seed: int, limit: int | None):
    raw = load_qm9_split(split, data_dir)
    indices = range(min(len(raw), limit)) if limit is not None else range(len(raw))
    # NumPy random number generator for coordinates rotations (data augmentation).
    rng = np.random.default_rng(seed) if training else None
    prepared = [preprocess_molecule(raw[index], training=training, rng=rng) for index in indices]
    return raw, prepared


def categorical_class_statistics(molecules, beta: float | None) -> dict:
    """Training class frequencies of atoms, charges and bonds, with context-free references.

    ``pooled_marginal_ce`` is the entropy of the pooled class frequencies: the
    cross-entropy of a head that ignores its input.  A term sitting at that
    value has learned nothing; a context-using head beats it.  These are
    references, not floors (``md/PHASE5_PLAN.md`` §6).  Bonds are counted over
    canonical pairs ``i < j``, the training denominator.  ``target_win_rate``
    is a Gumbel-path quantity; with ``beta=None`` (the Fisher path) it is
    omitted.
    """
    atoms = torch.cat([molecule.atom_types for molecule in molecules]).long()
    charges = torch.cat([molecule.charges for molecule in molecules]).long()
    bond_counts = torch.zeros(len(BOND_SYMBOLS), dtype=torch.long)
    upper_indices: dict[int, torch.Tensor] = {}
    for molecule in molecules:
        n = int(molecule.atom_types.shape[0])
        if n not in upper_indices:
            upper_indices[n] = torch.triu_indices(n, n, offset=1)
        rows, cols = upper_indices[n]
        bond_counts += torch.bincount(molecule.bonds[rows, cols].long(), minlength=len(BOND_SYMBOLS))
    atom_freq = frequencies(torch.bincount(atoms, minlength=len(ATOM_SYMBOLS)))
    charge_freq = frequencies(torch.bincount(charges, minlength=len(CHARGE_SYMBOLS)))
    bond_freq = frequencies(bond_counts)
    bonded = bonded_frequencies(bond_counts)
    nitrogen = atoms == ATOM_SYMBOLS.index("N")
    win = (lambda classes: target_win_probability(classes, beta)) if beta is not None else (lambda classes: None)
    stats = {
        "molecules": len(molecules),
        "atom": {"frequencies": dict(zip(ATOM_SYMBOLS, atom_freq.tolist())),
                 "pooled_marginal_ce": entropy(atom_freq),
                 "target_win_rate": win(len(ATOM_SYMBOLS))},
        "charge": {"frequencies": dict(zip(CHARGE_SYMBOLS, charge_freq.tolist())),
                   "pooled_marginal_ce": entropy(charge_freq),
                   "target_win_rate": win(len(CHARGE_SYMBOLS)),
                   "charged_nitrogen_fraction": float((charges[nitrogen] != 1).double().mean())
                   if bool(nitrogen.any()) else None},
        "bond": {"pairs": int(bond_counts.sum()),
                 "frequencies_all_pairs": dict(zip(BOND_SYMBOLS, bond_freq.tolist())),
                 "frequencies_bonded_only": None if bonded is None else dict(zip(BOND_SYMBOLS[1:], bonded.tolist())),
                 "pooled_marginal_ce": entropy(bond_freq),
                 "bonded_only_marginal_ce": None if bonded is None else entropy(bonded),
                 "target_win_rate": win(len(BOND_SYMBOLS))},
    }
    if beta is None:
        for name in ("atom", "charge", "bond"):
            del stats[name]["target_win_rate"]
    return stats


def _print_class_statistics(stats: dict) -> None:
    print(f"Training class statistics ({stats['molecules']} molecules; CE references are context-free, "
          "not floors):", flush=True)
    for name in ("atom", "charge", "bond"):
        field = stats[name]
        freqs = field.get("frequencies") or field["frequencies_all_pairs"]
        print(f"  {name:6s} " + " ".join(f"{k}={v:.4f}" for k, v in freqs.items())
              + f" | marginal CE {field['pooled_marginal_ce']:.3f} nats"
              + (f" | target-win rate {field['target_win_rate']:.4f}" if "target_win_rate" in field else ""),
              flush=True)
    print("  Do not read a low charge term as success: a constant-neutral head scores "
          f"{stats['charge']['frequencies']['0']:.3f} accuracy. Read +1/-1 recall instead.", flush=True)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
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
    check_fisher_arguments(args)
    fisher = args.path == "fisher"

    config = TrainingConfig(
        epochs=None if args.max_optimizer_steps is not None else args.epochs,
        max_optimizer_steps=args.max_optimizer_steps,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        sigma_coord=args.sigma_coord,
        seed=args.seed,
        learning_rate=args.learning_rate,
    )
    gumbel = gumbel_settings(args)
    path_kwargs: dict = (
        {"fisher_config": FisherPathConfig()} if fisher else
        {"gumbel_config": GumbelPathConfig(tau_max=gumbel["tau_max"], lambda_decay=gumbel["lambda_decay"],
                                           beta=gumbel["beta"], init=gumbel["sampler_init"])}
    )
    full = args.fields == "all"
    if not full and (args.charge_weight != 1.0 or args.bond_weight != 1.0):
        raise ValueError("--charge-weight/--bond-weight need --fields all")
    loss_weights = LossWeights(coord=args.coord_weight, atom=args.atom_weight,
                               charge=args.charge_weight, bond=args.bond_weight)
    if args.time_weighting == "none" and args.time_weighting_coord_frame is not None:
        raise ValueError("--time-weighting-coord-frame needs --time-weighting flowmol")
    time_weighting = LossTimeWeighting(
        kind=args.time_weighting,
        **({"coord_frame": args.time_weighting_coord_frame} if args.time_weighting_coord_frame else {}),
    )
    print(f"Loss weights: {loss_weights.to_dict()}; time weighting: {time_weighting.to_dict()}", flush=True)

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

    model = build_model(args, config.bucket_sizes[-1])
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(f"EGNN: {args.num_layers} layers, hidden {args.hidden_dim}, "
          f"{parameter_count / 1e6:.2f}M parameters", flush=True)

    run_metadata = {
        "phase": ("Fisher-Flow run 1: joint coordinates + atom types + formal charges + bonds, "
                  "Fisher-Rao categorical path" if fisher
                  else "5: joint coordinates + atom types + formal charges + bonds" if full
                  else "4: joint coordinates + atom types"),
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
    if full:
        statistics = categorical_class_statistics(train_molecules, None if fisher else gumbel["beta"])
        _print_class_statistics(statistics)
        run_metadata["train_class_statistics"] = statistics

    fit = fit_molecular_fisher_flow if fisher else fit_molecular_flow if full else fit_joint_flow
    fit(
        model,
        train_loader,
        validation_loader,
        config,
        **path_kwargs,
        loss_weights=loss_weights,
        time_weighting=time_weighting,
        device=args.device,
        checkpoint_dir=args.checkpoint_dir,
        resume_from=args.resume_from,
        log_interval=args.log_interval,
        run_metadata=run_metadata,
    )


if __name__ == "__main__":
    main()
