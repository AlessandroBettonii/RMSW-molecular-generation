#!/usr/bin/env python3
"""Verify QM9 bucketing, collation, and DataLoader delivery.

Run from the repository root, for example:

    python RMSW-molecular-generation/scripts/verify_qm9_batching.py --mode synthetic
    python RMSW-molecular-generation/scripts/verify_qm9_batching.py --mode real --split train

Synthetic mode needs no QM9 files. Real mode reads the selected existing
``.smol`` split and preprocesses it in memory; it never writes source data.
All checks and DataLoader batches run on CPU, one batch at a time.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import sys
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Production modules and the existing tests use these bare imports.
for import_path in (PROJECT_ROOT / "src" / "data", PROJECT_ROOT / "src" / "data" / "batching"):
    if str(import_path) not in sys.path:
        sys.path.insert(0, str(import_path))

from qm9_preprocessing import CoordinateTransform, PreparedMolecule, preprocess_molecule
from qm9_data_loader import DEFAULT_QM9_DATA_DIR, load_qm9_split
from batching.batcher import collate_molecules
from qm9_bucket_sampler import DEFAULT_BUCKET_SIZES, BucketBatchSampler


EXPECTED = {
    "coords": (torch.float32, 3),
    "atom_types": (torch.long, 2),
    "charges": (torch.long, 2),
    "bonds": (torch.long, 3),
    "atom_mask": (torch.bool, 2),
    "atom_counts": (torch.long, 1),
    "pair_mask": (torch.bool, 3),
}


class Verification:
    def __init__(self, split: str):
        self.split = split
        self.passed = 0
        self.failed = 0

    def check(self, condition: bool, message: str) -> bool:
        if condition:
            self.passed += 1
            return True
        self.failed += 1
        print(f"FAIL [{self.split}] {message}", file=sys.stderr)
        return False

    def defect(self, message: str) -> None:
        self.failed += 1
        print(f"DEFECT [{self.split}] {message}", file=sys.stderr)


def synthetic_molecule(atom_count: int, index: int) -> PreparedMolecule:
    """Build distinguishable fixtures using the production dataclass contract."""
    gen = torch.Generator().manual_seed(1000 + index)
    coords = torch.randn((atom_count, 3), generator=gen, dtype=torch.float32) + index * 0.01
    atom_types = torch.tensor([(i + index) % 5 for i in range(atom_count)], dtype=torch.long)
    charges = torch.tensor([(i + index) % 3 for i in range(atom_count)], dtype=torch.long)
    bonds = torch.zeros((atom_count, atom_count), dtype=torch.long)
    for i in range(atom_count - 1):
        bonds[i, i + 1] = bonds[i + 1, i] = 1 + (index % 3)
    return PreparedMolecule(
        coords=coords,
        atom_types=atom_types,
        charges=charges,
        bonds=bonds,
        atom_mask=torch.ones(atom_count, dtype=torch.bool),
        atom_count=atom_count,
        coordinate_transform=CoordinateTransform(
            center=torch.zeros(3, dtype=torch.float32),
            rotation_matrix=torch.eye(3, dtype=torch.float32),
        ),
    )


def prepare_real_split(split: str, data_dir: Path) -> list[PreparedMolecule]:
    raw_dataset = load_qm9_split(split, data_dir)
    # Prepared molecules are the sampler dataset, so this is the only full
    # representation retained. Preprocessing is CPU-only and does not mutate raw records.
    return [preprocess_molecule(raw_dataset[i], training=False) for i in range(len(raw_dataset))]


def bucket_index(atom_count: int, limits: tuple[int, ...]) -> int | None:
    return next((i for i, limit in enumerate(limits) if atom_count <= limit), None)


def check_sampler(verify: Verification, molecules: list[PreparedMolecule], batch_size: int,
                  shuffle: bool, drop_last: bool, seed: int, bucket_sizes: tuple[int, ...]) -> list[list[int]]:
    try:
        sampler = BucketBatchSampler(molecules, batch_size, bucket_sizes=bucket_sizes,
                                     shuffle=shuffle, drop_last=drop_last, seed=seed)
        batches = list(sampler)
    except Exception as exc:
        verify.defect(f"sampler construction/iteration raised {type(exc).__name__}: {exc}")
        return []

    verify.check(len(batches) == len(sampler), f"batch count {len(batches)} != len(sampler) {len(sampler)}")
    flat: list[int] = []
    for batch_no, batch in enumerate(batches):
        verify.check(isinstance(batch, list) and bool(batch), f"batch {batch_no}: expected non-empty list of indices")
        if isinstance(batch, list):
            verify.check(len(batch) <= batch_size, f"batch {batch_no}: size {len(batch)} exceeds batch_size={batch_size}")
            if drop_last:
                verify.check(len(batch) == batch_size,
                             f"batch {batch_no}: drop_last batch has incomplete size {len(batch)}")
        for index in batch:
            valid_int = isinstance(index, int) and not isinstance(index, bool)
            verify.check(valid_int, f"batch {batch_no}: index {index!r} is not an integer")
            if not valid_int:
                continue
            verify.check(0 <= index < len(molecules), f"batch {batch_no}: index {index} outside dataset")
            if 0 <= index < len(molecules):
                flat.append(index)
        if batch:
            bucket_ids = {bucket_index(molecules[i].atom_count, bucket_sizes) for i in batch
                          if isinstance(i, int) and 0 <= i < len(molecules)}
            verify.check(len(bucket_ids) == 1 and None not in bucket_ids,
                         f"batch {batch_no}: molecules do not share a valid bucket ({bucket_ids})")
    verify.check(len(flat) == len(set(flat)), "sampler yielded duplicate dataset indices")
    yielded = set(flat)
    if not drop_last:
        verify.check(yielded == set(range(len(molecules))),
                     f"coverage mismatch: missing {len(set(range(len(molecules))) - yielded)} indices")
    else:
        omitted = set(range(len(molecules))) - yielded
        # Each bucket's remainder is exactly what drop_last is allowed to omit.
        expected_omitted_counts: dict[int, int] = {}
        for b in range(len(bucket_sizes)):
            members = [i for i, m in enumerate(molecules) if bucket_index(m.atom_count, bucket_sizes) == b]
            expected_omitted_counts[b] = len(members) % batch_size
        actual_omitted_counts = {b: sum(bucket_index(molecules[i].atom_count, bucket_sizes) == b for i in omitted)
                                 for b in range(len(bucket_sizes))}
        verify.check(actual_omitted_counts == expected_omitted_counts,
                     f"drop_last omitted indices outside per-bucket remainders: got {actual_omitted_counts}, expected counts {expected_omitted_counts}")
    for idx, molecule in enumerate(molecules):
        b = bucket_index(molecule.atom_count, bucket_sizes)
        verify.check(b is not None, f"molecule {idx} atom_count={molecule.atom_count} exceeds bucket limits")
        if b is not None:
            verify.check(molecule.atom_count <= bucket_sizes[b],
                         f"molecule {idx}: bucket {bucket_sizes[b]} cannot contain atom_count={molecule.atom_count}")
    return batches


def validate_collated(verify: Verification, batch: Any, molecules: list[PreparedMolecule],
                      indices: list[int], batch_no: int) -> tuple[int, int] | None:
    prefix = f"batch {batch_no}"
    keys = set(EXPECTED)
    if not verify.check(isinstance(batch, dict) and set(batch) == keys,
                        f"{prefix}: expected tensor dictionary with exactly {sorted(keys)}"):
        return None
    selected = [molecules[i] for i in indices]
    b = len(selected)
    n = max((m.atom_count for m in selected), default=0)
    for key, (dtype, ndim) in EXPECTED.items():
        value = batch[key]
        if not verify.check(isinstance(value, torch.Tensor), f"{prefix}: {key} is not a Tensor"):
            return None
        verify.check(value.dtype == dtype, f"{prefix}: {key} dtype {value.dtype}, expected {dtype}")
        verify.check(value.ndim == ndim, f"{prefix}: {key} rank {value.ndim}, expected {ndim}")
        verify.check(value.device.type == "cpu", f"{prefix}: {key} is on {value.device}, expected CPU")
        if value.is_floating_point():
            verify.check(bool(torch.isfinite(value).all()), f"{prefix}: {key} contains non-finite values")
    expected_shapes = {
        "coords": (b, n, 3), "atom_types": (b, n), "charges": (b, n),
        "bonds": (b, n, n), "atom_mask": (b, n), "atom_counts": (b,), "pair_mask": (b, n, n),
    }
    for key, shape in expected_shapes.items():
        verify.check(tuple(batch[key].shape) == shape,
                     f"{prefix}: {key} shape {tuple(batch[key].shape)}, expected {shape}")
    verify.check(batch["atom_counts"].tolist() == [m.atom_count for m in selected],
                 f"{prefix}: atom_counts do not match selected molecule order")
    for row, molecule in enumerate(selected):
        count = molecule.atom_count
        for key in ("coords", "atom_types", "charges", "bonds"):
            expected = getattr(molecule, key)
            actual = batch[key][row, :count] if key != "bonds" else batch[key][row, :count, :count]
            verify.check(torch.equal(actual, expected), f"{prefix}, molecule row {row}: {key} real values changed")
        verify.check(bool(batch["atom_mask"][row, :count].all()), f"{prefix}, row {row}: real atom mask false")
        verify.check(not bool(batch["atom_mask"][row, count:].any()), f"{prefix}, row {row}: padded atom mask true")
        for key in ("coords", "atom_types", "charges"):
            padded = batch[key][row, count:]
            verify.check(not bool(padded.any()), f"{prefix}, row {row}: padded {key} values nonzero")
        if count < n:
            verify.check(not bool(batch["bonds"][row, count:, :].any()) and
                         not bool(batch["bonds"][row, :, count:].any()),
                         f"{prefix}, row {row}: padded bond values nonzero")
        expected_pairs = torch.ones((count, count), dtype=torch.bool)
        expected_pairs.fill_diagonal_(False)
        verify.check(torch.equal(batch["pair_mask"][row, :count, :count], expected_pairs),
                     f"{prefix}, row {row}: pair_mask real-pair semantics incorrect")
        if count < n:
            verify.check(not bool(batch["pair_mask"][row, count:, :].any()) and
                         not bool(batch["pair_mask"][row, :, count:].any()),
                         f"{prefix}, row {row}: pair_mask includes padding")
    verify.check(torch.equal(batch["pair_mask"], batch["pair_mask"].transpose(1, 2)),
                 f"{prefix}: pair_mask is not symmetric")
    verify.check(not bool(torch.diagonal(batch["pair_mask"], dim1=1, dim2=2).any()),
                 f"{prefix}: pair_mask diagonal is not entirely false")
    return b, n


def verify_dataloader(verify: Verification, molecules: list[PreparedMolecule], indices_batches: list[list[int]],
                      batch_size: int, shuffle: bool, drop_last: bool, seed: int,
                      bucket_sizes: tuple[int, ...]) -> tuple[int, list[int], list[int]]:
    sampler = BucketBatchSampler(molecules, batch_size, bucket_sizes=bucket_sizes,
                                 shuffle=shuffle, drop_last=drop_last, seed=seed)
    loader = DataLoader(molecules, batch_sampler=sampler, collate_fn=collate_molecules)
    sizes: list[int] = []
    padded: list[int] = []
    delivered = 0
    try:
        for batch_no, batch in enumerate(loader):
            # Reiterate this deterministic epoch's sampler sequence to map each loader batch.
            batch_indices = indices_batches[batch_no] if batch_no < len(indices_batches) else []
            verify.check(batch_no < len(indices_batches), f"batch {batch_no}: DataLoader yielded unexpected extra batch")
            if batch_no == 0:
                print(f"Example DataLoader batch (batch_index=0, sampler_indices={batch_indices}):")
                print(batch)
            shape = validate_collated(verify, batch, molecules, batch_indices, batch_no)
            if shape:
                size, dim = shape
                sizes.append(size)
                padded.append(dim)
                delivered += size
    except Exception as exc:
        verify.defect(f"DataLoader/collation raised {type(exc).__name__}: {exc}")
    verify.check(len(sizes) == len(indices_batches),
                 f"DataLoader yielded {len(sizes)} verified batches, sampler supplied {len(indices_batches)}")
    return delivered, sizes, padded


def verify_reproducibility(verify: Verification, molecules: list[PreparedMolecule], batch_size: int,
                           seed: int, bucket_sizes: tuple[int, ...]) -> None:
    def make(shuffle: bool = True) -> BucketBatchSampler:
        return BucketBatchSampler(molecules, batch_size, bucket_sizes=bucket_sizes,
                                  shuffle=shuffle, seed=seed)
    first, second = make(), make()
    seq0, seq0b = list(first), list(second)
    verify.check(seq0 == seq0b, "fresh seeded samplers differ at epoch 0")
    first.set_epoch(2)
    second.set_epoch(2)
    verify.check(list(first) == list(second), "equivalent samplers differ at epoch 2")
    # Only demand epoch variation when there is enough data for a meaningful shuffle.
    if len(molecules) >= 8 and len(seq0) > 1:
        changed = make()
        epoch_zero = list(changed)
        changed.set_epoch(1)
        verify.check(list(changed) != epoch_zero, "shuffle did not change sequence for this nontrivial epoch fixture")
    ordered_a = BucketBatchSampler(molecules, batch_size, bucket_sizes=bucket_sizes, shuffle=False, seed=seed)
    ordered_b = BucketBatchSampler(molecules, batch_size, bucket_sizes=bucket_sizes, shuffle=False, seed=seed + 1)
    stable = list(ordered_a)
    ordered_a.set_epoch(3)
    verify.check(stable == list(ordered_a) == list(ordered_b), "shuffle=False ordering depends on seed or epoch")
    generator_sampler = BucketBatchSampler(molecules, batch_size, bucket_sizes=bucket_sizes,
                                          generator=torch.Generator().manual_seed(seed))
    verify.check(len(list(generator_sampler)) == len(generator_sampler), "generator-based sampler iteration mismatch")


def edge_checks(verify: Verification, batch_size: int, seed: int, bucket_sizes: tuple[int, ...]) -> None:
    empty = BucketBatchSampler([], batch_size, bucket_sizes=bucket_sizes, seed=seed)
    verify.check(list(empty) == [] and len(empty) == 0, "empty dataset should yield zero batches")
    try:
        collate_molecules([])
        verify.check(False, "empty collator input did not raise ValueError")
    except ValueError:
        verify.check(True, "empty collator input raises ValueError")

    # Prove the value-comparison checks detect corruption even when shapes/dtypes
    # remain correct. Suppress this intentional failure's diagnostic.
    corruption_verifier = Verification("corruption-sentinel")
    fixture = [synthetic_molecule(2, 990), synthetic_molecule(3, 991)]
    corrupted = collate_molecules(fixture)
    corrupted["coords"][0, 0, 0] += 1
    with contextlib.redirect_stderr(io.StringIO()):
        validate_collated(corruption_verifier, corrupted, fixture, [0, 1], 0)
    verify.check(corruption_verifier.failed > 0,
                 "value-preservation checker failed to detect a corrupted tensor value")

    boundary_counts = sorted({1, *[x for limit in bucket_sizes for x in (limit, limit + 1) if x <= bucket_sizes[-1]]})
    # Explicitly include default boundary examples called out by the spec.
    if tuple(bucket_sizes) == tuple(DEFAULT_BUCKET_SIZES):
        boundary_counts = sorted(set(boundary_counts) | {7, 8, 9, 15, 16, 17, 23, 24, 25, 28, 29})
    for count in boundary_counts:
        b = bucket_index(count, bucket_sizes)
        verify.check(b is not None, f"boundary atom_count={count} was not assigned to a bucket")

    for bad_size in (0, -1):
        try:
            BucketBatchSampler([], bad_size, bucket_sizes=bucket_sizes)
            verify.check(False, f"invalid batch_size={bad_size} was accepted")
        except ValueError:
            verify.check(True, f"invalid batch_size={bad_size} rejected")

    # A valid empty bucket is covered by the default boundary fixture's buckets.
    small = [synthetic_molecule(2, 900), synthetic_molecule(3, 901)]
    small_sampler = BucketBatchSampler(small, batch_size + 1, bucket_sizes=bucket_sizes, shuffle=False)
    verify.check(list(small_sampler) == [[0, 1]], "dataset smaller than batch_size was not kept as one batch")
    dropped_sampler = BucketBatchSampler(small, 1, bucket_sizes=bucket_sizes, shuffle=False, drop_last=True)
    verify.check(len(list(dropped_sampler)) == 2, "drop_last edge check failed for full batches")

    over_limit = bucket_sizes[-1] + 1
    try:
        BucketBatchSampler([synthetic_molecule(over_limit, 999)], 2, bucket_sizes=bucket_sizes)
    except StopIteration as exc:
        verify.defect(f"atom_count={over_limit} above max bucket {bucket_sizes[-1]} raises opaque StopIteration; recommend validating atom_count and raising ValueError")
    except ValueError as exc:
        verify.check("atom_count" in str(exc).lower(), "over-limit ValueError does not identify atom_count")
    except Exception as exc:
        verify.defect(f"over-limit atom count raised unexpected {type(exc).__name__}: {exc}")
    else:
        verify.check(False, f"atom_count={over_limit} above maximum bucket was accepted")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("synthetic", "real"), default="synthetic",
                        help="synthetic fixtures (default) or an existing preprocessed QM9 source split")
    parser.add_argument("--split", choices=("train", "val", "test"), default="train",
                        help="real-data split (default: train)")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_QM9_DATA_DIR,
                        help=f"directory containing train.smol, val.smol, and test.smol (default: {DEFAULT_QM9_DATA_DIR})")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--shuffle", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--drop-last", action="store_true", help="discard incomplete batches per bucket")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.batch_size <= 0:
        print("FAIL [arguments] --batch-size must be positive", file=sys.stderr)
        return 2
    verify = Verification(args.split if args.mode == "real" else "synthetic")
    if args.mode == "synthetic":
        # Several values per bucket exercise varying padding, remainders, shuffle,
        # and the 8/16/24/29 boundary transitions.
        counts = [2, 3, 7, 8, 8, 9, 12, 15, 16, 16, 17, 20, 23, 24, 24, 25, 27, 28, 29, 29]
        molecules = [synthetic_molecule(count, i) for i, count in enumerate(counts)]
    else:
        try:
            molecules = prepare_real_split(args.split, args.data_dir)
        except Exception as exc:
            print(f"FAIL [{args.split}] could not load/preprocess split from {args.data_dir}: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1

    limits = tuple(DEFAULT_BUCKET_SIZES)
    edge_checks(verify, args.batch_size, args.seed, limits)
    batches = check_sampler(verify, molecules, args.batch_size, args.shuffle,
                            args.drop_last, args.seed, limits)
    verify_reproducibility(verify, molecules, args.batch_size, args.seed, limits)
    delivered, sizes, padded = verify_dataloader(verify, molecules, batches, args.batch_size,
                                                  args.shuffle, args.drop_last, args.seed, limits)
    dropped = len(molecules) - delivered
    size_range = f"{min(sizes)}-{max(sizes)}" if sizes else "none"
    padded_range = f"{min(padded)}-{max(padded)}" if padded else "none"
    print(f"QM9 batching verification ({verify.split})")
    print(f"Molecules: {len(molecules)}; batches: {len(batches)}; delivered: {delivered}; dropped: {dropped}")
    print(f"Observed batch size range: {size_range}; padded atom dimension range: {padded_range}")
    print(f"Checks passed: {verify.passed}; failed: {verify.failed}")
    return 1 if verify.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
