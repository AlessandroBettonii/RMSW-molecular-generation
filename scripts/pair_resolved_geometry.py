"""Element-pair-resolved geometry of the seed-sweep samples (re-scoring only: no training, no sampling).

For every saved ``*_evalseed<E>_samples.pt`` of the seed sweep this script compares, separately for each
unordered pair of element labels (C-H, C-C, ...), the generated distribution of interatomic distances with
the QM9 reference distribution, using the same two measures as the pooled geometry of the report:

* ``w1``: 1-Wasserstein distance (Å) on the raw distances (``scipy.stats.wasserstein_distance``);
* ``tv``: total variation between the 0.05 Å-bin histograms (support 0-12 Å, one overflow bin), exactly the
  binning of ``evaluation.point_cloud_metrics``.

The reference is rebuilt exactly as ``scripts/evaluate_joint.py`` builds it: the training-split atom-count prior,
``counts = prior.sample(num_samples, Generator(seed))`` followed by ``randperm(len(train))[:5000]`` from the
same generator.  Two gates guard that rebuild and stop the run if they fail (use ``--no-gates`` only to debug):

1. the replayed atom counts must equal ``counts`` saved in the samples file (this proves the random stream
   was replayed, hence that the reference molecules are the ones the pooled W1 used);
2. the per-pair distances of each arm, pooled again, must reproduce the pooled ``pair_distance.wasserstein_1``
   of the eval report (``generated.<variant>.geometry_vs_reference``) to ``--tolerance`` (default 1e-5 Å); this
   proves that no pair is lost or mislabelled and that the reference is the one the pooled value used.

Aggregation follows ``scripts/aggregate_seeds.py``: a metric is averaged over the eval seeds of a training
seed (one number per arm and training seed); the Fisher-Rao minus Gumbel-Softmax difference is formed per
training seed and summarised with the sample SD, the two-sided 95 % Student-t interval of the mean, and the
number of training seeds with a positive difference.  The intervals are descriptive, not hypothesis tests, and
no correction for the number of element pairs is applied.

Arms: ``gumbel`` (samples key ``gumbel``) and ``fisher_rao`` (samples key ``mixture_logs``, the primary
Fisher-Rao inference field).  The supplementary variants in the same files (Gumbel ``uniform``, Fisher-Rao
``eq28``) are not scored.

Usage (cluster, project root; CPU only, a few minutes)::

    python scripts/pair_resolved_geometry.py \
        --phase5-dir outputs/phase5 --fisher-dir outputs/fisher \
        --output-json outputs/seed_sweep/pair_resolved.json --output-md outputs/seed_sweep/pair_resolved.md

or ``sbatch jobs/pair_resolved_geometry.slurm``.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import itertools
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np
import torch
from scipy.stats import wasserstein_distance

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
for module_path in (SRC, SRC / "data", SRC / "data" / "batching"):
    sys.path.insert(0, str(module_path))

from evaluation.categorical_metrics import ATOM_SYMBOLS  # noqa: E402
from evaluation.point_cloud_metrics import GeometryCheckConfig, _pair_distances, finite_molecule_mask  # noqa: E402
from flows.atom_count_prior import EmpiricalCountPrior  # noqa: E402
from qm9_data_loader import DEFAULT_QM9_DATA_DIR, load_qm9_split  # noqa: E402
from qm9_preprocessing import encode_atoms  # noqa: E402

BASE = "full_L9H256_B32_S93750"
NAME_RE = re.compile(r"^(?P<name>.+)_seed(?P<train>\d+)_evalseed(?P<eval>\d+)_samples\.pt$")
ARMS = ("gumbel", "fisher_rao")
ARM_LABEL = {"gumbel": "Gumbel-Softmax", "fisher_rao": "Fisher-Rao"}
# arm -> key of the variant inside the samples file and inside the eval report's ``generated`` block
VARIANT = {"gumbel": "gumbel", "fisher_rao": "mixture_logs"}
METRICS = ("w1", "tv")
# Fixed before any result was seen: the nine most frequent element pairs of QM9 (Appendix B1, close-contact table).
PRIMARY_PAIRS = ("C-H", "C-C", "H-H", "C-O", "C-N", "H-N", "H-O", "N-N", "N-O")
# Two-sided 95 % Student-t critical values, df = 1..30 (as in aggregate_seeds.py).
T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145,
        2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048,
        2.045, 2.042]

NUM_CLASSES = len(ATOM_SYMBOLS)
# Display order of the element symbols in a pair label, the one of the report's close-contact table (C-H, H-N, N-O).
LABEL_RANK = {"C": 0, "H": 1, "N": 2, "O": 3, "F": 4}
PAIR_LABELS = {(a, b): "-".join(sorted((ATOM_SYMBOLS[a], ATOM_SYMBOLS[b]), key=LABEL_RANK.__getitem__))
               for a, b in itertools.combinations_with_replacement(range(NUM_CLASSES), 2)}


# --------------------------------------------
# Per-pair distance distributions
# --------------------------------------------

def distances_by_pair(coords: torch.Tensor, types: torch.Tensor, mask: torch.Tensor) -> dict[str, np.ndarray]:
    """Distances over unordered real pairs ``i < j`` of the finite molecules, split by element-label pair.

    The same distances as ``point_cloud_metrics.pair_distance_values`` (each pair once), after the same
    finite-molecule filter as ``point_cloud_statistics``; pairs are keyed ``"C-H"`` with the symbols in the order
    C, H, N, O, F (``PAIR_LABELS``), whatever the order of the two atoms.
    """
    coords, types, mask = coords.detach().cpu(), types.detach().cpu(), mask.detach().cpu()
    finite = finite_molecule_mask(coords, mask)
    coords, types, mask = coords[finite], types[finite], mask[finite]
    distances, pair_mask = _pair_distances(coords, mask)
    upper = torch.triu(torch.ones_like(pair_mask[0]), diagonal=1)[None]
    selected = pair_mask & upper
    low = torch.minimum(types[:, :, None], types[:, None, :])
    high = torch.maximum(types[:, :, None], types[:, None, :])
    code = (low * NUM_CLASSES + high)[selected]
    values = distances[selected].numpy()
    code = code.numpy()
    out = {}
    for (a, b), label in PAIR_LABELS.items():
        out[label] = values[code == a * NUM_CLASSES + b]
    return out


def histogram(values: np.ndarray, config: GeometryCheckConfig) -> np.ndarray:
    """Counts on the pooled-geometry bins (0..max in ``bin_width`` steps) plus one overflow bin."""
    edges = np.arange(0.0, config.histogram_max_distance + config.histogram_bin_width / 2, config.histogram_bin_width)
    counts, _ = np.histogram(values, bins=edges)
    return np.append(counts.astype(np.float64), float((values >= edges[-1]).sum()))


def compare(generated: np.ndarray, reference: np.ndarray, config: GeometryCheckConfig) -> dict[str, Any]:
    entry = {"n_generated": int(generated.size), "n_reference": int(reference.size)}
    if generated.size == 0 or reference.size == 0:
        return {**entry, "w1": None, "tv": None, "mean_difference": None}
    g, r = histogram(generated, config), histogram(reference, config)
    return {**entry,
            "w1": float(wasserstein_distance(generated, reference)),
            "tv": float(0.5 * np.abs(g / g.sum() - r / r.sum()).sum()),
            "mean_difference": float(generated.mean() - reference.mean())}


# --------------------------------------------
# Reference, rebuilt as scripts/evaluate_joint.py builds it
# --------------------------------------------

class ReferenceBuilder:
    """Lazily loads the training split once and rebuilds the QM9 reference of each eval seed."""

    def __init__(self, data_dir: Path, reference_molecules: int):
        print(f"Loading the QM9 training split from {data_dir} ...", flush=True)
        self.train = load_qm9_split("train", data_dir)
        classes = [encode_atoms(self.train[i].atomic_numbers) for i in range(len(self.train))]
        self.prior = EmpiricalCountPrior.from_counts([c.numel() for c in classes], source="train")
        self.classes = classes
        self.reference_molecules = reference_molecules
        self.cache: dict[tuple[int, int], tuple[torch.Tensor, dict[str, np.ndarray]]] = {}

    def build(self, seed: int, num_samples: int) -> tuple[torch.Tensor, dict[str, np.ndarray]]:
        """(replayed atom counts, reference distances by pair) for one eval seed."""
        key = (seed, num_samples)
        if key not in self.cache:
            rng = torch.Generator().manual_seed(seed)
            counts = self.prior.sample(num_samples, generator=rng)
            indices = torch.randperm(len(self.train), generator=rng)[: self.reference_molecules].tolist()
            clouds, types = [], []
            for index in indices:
                coords = self.train[index].coords.to(torch.float64)
                clouds.append(coords - coords.mean(dim=0, keepdim=True))
                types.append(self.classes[index])
            width = max(cloud.shape[0] for cloud in clouds)
            coords = torch.zeros((len(clouds), width, 3), dtype=torch.float64)
            labels = torch.zeros((len(clouds), width), dtype=torch.long)
            mask = torch.zeros((len(clouds), width), dtype=torch.bool)
            for row, (cloud, cls) in enumerate(zip(clouds, types)):
                coords[row, : cloud.shape[0]] = cloud
                labels[row, : cloud.shape[0]] = cls
                mask[row, : cloud.shape[0]] = True
            self.cache[key] = (counts, distances_by_pair(coords, labels, mask))
        return self.cache[key]


# --------------------------------------------
# Scoring of one samples file
# --------------------------------------------

def score_file(path: Path, report_path: Path, arms: dict[str, str], builder: ReferenceBuilder,
               config: GeometryCheckConfig, gates: bool, tolerance: float) -> dict[str, dict[str, dict]]:
    """``{arm: {pair label: {w1, tv, ...}}}`` for the arms of one samples file, plus a ``"__pooled__"`` row."""
    samples = torch.load(path, map_location="cpu", weights_only=False)
    report = json.loads(report_path.read_text())
    seed = int(samples["seed"])
    num_samples = int(samples["counts"].numel())
    if report.get("seed") != seed:
        raise SystemExit(f"{path.name}: samples seed {seed} != eval report seed {report.get('seed')}")
    if report.get("reference_molecules", builder.reference_molecules) != builder.reference_molecules:
        raise SystemExit(f"{path.name}: eval report used {report['reference_molecules']} reference molecules, "
                         f"not {builder.reference_molecules}; pass --reference-molecules")
    if report.get("train_subset") is not None:
        raise SystemExit(f"{path.name}: the eval used --train-subset; this script rebuilds the full-split reference")
    counts, reference = builder.build(seed, num_samples)
    if gates and not torch.equal(counts.to(samples["counts"].dtype), samples["counts"]):
        raise SystemExit(f"GATE 1 FAILED for {path.name}: replayed atom counts differ from the saved ones, so the "
                         "reference molecules are not those of the eval (data version or code changed?)")
    pooled_reference = np.concatenate([reference[label] for label in PAIR_LABELS.values()])

    result: dict[str, dict[str, dict]] = {}
    for arm, key in arms.items():
        if key not in samples["samples"]:
            print(f"  WARNING {path.name}: no '{key}' variant; arm {arm} skipped", flush=True)
            continue
        block = samples["samples"][key]
        generated = distances_by_pair(block["coords"], block["types"], block["mask"])
        rows = {label: compare(generated[label], reference[label], config) for label in PAIR_LABELS.values()}
        pooled = np.concatenate([generated[label] for label in PAIR_LABELS.values()])
        rows["__pooled__"] = compare(pooled, pooled_reference, config)
        if gates:
            expected = report["generated"][key]["geometry_vs_reference"]["pair_distance"]["wasserstein_1"]
            if expected is None or abs(rows["__pooled__"]["w1"] - expected) > tolerance:
                raise SystemExit(f"GATE 2 FAILED for {path.name} [{key}]: pooled pair-distance W1 "
                                 f"{rows['__pooled__']['w1']} recomputed from the per-pair distances, "
                                 f"{expected} in the eval report")
        result[arm] = rows
    return result


def find_files(phase5_dir: Path, fisher_dir: Path, base: str) -> list[tuple[Path, Path, int, int, dict[str, str]]]:
    files = []
    for directory, prefix, arms in ((phase5_dir, base, {"gumbel": VARIANT["gumbel"]}),
                                    (fisher_dir, f"fisher_{base}", {a: VARIANT[a] for a in ARMS[1:]})):
        for path in sorted(directory.glob("*_samples.pt")):
            match = NAME_RE.match(path.name)
            if match and match["name"] == prefix:
                report = path.with_name(path.name.replace("_samples.pt", "_eval.json"))
                if not report.exists():
                    raise SystemExit(f"{path.name}: matching eval report {report.name} is missing")
                files.append((path, report, int(match["train"]), int(match["eval"]), arms))
    return files


# --------------------------------------------
# Aggregation (as aggregate_seeds.py)
# --------------------------------------------

def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def sample_sd(values: list[float]) -> float:
    if len(values) < 2:
        return math.nan
    m = mean(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / (len(values) - 1))


def summarize(values: list[float]) -> dict[str, Any]:
    n = len(values)
    if n == 0:
        return {"n": 0}
    sd, m = sample_sd(values), mean(values)
    half = (T975[n - 2] if n - 1 <= len(T975) else 1.96) * sd / math.sqrt(n) if n >= 2 else math.nan
    return {"n": n, "mean": m, "sd": sd, "ci95": [m - half, m + half], "values": values}


Cells = dict  # arm -> train seed -> eval seed -> pair -> row


def per_train_means(cells: Cells, arm: str, pair: str, metric: str, train: int, evals: set[int]) -> float | None:
    values = [row[metric] for e, rows in cells[arm].get(train, {}).items()
              if e in evals and (row := rows.get(pair)) is not None and row.get(metric) is not None]
    return mean(values) if len(values) == len(evals) and values else None


def aggregate(cells: Cells) -> dict[str, Any]:
    labels = ["__pooled__"] + list(PAIR_LABELS.values())
    result: dict[str, Any] = {"arms": {}, "paired": {}}
    for arm in ARMS:
        result["arms"][arm] = {}
        for pair in labels:
            for metric in METRICS:
                by_train = {}
                for train, by_eval in cells[arm].items():
                    value = per_train_means(cells, arm, pair, metric, train, set(by_eval))
                    if value is not None:
                        by_train[train] = value
                if by_train:
                    entry = summarize([by_train[t] for t in sorted(by_train)])
                    entry["train_seeds"] = sorted(by_train)
                    counts = [rows[pair]["n_generated"] for by_eval in cells[arm].values() for rows in by_eval.values()
                              if pair in rows]
                    entry["mean_n_generated"] = mean(counts)
                    result["arms"][arm].setdefault(pair, {})[metric] = entry
    for arm in ARMS[1:]:
        result["paired"][arm] = {}
        for pair in labels:
            for metric in METRICS:
                diffs, seeds = [], []
                for train in sorted(set(cells[arm]) & set(cells["gumbel"])):
                    common = set(cells[arm][train]) & set(cells["gumbel"][train])
                    f = per_train_means(cells, arm, pair, metric, train, common)
                    g = per_train_means(cells, "gumbel", pair, metric, train, common)
                    if f is not None and g is not None:
                        diffs.append(f - g)
                        seeds.append(train)
                if diffs:
                    entry = summarize(diffs)
                    entry["train_seeds"] = seeds
                    entry["n_positive"] = sum(d > 0 for d in diffs)
                    result["paired"][arm].setdefault(pair, {})[metric] = entry
    return result


def fmt(entry: dict | None, spec: str = ".4f") -> str:
    return "n/a" if not entry or "mean" not in entry else f"{entry['mean']:{spec}}"


def fmt_diff(entry: dict | None) -> str:
    if not entry or "mean" not in entry:
        return "n/a"
    low, high = entry["ci95"]
    return f"{entry['mean']:+.4f} [{low:+.4f}, {high:+.4f}] ({entry['n_positive']}/{entry['n']})"


def render(agg: dict, files: int, warnings: list[str]) -> str:
    lines = ["# Element-pair-resolved geometry of the seed sweep", "",
             f"{files} samples files re-scored. Distances in Å; smaller is closer to the QM9 reference. A metric is "
             "the mean over the eval seeds of a training seed; arm columns are the mean over training seeds; the "
             "paired difference is Fisher-Rao minus Gumbel-Softmax per training seed, mean [95 % Student-t interval "
             "of the mean] (training seeds with a positive difference / training seeds). Fisher-Rao is scored under "
             "its primary inference field only. Intervals are descriptive, "
             "not tests, and are not corrected for the number of element pairs.", ""]
    if warnings:
        lines += ["Warnings:", ""] + [f"- {w}" for w in warnings] + [""]
    for metric, title in (("w1", "1-Wasserstein distance (Å)"), ("tv", "Total variation (0.05 Å bins)")):
        for heading, pairs in (("Pre-specified pairs (the nine most frequent in QM9)", PRIMARY_PAIRS),
                               ("Other pairs (reported for completeness; sparse pairs are noisy)",
                                [p for p in PAIR_LABELS.values() if p not in PRIMARY_PAIRS]),
                               ("Pooled over all element pairs (check against the pooled geometry of the report)",
                                ["__pooled__"])):
            lines += [f"## {title}: {heading}", "",
                      "| Pair | mean n (generated) | Gumbel-Softmax | Fisher-Rao | Fisher-Rao − Gumbel-Softmax "
                      "(95 % interval) (seeds > 0) |", "| --- | --- | --- | --- | --- |"]
            for pair in pairs:
                get = lambda arm: agg["arms"][arm].get(pair, {}).get(metric)  # noqa: E731
                diff = lambda arm: agg["paired"][arm].get(pair, {}).get(metric)  # noqa: E731
                n = get("gumbel")["mean_n_generated"] if get("gumbel") else math.nan
                name = "pooled" if pair == "__pooled__" else pair
                lines.append(f"| {name} | {n:.0f} | {fmt(get('gumbel'))} | {fmt(get('fisher_rao'))} | "
                             f"{fmt_diff(diff('fisher_rao'))} |")
            lines.append("")
    return "\n".join(lines)


def jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phase5-dir", type=Path, default=PROJECT_ROOT / "outputs" / "phase5")
    parser.add_argument("--fisher-dir", type=Path, default=PROJECT_ROOT / "outputs" / "fisher")
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_QM9_DATA_DIR)
    parser.add_argument("--reference-molecules", type=int, default=5000)
    parser.add_argument("--tolerance", type=float, default=1e-5, help="gate 2: |W1 recomputed - W1 in eval report| (Å)")
    parser.add_argument("--no-gates", action="store_true", help="skip the two consistency gates (debugging only)")
    parser.add_argument("--output-json", type=Path, default=PROJECT_ROOT / "outputs" / "seed_sweep" / "pair_resolved.json")
    parser.add_argument("--output-md", type=Path, default=PROJECT_ROOT / "outputs" / "seed_sweep" / "pair_resolved.md")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    files = find_files(args.phase5_dir, args.fisher_dir, args.base)
    if not files:
        raise SystemExit(f"no *_samples.pt of base '{args.base}' in {args.phase5_dir} / {args.fisher_dir}")
    print(f"Found {len(files)} samples files (18 expected for 3 training seeds x 3 eval seeds x 2 arms).", flush=True)
    warnings = [] if len(files) == 18 else [f"found {len(files)} samples files, 18 expected"]
    config = GeometryCheckConfig()
    builder = ReferenceBuilder(args.data_dir, args.reference_molecules)
    cells: Cells = {arm: defaultdict(dict) for arm in ARMS}
    for path, report, train, evaluation, arms in files:
        print(f"Scoring {path.name} (training seed {train}, eval seed {evaluation}) ...", flush=True)
        for arm, rows in score_file(path, report, arms, builder, config, not args.no_gates, args.tolerance).items():
            cells[arm][train][evaluation] = rows
    agg = aggregate(cells)
    markdown = render(agg, len(files), warnings)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text(markdown)
    payload = {"gates_enabled": not args.no_gates, "reference_molecules": args.reference_molecules,
               "primary_pairs": list(PRIMARY_PAIRS), "warnings": warnings, "aggregate": agg,
               "cells": {arm: {str(t): {str(e): rows for e, rows in by_eval.items()} for t, by_eval in by_train.items()}
                         for arm, by_train in cells.items()}}
    args.output_json.write_text(json.dumps(jsonable(payload), indent=2, allow_nan=False))
    print(markdown)
    print(f"Wrote {args.output_md} and {args.output_json}", file=sys.stderr)


if __name__ == "__main__":
    main()
