"""Aggregate the seed sweep: Gumbel-Softmax (Phase 5) against Fisher-Flow over training and eval seeds.

Reads the eval reports written by ``jobs/joint_eval.slurm`` and ``jobs/fisher_eval.slurm`` under the
names produced by ``jobs/submit_seed_sweep.sh``::

    outputs/phase5/full_L9H256_B32_S93750_seed<T>_evalseed<E>_eval.json            (arm: gumbel)
    outputs/fisher/fisher_full_L9H256_B32_S93750_seed<T>_evalseed<E>_eval.json     (arms: mixture_logs, eq28)

``T`` is the training seed (one trained checkpoint), ``E`` the eval seed (one 2,000-molecule draw from
that checkpoint).  If ``jobs/molecule_eval.slurm`` has scored the same draw with RDKit, its
``outputs/phase6/<same name>_molecules.json`` is joined to the cell and fills the chemical-validity
group (validity, uniqueness, novelty, ... with the QM9 training split as the reference column).
The arms are:

* ``gumbel``              -- the Phase 5 checkpoint of seed ``T``, sampled with the ``gumbel`` start;
* ``fisher_mixture_logs`` -- the Fisher checkpoint of seed ``T`` under the primary inference field;
* ``fisher_eq28``         -- the same Fisher checkpoint under the paper's Eq. 28.

Statistics, and why they are built this way
-------------------------------------------
Training seeds are the unit of replication.  Eval seeds only re-draw molecules from one trained
checkpoint, so they measure sampling noise and say nothing about training noise.  Therefore:

1. Within each training seed, a metric is averaged over its eval seeds -> one number per (arm, T).
2. Across training seeds this gives ``mean``, ``sd`` (sample sd, ddof = 1), the range, and a two-sided
   95 % Student-t interval on the mean (``t * sd / sqrt(n)``).  With 3 training seeds ``t = 4.30``, so
   the interval is wide; read the per-seed table next to it.
3. The Fisher-minus-Gumbel difference is formed per training seed (same seed = same initial
   parameters, batches and coordinate noise; same eval seeds = same atom counts and prior noise) and
   then summarised the same way, with ``k/n`` = the number of training seeds with a positive
   difference.  This is the paired comparison; it is far tighter than comparing two marginal
   intervals.
4. ``sampling sd`` is the pooled sd across eval seeds within a training seed (square root of the mean
   variance over training seeds).  Compare it with the between-training-seed sd to see whether a gap
   is training noise or sampling noise.

The decision-rule table counts, per arm, in how many (T, E) cells each pre-registered threshold of
``md/FISHER_RESULTS.md`` §3 is met.  Those thresholds were fixed from Phase 5 seed 0 and are point
checks per draw, not the paired molecule-level bootstrap of the rule.

Example::

    python scripts/aggregate_seeds.py
    python scripts/aggregate_seeds.py --legacy-as-seed0   # use the pre-sweep reports as T=0, E=0 if missing
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Callable

PROJECT_ROOT = Path(__file__).resolve().parents[1]

NAME_RE = re.compile(r"^(?P<name>.+)_seed(?P<train>\d+)_evalseed(?P<eval>\d+)_eval\.json$")

ARMS = ("gumbel", "fisher_mixture_logs", "fisher_eq28")
ARM_LABEL = {"gumbel": "Gumbel", "fisher_mixture_logs": "Fisher `mixture_logs`", "fisher_eq28": "Fisher `eq28`"}
FISHER_FIELD = {"fisher_mixture_logs": "mixture_logs", "fisher_eq28": "eq28"}

# Two-sided 95 % Student-t critical values, df = 1..30; 1.96 beyond.
T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145,
        2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048,
        2.045, 2.042]


# --------------------------------------------
# Metric extraction
# --------------------------------------------

def dig(obj: Any, *path: Any) -> Any:
    """``obj[p0][p1]...`` or ``None`` if any step is missing."""
    for key in path:
        try:
            obj = obj[key]
        except (KeyError, IndexError, TypeError):
            return None
    return obj


def _ratio(numerator: Any, denominator: Any) -> float | None:
    if numerator is None or not denominator:
        return None
    return numerator / denominator


# Each extractor takes (report, block) and returns a float or None.  ``block`` is one entry of
# ``report["generated"]`` for a sampled arm, or ``report["reference"]`` for the QM9 column; both
# have ``chemistry`` and ``phase5`` with the same layout.  Keys absent from the reference (diversity,
# geometry-vs-reference, ...) give ``None`` and an empty QM9 cell.
Extractor = Callable[[dict, dict], "float | None"]


def _path(*path: Any) -> Extractor:
    return lambda report, block: dig(block, *path)


RDKIT_GROUP = "rdkit"  # the one group read from the Phase 6 molecules report


METRICS: list[tuple[str, str, list[tuple[str, str, Extractor, str]]]] = [
    # (group id, group title, [(key, label, extractor, format)])
    ("stability", "Stability and valence", [
        ("mol_stab", "molecule stability, `neutral`", _path("chemistry", "molecule_stability"), ".4f"),
        ("atom_stab", "atom stability, `neutral`", _path("chemistry", "atom_stability"), ".4f"),
        ("mol_stab_ca", "molecule stability, `charge_aware`",
         _path("phase5", "stability", "charge_aware", "molecule_stability"), ".4f"),
        ("atom_stab_ca", "atom stability, `charge_aware`",
         _path("phase5", "stability", "charge_aware", "atom_stability"), ".4f"),
        ("mol_stab_pm", "molecule stability, `permissive`",
         _path("phase5", "stability", "permissive", "molecule_stability"), ".4f"),
        ("atom_stab_pm", "atom stability, `permissive`",
         _path("phase5", "stability", "permissive", "atom_stability"), ".4f"),
        ("connected", "connected (EDM bond graph)", _path("chemistry", "connected_rate"), ".4f"),
        ("single_frag", "single fragment at 1.6 Å", _path("chemistry", "geometric_connectivity", "1.6"), ".4f"),
        ("h_parity", "H + N + F parity even", _path("chemistry", "hydrogen_parity_rate"), ".4f"),
        ("over_valent", "over-valent atoms", _path("chemistry", "over_valent_atom_fraction"), ".4f"),
        ("under_valent", "under-valent atoms", _path("chemistry", "under_valent_atom_fraction"), ".4f"),
        ("hh_bond", "H–H bonds", _path("chemistry", "hh_bond_rate"), ".4f"),
        ("mol_valence_ok", "molecule valence OK from predicted bonds",
         _path("phase5", "bond_valence_consistency", "neutral", "molecule_valence_ok"), ".4f"),
        ("atom_valence_ok", "atom valence OK from predicted bonds",
         _path("phase5", "bond_valence_consistency", "neutral", "atom_valence_ok"), ".4f"),
    ]),
    ("bonds", "Bonds", [
        ("single", "bonded-only SINGLE", _path("phase5", "bonds", "frequencies_bonded_only", "SINGLE"), ".4f"),
        ("double", "bonded-only DOUBLE", _path("phase5", "bonds", "frequencies_bonded_only", "DOUBLE"), ".4f"),
        ("triple", "bonded-only TRIPLE", _path("phase5", "bonds", "frequencies_bonded_only", "TRIPLE"), ".4f"),
        ("aromatic", "bonded-only AROMATIC",
         _path("phase5", "bonds", "frequencies_bonded_only", "AROMATIC"), ".4f"),
        ("bonds_per_mol", "bonded pairs / molecule", _path("phase5", "bonds", "bonded_pairs_per_molecule"), ".2f"),
        ("mol_aromatic", "molecules with an aromatic bond",
         _path("phase5", "bonds", "molecules_with_aromatic_bond"), ".4f"),
        ("mol_triple", "molecules with a triple bond",
         _path("phase5", "bonds", "molecules_with_triple_bond"), ".4f"),
        ("bond_tv", "TV of the all-pairs bond mix to QM9",
         _path("phase5", "bonds", "tv_to_reference_all_pairs"), ".4f"),
        ("graph_identical", "bond graph identical to the geometry's",
         _path("phase5", "bond_geometry_agreement", "molecules_with_identical_graph"), ".4f"),
        ("edge_precision", "edge precision", _path("phase5", "bond_geometry_agreement", "edge_precision"), ".4f"),
        ("edge_recall", "edge recall", _path("phase5", "bond_geometry_agreement", "edge_recall"), ".4f"),
        ("order_agreement", "bond-order agreement",
         _path("phase5", "bond_geometry_agreement", "order_agreement"), ".4f"),
    ]),
    ("charges", "Charges", [
        ("n_plus", "N⁺ per molecule",
         lambda r, b: _ratio(dig(b, "phase5", "charges", "by_element", "N+"), dig(b, "chemistry", "molecules")), ".4f"),
        ("mol_charged", "molecules with a charged atom",
         _path("phase5", "charges", "molecules_with_a_charged_atom"), ".4f"),
        ("net_neutral", "net-neutral molecules", _path("phase5", "charges", "net_charge_zero_rate"), ".4f"),
        ("charge_tv", "TV of the charge mix to QM9", _path("phase5", "charges", "tv_to_reference"), ".4f"),
    ]),
    ("composition", "Composition, diversity and geometry", [
        ("distinct_comp", "distinct compositions / 2,000", _path("diversity", "distinct_compositions"), ".1f"),
        ("modal_share", "within-count modal share", _path("diversity", "within_count_modal_share"), ".4f"),
        ("atom_tv", "atom-type TV to train", _path("atom_type_tv_to_train"), ".4f"),
        ("pair_w1", "pair-distance W1 to QM9",
         _path("geometry_vs_reference", "pair_distance", "wasserstein_1"), ".4f"),
        ("nn_tv", "nearest-neighbour TV",
         _path("geometry_vs_reference", "nearest_neighbour_distance", "total_variation"), ".4f"),
        ("rg_diff", "radius of gyration, mean difference (Å)",
         _path("geometry_vs_reference", "radius_of_gyration", "mean_difference"), ".4f"),
    ]),
    ("training", "Checkpoint (fixed validation draws; the same for both Fisher fields)", [
        ("val_coord", "validation coordinate MSE", lambda r, b: dig(r, "validation_losses", "overall", "coord"), ".4f"),
        ("val_atom_acc", "validation atom accuracy",
         lambda r, b: dig(r, "validation_losses", "overall", "atom_accuracy"), ".4f"),
    ]),
    # Read from the Phase 6 molecules report, not the eval report: ``block`` is one entry of its
    # ``generated`` (or its ``reference``, the QM9 training split).  A rate whose denominator is
    # zero is the string "n/a" there and is dropped by ``extract``, so it shows as an empty cell.
    (RDKIT_GROUP, "Chemical validity (RDKit, Phase 6)", [
        ("valid", "valid (sanitizes) / attempted", _path("rates", "validity", "value"), ".4f"),
        ("valid_connected", "valid and connected / attempted", _path("rates", "valid_and_connected", "value"), ".4f"),
        ("valid_closed_shell", "valid, no radical electrons / attempted",
         _path("rates", "valid_closed_shell", "value"), ".4f"),
        ("valid_strict", "valid, connected and closed-shell / attempted",
         _path("rates", "valid_connected_closed_shell", "value"), ".4f"),
        ("uniqueness", "unique / valid", _path("rates", "uniqueness", "value"), ".4f"),
        ("valid_unique", "valid and unique / attempted", _path("rates", "valid_and_unique", "value"), ".4f"),
        ("novelty", "novel / valid (sample instances)", _path("rates", "novelty", "value"), ".4f"),
        ("valid_unique_novel", "valid, unique and novel / attempted",
         _path("rates", "valid_unique_novel", "value"), ".4f"),
        ("net_neutral_share", "net-neutral samples / attempted", _path("rates", "net_neutral_share", "value"), ".4f"),
        ("valid_net_neutral", "valid among net-neutral samples",
         _path("rates", "validity_net_neutral", "value"), ".4f"),
        ("kekulize_share", "kekulization errors / sanitization failures",
         _path("failures", "kekulization_share", "value"), ".4f"),
        ("valence_share", "valence errors / sanitization failures", _path("failures", "valence_share", "value"), ".4f"),
        ("mw_w1", "molecular weight W1 to train (Da, valid only)",
         _path("descriptors", "molecular_weight", "wasserstein_1_to_reference"), ".2f"),
        ("logp_w1", "logP W1 to train (valid only)", _path("descriptors", "logp", "wasserstein_1_to_reference"), ".3f"),
    ]),
]

METRIC_FORMAT = {key: fmt for _, _, items in METRICS for key, _, _, fmt in items}
METRIC_LABEL = {key: label for _, _, items in METRICS for key, label, _, _ in items}
HEADLINE = ["mol_stab", "atom_stab", "double", "triple", "mol_triple", "n_plus", "val_coord", "valid",
            "valid_strict"]

# The pre-registered thresholds (FISHER_RESULTS.md §3), fixed from Phase 5 seed 0:
# (key, description, predicate).
RULE_A = [
    ("double", "bonded-only DOUBLE >= 0.022", lambda x: x >= 0.022),
    ("triple", "bonded-only TRIPLE >= 0.010", lambda x: x >= 0.010),
    ("mol_triple", "molecules with a triple bond >= 0.165", lambda x: x >= 0.165),
    ("n_plus", "N+ per molecule <= 0.234", lambda x: x <= 0.234),
]
RULE_B = [
    ("atom_tv", "atom-type TV <= 0.025", lambda x: x <= 0.025),
    ("mol_stab", "molecule stability >= 0.3715", lambda x: x >= 0.3715),
    ("atom_stab", "atom stability >= 0.900", lambda x: x >= 0.900),
    ("val_coord", "validation coordinate MSE <= 0.6788", lambda x: x <= 0.6788),
    ("modal_share", "within-count modal share in [0.20, 0.40]", lambda x: 0.20 <= x <= 0.40),
    ("mol_aromatic", "|molecules with aromatic - 0.161| <= 0.060", lambda x: abs(x - 0.161) <= 0.060),
    ("rg_diff", "radius of gyration difference >= -0.079 Å", lambda x: x >= -0.079),
]


def extract(report: dict, block: dict, *, reference: bool = False, source: str = "eval") -> dict[str, float]:
    """All metrics of one block; ``reference=True`` drops the checkpoint-level group (no QM9 value).

    ``source="eval"`` reads every group but the RDKit one from an eval report;
    ``source="molecules"`` reads only the RDKit group from a Phase 6 molecules report.
    """
    out = {}
    for group, _, items in METRICS:
        if reference and group == "training":
            continue
        if (group == RDKIT_GROUP) != (source == "molecules"):
            continue
        for key, _, fn, _ in items:
            try:
                value = fn(report, block)
            except (KeyError, TypeError, ZeroDivisionError):
                value = None
            if value is not None and isinstance(value, (int, float)) and math.isfinite(value):
                out[key] = float(value)
    return out


# --------------------------------------------
# Statistics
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
    sd = sample_sd(values)
    m = mean(values)
    if n >= 2:
        t = T975[n - 2] if n - 1 <= len(T975) else 1.96
        half = t * sd / math.sqrt(n)
        ci = [m - half, m + half]
    else:
        ci = [math.nan, math.nan]
    return {"n": n, "mean": m, "sd": sd, "min": min(values), "max": max(values), "ci95": ci, "values": values}


def jsonable(obj: Any) -> Any:
    """Recursively replace NaN / inf by ``None`` so the output is strict JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [jsonable(v) for v in obj]
    return obj


def pooled_sd(groups: list[list[float]]) -> float:
    """Square root of the mean within-group variance, over groups with at least two values."""
    variances = [sample_sd(g) ** 2 for g in groups if len(g) >= 2]
    return math.sqrt(mean(variances)) if variances else math.nan


# --------------------------------------------
# Loading
# --------------------------------------------

Cells = dict  # arm -> train seed -> eval seed -> {metric: value}


def load(phase5_dir: Path, fisher_dir: Path, base: str, legacy_as_seed0: bool, phase6_dir: Path | None = None
         ) -> tuple[Cells, dict, list[str], dict]:
    """Read the eval reports, and for each the Phase 6 molecules report of the same draw if it exists.

    The molecules report is ``phase6_dir / <eval file name with _eval.json -> _molecules.json>``.
    """
    cells: Cells = {arm: defaultdict(dict) for arm in ARMS}
    reference: dict[str, list[float]] = defaultdict(list)
    warnings: list[str] = []
    meta = {"steps": set(), "num_samples": set(), "global_step": defaultdict(set), "files": 0,
            "rdkit_files": 0, "rdkit_missing": [], "rdkit_dir": None if phase6_dir is None else str(phase6_dir)}

    def read_molecules(eval_path: Path, train: int, eval_seed: int) -> dict | None:
        if phase6_dir is None:
            return None
        path = phase6_dir / eval_path.name.replace("_eval.json", "_molecules.json")
        if not path.exists():
            meta["rdkit_missing"].append(path.name)
            return None
        molecules = json.loads(path.read_text())
        if molecules.get("seed") != eval_seed:
            raise SystemExit(f"{path.name}: filename says eval seed {eval_seed} but the report says "
                             f"{molecules.get('seed')}")
        trained = dig(molecules, "provenance", "training_seed")
        if trained is not None and trained != train:
            raise SystemExit(f"{path.name}: filename says training seed {train} but its eval report says {trained}")
        meta["rdkit_files"] += 1
        for key, value in extract(molecules, molecules.get("reference", {}), reference=True,
                                  source="molecules").items():
            reference[key].append(value)
        return molecules

    def read(path: Path, train: int, eval_seed: int, arms: dict[str, str]) -> None:
        report = json.loads(path.read_text())
        meta["files"] += 1
        meta["steps"].add(report.get("steps"))
        meta["num_samples"].add(report.get("num_samples"))
        if report.get("seed") != eval_seed:
            raise SystemExit(f"{path.name}: filename says eval seed {eval_seed} but the report says {report.get('seed')}")
        trained = dig(report, "checkpoint_training_config", "seed")
        if trained is not None and trained != train:
            raise SystemExit(f"{path.name}: filename says training seed {train} but the checkpoint says {trained}")
        molecules = read_molecules(path, train, eval_seed)
        for arm, generated_key in arms.items():
            block = dig(report, "generated", generated_key)
            if block is None:
                warnings.append(f"{path.name}: no generated['{generated_key}'] block; skipped for arm {arm}")
                continue
            cell = extract(report, block)
            if molecules is not None:
                molecules_block = dig(molecules, "generated", generated_key)
                if molecules_block is None:
                    warnings.append(f"RDKit report of {path.name}: no generated['{generated_key}'] block")
                else:
                    cell.update(extract(molecules, molecules_block, source="molecules"))
            cells[arm][train][eval_seed] = cell
            meta["global_step"][arm].add(report.get("checkpoint_global_step"))
        for key, value in extract(report, report.get("reference", {}), reference=True).items():
            reference[key].append(value)

    for directory, prefix, arms in (
        (phase5_dir, base, {"gumbel": "gumbel"}),
        (fisher_dir, f"fisher_{base}", {a: f for a, f in FISHER_FIELD.items()}),
    ):
        for path in sorted(directory.glob("*_eval.json")):
            match = NAME_RE.match(path.name)
            if match and match["name"] == prefix:
                read(path, int(match["train"]), int(match["eval"]), arms)

    if legacy_as_seed0:
        for directory, name, arms in (
            (phase5_dir, base, {"gumbel": "gumbel"}),
            (fisher_dir, f"fisher_{base}", dict(FISHER_FIELD)),
        ):
            legacy = directory / f"{name}_eval.json"
            if legacy.exists() and 0 not in cells[next(iter(arms))].get(0, {}):
                read(legacy, 0, 0, arms)
                warnings.append(f"used legacy report {legacy.name} as training seed 0, eval seed 0")
    return cells, {k: mean(v) for k, v in reference.items()}, warnings, meta


# --------------------------------------------
# Aggregation
# --------------------------------------------

def per_train_means(cells: Cells, arm: str, metric: str, eval_seeds: set[int] | None = None) -> dict[int, float]:
    out = {}
    for train, by_eval in cells[arm].items():
        values = [m[metric] for e, m in by_eval.items() if metric in m and (eval_seeds is None or e in eval_seeds)]
        if values:
            out[train] = mean(values)
    return out


def aggregate(cells: Cells) -> dict[str, Any]:
    result: dict[str, Any] = {"arms": {}, "paired": {}}
    metrics = list(METRIC_LABEL)
    for arm in ARMS:
        result["arms"][arm] = {}
        for metric in metrics:
            by_train = per_train_means(cells, arm, metric)
            if not by_train:
                continue
            within = [[m[metric] for m in by_eval.values() if metric in m] for by_eval in cells[arm].values()]
            entry = summarize([by_train[t] for t in sorted(by_train)])
            entry["train_seeds"] = sorted(by_train)
            entry["sampling_sd"] = pooled_sd(within)
            result["arms"][arm][metric] = entry
    for arm in ("fisher_mixture_logs", "fisher_eq28"):
        result["paired"][arm] = {}
        for metric in metrics:
            diffs, seeds = [], []
            for train in sorted(set(cells[arm]) & set(cells["gumbel"])):
                common = set(cells[arm][train]) & set(cells["gumbel"][train])
                f = per_train_means({arm: {train: cells[arm][train]}}, arm, metric, common)
                g = per_train_means({"gumbel": {train: cells["gumbel"][train]}}, "gumbel", metric, common)
                if train in f and train in g:
                    diffs.append(f[train] - g[train])
                    seeds.append(train)
            if diffs:
                entry = summarize(diffs)
                entry["train_seeds"] = seeds
                entry["n_positive"] = sum(d > 0 for d in diffs)
                result["paired"][arm][metric] = entry
    # Decision rule: in how many (train seed, eval seed) cells is each threshold met?
    rule = {}
    for arm in ARMS:
        rule[arm] = {}
        for key, description, predicate in RULE_A + RULE_B:
            met = total = 0
            for by_eval in cells[arm].values():
                for metrics_here in by_eval.values():
                    if key in metrics_here:
                        total += 1
                        met += bool(predicate(metrics_here[key]))
            rule[arm][key] = {"description": description, "met": met, "cells": total}
    result["rule"] = rule
    return result


# --------------------------------------------
# Markdown
# --------------------------------------------

def fmt_stat(entry: dict | None, metric: str) -> str:
    if not entry or not entry.get("n"):
        return "—"
    f = METRIC_FORMAT[metric]
    if entry["n"] < 2:
        return f"{entry['mean']:{f}} (n=1)"
    return f"{entry['mean']:{f}} ± {entry['sd']:{f}}"


def fmt_ci(entry: dict | None, metric: str) -> str:
    if not entry or entry.get("n", 0) < 2:
        return "—"
    f = METRIC_FORMAT[metric]
    low, high = entry["ci95"]
    return f"[{low:{f}}, {high:{f}}]"


def fmt_diff(entry: dict | None, metric: str) -> str:
    if not entry or not entry.get("n"):
        return "—"
    f = METRIC_FORMAT[metric]
    if entry["n"] < 2:
        return f"{entry['mean']:+{f}} (n=1)"
    zero_inside = entry["ci95"][0] <= 0 <= entry["ci95"][1]
    mark = "" if not zero_inside else " ⚠"
    return f"{entry['mean']:+{f}} ± {entry['sd']:{f}} ({entry['n_positive']}/{entry['n']} > 0){mark}"


def render(cells: Cells, agg: dict, reference: dict, warnings: list[str], meta: dict) -> str:
    train_seeds = sorted({t for arm in ARMS for t in cells[arm]})
    eval_seeds = sorted({e for arm in ARMS for t in cells[arm] for e in cells[arm][t]})
    lines = ["# Seed sweep: Gumbel-Softmax against Fisher-Flow", ""]
    lines += [f"Training seeds {train_seeds}, eval seeds {eval_seeds}; {meta['files']} eval reports read; "
              f"{sorted(x for x in meta['num_samples'] if x)} molecules per draw at "
              f"{sorted(x for x in meta['steps'] if x)} sampling steps, argmax decoding.", ""]
    lines += ["Mean ± sd are over **training seeds** (each one first averaged over its eval seeds). "
              "With 3 training seeds the 95 % t-interval on a mean is ±2.48 sd, so treat sd and the per-seed "
              "table as the evidence, not significance.", ""]
    grid = ["| arm | training seed | eval seeds present |", "| --- | --- | --- |"]
    for arm in ARMS:
        for train in train_seeds:
            present = sorted(cells[arm].get(train, {}))
            grid.append(f"| {ARM_LABEL[arm]} | {train} | {present if present else '**missing**'} |")
    lines += ["## Coverage", ""] + grid + [""]
    expected = set(eval_seeds)
    gaps = [f"{ARM_LABEL[arm]} T={t}: missing E={sorted(expected - set(cells[arm].get(t, {})))}"
            for arm in ARMS for t in train_seeds if expected - set(cells[arm].get(t, {}))]
    for text in warnings + gaps:
        lines.append(f"- ⚠ {text}")
    if warnings or gaps:
        lines.append("")
    if meta.get("rdkit_dir") is not None:
        if not meta["rdkit_files"]:
            lines += [f"- RDKit (Phase 6): no molecules reports in `{meta['rdkit_dir']}` yet, so the chemical-validity "
                      "group is empty (`jobs/submit_seed_sweep.sh rdkit`).", ""]
        else:
            lines.append(f"- RDKit (Phase 6): {meta['rdkit_files']} of {meta['files']} eval reports have a molecules "
                         "report.")
            lines += [f"- ⚠ no RDKit report: {name}" for name in meta["rdkit_missing"]] + [""]
    if len(meta["steps"]) > 1:
        lines += [f"- ⚠ the reports disagree on the sampling step count: {sorted(map(str, meta['steps']))}. "
                  "The comparison is only fair at one step count.", ""]
    for arm in ARMS:
        if len(meta["global_step"][arm]) > 1:
            lines += [f"- ⚠ {ARM_LABEL[arm]} checkpoints stopped at different global steps: "
                      f"{sorted(map(str, meta['global_step'][arm]))}", ""]

    # ---- per-metric table
    lines += ["## 1. Marginals", "",
              "QM9 is 5,000 training molecules through the same code. `—` = not defined for that column.", ""]
    for group, title, items in METRICS:
        lines += [f"### {title}", ""]
        if group == RDKIT_GROUP:
            lines += ["QM9 here is the **whole training split** through the same decoder (true labels): the ceiling. "
                      "Hydrogens are explicit and never implied, so an under-valent atom sanitizes as a radical, "
                      "and most of the dataset's charge labels are not formal charges (`PHASE5_PLAN.md` §12.4): "
                      "read `valid` beside `valid, no radical electrons` and its QM9 value. Every rate's "
                      "denominator is in its name; `attempted` is all 2,000 requested molecules.", ""]
        lines += ["| Metric | QM9 | Gumbel | Fisher `mixture_logs` | Fisher `eq28` |", "| --- | --- | --- | --- | --- |"]
        for key, label, _, fmt in items:
            ref = f"{reference[key]:{fmt}}" if key in reference else "—"
            row = [fmt_stat(agg["arms"][arm].get(key), key) for arm in ARMS]
            lines.append(f"| {label} | {ref} | " + " | ".join(row) + " |")
        lines.append("")

    # ---- paired
    lines += ["## 2. Paired differences (Fisher − Gumbel, same training seed, same eval seeds)", "",
              "`mean ± sd (k/n > 0)` over training seeds; ⚠ = the 95 % t-interval on the mean difference "
              "contains 0. Whether a positive difference is *better* depends on the metric "
              "(stability up is good, valence error down is good).", "",
              "| Metric | `mixture_logs` − Gumbel | 95 % CI | `eq28` − Gumbel | 95 % CI |",
              "| --- | --- | --- | --- | --- |"]
    for _, _, items in METRICS:
        for key, label, _, _ in items:
            ml = agg["paired"]["fisher_mixture_logs"].get(key)
            eq = agg["paired"]["fisher_eq28"].get(key)
            if ml or eq:
                lines.append(f"| {label} | {fmt_diff(ml, key)} | {fmt_ci(ml, key)} | "
                             f"{fmt_diff(eq, key)} | {fmt_ci(eq, key)} |")
    lines.append("")

    # ---- headline per-seed values and variance split
    lines += ["## 3. Headline metrics seed by seed", "",
              "Each cell is the mean over that training seed's eval seeds.", ""]
    for key in HEADLINE:
        lines += [f"**{METRIC_LABEL[key]}**", "", "| training seed | Gumbel | Fisher `mixture_logs` | Fisher `eq28` |",
                  "| --- | --- | --- | --- |"]
        for train in train_seeds:
            row = []
            for arm in ARMS:
                value = per_train_means(cells, arm, key).get(train)
                row.append("—" if value is None else f"{value:{METRIC_FORMAT[key]}}")
            lines.append(f"| {train} | " + " | ".join(row) + " |")
        lines.append("")
    lines += ["### Training noise against sampling noise", "",
              "`between` = sd across training seeds of the per-seed means; `sampling` = pooled sd across eval "
              "seeds inside a training seed. A gap is a training effect only if it clears `between`.", "",
              "| Metric | Gumbel between / sampling | `mixture_logs` between / sampling | `eq28` between / sampling |",
              "| --- | --- | --- | --- |"]
    for key in HEADLINE:
        cols = []
        for arm in ARMS:
            e = agg["arms"][arm].get(key)
            f = METRIC_FORMAT[key]
            if not e:
                cols.append("—")
            else:
                between = "n/a" if math.isnan(e["sd"]) else f"{e['sd']:{f}}"
                sampling = "n/a" if math.isnan(e["sampling_sd"]) else f"{e['sampling_sd']:{f}}"
                cols.append(f"{between} / {sampling}")
        lines.append(f"| {METRIC_LABEL[key]} | " + " | ".join(cols) + " |")
    lines.append("")

    # ---- rule
    lines += ["## 4. Pre-registered thresholds, cell by cell", "",
              "Cells met / cells scored, over (training seed × eval seed). The thresholds were fixed from "
              "Phase 5 seed 0 (`FISHER_RESULTS.md` §3). This is a point check per draw, **not** the paired "
              "molecule-level bootstrap the rule asks for, and it does not re-judge the recorded verdict.", "",
              "| Threshold | Gumbel | Fisher `mixture_logs` | Fisher `eq28` |", "| --- | --- | --- | --- |"]
    for title, rows in (("A. Improvement", RULE_A), ("B. No regression", RULE_B)):
        lines.append(f"| **{title}** | | | |")
        for key, description, _ in rows:
            cols = []
            for arm in ARMS:
                r = agg["rule"][arm][key]
                cols.append(f"{r['met']}/{r['cells']}" if r["cells"] else "—")
            lines.append(f"| {description} | " + " | ".join(cols) + " |")
    lines.append("")
    lines += ["## 5. What this does not establish", "",
              "- Three training seeds per arm: sd is itself uncertain, and a 95 % interval from 3 values is wide.",
              "- Eval seeds re-draw molecules from the same checkpoint; they never substitute for training seeds.",
              "- The choice of `mixture_logs` as primary was made after seeing seed 0's results on its own draws; "
              "the new training seeds and eval seeds 1000 and 2000 are fresh data for it."]
    if meta.get("rdkit_files"):
        lines += ["- RDKit validity is sanitization, not correctness: a radical or a radical cation sanitizes.",
                  "- Each molecules report labels its draw `headline` or `plumbing` under the proposed G8 floor "
                  "(`gate_g8`: charge-aware atom stability ≥ 0.95, `PHASE6_PLAN.md` §9). Below it, validity is a "
                  "stage measurement of geometry and bonds, not a headline result.", ""]
    else:
        lines += ["- Nothing here is chemical validity (RDKit): no Phase 6 molecules reports were found.", ""]
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phase5-dir", type=Path, default=PROJECT_ROOT / "outputs" / "phase5")
    parser.add_argument("--fisher-dir", type=Path, default=PROJECT_ROOT / "outputs" / "fisher")
    parser.add_argument("--phase6-dir", type=Path, default=PROJECT_ROOT / "outputs" / "phase6",
                        help="RDKit molecules reports (scripts/evaluate_molecules.py), joined to each eval report")
    parser.add_argument("--base", default="full_L9H256_B32_S93750",
                        help="Gumbel run name without the _seed suffix; the Fisher name is fisher_<base>")
    parser.add_argument("--output-md", type=Path, default=PROJECT_ROOT / "outputs" / "seed_sweep" / "summary.md")
    parser.add_argument("--output-json", type=Path, default=PROJECT_ROOT / "outputs" / "seed_sweep" / "summary.json")
    parser.add_argument("--legacy-as-seed0", action="store_true",
                        help="if training seed 0 / eval seed 0 is missing, use the pre-sweep unsuffixed reports")
    parser.add_argument("--quiet", action="store_true", help="write the files without printing the markdown")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cells, reference, warnings, meta = load(args.phase5_dir, args.fisher_dir, args.base, args.legacy_as_seed0,
                                            args.phase6_dir)
    if not meta["files"]:
        raise SystemExit(f"no seeded eval reports found in {args.phase5_dir} / {args.fisher_dir} "
                         f"(expected {args.base}_seed<T>_evalseed<E>_eval.json)")
    agg = aggregate(cells)
    markdown = render(cells, agg, reference, warnings, meta)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text(markdown)
    payload = {
        "cells": {arm: {str(t): {str(e): m for e, m in by_eval.items()} for t, by_eval in by_train.items()}
                  for arm, by_train in cells.items()},
        "qm9_reference": reference,
        "aggregate": agg,
        "warnings": warnings,
    }
    args.output_json.write_text(json.dumps(jsonable(payload), indent=2, allow_nan=False))
    if not args.quiet:
        print(markdown)
    print(f"Wrote {args.output_md} and {args.output_json}", file=sys.stderr)


if __name__ == "__main__":
    main()
