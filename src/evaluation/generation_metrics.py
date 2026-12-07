"""The Phase 6 metric table and its denominators (``md/PHASE6_PLAN.md`` §6), without RDKit.

Input is one :class:`decoding.schema.DecodeResult` per *requested* sample, so
``attempted`` is the number asked of the sampler and never shrinks (J9).
Every rate is a ``{"numerator", "denominator", "value"}`` triple (K1); a zero
denominator gives ``"value": "n/a"`` with both counts kept (K2), never 0.0.

Rates beyond the specified table, both because sanitization is not
correctness on this data (``md/PHASE5_PLAN.md`` §12.4):

* ``valid_closed_shell`` -- sanitized with no radical electrons.  Hydrogens
  are explicit and never implied, so an under-valent atom sanitizes as a
  radical; this rate is the one that catches it.
* ``validity_net_neutral`` / ``validity_net_charged`` -- validity split by
  the sample's net formal charge.  The dataset's charge labels are mostly not
  formal charges, so a sanitized charged sample is often a radical cation.

Training-set novelty uses the training split only (K3), from SMILES built by
the same decoder.  Descriptors are summarized over sanitized molecules only;
unsanitized samples are counted, not imputed (K4).
"""

from __future__ import annotations

from collections import Counter
import math
from typing import Any, Iterable, Mapping, Optional, Sequence

import numpy as np
from scipy.stats import wasserstein_distance

from decoding.schema import SANITIZATION, SCHEMA, DecodeResult

NA = "n/a"
KEKULIZATION_ERRORS = ("KekulizeException", "AtomKekulizeException")
VALENCE_ERRORS = ("AtomValenceException",)
QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)


def rate(numerator: int, denominator: int) -> dict[str, Any]:
    """A rate that cannot be quoted without its denominator (K1, K2)."""
    numerator, denominator = int(numerator), int(denominator)
    if numerator < 0 or denominator < 0 or numerator > denominator:
        raise ValueError(f"invalid rate {numerator}/{denominator}")
    return {"numerator": numerator, "denominator": denominator,
            "value": numerator / denominator if denominator else NA}


def summarize_values(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0}
    array = np.asarray(values, dtype=np.float64)
    return {"n": int(array.size), "mean": float(array.mean()),
            "sd": float(array.std(ddof=1)) if array.size > 1 else None,
            "quantiles": {f"{q:g}": float(np.quantile(array, q)) for q in QUANTILES}}


def _by_atom_count(results: Sequence[DecodeResult]) -> dict[str, dict[str, int]]:
    table: dict[int, Counter] = {}
    for r in results:
        row = table.setdefault(r.atom_count, Counter())
        row["attempted"] += 1
        row["sanitized"] += r.sanitized
    return {str(n): {"attempted": row["attempted"], "sanitized": row["sanitized"]} for n, row in sorted(table.items())}


def descriptor_report(results: Sequence[DecodeResult], descriptor_names: Sequence[str],
                      reference_values: Optional[Mapping[str, Sequence[float]]] = None) -> dict[str, Any]:
    """Per-descriptor summary over sanitized molecules; W1 to the reference when given."""
    attempted = len(results)
    sanitized = sum(r.sanitized for r in results)
    out: dict[str, Any] = {}
    for name in descriptor_names:
        values = [r.descriptors[name] for r in results if r.sanitized and r.descriptors and name in r.descriptors]
        entry = summarize_values(values)
        entry["coverage_attempted"] = rate(len(values), attempted)
        entry["coverage_sanitized"] = rate(len(values), sanitized)
        reference = None if reference_values is None else reference_values.get(name)
        entry["wasserstein_1_to_reference"] = (
            float(wasserstein_distance(values, reference)) if values and reference else None)
        out[name] = entry
    return out


def generation_metrics(results: Sequence[DecodeResult], training_smiles: Optional[Iterable[str]] = None, *,
                       requested: Optional[int] = None, descriptor_names: Sequence[str] = (),
                       reference_descriptors: Optional[Mapping[str, Sequence[float]]] = None) -> dict[str, Any]:
    """The full §6 table for one set of samples.

    Args:
        results: one result per requested sample.
        training_smiles: canonical SMILES of the training split (K3).  ``None``
            leaves the novelty rates at ``n/a`` with zero denominators.
        requested: the number asked of the sampler; must equal ``len(results)``.
    """
    attempted = len(results)
    if requested is not None and requested != attempted:
        raise ValueError(f"{requested} samples requested but {attempted} results: a failed attempt was dropped")

    converted = [r for r in results if r.converted]
    sanitized = [r for r in results if r.sanitized]
    connected = [r for r in sanitized if r.connected]
    closed_shell = [r for r in sanitized if r.closed_shell]
    strict = [r for r in sanitized if r.connected and r.closed_shell]
    geometry_pass = [r for r in results if r.geometry_pass]

    smiles_counts = Counter(r.smiles for r in sanitized)
    unique = len(smiles_counts)
    rates = {
        "conversion": rate(len(converted), attempted),
        "validity_conditional": rate(len(sanitized), len(converted)),
        "validity": rate(len(sanitized), attempted),
        "connected_conditional": rate(len(connected), len(sanitized)),
        "valid_and_connected": rate(len(connected), attempted),
        "closed_shell_conditional": rate(len(closed_shell), len(sanitized)),
        "valid_closed_shell": rate(len(closed_shell), attempted),
        "valid_connected_closed_shell": rate(len(strict), attempted),
        "uniqueness": rate(unique, len(sanitized)),
        "valid_and_unique": rate(unique, attempted),
        "geometry_pass": rate(len(geometry_pass), attempted),
        "geometry_pass_converted": rate(sum(r.geometry_pass for r in converted), len(converted)),
    }
    counts: dict[str, Any] = {
        "attempted": attempted, "converted": len(converted), "sanitized": len(sanitized),
        "connected": len(connected), "disconnected_sanitized": len(sanitized) - len(connected),
        "closed_shell": len(closed_shell), "unique_valid": unique, "duplicate_valid": len(sanitized) - unique,
    }

    if training_smiles is not None:
        training = training_smiles if isinstance(training_smiles, (set, frozenset)) else set(training_smiles)
        novel_instances = [r for r in sanitized if r.smiles not in training]
        novel_unique = sum(1 for s in smiles_counts if s not in training)
        counts.update(novel_valid_sample_instances=len(novel_instances), novel_unique_valid=novel_unique,
                      novel_disconnected_instances=sum(1 for r in novel_instances if not r.connected))
    else:
        novel_instances, novel_unique = [], 0
    reference_available = training_smiles is not None
    rates["novelty"] = rate(len(novel_instances), len(sanitized) if reference_available else 0)
    rates["novelty_unique"] = rate(novel_unique, unique if reference_available else 0)
    rates["valid_unique_novel"] = rate(novel_unique, attempted if reference_available else 0)

    # Validity split by net formal charge, over converted samples (the charge is defined there).
    neutral = [r for r in converted if r.net_charge == 0]
    charged = [r for r in converted if r.net_charge not in (0, None)]
    rates["net_neutral_share"] = rate(len(neutral), attempted)
    rates["validity_net_neutral"] = rate(sum(r.sanitized for r in neutral), len(neutral))
    rates["valid_closed_shell_net_neutral"] = rate(sum(bool(r.sanitized and r.closed_shell) for r in neutral),
                                                   len(neutral))
    rates["validity_net_charged"] = rate(sum(r.sanitized for r in charged), len(charged))

    # Failures by stage and RDKit exception type; the stage of each failed sample is unique.
    failed_sanitization = [r for r in results if r.failure_stage == SANITIZATION]
    failures = {
        "by_stage": dict(Counter(r.failure_stage for r in results if r.failure_stage)),
        "by_type": {stage: dict(Counter(r.failure_type for r in results if r.failure_stage == stage))
                    for stage in sorted({r.failure_stage for r in results if r.failure_stage})},
        "kekulization_share": rate(sum(r.failure_type in KEKULIZATION_ERRORS for r in failed_sanitization),
                                   len(failed_sanitization)),
        "valence_share": rate(sum(r.failure_type in VALENCE_ERRORS for r in failed_sanitization),
                              len(failed_sanitization)),
        "examples": {stage: _examples(results, stage) for stage in (SCHEMA, SANITIZATION)},
    }
    with_aromatic = [r for r in converted if r.aromatic_bonds]
    aromatic = {
        "samples_with_aromatic_bond": rate(len(with_aromatic), len(converted)),
        "aromatic_bonds": sum(r.aromatic_bonds for r in with_aromatic),
        "aromatic_bonds_outside_ring": sum(r.aromatic_bonds_outside_ring or 0 for r in with_aromatic),
        "validity_with_aromatic_bond": rate(sum(r.sanitized for r in with_aromatic), len(with_aromatic)),
        "validity_without_aromatic_bond": rate(sum(r.sanitized for r in converted if not r.aromatic_bonds),
                                               len(converted) - len(with_aromatic)),
    }
    radicals = [r.radical_electrons for r in sanitized]
    min_pairs = [r.geometry["min_pair_distance"] for r in converted
                 if r.geometry and r.geometry.get("min_pair_distance") is not None]
    residuals = [r.geometry["centering_residual"] for r in converted
                 if r.geometry and math.isfinite(r.geometry.get("centering_residual", math.nan))]
    report = {
        "rates": rates,
        "counts": counts,
        "failures": failures,
        "aromatic": aromatic,
        "radical_electrons_per_sanitized": summarize_values(radicals),
        "component_count_sanitized": {str(k): v for k, v in sorted(Counter(r.component_count
                                                                           for r in sanitized).items())},
        "by_atom_count": _by_atom_count(results),
        "geometry": {"min_pair_distance": summarize_values(min_pairs),
                     "centering_residual_max": max(residuals) if residuals else None},
        "most_common_smiles": [[s, n] for s, n in smiles_counts.most_common(10)],
    }
    if descriptor_names:
        report["descriptors"] = descriptor_report(results, descriptor_names, reference_descriptors)
    return report


def _examples(results: Sequence[DecodeResult], stage: str, limit: int = 5) -> list[dict[str, Any]]:
    return [{"index": r.index, "type": r.failure_type, "message": r.failure_message}
            for r in results if r.failure_stage == stage][:limit]
