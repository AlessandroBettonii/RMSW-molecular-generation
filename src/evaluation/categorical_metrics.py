"""Atom-type distribution, diversity and type-geometry statistics (Phase 4).

All functions take padded integer atom classes ``[B,N]`` with a boolean
``atom_mask`` ``[B,N]``; class IDs follow the project vocabulary
``0..4 = H, C, N, O, F``.  Coordinates, when needed, are in source units
(assumed Å).  Nothing here sanitizes or builds molecules: these statistics
describe the generated categorical field and how it sits on the generated
geometry, not chemical validity.
"""

from __future__ import annotations

from collections import Counter
import math
from typing import Any, Sequence

import torch


ATOM_SYMBOLS = ("H", "C", "N", "O", "F")


def _validate(classes: torch.Tensor, atom_mask: torch.Tensor) -> None:
    if classes.ndim != 2 or atom_mask.shape != classes.shape or atom_mask.dtype != torch.bool:
        raise ValueError("classes and atom_mask must both have shape [B,N], with a bool mask")


def class_counts(classes: torch.Tensor, atom_mask: torch.Tensor, num_classes: int = len(ATOM_SYMBOLS)) -> torch.Tensor:
    """``[K]`` int64 count of each class over all real atoms."""
    _validate(classes, atom_mask)
    real = classes[atom_mask].long().cpu()
    if real.numel() and bool(((real < 0) | (real >= num_classes)).any()):
        raise ValueError(f"classes on real atoms must be in [0, {num_classes})")
    return torch.bincount(real, minlength=num_classes)


def frequencies(counts: torch.Tensor) -> torch.Tensor:
    """Normalize counts to a float64 probability vector."""
    counts = counts.to(torch.float64)
    total = counts.sum()
    if total <= 0:
        raise ValueError("counts must have a positive total")
    return counts / total


def total_variation(p: torch.Tensor, q: torch.Tensor) -> float:
    """``0.5 * sum |p - q|`` between two probability vectors."""
    if p.shape != q.shape:
        raise ValueError("p and q must have the same shape")
    return float(0.5 * (p.double() - q.double()).abs().sum())


def composition_string(counts: Sequence[int], symbols: Sequence[str] = ATOM_SYMBOLS) -> str:
    """Hill-order formula (C, then H, then alphabetical) from per-class counts."""
    by_symbol = {symbol: int(count) for symbol, count in zip(symbols, counts) if int(count) > 0}
    order = [s for s in ("C", "H") if s in by_symbol] if "C" in by_symbol else []
    order += sorted(s for s in by_symbol if s not in order)
    return "".join(f"{s}{by_symbol[s] if by_symbol[s] > 1 else ''}" for s in order)


def molecule_compositions(classes: torch.Tensor, atom_mask: torch.Tensor,
                          symbols: Sequence[str] = ATOM_SYMBOLS) -> list[str]:
    """One Hill formula per molecule, ignoring atom order."""
    _validate(classes, atom_mask)
    num_classes = len(symbols)
    one_hot = torch.nn.functional.one_hot(classes.clamp(0, num_classes - 1).long().cpu(), num_classes)
    per_molecule = (one_hot * atom_mask.cpu().unsqueeze(-1)).sum(dim=1)
    return [composition_string(row.tolist(), symbols) for row in per_molecule]


def molecule_sequences(classes: torch.Tensor, atom_mask: torch.Tensor) -> list[tuple[int, ...]]:
    """Ordered atom-class tuple per molecule (atom index order of the sample)."""
    _validate(classes, atom_mask)
    classes, atom_mask = classes.cpu(), atom_mask.cpu()
    return [tuple(classes[b][atom_mask[b]].tolist()) for b in range(classes.shape[0])]


def diversity_summary(classes: torch.Tensor, atom_mask: torch.Tensor,
                      symbols: Sequence[str] = ATOM_SYMBOLS) -> dict[str, Any]:
    """Distinct-sample counts, overall and per atom count.

    * ``distinct_sequences`` -- distinct ordered atom-type assignments.  Atom
      index order carries no meaning for a generated molecule, so this is an
      upper bound on diversity.
    * ``distinct_compositions`` -- distinct formulas; the order-free measure.
    * ``modal_composition_share`` -- fraction of samples sharing the most
      common formula; ``1.0`` is a full collapse.
    Per-count entries repeat the composition statistics among samples with
    the same requested atom count, where a collapse cannot hide behind the
    count prior.
    """
    _validate(classes, atom_mask)
    counts = atom_mask.sum(dim=1).cpu().tolist()
    compositions = molecule_compositions(classes, atom_mask, symbols)
    sequences = molecule_sequences(classes, atom_mask)
    total = len(compositions)
    tally = Counter(compositions)
    modal, modal_count = tally.most_common(1)[0]
    per_count: dict[int, dict[str, Any]] = {}
    for count in sorted(set(counts)):
        group = [c for c, n in zip(compositions, counts) if n == count]
        group_tally = Counter(group)
        group_modal, group_modal_count = group_tally.most_common(1)[0]
        per_count[int(count)] = {
            "samples": len(group),
            "distinct_compositions": len(group_tally),
            "modal_composition": group_modal,
            "modal_composition_share": group_modal_count / len(group),
        }
    within_modal = sum(entry["modal_composition_share"] * entry["samples"] for entry in per_count.values())
    return {
        "samples": total,
        "distinct_sequences": len(set(sequences)),
        "distinct_compositions": len(tally),
        "duplicate_composition_samples": total - len(tally),
        "modal_composition": modal,
        "modal_composition_share": modal_count / total,
        # Collapse given the count: 1.0 means every sample shares its count's modal formula.
        "within_count_modal_share": within_modal / total,
        # Distinct formulas beyond one per count; 0 means nothing varies except the size.
        "excess_distinct_compositions": len(tally) - len(per_count),
        "top_compositions": [[formula, n] for formula, n in tally.most_common(10)],
        "per_count": per_count,
    }


def margin_summary(margin: torch.Tensor, atom_mask: torch.Tensor, tie_tolerance: float = 1e-3) -> dict[str, Any]:
    """Distribution of endpoint margins (largest minus second-largest entry).

    ``near_ties`` counts atoms whose argmax is decided by less than
    ``tie_tolerance``; the mean alone hides them.
    """
    if margin.shape != atom_mask.shape or atom_mask.dtype != torch.bool:
        raise ValueError("margin and atom_mask must both have shape [B,N], with a bool mask")
    if not tie_tolerance > 0:
        raise ValueError("tie_tolerance must be positive")
    values = margin[atom_mask].double().cpu()
    if values.numel() == 0:
        return {"variables": 0}
    quantiles = torch.tensor([0.001, 0.01, 0.05, 0.5], dtype=torch.float64)
    q = torch.quantile(values, quantiles).tolist()
    ties = int((values < tie_tolerance).sum())
    return {
        "variables": int(values.numel()),
        "mean": float(values.mean()),
        "min": float(values.min()),
        "q001": q[0],
        "q01": q[1],
        "q05": q[2],
        "median": q[3],
        "tie_tolerance": tie_tolerance,
        "near_ties": ties,
        "near_tie_fraction": ties / values.numel(),
    }


def type_conditioned_neighbours(coords: torch.Tensor, classes: torch.Tensor, atom_mask: torch.Tensor,
                                symbols: Sequence[str] = ATOM_SYMBOLS) -> dict[str, Any]:
    """Nearest-neighbour distance and neighbour type, grouped by atom type.

    For each atom with at least one other atom in its molecule, find its
    closest atom.  Report, per atom type, the median and 5-95% range of that
    distance and the distribution of the neighbour's type.  On QM9 an H
    atom's nearest neighbour is its bonded heavy atom (C-H ~1.09 Å, N-H
    ~1.01 Å, O-H ~0.96 Å), so these numbers test whether generated types sit
    on geometrically consistent sites, which the type frequencies alone do
    not.
    """
    _validate(classes, atom_mask)
    if coords.shape != (*classes.shape, 3):
        raise ValueError("coords must have shape [B,N,3]")
    coords = coords.double().cpu()
    classes = classes.long().cpu()
    atom_mask = atom_mask.cpu()
    n = coords.shape[1]
    distances = torch.cdist(coords, coords)
    pair = atom_mask[:, :, None] & atom_mask[:, None, :] & ~torch.eye(n, dtype=torch.bool)[None]
    distances = distances.masked_fill(~pair, math.inf)
    nearest_distance, nearest_index = distances.min(dim=2)
    has_neighbour = atom_mask & torch.isfinite(nearest_distance)
    neighbour_class = classes.gather(1, nearest_index)

    result: dict[str, Any] = {}
    for class_id, symbol in enumerate(symbols):
        selected = has_neighbour & (classes == class_id)
        count = int(selected.sum())
        if count == 0:
            result[symbol] = {"atoms": 0}
            continue
        d = nearest_distance[selected]
        q = torch.quantile(d, torch.tensor([0.05, 0.5, 0.95], dtype=torch.float64)).tolist()
        neighbour_counts = torch.bincount(neighbour_class[selected], minlength=len(symbols)).double()
        result[symbol] = {
            "atoms": count,
            "nn_distance_q05": q[0],
            "nn_distance_median": q[1],
            "nn_distance_q95": q[2],
            "nn_type_fraction": {s: float(v) for s, v in zip(symbols, neighbour_counts / count)},
        }
    return result


# --------------------------------------------
# Phase 5: formal charges and bonds
# --------------------------------------------

CHARGE_SYMBOLS = ("-1", "0", "+1")  # class order of qm9_preprocessing.CHARGE_VALUES
CHARGE_VALUES = (-1, 0, 1)
BOND_SYMBOLS = ("NO_BOND", "SINGLE", "DOUBLE", "TRIPLE", "AROMATIC")


def upper_valid_pairs(atom_mask: torch.Tensor) -> torch.Tensor:
    """``[B,N,N]`` canonical pairs ``i < j`` of real atoms: the bond-variable denominator.

    The same set the training loss and the sampler use, so generated and
    training bond frequencies are over the same denominator.
    """
    if atom_mask.ndim != 2 or atom_mask.dtype != torch.bool:
        raise ValueError("atom_mask must be bool with shape [B,N]")
    n = atom_mask.shape[1]
    upper = torch.ones((n, n), dtype=torch.bool, device=atom_mask.device).triu(diagonal=1)
    return atom_mask[:, :, None] & atom_mask[:, None, :] & upper[None]


def bond_class_counts(bonds: torch.Tensor, atom_mask: torch.Tensor,
                      num_classes: int = len(BOND_SYMBOLS)) -> torch.Tensor:
    """``[K]`` int64 count of each bond class over canonical valid pairs ``i < j``.

    Each unordered pair is counted once; the diagonal (whose label ``0`` is a
    schema placeholder) and padded pairs never enter.
    """
    if bonds.ndim != 3 or bonds.shape[1] != bonds.shape[2] or atom_mask.shape != bonds.shape[:2]:
        raise ValueError("bonds must be [B,N,N] with a [B,N] atom_mask")
    values = bonds[upper_valid_pairs(atom_mask)].long().cpu()
    if values.numel() and bool(((values < 0) | (values >= num_classes)).any()):
        raise ValueError(f"bond classes on valid pairs must be in [0, {num_classes})")
    return torch.bincount(values, minlength=num_classes)


def bonded_frequencies(bond_counts: torch.Tensor) -> torch.Tensor | None:
    """Bond-class frequencies among bonded pairs only (class 0 dropped, renormalized)."""
    bonded = bond_counts[1:].to(torch.float64)
    return None if float(bonded.sum()) <= 0 else bonded / bonded.sum()


def entropy(p: torch.Tensor) -> float:
    """Shannon entropy in nats; the cross-entropy of a predictor that outputs ``p`` everywhere."""
    p = p.double()
    nonzero = p[p > 0]
    return float(-(nonzero * nonzero.log()).sum())


def recall_precision(predicted: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor,
                     symbols: Sequence[str]) -> dict[str, dict[str, Any]]:
    """Per-class recall and precision of ``predicted`` against ``labels`` on ``mask``.

    Accuracy is uninformative for these fields (a constant ``NO_BOND`` head
    scores 88 %, a constant-neutral charge head 98.5 %), so the verdict on the
    charge and bond heads comes from the rare classes' recall and precision.
    ``None`` marks a class with no support (recall) or no predictions (precision).
    """
    if predicted.shape != labels.shape or mask.shape != labels.shape or mask.dtype != torch.bool:
        raise ValueError("predicted, labels and mask must share a shape, with a bool mask")
    p, y = predicted[mask].long().cpu(), labels[mask].long().cpu()
    result: dict[str, dict[str, Any]] = {}
    for index, symbol in enumerate(symbols):
        support, predicted_count = int((y == index).sum()), int((p == index).sum())
        hits = int(((p == index) & (y == index)).sum())
        result[symbol] = {
            "support": support,
            "predicted": predicted_count,
            "recall": hits / support if support else None,
            "precision": hits / predicted_count if predicted_count else None,
        }
    return result


def charge_element_breakdown(atom_types: torch.Tensor, charges: torch.Tensor, atom_mask: torch.Tensor,
                             symbols: Sequence[str] = ATOM_SYMBOLS) -> dict[str, int]:
    """Counts of charged atoms by element and sign, e.g. ``{"N+": 15612, "N-": 5953, ...}``.

    Charge classes follow ``CHARGE_VALUES``: class 0 is ``-1``, class 2 is ``+1``.
    """
    _validate(atom_types, atom_mask)
    if charges.shape != atom_types.shape:
        raise ValueError("charges must have the shape of atom_types")
    types, values = atom_types[atom_mask].long().cpu(), charges[atom_mask].long().cpu()
    out: dict[str, int] = {}
    for class_id, symbol in enumerate(symbols):
        for charge_class, sign in ((2, "+"), (0, "-")):
            count = int(((types == class_id) & (values == charge_class)).sum())
            if count:
                out[f"{symbol}{sign}"] = count
    return dict(sorted(out.items(), key=lambda item: -item[1]))


def charge_summary(atom_types: torch.Tensor, charges: torch.Tensor, atom_mask: torch.Tensor,
                   reference_frequencies: torch.Tensor | None = None) -> dict[str, Any]:
    """Generated charge distribution over real atoms, per-element breakdown and TV to a reference."""
    counts = class_counts(charges, atom_mask, num_classes=len(CHARGE_SYMBOLS))
    freqs = frequencies(counts)
    charged = atom_mask & (charges != CHARGE_VALUES.index(0))
    result: dict[str, Any] = {
        "counts": dict(zip(CHARGE_SYMBOLS, counts.tolist())),
        "frequencies": dict(zip(CHARGE_SYMBOLS, freqs.tolist())),
        "by_element": charge_element_breakdown(atom_types, charges, atom_mask),
        "molecules_with_a_charged_atom": float(charged.any(dim=1).double().mean()),
        "net_charge_zero_rate": float(
            (torch.tensor(CHARGE_VALUES, device=charges.device)[charges.long().clamp(0, 2)] * atom_mask)
            .sum(dim=1).eq(0).double().mean()
        ),
    }
    if reference_frequencies is not None:
        result["tv_to_reference"] = total_variation(freqs, reference_frequencies)
    return result


def bond_summary(bonds: torch.Tensor, atom_mask: torch.Tensor,
                 reference_frequencies: torch.Tensor | None = None) -> dict[str, Any]:
    """The two bond tables of ``md/PHASE5_PLAN.md`` §12.1, plus molecule-level incidence.

    (a) every canonical valid pair including ``NO_BOND`` -- the training
    denominator; (b) bonded pairs only, renormalized.  ``bonded_pairs_per_molecule``
    is about 18.6 on QM9; aromatic / triple incidence about 16.2 % / 24.7 %.
    """
    counts = bond_class_counts(bonds, atom_mask)
    freqs = frequencies(counts)
    bonded = bonded_frequencies(counts)
    upper = upper_valid_pairs(atom_mask)
    molecules = atom_mask.shape[0]
    on_pairs = torch.where(upper, bonds.long(), torch.zeros_like(bonds, dtype=torch.long))
    result: dict[str, Any] = {
        "pairs": int(counts.sum()),
        "counts": dict(zip(BOND_SYMBOLS, counts.tolist())),
        "frequencies_all_pairs": dict(zip(BOND_SYMBOLS, freqs.tolist())),
        "frequencies_bonded_only": None if bonded is None else dict(zip(BOND_SYMBOLS[1:], bonded.tolist())),
        "bonded_pairs_per_molecule": int(counts[1:].sum()) / molecules,
        "molecules_with_aromatic_bond": float((on_pairs == 4).flatten(1).any(dim=1).double().mean()),
        "molecules_with_triple_bond": float((on_pairs == 3).flatten(1).any(dim=1).double().mean()),
        "molecules_with_no_bond_at_all": float((on_pairs == 0).flatten(1).all(dim=1).double().mean()),
    }
    if reference_frequencies is not None:
        result["tv_to_reference_all_pairs"] = total_variation(freqs, reference_frequencies)
    return result


__all__ = [
    "ATOM_SYMBOLS",
    "BOND_SYMBOLS",
    "CHARGE_SYMBOLS",
    "CHARGE_VALUES",
    "bond_class_counts",
    "bond_summary",
    "bonded_frequencies",
    "charge_element_breakdown",
    "charge_summary",
    "class_counts",
    "composition_string",
    "diversity_summary",
    "entropy",
    "frequencies",
    "margin_summary",
    "molecule_compositions",
    "molecule_sequences",
    "recall_precision",
    "total_variation",
    "type_conditioned_neighbours",
    "upper_valid_pairs",
]
