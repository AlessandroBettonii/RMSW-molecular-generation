"""Distance-based chemical stability of generated molecules (EDM convention).

Bond orders are inferred from interatomic distances with the bond-length
tables and margins used by EDM (Hoogeboom et al., 2022) for QM9: a pair is
bonded with order 1, 2 or 3 if its distance is below the tabulated single,
double or triple bond length plus a margin of 10, 5 or 3 pm.  An atom is
*stable* if the sum of its bond orders equals its neutral valence
(H 1, C 4, N 3, O 2, F 1); a molecule is stable if every atom is.

The metric needs only coordinates and atom types, so it applies to Phase 4
samples, which have neither bonds nor charges.  Its ``neutral`` variant
counts formally charged atoms as unstable, which is why real QM9 scores about
0.95, not 1.0.

Phase 5 generates formal charges, so two more valence tables are available
(``md/PHASE5_PLAN.md`` §12.2), selected by ``valences=``:

* ``neutral`` -- exact neutral valences, charges ignored.  Unchanged, so
  Phase 4's 0.593 / 0.000 and QM9's 0.993 / 0.952 stay comparable.
* ``charge_aware`` -- the same exact neutral valences plus entries for
  charged atoms only (N+ 4, N- 2, O+ 3, O- 1, C+ 3, C- 3, H+/H- 0, F- 0; F+
  undefined, hence unstable).  The only difference from ``neutral`` is that
  a charged atom is judged by the right valence.  The recommended primary.
* ``permissive`` -- SemlaFlow's ``ALLOWED_VALENCIES`` (Irwin et al., 2024,
  ``semlaflow/util/metrics.py``) restricted to H, C, N, O, F, vendored here
  with attribution and no SemlaFlow dependency.  It is also more permissive
  on *neutral* atoms (C 3 or 4, N 2 or 3), so it moves the ceiling for two
  reasons at once and is kept only as an external reference.

Phase 5 also predicts bonds, which allows two distance-free checks:
:func:`bond_valence_consistency` (are the predicted bond orders chemically
coherent with the predicted elements and charges) and
:func:`bond_geometry_agreement` (does the bond head tell the same story as
the coordinates).

All functions take padded coordinates ``[B,N,3]`` in Å, integer atom classes
``[B,N]`` (``0..4 = H, C, N, O, F``) and a boolean ``atom_mask`` ``[B,N]``.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch

from evaluation.categorical_metrics import ATOM_SYMBOLS


VALENCES = (1, 4, 3, 2, 1)  # H, C, N, O, F (neutral)
MARGINS_PM = (10.0, 5.0, 3.0)  # single, double, triple

# Bond lengths in pm.  Pairs missing from the double/triple tables cannot
# form that bond order.
_SINGLE_PM = {
    ("H", "H"): 74, ("H", "C"): 109, ("H", "N"): 101, ("H", "O"): 96, ("H", "F"): 92,
    ("C", "C"): 154, ("C", "N"): 147, ("C", "O"): 143, ("C", "F"): 135,
    ("N", "N"): 145, ("N", "O"): 140, ("N", "F"): 136,
    ("O", "O"): 148, ("O", "F"): 142,
    ("F", "F"): 142,
}
_DOUBLE_PM = {("C", "C"): 134, ("C", "N"): 129, ("C", "O"): 120, ("N", "N"): 125, ("N", "O"): 121,
              ("O", "O"): 121}
_TRIPLE_PM = {("C", "C"): 120, ("C", "N"): 116, ("C", "O"): 113, ("N", "N"): 110}


def _symmetric(table: dict[tuple[str, str], float], margin_pm: float) -> torch.Tensor:
    k = len(ATOM_SYMBOLS)
    out = torch.zeros((k, k), dtype=torch.float64)
    for (a, b), length in table.items():
        i, j = ATOM_SYMBOLS.index(a), ATOM_SYMBOLS.index(b)
        out[i, j] = out[j, i] = (length + margin_pm) / 100.0
    return out


def bond_thresholds() -> torch.Tensor:
    """``[3,K,K]`` float64 distance thresholds in Å for orders 1, 2, 3; 0 where an order is impossible.

    For every pair the thresholds decrease with order, so the bond order of a
    pair at distance ``d`` is the number of thresholds above ``d``.
    """
    return torch.stack([
        _symmetric(_SINGLE_PM, MARGINS_PM[0]),
        _symmetric(_DOUBLE_PM, MARGINS_PM[1]),
        _symmetric(_TRIPLE_PM, MARGINS_PM[2]),
    ])


# Charge classes follow qm9_preprocessing.CHARGE_VALUES = (-1, 0, +1).
_NEUTRAL_CLASS = 1
_CHARGE_CLASS = {-1: 0, 0: 1, 1: 2}

# Allowed valences per element and formal charge.  A missing (element, charge)
# entry means "undefined", which is never stable.
VALENCE_TABLES: dict[str, dict[str, dict[int, Sequence[float]]]] = {
    "neutral": {symbol: {0: (valence,)} for symbol, valence in zip(ATOM_SYMBOLS, VALENCES)},
    "charge_aware": {
        "H": {0: (1,), 1: (0,), -1: (0,)},
        "C": {0: (4,), 1: (3,), -1: (3,)},
        "N": {0: (3,), 1: (4,), -1: (2,)},
        "O": {0: (2,), 1: (3,), -1: (1,)},
        "F": {0: (1,), -1: (0,)},
    },
    # SemlaFlow ALLOWED_VALENCIES (semla-flow/semlaflow/util/metrics.py:10-28), H/C/N/O/F only.
    "permissive": {
        "H": {0: (1,), 1: (0,), -1: (0,)},
        "C": {0: (3, 4), 1: (3,), -1: (3,)},
        "N": {0: (2, 3), 1: (2, 3, 4), -1: (2,)},
        "O": {0: (2,), 1: (3,), -1: (1,)},
        "F": {0: (1,), -1: (0,)},
    },
}
VALENCE_CONVENTIONS = {
    "neutral": "EDM (Hoogeboom et al., 2022) bond-length tables, margins 10/5/3 pm, neutral valences",
    "charge_aware": "EDM bond-length tables, margins 10/5/3 pm, exact neutral valences plus charged-atom "
                    "valences (N+ 4, N- 2, O+ 3, O- 1, C+/C- 3, H+/H- 0, F- 0; F+ undefined)",
    "permissive": "EDM bond-length tables, margins 10/5/3 pm, SemlaFlow ALLOWED_VALENCIES (H, C, N, O, F)",
}
_MAX_DOUBLED_VALENCE = 16  # valences are compared at twice their value so that aromatic 1.5 orders are exact


def _allowed_table(valences: str, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(allowed [K,3,V] bool, minimum [K,3], maximum [K,3])`` over *doubled* valences.

    ``minimum``/``maximum`` are ``-1`` where the (element, charge) state is undefined.
    """
    if valences not in VALENCE_TABLES:
        raise ValueError(f"valences must be one of {sorted(VALENCE_TABLES)}, got {valences!r}")
    table = VALENCE_TABLES[valences]
    allowed = torch.zeros((len(ATOM_SYMBOLS), 3, _MAX_DOUBLED_VALENCE + 1), dtype=torch.bool)
    minimum = torch.full((len(ATOM_SYMBOLS), 3), -1, dtype=torch.long)
    maximum = torch.full((len(ATOM_SYMBOLS), 3), -1, dtype=torch.long)
    for element, symbol in enumerate(ATOM_SYMBOLS):
        for charge, values in table.get(symbol, {}).items():
            doubled = [int(round(2 * value)) for value in values]
            allowed[element, _CHARGE_CLASS[charge], doubled] = True
            minimum[element, _CHARGE_CLASS[charge]] = min(doubled)
            maximum[element, _CHARGE_CLASS[charge]] = max(doubled)
    return allowed.to(device), minimum.to(device), maximum.to(device)


def _valence_check(doubled_valence: torch.Tensor, classes: torch.Tensor, charges: torch.Tensor | None,
                   atom_mask: torch.Tensor, valences: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(stable, over, under)`` per atom, ``[B,N]`` bool, from twice the bond-order sum."""
    if valences != "neutral" and charges is None:
        raise ValueError(f"the {valences!r} valence table needs formal charges; Phase 4 checkpoints have none, "
                         "use valences='neutral'")
    safe = classes.long().clamp(0, len(ATOM_SYMBOLS) - 1)
    if valences == "neutral" or charges is None:
        charge_class = torch.full_like(safe, _NEUTRAL_CLASS)
    else:
        if charges.shape != classes.shape:
            raise ValueError("charges must have shape [B,N]")
        real = charges[atom_mask]
        if real.numel() and bool(((real < 0) | (real > 2)).any()):
            raise ValueError("charge classes on real atoms must be in [0, 3)")
        charge_class = charges.long().clamp(0, 2)
    allowed, minimum, maximum = _allowed_table(valences, doubled_valence.device)
    index = doubled_valence.long().clamp(0, _MAX_DOUBLED_VALENCE)
    in_range = doubled_valence.long() <= _MAX_DOUBLED_VALENCE
    stable = allowed[safe, charge_class, index] & in_range & atom_mask
    low, high = minimum[safe, charge_class], maximum[safe, charge_class]
    defined = low >= 0
    over = defined & (doubled_valence.long() > high) & atom_mask
    under = defined & (doubled_valence.long() < low) & atom_mask
    return stable, over, under


def _validate(coords: torch.Tensor, classes: torch.Tensor, atom_mask: torch.Tensor) -> None:
    if coords.ndim != 3 or coords.shape[-1] != 3:
        raise ValueError("coords must have shape [B,N,3]")
    if classes.shape != coords.shape[:2] or atom_mask.shape != classes.shape or atom_mask.dtype != torch.bool:
        raise ValueError("classes and atom_mask must have shape [B,N], with a bool mask")
    real = classes[atom_mask]
    if real.numel() and bool(((real < 0) | (real >= len(ATOM_SYMBOLS))).any()):
        raise ValueError(f"classes on real atoms must be in [0, {len(ATOM_SYMBOLS)})")


def _pair_mask(atom_mask: torch.Tensor) -> torch.Tensor:
    n = atom_mask.shape[1]
    eye = torch.eye(n, dtype=torch.bool, device=atom_mask.device)
    return atom_mask[:, :, None] & atom_mask[:, None, :] & ~eye


def bond_orders(coords: torch.Tensor, classes: torch.Tensor, atom_mask: torch.Tensor) -> torch.Tensor:
    """``[B,N,N]`` int64 inferred bond orders (0-3); zero on the diagonal and on padding."""
    _validate(coords, classes, atom_mask)
    coords = coords.to(torch.float64)
    safe = classes.long().clamp(0, len(ATOM_SYMBOLS) - 1)
    distances = torch.cdist(coords, coords)
    thresholds = bond_thresholds().to(coords.device)[:, safe[:, :, None], safe[:, None, :]]
    orders = (distances[None] < thresholds).sum(dim=0)
    return orders * _pair_mask(atom_mask)


def _connected(adjacency: torch.Tensor, atom_mask: torch.Tensor) -> torch.Tensor:
    """``[B]`` bool: every real atom is reachable from the first real atom."""
    first = torch.argmax(atom_mask.long(), dim=1)
    reach = torch.zeros_like(atom_mask)
    reach[torch.arange(atom_mask.shape[0]), first] = True
    reach &= atom_mask
    for _ in range(atom_mask.shape[1]):
        grown = reach | (adjacency & reach[:, None, :]).any(dim=-1)
        if torch.equal(grown, reach):
            break
        reach = grown
    return (reach | ~atom_mask).all(dim=1)


def stability_summary(coords: torch.Tensor, classes: torch.Tensor, atom_mask: torch.Tensor, *,
                      charges: torch.Tensor | None = None, valences: str = "neutral") -> dict[str, Any]:
    """Atom and molecule stability, connectivity, valence errors and hydrogen parity.

    ``valences`` selects the table (module docstring); ``charges`` are charge
    classes ``[B,N]`` (``0, 1, 2`` = ``-1, 0, +1``) and are required by the
    ``charge_aware`` and ``permissive`` tables, ignored by ``neutral``.

    ``hydrogen_parity_rate`` is the fraction of molecules whose H + N + F count
    is even, a necessary condition for a neutral closed-shell molecule of
    these elements; it depends only on the composition.
    """
    orders = bond_orders(coords, classes, atom_mask)
    safe = classes.long().clamp(0, len(ATOM_SYMBOLS) - 1)
    valence = orders.sum(dim=-1)
    atoms = int(atom_mask.sum())
    stable_atom, over_valent, under_valent = _valence_check(2 * valence, classes, charges, atom_mask, valences)
    molecule_stable = (stable_atom | ~atom_mask).all(dim=1)
    connected = _connected(orders > 0, atom_mask)
    odd_valence_atoms = atom_mask & ((safe == 0) | (safe == 2) | (safe == 4))
    parity_ok = odd_valence_atoms.sum(dim=1) % 2 == 0
    hydrogen = (safe == 0) & atom_mask
    hh_bond = ((orders > 0) & hydrogen[:, :, None] & hydrogen[:, None, :]).any(dim=-1).any(dim=-1)
    molecules = atom_mask.shape[0]

    per_type: dict[str, Any] = {}
    for index, symbol in enumerate(ATOM_SYMBOLS):
        selected = atom_mask & (safe == index)
        count = int(selected.sum())
        if count == 0:
            per_type[symbol] = {"atoms": 0}
            continue
        histogram = torch.bincount(valence[selected], minlength=VALENCES[index] + 1)
        per_type[symbol] = {
            "atoms": count,
            "stable_fraction": float(stable_atom[selected].double().mean()),
            "bond_order_sum_histogram": {str(k): int(v) for k, v in enumerate(histogram.tolist()) if v},
        }

    return {
        "convention": VALENCE_CONVENTIONS[valences],
        "valences": valences,
        "molecules": molecules,
        "atoms": atoms,
        "atom_stability": int(stable_atom.sum()) / atoms,
        "molecule_stability": float(molecule_stable.double().mean()),
        "connected_rate": float(connected.double().mean()),
        "stable_and_connected_rate": float((molecule_stable & connected).double().mean()),
        "over_valent_atom_fraction": int(over_valent.sum()) / atoms,
        "under_valent_atom_fraction": int(under_valent.sum()) / atoms,
        "hydrogen_parity_rate": float(parity_ok.double().mean()),
        "hh_bond_rate": float(hh_bond.double().mean()),
        "per_type": per_type,
    }


def connectivity_rate(coords: torch.Tensor, atom_mask: torch.Tensor, threshold: float) -> float:
    """Fraction of molecules that form one fragment when atoms closer than ``threshold`` Å are joined.

    Ignores atom types, so it applies to coordinate-only samples too.
    """
    if not threshold > 0:
        raise ValueError("threshold must be positive")
    if coords.ndim != 3 or atom_mask.shape != coords.shape[:2] or atom_mask.dtype != torch.bool:
        raise ValueError("coords must be [B,N,3] with a bool [B,N] mask")
    coords = coords.to(torch.float64)
    adjacency = (torch.cdist(coords, coords) < threshold) & _pair_mask(atom_mask)
    return float(_connected(adjacency, atom_mask).double().mean())


def _pair_label(a: int, b: int) -> str:
    # Hill order: C, then H, then alphabetical.
    rank = {"C": 0, "H": 1}
    pair = sorted((ATOM_SYMBOLS[a], ATOM_SYMBOLS[b]), key=lambda s: (rank.get(s, 2), s))
    return "-".join(pair)


def pair_distance_summary(coords: torch.Tensor, classes: torch.Tensor, atom_mask: torch.Tensor,
                          cutoff: float = 2.0) -> dict[str, dict[str, float]]:
    """Median and quartiles of distances below ``cutoff`` Å for each element pair.

    Pooled distance histograms mix bond types with different lengths; this
    splits them, so a correct C-H peak with too wide a spread is visible.
    ``per_molecule`` is the mean number of such contacts per molecule.
    """
    _validate(coords, classes, atom_mask)
    coords = coords.to(torch.float64)
    safe = classes.long().clamp(0, len(ATOM_SYMBOLS) - 1)
    distances = torch.cdist(coords, coords)
    upper = torch.triu(torch.ones_like(distances[0], dtype=torch.bool), diagonal=1)
    close = _pair_mask(atom_mask) & upper & (distances < cutoff)
    first = safe[:, :, None].expand_as(distances)[close]
    second = safe[:, None, :].expand_as(distances)[close]
    values = distances[close]
    low, high = torch.minimum(first, second), torch.maximum(first, second)
    molecules = atom_mask.shape[0]
    out: dict[str, dict[str, float]] = {}
    quantiles = torch.tensor([0.25, 0.5, 0.75], dtype=torch.float64)
    for a in range(len(ATOM_SYMBOLS)):
        for b in range(a, len(ATOM_SYMBOLS)):
            selected = values[(low == a) & (high == b)]
            if selected.numel() == 0:
                continue
            q25, median, q75 = torch.quantile(selected, quantiles).tolist()
            out[_pair_label(a, b)] = {"count": int(selected.numel()), "per_molecule": selected.numel() / molecules,
                                      "q25": q25, "median": median, "q75": q75}
    return dict(sorted(out.items(), key=lambda item: -item[1]["count"]))


def stability_variants(coords: torch.Tensor, classes: torch.Tensor, atom_mask: torch.Tensor,
                       charges: torch.Tensor | None) -> dict[str, dict[str, Any]]:
    """All valence tables at once, keyed by variant; only ``neutral`` without charges."""
    names = ("neutral",) if charges is None else ("neutral", "charge_aware", "permissive")
    return {name: stability_summary(coords, classes, atom_mask, charges=charges, valences=name) for name in names}


# --------------------------------------------
# Phase 5: predicted-bond checks (no distances, no RDKit)
# --------------------------------------------

AROMATIC_BOND_ORDER = 1.5  # a convention, not a specified value (md/PHASE5_PLAN.md §14 item 5)


def _validate_bond_matrix(bonds: torch.Tensor, atom_mask: torch.Tensor) -> None:
    if bonds.ndim != 3 or bonds.shape[1] != bonds.shape[2] or atom_mask.shape != bonds.shape[:2]:
        raise ValueError("bonds must be [B,N,N] with a [B,N] atom_mask")
    pairs = _pair_mask(atom_mask)
    on_pairs = torch.where(pairs, bonds.long(), torch.zeros_like(bonds, dtype=torch.long))
    if not torch.equal(on_pairs, on_pairs.transpose(1, 2)):
        raise ValueError("bond class matrix must be symmetric on valid pairs")
    values = bonds[pairs]
    if values.numel() and bool(((values < 0) | (values > 4)).any()):
        raise ValueError("bond classes on valid pairs must be in [0, 5)")


def bond_valence_consistency(bonds: torch.Tensor, classes: torch.Tensor, charges: torch.Tensor | None,
                             atom_mask: torch.Tensor, *, valences: str = "charge_aware",
                             aromatic_order: float = AROMATIC_BOND_ORDER) -> dict[str, Any]:
    """Do the *predicted* bonds give each atom an allowed valence at its predicted charge?

    Bond classes ``SINGLE/DOUBLE/TRIPLE/AROMATIC`` count as ``1/2/3/aromatic_order``.
    No distances are used, so this separates "the bond head is chemically
    coherent" from "the geometry is precise".  With ``aromatic_order=1.5``,
    pyrrole-type ``[nH]`` and furan-type ``o`` atoms in an aromatic ring are
    counted as mis-valent, so real QM9 does not reach 1.0; report its value as
    the ceiling of this check.
    """
    _validate_bond_matrix(bonds, atom_mask)
    if not (2 * aromatic_order).is_integer():
        raise ValueError("aromatic_order must be a multiple of 0.5")
    order_x2 = torch.tensor([0, 2, 4, 6, int(2 * aromatic_order)], dtype=torch.long, device=bonds.device)
    pairs = _pair_mask(atom_mask)
    doubled = torch.where(pairs, order_x2[bonds.long().clamp(0, 4)], torch.zeros_like(bonds, dtype=torch.long))
    doubled_valence = doubled.sum(dim=-1)
    stable, over, under = _valence_check(doubled_valence, classes, charges, atom_mask, valences)
    atoms = int(atom_mask.sum())
    molecule_ok = (stable | ~atom_mask).all(dim=1)
    connected = _connected((bonds > 0) & pairs, atom_mask)
    return {
        "convention": f"predicted bond orders SINGLE/DOUBLE/TRIPLE/AROMATIC = 1/2/3/{aromatic_order:g}; "
                      f"{valences} valence table",
        "valences": valences,
        "aromatic_order": aromatic_order,
        "atoms": atoms,
        "atom_valence_ok": int(stable.sum()) / atoms,
        "molecule_valence_ok": float(molecule_ok.double().mean()),
        "over_valent_atom_fraction": int(over.sum()) / atoms,
        "under_valent_atom_fraction": int(under.sum()) / atoms,
        "connected_rate": float(connected.double().mean()),
        "valence_ok_and_connected_rate": float((molecule_ok & connected).double().mean()),
    }


def bond_geometry_agreement(bonds: torch.Tensor, coords: torch.Tensor, classes: torch.Tensor,
                            atom_mask: torch.Tensor) -> dict[str, Any]:
    """Agreement of the predicted bond graph with the distance-inferred one (:func:`bond_orders`).

    Over canonical valid pairs: ``edge_precision`` is the share of predicted
    bonds that the geometry also bonds, ``edge_recall`` the share of
    geometric bonds the head predicts, and ``order_agreement`` the share of
    pairs both call bonded whose orders match (aromatic predictions are
    excluded from it, having no distance order).  At Phase 4's geometric
    precision low agreement is expected and is not evidence against the
    bond head (``md/PHASE5_PLAN.md`` §12.3).
    """
    _validate_bond_matrix(bonds, atom_mask)
    geometric = bond_orders(coords, classes, atom_mask)
    n = atom_mask.shape[1]
    upper = _pair_mask(atom_mask) & torch.ones((n, n), dtype=torch.bool, device=atom_mask.device).triu(1)[None]
    predicted = bonds.long()[upper]
    inferred = geometric[upper].to(predicted.device)
    predicted_bonded, inferred_bonded = predicted > 0, inferred > 0
    both = predicted_bonded & inferred_bonded
    comparable = both & (predicted <= 3)
    return {
        "pairs": int(upper.sum()),
        "predicted_bonds": int(predicted_bonded.sum()),
        "geometric_bonds": int(inferred_bonded.sum()),
        "edge_precision": int(both.sum()) / max(int(predicted_bonded.sum()), 1),
        "edge_recall": int(both.sum()) / max(int(inferred_bonded.sum()), 1),
        "order_agreement": int((comparable & (predicted == inferred)).sum()) / max(int(comparable.sum()), 1),
        "molecules_with_identical_graph": float(
            ((bonds.long() > 0) == (geometric.to(bonds.device) > 0)).logical_or(~_pair_mask(atom_mask))
            .flatten(1).all(dim=1).double().mean()
        ),
    }


__all__ = [
    "AROMATIC_BOND_ORDER",
    "MARGINS_PM",
    "VALENCES",
    "VALENCE_CONVENTIONS",
    "VALENCE_TABLES",
    "bond_geometry_agreement",
    "bond_orders",
    "bond_thresholds",
    "bond_valence_consistency",
    "connectivity_rate",
    "pair_distance_summary",
    "stability_summary",
    "stability_variants",
]
