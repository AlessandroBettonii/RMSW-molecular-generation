"""Distance-based chemical stability of generated molecules (EDM convention).

Bond orders are inferred from interatomic distances with the bond-length
tables and margins used by EDM (Hoogeboom et al., 2022) for QM9: a pair is
bonded with order 1, 2 or 3 if its distance is below the tabulated single,
double or triple bond length plus a margin of 10, 5 or 3 pm.  An atom is
*stable* if the sum of its bond orders equals its neutral valence
(H 1, C 4, N 3, O 2, F 1); a molecule is stable if every atom is.

The metric needs only coordinates and atom types, so it applies to Phase 4
samples, which have neither bonds nor charges.  It counts formally charged
atoms as unstable, which is why real QM9 scores about 0.95, not 1.0.

All functions take padded coordinates ``[B,N,3]`` in Å, integer atom classes
``[B,N]`` (``0..4 = H, C, N, O, F``) and a boolean ``atom_mask`` ``[B,N]``.
"""

from __future__ import annotations

from typing import Any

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


def stability_summary(coords: torch.Tensor, classes: torch.Tensor, atom_mask: torch.Tensor) -> dict[str, Any]:
    """Atom and molecule stability, connectivity, valence errors and hydrogen parity.

    ``hydrogen_parity_rate`` is the fraction of molecules whose H + N + F count
    is even, a necessary condition for a neutral closed-shell molecule of
    these elements; it depends only on the composition.
    """
    orders = bond_orders(coords, classes, atom_mask)
    safe = classes.long().clamp(0, len(ATOM_SYMBOLS) - 1)
    valence = orders.sum(dim=-1)
    expected = torch.tensor(VALENCES, dtype=torch.long, device=classes.device)[safe]
    atoms = int(atom_mask.sum())
    stable_atom = (valence == expected) & atom_mask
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
        "convention": "EDM (Hoogeboom et al., 2022) bond-length tables, margins 10/5/3 pm, neutral valences",
        "molecules": molecules,
        "atoms": atoms,
        "atom_stability": int(stable_atom.sum()) / atoms,
        "molecule_stability": float(molecule_stable.double().mean()),
        "connected_rate": float(connected.double().mean()),
        "stable_and_connected_rate": float((molecule_stable & connected).double().mean()),
        "over_valent_atom_fraction": int(((valence > expected) & atom_mask).sum()) / atoms,
        "under_valent_atom_fraction": int(((valence < expected) & atom_mask).sum()) / atoms,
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
