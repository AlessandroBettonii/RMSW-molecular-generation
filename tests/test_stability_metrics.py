"""Distance-based stability (EDM convention): bond orders, valence, connectivity."""

from __future__ import annotations

import math
import unittest

import torch

from evaluation.stability_metrics import (
    _DOUBLE_PM,
    _SINGLE_PM,
    _TRIPLE_PM,
    MARGINS_PM,
    bond_orders,
    bond_thresholds,
    connectivity_rate,
    pair_distance_summary,
    stability_summary,
)

H, C, N, O, F = range(5)
SYMBOLS = "HCNOF"


def _lookup(table, a, b):
    return table.get((a, b), table.get((b, a)))


def _scalar_order(a: str, b: str, distance_angstrom: float) -> int:
    """Direct transcription of EDM's ``get_bond_order`` for one pair."""
    d = 100.0 * distance_angstrom
    if d >= _lookup(_SINGLE_PM, a, b) + MARGINS_PM[0]:
        return 0
    double = _lookup(_DOUBLE_PM, a, b)
    if double is None or d >= double + MARGINS_PM[1]:
        return 1
    triple = _lookup(_TRIPLE_PM, a, b)
    if triple is None or d >= triple + MARGINS_PM[2]:
        return 2
    return 3


def _batch(molecules):
    """Pad a list of (coords [n,3], classes [n]) into [B,N,...] tensors."""
    width = max(len(classes) for _, classes in molecules)
    coords = torch.zeros((len(molecules), width, 3), dtype=torch.float64)
    classes = torch.zeros((len(molecules), width), dtype=torch.long)
    mask = torch.zeros((len(molecules), width), dtype=torch.bool)
    for index, (x, t) in enumerate(molecules):
        coords[index, : len(t)] = torch.as_tensor(x, dtype=torch.float64)
        classes[index, : len(t)] = torch.as_tensor(t)
        mask[index, : len(t)] = True
    return coords, classes, mask


def _methane(ch: float = 1.09):
    s = ch / math.sqrt(3.0)
    return ([[0, 0, 0], [s, s, s], [s, -s, -s], [-s, s, -s], [-s, -s, s]], [C, H, H, H, H])


def _ethyne():
    # H-C#C-H on a line: C#C 1.20 A, C-H 1.06 A.
    return ([[-1.66, 0, 0], [-0.60, 0, 0], [0.60, 0, 0], [1.66, 0, 0]], [H, C, C, H])


class BondOrderTests(unittest.TestCase):
    def test_vectorized_orders_match_the_scalar_rule(self) -> None:
        generator = torch.Generator().manual_seed(0)
        for a in range(5):
            for b in range(5):
                for d in (torch.rand(200, generator=generator, dtype=torch.float64) * 1.2 + 0.8).tolist():
                    coords = torch.tensor([[[0.0, 0.0, 0.0], [d, 0.0, 0.0]]], dtype=torch.float64)
                    classes = torch.tensor([[a, b]])
                    order = int(bond_orders(coords, classes, torch.ones((1, 2), dtype=torch.bool))[0, 0, 1])
                    self.assertEqual(order, _scalar_order(SYMBOLS[a], SYMBOLS[b], d), (a, b, d))

    def test_thresholds_decrease_with_order(self) -> None:
        single, double, triple = bond_thresholds()
        self.assertTrue(bool(((double == 0) | (double < single)).all()))
        self.assertTrue(bool(((triple == 0) | ((triple < double) & (double > 0))).all()))
        self.assertTrue(torch.equal(single, single.T))

    def test_carbon_pair_orders(self) -> None:
        for distance, expected in ((1.54, 1), (1.34, 2), (1.20, 3), (1.70, 0)):
            coords = torch.tensor([[[0.0, 0.0, 0.0], [distance, 0.0, 0.0]]], dtype=torch.float64)
            orders = bond_orders(coords, torch.tensor([[C, C]]), torch.ones((1, 2), dtype=torch.bool))
            self.assertEqual(int(orders[0, 0, 1]), expected, distance)

    def test_padding_and_diagonal_are_zero(self) -> None:
        coords, classes, mask = _batch([_methane(), ([[0, 0, 0], [1.09, 0, 0]], [C, H])])
        orders = bond_orders(coords, classes, mask)
        self.assertTrue(bool((orders.diagonal(dim1=1, dim2=2) == 0).all()))
        self.assertTrue(bool((orders[1, 2:] == 0).all()) and bool((orders[1, :, 2:] == 0).all()))


class StabilityTests(unittest.TestCase):
    def test_methane_and_ethyne_are_stable(self) -> None:
        summary = stability_summary(*_batch([_methane(), _ethyne()]))
        self.assertEqual(summary["atom_stability"], 1.0)
        self.assertEqual(summary["molecule_stability"], 1.0)
        self.assertEqual(summary["connected_rate"], 1.0)
        self.assertEqual(summary["hydrogen_parity_rate"], 1.0)
        self.assertEqual(summary["hh_bond_rate"], 0.0)

    def test_one_stretched_bond_breaks_the_molecule(self) -> None:
        x, t = _methane()
        x[1] = [v * 1.4 / 1.09 for v in x[1]]  # one C-H at 1.40 A
        summary = stability_summary(*_batch([(x, t)]))
        self.assertAlmostEqual(summary["atom_stability"], 3 / 5)
        self.assertEqual(summary["molecule_stability"], 0.0)
        self.assertEqual(summary["connected_rate"], 0.0)
        self.assertAlmostEqual(summary["under_valent_atom_fraction"], 2 / 5)
        self.assertEqual(summary["per_type"]["C"]["bond_order_sum_histogram"], {"3": 1})

    def test_hydrogen_parity_follows_composition(self) -> None:
        methyl = ([[0, 0, 0], [1.09, 0, 0], [-0.5, 0.9, 0], [-0.5, -0.9, 0]], [C, H, H, H])
        summary = stability_summary(*_batch([methyl, _methane()]))
        self.assertEqual(summary["hydrogen_parity_rate"], 0.5)

    def test_h_h_contact_is_reported(self) -> None:
        summary = stability_summary(*_batch([([[0, 0, 0], [0.74, 0, 0]], [H, H])]))
        self.assertEqual(summary["hh_bond_rate"], 1.0)
        self.assertEqual(summary["molecule_stability"], 1.0)  # H2 is valence-correct

    def test_rejects_bad_shapes(self) -> None:
        coords, classes, mask = _batch([_methane()])
        with self.assertRaises(ValueError):
            stability_summary(coords[0], classes, mask)
        with self.assertRaises(ValueError):
            stability_summary(coords, classes, mask.long())


class ConnectivityTests(unittest.TestCase):
    def test_two_fragments_are_not_connected(self) -> None:
        x, t = _methane()
        far = [[v[0] + 10.0, v[1], v[2]] for v in x]
        coords, _, mask = _batch([(x + far, t + t), (x, t)])
        self.assertEqual(connectivity_rate(coords, mask, 1.6), 0.5)
        self.assertEqual(connectivity_rate(coords, mask, 20.0), 1.0)


class PairDistanceTests(unittest.TestCase):
    def test_reports_each_pair_in_hill_order(self) -> None:
        summary = pair_distance_summary(*_batch([_methane(), _ethyne()]))
        self.assertEqual(summary["C-H"]["count"], 6)
        self.assertAlmostEqual(summary["C-H"]["per_molecule"], 3.0)
        self.assertAlmostEqual(summary["C-C"]["median"], 1.20, places=6)
        self.assertNotIn("H-C", summary)
        self.assertIn("H-H", summary)  # geminal H...H in methane at ~1.78 A


if __name__ == "__main__":
    unittest.main()
