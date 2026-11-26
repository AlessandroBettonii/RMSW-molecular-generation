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
    bond_geometry_agreement,
    bond_valence_consistency,
    pair_distance_summary,
    stability_summary,
    stability_variants,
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



NEGATIVE, NEUTRAL, POSITIVE = range(3)  # charge classes (qm9_preprocessing.CHARGE_VALUES order)


def _tetrahedral(centre: int, bond: float):
    s = bond / math.sqrt(3.0)
    return ([[0, 0, 0], [s, s, s], [s, -s, -s], [-s, s, -s], [-s, -s, s]], [centre, H, H, H, H])


def _methyl(ch: float = 1.09):
    # Planar CH3: three bonds on carbon, H-H 1.89 Å (unbonded).
    angles = [0.0, 2 * math.pi / 3, 4 * math.pi / 3]
    return ([[0, 0, 0]] + [[ch * math.cos(a), ch * math.sin(a), 0.0] for a in angles], [C, H, H, H])


def _aromatic_ring(ring_size: int, hetero: int):
    """Classes, neutral charges and a bond matrix: a ring of aromatic bonds, one H on every ring carbon."""
    classes = [hetero] + [C] * (ring_size - 1)
    edges = [(i, (i + 1) % ring_size, 4) for i in range(ring_size)]
    for carbon in range(1, ring_size):
        classes.append(H)
        edges.append((carbon, len(classes) - 1, 1))
    n = len(classes)
    bonds = torch.zeros((1, n, n), dtype=torch.long)
    for i, j, order in edges:
        bonds[0, i, j] = bonds[0, j, i] = order
    return (torch.tensor([classes]), torch.full((1, n), NEUTRAL), torch.ones((1, n), dtype=torch.bool), bonds)


class ChargeAwareStabilityTests(unittest.TestCase):
    def test_ammonium_is_stable_only_when_its_charge_is_read(self) -> None:
        coords, classes, mask = _batch([_tetrahedral(N, 1.01)])
        charges = torch.tensor([[POSITIVE, NEUTRAL, NEUTRAL, NEUTRAL, NEUTRAL]])
        neutral = stability_summary(coords, classes, mask)
        aware = stability_summary(coords, classes, mask, charges=charges, valences="charge_aware")
        self.assertEqual(neutral["molecule_stability"], 0.0)
        self.assertEqual(neutral["per_type"]["N"]["stable_fraction"], 0.0)
        self.assertEqual(aware["molecule_stability"], 1.0)
        self.assertEqual(aware["over_valent_atom_fraction"], 0.0)
        # A neutral-labelled N with four bonds stays over-valent under the charge-aware table.
        unlabelled = stability_summary(coords, classes, mask, charges=torch.full_like(charges, NEUTRAL),
                                       valences="charge_aware")
        self.assertEqual(unlabelled["molecule_stability"], 0.0)
        self.assertEqual(unlabelled["over_valent_atom_fraction"], 1 / 5)

    def test_the_neutral_variant_ignores_charges_and_is_unchanged(self) -> None:
        coords, classes, mask = _batch([_tetrahedral(N, 1.01), _methane(), _methyl()])
        charges = torch.randint(0, 3, classes.shape, generator=torch.Generator().manual_seed(0))
        self.assertEqual(stability_summary(coords, classes, mask),
                         stability_summary(coords, classes, mask, charges=charges, valences="neutral"))

    def test_permissive_also_relaxes_neutral_atoms(self) -> None:
        coords, classes, mask = _batch([_methyl()])
        charges = torch.full(classes.shape, NEUTRAL)
        self.assertEqual(stability_summary(coords, classes, mask, charges=charges,
                                           valences="charge_aware")["molecule_stability"], 0.0)
        self.assertEqual(stability_summary(coords, classes, mask, charges=charges,
                                           valences="permissive")["molecule_stability"], 1.0)

    def test_variants_are_returned_together_and_charge_tables_need_charges(self) -> None:
        coords, classes, mask = _batch([_methane()])
        with self.assertRaisesRegex(ValueError, "charges"):
            stability_summary(coords, classes, mask, valences="charge_aware")
        with self.assertRaises(ValueError):
            stability_summary(coords, classes, mask, valences="unknown")
        self.assertEqual(set(stability_variants(coords, classes, mask, None)), {"neutral"})
        variants = stability_variants(coords, classes, mask, torch.full(classes.shape, NEUTRAL))
        self.assertEqual(set(variants), {"neutral", "charge_aware", "permissive"})
        self.assertEqual(variants["charge_aware"]["valences"], "charge_aware")
        self.assertIn("charged-atom", variants["charge_aware"]["convention"])


class PredictedBondCheckTests(unittest.TestCase):
    def test_pyridine_passes_and_furan_fails_under_the_aromatic_1_5_convention(self) -> None:
        classes, charges, mask, bonds = _aromatic_ring(6, N)
        pyridine = bond_valence_consistency(bonds, classes, charges, mask)
        self.assertEqual((pyridine["atom_valence_ok"], pyridine["molecule_valence_ok"]), (1.0, 1.0))
        self.assertEqual(pyridine["connected_rate"], 1.0)
        classes, charges, mask, bonds = _aromatic_ring(5, O)
        furan = bond_valence_consistency(bonds, classes, charges, mask)
        self.assertEqual(furan["molecule_valence_ok"], 0.0)
        self.assertAlmostEqual(furan["atom_valence_ok"], 8 / 9)  # only the O: 1.5 + 1.5 = 3 != 2
        self.assertAlmostEqual(furan["over_valent_atom_fraction"], 1 / 9)

    def test_asymmetric_predicted_bonds_are_rejected(self) -> None:
        classes, charges, mask, bonds = _aromatic_ring(6, N)
        bonds[0, 0, 1] = 1
        with self.assertRaises(ValueError):
            bond_valence_consistency(bonds, classes, charges, mask)

    def test_bond_geometry_agreement_on_real_geometry(self) -> None:
        coords, classes, mask = _batch([_methane()])
        bonds = torch.zeros((1, 5, 5), dtype=torch.long)
        bonds[0, 0, 1:] = bonds[0, 1:, 0] = 1
        agreement = bond_geometry_agreement(bonds, coords, classes, mask)
        self.assertEqual((agreement["edge_precision"], agreement["edge_recall"], agreement["order_agreement"]),
                         (1.0, 1.0, 1.0))
        self.assertEqual(agreement["molecules_with_identical_graph"], 1.0)
        bonds[0, 0, 4] = bonds[0, 4, 0] = 0
        missing = bond_geometry_agreement(bonds, coords, classes, mask)
        self.assertEqual((missing["edge_precision"], missing["edge_recall"]), (1.0, 0.75))
        self.assertEqual(missing["molecules_with_identical_graph"], 0.0)


if __name__ == "__main__":
    unittest.main()
