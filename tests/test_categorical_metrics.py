"""Atom-type distribution, diversity and type-geometry statistics."""

from __future__ import annotations

import math
import unittest

import torch

from evaluation.categorical_metrics import (
    BOND_SYMBOLS,
    CHARGE_SYMBOLS,
    bond_class_counts,
    bond_summary,
    bonded_frequencies,
    charge_element_breakdown,
    charge_summary,
    entropy,
    recall_precision,
    upper_valid_pairs,
    class_counts,
    composition_string,
    diversity_summary,
    frequencies,
    margin_summary,
    molecule_compositions,
    total_variation,
    type_conditioned_neighbours,
)

H, C, N, O, F = range(5)


class CategoricalMetricTests(unittest.TestCase):
    def setUp(self) -> None:
        self.classes = torch.tensor([[C, H, H, H, H], [O, H, H, 0, 0], [H, H, O, 0, 0], [C, H, H, H, H]])
        self.mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0], [1, 1, 1, 0, 0], [1, 1, 1, 1, 1]]).bool()

    def test_counts_frequencies_and_tv(self) -> None:
        counts = class_counts(self.classes, self.mask)
        self.assertEqual(counts.tolist(), [12, 2, 0, 2, 0])
        p = frequencies(counts)
        self.assertAlmostEqual(float(p.sum()), 1.0)
        self.assertAlmostEqual(total_variation(p, p), 0.0)
        self.assertAlmostEqual(total_variation(torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])), 1.0)
        with self.assertRaises(ValueError):
            class_counts(torch.tensor([[7]]), torch.tensor([[True]]))

    def test_hill_order(self) -> None:
        self.assertEqual(composition_string([4, 1, 0, 0, 0]), "CH4")
        self.assertEqual(composition_string([2, 0, 0, 1, 0]), "H2O")
        self.assertEqual(composition_string([3, 0, 1, 0, 0]), "H3N")
        self.assertEqual(composition_string([5, 2, 1, 1, 1]), "C2H5FNO")
        self.assertEqual(molecule_compositions(self.classes, self.mask), ["CH4", "H2O", "H2O", "CH4"])

    def test_diversity_counts_order_free_compositions(self) -> None:
        summary = diversity_summary(self.classes, self.mask)
        self.assertEqual(summary["samples"], 4)
        self.assertEqual(summary["distinct_sequences"], 3)  # OHH and HHO differ only in order
        self.assertEqual(summary["distinct_compositions"], 2)
        self.assertEqual(summary["duplicate_composition_samples"], 2)
        self.assertEqual(summary["modal_composition_share"], 0.5)
        # Each count has a single formula: all variation is the size itself.
        self.assertEqual(summary["within_count_modal_share"], 1.0)
        self.assertEqual(summary["excess_distinct_compositions"], 0)
        self.assertEqual(summary["per_count"][3]["distinct_compositions"], 1)
        self.assertEqual(summary["per_count"][5]["modal_composition"], "CH4")

    def test_margin_summary_counts_near_ties(self) -> None:
        margin = torch.tensor([[0.5, 1e-5, 0.3], [2e-4, 0.0, 0.9]])
        mask = torch.tensor([[True, True, True], [True, False, True]])
        summary = margin_summary(margin, mask, tie_tolerance=1e-3)
        self.assertEqual(summary["variables"], 5)
        self.assertEqual(summary["near_ties"], 2)
        self.assertAlmostEqual(summary["min"], 1e-5)

    def test_type_conditioned_neighbours_on_a_methane_like_cloud(self) -> None:
        d = 1.09
        tetra = torch.tensor([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=torch.float64)
        coords = torch.cat((torch.zeros(1, 3, dtype=torch.float64), tetra / tetra.norm(dim=1, keepdim=True) * d))
        stats = type_conditioned_neighbours(coords[None], torch.tensor([[C, H, H, H, H]]),
                                            torch.ones(1, 5, dtype=torch.bool))
        self.assertEqual(stats["H"]["atoms"], 4)
        self.assertAlmostEqual(stats["H"]["nn_distance_median"], d, places=6)
        self.assertEqual(stats["H"]["nn_type_fraction"]["C"], 1.0)
        self.assertAlmostEqual(stats["C"]["nn_distance_median"], d, places=6)
        self.assertEqual(stats["N"], {"atoms": 0})


class ChargeAndBondMetricTests(unittest.TestCase):
    def setUp(self) -> None:
        # Molecule 0: 3 atoms with garbage (4) on the diagonal; molecule 1: 2 atoms + padding.
        self.mask = torch.tensor([[True, True, True], [True, True, False]])
        self.bonds = torch.tensor([[[4, 1, 2], [1, 4, 0], [2, 0, 4]],
                                   [[0, 3, 0], [3, 0, 0], [0, 0, 0]]])

    def test_bond_counts_use_each_canonical_pair_once(self) -> None:
        self.assertEqual(int(upper_valid_pairs(self.mask).sum()), 3 + 1)
        self.assertEqual(bond_class_counts(self.bonds, self.mask).tolist(), [1, 1, 1, 1, 0])

    def test_bonded_only_frequencies_and_the_summary(self) -> None:
        bonded = bonded_frequencies(torch.tensor([10, 2, 1, 1, 0]))
        self.assertEqual(bonded.tolist(), [0.5, 0.25, 0.25, 0.0])
        self.assertIsNone(bonded_frequencies(torch.tensor([5, 0, 0, 0, 0])))
        summary = bond_summary(self.bonds, self.mask)
        self.assertEqual(summary["pairs"], 4)
        self.assertEqual(summary["bonded_pairs_per_molecule"], 3 / 2)
        self.assertEqual(summary["molecules_with_triple_bond"], 0.5)
        self.assertEqual(summary["molecules_with_aromatic_bond"], 0.0)  # the diagonal 4s never count
        self.assertEqual(set(summary["frequencies_all_pairs"]), set(BOND_SYMBOLS))

    def test_charge_breakdown_by_element_and_summary(self) -> None:
        types = torch.tensor([[N, N, C, O], [N, H, H, H]])
        charges = torch.tensor([[2, 0, 2, 1], [1, 1, 1, 0]])  # classes: 0 = -1, 1 = 0, 2 = +1
        mask = torch.tensor([[True, True, True, True], [True, True, True, False]])
        self.assertEqual(charge_element_breakdown(types, charges, mask), {"N+": 1, "N-": 1, "C+": 1})
        summary = charge_summary(types, charges, mask)
        self.assertEqual(set(summary["frequencies"]), set(CHARGE_SYMBOLS))
        self.assertEqual(summary["molecules_with_a_charged_atom"], 0.5)
        self.assertEqual(summary["net_charge_zero_rate"], 0.5)  # +1 -1 +1 = +1; second molecule neutral

    def test_recall_precision_and_entropy(self) -> None:
        predicted = torch.tensor([0, 0, 1, 1, 0])
        labels = torch.tensor([0, 1, 1, 1, 2])
        result = recall_precision(predicted, labels, torch.ones(5, dtype=torch.bool), ("a", "b", "c"))
        self.assertEqual(result["a"], {"support": 1, "predicted": 3, "recall": 1.0, "precision": 1 / 3})
        self.assertEqual(result["b"]["recall"], 2 / 3)
        self.assertEqual(result["c"], {"support": 1, "predicted": 0, "recall": 0.0, "precision": None})
        self.assertAlmostEqual(entropy(torch.tensor([0.5, 0.5, 0.0])), math.log(2))

    def test_margin_summary_on_bond_margins_counts_upper_pairs(self) -> None:
        margin = torch.rand(2, 3, 3, generator=torch.Generator().manual_seed(0))
        summary = margin_summary(margin, upper_valid_pairs(self.mask))
        self.assertEqual(summary["variables"], 4)


if __name__ == "__main__":
    unittest.main()
