"""Atom-type distribution, diversity and type-geometry statistics."""

from __future__ import annotations

import unittest

import torch

from evaluation.categorical_metrics import (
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


if __name__ == "__main__":
    unittest.main()
