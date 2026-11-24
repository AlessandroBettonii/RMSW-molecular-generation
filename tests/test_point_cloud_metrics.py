"""Point-cloud metrics on hand-constructed geometries with known answers."""

from __future__ import annotations

import math
import unittest

import torch

from evaluation.point_cloud_metrics import (
    GeometryCheckConfig,
    center_residual,
    compare_to_reference,
    nearest_neighbour_distances,
    pair_distance_values,
    point_cloud_statistics,
    radius_of_gyration,
    strip_raw,
)


def _triangle(side: float) -> torch.Tensor:
    """Centered equilateral triangle in the xy-plane."""
    r = side / math.sqrt(3.0)
    angles = torch.tensor([0.0, 2 * math.pi / 3, 4 * math.pi / 3], dtype=torch.float64)
    return torch.stack((r * torch.cos(angles), r * torch.sin(angles), torch.zeros(3, dtype=torch.float64)), -1)


class PointCloudMetricTests(unittest.TestCase):
    def setUp(self) -> None:
        # Molecule 0: triangle (1.5 Å) padded to 5 slots with junk; molecule 1: 5-atom line.
        self.coords = torch.zeros(2, 5, 3, dtype=torch.float64)
        self.coords[0, :3] = _triangle(1.5)
        self.coords[0, 3:] = 99.0  # padding must be ignored
        line = torch.arange(5, dtype=torch.float64) * 1.2
        self.coords[1, :, 0] = line - line.mean()
        self.mask = torch.tensor([[True, True, True, False, False], [True] * 5])

    def test_distances(self) -> None:
        pairs = pair_distance_values(self.coords, self.mask)
        self.assertEqual(pairs.numel(), 3 + 10)  # each unordered pair once
        self.assertTrue(torch.allclose(pairs[:3], torch.full((3,), 1.5, dtype=torch.float64)))
        nearest = nearest_neighbour_distances(self.coords, self.mask)
        self.assertEqual(nearest.numel(), 8)
        self.assertTrue(torch.allclose(nearest[:3], torch.full((3,), 1.5, dtype=torch.float64)))
        self.assertTrue(torch.allclose(nearest[3:], torch.full((5,), 1.2, dtype=torch.float64)))

    def test_radius_of_gyration_and_centering(self) -> None:
        rg = radius_of_gyration(self.coords, self.mask)
        self.assertAlmostEqual(rg[0].item(), 1.5 / math.sqrt(3.0), places=10)
        self.assertAlmostEqual(rg[1].item(), 1.2 * math.sqrt(2.0), places=10)  # sqrt(mean of 4,1,0,1,4)*1.2
        self.assertTrue(torch.allclose(center_residual(self.coords, self.mask), torch.zeros(2, dtype=torch.float64)))

    def test_checks_flag_overlap_isolation_and_nonfinite(self) -> None:
        coords = torch.cat((self.coords, self.coords[1:].clone(), self.coords[1:].clone()))
        mask = torch.cat((self.mask, self.mask[1:], self.mask[1:]))
        coords[2, 1] = coords[2, 0] + 0.1      # overlap in molecule 2
        coords[2] -= coords[2].mean(0)          # keep it centered
        coords[3, 0, 1] = math.nan              # non-finite molecule 3
        stats = point_cloud_statistics(coords, mask, GeometryCheckConfig())
        self.assertEqual(stats["attempted"], 4)
        self.assertEqual(stats["finite"], 3)
        self.assertAlmostEqual(stats["checks"]["no_overlap_rate"], 2 / 4)
        self.assertAlmostEqual(stats["checks"]["all_pass_rate"], 2 / 4)

        far = self.coords.clone()
        far[1, 0, 0] -= 5.0                      # first atom of the line drifts away
        far[1] -= far[1].mean(0)
        stats = point_cloud_statistics(far, self.mask)
        self.assertAlmostEqual(stats["checks"]["no_isolated_atom_rate"], 0.5)

    def test_identical_sets_have_zero_distance(self) -> None:
        a = point_cloud_statistics(self.coords, self.mask)
        b = point_cloud_statistics(self.coords.clone(), self.mask.clone())
        comparison = compare_to_reference(a, b)
        self.assertAlmostEqual(comparison["pair_distance"]["wasserstein_1"], 0.0)
        self.assertAlmostEqual(comparison["nearest_neighbour_distance"]["total_variation"], 0.0)
        self.assertAlmostEqual(comparison["radius_of_gyration_count_weighted_abs_difference"], 0.0)
        self.assertNotIn("_raw", strip_raw(a))

    def test_scaled_geometry_shifts_distances(self) -> None:
        a = point_cloud_statistics(self.coords, self.mask)
        b = point_cloud_statistics(self.coords * 2.0, self.mask)
        comparison = compare_to_reference(b, a)
        self.assertGreater(comparison["pair_distance"]["mean_difference"], 0.0)
        self.assertAlmostEqual(comparison["radius_of_gyration_by_count"]["3"]["difference"],
                               1.5 / math.sqrt(3.0), places=10)


if __name__ == "__main__":
    unittest.main()
