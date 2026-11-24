"""Tests for the centered coordinate-flow path."""

from __future__ import annotations

import unittest

import torch

from flows.coordinate_flow import (
    interpolate_coordinates,
    sample_gaussian_noise,
    target_velocity,
)
from qm9_preprocessing import preprocess_coordinates


class CoordinateFlowTests(unittest.TestCase):
    def test_preprocessed_qm9_coordinates_and_sampled_noise_need_no_recentring(self) -> None:
        raw = torch.tensor(
            [[1.0, -2.0, 0.5], [3.0, 1.0, -1.5], [-2.0, 0.0, 2.0]],
            dtype=torch.float32,
        )
        prepared, _ = preprocess_coordinates(raw, training=False)

        # Batch one preprocessed molecule with two padded atom slots.
        atom_mask = torch.tensor([[True, True, True, False, False]])
        clean_coords = torch.zeros((1, 5, 3), dtype=torch.float32)
        clean_coords[0, :3] = prepared
        generator = torch.Generator().manual_seed(17)
        noise = sample_gaussian_noise(atom_mask, generator=generator)

        self.assertTrue(torch.allclose(clean_coords.sum(dim=1), torch.zeros((1, 3)), atol=1e-6))
        self.assertTrue(torch.allclose(noise.sum(dim=1), torch.zeros((1, 3)), atol=1e-6))

        time = torch.tensor([0.35])
        expected_path = (
            (1.0 - time[:, None, None]) * noise + time[:, None, None] * clean_coords
        ) * atom_mask.unsqueeze(-1)
        expected_velocity = (clean_coords - noise) * atom_mask.unsqueeze(-1)

        actual_path = interpolate_coordinates(noise, clean_coords, time, atom_mask)
        actual_velocity = target_velocity(noise, clean_coords, atom_mask)

        self.assertTrue(torch.allclose(actual_path, expected_path))
        self.assertTrue(torch.allclose(actual_velocity, expected_velocity))
        self.assertFalse(bool(actual_path[~atom_mask].any()))
        self.assertFalse(bool(actual_velocity[~atom_mask].any()))


if __name__ == "__main__":
    unittest.main()
