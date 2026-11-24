"""Tests for the coordinate Euler sampler and the empirical count prior."""

from __future__ import annotations

from types import SimpleNamespace
import unittest

import torch
from torch import nn

from flows.atom_count_prior import EmpiricalCountPrior
from flows.sampler import EulerSamplerConfig, sample_coordinates
from models.molecular_generator import EGNNConfig, MolecularGenerator


class _LinearVelocityModel(nn.Module):
    """Stub returning ``v = -rate * x``; Euler gives ``x0 * (1 - rate*dt)**steps``."""

    def __init__(self, rate: float = 1.0):
        super().__init__()
        self.rate = rate
        self.dummy = nn.Parameter(torch.zeros(()))
        self.config = SimpleNamespace(max_atoms=29, atom_feature_dim=5, bond_feature_dim=5)
        self.times: list[torch.Tensor] = []

    def forward(self, state, time):
        self.times.append(time.clone())
        velocity = -self.rate * state.coords * state.atom_mask.unsqueeze(-1)
        return SimpleNamespace(coord_velocity=velocity)


class SamplerTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        config = EGNNConfig(num_layers=2, hidden_dim=16, time_embedding_dim=8, count_embedding_dim=4)
        self.model = MolecularGenerator(config)
        self.counts = torch.tensor([3, 9, 5])

    def _sample(self, seed: int, steps: int = 5):
        return sample_coordinates(self.model, self.counts, config=EulerSamplerConfig(steps=steps),
                                  generator=torch.Generator().manual_seed(seed))

    def test_output_is_finite_centered_and_masked(self) -> None:
        samples = self._sample(0)
        self.assertEqual(samples.coords.shape, (3, 9, 3))
        self.assertTrue(torch.equal(samples.atom_mask.sum(dim=1), self.counts))
        self.assertTrue(bool(torch.isfinite(samples.coords).all()))
        self.assertFalse(bool(samples.coords[~samples.atom_mask].any()))
        centroid = samples.coords.sum(dim=1) / self.counts[:, None]
        self.assertTrue(torch.allclose(centroid, torch.zeros_like(centroid), atol=1e-6))

    def test_seeded_reproducibility(self) -> None:
        a, b, c = self._sample(7), self._sample(7), self._sample(8)
        self.assertTrue(torch.equal(a.coords, b.coords))
        self.assertFalse(torch.equal(a.coords, c.coords))

    def test_same_seed_shares_initial_noise_across_step_counts(self) -> None:
        stub = _LinearVelocityModel(rate=1.0)
        one = sample_coordinates(stub, self.counts, config=EulerSamplerConfig(steps=1),
                                 generator=torch.Generator().manual_seed(3))
        # One Euler step of v=-x with dt=1 sends every cloud to exactly zero.
        self.assertTrue(torch.allclose(one.coords, torch.zeros_like(one.coords)))
        half = _LinearVelocityModel(rate=0.5)
        steps = 4
        x4 = sample_coordinates(half, self.counts, config=EulerSamplerConfig(steps=steps),
                                generator=torch.Generator().manual_seed(3))
        x1 = sample_coordinates(_LinearVelocityModel(rate=0.5), self.counts,
                                config=EulerSamplerConfig(steps=1),
                                generator=torch.Generator().manual_seed(3))
        # x1 = x0 * 0.5, x4 = x0 * (1 - 0.5/4)**4  -> identical x0 in both runs.
        ratio = (1 - 0.5 / steps) ** steps / 0.5
        self.assertTrue(torch.allclose(x4.coords, x1.coords * ratio, atol=1e-6))

    def test_time_grid_is_left_endpoint_from_zero(self) -> None:
        stub = _LinearVelocityModel()
        sample_coordinates(stub, self.counts, config=EulerSamplerConfig(steps=4),
                           generator=torch.Generator().manual_seed(0))
        grid = [float(t[0]) for t in stub.times]
        self.assertEqual(grid, [0.0, 0.25, 0.5, 0.75])

    def test_restores_training_mode(self) -> None:
        self.model.train()
        self._sample(0, steps=1)
        self.assertTrue(self.model.training)

    def test_rejects_invalid_counts(self) -> None:
        for counts in (torch.tensor([0, 3]), torch.tensor([30]), torch.tensor([2.0]), torch.tensor([[3]])):
            with self.assertRaises(ValueError):
                sample_coordinates(self.model, counts, generator=torch.Generator().manual_seed(0))


class CountPriorTests(unittest.TestCase):
    def test_frequencies_and_support(self) -> None:
        prior = EmpiricalCountPrior.from_counts([3, 3, 5, 9, 9, 9])
        self.assertEqual(prior.frequencies.tolist(), [0, 0, 0, 2, 0, 1, 0, 0, 0, 3])
        self.assertEqual(prior.max_count, 9)
        draws = prior.sample(5000, generator=torch.Generator().manual_seed(0))
        self.assertTrue(set(draws.tolist()) <= {3, 5, 9})
        empirical = torch.bincount(draws, minlength=10).double() / draws.numel()
        self.assertTrue(torch.allclose(empirical, prior.probabilities, atol=0.03))

    def test_seeded_and_serializable(self) -> None:
        prior = EmpiricalCountPrior.from_counts([4, 6, 6, 7])
        a = prior.sample(20, generator=torch.Generator().manual_seed(1))
        b = EmpiricalCountPrior.from_dict(prior.to_dict()).sample(20, generator=torch.Generator().manual_seed(1))
        self.assertTrue(torch.equal(a, b))

    def test_rejects_invalid_counts(self) -> None:
        with self.assertRaises(ValueError):
            EmpiricalCountPrior.from_counts([])
        with self.assertRaises(ValueError):
            EmpiricalCountPrior.from_counts([0, 3])


if __name__ == "__main__":
    unittest.main()
