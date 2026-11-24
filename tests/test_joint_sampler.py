"""Phase 4 joint sampler: invariants, RNG streams, both starts, and the diversity mechanism."""

from __future__ import annotations

from types import SimpleNamespace
import unittest

import torch
from torch import nn

from flows.categorical.gumbel_flow import GumbelPathConfig
from flows.sampler import JointSamplerConfig, sample_molecules
from models.molecular_generator import EGNNConfig, MolecularGenerator


class _Stub(nn.Module):
    """Configurable stand-in for the EGNN.

    ``velocity``: callable(coords) -> velocity; ``logits``: callable(coords, atoms) -> logits.
    """

    def __init__(self, velocity, logits):
        super().__init__()
        self.velocity, self.logits = velocity, logits
        self.config = SimpleNamespace(max_atoms=29, atom_feature_dim=5, atom_classes=5, bond_feature_dim=5)
        self.dummy = nn.Parameter(torch.zeros(()))
        self.times: list[torch.Tensor] = []
        self.inputs: list[torch.Tensor] = []

    def forward(self, state, time):
        self.times.append(time.clone())
        self.inputs.append(state.atom_features.clone())
        mask = state.atom_mask.unsqueeze(-1).float()
        return SimpleNamespace(coord_velocity=self.velocity(state.coords) * mask,
                               atom_logits=self.logits(state.coords, state.atom_features) * mask)


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _config(steps: int = 5, init: str = "gumbel") -> JointSamplerConfig:
    return JointSamplerConfig.build(GumbelPathConfig(), steps=steps, init=init)


class JointSamplerInvariantTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.model = MolecularGenerator(EGNNConfig(num_layers=2, hidden_dim=16, time_embedding_dim=8,
                                                   count_embedding_dim=4))
        self.counts = torch.tensor([3, 9, 5, 1])

    def _sample(self, init: str, coordinate_seed: int = 0, categorical_seed: int = 1, steps: int = 5):
        return sample_molecules(self.model, self.counts, config=_config(steps, init),
                                coordinate_generator=_gen(coordinate_seed),
                                categorical_generator=_gen(categorical_seed))

    def test_outputs_are_finite_centered_masked_and_on_the_simplex(self) -> None:
        for init in ("gumbel", "uniform"):
            with self.subTest(init=init):
                out = self._sample(init)
                mask = out.atom_mask
                self.assertEqual(out.coords.shape, (4, 9, 3))
                self.assertTrue(torch.equal(mask.sum(1), self.counts))
                self.assertTrue(bool(torch.isfinite(out.coords).all()))
                self.assertFalse(bool(out.coords[~mask].any()))
                centroid = out.coords.sum(1) / self.counts[:, None]
                self.assertTrue(torch.allclose(centroid, torch.zeros_like(centroid), atol=1e-6))
                real = out.atom_state[mask]
                self.assertTrue(bool((real >= 0).all()))
                self.assertTrue(torch.allclose(real.sum(-1), torch.ones(real.shape[0]), atol=1e-6))
                self.assertFalse(bool(out.atom_state[~mask].any()))
                self.assertEqual(out.atom_types.dtype, torch.int64)
                self.assertTrue(torch.equal(out.atom_types[mask], real.argmax(-1)))
                self.assertFalse(bool(out.atom_types[~mask].any()))
                self.assertTrue(bool((out.atom_margin[mask] >= 0).all()))
                self.assertEqual(out.init, init)
                self.assertEqual(out.steps, 5)
                self.assertLess(out.max_tangency_error, 1e-6)
                self.assertIsNone(out.charges)
                self.assertIsNone(out.bonds)

    def test_seeded_reproducibility(self) -> None:
        a, b = self._sample("gumbel"), self._sample("gumbel")
        self.assertTrue(torch.equal(a.coords, b.coords))
        self.assertTrue(torch.equal(a.atom_state, b.atom_state))
        c = self._sample("gumbel", categorical_seed=2)
        self.assertFalse(torch.equal(a.atom_state, c.atom_state))

    def test_uniform_start_draws_no_categorical_randomness(self) -> None:
        generator = _gen(5)
        before = generator.get_state()
        sample_molecules(self.model, self.counts, config=_config(2, "uniform"),
                         coordinate_generator=_gen(0), categorical_generator=generator)
        self.assertTrue(torch.equal(before, generator.get_state()))
        sample_molecules(self.model, self.counts, config=_config(2, "gumbel"),
                         coordinate_generator=_gen(0), categorical_generator=generator)
        self.assertFalse(torch.equal(before, generator.get_state()))

    def test_restores_training_mode_and_rejects_bad_counts(self) -> None:
        self.model.train()
        self._sample("uniform", steps=1)
        self.assertTrue(self.model.training)
        for counts in (torch.tensor([0, 3]), torch.tensor([30]), torch.tensor([2.0]), torch.tensor([[3]])):
            with self.assertRaises(ValueError):
                sample_molecules(self.model, counts, config=_config(1), coordinate_generator=_gen(0))


class JointSamplerStreamTests(unittest.TestCase):
    counts = torch.tensor([4, 6, 6])

    def test_both_starts_share_the_coordinate_noise(self) -> None:
        # Velocity depends on coordinates only, so coordinates must agree exactly.
        stub = lambda: _Stub(lambda x: -0.5 * x, lambda x, a: torch.zeros_like(a))  # noqa: E731
        a = sample_molecules(stub(), self.counts, config=_config(4, "gumbel"),
                             coordinate_generator=_gen(3), categorical_generator=_gen(4))
        b = sample_molecules(stub(), self.counts, config=_config(4, "uniform"),
                             coordinate_generator=_gen(3), categorical_generator=_gen(4))
        self.assertTrue(torch.equal(a.coords, b.coords))

    def test_time_grid_and_first_input(self) -> None:
        stub = _Stub(lambda x: torch.zeros_like(x), lambda x, a: torch.zeros_like(a))
        sample_molecules(stub, self.counts, config=_config(4, "uniform"), coordinate_generator=_gen(0))
        self.assertEqual([float(t[0]) for t in stub.times], [0.0, 0.25, 0.5, 0.75])
        first = stub.inputs[0]
        mask = torch.arange(6)[None, :] < self.counts[:, None]
        self.assertTrue(torch.allclose(first[mask], torch.full_like(first[mask], 0.2)))

    def test_coordinate_context_can_supply_diversity_from_the_uniform_start(self) -> None:
        # Logits follow the sign of each atom's x coordinate: classes 0 or 1.
        def logits(x, a):
            score = 8.0 * torch.sign(x[..., :1])
            return torch.cat((score, -score, torch.full_like(score, -8.0).expand(*score.shape[:-1], 3)), dim=-1)

        stub = _Stub(lambda x: torch.zeros_like(x), logits)
        counts = torch.full((32,), 6)
        out = sample_molecules(stub, counts, config=_config(100, "uniform"), coordinate_generator=_gen(0))
        expected = (out.coords[..., 0] < 0).long()
        self.assertTrue(torch.equal(out.atom_types, expected))
        self.assertGreater(len({tuple(row.tolist()) for row in out.atom_types}), 10)

    def test_a_constant_denoiser_collapses_from_either_start(self) -> None:
        constant = torch.tensor([4.0, 0.0, 0.0, 0.0, 0.0])
        for init in ("uniform", "gumbel"):
            stub = _Stub(lambda x: torch.zeros_like(x), lambda x, a: constant.expand_as(a).clone())
            out = sample_molecules(stub, torch.full((64,), 9), config=_config(100, init),
                                   coordinate_generator=_gen(0), categorical_generator=_gen(1))
            self.assertTrue(bool((out.atom_types == 0).all()), init)


class JointSamplerConfigTests(unittest.TestCase):
    def test_one_grid(self) -> None:
        with self.assertRaises(ValueError):
            JointSamplerConfig(steps=50)  # default gumbel.steps is 100
        config = JointSamplerConfig.build(GumbelPathConfig(tau_max=5.0), steps=50, init="uniform")
        self.assertEqual((config.steps, config.gumbel.steps, config.init, config.gumbel.tau_max),
                         (50, 50, "uniform", 5.0))
        self.assertEqual(JointSamplerConfig.build().init, "gumbel")
        self.assertEqual(config.to_dict()["gumbel"]["init"], "uniform")

    def test_feature_width_must_equal_classes(self) -> None:
        stub = _Stub(lambda x: torch.zeros_like(x), lambda x, a: torch.zeros_like(a))
        stub.config.atom_feature_dim = 4
        with self.assertRaises(ValueError):
            sample_molecules(stub, torch.tensor([3]), config=_config(1), coordinate_generator=_gen(0))


if __name__ == "__main__":
    unittest.main()
