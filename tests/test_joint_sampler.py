"""Joint sampler: Phase 4 invariants, RNG streams, both starts and the diversity mechanism; Phase 5 fields."""

from __future__ import annotations

from types import SimpleNamespace
import unittest

import torch
from torch import nn

from flows.categorical.gumbel_flow import GumbelPathConfig
from flows.sampler import JointSamplerConfig, check_trained_fields, sample_molecules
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
        self.coords: list[torch.Tensor] = []

    def forward(self, state, time):
        self.times.append(time.clone())
        self.inputs.append(state.atom_features.clone())
        self.coords.append(state.coords.clone())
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


FULL = ("atom", "charge", "bond")


def _full_config(steps: int = 5, init: str = "gumbel") -> JointSamplerConfig:
    return JointSamplerConfig.build(GumbelPathConfig(), steps=steps, init=init, categorical_fields=FULL)


class JointMolecularSamplerTests(unittest.TestCase):
    """Phase 5: charges and bonds integrated alongside coordinates and atom types."""

    def setUp(self) -> None:
        torch.manual_seed(0)
        self.model = MolecularGenerator(EGNNConfig(num_layers=2, hidden_dim=16, time_embedding_dim=8,
                                                   count_embedding_dim=4))
        self.counts = torch.tensor([3, 9, 5, 1])

    def _sample(self, init: str = "gumbel", config=None, **kwargs):
        return sample_molecules(self.model, self.counts, config=config or _full_config(5, init),
                                coordinate_generator=_gen(0), categorical_generator=_gen(1),
                                charge_generator=_gen(2), bond_generator=_gen(3), **kwargs)

    def test_charges_and_bonds_are_populated_masked_and_on_the_simplex(self) -> None:
        for init in ("gumbel", "uniform"):
            with self.subTest(init=init):
                out = self._sample(init)
                mask = out.atom_mask
                self.assertEqual(out.charges.shape, (4, 9))
                self.assertEqual(out.bonds.shape, (4, 9, 9))
                self.assertFalse(bool(out.charges[~mask].any()))
                self.assertFalse(bool(out.charge_state[~mask].any()))
                real = out.charge_state[mask]
                self.assertTrue(torch.allclose(real.sum(-1), torch.ones(real.shape[0]), atol=1e-6))
                self.assertTrue(torch.equal(out.charges[mask], real.argmax(-1)))
                self.assertEqual(out.max_bond_asymmetry, 0.0)
                self.assertEqual(set(out.per_field), set(FULL))
                for name, stats in out.per_field.items():
                    self.assertLess(stats["max_tangency_error"], 1e-6, name)
                    self.assertLess(stats["max_sum_error"], 1e-5, name)
                    self.assertGreaterEqual(stats["min_entry"], 0.0, name)
                self.assertEqual(out.diagnostics()["per_field"], out.per_field)
                self.assertTrue(bool((out.charge_margin[mask] >= 0).all()))

    def test_refuses_to_sample_a_field_set_the_checkpoint_did_not_train(self) -> None:
        with self.assertRaisesRegex(ValueError, "trained categorical fields"):
            self._sample(trained_terms=["coord", "atom"])  # Phase 4 checkpoint, Phase 5 sampler
        with self.assertRaisesRegex(ValueError, "trained categorical fields"):
            sample_molecules(self.model, self.counts, config=_config(2), coordinate_generator=_gen(0),
                             trained_terms=["coord", "atom", "charge", "bond"])  # Phase 5 checkpoint, Phase 4 sampler
        self._sample(trained_terms=["coord", "atom", "charge", "bond"])
        sample_molecules(self.model, self.counts, config=_config(2), coordinate_generator=_gen(0),
                         categorical_generator=_gen(1), trained_terms=["coord", "atom"])
        check_trained_fields(("atom",), ["coord", "atom"])

    def test_atom_start_and_coordinate_prior_are_phase4s_at_the_same_seeds(self) -> None:
        stub4 = _Stub(lambda x: torch.zeros_like(x), lambda x, a: torch.zeros_like(a))
        sample_molecules(stub4, self.counts, config=_config(1), coordinate_generator=_gen(0),
                         categorical_generator=_gen(1))
        stub5 = _FullStub()
        sample_molecules(stub5, self.counts, config=_full_config(1), coordinate_generator=_gen(0),
                         categorical_generator=_gen(1), charge_generator=_gen(2), bond_generator=_gen(3))
        self.assertTrue(torch.equal(stub4.inputs[0], stub5.atom_inputs[0]))
        self.assertTrue(torch.equal(stub4.coords[0], stub5.coords[0]))

    def test_phase4_configuration_is_unchanged(self) -> None:
        a = sample_molecules(self.model, self.counts, config=_config(3), coordinate_generator=_gen(0),
                             categorical_generator=_gen(1))
        b = sample_molecules(self.model, self.counts,
                             config=JointSamplerConfig.build(GumbelPathConfig(), steps=3, categorical_fields=("atom",)),
                             coordinate_generator=_gen(0), categorical_generator=_gen(1))
        self.assertTrue(torch.equal(a.atom_state, b.atom_state))
        self.assertTrue(torch.equal(a.coords, b.coords))
        self.assertIsNone(a.charges)
        self.assertIsNone(a.bonds)
        self.assertIsNone(a.max_bond_asymmetry)
        self.assertEqual(set(a.per_field), {"atom"})
        self.assertEqual(a.per_field["atom"]["max_tangency_error"], a.max_tangency_error)

    def test_uniform_start_draws_no_charge_or_bond_randomness(self) -> None:
        generators = [_gen(5), _gen(6)]
        before = [g.get_state() for g in generators]
        sample_molecules(self.model, self.counts, config=_full_config(2, "uniform"), coordinate_generator=_gen(0),
                         charge_generator=generators[0], bond_generator=generators[1])
        for g, state in zip(generators, before):
            self.assertTrue(torch.equal(state, g.get_state()))

    def test_config_validates_and_canonicalizes_fields(self) -> None:
        for bad in (("charge",), ("atom", "atom"), ("atom", "spin")):
            with self.assertRaises(ValueError):
                JointSamplerConfig.build(categorical_fields=bad)
        config = JointSamplerConfig.build(categorical_fields=("bond", "atom", "charge"))
        self.assertEqual(config.categorical_fields, FULL)
        self.assertEqual(config.to_dict()["categorical_fields"], list(FULL))
        self.assertEqual(JointSamplerConfig().categorical_fields, ("atom",))


class _FullStub(nn.Module):
    """Records the first atom and coordinate inputs; zero velocity and logits for every field."""

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(max_atoms=29, atom_feature_dim=5, atom_classes=5, bond_feature_dim=5,
                                      charge_classes=3, charge_feature_dim=3, bond_classes=5)
        self.dummy = nn.Parameter(torch.zeros(()))
        self.atom_inputs: list[torch.Tensor] = []
        self.coords: list[torch.Tensor] = []

    def forward(self, state, time):
        self.atom_inputs.append(state.atom_features.clone())
        self.coords.append(state.coords.clone())
        return SimpleNamespace(coord_velocity=torch.zeros_like(state.coords),
                               atom_logits=torch.zeros_like(state.atom_features),
                               charge_logits=torch.zeros_like(state.charge_features),
                               bond_logits=torch.zeros_like(state.bond_features))


if __name__ == "__main__":
    unittest.main()
