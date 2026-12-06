"""Joint sampler: Phase 4 invariants, RNG streams, both starts and the diversity mechanism; Phase 5 fields;
the Fisher-Flow branch (``FisherSamplerConfig``)."""

from __future__ import annotations

from types import SimpleNamespace
import unittest

import torch
from torch import nn

from flows.categorical.base import mirror_upper_triangle, sample_uniform_sphere, upper_pair_mask
from flows.categorical.fisher_rao_flow import FisherPathConfig, to_simplex
from flows.categorical.gumbel_flow import GumbelPathConfig
from flows.sampler import (
    FisherSamplerConfig,
    JointSamplerConfig,
    check_trained_fields,
    empty_fisher_field_diagnostics,
    merge_fisher_field_diagnostics,
    sample_molecules,
)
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
    """Records the inputs; zero velocity, and zero logits for every field unless ``logits`` is given.

    ``logits``: callable(state, time) -> dict of field name to logits (missing fields stay zero).
    """

    def __init__(self, logits=None):
        super().__init__()
        self.config = SimpleNamespace(max_atoms=29, atom_feature_dim=5, atom_classes=5, bond_feature_dim=5,
                                      charge_classes=3, charge_feature_dim=3, bond_classes=5)
        self.dummy = nn.Parameter(torch.zeros(()))
        self.logits = logits
        self.atom_inputs: list[torch.Tensor] = []
        self.charge_inputs: list[torch.Tensor] = []
        self.bond_inputs: list[torch.Tensor] = []
        self.coords: list[torch.Tensor] = []
        self.times: list[torch.Tensor] = []
        self.outputs: list[SimpleNamespace] = []

    def forward(self, state, time):
        self.times.append(time.clone())
        self.atom_inputs.append(state.atom_features.clone())
        self.charge_inputs.append(None if state.charge_features is None else state.charge_features.clone())
        self.bond_inputs.append(state.bond_features.clone())
        self.coords.append(state.coords.clone())
        given = self.logits(state, time) if self.logits is not None else {}
        out = SimpleNamespace(coord_velocity=torch.zeros_like(state.coords),
                              atom_logits=given.get("atom", torch.zeros_like(state.atom_features)),
                              charge_logits=given.get("charge", None if state.charge_features is None
                                                      else torch.zeros_like(state.charge_features)),
                              bond_logits=given.get("bond", torch.zeros_like(state.bond_features)))
        self.outputs.append(out)
        return out


def _fisher_config(steps: int = 5, inference_field: str | None = None, fields=FULL) -> FisherSamplerConfig:
    return FisherSamplerConfig.build(FisherPathConfig(), steps=steps, inference_field=inference_field,
                                     categorical_fields=fields)


FISHER_FIELD_KEYS = {"orthant_activations", "max_orthant_shift", "max_tangency_error", "min_entry",
                     "max_norm_error", "max_sum_error", "max_step_coefficient", "evaluations",
                     "infeasible_states", "infeasible_state_rate", "infeasible_by_decile",
                     "infeasible_by_decile_counts", "decile_evaluations", "off_support_projections",
                     "feasibility_violations", "feasibility_violation_rate", "variables", "decode_agreements",
                     "decode_agreement", "max_abs_logit"}


class FisherSamplerConfigTests(unittest.TestCase):
    def test_one_grid_build_overrides_and_serialization(self) -> None:
        with self.assertRaisesRegex(ValueError, "fisher.steps"):
            FisherSamplerConfig(steps=50)  # default fisher.steps is 100
        with self.assertRaises(ValueError):
            FisherSamplerConfig(fisher=GumbelPathConfig())
        config = FisherSamplerConfig.build(FisherPathConfig(logit_clamp=10.0), steps=50,
                                           inference_field="mixture_logs", categorical_fields=("bond", "atom"))
        self.assertEqual((config.steps, config.fisher.steps, config.inference_field, config.fisher.logit_clamp),
                         (50, 50, "mixture_logs", 10.0))
        self.assertEqual(config.categorical_fields, ("atom", "bond"))
        self.assertEqual(config.init, "uniform_sphere")
        self.assertEqual(FisherSamplerConfig.build().inference_field, "mixture_logs")
        record = config.to_dict()
        self.assertIn("fisher", record)
        self.assertNotIn("gumbel", record)
        self.assertEqual(record["path"], "fisher")
        self.assertEqual(record["fisher"]["inference_field"], "mixture_logs")
        with self.assertRaises(ValueError):
            FisherSamplerConfig.build(inference_field="velocity")
        for bad in (("charge",), ("atom", "atom"), ("atom", "spin")):
            with self.assertRaises(ValueError):
                FisherSamplerConfig.build(categorical_fields=bad)

    def test_merge_recomputes_rates_from_counts(self) -> None:
        total = empty_fisher_field_diagnostics()
        a = dict(empty_fisher_field_diagnostics(), evaluations=10, infeasible_states=1, variables=2,
                 decode_agreements=2, max_abs_logit=3.0, min_entry=-1e-3,
                 infeasible_by_decile_counts=[1] + [0] * 9, decile_evaluations=[10] + [0] * 9)
        b = dict(empty_fisher_field_diagnostics(), evaluations=30, infeasible_states=9, variables=6,
                 decode_agreements=3, max_abs_logit=2.0,
                 infeasible_by_decile_counts=[3] + [0] * 9, decile_evaluations=[30] + [0] * 9)
        for part in (a, b):
            merge_fisher_field_diagnostics(total, part)
        self.assertEqual(total["infeasible_state_rate"], 10 / 40)  # not the mean of 0.1 and 0.3
        self.assertEqual(total["decode_agreement"], 5 / 8)
        self.assertEqual(total["infeasible_by_decile"][0], 4 / 40)
        self.assertEqual((total["max_abs_logit"], total["min_entry"]), (3.0, -1e-3))


class FisherSamplerTests(unittest.TestCase):
    """The Fisher branch of ``sample_molecules`` (FISHER_FLOW_IMPLEMENTATION.md §17.4.5, §20.2)."""

    def setUp(self) -> None:
        torch.manual_seed(0)
        self.model = MolecularGenerator(EGNNConfig(num_layers=2, hidden_dim=16, time_embedding_dim=8,
                                                   count_embedding_dim=4))
        self.counts = torch.tensor([3, 9, 5, 1])

    def _sample(self, config=None, model=None, seeds=(0, 1, 2, 3), **kwargs):
        return sample_molecules(model or self.model, self.counts, config=config or _fisher_config(),
                                coordinate_generator=_gen(seeds[0]), categorical_generator=_gen(seeds[1]),
                                charge_generator=_gen(seeds[2]), bond_generator=_gen(seeds[3]), **kwargs)

    def test_outputs_are_masked_symmetric_and_on_the_simplex_under_both_fields(self) -> None:
        for field_name in ("eq28", "mixture_logs"):
            with self.subTest(inference_field=field_name):
                out = self._sample(_fisher_config(6, field_name))
                mask = out.atom_mask
                pair_mask = (mask[:, :, None] & mask[:, None, :]) & ~torch.eye(9, dtype=torch.bool)
                self.assertEqual((out.path, out.init, out.steps), ("fisher", "uniform_sphere", 6))
                self.assertEqual(out.diagnostics()["path"], "fisher")
                self.assertTrue(bool(torch.isfinite(out.coords).all()))
                self.assertFalse(bool(out.coords[~mask].any()))
                for name, state, field_mask in (("atom", out.atom_state, mask), ("charge", out.charge_state, mask),
                                                ("bond", out.bond_state, pair_mask)):
                    real = state[field_mask]
                    self.assertTrue(bool((real >= 0).all()), name)
                    self.assertTrue(torch.allclose(real.sum(-1), torch.ones(real.shape[0]), atol=1e-6), name)
                    self.assertFalse(bool(state[~field_mask].any()), name)  # exactly zero, not allclose
                self.assertTrue(torch.equal(out.atom_types[mask], out.atom_state[mask].argmax(-1)))
                self.assertTrue(torch.equal(out.charges[mask], out.charge_state[mask].argmax(-1)))
                self.assertTrue(torch.equal(out.bond_state, out.bond_state.transpose(1, 2)))
                self.assertTrue(torch.equal(out.bonds, out.bonds.transpose(1, 2)))
                self.assertFalse(bool(out.bonds[~pair_mask].any()))
                self.assertEqual(out.max_bond_asymmetry, 0.0)
                self.assertEqual(set(out.per_field), set(FULL))
                for name, stats in out.per_field.items():
                    self.assertEqual(set(stats), FISHER_FIELD_KEYS, name)
                    self.assertLess(stats["max_norm_error"], 1e-6, name)
                    self.assertLess(stats["max_tangency_error"], 1e-5, name)
                    self.assertLess(stats["max_sum_error"], 1e-5, name)
                    self.assertEqual(stats["max_step_coefficient"], 1.0, name)
                    self.assertEqual(stats["evaluations"], 6 * stats["variables"], name)
                    if field_name == "eq28":
                        self.assertEqual(stats["decode_agreement"], 1.0, name)  # c_{N-1} = 1 exactly (§14.1)
                self.assertEqual(out.per_field["bond"]["variables"], 3 + 36 + 10 + 0)
                self.assertEqual(out.projection_activations, out.per_field["atom"]["orthant_activations"])

    def test_starts_are_prior_draws_from_the_existing_generator_arguments(self) -> None:
        stub = _FullStub()
        self._sample(_fisher_config(1), model=stub)
        mask = torch.arange(9)[None, :] < self.counts[:, None]
        upper = upper_pair_mask((mask[:, :, None] & mask[:, None, :]) & ~torch.eye(9, dtype=torch.bool))
        # Exactly mask.sum() * K uniforms per field, from categorical / charge / bond generators.
        atom = sample_uniform_sphere(mask, 5, generator=_gen(1))
        charge = sample_uniform_sphere(mask, 3, generator=_gen(2))
        bond = sample_uniform_sphere(upper, 5, generator=_gen(3))
        self.assertTrue(torch.equal(stub.atom_inputs[0], to_simplex(atom, mask)))
        self.assertTrue(torch.equal(stub.charge_inputs[0], to_simplex(charge, mask)))
        self.assertTrue(torch.equal(stub.bond_inputs[0], mirror_upper_triangle(to_simplex(bond, upper), upper)))

    def test_coordinate_prior_and_counts_are_the_gumbel_samplers_at_the_same_seeds(self) -> None:
        fisher, gumbel = _FullStub(), _FullStub()
        self._sample(_fisher_config(3), model=fisher)
        self._sample(_full_config(3), model=gumbel)
        self.assertTrue(torch.equal(fisher.coords[0], gumbel.coords[0]))
        self.assertEqual([c.shape for c in fisher.coords], [c.shape for c in gumbel.coords])

    def test_seeded_reproducibility_and_stream_separation(self) -> None:
        a, b = self._sample(), self._sample()
        for name in ("coords", "atom_state", "charge_state", "bond_state"):
            self.assertTrue(torch.equal(getattr(a, name), getattr(b, name)), name)
        c = self._sample(seeds=(0, 1, 2, 4))
        self.assertFalse(torch.equal(a.bond_state, c.bond_state))

    def test_time_grid_and_decode_equals_argmax_of_the_last_logits(self) -> None:
        # Logits follow the sign of each atom's x coordinate: class 0 or 1 (coordinates do not move).
        def logits(state, time):
            score = 8.0 * torch.sign(state.coords[..., :1])
            rest = torch.full_like(score, -8.0).expand(*score.shape[:-1], 3)
            return {"atom": torch.cat((score, -score, rest), dim=-1)}

        stub = _FullStub(logits)
        counts = torch.full((32,), 6)
        out = sample_molecules(stub, counts, config=_fisher_config(4, fields=("atom",)),
                               coordinate_generator=_gen(0), categorical_generator=_gen(1))
        self.assertEqual([float(t[0]) for t in stub.times], [0.0, 0.25, 0.5, 0.75])
        last = stub.outputs[-1].atom_logits
        self.assertTrue(torch.equal(out.atom_types, last.argmax(-1) * out.atom_mask))
        self.assertTrue(torch.equal(out.atom_types, (out.coords[..., 0] < 0).long()))
        self.assertGreater(len({tuple(row.tolist()) for row in out.atom_types}), 10)
        self.assertIsNone(out.charges)
        self.assertEqual(set(out.per_field), {"atom"})

    def test_a_constant_denoiser_collapses_under_both_fields(self) -> None:
        constant = torch.tensor([4.0, 0.0, 0.0, 0.0, 0.0])
        for field_name in ("eq28", "mixture_logs"):
            stub = _FullStub(lambda state, time: {"atom": constant.expand_as(state.atom_features).clone()})
            out = sample_molecules(stub, torch.full((64,), 9), config=_fisher_config(100, field_name, ("atom",)),
                                   coordinate_generator=_gen(0), categorical_generator=_gen(1))
            self.assertTrue(bool((out.atom_types == 0).all()), field_name)

    def test_inference_field_changes_only_the_categorical_update(self) -> None:
        eq28 = self._sample(_fisher_config(5, "eq28"))
        mixture = self._sample(_fisher_config(5, "mixture_logs"))
        self.assertFalse(torch.equal(eq28.atom_state, mixture.atom_state))
        stub_a, stub_b = _FullStub(), _FullStub()
        self._sample(_fisher_config(2, "eq28"), model=stub_a)
        self._sample(_fisher_config(2, "mixture_logs"), model=stub_b)
        self.assertTrue(torch.equal(stub_a.atom_inputs[0], stub_b.atom_inputs[0]))  # same start
        self.assertTrue(torch.equal(stub_a.coords[0], stub_b.coords[0]))

    def test_trained_fields_and_gumbel_output_are_unchanged(self) -> None:
        with self.assertRaisesRegex(ValueError, "trained categorical fields"):
            self._sample(_fisher_config(2, fields=("atom",)), trained_terms=["coord", "atom", "charge", "bond"])
        self._sample(_fisher_config(2), trained_terms=["coord", "atom", "charge", "bond"])
        gumbel = sample_molecules(self.model, self.counts, config=_full_config(3), coordinate_generator=_gen(0),
                                  categorical_generator=_gen(1), charge_generator=_gen(2), bond_generator=_gen(3))
        self.assertEqual(gumbel.path, "gumbel")
        self.assertEqual(set(gumbel.per_field["atom"]),
                         {"projection_activations", "max_projection_shift", "max_tangency_error", "min_entry",
                          "max_sum_error"})

    def test_float32_with_large_logits_stays_finite_and_feasible(self) -> None:
        # Raw logits far beyond the clamp: the gap cap keeps the update finite and the decode exact.
        def logits(state, time):
            big = 400.0 * (state.atom_features - 0.2)
            return {"atom": big, "charge": 300.0 * state.charge_features,
                    "bond": 500.0 * state.bond_features}

        out = self._sample(_fisher_config(20), model=_FullStub(logits))
        for name, stats in out.per_field.items():
            self.assertGreater(stats["max_abs_logit"], 30.0, name)
            self.assertEqual(stats["decode_agreement"], 1.0, name)
        self.assertTrue(bool(torch.isfinite(out.atom_state).all()))


if __name__ == "__main__":
    unittest.main()
