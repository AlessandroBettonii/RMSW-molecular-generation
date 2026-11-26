"""Phase 5 undirected-bond symmetry invariant, followed end to end.

A bond is one variable per unordered pair ``i < j``.  These tests follow one
batch through path -> model -> loss -> sampler -> decode and pin invariants
I1-I7 and I10-I11 of ``md/PHASE5_PLAN.md`` §3: the two directed slots are
bitwise equal (not merely close), each pair consumes exactly one Gumbel draw,
the diagonal and invalid pairs are exactly zero, the reverse slot is never
updated on its own, and the loss counts each pair once.
"""

from __future__ import annotations

from types import SimpleNamespace
import math
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from flows.categorical.base import mirror_upper_triangle, sample_gumbel, upper_pair_mask
from flows.categorical.gumbel_flow import GumbelPathConfig, GumbelSoftmaxPath
from flows.joint_path import JointMolecularPath, default_pair_mask, joint_model_state
from flows.sampler import JointSamplerConfig, sample_molecules
from training.objectives import JointMolecularObjective

from test_joint_path import _gen, full_generators, make_full_batch, small_model

FIELDS = ("atom", "charge", "bond")


def _sample_path(batch, path=None, seeds=(1, 2, 3, 4), time=None):
    path = path or JointMolecularPath()
    return path.sample(
        batch["coords"], batch["atom_types"], batch["charges"], batch["bonds"], batch["atom_mask"],
        batch["atom_counts"], batch["pair_mask"],
        coordinate_generator=_gen(seeds[0]), gumbel_generator=_gen(seeds[1]),
        charge_generator=_gen(seeds[2]), bond_generator=_gen(seeds[3]), time=time,
    )


class _FullZeroModel(nn.Module):
    """Zero velocity and zero logits for every field; optionally asymmetric bond logits."""

    def __init__(self, asymmetric_bonds: bool = False):
        super().__init__()
        self.config = SimpleNamespace(atom_feature_dim=5, bond_feature_dim=5, max_atoms=29)
        self.weight = nn.Parameter(torch.zeros(()))
        self.asymmetric_bonds = asymmetric_bonds

    def forward(self, state, time):
        b, n = state.atom_mask.shape
        bond_logits = torch.zeros(b, n, n, 5) + 0 * self.weight
        if self.asymmetric_bonds:
            bond_logits = bond_logits + torch.triu(torch.ones(n, n), 1)[None, :, :, None]
        return SimpleNamespace(
            coord_velocity=torch.zeros_like(state.coords) + 0 * self.weight,
            atom_logits=torch.zeros(b, n, 5) + 0 * self.weight,
            charge_logits=torch.zeros(b, n, 3) + 0 * self.weight,
            bond_logits=bond_logits,
        )


class _RecordingStub(nn.Module):
    """Sampler stand-in that records every bond input and predicts symmetric, input-dependent bond logits."""

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(max_atoms=29, atom_feature_dim=5, atom_classes=5, bond_feature_dim=5,
                                      charge_classes=3, charge_feature_dim=3, bond_classes=5)
        self.dummy = nn.Parameter(torch.zeros(()))
        self.bond_inputs: list[torch.Tensor] = []
        self.weights = torch.randn(5, 5, generator=_gen(9))

    def forward(self, state, time):
        self.bond_inputs.append(state.bond_features.clone())
        mask = state.atom_mask.unsqueeze(-1).float()
        bond_logits = 4.0 * state.bond_features @ self.weights
        bond_logits = 0.5 * (bond_logits + bond_logits.transpose(1, 2)) * state.pair_mask.unsqueeze(-1)
        return SimpleNamespace(coord_velocity=-0.3 * state.coords * mask,
                               atom_logits=3.0 * state.atom_features * mask,
                               charge_logits=3.0 * state.charge_features * mask,
                               bond_logits=bond_logits)


class BondPathSymmetryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.batch = make_full_batch([3, 7, 5, 2], width=8)

    def test_directed_slots_are_bitwise_equal_after_construction(self) -> None:
        state = _sample_path(self.batch).state.bond_features
        self.assertTrue(torch.equal(state, state.transpose(1, 2)))

    def test_exactly_one_gumbel_draw_per_unordered_pair(self) -> None:
        noisy = _sample_path(self.batch, time=torch.full((4,), 0.6))
        upper = upper_pair_mask(self.batch["pair_mask"])
        # Rebuild from one draw per canonical pair, interpolated on the upper triangle and copied.
        path = GumbelSoftmaxPath()
        gumbel = sample_gumbel(upper, 5, eps=path.config.gumbel_eps, generator=_gen(4))
        expected = mirror_upper_triangle(
            path.interpolate_with_noise(self.batch["bonds"], gumbel, torch.full((4,), 0.6), upper), upper)
        self.assertTrue(torch.equal(noisy.state.bond_features, expected))
        # ... and the bond stream consumed exactly |upper| * K uniforms, nothing for the lower triangle.
        consumed = _gen(4)
        sample_gumbel(upper, 5, eps=path.config.gumbel_eps, generator=consumed)
        reference = _gen(4)
        torch.rand((int(upper.sum()), 5), generator=reference)
        self.assertTrue(torch.equal(consumed.get_state(), reference.get_state()))

    def test_padded_width_does_not_shift_the_bond_stream(self) -> None:
        narrow = make_full_batch([3, 6, 4], width=6, seed=2)
        extra = 4
        wide = dict(narrow)
        wide["atom_mask"] = F.pad(narrow["atom_mask"], (0, extra))
        wide["atom_types"] = F.pad(narrow["atom_types"], (0, extra))
        wide["charges"] = F.pad(narrow["charges"], (0, extra))
        wide["coords"] = F.pad(narrow["coords"], (0, 0, 0, extra))
        wide["bonds"] = F.pad(narrow["bonds"], (0, extra, 0, extra))
        wide["pair_mask"] = default_pair_mask(wide["atom_mask"])
        time = torch.tensor([0.2, 0.5, 0.9])
        a = _sample_path(narrow, time=time).state
        b = _sample_path(wide, time=time).state
        self.assertTrue(torch.equal(a.bond_features, b.bond_features[:, :6, :6]))
        self.assertTrue(torch.equal(a.charge_features, b.charge_features[:, :6]))

    def test_diagonal_and_invalid_pairs_are_exactly_zero(self) -> None:
        state = _sample_path(self.batch).state
        self.assertFalse(bool(state.bond_features[~self.batch["pair_mask"]].any()))
        diagonal = torch.diagonal(state.bond_features, dim1=1, dim2=2)
        self.assertTrue(bool((diagonal == 0).all()))

    def test_state_is_never_the_one_hot_of_the_label(self) -> None:
        batch = make_full_batch([20] * 8, seed=5)
        noisy = _sample_path(batch, time=torch.ones(8))
        upper = noisy.upper_mask
        features = noisy.state.bond_features[upper]
        self.assertTrue(bool((features > 0).all()))
        miss_rate = float((features.argmax(-1) != batch["bonds"][upper]).float().mean())
        self.assertGreater(miss_rate, 0.2)


class BondVelocityMirrorTests(unittest.TestCase):
    def test_velocity_on_the_upper_triangle_then_mirrored_is_exactly_symmetric(self) -> None:
        batch = make_full_batch([5, 6])
        noisy = _sample_path(batch)
        upper = noisy.upper_mask
        probabilities = torch.softmax(torch.randn(*upper.shape, 5, generator=_gen(3)), -1)
        velocity = GumbelSoftmaxPath().marginal_velocity(noisy.state.bond_features, probabilities, noisy.time, upper)
        self.assertFalse(bool(velocity[~upper].any()))  # the reverse slot is never computed on its own
        mirrored = mirror_upper_triangle(velocity, upper)
        self.assertEqual(float((mirrored - mirrored.transpose(1, 2)).abs().max()), 0.0)

    def test_an_asymmetric_bond_state_is_rejected(self) -> None:
        batch = make_full_batch([4])
        state = _sample_path(batch).state
        bad = state.bond_features.clone()
        bad[0, 0, 1, 0] += 1e-7
        with self.assertRaises(ValueError):
            joint_model_state(state.coords, state.atom_features, batch["atom_mask"], batch["atom_counts"],
                              batch["pair_mask"], charge_features_t=state.charge_features, bond_features_t=bad)
        diagonal = state.bond_features.clone()
        diagonal[0, 1, 1, 0] = 0.5
        with self.assertRaises(ValueError):
            joint_model_state(state.coords, state.atom_features, batch["atom_mask"], batch["atom_counts"],
                              batch["pair_mask"], bond_features_t=diagonal)


class BondLogitSymmetryTests(unittest.TestCase):
    def test_model_bond_logits_are_symmetric(self) -> None:
        batch = make_full_batch([4, 6])
        noisy = _sample_path(batch)
        logits = small_model()(noisy.state, noisy.time).bond_logits
        self.assertTrue(torch.allclose(logits, logits.transpose(1, 2)))

    def test_asymmetric_logits_are_rejected_before_the_loss(self) -> None:
        objective = JointMolecularObjective()
        prepared = objective.prepare_batch(make_full_batch([4, 3]), torch.device("cpu"))
        with self.assertRaisesRegex(ValueError, "symmetric"):
            objective.loss(_FullZeroModel(asymmetric_bonds=True), prepared, full_generators())


class BondLossDenominatorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.objective = JointMolecularObjective()

    def _loss(self, batch, model=None):
        prepared = self.objective.prepare_batch(batch, torch.device("cpu"))
        return self.objective.loss(model or _FullZeroModel(), prepared, full_generators())

    def test_valid_pairs_is_the_upper_triangle_count(self) -> None:
        report = self._loss(make_full_batch([3, 7, 5]))
        self.assertEqual(report.valid_pairs, 3 + 21 + 10)

    def test_a_two_atom_molecule_contributes_exactly_one_pair_term(self) -> None:
        report = self._loss(make_full_batch([2]))
        self.assertEqual(report.valid_pairs, 1)
        self.assertAlmostEqual(float(report.bond), math.log(5), places=6)  # zero logits: CE = log K

    def test_a_one_atom_molecule_contributes_no_bond_term(self) -> None:
        alone = self._loss(make_full_batch([1]))
        self.assertEqual(alone.valid_pairs, 0)
        self.assertEqual(float(alone.bond), 0.0)
        mixed = self._loss(make_full_batch([1, 3]))
        self.assertEqual(mixed.valid_pairs, 3)
        # Mean over molecules *with* pairs: the one-atom molecule does not dilute it.
        self.assertAlmostEqual(float(mixed.bond), math.log(5), places=6)

    def test_the_diagonal_label_never_enters_the_term(self) -> None:
        clean = make_full_batch([4, 5], seed=3)
        dirty = dict(clean)
        dirty["bonds"] = clean["bonds"].clone()
        dirty["bonds"][:, torch.arange(5), torch.arange(5)] = 4  # garbage on the diagonal
        dirty["bonds"][0, 4, :] = 3  # and on a padded row of the 4-atom molecule
        dirty["bonds"][0, :, 4] = 3
        model = small_model()
        a, b = self._loss(clean, model), self._loss(dirty, model)
        self.assertTrue(torch.equal(a.bond, b.bond))
        self.assertTrue(torch.equal(a.total, b.total))


class BondSamplerSymmetryTests(unittest.TestCase):
    counts = torch.tensor([3, 7, 5, 1])

    def _sample(self, model, init="gumbel", seeds=(0, 1, 2, 3), steps=6):
        config = JointSamplerConfig.build(GumbelPathConfig(), steps=steps, init=init, categorical_fields=FIELDS)
        return sample_molecules(model, self.counts, config=config, coordinate_generator=_gen(seeds[0]),
                                categorical_generator=_gen(seeds[1]), charge_generator=_gen(seeds[2]),
                                bond_generator=_gen(seeds[3]))

    def test_symmetry_and_zero_diagonal_after_every_step(self) -> None:
        for init in ("gumbel", "uniform"):
            with self.subTest(init=init):
                stub = _RecordingStub()
                out = self._sample(stub, init)
                pair_mask = default_pair_mask(out.atom_mask)
                self.assertEqual(len(stub.bond_inputs), 6)
                for state in stub.bond_inputs + [out.bond_state]:
                    self.assertTrue(torch.equal(state, state.transpose(1, 2)))
                    self.assertFalse(bool(state[~pair_mask].any()))
                self.assertEqual(out.max_bond_asymmetry, 0.0)

    def test_decoded_bonds_are_symmetric_with_no_bond_on_the_diagonal_and_padding(self) -> None:
        out = self._sample(_RecordingStub())
        pair_mask = default_pair_mask(out.atom_mask)
        self.assertEqual(out.bonds.dtype, torch.int64)
        self.assertTrue(torch.equal(out.bonds, out.bonds.transpose(1, 2)))
        self.assertFalse(bool(out.bonds[~pair_mask].any()))
        upper = upper_pair_mask(pair_mask)
        self.assertTrue(torch.equal(out.bonds[upper], out.bond_state[upper].argmax(-1)))
        self.assertFalse(bool(out.charges[~out.atom_mask].any()))

    def test_identical_seeds_give_identical_output(self) -> None:
        a, b = self._sample(_RecordingStub()), self._sample(_RecordingStub())
        self.assertTrue(torch.equal(a.bond_state, b.bond_state))
        self.assertTrue(torch.equal(a.charge_state, b.charge_state))
        c = self._sample(_RecordingStub(), seeds=(0, 1, 2, 99))
        self.assertFalse(torch.equal(a.bond_state, c.bond_state))
        # The stub's charge logits read only the charge state, so a different bond
        # stream must leave the charge trajectory untouched: the streams are independent.
        self.assertTrue(torch.equal(a.charge_state, c.charge_state))


if __name__ == "__main__":
    unittest.main()
