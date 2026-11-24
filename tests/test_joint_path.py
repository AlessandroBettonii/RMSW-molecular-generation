"""Phase 4 joint path, objective, and loss composition.

Checks that a clean batch becomes the declared noisy state (shapes, dtypes,
padding, simplex), that the coordinate and Gumbel RNG streams are separate
and the coordinate stream matches the coordinate-only objective draw for
draw, and that the joint loss is the weighted sum of its logged terms.
"""

from __future__ import annotations

from types import SimpleNamespace
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from flows.categorical.gumbel_flow import GumbelPathConfig
from flows.coordinate_flow import center_coordinates, interpolate_coordinates, sample_gaussian_noise
from flows.joint_path import JointCoordinateAtomPath, default_pair_mask, joint_model_state
from models.molecular_generator import EGNNConfig, MolecularGenerator
from training.losses import (
    LossWeights,
    categorical_cross_entropy,
    combine_losses,
    mse,
    per_molecule_cross_entropy,
    per_molecule_mse,
)
from training.objectives import CoordinateObjective, JointCoordinateAtomObjective


def make_batch(counts: list[int], width: int | None = None, seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    counts_t = torch.tensor(counts)
    n = width or max(counts)
    mask = torch.arange(n)[None, :] < counts_t[:, None]
    coords = center_coordinates(torch.randn(len(counts), n, 3, generator=g), mask)
    atom_types = torch.randint(0, 5, (len(counts), n), generator=g) * mask
    return {
        "coords": coords,
        "atom_types": atom_types,
        "atom_mask": mask,
        "atom_counts": counts_t,
        "pair_mask": default_pair_mask(mask),
    }


def small_model(**overrides) -> MolecularGenerator:
    """The shared tiny test model; ``overrides`` change individual EGNNConfig fields."""
    torch.manual_seed(0)
    settings = {"num_layers": 2, "hidden_dim": 16, "time_embedding_dim": 8, "count_embedding_dim": 4}
    return MolecularGenerator(EGNNConfig(**{**settings, **overrides}))


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


class JointPathTests(unittest.TestCase):
    def setUp(self) -> None:
        self.batch = make_batch([3, 6, 4], width=7)
        self.path = JointCoordinateAtomPath()

    def _sample(self, batch=None, coordinate_seed=1, gumbel_seed=2, **kwargs):
        b = self.batch if batch is None else batch
        return self.path.sample(
            b["coords"], b["atom_types"], b["atom_mask"], b["atom_counts"], b["pair_mask"],
            coordinate_generator=_gen(coordinate_seed), gumbel_generator=_gen(gumbel_seed), **kwargs,
        )

    def test_state_fields_shapes_and_dtypes(self) -> None:
        noisy = self._sample()
        state, (b, n) = noisy.state, self.batch["atom_mask"].shape
        self.assertEqual(state.coords.shape, (b, n, 3))
        self.assertEqual(state.atom_features.shape, (b, n, 5))
        self.assertEqual(state.bond_features.shape, (b, n, n, 5))
        self.assertIsNone(state.charge_features)
        for tensor in (state.coords, state.atom_features, state.bond_features, noisy.time, noisy.coord_target):
            self.assertEqual(tensor.dtype, torch.float32)
        self.assertEqual(noisy.time.shape, (b,))
        self.assertTrue(bool(((noisy.time >= 0) & (noisy.time <= 1)).all()))
        self.assertFalse(bool(state.bond_features.any()))
        self.assertTrue(torch.equal(noisy.atom_labels, self.batch["atom_types"]))

    def test_padding_is_zero_and_atoms_lie_on_the_simplex(self) -> None:
        noisy = self._sample()
        mask = self.batch["atom_mask"]
        self.assertFalse(bool(noisy.state.coords[~mask].any()))
        self.assertFalse(bool(noisy.state.atom_features[~mask].any()))
        self.assertFalse(bool(noisy.coord_target[~mask].any()))
        real = noisy.state.atom_features[mask]
        self.assertTrue(bool((real > 0).all()))
        self.assertTrue(torch.allclose(real.sum(-1), torch.ones(real.shape[0]), atol=1e-6))

    def test_atom_features_are_the_eq9_state_at_the_shared_time(self) -> None:
        time = torch.tensor([0.0, 0.4, 1.0])
        noisy = self._sample(time=time)
        b = self.batch
        gumbel = self.path.atoms.sample_gumbel(b["atom_mask"], 5, generator=_gen(2))
        config = self.path.gumbel_config
        tau = config.tau_max * torch.exp(-config.lambda_decay * time)[:, None, None]
        logits = (F.one_hot(b["atom_types"], 5).float() + gumbel / config.beta) / tau
        expected = torch.softmax(logits, -1) * b["atom_mask"].unsqueeze(-1)
        self.assertTrue(torch.allclose(noisy.state.atom_features, expected, atol=1e-6))
        expected_coords = interpolate_coordinates(
            sample_gaussian_noise(b["atom_mask"], generator=_gen(1)), b["coords"], time, b["atom_mask"]
        )
        self.assertTrue(torch.allclose(noisy.state.coords, expected_coords, atol=1e-6))

    def test_coordinate_stream_matches_the_coordinate_only_draws(self) -> None:
        noisy = self._sample()
        g = _gen(1)
        b = self.batch
        time = torch.rand((3,), generator=g)
        noise = sample_gaussian_noise(b["atom_mask"], generator=g)
        self.assertTrue(torch.equal(noisy.time, time))
        self.assertTrue(torch.equal(noisy.state.coords, interpolate_coordinates(noise, b["coords"], time, b["atom_mask"])))

    def test_streams_are_independent(self) -> None:
        base = self._sample()
        other_gumbel = self._sample(gumbel_seed=99)
        self.assertTrue(torch.equal(base.time, other_gumbel.time))
        self.assertTrue(torch.equal(base.state.coords, other_gumbel.state.coords))
        self.assertFalse(torch.equal(base.state.atom_features, other_gumbel.state.atom_features))
        other_coordinate = self._sample(coordinate_seed=99, time=base.time)
        self.assertFalse(torch.equal(base.state.coords, other_coordinate.state.coords))
        # With the time pinned, the Gumbel stream alone sets the atom state.
        pinned = self._sample(time=base.time)
        self.assertTrue(torch.equal(pinned.state.atom_features, base.state.atom_features))

    def test_padded_width_does_not_shift_the_gumbel_stream(self) -> None:
        narrow = make_batch([3, 6, 4], width=6)
        wide = {key: value for key, value in narrow.items()}
        extra = 5
        wide["atom_mask"] = F.pad(narrow["atom_mask"], (0, extra))
        wide["atom_types"] = F.pad(narrow["atom_types"], (0, extra))
        wide["coords"] = F.pad(narrow["coords"], (0, 0, 0, extra))
        wide["pair_mask"] = default_pair_mask(wide["atom_mask"])
        time = torch.tensor([0.2, 0.5, 0.9])
        a = self._sample(narrow, time=time).state.atom_features
        b = self._sample(wide, time=time).state.atom_features[:, :6]
        self.assertTrue(torch.equal(a, b))

    def test_input_never_carries_clean_one_hot_labels(self) -> None:
        batch = make_batch([20] * 16, seed=3)
        noisy = self.path.sample(batch["coords"], batch["atom_types"], batch["atom_mask"], batch["atom_counts"],
                                 coordinate_generator=_gen(4), gumbel_generator=_gen(5),
                                 time=torch.ones(16))
        features = noisy.state.atom_features[batch["atom_mask"]]
        labels = batch["atom_types"][batch["atom_mask"]]
        # Never an exact one-hot: every class keeps positive mass ...
        self.assertTrue(bool((features > 0).all()))
        # ... and even at t=1 the input's argmax misses the label often (Property 2).
        miss_rate = float((features.argmax(-1) != labels).float().mean())
        self.assertGreater(miss_rate, 0.2)

    def test_model_state_helper_validates_shapes(self) -> None:
        mask = torch.ones(2, 3, dtype=torch.bool)
        with self.assertRaises(ValueError):
            joint_model_state(torch.zeros(2, 3, 3), torch.zeros(2, 4, 5), mask, torch.tensor([3, 3]))
        with self.assertRaises(ValueError):
            joint_model_state(torch.zeros(2, 3, 3), torch.zeros(2, 3, 5), mask.int(), torch.tensor([3, 3]))


class _ZeroModel(nn.Module):
    """Predicts zero velocity and zero logits; the loss is then a function of the draws only."""

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(atom_feature_dim=5, bond_feature_dim=5, max_atoms=29)
        self.weight = nn.Parameter(torch.zeros(()))

    def forward(self, state, time):
        return SimpleNamespace(
            coord_velocity=torch.zeros_like(state.coords) + 0 * self.weight,
            atom_logits=torch.zeros_like(state.atom_features) + 0 * self.weight,
        )


class JointObjectiveTests(unittest.TestCase):
    def test_loss_report_terms_and_weights(self) -> None:
        batch = make_batch([3, 6, 4])
        weights = LossWeights(coord=0.5, atom=2.0)
        objective = JointCoordinateAtomObjective(weights=weights)
        prepared = objective.prepare_batch(batch, torch.device("cpu"))
        report = objective.loss(small_model(), prepared, {"coordinate": _gen(0), "gumbel": _gen(1)})
        self.assertEqual(report.enabled_terms, ("coord", "atom"))
        self.assertIsNone(report.charge)
        self.assertIsNone(report.bond)
        self.assertTrue(torch.allclose(report.total, 0.5 * report.coord + 2.0 * report.atom))
        self.assertEqual(report.molecules, 3)
        self.assertEqual(report.valid_atoms, 13)
        self.assertEqual(report.valid_pairs, 0)
        report.total.backward()

    def test_coordinate_term_uses_the_same_draws_as_the_coordinate_objective(self) -> None:
        batch = make_batch([3, 6, 4, 5])
        model = _ZeroModel()
        joint = JointCoordinateAtomObjective()
        coord_only = CoordinateObjective()
        device = torch.device("cpu")
        a = joint.loss(model, joint.prepare_batch(batch, device), {"coordinate": _gen(7), "gumbel": _gen(8)})
        b = coord_only.loss(model, coord_only.prepare_batch(batch, device), {"coordinate": _gen(7)})
        self.assertTrue(torch.equal(a.coord, b.coord))
        # Zero logits are the uniform prediction: CE = log K.
        self.assertAlmostEqual(float(a.atom), float(torch.log(torch.tensor(5.0))), places=5)

    def test_prepare_batch_requires_valid_atom_types(self) -> None:
        objective = JointCoordinateAtomObjective()
        batch = make_batch([3, 2])
        missing = {k: v for k, v in batch.items() if k != "atom_types"}
        with self.assertRaises(ValueError):
            objective.prepare_batch(missing, torch.device("cpu"))
        bad = dict(batch)
        bad["atom_types"] = batch["atom_types"].clone()
        bad["atom_types"][0, 0] = 5
        with self.assertRaises(ValueError):
            objective.prepare_batch(bad, torch.device("cpu"))
        # Padding labels are placeholders and may hold anything.
        padded = dict(batch)
        padded["atom_types"] = batch["atom_types"].clone()
        padded["atom_types"][1, 2] = 17
        objective.prepare_batch(padded, torch.device("cpu"))

    def test_metadata_records_paths_and_weights(self) -> None:
        objective = JointCoordinateAtomObjective(gumbel_config=GumbelPathConfig(init="uniform"),
                                                 weights=LossWeights(atom=0.3))
        meta = objective.metadata()
        self.assertEqual(meta["objective"], "joint_coordinate_atom")
        self.assertEqual(meta["gumbel_path_config"]["init"], "uniform")
        self.assertEqual(meta["loss_weights"]["atom"], 0.3)
        self.assertEqual(meta["coordinate_path_config"], {"sigma_coord": 1.0})
        coordinate_meta = CoordinateObjective().metadata()
        self.assertEqual(coordinate_meta["objective"], "coordinate_velocity_mse")
        self.assertNotIn("gumbel_path_config", coordinate_meta)


class LossCompositionTests(unittest.TestCase):
    def test_weights_validate(self) -> None:
        for bad in (-1.0, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                LossWeights(atom=bad)

    def test_combine_requires_a_term_and_skips_disabled_ones(self) -> None:
        with self.assertRaises(ValueError):
            combine_losses(LossWeights(), molecules=1, valid_atoms=1)
        report = combine_losses(LossWeights(coord=3.0, bond=100.0), coord=torch.tensor(2.0), molecules=1,
                                valid_atoms=2)
        self.assertEqual(float(report.total), 6.0)
        self.assertEqual(report.as_floats(), {"coord": 2.0, "total": 6.0})

    def test_per_molecule_stages_match_the_reduced_losses(self) -> None:
        g = _gen(0)
        mask = torch.tensor([[True, True, False], [True, False, False]])
        pred, target = torch.randn(2, 3, 3, generator=g), torch.randn(2, 3, 3, generator=g)
        per, has = per_molecule_mse(pred, target, mask=mask)
        self.assertTrue(torch.allclose(per[has].mean(), mse(pred, target, mask=mask)))
        expected0 = (pred[0, :2] - target[0, :2]).square().mean()
        self.assertTrue(torch.allclose(per[0], expected0))
        logits, labels = torch.randn(2, 3, 5, generator=g), torch.randint(0, 5, (2, 3), generator=g)
        per, has = per_molecule_cross_entropy(logits, labels, mask=mask)
        self.assertTrue(torch.allclose(per[has].mean(), categorical_cross_entropy(logits, labels, mask=mask)))

    def test_one_atom_molecules_contribute_no_pair_term(self) -> None:
        mask = torch.zeros(2, 1, 1, dtype=torch.bool)
        loss = categorical_cross_entropy(torch.randn(2, 1, 1, 5), torch.zeros(2, 1, 1, dtype=torch.long), mask=mask)
        self.assertEqual(float(loss), 0.0)


if __name__ == "__main__":
    unittest.main()
