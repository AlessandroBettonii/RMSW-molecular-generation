"""Phase 4 and Phase 5 joint path, objective, and loss composition.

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

from flows.categorical.fisher_rao_flow import FisherPathConfig, FisherRaoPath
from flows.categorical.gumbel_flow import GumbelPathConfig
from flows.coordinate_flow import center_coordinates, interpolate_coordinates, sample_gaussian_noise
from flows.categorical.base import upper_pair_mask
from flows.joint_path import (
    JointCoordinateAtomPath,
    JointMolecularFisherPath,
    JointMolecularPath,
    default_pair_mask,
    joint_model_state,
)
from models.molecular_generator import EGNNConfig, MolecularGenerator
from training.losses import (
    LossWeights,
    categorical_cross_entropy,
    combine_losses,
    mse,
    per_molecule_cross_entropy,
    per_molecule_mse,
)
from training.objectives import (
    CoordinateObjective,
    JointCoordinateAtomObjective,
    JointMolecularFisherObjective,
    JointMolecularObjective,
)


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


def make_full_batch(counts: list[int], width: int | None = None, seed: int = 0) -> dict[str, torch.Tensor]:
    """``make_batch`` plus random charge classes and a random symmetric bond-class matrix.

    Bonds are drawn on the canonical upper triangle and mirrored; the
    diagonal and padded pairs are ``NO_BOND`` (0), as the batcher produces.
    """
    batch = make_batch(counts, width, seed)
    g = torch.Generator().manual_seed(seed + 1000)
    mask = batch["atom_mask"]
    b, n = mask.shape
    batch["charges"] = torch.randint(0, 3, (b, n), generator=g) * mask
    upper = default_pair_mask(mask) & torch.ones(n, n, dtype=torch.bool).triu(1)
    raw = torch.randint(0, 5, (b, n, n), generator=g) * upper
    batch["bonds"] = raw + raw.transpose(1, 2)
    return batch


def full_generators(coordinate: int = 0, gumbel: int = 1, charge: int = 2, bond: int = 3) -> dict:
    return {"coordinate": _gen(coordinate), "gumbel": _gen(gumbel),
            "charge_gumbel": _gen(charge), "bond_gumbel": _gen(bond)}


def fisher_generators(coordinate: int = 0, atom: int = 1, charge: int = 2, bond: int = 3) -> dict:
    return {"coordinate": _gen(coordinate), "fisher": _gen(atom),
            "charge_fisher": _gen(charge), "bond_fisher": _gen(bond)}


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


class _FullZeroModel(_ZeroModel):
    """Zero velocity and zero logits for all four fields."""

    def forward(self, state, time):
        b, n = state.atom_mask.shape
        return SimpleNamespace(
            coord_velocity=torch.zeros_like(state.coords) + 0 * self.weight,
            atom_logits=torch.zeros_like(state.atom_features) + 0 * self.weight,
            charge_logits=torch.zeros(b, n, 3) + 0 * self.weight,
            bond_logits=torch.zeros(b, n, n, 5) + 0 * self.weight,
        )


class JointMolecularPathTests(unittest.TestCase):
    def setUp(self) -> None:
        self.batch = make_full_batch([3, 6, 4], width=7)
        self.path = JointMolecularPath()

    def _sample(self, batch=None, seeds=(1, 2, 3, 4), **kwargs):
        b = self.batch if batch is None else batch
        return self.path.sample(
            b["coords"], b["atom_types"], b["charges"], b["bonds"], b["atom_mask"], b["atom_counts"],
            b["pair_mask"], coordinate_generator=_gen(seeds[0]), gumbel_generator=_gen(seeds[1]),
            charge_generator=_gen(seeds[2]), bond_generator=_gen(seeds[3]), **kwargs,
        )

    def test_fields_shapes_dtypes_and_labels(self) -> None:
        noisy = self._sample()
        state, (b, n) = noisy.state, self.batch["atom_mask"].shape
        self.assertEqual(state.charge_features.shape, (b, n, 3))
        self.assertEqual(state.bond_features.shape, (b, n, n, 5))
        for tensor in (state.charge_features, state.bond_features):
            self.assertEqual(tensor.dtype, torch.float32)
        self.assertTrue(torch.equal(noisy.charge_labels, self.batch["charges"]))
        self.assertTrue(torch.equal(noisy.bond_labels, self.batch["bonds"]))
        self.assertTrue(torch.equal(noisy.upper_mask, upper_pair_mask(self.batch["pair_mask"])))

    def test_charges_and_bonds_lie_on_the_simplex_and_padding_is_zero(self) -> None:
        noisy = self._sample()
        mask = self.batch["atom_mask"]
        charges = noisy.state.charge_features
        self.assertFalse(bool(charges[~mask].any()))
        self.assertTrue(torch.allclose(charges[mask].sum(-1), torch.ones(int(mask.sum())), atol=1e-6))
        bonds = noisy.state.bond_features[self.batch["pair_mask"]]
        self.assertTrue(bool((bonds > 0).all()))
        self.assertTrue(torch.allclose(bonds.sum(-1), torch.ones(bonds.shape[0]), atol=1e-6))

    def test_coordinate_and_atom_draws_are_bitwise_phase4(self) -> None:
        # The section-8 pairing claim: adding charge and bond streams leaves Phase 4's draws untouched.
        phase5 = self._sample()
        b = self.batch
        phase4 = JointCoordinateAtomPath().sample(
            b["coords"], b["atom_types"], b["atom_mask"], b["atom_counts"], b["pair_mask"],
            coordinate_generator=_gen(1), gumbel_generator=_gen(2))
        self.assertTrue(torch.equal(phase5.time, phase4.time))
        self.assertTrue(torch.equal(phase5.state.coords, phase4.state.coords))
        self.assertTrue(torch.equal(phase5.coord_target, phase4.coord_target))
        self.assertTrue(torch.equal(phase5.state.atom_features, phase4.state.atom_features))

    def test_the_four_streams_are_mutually_independent(self) -> None:
        # Time pinned in every draw, so the coordinate stream supplies only the noise.
        time = torch.tensor([0.3, 0.6, 0.9])
        base = self._sample(time=time)
        for index, field in enumerate(("coords", "atom_features", "charge_features", "bond_features")):
            seeds = [1, 2, 3, 4]
            seeds[index] = 99
            other = self._sample(seeds=tuple(seeds), time=time)
            for name in ("coords", "atom_features", "charge_features", "bond_features"):
                same = torch.equal(getattr(base.state, name), getattr(other.state, name))
                self.assertEqual(same, name != field, f"changing the {field} stream moved {name}")

    def test_model_state_helper_defaults_to_phase4_and_validates_new_fields(self) -> None:
        mask = torch.ones(2, 3, dtype=torch.bool)
        counts = torch.tensor([3, 3])
        state = joint_model_state(torch.zeros(2, 3, 3), torch.zeros(2, 3, 5), mask, counts)
        self.assertIsNone(state.charge_features)
        self.assertFalse(bool(state.bond_features.any()))
        with self.assertRaises(ValueError):
            joint_model_state(torch.zeros(2, 3, 3), torch.zeros(2, 3, 5), mask, counts,
                              charge_features_t=torch.zeros(2, 4, 3))
        with self.assertRaises(ValueError):
            joint_model_state(torch.zeros(2, 3, 3), torch.zeros(2, 3, 5), mask, counts,
                              bond_features_t=torch.zeros(2, 3, 3, 4))
        padded = torch.tensor([[True, True, False], [True, True, True]])
        charges = torch.zeros(2, 3, 3)
        charges[0, 2, 0] = 1.0  # mass on a padded atom
        with self.assertRaises(ValueError):
            joint_model_state(torch.zeros(2, 3, 3), torch.zeros(2, 3, 5), padded, torch.tensor([2, 3]),
                              charge_features_t=charges)


class JointMolecularObjectiveTests(unittest.TestCase):
    def setUp(self) -> None:
        self.objective = JointMolecularObjective()
        self.device = torch.device("cpu")

    def test_terms_streams_and_name(self) -> None:
        self.assertEqual(JointMolecularObjective.terms, ("coord", "atom", "charge", "bond"))
        self.assertEqual(JointMolecularObjective.streams, ("coordinate", "gumbel", "charge_gumbel", "bond_gumbel"))
        self.assertEqual(JointMolecularObjective.name, "joint_coordinate_atom_charge_bond")

    def test_loss_is_the_weighted_sum_of_four_logged_terms(self) -> None:
        weights = LossWeights(coord=0.5, atom=2.0, charge=3.0, bond=0.25)
        objective = JointMolecularObjective(weights=weights)
        batch = make_full_batch([3, 6, 4])
        report = objective.loss(small_model(), objective.prepare_batch(batch, self.device), full_generators())
        self.assertEqual(report.enabled_terms, ("coord", "atom", "charge", "bond"))
        expected = 0.5 * report.coord + 2.0 * report.atom + 3.0 * report.charge + 0.25 * report.bond
        self.assertTrue(torch.allclose(report.total, expected))
        self.assertEqual((report.molecules, report.valid_atoms, report.valid_pairs), (3, 13, 3 + 15 + 6))
        report.total.backward()

    def test_coordinate_and_atom_terms_use_phase4_draws(self) -> None:
        batch = make_full_batch([3, 6, 4, 5])
        phase4 = JointCoordinateAtomObjective()
        a = self.objective.loss(_FullZeroModel(), self.objective.prepare_batch(batch, self.device),
                                full_generators(7, 8))
        b = phase4.loss(_ZeroModel(), phase4.prepare_batch(batch, self.device),
                        {"coordinate": _gen(7), "gumbel": _gen(8)})
        self.assertTrue(torch.equal(a.coord, b.coord))
        self.assertTrue(torch.equal(a.atom, b.atom))
        self.assertAlmostEqual(float(a.charge), float(torch.log(torch.tensor(3.0))), places=5)
        self.assertAlmostEqual(float(a.bond), float(torch.log(torch.tensor(5.0))), places=5)

    def test_prepare_batch_validates_charges_and_bonds(self) -> None:
        batch = make_full_batch([3, 4])
        for missing in ("charges", "bonds"):
            with self.assertRaises(ValueError):
                self.objective.prepare_batch({k: v for k, v in batch.items() if k != missing}, self.device)
        bad = dict(batch, charges=batch["charges"].clone())
        bad["charges"][0, 0] = 3
        with self.assertRaises(ValueError):
            self.objective.prepare_batch(bad, self.device)
        bad = dict(batch, bonds=batch["bonds"].clone())
        bad["bonds"][1, 0, 1] = bad["bonds"][1, 1, 0] = 5
        with self.assertRaises(ValueError):
            self.objective.prepare_batch(bad, self.device)
        asymmetric = dict(batch, bonds=batch["bonds"].clone())
        asymmetric["bonds"][1, 0, 2] = (asymmetric["bonds"][1, 2, 0] + 1) % 5
        with self.assertRaisesRegex(ValueError, "symmetric"):
            self.objective.prepare_batch(asymmetric, self.device)
        # Padding and the diagonal are placeholders and may hold anything.
        padded = dict(batch, charges=batch["charges"].clone(), bonds=batch["bonds"].clone())
        padded["charges"][0, 3] = 17
        padded["bonds"][0, 3, 0] = 9
        padded["bonds"][1, 2, 2] = 4
        self.objective.prepare_batch(padded, self.device)

    def test_metadata_records_terms_weights_and_streams(self) -> None:
        meta = JointMolecularObjective(gumbel_config=GumbelPathConfig(init="uniform"),
                                       weights=LossWeights(atom=0.2)).metadata()
        self.assertEqual(meta["objective"], "joint_coordinate_atom_charge_bond")
        self.assertEqual(meta["loss_terms"], ["coord", "atom", "charge", "bond"])
        self.assertEqual(meta["loss_weights"], {"coord": 1.0, "atom": 0.2, "charge": 1.0, "bond": 1.0})
        self.assertEqual(meta["gumbel_path_config"]["init"], "uniform")
        self.assertEqual(set(meta["rng_streams"]), {"coordinate", "gumbel", "charge_gumbel", "bond_gumbel"})


class JointMolecularFisherPathTests(unittest.TestCase):
    """The four-field Fisher path (md/FISHER_FLOW_IMPLEMENTATION.md §17.4.2, §17.4.8)."""

    FIELDS = ("atom_features", "charge_features", "bond_features")

    def setUp(self) -> None:
        self.batch = make_full_batch([3, 6, 4], width=7)
        self.path = JointMolecularFisherPath()

    def _sample(self, batch=None, seeds=(1, 2, 3, 4), path=None, generators=None, **kwargs):
        b = self.batch if batch is None else batch
        gens = generators or [_gen(seed) for seed in seeds]
        return (path or self.path).sample(
            b["coords"], b["atom_types"], b["charges"], b["bonds"], b["atom_mask"], b["atom_counts"],
            b["pair_mask"], coordinate_generator=gens[0], fisher_generator=gens[1],
            charge_fisher_generator=gens[2], bond_fisher_generator=gens[3], **kwargs,
        )

    def test_fields_shapes_dtypes_and_labels(self) -> None:
        noisy = self._sample()
        state, (b, n) = noisy.state, self.batch["atom_mask"].shape
        self.assertEqual(state.atom_features.shape, (b, n, 5))
        self.assertEqual(state.charge_features.shape, (b, n, 3))
        self.assertEqual(state.bond_features.shape, (b, n, n, 5))
        self.assertEqual(noisy.atom_source.shape, (b, n, 5))
        self.assertEqual(noisy.charge_source.shape, (b, n, 3))
        self.assertEqual(noisy.bond_source.shape, (b, n, n, 5))
        for tensor in (*(getattr(state, f) for f in self.FIELDS), noisy.atom_source, noisy.charge_source,
                       noisy.bond_source):
            self.assertEqual(tensor.dtype, torch.float32)
        self.assertTrue(torch.equal(noisy.atom_labels, self.batch["atom_types"]))
        self.assertTrue(torch.equal(noisy.charge_labels, self.batch["charges"]))
        self.assertTrue(torch.equal(noisy.bond_labels, self.batch["bonds"]))
        self.assertTrue(torch.equal(noisy.upper_mask, upper_pair_mask(self.batch["pair_mask"])))

    def test_gumbel_paths_leave_the_sources_unset(self) -> None:
        b = self.batch
        phase5 = JointMolecularPath().sample(
            b["coords"], b["atom_types"], b["charges"], b["bonds"], b["atom_mask"], b["atom_counts"],
            b["pair_mask"], coordinate_generator=_gen(1), gumbel_generator=_gen(2),
            charge_generator=_gen(3), bond_generator=_gen(4))
        self.assertIsNone(phase5.atom_source)
        self.assertIsNone(phase5.charge_source)
        self.assertIsNone(phase5.bond_source)

    def test_features_lie_on_the_simplex_sources_on_the_sphere_and_padding_is_exactly_zero(self) -> None:
        noisy = self._sample()
        mask, pairs = self.batch["atom_mask"], self.batch["pair_mask"]
        for features, source, valid in (
            (noisy.state.atom_features, noisy.atom_source, mask),
            (noisy.state.charge_features, noisy.charge_source, mask),
            (noisy.state.bond_features, noisy.bond_source, pairs),
        ):
            self.assertFalse(bool(features[~valid].any()))
            self.assertFalse(bool(source[~valid].any()))
            real = features[valid]
            self.assertTrue(bool((real >= 0).all()))
            self.assertTrue(torch.allclose(real.sum(-1), torch.ones(real.shape[0]), atol=1e-6))
            sphere = source[valid]
            self.assertTrue(bool((sphere >= 0).all()))
            self.assertTrue(torch.allclose(sphere.norm(dim=-1), torch.ones(sphere.shape[0]), atol=1e-6))

    def test_bond_state_and_source_are_bitwise_symmetric_with_a_zero_diagonal(self) -> None:
        noisy = self._sample()
        for tensor in (noisy.state.bond_features, noisy.bond_source):
            self.assertTrue(torch.equal(tensor, tensor.transpose(1, 2)))
            self.assertFalse(bool(tensor.diagonal(dim1=1, dim2=2).any()))

    def test_features_are_the_squared_geodesic_state_from_the_recorded_source(self) -> None:
        time = torch.tensor([0.0, 0.4, 0.8])
        noisy = self._sample(time=time)
        b, fisher = self.batch, FisherRaoPath()
        upper = noisy.upper_mask
        cases = (
            (noisy.state.atom_features, noisy.atom_source, b["atom_types"], b["atom_mask"]),
            (noisy.state.charge_features, noisy.charge_source, b["charges"], b["atom_mask"]),
            (noisy.state.bond_features, noisy.bond_source, b["bonds"], upper),
        )
        for features, source, labels, mask in cases:
            x_t = fisher.interpolate(torch.where(mask[..., None], source, torch.zeros_like(source)),
                                     labels, time, mask)
            expected = x_t * x_t
            self.assertTrue(torch.equal(features[mask], expected[mask]))
        # t = 0 is the prior itself; the clean label is not readable from it.
        self.assertTrue(torch.allclose(noisy.state.atom_features[0], noisy.atom_source[0] ** 2))

    def test_time_and_coordinate_draws_are_bitwise_phase5(self) -> None:
        # §17.4.8: the pairing claim.  Same coordinate seed, same time, coords_t,
        # coord_target and coordinate generator state as the Gumbel four-field path.
        b = self.batch
        fisher_gens = [_gen(s) for s in (1, 2, 3, 4)]
        gumbel_coordinate = _gen(1)
        fisher = self._sample(generators=fisher_gens)
        gumbel = JointMolecularPath().sample(
            b["coords"], b["atom_types"], b["charges"], b["bonds"], b["atom_mask"], b["atom_counts"],
            b["pair_mask"], coordinate_generator=gumbel_coordinate, gumbel_generator=_gen(2),
            charge_generator=_gen(3), bond_generator=_gen(4))
        self.assertTrue(torch.equal(fisher.time, gumbel.time))
        self.assertTrue(torch.equal(fisher.state.coords, gumbel.state.coords))
        self.assertTrue(torch.equal(fisher.coord_target, gumbel.coord_target))
        self.assertTrue(torch.equal(fisher_gens[0].get_state(), gumbel_coordinate.get_state()))
        self.assertTrue(torch.equal(fisher.upper_mask, gumbel.upper_mask))
        for name in ("atom_mask", "atom_counts", "pair_mask"):
            self.assertTrue(torch.equal(getattr(fisher.state, name), getattr(gumbel.state, name)))

    def test_each_stream_moves_only_its_own_field(self) -> None:
        time = torch.tensor([0.3, 0.6, 0.9])
        base = self._sample(time=time)
        names = ("coords", *self.FIELDS)
        for index, field in enumerate(names):
            seeds = [1, 2, 3, 4]
            seeds[index] = 99
            other = self._sample(seeds=tuple(seeds), time=time)
            for name in names:
                same = torch.equal(getattr(base.state, name), getattr(other.state, name))
                self.assertEqual(same, name != field, f"changing the {field} stream moved {name}")

    def test_each_fisher_stream_draws_exactly_mask_count_times_k(self) -> None:
        gens = [_gen(s) for s in (1, 2, 3, 4)]
        self._sample(generators=gens)
        mask, upper = self.batch["atom_mask"], upper_pair_mask(self.batch["pair_mask"])
        for generator, count, k in ((gens[1], int(mask.sum()), 5), (gens[2], int(mask.sum()), 3),
                                    (gens[3], int(upper.sum()), 5)):
            reference = _gen(int(generator.initial_seed()))
            torch.rand((count, k), generator=reference)
            self.assertTrue(torch.equal(generator.get_state(), reference.get_state()))

    def test_padded_width_does_not_shift_the_fisher_streams(self) -> None:
        time = torch.tensor([0.3, 0.6, 0.9])
        narrow = make_full_batch([3, 6, 4], width=6)
        wide = {k: v.clone() for k, v in narrow.items()}
        b, n = narrow["atom_mask"].shape
        pad = 3
        wide["atom_mask"] = F.pad(narrow["atom_mask"], (0, pad))
        wide["coords"] = F.pad(narrow["coords"], (0, 0, 0, pad))
        wide["atom_types"] = F.pad(narrow["atom_types"], (0, pad))
        wide["charges"] = F.pad(narrow["charges"], (0, pad))
        wide["bonds"] = F.pad(narrow["bonds"], (0, pad, 0, pad))
        wide["pair_mask"] = default_pair_mask(wide["atom_mask"])
        a = self._sample(batch=narrow, time=time)
        c = self._sample(batch=wide, time=time)
        for name in self.FIELDS:
            wide_field = getattr(c.state, name)
            narrow_field = getattr(a.state, name)
            trimmed = wide_field[:, :n, :n] if name == "bond_features" else wide_field[:, :n]
            self.assertTrue(torch.equal(trimmed, narrow_field), name)
            self.assertFalse(bool(wide_field[:, n:].any()), name)

    def test_sphere_network_input_changes_only_the_categorical_features(self) -> None:
        sphere = JointMolecularFisherPath(fisher_config=FisherPathConfig(network_input="sphere"))
        a = self._sample()
        c = self._sample(path=sphere)
        self.assertTrue(torch.equal(a.time, c.time))
        self.assertTrue(torch.equal(a.state.coords, c.state.coords))
        self.assertTrue(torch.equal(a.bond_source, c.bond_source))
        for name in self.FIELDS:
            self.assertFalse(torch.equal(getattr(a.state, name), getattr(c.state, name)), name)
            self.assertTrue(torch.equal(getattr(c.state, name) ** 2, getattr(a.state, name)), name)

    def test_input_never_carries_clean_one_hot_labels_before_t_one(self) -> None:
        noisy = self._sample(time=torch.tensor([0.1, 0.5, 0.99]))
        mask, pairs = self.batch["atom_mask"], self.batch["pair_mask"]
        for features, valid in ((noisy.state.atom_features, mask), (noisy.state.charge_features, mask),
                                (noisy.state.bond_features, pairs)):
            self.assertTrue(bool((features[valid].max(dim=-1).values < 1.0).all()))

    def test_one_atom_molecules_draw_no_bond_prior(self) -> None:
        batch = make_full_batch([1, 1])
        gens = [_gen(s) for s in (1, 2, 3, 4)]
        bond_before = gens[3].get_state()
        noisy = self._sample(batch=batch, generators=gens)
        self.assertTrue(torch.equal(gens[3].get_state(), bond_before))
        self.assertFalse(bool(noisy.state.bond_features.any()))

    def test_rejects_bad_shapes_and_class_counts(self) -> None:
        b = self.batch
        with self.assertRaises(ValueError):
            JointMolecularFisherPath(charge_classes=1)
        with self.assertRaises(ValueError):
            self.path.sample(b["coords"], b["atom_types"], b["charges"], b["bonds"][:, :-1], b["atom_mask"],
                             b["atom_counts"])
        with self.assertRaises(ValueError):
            self._sample(time=torch.tensor([0.5, 0.5]))


class _FisherProbeModel(_FullZeroModel):
    """Logits that read the categorical state, so the CE depends on the Fisher draws."""

    def forward(self, state, time):
        b, n = state.atom_mask.shape
        bond = state.bond_features * 3.0
        return SimpleNamespace(
            coord_velocity=state.coords * 0.5 + 0 * self.weight,
            atom_logits=state.atom_features * 4.0 + 0 * self.weight,
            charge_logits=state.charge_features * 2.0 + 0 * self.weight,
            bond_logits=bond + 0 * self.weight,
        )


class JointMolecularFisherObjectiveTests(unittest.TestCase):
    def setUp(self) -> None:
        self.objective = JointMolecularFisherObjective()
        self.device = torch.device("cpu")

    def test_terms_streams_and_name(self) -> None:
        self.assertEqual(JointMolecularFisherObjective.terms, ("coord", "atom", "charge", "bond"))
        self.assertEqual(JointMolecularFisherObjective.streams,
                         ("coordinate", "fisher", "charge_fisher", "bond_fisher"))
        self.assertEqual(JointMolecularFisherObjective.name, "joint_coordinate_atom_charge_bond_fisher")

    def test_loss_is_the_weighted_sum_of_four_logged_terms(self) -> None:
        weights = LossWeights(coord=0.5, atom=2.0, charge=3.0, bond=0.25)
        objective = JointMolecularFisherObjective(weights=weights)
        batch = make_full_batch([3, 6, 4])
        report = objective.loss(small_model(), objective.prepare_batch(batch, self.device), fisher_generators())
        self.assertEqual(report.enabled_terms, ("coord", "atom", "charge", "bond"))
        expected = 0.5 * report.coord + 2.0 * report.atom + 3.0 * report.charge + 0.25 * report.bond
        self.assertTrue(torch.allclose(report.total, expected))
        self.assertEqual((report.molecules, report.valid_atoms, report.valid_pairs), (3, 13, 3 + 15 + 6))
        self.assertTrue(all(bool(torch.isfinite(v)) for v in (report.coord, report.atom, report.charge,
                                                              report.bond)))
        report.total.backward()

    def test_categorical_terms_are_the_hand_computed_cross_entropy(self) -> None:
        # §22: the Fisher terms are the same CE Phase 5 minimises, on a different state.
        batch = make_full_batch([3, 6, 4, 2])
        model = _FisherProbeModel()
        prepared = self.objective.prepare_batch(batch, self.device)
        report = self.objective.loss(model, prepared, fisher_generators(5, 6, 7, 8))
        noisy = self.objective.path.sample(
            prepared.coords, prepared.atom_types, prepared.charges, prepared.bonds, prepared.atom_mask,
            prepared.atom_counts, prepared.pair_mask, coordinate_generator=_gen(5), fisher_generator=_gen(6),
            charge_fisher_generator=_gen(7), bond_fisher_generator=_gen(8))
        prediction = model(noisy.state, noisy.time)
        mask = prepared.atom_mask
        self.assertTrue(torch.equal(report.atom, categorical_cross_entropy(
            prediction.atom_logits, prepared.atom_types, mask=mask)))
        self.assertTrue(torch.equal(report.charge, categorical_cross_entropy(
            prediction.charge_logits, prepared.charges, mask=mask)))
        self.assertTrue(torch.equal(report.bond, categorical_cross_entropy(
            prediction.bond_logits, prepared.bonds, mask=noisy.upper_mask)))
        self.assertTrue(torch.equal(report.coord, mse(prediction.coord_velocity, noisy.coord_target, mask=mask)))

    def test_coordinate_term_and_stream_are_bitwise_phase5(self) -> None:
        batch = make_full_batch([3, 6, 4, 5])
        gumbel = JointMolecularObjective()
        fisher_gens = fisher_generators(7, 8, 9, 10)
        gumbel_gens = full_generators(7, 8, 9, 10)
        a = self.objective.loss(_FullZeroModel(), self.objective.prepare_batch(batch, self.device), fisher_gens)
        b = gumbel.loss(_FullZeroModel(), gumbel.prepare_batch(batch, self.device), gumbel_gens)
        self.assertTrue(torch.equal(a.coord, b.coord))
        self.assertTrue(torch.equal(fisher_gens["coordinate"].get_state(), gumbel_gens["coordinate"].get_state()))
        # Zero logits are the uniform prediction whatever the state: CE = log K on every field.
        self.assertTrue(torch.equal(a.atom, b.atom))
        self.assertAlmostEqual(float(a.charge), float(torch.log(torch.tensor(3.0))), places=5)
        self.assertAlmostEqual(float(a.bond), float(torch.log(torch.tensor(5.0))), places=5)

    def test_does_not_consume_any_gumbel_stream(self) -> None:
        batch = make_full_batch([3, 4])
        report = self.objective.loss(_FullZeroModel(), self.objective.prepare_batch(batch, self.device),
                                     fisher_generators())
        self.assertTrue(bool(torch.isfinite(report.total)))
        with self.assertRaises(KeyError):
            self.objective.loss(_FullZeroModel(), self.objective.prepare_batch(batch, self.device),
                                full_generators())

    def test_prepare_batch_is_the_phase5_preparation(self) -> None:
        batch = make_full_batch([3, 4])
        gumbel = JointMolecularObjective()
        a = self.objective.prepare_batch(batch, self.device)
        b = gumbel.prepare_batch(batch, self.device)
        for name in ("coords", "atom_mask", "atom_counts", "pair_mask", "atom_types", "charges", "bonds"):
            self.assertTrue(torch.equal(getattr(a, name), getattr(b, name)), name)
        asymmetric = dict(batch, bonds=batch["bonds"].clone())
        asymmetric["bonds"][1, 0, 2] = (asymmetric["bonds"][1, 2, 0] + 1) % 5
        for objective in (self.objective, gumbel):
            with self.assertRaisesRegex(ValueError, "symmetric"):
                objective.prepare_batch(asymmetric, self.device)
            with self.assertRaises(ValueError):
                objective.prepare_batch({k: v for k, v in batch.items() if k != "charges"}, self.device)

    def test_metadata_publishes_fisher_config_and_never_gumbel_config(self) -> None:
        config = FisherPathConfig(inference_field="mixture_logs")
        meta = JointMolecularFisherObjective(fisher_config=config, weights=LossWeights(atom=0.2)).metadata()
        self.assertEqual(meta["objective"], "joint_coordinate_atom_charge_bond_fisher")
        self.assertEqual(meta["loss_terms"], ["coord", "atom", "charge", "bond"])
        self.assertEqual(meta["loss_weights"], {"coord": 1.0, "atom": 0.2, "charge": 1.0, "bond": 1.0})
        self.assertEqual(meta["fisher_path_config"], config.to_dict())
        self.assertEqual(meta["coordinate_path_config"], {"sigma_coord": 1.0})
        self.assertNotIn("gumbel_path_config", meta)
        self.assertNotIn("loss_time_weighting", meta)
        self.assertEqual(set(meta["rng_streams"]), {"coordinate", "fisher", "charge_fisher", "bond_fisher"})
        # The Phase 5 objective's metadata gains nothing (§18.3).
        self.assertNotIn("fisher_path_config", JointMolecularObjective().metadata())

    def test_metadata_keys_match_phase5_except_the_path_config(self) -> None:
        fisher = set(self.objective.metadata())
        gumbel = set(JointMolecularObjective().metadata())
        self.assertEqual(fisher - gumbel, {"fisher_path_config"})
        self.assertEqual(gumbel - fisher, {"gumbel_path_config"})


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
