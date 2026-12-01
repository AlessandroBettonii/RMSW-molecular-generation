"""Trainer with the Phase 4 and Phase 5 joint objectives: epochs, validation, checkpoints, resume."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import torch

from flows.categorical.gumbel_flow import GumbelPathConfig
from training.losses import (
    LossTimeWeighting,
    LossWeights,
    categorical_cross_entropy,
    coordinate_velocity_loss,
    per_molecule_coordinate_velocity_loss,
    per_molecule_cross_entropy,
)
from training.objectives import CoordinateObjective, JointCoordinateAtomObjective, JointMolecularObjective
from training.trainer import (
    TrainingConfig,
    fit_coordinate_flow,
    fit_joint_flow,
    fit_molecular_flow,
    read_checkpoint,
    train_epoch,
    validate_epoch,
)

from test_joint_path import _ZeroModel, make_batch, make_full_batch, small_model


def _loader(seed: int = 0) -> list[dict[str, torch.Tensor]]:
    return [make_batch([4, 6, 5], seed=seed), make_batch([3, 3], seed=seed + 1), make_batch([7, 2, 5, 4], seed=seed + 2)]


def _constant_lr_config(**kwargs) -> TrainingConfig:
    # A constant schedule makes a split run comparable to an uninterrupted one.
    return TrainingConfig(learning_rate=1e-3, min_learning_rate=1e-3, warmup_fraction=0.0, **kwargs)


def _weights(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


class JointTrainEpochTests(unittest.TestCase):
    def test_reports_each_term_and_trains_the_atom_head(self) -> None:
        model = small_model()
        objective = JointCoordinateAtomObjective()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        before = model.atom_head.projection[-1].weight.detach().clone()
        result = train_epoch(model, _loader(), optimizer, device="cpu", objective=objective,
                             generators={"coordinate": torch.Generator().manual_seed(0),
                                         "gumbel": torch.Generator().manual_seed(1)})
        self.assertEqual(set(result), {"coord", "atom", "total", "molecules", "valid_atoms", "optimizer_steps"})
        self.assertAlmostEqual(result["total"], result["coord"] + result["atom"], places=5)
        self.assertEqual(result["molecules"], 9)
        self.assertEqual(result["valid_atoms"], 39)
        self.assertEqual(result["optimizer_steps"], 3)
        self.assertFalse(torch.equal(before, model.atom_head.projection[-1].weight))

    def test_missing_stream_is_rejected(self) -> None:
        model = small_model()
        with self.assertRaises(ValueError):
            train_epoch(model, _loader(), torch.optim.AdamW(model.parameters()), device="cpu",
                        objective=JointCoordinateAtomObjective(),
                        generators={"coordinate": torch.Generator().manual_seed(0)})


class JointValidationTests(unittest.TestCase):
    def test_validation_is_repeatable(self) -> None:
        model = small_model()
        objective = JointCoordinateAtomObjective()
        seeds = TrainingConfig().validation_stream_seeds()
        a = validate_epoch(model, _loader(), device="cpu", objective=objective, seeds=seeds)
        b = validate_epoch(model, _loader(), device="cpu", objective=objective, seeds=seeds)
        self.assertEqual(a, b)

    def test_validation_coordinate_draws_match_the_coordinate_objective(self) -> None:
        # With a zero predictor the coordinate loss depends only on (t, z).
        seeds = TrainingConfig().validation_stream_seeds()
        joint = validate_epoch(_ZeroModel(), _loader(), device="cpu",
                               objective=JointCoordinateAtomObjective(), seeds=seeds)
        coord = validate_epoch(_ZeroModel(), _loader(), device="cpu", objective=CoordinateObjective(), seeds=seeds)
        self.assertEqual(joint["coord"], coord["coord"])

    def test_stream_seeds_are_distinct(self) -> None:
        config = TrainingConfig()
        # Phase 4's coordinate and gumbel seeds are unchanged by Phase 5's two new streams.
        self.assertEqual(config.training_stream_seeds(),
                         {"coordinate": 101, "gumbel": 401, "charge_gumbel": 601, "bond_gumbel": 701})
        self.assertEqual(config.validation_stream_seeds(),
                         {"coordinate": 1_000_003, "gumbel": 1_000_506,
                          "charge_gumbel": 1_000_610, "bond_gumbel": 1_000_712})
        with self.assertRaises(ValueError):
            TrainingConfig(coordinate_seed=5, gumbel_seed=5)


class JointFitTests(unittest.TestCase):
    def test_checkpoint_records_objective_and_both_streams(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            history = fit_joint_flow(
                small_model(), _loader(), _loader(seed=10), _constant_lr_config(epochs=1),
                gumbel_config=GumbelPathConfig(init="uniform"), loss_weights=LossWeights(atom=0.5),
                device="cpu", checkpoint_dir=directory, log_interval=1,
            )
            checkpoint = read_checkpoint(Path(directory) / "last.pt")
            self.assertTrue((Path(directory) / "best.pt").exists())
        self.assertEqual(checkpoint["objective"], "joint_coordinate_atom")
        self.assertEqual(checkpoint["gumbel_path_config"]["init"], "uniform")
        self.assertEqual(checkpoint["loss_weights"]["atom"], 0.5)
        self.assertIn("coordinate_generator", checkpoint["rng_state"])
        self.assertIn("gumbel_generator", checkpoint["rng_state"])
        self.assertEqual(checkpoint["training_config"]["gumbel_seed"], 401)
        self.assertEqual(set(history[0]["validation"]), {"coord", "atom", "total", "molecules", "valid_atoms"})

    def test_resume_continues_exactly(self) -> None:
        straight = small_model()
        fit_joint_flow(straight, _loader(), None, _constant_lr_config(epochs=None, max_optimizer_steps=5),
                       device="cpu")
        with tempfile.TemporaryDirectory() as directory:
            first = small_model()
            fit_joint_flow(first, _loader(), _loader(seed=10),
                           _constant_lr_config(epochs=None, max_optimizer_steps=2),
                           device="cpu", checkpoint_dir=directory)
            resumed = small_model()
            torch.manual_seed(123)  # global RNG must come from the checkpoint, not from here
            fit_joint_flow(resumed, _loader(), _loader(seed=10),
                           _constant_lr_config(epochs=None, max_optimizer_steps=5),
                           device="cpu", checkpoint_dir=directory, resume_from=Path(directory) / "last.pt")
        expected, actual = _weights(straight), _weights(resumed)
        for name in expected:
            self.assertTrue(torch.allclose(expected[name], actual[name], atol=1e-6), name)

    def test_resume_rejects_a_different_objective_or_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            fit_joint_flow(small_model(), _loader(), _loader(seed=10),
                           _constant_lr_config(epochs=None, max_optimizer_steps=1),
                           device="cpu", checkpoint_dir=directory)
            last = Path(directory) / "last.pt"
            with self.assertRaises(ValueError):
                fit_joint_flow(small_model(), _loader(), _loader(seed=10),
                               _constant_lr_config(epochs=None, max_optimizer_steps=2),
                               gumbel_config=GumbelPathConfig(beta=5.0),
                               device="cpu", checkpoint_dir=directory, resume_from=last)
            with self.assertRaises(ValueError):
                fit_coordinate_flow(small_model(), _loader(), _loader(seed=10),
                                    _constant_lr_config(epochs=None, max_optimizer_steps=2),
                                    device="cpu", checkpoint_dir=directory, resume_from=last)

    def test_resume_rejects_a_different_model_capacity(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            fit_joint_flow(small_model(), _loader(), _loader(seed=10),
                           _constant_lr_config(epochs=None, max_optimizer_steps=1),
                           device="cpu", checkpoint_dir=directory)
            with self.assertRaisesRegex(ValueError, "hidden_dim"):
                fit_joint_flow(small_model(hidden_dim=32), _loader(), _loader(seed=10),
                               _constant_lr_config(epochs=None, max_optimizer_steps=2),
                               device="cpu", checkpoint_dir=directory,
                               resume_from=Path(directory) / "last.pt")


def _full_loader(seed: int = 0) -> list[dict[str, torch.Tensor]]:
    return [make_full_batch([4, 6, 5], seed=seed), make_full_batch([3, 2], seed=seed + 1),
            make_full_batch([7, 1, 5, 4], seed=seed + 2)]


class Phase5SeedTests(unittest.TestCase):
    def test_new_seeds_resolve_distinctly_and_are_recorded(self) -> None:
        config = TrainingConfig(seed=10)
        recorded = config.to_dict()
        self.assertEqual((recorded["charge_gumbel_seed"], recorded["bond_gumbel_seed"]), (611, 711))
        self.assertEqual((recorded["validation_charge_gumbel_seed"], recorded["validation_bond_gumbel_seed"]),
                         (1_000_013 + 607, 1_000_013 + 709))
        self.assertEqual(len(set(config.training_stream_seeds().values())), 4)
        self.assertEqual(len(set(config.validation_stream_seeds().values())), 4)

    def test_colliding_seeds_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TrainingConfig(charge_gumbel_seed=401)  # the atom stream's default
        with self.assertRaises(ValueError):
            TrainingConfig(validation_bond_gumbel_seed=1_000_506)


class Phase5FitTests(unittest.TestCase):
    def test_a_two_step_four_term_fit_runs_and_checkpoints(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model = small_model()
            charge_head = model.charge_head.projection[-1].weight.detach().clone()
            bond_head = model.bond_head.projection[-1].weight.detach().clone()
            history = fit_molecular_flow(model, _full_loader(), _full_loader(seed=10),
                                         _constant_lr_config(epochs=None, max_optimizer_steps=2),
                                         device="cpu", checkpoint_dir=directory, log_interval=1)
            checkpoint = read_checkpoint(Path(directory) / "last.pt")
        self.assertEqual(checkpoint["objective"], "joint_coordinate_atom_charge_bond")
        self.assertEqual(checkpoint["loss_terms"], ["coord", "atom", "charge", "bond"])
        for stream in ("coordinate", "gumbel", "charge_gumbel", "bond_gumbel"):
            self.assertIn(f"{stream}_generator", checkpoint["rng_state"])
        self.assertEqual(checkpoint["training_config"]["bond_gumbel_seed"], 701)
        train = history[0]["train"]
        self.assertEqual(set(train), {"coord", "atom", "charge", "bond", "total", "molecules", "valid_atoms",
                                      "valid_pairs", "optimizer_steps"})
        self.assertEqual(train["valid_pairs"], 6 + 15 + 10 + 3 + 1)  # first two batches: [4,6,5] and [3,2]
        self.assertFalse(torch.equal(charge_head, model.charge_head.projection[-1].weight))
        self.assertFalse(torch.equal(bond_head, model.bond_head.projection[-1].weight))

    def test_validation_reports_four_terms_and_pairs(self) -> None:
        seeds = TrainingConfig().validation_stream_seeds()
        result = validate_epoch(small_model(), _full_loader(), device="cpu", objective=JointMolecularObjective(),
                                seeds=seeds)
        self.assertEqual(result["valid_pairs"], 6 + 15 + 10 + 3 + 1 + 21 + 0 + 10 + 6)
        self.assertEqual(result, validate_epoch(small_model(), _full_loader(), device="cpu",
                                                objective=JointMolecularObjective(), seeds=seeds))

    def test_resume_continues_exactly(self) -> None:
        straight = small_model()
        fit_molecular_flow(straight, _full_loader(), None, _constant_lr_config(epochs=None, max_optimizer_steps=5),
                           device="cpu")
        with tempfile.TemporaryDirectory() as directory:
            fit_molecular_flow(small_model(), _full_loader(), _full_loader(seed=10),
                               _constant_lr_config(epochs=None, max_optimizer_steps=2),
                               device="cpu", checkpoint_dir=directory)
            resumed = small_model()
            torch.manual_seed(123)
            fit_molecular_flow(resumed, _full_loader(), _full_loader(seed=10),
                               _constant_lr_config(epochs=None, max_optimizer_steps=5),
                               device="cpu", checkpoint_dir=directory, resume_from=Path(directory) / "last.pt")
        expected, actual = _weights(straight), _weights(resumed)
        for name in expected:
            self.assertTrue(torch.allclose(expected[name], actual[name], atol=1e-6), name)

    def test_resume_across_phases_or_weights_is_refused_naming_the_field(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            fit_joint_flow(small_model(), _full_loader(), _full_loader(seed=10),
                           _constant_lr_config(epochs=None, max_optimizer_steps=1),
                           device="cpu", checkpoint_dir=directory)
            with self.assertRaisesRegex(ValueError, "objective"):
                fit_molecular_flow(small_model(), _full_loader(), _full_loader(seed=10),
                                   _constant_lr_config(epochs=None, max_optimizer_steps=2), device="cpu",
                                   checkpoint_dir=directory, resume_from=Path(directory) / "last.pt")
        with tempfile.TemporaryDirectory() as directory:
            fit_molecular_flow(small_model(), _full_loader(), _full_loader(seed=10),
                               _constant_lr_config(epochs=None, max_optimizer_steps=1),
                               device="cpu", checkpoint_dir=directory)
            with self.assertRaisesRegex(ValueError, "loss_weights"):
                fit_molecular_flow(small_model(), _full_loader(), _full_loader(seed=10),
                                   _constant_lr_config(epochs=None, max_optimizer_steps=2),
                                   loss_weights=LossWeights(atom=0.2), device="cpu",
                                   checkpoint_dir=directory, resume_from=Path(directory) / "last.pt")


# Upstream's QM9 loss weights (olsdavis/fisher-flow, configs/experiment/qm_clean_sfm.yaml).
UPSTREAM_WEIGHTS = LossWeights(coord=3.0, atom=0.4, charge=1.0, bond=2.0)
FLOWMOL = LossTimeWeighting(kind="flowmol")


def _full_generators(seed: int = 0) -> dict[str, torch.Generator]:
    names = ("coordinate", "gumbel", "charge_gumbel", "bond_gumbel")
    return {name: torch.Generator().manual_seed(seed + offset) for offset, name in enumerate(names)}


def _per_molecule_terms(objective: JointMolecularObjective, model, prepared, seed: int = 0):
    """Replay ``objective.loss``'s draws and forward pass; return per-molecule terms and the time."""
    generators = _full_generators(seed)
    noisy = objective.path.sample(
        prepared.coords, prepared.atom_types, prepared.charges, prepared.bonds, prepared.atom_mask,
        prepared.atom_counts, prepared.pair_mask,
        coordinate_generator=generators["coordinate"], gumbel_generator=generators["gumbel"],
        charge_generator=generators["charge_gumbel"], bond_generator=generators["bond_gumbel"],
    )
    prediction = model(noisy.state, noisy.time)
    mask = prepared.atom_mask
    terms = {
        "coord": per_molecule_coordinate_velocity_loss(prediction.coord_velocity, noisy.coord_target, mask),
        "atom": per_molecule_cross_entropy(prediction.atom_logits, noisy.atom_labels, mask=mask),
        "charge": per_molecule_cross_entropy(prediction.charge_logits, noisy.charge_labels, mask=mask),
        "bond": per_molecule_cross_entropy(prediction.bond_logits, noisy.bond_labels, mask=noisy.upper_mask),
    }
    return terms, noisy.time, (prediction, noisy)


class LossTimeWeightingTests(unittest.TestCase):
    def test_weight_is_upstreams_clamped_odds_and_the_endpoint_frame_adds_one_minus_t_squared(self) -> None:
        time = torch.tensor([0.0, 0.02, 0.25, 0.5, 0.6, 0.9, 1.0], dtype=torch.float64)
        expected = torch.tensor([0.05, 0.05, 1 / 3, 1.0, 1.5, 1.5, 1.5], dtype=torch.float64)
        for term in ("atom", "charge", "bond"):
            self.assertTrue(torch.allclose(FLOWMOL.weights(time, term), expected, atol=1e-12), term)
        endpoint = FLOWMOL.weights(time, "coord")
        self.assertTrue(torch.allclose(endpoint, expected * (1 - time) ** 2, atol=1e-12))
        self.assertEqual(float(endpoint[-1]), 0.0)  # t = 1: inf odds are clamped, then (1-t)^2 = 0; no NaN
        velocity = LossTimeWeighting(kind="flowmol", coord_frame="velocity").weights(time, "coord")
        self.assertTrue(torch.allclose(velocity, expected, atol=1e-12))
        self.assertTrue(torch.equal(LossTimeWeighting().weights(time, "coord"), torch.ones_like(time)))

    def test_config_is_validated_and_serializable(self) -> None:
        self.assertEqual(FLOWMOL.to_dict(),
                         {"kind": "flowmol", "clamp_min": 0.05, "clamp_max": 1.5, "coord_frame": "endpoint"})
        self.assertFalse(LossTimeWeighting().enabled)
        for bad in ({"kind": "cosine"}, {"kind": "flowmol", "coord_frame": "x"},
                    {"kind": "flowmol", "clamp_min": 2.0}, {"kind": "flowmol", "clamp_min": -0.1},
                    {"kind": "flowmol", "clamp_max": float("inf")}, {"coord_frame": "velocity"},
                    {"clamp_max": 2.0}):
            with self.assertRaises(ValueError, msg=str(bad)):
                LossTimeWeighting(**bad)
        with self.assertRaises(ValueError):
            FLOWMOL.weights(torch.zeros(2), "energy")

    def test_default_objective_is_bitwise_unchanged_and_publishes_no_new_key(self) -> None:
        model, objective = small_model(), JointMolecularObjective(weights=UPSTREAM_WEIGHTS)
        prepared = objective.prepare_batch(make_full_batch([7, 1, 5, 4]), torch.device("cpu"))
        with torch.no_grad():
            report = objective.loss(model, prepared, _full_generators())
            _, _, (prediction, noisy) = _per_molecule_terms(objective, model, prepared)
        mask = prepared.atom_mask
        # The pre-change formula, term by term, with the public full-reduction helpers.
        coord = coordinate_velocity_loss(prediction.coord_velocity, noisy.coord_target, mask)
        atom = categorical_cross_entropy(prediction.atom_logits, noisy.atom_labels, mask=mask)
        charge = categorical_cross_entropy(prediction.charge_logits, noisy.charge_labels, mask=mask)
        bond = categorical_cross_entropy(prediction.bond_logits, noisy.bond_labels, mask=noisy.upper_mask)
        expected_total = 3.0 * coord + 0.4 * atom + 1.0 * charge + 2.0 * bond
        for name, value in (("coord", coord), ("atom", atom), ("charge", charge), ("bond", bond),
                            ("total", expected_total)):
            self.assertTrue(torch.equal(getattr(report, name), value), name)
        for default in (JointCoordinateAtomObjective(), JointMolecularObjective()):
            metadata = default.metadata()
            self.assertNotIn("loss_time_weighting", metadata)
            self.assertEqual(metadata, type(default)(time_weighting=LossTimeWeighting()).metadata())

    def test_flowmol_total_matches_a_hand_computation_and_terms_stay_unweighted(self) -> None:
        model = small_model()
        unweighted = JointMolecularObjective(weights=UPSTREAM_WEIGHTS)
        prepared = unweighted.prepare_batch(make_full_batch([7, 1, 5, 4]), torch.device("cpu"))
        with torch.no_grad():
            plain = unweighted.loss(model, prepared, _full_generators())
            terms, time, _ = _per_molecule_terms(unweighted, model, prepared)
        odds = (time / (1 - time)).clamp(0.05, 1.5)
        for frame, coord_factor in (("endpoint", (1 - time) ** 2), ("velocity", torch.ones_like(time))):
            objective = JointMolecularObjective(
                weights=UPSTREAM_WEIGHTS, time_weighting=LossTimeWeighting(kind="flowmol", coord_frame=frame))
            with torch.no_grad():
                report = objective.loss(model, prepared, _full_generators())
            expected = 0.0
            for name, (values, has_entries) in terms.items():
                weight = odds * coord_factor if name == "coord" else odds
                expected = expected + getattr(UPSTREAM_WEIGHTS, name) * (weight * values)[has_entries].mean()
                self.assertTrue(torch.equal(getattr(report, name), getattr(plain, name)), (frame, name))
            self.assertTrue(torch.allclose(report.total, expected, atol=1e-6), frame)
            self.assertFalse(torch.allclose(report.total, plain.total), frame)
            self.assertEqual(objective.metadata()["loss_time_weighting"]["coord_frame"], frame)
        # The one-atom molecule has no bond entries and must not enter the bond mean.
        self.assertFalse(bool(terms["bond"][1][1]))

    def test_phase4_objective_weights_its_two_terms(self) -> None:
        model = small_model()
        batch = JointCoordinateAtomObjective().prepare_batch(make_batch([4, 6, 5]), torch.device("cpu"))
        streams = lambda: {"coordinate": torch.Generator().manual_seed(0), "gumbel": torch.Generator().manual_seed(1)}
        with torch.no_grad():
            plain = JointCoordinateAtomObjective(weights=LossWeights(coord=3.0, atom=0.4)).loss(model, batch, streams())
            weighted = JointCoordinateAtomObjective(weights=LossWeights(coord=3.0, atom=0.4),
                                                    time_weighting=FLOWMOL).loss(model, batch, streams())
        self.assertTrue(torch.equal(plain.coord, weighted.coord))
        self.assertTrue(torch.equal(plain.atom, weighted.atom))
        self.assertFalse(torch.allclose(plain.total, weighted.total))
        self.assertEqual(plain.enabled_terms, weighted.enabled_terms)

    def test_resume_refuses_to_switch_time_weighting_in_either_direction(self) -> None:
        settings = dict(device="cpu")
        step = lambda steps: _constant_lr_config(epochs=None, max_optimizer_steps=steps)
        for first, second in ((FLOWMOL, None), (None, FLOWMOL),
                              (FLOWMOL, LossTimeWeighting(kind="flowmol", coord_frame="velocity"))):
            with tempfile.TemporaryDirectory() as directory:
                fit_molecular_flow(small_model(), _full_loader(), _full_loader(seed=10), step(1),
                                   time_weighting=first, checkpoint_dir=directory, **settings)
                with self.assertRaisesRegex(ValueError, "loss_time_weighting"):
                    fit_molecular_flow(small_model(), _full_loader(), _full_loader(seed=10), step(2),
                                       time_weighting=second, checkpoint_dir=directory,
                                       resume_from=Path(directory) / "last.pt", **settings)
        with tempfile.TemporaryDirectory() as directory:
            fit_molecular_flow(small_model(), _full_loader(), _full_loader(seed=10), step(1),
                               loss_weights=UPSTREAM_WEIGHTS, time_weighting=FLOWMOL,
                               checkpoint_dir=directory, **settings)
            checkpoint = read_checkpoint(Path(directory) / "last.pt")
            fit_molecular_flow(small_model(), _full_loader(), _full_loader(seed=10), step(2),
                               loss_weights=UPSTREAM_WEIGHTS, time_weighting=FLOWMOL, checkpoint_dir=directory,
                               resume_from=Path(directory) / "last.pt", **settings)
        self.assertEqual(checkpoint["loss_time_weighting"], FLOWMOL.to_dict())
        self.assertEqual(checkpoint["loss_weights"], UPSTREAM_WEIGHTS.to_dict())


if __name__ == "__main__":
    unittest.main()
