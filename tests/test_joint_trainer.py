"""Trainer with the Phase 4 and Phase 5 joint objectives: epochs, validation, checkpoints, resume."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import torch

from flows.categorical.gumbel_flow import GumbelPathConfig
from training.losses import LossWeights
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


if __name__ == "__main__":
    unittest.main()
