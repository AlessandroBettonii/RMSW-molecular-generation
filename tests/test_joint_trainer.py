"""Trainer with the Phase 4 joint objective: epochs, validation, checkpoints, resume."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import torch

from flows.categorical.gumbel_flow import GumbelPathConfig
from training.losses import LossWeights
from training.objectives import CoordinateObjective, JointCoordinateAtomObjective
from training.trainer import (
    TrainingConfig,
    fit_coordinate_flow,
    fit_joint_flow,
    read_checkpoint,
    train_epoch,
    validate_epoch,
)

from test_joint_path import _ZeroModel, make_batch, small_model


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
        self.assertEqual(config.training_stream_seeds(), {"coordinate": 101, "gumbel": 401})
        self.assertEqual(config.validation_stream_seeds(), {"coordinate": 1_000_003, "gumbel": 1_000_506})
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


if __name__ == "__main__":
    unittest.main()
