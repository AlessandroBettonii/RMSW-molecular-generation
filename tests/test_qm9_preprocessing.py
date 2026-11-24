"""Unit tests for the project QM9 preprocessing adapter."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np
import torch

from qm9_preprocessing import (
    ATOM_NUMBERS,
    CHARGE_VALUES,
    COORD_SCALE,
    CoordinateTransform,
    decode_atoms,
    decode_charges,
    dense_bond_classes,
    encode_atoms,
    encode_charges,
    inverse_coordinates,
    preprocess_coordinates,
    preprocess_molecule,
)
from batching.batcher import collate_molecules


class Qm9PreprocessingTests(unittest.TestCase):
    def test_atom_and_charge_mappings_round_trip(self) -> None:
        atom_numbers = torch.tensor(ATOM_NUMBERS)
        charges = torch.tensor(CHARGE_VALUES)

        self.assertTrue(torch.equal(decode_atoms(encode_atoms(atom_numbers)), atom_numbers))
        self.assertTrue(torch.equal(decode_charges(encode_charges(charges)), charges))
        self.assertEqual(encode_atoms(atom_numbers).tolist(), list(range(len(ATOM_NUMBERS))))
        self.assertEqual(encode_charges(charges).tolist(), list(range(len(CHARGE_VALUES))))

    def test_mappings_reject_unsupported_values_and_shapes(self) -> None:
        with self.assertRaises(ValueError):
            encode_atoms([1, 17])
        with self.assertRaises(ValueError):
            encode_charges([-2, 0])
        with self.assertRaises(ValueError):
            decode_atoms([-1])
        with self.assertRaises(ValueError):
            decode_charges([3])
        with self.assertRaises(ValueError):
            encode_atoms([[1, 6]])

    def test_dense_bonds_are_symmetric_and_diagonal_is_no_bond(self) -> None:
        dense = dense_bond_classes(
            torch.tensor([[0, 1], [0, 2], [0, 3], [0, 4]]),
            torch.tensor([1, 2, 3, 4]),
            n_atoms=5,
        )

        self.assertEqual(dense[0, 1:].tolist(), [1, 2, 3, 4])
        self.assertTrue(torch.equal(dense, dense.T))
        self.assertTrue(torch.equal(dense.diagonal(), torch.zeros(5, dtype=torch.long)))

    def test_dense_bonds_reject_malformed_or_duplicate_edges(self) -> None:
        with self.assertRaises(ValueError):
            dense_bond_classes(torch.tensor([[0, 1]]), torch.tensor([1, 2]), n_atoms=2)
        with self.assertRaises(ValueError):
            dense_bond_classes(torch.tensor([[0, 2]]), torch.tensor([1]), n_atoms=2)
        with self.assertRaises(ValueError):
            dense_bond_classes(torch.tensor([[0, 0]]), torch.tensor([1]), n_atoms=1)
        with self.assertRaises(ValueError):
            dense_bond_classes(torch.tensor([[0, 1], [1, 0]]), torch.tensor([1, 1]), n_atoms=2)
        with self.assertRaises(ValueError):
            dense_bond_classes(torch.tensor([[0, 1]]), torch.tensor([5]), n_atoms=2)

    def test_validation_coordinates_center_scale_and_inverse(self) -> None:
        coords = torch.tensor([[1.0, 2.0, 3.0], [4.0, -1.0, 5.0], [-2.0, 3.0, 0.5]])

        normalized, transform = preprocess_coordinates(coords, training=False)

        self.assertTrue(torch.allclose(normalized.mean(dim=0), torch.zeros(3), atol=1e-7))
        self.assertTrue(torch.equal(transform.rotation_matrix, torch.eye(3)))
        self.assertTrue(torch.allclose(inverse_coordinates(normalized, transform), coords, atol=1e-6))
        self.assertAlmostEqual(transform.scale, COORD_SCALE)
        self.assertEqual(transform.units, "angstrom")

    def test_training_rotation_is_seeded_and_preserves_distances(self) -> None:
        coords = torch.tensor([[0.0, 1.0, -2.0], [3.0, 2.0, 1.0], [-1.0, 4.0, 2.0]])
        base_distances = torch.pdist(coords) / COORD_SCALE

        rotated_a, transform_a = preprocess_coordinates(
            coords, training=True, rng=np.random.default_rng(91)
        )
        rotated_b, transform_b = preprocess_coordinates(
            coords, training=True, rng=np.random.default_rng(91)
        )

        self.assertTrue(torch.equal(rotated_a, rotated_b))
        self.assertTrue(torch.equal(transform_a.rotation_matrix, transform_b.rotation_matrix))
        self.assertTrue(torch.allclose(torch.pdist(rotated_a), base_distances, atol=1e-6))
        self.assertTrue(torch.allclose(inverse_coordinates(rotated_a, transform_a), coords, atol=1e-6))

    def test_training_requires_explicit_rng(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires a per-sample RNG"):
            preprocess_coordinates(torch.zeros((2, 3)), training=True)

    def test_coordinate_input_validation(self) -> None:
        with self.assertRaises(ValueError):
            preprocess_coordinates(torch.zeros((2, 2)), training=False)
        with self.assertRaises(ValueError):
            preprocess_coordinates(torch.empty((0, 3)), training=False)
        with self.assertRaises(ValueError):
            preprocess_coordinates(torch.tensor([[float("nan"), 0.0, 0.0]]), training=False)

    def test_preprocess_molecule_encodes_fields_without_mutating_source(self) -> None:
        source_coords = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        source_atoms = torch.tensor([6, 8])
        source_charges = torch.tensor([0, -1])
        molecule = SimpleNamespace(
            coords=source_coords.clone(),
            atomics=source_atoms.clone(),
            charges=source_charges.clone(),
            seq_length=2,
            bond_indices=torch.tensor([[0, 1]]),
            bond_types=torch.tensor([2]),
            str_id="sample",
        )

        prepared = preprocess_molecule(molecule)

        self.assertEqual(prepared.atom_types.tolist(), [1, 3])
        self.assertEqual(prepared.charges.tolist(), [1, 0])
        self.assertEqual(prepared.bonds.tolist(), [[0, 2], [2, 0]])
        self.assertEqual(prepared.atom_count, 2)
        self.assertEqual(prepared.molecule_id, "sample")
        self.assertTrue(torch.equal(molecule.coords, source_coords))
        self.assertTrue(torch.equal(molecule.atomics, source_atoms))

    def test_collation_pads_and_builds_atom_and_pair_masks(self) -> None:
        molecules = [
            self._prepared_molecule(atom_count=2, molecule_id="a"),
            self._prepared_molecule(atom_count=3, molecule_id="b"),
        ]

        batch = collate_molecules(molecules, pad_to=5)

        self.assertEqual(tuple(batch["coords"].shape), (2, 5, 3))
        self.assertEqual(batch["atom_counts"].tolist(), [2, 3])
        self.assertEqual(batch["atom_mask"].sum(dim=1).tolist(), [2, 3])
        self.assertEqual(int(batch["pair_mask"].sum()), 2 + 6)
        self.assertFalse(bool(batch["pair_mask"].diagonal(dim1=1, dim2=2).any()))
        self.assertFalse(bool(batch["coords"][~batch["atom_mask"]].any()))
        self.assertFalse(bool(batch["atom_types"][~batch["atom_mask"]].any()))
        self.assertFalse(bool(batch["charges"][~batch["atom_mask"]].any()))
        self.assertEqual(batch["molecule_ids"], ("a", "b"))

        self.assertEqual(batch["coords"].dtype, torch.float32)
        for key in ("atom_types", "charges", "bonds", "atom_counts"):
            self.assertEqual(batch[key].dtype, torch.long)
        for key in ("atom_mask", "pair_mask"):
            self.assertEqual(batch[key].dtype, torch.bool)
        self.assertEqual(tuple(batch["bonds"].shape), (2, 5, 5))
        self.assertTrue(torch.equal(batch["bonds"][1], batch["bonds"][1].T))
        self.assertTrue(torch.equal(batch["bonds"][0, :2, :2], molecules[0].bonds))
        self.assertTrue(torch.equal(batch["bonds"][0, 2:, :], torch.zeros((3, 5), dtype=torch.long)))
        self.assertTrue(torch.equal(batch["bonds"][0, :, 2:], torch.zeros((5, 3), dtype=torch.long)))
        self.assertTrue(torch.equal(batch["atom_types"][0, :2], molecules[0].atom_types))
        self.assertTrue(torch.equal(batch["charges"][0, :2], molecules[0].charges))
        self.assertEqual(batch["molecule_ids"], ("a", "b"))
        self.assertTrue(torch.equal(batch["pair_mask"][0, :2, :2], torch.tensor([[False, True], [True, False]])))
        self.assertFalse(bool(batch["pair_mask"][0, 2:, :].any()))

    def test_collation_uses_default_maximum_and_preserves_missing_ids(self) -> None:
        molecules = [
            self._prepared_molecule(atom_count=1, molecule_id=None),
            self._prepared_molecule(atom_count=3, molecule_id="three"),
        ]
        batch = collate_molecules(molecules)
        self.assertEqual(tuple(batch["coords"].shape), (2, 3, 3))
        self.assertEqual(batch["molecule_ids"], (None, "three"))

    def test_collation_single_and_equal_size_batches_preserve_order(self) -> None:
        first = self._prepared_molecule(atom_count=2, molecule_id="first")
        single = collate_molecules([first])
        self.assertEqual(tuple(single["coords"].shape), (1, 2, 3))
        self.assertTrue(torch.equal(single["coords"][0], first.coords))
        self.assertEqual(single["molecule_ids"], ("first",))

        second = self._prepared_molecule(atom_count=2, molecule_id="second")
        batch = collate_molecules([first, second])
        self.assertEqual(batch["molecule_ids"], ("first", "second"))
        self.assertTrue(torch.equal(batch["coords"][0], first.coords))
        self.assertTrue(torch.equal(batch["coords"][1], second.coords))

    def test_collation_preserves_zero_as_a_valid_real_category(self) -> None:
        molecule = self._prepared_molecule(atom_count=1)
        molecule = molecule.__class__(
            **{**molecule.__dict__, "atom_types": torch.tensor([0]), "charges": torch.tensor([0])}
        )
        batch = collate_molecules([molecule], pad_to=2)
        self.assertEqual(batch["atom_types"].tolist(), [[0, 0]])
        self.assertEqual(batch["charges"].tolist(), [[0, 0]])
        self.assertEqual(batch["atom_mask"].tolist(), [[True, False]])

    def test_collation_rejects_inconsistent_molecule_shapes_and_masks(self) -> None:
        molecule = self._prepared_molecule(atom_count=2)
        with self.assertRaisesRegex(ValueError, "atom_types must have shape"):
            collate_molecules([molecule.__class__(
                **{**molecule.__dict__, "atom_types": torch.zeros(1, dtype=torch.long)}
            )])
        with self.assertRaisesRegex(ValueError, "atom_mask must mark"):
            collate_molecules([molecule.__class__(
                **{**molecule.__dict__, "atom_mask": torch.tensor([True, False])}
            )])

    def test_collation_does_not_mutate_input_tensors(self) -> None:
        molecule = self._prepared_molecule(atom_count=2)
        before = {
            field: getattr(molecule, field).clone()
            for field in ("coords", "atom_types", "charges", "bonds", "atom_mask")
        }
        collate_molecules([molecule], pad_to=4)
        for field, value in before.items():
            self.assertTrue(torch.equal(getattr(molecule, field), value))

    def test_collation_rejects_empty_input_and_too_small_padding(self) -> None:
        with self.assertRaises(ValueError):
            collate_molecules([])
        with self.assertRaises(ValueError):
            collate_molecules([self._prepared_molecule(atom_count=3)], pad_to=2)

    @staticmethod
    def _prepared_molecule(atom_count: int, molecule_id: str | None = None):
        raw = SimpleNamespace(
            coords=torch.arange(atom_count * 3, dtype=torch.float32).reshape(atom_count, 3),
            atomics=torch.full((atom_count,), 6, dtype=torch.long),
            charges=torch.zeros(atom_count, dtype=torch.long),
            seq_length=atom_count,
            bond_indices=torch.tensor([[i, i + 1] for i in range(atom_count - 1)], dtype=torch.long).reshape(-1, 2),
            bond_types=torch.ones(max(atom_count - 1, 0), dtype=torch.long),
            str_id=molecule_id,
        )
        return preprocess_molecule(raw)


if __name__ == "__main__":
    unittest.main()
