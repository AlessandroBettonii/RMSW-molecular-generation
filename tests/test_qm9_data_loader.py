"""Tests for raw QM9 loading without requiring the full dataset or SemlaFlow."""

from __future__ import annotations

import builtins
import pickle
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from qm9_data_loader import (
    DEFAULT_QM9_DATA_DIR,
    Qm9Split,
    _extract_record,
    load_qm9_split,
    load_qm9_splits,
)


def molecule(**overrides):
    values = {
        "coords": torch.tensor([[0.125, -0.75, 1.5], [2.0, 0.25, -1.0]], dtype=torch.float32),
        "atomics": torch.tensor([6, 8], dtype=torch.int64),
        "charges": torch.tensor([0, -1], dtype=torch.int64),
        "bond_indices": torch.tensor([[0, 1]], dtype=torch.int64),
        "bond_types": torch.tensor([2], dtype=torch.int64),
        "str_id": "fixture-id",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def serialized_split(*molecules):
    """Build fixture bytes matching SemlaFlow's verified nested-pickle layout."""
    records = []
    for source in molecules:
        records.append(
            pickle.dumps(
                {
                    "coords": source.coords,
                    "atomics": source.atomics,
                    "bond_indices": source.bond_indices,
                    "bond_types": source.bond_types,
                    "charges": source.charges,
                    "device": "cpu",
                    "id": source.str_id,
                },
                protocol=4,
            )
        )
    return pickle.dumps(records, protocol=4)


class Qm9DataLoaderTests(unittest.TestCase):
    def test_extraction_preserves_raw_values_shapes_and_dtypes(self):
        source = molecule()
        expected_coords = source.coords.clone()

        record = _extract_record(source)

        self.assertTrue(torch.equal(record.coords, expected_coords))
        self.assertEqual(record.coords.dtype, torch.float32)
        self.assertEqual(tuple(record.coords.shape), (2, 3))
        self.assertEqual(record.atomic_numbers.tolist(), [6, 8])
        self.assertEqual(record.atomic_numbers.dtype, torch.int64)
        self.assertEqual(record.charges.tolist(), [0, -1])
        self.assertEqual(record.bond_indices.tolist(), [[0, 1]])
        self.assertEqual(record.bond_types.tolist(), [2])
        self.assertEqual(record.molecule_id, "fixture-id")
        self.assertTrue(torch.equal(source.coords, expected_coords))
        record.coords[0, 0] = 99
        self.assertTrue(torch.equal(source.coords, expected_coords))

    def test_identifier_is_optional(self):
        record = _extract_record(molecule(str_id=None))
        self.assertIsNone(record.molecule_id)

    def test_rejects_missing_or_malformed_required_fields(self):
        missing_bonds = molecule()
        del missing_bonds.bond_types
        with self.assertRaisesRegex(ValueError, "missing required field 'bond_types'"):
            _extract_record(missing_bonds)
        with self.assertRaisesRegex(ValueError, "coords must have shape"):
            _extract_record(molecule(coords=torch.zeros((2, 2))))
        with self.assertRaisesRegex(ValueError, "atomics must have shape"):
            _extract_record(molecule(atomics=torch.tensor([6])))
        with self.assertRaisesRegex(ValueError, "bond_types must have shape"):
            _extract_record(molecule(bond_types=torch.tensor([1, 2])))
        with self.assertRaisesRegex(ValueError, "torch.Tensor"):
            _extract_record(molecule(charges=[0, -1]))
        with self.assertRaisesRegex(ValueError, "integer dtype"):
            _extract_record(molecule(atomics=torch.tensor([6.0, 8.0])))
        with self.assertRaisesRegex(ValueError, "range"):
            _extract_record(molecule(bond_indices=torch.tensor([[0, 2]])))

    def test_loads_each_split_from_verified_smol_structure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split in ("train", "val", "test"):
                (root / f"{split}.smol").write_bytes(serialized_split(molecule()))

            datasets = load_qm9_splits(root)

        self.assertEqual(set(datasets), {"train", "val", "test"})
        self.assertTrue(all(isinstance(ds, Qm9Split) and len(ds) == 1 for ds in datasets.values()))
        self.assertEqual(datasets["val"][0].molecule_id, "fixture-id")
        self.assertEqual(datasets["test"][0].atomic_numbers.tolist(), [6, 8])
        self.assertEqual(datasets["train"][0].bond_types.tolist(), [2])

    def test_reads_legacy_combined_bond_field(self):
        source = molecule()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.smol"
            molecule_bytes = pickle.dumps(
                {
                    "coords": source.coords,
                    "atomics": source.atomics,
                    "bonds": torch.cat((source.bond_indices, source.bond_types[:, None]), dim=1),
                    "charges": source.charges,
                    "device": "cpu",
                    "id": source.str_id,
                },
                protocol=4,
            )
            path.write_bytes(pickle.dumps([molecule_bytes], protocol=4))

            record = load_qm9_split("test", Path(tmp))[0]

        self.assertEqual(record.bond_indices.tolist(), [[0, 1]])
        self.assertEqual(record.bond_types.tolist(), [2])

    def test_fixture_loading_does_not_import_semlaflow(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.smol"
            path.write_bytes(serialized_split(molecule()))
            real_import = builtins.__import__

            def import_without_semlaflow(name, *args, **kwargs):
                if name == "semlaflow" or name.startswith("semlaflow."):
                    raise AssertionError(f"unexpected SemlaFlow import: {name}")
                return real_import(name, *args, **kwargs)

            with patch("builtins.__import__", side_effect=import_without_semlaflow):
                record = load_qm9_split("test", Path(tmp))[0]

        self.assertEqual(record.molecule_id, "fixture-id")
        self.assertNotIn("semlaflow", sys.modules)

    def test_returned_tensors_are_cloned_from_loaded_source(self):
        source = molecule()
        dataset = Qm9Split("test", [source])

        first_read = dataset[0]
        first_read.coords[0, 0] = 99
        first_read.atomic_numbers[0] = 1
        first_read.bond_indices[0, 0] = 1

        second_read = dataset[0]
        self.assertEqual(second_read.coords[0, 0].item(), 0.125)
        self.assertEqual(second_read.atomic_numbers.tolist(), [6, 8])
        self.assertEqual(second_read.bond_indices.tolist(), [[0, 1]])
        self.assertEqual(source.coords[0, 0].item(), 0.125)

    def test_raw_record_remains_compatible_with_preprocessing_adapter(self):
        from qm9_preprocessing import preprocess_molecule

        raw = _extract_record(molecule())
        prepared = preprocess_molecule(raw)

        self.assertEqual(prepared.atom_count, raw.coords.shape[0])
        self.assertEqual(prepared.atom_types.tolist(), [1, 3])
        self.assertEqual(prepared.charges.tolist(), [1, 0])
        self.assertEqual(prepared.bonds.tolist(), [[0, 2], [2, 0]])

    def test_actual_test_split_when_available(self):
        path = DEFAULT_QM9_DATA_DIR / "test.smol"
        if not path.is_file():
            self.skipTest("real QM9 .smol files are not available")

        dataset = load_qm9_split("test")
        record = dataset[0]

        self.assertGreater(len(dataset), 0)
        self.assertEqual(record.coords.ndim, 2)
        self.assertEqual(tuple(record.coords.shape)[1], 3)
        self.assertTrue(record.coords.dtype.is_floating_point)
        self.assertEqual(record.atomic_numbers.dtype, torch.int64)
        self.assertEqual(record.bond_indices.ndim, 2)
        self.assertEqual(record.bond_types.ndim, 1)

    def test_unknown_split_and_missing_file_have_clear_errors(self):
        with self.assertRaisesRegex(ValueError, "Unknown QM9 split"):
            load_qm9_split("validation", "/unused")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(FileNotFoundError, "val.*split file is missing"):
                load_qm9_split("val", Path(tmp))

    def test_index_out_of_range_is_clear(self):
        dataset = Qm9Split("test", [molecule()])
        with self.assertRaisesRegex(IndexError, "out of range"):
            dataset[1]
        with self.assertRaisesRegex(IndexError, "out of range"):
            dataset[2]


if __name__ == "__main__":
    unittest.main()
