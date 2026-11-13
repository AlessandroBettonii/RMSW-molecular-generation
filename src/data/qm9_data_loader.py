"""Read raw QM9 molecules from SemlaFlow-compatible ``.smol`` files.

The inspected SemlaFlow format is a pickle of molecule-byte strings; each
string is a pickle of a dictionary containing the molecule tensors and ID.
This module reads that layout directly without importing SemlaFlow.

Pickle can execute arbitrary code while loading. Only load trusted project
``.smol`` files; this loader is not safe for untrusted input.
"""

from __future__ import annotations

import pickle
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
from torch import Tensor
from torch.utils.data import Dataset


# --------------------------------------------
# Constants
# --------------------------------------------

QM9_SPLITS = ("train", "val", "test")
DEFAULT_QM9_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "qm9" / "smol"


# --------------------------------------------
# Data Classes
# --------------------------------------------

@dataclass(frozen=True)
class RawMolecule:
    """One unprocessed molecule with sparse bonds and source values intact."""

    coords: Tensor
    atomic_numbers: Tensor
    charges: Tensor
    bond_indices: Tensor
    bond_types: Tensor
    molecule_id: Optional[str] = None

class Qm9Split(Dataset[RawMolecule]):
    """Indexable raw molecule dataset backed by one ``.smol`` split."""

    def __init__(self, split: str, smol_batch: Sequence[object], source_path: Optional[Path] = None):
        if split not in QM9_SPLITS:
            raise ValueError(f"Unknown QM9 split {split!r}; expected one of {', '.join(QM9_SPLITS)}")
        self.split = split
        self._smol_batch = smol_batch
        self.source_path = Path(source_path) if source_path is not None else Path()

    def __len__(self) -> int:
        return len(self._smol_batch)

    def __getitem__(self, index: int) -> RawMolecule:
        try:
            molecule = self._smol_batch[index]
        except (IndexError, TypeError) as exc:
            raise IndexError(f"Molecule index {index} is out of range for QM9 {self.split!r} split") from exc
        return _extract_record(molecule)



# --------------------------------------------
# Interface 1 (before Preprocessing)
# --------------------------------------------

def load_qm9_split(split: str, data_dir: Path = DEFAULT_QM9_DATA_DIR) -> Qm9Split:
    """Load ``train``, ``val``, or ``test`` from a SemlaFlow data directory."""
    if split not in QM9_SPLITS:
        raise ValueError(f"Unknown QM9 split {split!r}; expected one of {', '.join(QM9_SPLITS)}")
    
    # Construct the data path to the correct .smol file for the requested split
    path = data_dir / f"{split}.smol"
    if not path.is_file():
        raise FileNotFoundError(f"QM9 {split!r} split file is missing: {path}")
    
    return Qm9Split(split, _load_smol_records(path), path)


def load_qm9_splits(data_dir: Path = DEFAULT_QM9_DATA_DIR) -> dict[str, Qm9Split]:
    """Load and return all three splits keyed by ``train``, ``val``, and ``test``."""
    return {split: load_qm9_split(split, data_dir) for split in QM9_SPLITS}


# --------------------------------------------
# Support Functions
# --------------------------------------------

def _load_smol_records(path: Path) -> list[RawMolecule]:
    """Read the inspected nested-pickle layout without SemlaFlow imports."""
    data = pickle.loads(path.read_bytes())
    if not isinstance(data, list):
        raise ValueError(f".smol split must contain a list of molecule records: {path}")

    molecules: list[RawMolecule] = []
    for index, molecule_bytes in enumerate(data):
        if not isinstance(molecule_bytes, bytes):
            raise ValueError(f".smol record {index} must be bytes, got {type(molecule_bytes).__name__}")
        try:
            molecules.append(_molecule_from_bytes(molecule_bytes))
        except (pickle.UnpicklingError, EOFError, AttributeError, ImportError) as exc:
            raise OSError(f"Could not decode molecule {index} in .smol dataset at {path}: {exc}") from exc
    return molecules


def _molecule_from_bytes(data: bytes) -> RawMolecule:
    """Decode one serialized dictionary directly into the project's raw type."""
    fields = pickle.loads(data)
    
    if not isinstance(fields, dict):
        raise ValueError("per-molecule .smol record must contain a dictionary")

    if fields.get("bond_types") is None and "bonds" in fields:
        bonds = fields["bonds"]
        if not isinstance(bonds, Tensor) or bonds.ndim != 2 or bonds.shape[1] != 3:
            raise ValueError("legacy bonds field must be a tensor with shape [M, 3]")
        bond_indices, bond_types = bonds[:, :2], bonds[:, 2]
    else:
        bond_indices = fields.get("bond_indices")
        bond_types = fields.get("bond_types")

    required = {
        "coords": fields.get("coords"),
        "atomics": fields.get("atomics"),
        "charges": fields.get("charges"),
        "bond_indices": bond_indices,
        "bond_types": bond_types,
    }
    missing = [name for name, value in required.items() if value is None]
    if missing:
        raise ValueError(f"per-molecule .smol record is missing required fields: {', '.join(missing)}")

    return _build_raw_molecule(
        required["coords"],
        required["atomics"],
        required["charges"],
        required["bond_indices"],
        required["bond_types"],
        fields.get("id"),
    )
    

def _build_raw_molecule(
    coords: object,
    atomic_numbers: object,
    charges: object,
    bond_indices: object,
    bond_types: object,
    molecule_id: object,
) -> RawMolecule:
    named_tensors = (
        ("coords", coords),
        ("atomics", atomic_numbers),
        ("charges", charges),
        ("bond_indices", bond_indices),
        ("bond_types", bond_types),
    )
    tensors: dict[str, Tensor] = {}
    for name, value in named_tensors:
        if not isinstance(value, Tensor):
            raise ValueError(f"SemlaFlow field {name!r} must be a torch.Tensor, got {type(value).__name__}")
        tensors[name] = value

    coords_tensor = tensors["coords"]
    atomics_tensor = tensors["atomics"]
    charges_tensor = tensors["charges"]
    bond_indices_tensor = tensors["bond_indices"]
    bond_types_tensor = tensors["bond_types"]

    if coords_tensor.ndim != 2 or coords_tensor.shape[1] != 3 or coords_tensor.shape[0] < 1:
        raise ValueError(f"coords must have shape [N, 3] with N > 0, got {tuple(coords_tensor.shape)}")
    if not coords_tensor.dtype.is_floating_point:
        raise ValueError(f"coords must have a floating-point dtype, got {coords_tensor.dtype}")
    n_atoms = coords_tensor.shape[0]
    if atomics_tensor.ndim != 1 or atomics_tensor.shape[0] != n_atoms:
        raise ValueError("atomics must have shape [N] matching coords")
    if charges_tensor.ndim != 1 or charges_tensor.shape[0] != n_atoms:
        raise ValueError("charges must have shape [N] matching coords")
    if not _is_integer_tensor(atomics_tensor):
        raise ValueError(f"atomics must have an integer dtype, got {atomics_tensor.dtype}")
    if not _is_integer_tensor(charges_tensor):
        raise ValueError(f"charges must have an integer dtype, got {charges_tensor.dtype}")
    if bond_indices_tensor.ndim != 2 or tuple(bond_indices_tensor.shape[1:]) != (2,):
        raise ValueError(f"bond_indices must have shape [M, 2], got {tuple(bond_indices_tensor.shape)}")
    if not _is_integer_tensor(bond_indices_tensor):
        raise ValueError(f"bond_indices must have an integer dtype, got {bond_indices_tensor.dtype}")
    if bond_types_tensor.ndim != 1 or bond_types_tensor.shape[0] != bond_indices_tensor.shape[0]:
        raise ValueError("bond_types must have shape [M] matching bond_indices")
    if not _is_integer_tensor(bond_types_tensor):
        raise ValueError(f"bond_types must have an integer dtype, got {bond_types_tensor.dtype}")
    if bond_indices_tensor.numel() and (
        bool((bond_indices_tensor < 0).any()) or bool((bond_indices_tensor >= n_atoms).any())
    ):
        raise ValueError(f"bond_indices must refer to atoms in the range [0, {n_atoms})")

    if molecule_id is not None:
        molecule_id = str(molecule_id)
    return RawMolecule(
        coords=coords_tensor.detach().clone(),
        atomic_numbers=atomics_tensor.detach().clone(),
        charges=charges_tensor.detach().clone(),
        bond_indices=bond_indices_tensor.detach().clone(),
        bond_types=bond_types_tensor.detach().clone(),
        molecule_id=molecule_id,
    )
    


def _required_tensor(molecule: object, name: str) -> Tensor:
    try:
        value = getattr(molecule, name)
    except AttributeError as exc:
        raise ValueError(f"SemlaFlow molecule is missing required field {name!r}") from exc
    if not isinstance(value, Tensor):
        raise ValueError(f"SemlaFlow field {name!r} must be a torch.Tensor, got {type(value).__name__}")
    return value


def _extract_record(molecule: object) -> RawMolecule:
    coords = _required_tensor(molecule, "coords")
    atomic_field = "atomic_numbers" if hasattr(molecule, "atomic_numbers") else "atomics"
    atomic_numbers = _required_tensor(molecule, atomic_field)
    charges = _required_tensor(molecule, "charges")
    bond_indices = _required_tensor(molecule, "bond_indices")
    bond_types = _required_tensor(molecule, "bond_types")

    molecule_id = getattr(molecule, "molecule_id", None)
    if molecule_id is None:
        molecule_id = getattr(molecule, "str_id", None)
    return _build_raw_molecule(
        coords,
        atomic_numbers,
        charges,
        bond_indices,
        bond_types,
        molecule_id,
    )


def _is_integer_tensor(value: Tensor) -> bool:
    return value.dtype in {
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    }



