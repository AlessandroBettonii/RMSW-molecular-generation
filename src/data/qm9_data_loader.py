"""Raw access to SemlaFlow QM9 ``.smol`` splits.

SemlaFlow stores each split as a pickled ``GeometricMolBatch`` and exposes it
through ``semlaflow.data.datasets.load_smol_data``. This module keeps that
representation intact: it does not transform coordinates, encode labels,
densify bonds, pad, or collate molecules.

The project treats stored coordinates as angstroms, as documented in
``md/PREPROCESSING_CONTRACT.md``. The binary format itself has no unit metadata.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from torch import Tensor
from torch.utils.data import Dataset

QM9_SPLITS = ("train", "val", "test")
DEFAULT_QM9_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "qm9" / "smol"


@dataclass(frozen=True)
class RawMolecule:
    """One unprocessed SemlaFlow molecule.

    ``coords`` is a float32 tensor of shape ``[N, 3]`` in stored source units
    (treated as Å by this project). ``atomic_numbers`` and ``charges`` are
    int64 tensors of shape ``[N]``. ``bond_indices`` is int64 ``[M, 2]`` and
    ``bond_types`` is int64 ``[M]``; SemlaFlow bond IDs are preserved (1 single,
    2 double, 3 triple, 4 aromatic). The two bond fields form the sparse edge
    representation without densification. ``molecule_id`` is the source
    ``str_id`` when present, otherwise ``None``.

    Tensors are cloned from the SemlaFlow object so callers cannot mutate the
    loaded dataset through a returned record.
    """

    coords: Tensor
    atomic_numbers: Tensor
    charges: Tensor
    bond_indices: Tensor
    bond_types: Tensor
    molecule_id: Optional[str]

    @property
    def atom_types(self) -> Tensor:
        """Alias for source atomic numbers; no categorical encoding is applied."""
        return self.atomic_numbers


def _required_tensor(molecule: Any, name: str) -> Tensor:
    try:
        value = getattr(molecule, name)
    except AttributeError as exc:
        raise ValueError(f"SemlaFlow molecule is missing required field {name!r}") from exc
    if not isinstance(value, Tensor):
        raise ValueError(f"SemlaFlow field {name!r} must be a torch.Tensor, got {type(value).__name__}")
    return value.detach().clone()


def _extract_record(molecule: Any) -> RawMolecule:
    coords = _required_tensor(molecule, "coords")
    atomic_numbers = _required_tensor(molecule, "atomics")
    charges = _required_tensor(molecule, "charges")
    bond_indices = _required_tensor(molecule, "bond_indices")
    bond_types = _required_tensor(molecule, "bond_types")

    if coords.ndim != 2 or coords.shape[1] != 3 or coords.shape[0] < 1:
        raise ValueError(f"coords must have shape [N, 3] with N > 0, got {tuple(coords.shape)}")
    n_atoms = coords.shape[0]
    if atomic_numbers.ndim != 1 or atomic_numbers.shape[0] != n_atoms:
        raise ValueError("atomics must have shape [N] matching coords")
    if charges.ndim != 1 or charges.shape[0] != n_atoms:
        raise ValueError("charges must have shape [N] matching coords")
    if bond_indices.ndim != 2 or tuple(bond_indices.shape[1:]) != (2,):
        raise ValueError(f"bond_indices must have shape [M, 2], got {tuple(bond_indices.shape)}")
    if bond_types.ndim != 1 or bond_types.shape[0] != bond_indices.shape[0]:
        raise ValueError("bond_types must have shape [M] matching bond_indices")

    molecule_id = getattr(molecule, "str_id", None)
    if molecule_id is not None:
        molecule_id = str(molecule_id)
    return RawMolecule(coords, atomic_numbers, charges, bond_indices, bond_types, molecule_id)


def _load_smol_batch(path: Path) -> Any:
    """Load using SemlaFlow's serialization utility, imported only when needed."""
    try:
        from semlaflow.data.datasets import load_smol_data
        from semlaflow.util.molrepr import GeometricMolBatch
    except ImportError as exc:
        raise ImportError(
            "Loading .smol files requires SemlaFlow to be importable; install or expose "
            "the SemlaFlow package before calling load_qm9_split()."
        ) from exc
    try:
        return load_smol_data(path, GeometricMolBatch)
    except Exception as exc:
        raise OSError(f"Could not read SemlaFlow .smol dataset at {path}: {exc}") from exc


class Qm9Split(Dataset[RawMolecule]):
    """Indexable raw molecule dataset backed by one SemlaFlow split."""

    def __init__(self, split: str, smol_batch: Any, source_path: Optional[Path] = None):
        if split not in QM9_SPLITS:
            raise ValueError(f"Unknown QM9 split {split!r}; expected one of {', '.join(QM9_SPLITS)}")
        self.split = split
        self._smol_batch = smol_batch
        self.source_path = source_path

    def __len__(self) -> int:
        return len(self._smol_batch)

    def __getitem__(self, index: int) -> RawMolecule:
        try:
            molecule = self._smol_batch[index]
        except (IndexError, TypeError) as exc:
            raise IndexError(f"Molecule index {index} is out of range for QM9 {self.split!r} split") from exc
        return _extract_record(molecule)


def load_qm9_split(
    split: str,
    data_dir: str | Path = DEFAULT_QM9_DATA_DIR,
) -> Qm9Split:
    """Load ``train``, ``val``, or ``test`` from a SemlaFlow data directory.

    The split file is ``<data_dir>/<split>.smol``. The complete split is loaded
    through SemlaFlow's established loader, and indexing returns one raw record.
    """
    if split not in QM9_SPLITS:
        raise ValueError(f"Unknown QM9 split {split!r}; expected one of {', '.join(QM9_SPLITS)}")
    path = Path(data_dir) / f"{split}.smol"
    if not path.is_file():
        raise FileNotFoundError(f"QM9 {split!r} split file is missing: {path}")
    batch = _load_smol_batch(path)
    return Qm9Split(split, batch, path)


def load_qm9_splits(data_dir: str | Path = DEFAULT_QM9_DATA_DIR) -> dict[str, Qm9Split]:
    """Load and return all three splits keyed by ``train``, ``val``, and ``test``."""
    return {split: load_qm9_split(split, data_dir) for split in QM9_SPLITS}
