"""QM9 preprocessing and batching contract.

Coordinates are assumed to be stored in angstroms.
The source ``.smol`` objects are never mutated; preprocessing returns new tensors.
"""

# enable postponed evaluation of type annotations for Python 
# e.g. for Molecule and Tensor
from __future__ import annotations

# convenient ds for storing molecule and batch
from dataclasses import dataclass

from typing import Iterable, Optional

import numpy as np
import torch
from scipy.spatial.transform import Rotation


# --------------------------------------------
# Constants and Vocabularies
# --------------------------------------------

# fixed coordinate scale factor used by SemlaFlow
COORD_SCALE = 1.723299503326416

# QM9 atomic numbers and charges
ATOM_NUMBERS = (1, 6, 7, 8, 9)  # H, C, N, O, F
# atomic number mapping to classes (from 0 to 4)
ATOM_TO_CLASS = {atomic_number: idx for idx, atomic_number in enumerate(ATOM_NUMBERS)}
CHARGE_VALUES = (-1, 0, 1)
CHARGE_TO_CLASS = {charge: idx for idx, charge in enumerate(CHARGE_VALUES)}

# Sparse .smol bond IDs use 1..4; dense project tensors use 0 for no bond.
BOND_NAMES = {0: "NO_BOND", 1: "SINGLE", 2: "DOUBLE", 3: "TRIPLE", 4: "AROMATIC"}
NO_BOND = 0
N_BOND_CLASSES = len(BOND_NAMES)


# --------------------------------------------
# Data Classes
# --------------------------------------------

# @dataclass is a Python feature that automatically generates init, repr, and other methods for classes with attributes.
# (frozen=True) makes the instance immmutable, but allows modifications of mutable attributes like torch.Tensor.
@dataclass(frozen=True)
class CoordinateTransform:
    """Per-molecule metadata needed to invert centering, rotation and scale."""

    center: torch.Tensor
    rotation_matrix: torch.Tensor
    scale: float = COORD_SCALE


@dataclass(frozen=True)
class PreparedMolecule:
    coords: torch.Tensor
    atom_types: torch.Tensor
    charges: torch.Tensor
    bonds: torch.Tensor
    atom_mask: torch.Tensor
    atom_count: int
    # molecule_id: Optional[str] # not all molecules have an id
    coordinate_transform: CoordinateTransform


# --------------------------------------------
# Functions
# --------------------------------------------

# input validation and conversion to 1D long tensor
def _as_long_1d(values: torch.Tensor, name: str) -> torch.Tensor:
    tensor = torch.as_tensor(values, dtype=torch.long)
    if tensor.ndim != 1:
        raise ValueError(f"{name} must have shape [N], got {tuple(tensor.shape)}")
    return tensor

# 
def encode_atoms(atomic_numbers: torch.Tensor) -> torch.Tensor:
    """Map raw atomic numbers to project class IDs in ``ATOM_NUMBERS`` order."""
    values = _as_long_1d(atomic_numbers, "atomic_numbers")
    unknown = sorted(set(values.tolist()) - set(ATOM_TO_CLASS))
    if unknown:
        raise ValueError(f"Unsupported QM9 atomic numbers: {unknown}")
    return torch.tensor([ATOM_TO_CLASS[int(value)] for value in values], dtype=torch.long)


def decode_atoms(atom_classes: Iterable[int] | torch.Tensor) -> torch.Tensor:
    """Map project atom class IDs back to raw atomic numbers."""
    values = _as_long_1d(atom_classes, "atom_classes")
    if bool(((values < 0) | (values >= len(ATOM_NUMBERS))).any()):
        raise ValueError("atom class ID is outside the project vocabulary")
    return torch.tensor([ATOM_NUMBERS[int(value)] for value in values], dtype=torch.long)


def encode_charges(charges: Iterable[int] | torch.Tensor) -> torch.Tensor:
    """Map raw signed formal charges to project class IDs in ``CHARGE_VALUES`` order."""
    values = _as_long_1d(charges, "charges")
    unknown = sorted(set(values.tolist()) - set(CHARGE_TO_CLASS))
    if unknown:
        raise ValueError(f"Unsupported QM9 formal charges: {unknown}")
    return torch.tensor([CHARGE_TO_CLASS[int(value)] for value in values], dtype=torch.long)


def decode_charges(charge_classes: Iterable[int] | torch.Tensor) -> torch.Tensor:
    """Map project charge class IDs back to raw signed formal charges."""
    values = _as_long_1d(charge_classes, "charge_classes")
    if bool(((values < 0) | (values >= len(CHARGE_VALUES))).any()):
        raise ValueError("charge class ID is outside the project vocabulary")
    return torch.tensor([CHARGE_VALUES[int(value)] for value in values], dtype=torch.long)


def dense_bond_classes(
    bond_indices: torch.Tensor,
    bond_types: torch.Tensor,
    n_atoms: int,
) -> torch.Tensor:
    """Create symmetric ``[N,N]`` classes from sparse .smol edges.

    Class 0 is NO_BOND, classes 1..4 retain SemlaFlow's verified bond IDs.
    The diagonal remains NO_BOND; project pair masks exclude it from losses.
    """
    indices = torch.as_tensor(bond_indices, dtype=torch.long)
    types = _as_long_1d(bond_types, "bond_types")
    if indices.ndim != 2 or tuple(indices.shape[1:]) != (2,):
        raise ValueError(f"bond_indices must have shape [M,2], got {tuple(indices.shape)}")
    if indices.shape[0] != types.numel():
        raise ValueError("bond_indices and bond_types must have equal edge counts")
    if n_atoms < 1:
        raise ValueError("n_atoms must be positive")

    dense = torch.full((n_atoms, n_atoms), NO_BOND, dtype=torch.long)
    seen: set[tuple[int, int]] = set()
    for (src, dst), bond_type in zip(indices.tolist(), types.tolist()):
        if src < 0 or dst < 0 or src >= n_atoms or dst >= n_atoms:
            raise ValueError(f"bond endpoint {(src, dst)} is outside [0, {n_atoms})")
        if src == dst:
            raise ValueError("self-bonds are not supported")
        if bond_type not in (1, 2, 3, 4):
            raise ValueError(f"unsupported sparse .smol bond ID: {bond_type}")
        key = (min(src, dst), max(src, dst))
        if key in seen:
            raise ValueError(f"duplicate undirected bond: {key}")
        seen.add(key)
        dense[src, dst] = bond_type
        dense[dst, src] = bond_type
    return dense


def preprocess_coordinates(
    coords: torch.Tensor,
    *,
    training: bool,
    rng: Optional[np.random.Generator] = None,
) -> tuple[torch.Tensor, CoordinateTransform]:
    """Scale Å coordinates, arithmetic-center, and optionally apply train rotation.

    Training rotation uses SciPy's uniform SO(3) sampler. Callers supply a
    per-sample NumPy Generator so worker scheduling need not own global RNG state.
    The returned transform can invert the operation exactly up to float precision.
    """
    source = torch.as_tensor(coords, dtype=torch.float32)
    if source.ndim != 2 or source.shape[1] != 3 or source.shape[0] < 1:
        raise ValueError(f"coords must have shape [N,3] with N>0, got {tuple(source.shape)}")
    if not bool(torch.isfinite(source).all()):
        raise ValueError("coords contain non-finite values")

    center = source.mean(dim=0)
    centered = (source - center) / COORD_SCALE
    rotation_matrix = torch.eye(3, dtype=source.dtype)
    if training:
        if rng is None:
            raise ValueError("training coordinate augmentation requires a per-sample RNG")
        rotation = Rotation.random(random_state=rng)
        rotation_matrix = torch.as_tensor(rotation.as_matrix(), dtype=source.dtype)
        centered = centered @ rotation_matrix.T

    transform = CoordinateTransform(
        center=center.detach().clone(),
        rotation_matrix=rotation_matrix.detach().clone(),
    )
    return centered, transform


def inverse_coordinates(coords: torch.Tensor, transform: CoordinateTransform) -> torch.Tensor:
    """Restore source-unit coordinates using a transform returned above."""
    normalized = torch.as_tensor(coords, dtype=torch.float32)
    if normalized.ndim != 2 or normalized.shape[1] != 3:
        raise ValueError(f"coords must have shape [N,3], got {tuple(normalized.shape)}")
    # Forward uses row vectors @ R.T; inverse therefore uses @ R.
    unrotated = normalized @ transform.rotation_matrix
    return unrotated * transform.scale + transform.center


def preprocess_molecule(
    molecule,
    *,
    training: bool = False,
    rng: Optional[np.random.Generator] = None,
) -> PreparedMolecule:
    """Convert one raw SemlaFlow GeometricMol into project labels and coordinates."""
    coords, coord_transform = preprocess_coordinates(molecule.coords, training=training, rng=rng)
    atom_types = encode_atoms(molecule.atomics)
    charges = encode_charges(molecule.charges)
    n_atoms = int(molecule.seq_length)
    if atom_types.numel() != n_atoms or charges.numel() != n_atoms:
        raise ValueError("coordinates, atom types, and charges must have the same atom count")
    bonds = dense_bond_classes(molecule.bond_indices, molecule.bond_types, n_atoms)
    return PreparedMolecule(
        coords=coords,
        atom_types=atom_types,
        charges=charges,
        bonds=bonds,
        atom_mask=torch.ones(n_atoms, dtype=torch.bool),
        atom_count=n_atoms,
        molecule_id=molecule.str_id,
        coordinate_transform=coord_transform,
    )


def collate_molecules(
    molecules: list[PreparedMolecule],
    *,
    pad_to: Optional[int] = None,
) -> dict[str, torch.Tensor | tuple[Optional[str], ...]]:
    """Pad project molecules and return explicit atom and off-diagonal pair masks."""
    if not molecules:
        raise ValueError("cannot collate an empty molecule list")
    max_atoms = max(molecule.atom_count for molecule in molecules)
    n_padded = max_atoms if pad_to is None else int(pad_to)
    if n_padded < max_atoms:
        raise ValueError(f"pad_to={n_padded} is smaller than largest molecule ({max_atoms})")

    batch_size = len(molecules)
    coords = torch.zeros((batch_size, n_padded, 3), dtype=torch.float32)
    atom_types = torch.zeros((batch_size, n_padded), dtype=torch.long)
    charges = torch.zeros((batch_size, n_padded), dtype=torch.long)
    bonds = torch.zeros((batch_size, n_padded, n_padded), dtype=torch.long)
    atom_mask = torch.zeros((batch_size, n_padded), dtype=torch.bool)

    for batch_idx, molecule in enumerate(molecules):
        n = molecule.atom_count
        if molecule.coords.shape != (n, 3) or molecule.bonds.shape != (n, n):
            raise ValueError("prepared molecule tensor shapes do not match atom_count")
        coords[batch_idx, :n] = molecule.coords
        atom_types[batch_idx, :n] = molecule.atom_types
        charges[batch_idx, :n] = molecule.charges
        bonds[batch_idx, :n, :n] = molecule.bonds
        atom_mask[batch_idx, :n] = True

    pair_mask = atom_mask[:, :, None] & atom_mask[:, None, :]
    diagonal = torch.eye(n_padded, dtype=torch.bool).unsqueeze(0)
    pair_mask &= ~diagonal

    return {
        "coords": coords,
        "atom_types": atom_types,
        "charges": charges,
        "bonds": bonds,
        "atom_mask": atom_mask,
        "atom_counts": atom_mask.sum(dim=1, dtype=torch.long),
        "pair_mask": pair_mask,
        "molecule_ids": tuple(molecule.molecule_id for molecule in molecules),
    }
