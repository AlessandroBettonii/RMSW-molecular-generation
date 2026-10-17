"""QM9 preprocessing and batching contract.

Coordinates are assumed to be stored in angstroms.
The source ``.smol`` objects are never mutated; preprocessing returns new tensors.
"""

# Convenient ds for storing molecule and batch
from dataclasses import dataclass

from typing import Optional

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from qm9_data_loader import RawMolecule


# --------------------------------------------
# Constants and Vocabularies
# --------------------------------------------

# Fixed coordinate scale factor used by SemlaFlow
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
    units: str = "angstrom"


@dataclass(frozen=True)
class PreparedMolecule:
    coords: torch.Tensor
    atom_types: torch.Tensor
    charges: torch.Tensor
    bonds: torch.Tensor
    atom_mask: torch.Tensor
    atom_count: int
    molecule_id: Optional[str]
    coordinate_transform: CoordinateTransform
    


# --------------------------------------------
# Interface between DataLoader and Batcher
# --------------------------------------------

# Convert one RawMolecule to a PreparedMolecule, applying coordinate preprocessing, atom and charge encoding, and bond densification.
def preprocess_molecule(molecule: RawMolecule, *, training: bool = False, rng: Optional[np.random.Generator] = None) -> PreparedMolecule:
    # 1. Preprocess coordinates: center, scale, and optionally rotate.
    coords, coord_transform = preprocess_coordinates(molecule.coords, training=training, rng=rng)
    
    # 2. Encode atomic numbers and formal charges as categorical class IDs.
    atom_types = encode_atoms(molecule.atomics)
    charges = encode_charges(molecule.charges)
    
    # 3. Determine and validate the number of atoms.
    n_atoms = int(molecule.seq_length)
    if atom_types.numel() != n_atoms or charges.numel() != n_atoms or coords.shape[0] != n_atoms:
        raise ValueError("coordinates, atom types, and charges must have the same atom count")
    
    # 4. Convert sparse bond edges into a dense symmetric bond-class matrix. 
    # [FIXME: NEEDED ONLY IF THE MODEL WILL ACTUALLY NEED DENSE BONDS, OTHERWISE KEEP SPARSE]
    bonds = dense_bond_classes(molecule.bond_indices, molecule.bond_types, n_atoms)
    
    # 5. Assemble the standardized prepared representation.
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




# --------------------------------------------
# Support Functions
# --------------------------------------------

# Input validation and conversion to 1D long tensor
def _as_long_1d(values: torch.Tensor) -> torch.Tensor:
    tensor = torch.as_tensor(values, dtype=torch.long)
    if tensor.ndim != 1:
        raise ValueError(f"Must have shape [N], got {tuple(tensor.shape)}")
    return tensor

# Encode atomic numbers to ATOM_TO_CLASS
def encode_atoms(atomic_numbers: torch.Tensor) -> torch.Tensor:
    values = _as_long_1d(atomic_numbers)
    # check if all atoms are in the known set
    # unknown = sorted(set(values.tolist()) - set(ATOM_TO_CLASS))
    # if unknown:
        # raise ValueError(f"Unsupported QM9 atomic numbers: {unknown}")
    return torch.tensor([ATOM_TO_CLASS[int(value)] for value in values], dtype=torch.long)

'''
def decode_atoms(atom_classes: torch.Tensor) -> torch.Tensor:
    values = _as_long_1d(atom_classes)
    # check if all atoms are in the known set
    # if bool(((values < 0) | (values >= len(ATOM_NUMBERS))).any()):
        # raise ValueError("atom class ID is outside the project vocabulary")
    return torch.tensor([ATOM_NUMBERS[int(value)] for value in values], dtype=torch.long)
'''

# Encode charges to CHARGE_TO_CLASS
def encode_charges(charges: torch.Tensor) -> torch.Tensor:
    values = _as_long_1d(charges)
    # check if all charges are in the known set
    # unknown = sorted(set(values.tolist()) - set(CHARGE_TO_CLASS))
    # if unknown:
        # raise ValueError(f"Unsupported QM9 formal charges: {unknown}")
    return torch.tensor([CHARGE_TO_CLASS[int(value)] for value in values], dtype=torch.long)

'''
def decode_charges(charge_classes: torch.Tensor) -> torch.Tensor:
    values = _as_long_1d(charge_classes)
    # check if all charges are in the known set
    # if bool(((values < 0) | (values >= len(CHARGE_VALUES))).any()):
        # raise ValueError("charge class ID is outside the project vocabulary")
    return torch.tensor([CHARGE_VALUES[int(value)] for value in values], dtype=torch.long)
'''

# Convert the sparse bonds representation into a dense one (if needed by the models)
# Create dense symmetric [N,N] classes from sparse .smol edges.
# Class 0 is NO_BOND, classes 1..4 retain SemlaFlow's verified bond IDs. The diagonal remains NO_BOND; project pair masks exclude it from losses.
def dense_bond_classes(bond_indices: torch.Tensor, bond_types: torch.Tensor, n_atoms: int) -> torch.Tensor:

    indices = torch.as_tensor(bond_indices, dtype=torch.long)
    types = _as_long_1d(bond_types, "bond_types")
    
    if indices.ndim != 2 or tuple(indices.shape[1:]) != (2,):
        raise ValueError(f"bond_indices must have shape [M,2], got {tuple(indices.shape)}")
    if indices.shape[0] != types.numel():
        raise ValueError("bond_indices and bond_types must have equal edge counts")
    if n_atoms < 1:
        raise ValueError("n_atoms must be positive")

    # Dense matrix init
    dense = torch.full((n_atoms, n_atoms), NO_BOND, dtype=torch.long)
    # Seen set to detect duplicate edges
    seen: set[tuple[int, int]] = set()
    # For each pair of indices and bond type, fill the dense matrix
    for (src, dst), bond_type in zip(indices.tolist(), types.tolist()):
        # if src < 0 or dst < 0 or src >= n_atoms or dst >= n_atoms:
            # raise ValueError(f"bond endpoint {(src, dst)} is outside [0, {n_atoms})")
        
        # seen check
        key = (min(src, dst), max(src, dst))
        if key in seen:
            raise ValueError(f"duplicate undirected bond: {key}")

        seen.add(key)
        dense[src, dst] = bond_type
        dense[dst, src] = bond_type
    return dense



# Preprocess a single molecule, by applying:
# 1) Arithmetic Centering;
# 2) Scaling, using the fixed COORD_SCALE factor;
# 3) Random Rotation (training only), using SciPy's uniform SO(3) sampler. Done iff training=True and rng is not None
# Returning a CoordinateTrasform object that records the information needed to reverse the transformation.
def preprocess_coordinates(coords: torch.Tensor, *, training: bool, rng: Optional[np.random.Generator] = None) -> tuple[torch.Tensor, CoordinateTransform]:

    source = torch.as_tensor(coords, dtype=torch.float32)
    
    #if source.ndim != 2 or source.shape[1] != 3 or source.shape[0] < 1:
        #raise ValueError(f"coords must have shape [N,3] with N>0, got {tuple(source.shape)}")
    #if not bool(torch.isfinite(source).all()):
        #raise ValueError("coords contain non-finite values")

    # Center computation
    center = source.mean(dim=0)
    
    # Centering and Scaling
    centered = (source - center) / COORD_SCALE
    
    # Rotation matrix init, as an identity matrix (no rotation)
    rotation_matrix = torch.eye(3, dtype=source.dtype)
    
    # Apply rotation in training
    if training:
        if rng is None:
            raise ValueError("training coordinate augmentation requires a per-sample RNG")
        # Generate a random rotation using scipy.spatial.transform.Rotation
        rotation = Rotation.random(random_state=rng)
        rotation_matrix = torch.as_tensor(rotation.as_matrix(), dtype=source.dtype)
        # Rotate the centered coordinates using the rotation matrix. Note that we use @ R.T because we are treating the coordinates as row vectors.
        centered = centered @ rotation_matrix.T

    # Store the operations
    transform = CoordinateTransform(
        center=center.detach().clone(),
        rotation_matrix=rotation_matrix.detach().clone(),
    )
    
    return centered, transform


# Reverse the CoordinateTransform applied to a molecule's coordinates, returning the original coordinates.
def inverse_coordinates(coords: torch.Tensor, transform: CoordinateTransform) -> torch.Tensor:
    
    normalized = torch.as_tensor(coords, dtype=torch.float32)
    if normalized.ndim != 2 or normalized.shape[1] != 3:
        raise ValueError(f"coords must have shape [N,3], got {tuple(normalized.shape)}")
    # Forward uses row vectors @ R.T; inverse therefore uses @ R.
    unrotated = normalized @ transform.rotation_matrix
    return unrotated * transform.scale + transform.center




# fixme:
def collate_molecules(
    molecules: list[PreparedMolecule],
    *,
    pad_to: Optional[int] = None,
) -> dict[str, torch.Tensor | tuple[Optional[str], ...]]:
    """Compatibility wrapper; batching is implemented in :mod:`batcher`."""
    try:
        from .batcher import collate_molecules as batch_molecules
    except ImportError:  # Support direct imports when src/data is on PYTHONPATH.
        from batcher import collate_molecules as batch_molecules
    return batch_molecules(molecules, pad_to=pad_to)
