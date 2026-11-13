"""QM9 preprocessing contract implementation.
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
# atomic number mapping to classes -> 0:H - 1:C - 2:N - 3:O - 4:F
ATOM_TO_CLASS = {atomic_number: idx for idx, atomic_number in enumerate(ATOM_NUMBERS)}

# 0:-1 - 1:0 - 2:+1 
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
    """Store the metadata required to invert a molecule's coordinate transformation.
    Attributes:
        center: Original arithmetic mean of the molecule's coordinates, with
            shape [3], expressed in angstroms.
        rotation_matrix: Rotation matrix applied during preprocessing, with
            shape [3, 3]. The identity matrix represents no rotation.
        scale: Fixed coordinate scale factor used during normalization.
    """
    center: torch.Tensor
    rotation_matrix: torch.Tensor
    scale: float = COORD_SCALE
    units: str = "angstrom"


@dataclass(frozen=True)
class PreparedMolecule:
    """Represent a molecule after coordinate and categorical preprocessing.
    Attributes:
        coords: Centered, scaled coordinates, optionally rotated, with shape [N, 3].
        atom_types: Atomic-number class IDs, with shape [N].
        charges: Formal-charge class IDs, with shape [N].
        bonds: Dense symmetric bond-class matrix, with shape [N, N].
        atom_mask: Boolean mask with shape [N]; all entries are True because
            this representation contains no padding.
        atom_count: Number of atoms in the molecule.
        coordinate_transform: Metadata required to invert the coordinate
            preprocessing.
    """
    coords: torch.Tensor
    atom_types: torch.Tensor
    charges: torch.Tensor
    bonds: torch.Tensor
    atom_mask: torch.Tensor
    atom_count: int
    coordinate_transform: CoordinateTransform
    molecule_id: Optional[str] = None
    


# -----------------------------------------------------
# Interface 2 (after DataLoader and before Batcher)
# -----------------------------------------------------

# Convert one RawMolecule to a PreparedMolecule, applying coordinate preprocessing, atom and charge encoding, and bond densification.
def preprocess_molecule(molecule: RawMolecule, *, training: bool = False, rng: Optional[np.random.Generator] = None) -> PreparedMolecule:
    """Convert a raw molecule into the standardized prepared representation.
    Applies coordinate centering and scaling, optional random rotation, atom
    and formal-charge encoding, and conversion of sparse bonds into a dense
    bond-class matrix. The input molecule is not mutated.

    Args:
        molecule: Raw molecule containing coordinates, atomic numbers,
            formal charges, and sparse bond information.
        training: Whether to apply random rotational augmentation.
        rng: NumPy random generator used for rotational augmentation. Required
            when ``training`` is True.

    Returns:
        A PreparedMolecule containing transformed coordinates, encoded atom
        types and charges, dense bond classes, an atom mask, the atom count,
        and coordinate-transform metadata.

    Raises:
        ValueError: If the coordinate, atom-type, and charge counts disagree,
            if training augmentation is requested without an RNG, or if bond
            densification detects invalid input according to its checks.
    """

    # 1. Preprocess coordinates: center, scale, and optionally rotate.
    coords, coord_transform = preprocess_coordinates(molecule.coords, training=training, rng=rng)
    
    # 2. Encode atomic numbers and formal charges as categorical class IDs.
    atomic_numbers = getattr(molecule, "atomic_numbers", getattr(molecule, "atomics", None))
    if atomic_numbers is None:
        raise ValueError("molecule is missing atomic_numbers/atomics")
    atom_types = encode_atoms(atomic_numbers)
    charges = encode_charges(molecule.charges)
    
    # 3. Determine and validate the number of atoms.
    n_atoms = int(molecule.coords.shape[0])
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
        coordinate_transform=coord_transform,
        molecule_id=getattr(molecule, "molecule_id", getattr(molecule, "str_id", None)),
    )




# --------------------------------------------
# Support Functions
# --------------------------------------------

def _as_long_1d(values: torch.Tensor) -> torch.Tensor:
    """Convert input values to a one-dimensional integer tensor.
    Args:
        values: Tensor expected to have shape [N].

    Returns:
        A torch.long tensor with shape [N].

    Raises:
        ValueError: If the converted tensor is not one-dimensional.
    """
    
    tensor = torch.as_tensor(values)
    if tensor.ndim != 1:
        raise ValueError(f"Must have shape [N], got {tuple(tensor.shape)}")
    if tensor.dtype not in {
        torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64
    }:
        raise ValueError(f"Values must have an integer dtype, got {tensor.dtype}")
    return tensor.to(dtype=torch.long)


def encode_atoms(atomic_numbers: torch.Tensor) -> torch.Tensor:
    """Encode atomic numbers as consecutive categorical class IDs.
    Uses ``ATOM_TO_CLASS`` to map each supported atomic number to its
    corresponding zero-based class index.

    Args:
        atomic_numbers: Atomic numbers with shape [N].

    Returns:
        A torch.long tensor of class IDs with shape [N].
    """
    values = _as_long_1d(atomic_numbers)
    unknown = sorted(set(values.tolist()) - set(ATOM_TO_CLASS))
    if unknown:
        raise ValueError(f"Unsupported QM9 atomic numbers: {unknown}")
    return torch.tensor([ATOM_TO_CLASS[int(value)] for value in values], dtype=torch.long)


def decode_atoms(atom_classes: torch.Tensor) -> torch.Tensor:
    """Decode atom class IDs to QM9 atomic numbers."""
    values = _as_long_1d(atom_classes)
    if bool(((values < 0) | (values >= len(ATOM_NUMBERS))).any()):
        raise ValueError("atom class ID is outside the project vocabulary")
    return torch.tensor([ATOM_NUMBERS[int(value)] for value in values], dtype=torch.long)


def encode_charges(charges: torch.Tensor) -> torch.Tensor:
    """Encode formal charges as consecutive categorical class IDs.
    Uses ``CHARGE_TO_CLASS`` to map each supported formal charge to its
    corresponding zero-based class index.

    Args:
        charges: Formal charges with shape [N].

    Returns:
        A torch.long tensor of charge class IDs with shape [N].
    """
    
    values = _as_long_1d(charges)
    unknown = sorted(set(values.tolist()) - set(CHARGE_TO_CLASS))
    if unknown:
        raise ValueError(f"Unsupported QM9 formal charges: {unknown}")
    return torch.tensor([CHARGE_TO_CLASS[int(value)] for value in values], dtype=torch.long)


def decode_charges(charge_classes: torch.Tensor) -> torch.Tensor:
    """Decode charge class IDs to formal charges."""
    values = _as_long_1d(charge_classes)
    if bool(((values < 0) | (values >= len(CHARGE_VALUES))).any()):
        raise ValueError("charge class ID is outside the project vocabulary")
    return torch.tensor([CHARGE_VALUES[int(value)] for value in values], dtype=torch.long)


def dense_bond_classes(bond_indices: torch.Tensor, bond_types: torch.Tensor, n_atoms: int) -> torch.Tensor:
    """Convert sparse bond edges into a dense symmetric bond-class matrix.
    Initializes all atom pairs as ``NO_BOND`` and assigns each supplied bond
    type to both directions of its corresponding atom pair. The diagonal
    remains ``NO_BOND`` unless the input contains a self-edge.

    Args:
        bond_indices: Sparse bond endpoints with shape [M, 2], where each row
            contains the source and destination atom indices.
        bond_types: Bond-class IDs with shape [M]. IDs 1 through 4 represent
            single, double, triple, and aromatic bonds, respectively.
        n_atoms: Number of atoms in the molecule; must be positive.

    Returns:
        A torch.long tensor with shape [N, N], symmetric for valid non-self
        edges, using ``NO_BOND`` for unspecified pairs.
    
    Raises:
        ValueError: If the endpoint tensor has an invalid shape, the number
            of edges differs from the number of bond types, ``n_atoms`` is
            less than one, or a duplicate undirected edge is found.
    """
    indices = torch.as_tensor(bond_indices, dtype=torch.long)
    types = _as_long_1d(bond_types)
    
    if indices.ndim != 2 or tuple(indices.shape[1:]) != (2,):
        raise ValueError(f"bond_indices must have shape [M,2], got {tuple(indices.shape)}")
    if indices.shape[0] != types.numel():
        raise ValueError("bond_indices and bond_types must have equal edge counts")
    if n_atoms < 1:
        raise ValueError("n_atoms must be positive")
    if indices.numel() and (
        bool((indices < 0).any()) or bool((indices >= n_atoms).any())
    ):
        raise ValueError(f"bond endpoint is outside [0, {n_atoms})")
    if types.numel() and bool(((types < 1) | (types >= N_BOND_CLASSES)).any()):
        raise ValueError(f"bond types must be in the range [1, {N_BOND_CLASSES})")

    # Dense matrix init
    dense = torch.full((n_atoms, n_atoms), NO_BOND, dtype=torch.long)
    # Seen set to detect duplicate edges
    seen: set[tuple[int, int]] = set()
    # For each pair of indices and bond type, fill the dense matrix
    for (src, dst), bond_type in zip(indices.tolist(), types.tolist()):
        if src == dst:
            raise ValueError("self bonds are not allowed")
        
        # seen check
        key = (min(src, dst), max(src, dst))
        if key in seen:
            raise ValueError(f"duplicate undirected bond: {key}")

        seen.add(key)
        dense[src, dst] = bond_type
        dense[dst, src] = bond_type
    return dense




def preprocess_coordinates(coords: torch.Tensor, *, training: bool, rng: Optional[np.random.Generator] = None) -> tuple[torch.Tensor, CoordinateTransform]:
    """Center, scale, and optionally rotate molecular coordinates.
    Computes the arithmetic mean of the coordinates, subtracts it from every
    atom position, and divides the centered coordinates by ``COORD_SCALE``.
    When training is enabled, applies a random three-dimensional rotation
    sampled by SciPy and records the transformation metadata.

    Args:
        coords: Molecular coordinates in angstroms, with expected shape
            [N, 3].
        training: Whether to apply random rotational augmentation.
        rng: NumPy random generator used to sample the rotation. Required
            when ``training`` is True.

    Returns:
        A tuple containing:
        - The transformed coordinates with shape [N, 3].
        - A CoordinateTransform storing the original center, applied rotation
        matrix, and scale factor.

    Raises:
        ValueError: If training is True and no random generator is provided.
    """

    source = torch.as_tensor(coords, dtype=torch.float32)
    
    if source.ndim != 2 or source.shape[1] != 3 or source.shape[0] < 1:
        raise ValueError(f"coords must have shape [N,3] with N>0, got {tuple(source.shape)}")
    if not bool(torch.isfinite(source).all()):
        raise ValueError("coords contain non-finite values")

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



def inverse_coordinates(coords: torch.Tensor, transform: CoordinateTransform) -> torch.Tensor:
    """Invert the coordinate transformation recorded during preprocessing.
    Reverses the rotation, restores the original coordinate scale, and adds
    back the original molecular center.

    Args:
        coords: Transformed coordinates with shape [N, 3].
        transform: Metadata returned by ``preprocess_coordinates``.

    Returns:
        Coordinates reconstructed in the original coordinate frame, with
        shape [N, 3] and units of angstroms.

    Raises:
        ValueError: If ``coords`` does not have shape [N, 3].
    """
    
    normalized = torch.as_tensor(coords, dtype=torch.float32)
    if normalized.ndim != 2 or normalized.shape[1] != 3:
        raise ValueError(f"coords must have shape [N,3], got {tuple(normalized.shape)}")
    # Forward uses row vectors @ R.T; inverse therefore uses @ R.
    unrotated = normalized @ transform.rotation_matrix
    return unrotated * transform.scale + transform.center
