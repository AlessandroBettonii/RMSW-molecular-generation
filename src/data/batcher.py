"""Batch preprocessed QM9 molecules into padded model inputs."""

from __future__ import annotations

from typing import Optional, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    try:
        from .qm9_preprocessing import PreparedMolecule
    except ImportError:  # Support direct imports when src/data is on PYTHONPATH.
        from qm9_preprocessing import PreparedMolecule


def collate_molecules(
    molecules: list[PreparedMolecule],
    *,
    pad_to: Optional[int] = None,
) -> dict[str, torch.Tensor | tuple[Optional[str], ...]]:
    """Pad project molecules and return explicit atom and off-diagonal pair masks."""
    if not molecules:
        raise ValueError("cannot collate an empty molecule list")

    for index, molecule in enumerate(molecules):
        required_fields = ("coords", "atom_types", "charges", "bonds", "atom_mask", "atom_count")
        missing = [field for field in required_fields if not hasattr(molecule, field)]
        if missing:
            raise ValueError(f"molecule {index} is missing required fields: {', '.join(missing)}")
        n = molecule.atom_count
        if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
            raise ValueError(f"molecule {index} atom_count must be a positive integer, got {n!r}")
        expected_shapes = {
            "coords": (n, 3),
            "atom_types": (n,),
            "charges": (n,),
            "bonds": (n, n),
            "atom_mask": (n,),
        }
        for field, expected in expected_shapes.items():
            value = getattr(molecule, field)
            if not isinstance(value, torch.Tensor):
                raise ValueError(f"molecule {index} {field} must be a torch.Tensor")
            actual = tuple(value.shape)
            if actual != expected:
                raise ValueError(
                    f"molecule {index} {field} must have shape {expected} "
                    f"for atom_count={n}, got {actual}"
                )
        mask = molecule.atom_mask
        if mask.dtype != torch.bool:
            raise ValueError(f"molecule {index} atom_mask must have dtype torch.bool")
        if not bool(mask.all()):
            raise ValueError(
                f"molecule {index} atom_mask must mark all first atom_count positions as real"
            )

    max_atoms = max(molecule.atom_count for molecule in molecules)
    if pad_to is not None and (not isinstance(pad_to, int) or isinstance(pad_to, bool)):
        raise ValueError(f"pad_to must be an integer, got {pad_to!r}")
    n_padded = max_atoms if pad_to is None else pad_to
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
