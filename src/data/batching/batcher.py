"""Batch preprocessed QM9 molecules into padded model inputs."""

from __future__ import annotations

import torch

try:
    from ..qm9_preprocessing import PreparedMolecule
except ImportError:  # Support the project's historical top-level import layout.
    from qm9_preprocessing import PreparedMolecule


# --------------------------------------------
# Interface 3.1 (after Preprocessing)
# --------------------------------------------

def collate_molecules(
    molecules: list[PreparedMolecule], *, pad_to: int | None = None
) -> dict[str, torch.Tensor | tuple[str | None, ...]]:
    """Pad prepared molecules and construct atom and pair masks.

    Molecules are padded to the maximum atom count in the current batch.
    When used with ``BucketBatchSampler``, grouping molecules by size reduces
    padding overhead. Padding is based on the batch maximum, not the bucket
    boundary; therefore, tensor dimensions may vary between batches.

    ``atom_mask`` identifies real atoms, while ``pair_mask`` identifies
    distinct pairs of real atoms, excluding padding and diagonal pairs.
    ``pair_mask`` does not indicate whether a chemical bond exists.

    This function only batches preprocessed molecules; it does not transform
    molecular data or implement generative processes.
    """
    
    if not molecules:
        raise ValueError("cannot collate an empty molecule list")

    max_atoms = max(molecule.atom_count for molecule in molecules)
    n_padded = max_atoms if pad_to is None else pad_to
    if not isinstance(n_padded, int) or isinstance(n_padded, bool) or n_padded < max_atoms:
        raise ValueError(f"pad_to must be an integer at least {max_atoms}")

    for index, molecule in enumerate(molecules):
        n = molecule.atom_count
        expected_shapes = {
            "coords": (n, 3),
            "atom_types": (n,),
            "charges": (n,),
            "bonds": (n, n),
            "atom_mask": (n,),
        }
        for field, expected in expected_shapes.items():
            value = getattr(molecule, field)
            if not isinstance(value, torch.Tensor) or tuple(value.shape) != expected:
                actual = tuple(value.shape) if isinstance(value, torch.Tensor) else type(value).__name__
                raise ValueError(
                    f"molecule {index} {field} must have shape {expected} "
                    f"for atom_count={n}, got {actual}"
                )
        if molecule.atom_mask.dtype != torch.bool:
            raise ValueError(f"molecule {index} atom_mask must have dtype torch.bool")
        if not bool(molecule.atom_mask.all()):
            raise ValueError(
                f"molecule {index} atom_mask must mark all first atom_count positions as real"
            )
    batch_size = len(molecules)
    
    # batch tensors init and padding
    coords = torch.zeros((batch_size, n_padded, 3), dtype=torch.float32)
    atom_types = torch.zeros((batch_size, n_padded), dtype=torch.long)
    charges = torch.zeros((batch_size, n_padded), dtype=torch.long)
    bonds = torch.zeros((batch_size, n_padded, n_padded), dtype=torch.long)
    atom_mask = torch.zeros((batch_size, n_padded), dtype=torch.bool)

    # copy molecules into batch tensors
    for batch_idx, molecule in enumerate(molecules):
        n = molecule.atom_count
        coords[batch_idx, :n] = molecule.coords
        atom_types[batch_idx, :n] = molecule.atom_types
        charges[batch_idx, :n] = molecule.charges
        bonds[batch_idx, :n, :n] = molecule.bonds
        # the atom_mask is true in every position corresponding to a real atom, and false in every padded position
        atom_mask[batch_idx, :n] = True

    # generate the pair mask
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
        "molecule_ids": tuple(getattr(molecule, "molecule_id", None) for molecule in molecules),
    }
