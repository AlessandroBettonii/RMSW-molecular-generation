"""Batch preprocessed QM9 molecules into padded model inputs."""

import torch

from qm9_preprocessing import PreparedMolecule


# --------------------------------------------
# Interface 3.1 (after Preprocessing)
# --------------------------------------------

def collate_molecules(molecules: list[PreparedMolecule]) -> dict[str, torch.Tensor]:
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

    '''
    for index, molecule in enumerate(molecules):
        
        # Validate the tensor shapes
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
        
        # Validate the mask
        mask = molecule.atom_mask
        if mask.dtype != torch.bool:
            raise ValueError(f"molecule {index} atom_mask must have dtype torch.bool")
        if not bool(mask.all()):
            raise ValueError(
                f"molecule {index} atom_mask must mark all first atom_count positions as real"
            )
    '''
    n_padded = max(molecule.atom_count for molecule in molecules)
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
    }
