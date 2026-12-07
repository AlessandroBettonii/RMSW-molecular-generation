"""Decoder steps 3-6 (``md/PHASE6_PLAN.md`` §4): RDKit reconstruction and diagnostics.

Consumes only a validated sample (``decoding/schema.py``): class IDs, the
vocabulary and coordinates in angstrom.  No model, path or sampler code.

Construction follows SemlaFlow's ``mol_from_atoms`` (Irwin et al., 2024,
``semlaflow/util/rdkit.py``; read for guidance, not imported): an editable
molecule with one atom per real position and its formal charge, one bond per
bonded unordered pair with ``1:SINGLE 2:DOUBLE 3:TRIPLE 4:AROMATIC`` (this
project's class IDs), a conformer, ``UpdatePropertyCache(strict=False)`` on
every atom, then RDKit's normal ``SanitizeMol`` on a separate copy.  Two
deliberate differences, both in the direction of *not repairing*:

* every atom is ``SetNoImplicit(True)``.  Hydrogens are a generated atom class,
  so RDKit must not add implicit ones: an under-valent carbon stays a radical
  (``[CH3]``) instead of quietly becoming methane.  This is the convention of
  ``md/PHASE5_PLAN.md`` §12.4's measurement on real QM9.  Sanitization does not
  reject radicals, so their count is recorded (``radical_electrons``) and the
  metric layer reports a closed-shell rate beside validity.
* an aromatic bond also sets the aromatic flag on both endpoint atoms before
  sanitization (J5), so an aromatic bond outside a valid ring fails
  kekulization instead of being rewritten as single/double.

Nothing is repaired (J7): no valence fix, no bond deletion, no charge
neutralization, no dropped atoms, no ``AddHs`` (J3), no largest fragment (J8).
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator, Optional

import torch

from decoding.schema import (
    CONVERSION,
    SANITIZATION,
    DecodeResult,
    DecoderConfig,
    ValidatedSample,
    validate_sample,
)

try:
    from rdkit import Chem, rdBase
    from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors
    from rdkit.Geometry import Point3D
    HAVE_RDKIT = True
except ImportError:  # the schema and metric layers stay importable without RDKit
    HAVE_RDKIT = False

# Bumped whenever a change to this module or to decoding/schema.py could change
# a result; it keys the training reference cache.
DECODER_VERSION = "phase6-v2"  # v2: a RemoveHs failure is a recorded sanitization failure

# The fixed descriptor list (md/PHASE6_PLAN.md §5), on the hydrogen-suppressed copy.
DESCRIPTOR_NAMES = ("molecular_weight", "logp", "tpsa", "h_bond_donors", "h_bond_acceptors", "rotatable_bonds")


class RDKitUnavailableError(ImportError):
    pass


def require_rdkit() -> None:
    if not HAVE_RDKIT:
        raise RDKitUnavailableError(
            "RDKit is required for Phase 6 decoding; install the pinned version (requirements.txt: rdkit==2025.9.2)")


def rdkit_version() -> Optional[str]:
    return rdBase.rdkitVersion if HAVE_RDKIT else None


def _bond_types() -> dict:
    return {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE, 4: Chem.BondType.AROMATIC}


@contextmanager
def quiet_rdkit() -> Iterator[None]:
    """Silence RDKit's per-molecule log lines; the decoder captures every error itself."""
    blocker = rdBase.BlockLogs()
    try:
        yield
    finally:
        del blocker


def build_molecule(sample: ValidatedSample) -> "Chem.Mol":
    """Steps 3 and 4: the unsanitized molecule with its conformer (Å)."""
    require_rdkit()
    bond_types = _bond_types()
    editable = Chem.RWMol()
    for atomic_number, charge in zip(sample.atomic_numbers, sample.formal_charges):
        atom = Chem.Atom(int(atomic_number))
        atom.SetFormalCharge(int(charge))
        atom.SetNoImplicit(True)
        editable.AddAtom(atom)
    for i, j, bond_class in sample.bonds:  # i < j, each unordered pair once (J4)
        editable.AddBond(i, j, bond_types[bond_class])
        if bond_class == 4:  # J5: the bond and both endpoints, before sanitization
            editable.GetBondBetweenAtoms(i, j).SetIsAromatic(True)
            editable.GetAtomWithIdx(i).SetIsAromatic(True)
            editable.GetAtomWithIdx(j).SetIsAromatic(True)
    conformer = Chem.Conformer(sample.atom_count)
    for i, (x, y, z) in enumerate(sample.coords_angstrom.tolist()):
        conformer.SetAtomPosition(i, Point3D(x, y, z))
    molecule = editable.GetMol()
    molecule.AddConformer(conformer, assignId=True)
    for atom in molecule.GetAtoms():
        atom.UpdatePropertyCache(strict=False)
    return molecule


def _aromatic_outside_ring(molecule: "Chem.Mol") -> int:
    probe = Chem.Mol(molecule)
    Chem.FastFindRings(probe)
    return sum(1 for bond in probe.GetBonds() if bond.GetBondType() == Chem.BondType.AROMATIC
               and not bond.IsInRing())


def canonical_smiles(sanitized: "Chem.Mol") -> str:
    """Canonical isomeric SMILES of the hydrogen-suppressed molecule.

    No stereochemistry is assigned from 3D, so the conformer does not enter
    the string.  Generated and training molecules go through this one function.
    """
    return Chem.MolToSmiles(Chem.RemoveHs(sanitized), canonical=True, isomericSmiles=True)


def molecular_descriptors(sanitized: "Chem.Mol") -> dict[str, float]:
    heavy = Chem.RemoveHs(sanitized)
    return {
        "molecular_weight": float(Descriptors.MolWt(heavy)),
        "logp": float(Crippen.MolLogP(heavy)),
        "tpsa": float(rdMolDescriptors.CalcTPSA(heavy)),
        "h_bond_donors": float(rdMolDescriptors.CalcNumHBD(heavy)),
        "h_bond_acceptors": float(rdMolDescriptors.CalcNumHBA(heavy)),
        "rotatable_bonds": float(rdMolDescriptors.CalcNumRotatableBonds(heavy)),
    }


def decode_sample(sample: ValidatedSample, *, descriptors: bool = True, keep_molecule: bool = False) -> DecodeResult:
    """Steps 3-6 for one validated sample.  Always returns a result."""
    require_rdkit()
    result = DecodeResult(index=sample.index, atom_count=sample.atom_count, net_charge=sample.net_charge,
                          geometry=sample.geometry,
                          aromatic_bonds=sum(1 for _, _, bond_class in sample.bonds if bond_class == 4))
    try:
        molecule = build_molecule(sample)
    except Exception as exc:  # noqa: BLE001 - any construction error is a recorded conversion failure
        result.failure_stage, result.failure_type, result.failure_message = CONVERSION, type(exc).__name__, str(exc)
        return result
    result.converted = True
    result.component_count = len(Chem.GetMolFrags(molecule))  # J8: counted, never reduced
    if result.aromatic_bonds:
        result.aromatic_bonds_outside_ring = _aromatic_outside_ring(molecule)
    else:
        result.aromatic_bonds_outside_ring = 0

    sanitized = Chem.Mol(molecule)  # the unsanitized `molecule` is left untouched
    try:
        Chem.SanitizeMol(sanitized)
    except Exception as exc:  # noqa: BLE001 - recorded, not repaired (J7)
        result.failure_stage, result.failure_type, result.failure_message = (
            SANITIZATION, type(exc).__name__, str(exc).strip())
        return result
    # SMILES and descriptors work on Chem.RemoveHs, which sanitizes the hydrogen-suppressed copy again.
    # A molecule that sanitizes with its explicit hydrogens but not without them (seen: kekulization)
    # has no canonical SMILES, so it cannot be scored for uniqueness or novelty: it is recorded as a
    # sanitization failure, not repaired (J7), and one such sample never aborts the batch.
    try:
        smiles = canonical_smiles(sanitized)
        mol_descriptors = molecular_descriptors(sanitized) if descriptors else None
    except Exception as exc:  # noqa: BLE001 - recorded, not repaired (J7)
        result.failure_stage, result.failure_type, result.failure_message = (
            SANITIZATION, type(exc).__name__, f"after RemoveHs: {str(exc).strip()}")
        return result
    result.sanitized = True
    result.radical_electrons = sum(atom.GetNumRadicalElectrons() for atom in sanitized.GetAtoms())
    result.smiles = smiles
    result.descriptors = mol_descriptors
    if keep_molecule:
        result.molecule = sanitized
    return result


def decode_batch(atom_types: torch.Tensor, charges: Optional[torch.Tensor], bonds: Optional[torch.Tensor],
                 coords: torch.Tensor, atom_mask: torch.Tensor, atom_counts: torch.Tensor,
                 config: DecoderConfig, *, descriptors: bool = True, keep_molecule: bool = False,
                 index_offset: int = 0) -> list[DecodeResult]:
    """Decode a padded batch: exactly one result per requested sample, in order (J9).

    ``atom_types``/``charges``/``atom_mask`` are [B, N], ``bonds`` [B, N, N],
    ``coords`` [B, N, 3] in ``config.coordinate_units``, ``atom_counts`` [B].
    A batch without charges or bonds (Phases 2-4) cannot be decoded at all.
    """
    require_rdkit()
    if charges is None or bonds is None:
        raise ValueError("Phase 6 decoding needs charges and bonds; this batch has "
                         f"charges={'set' if charges is not None else None}, "
                         f"bonds={'set' if bonds is not None else None}")
    batch = atom_types.shape[0]
    if not (charges.shape[0] == bonds.shape[0] == coords.shape[0] == atom_mask.shape[0] == atom_counts.numel()
            == batch):
        raise ValueError("batch dimensions disagree")
    results = []
    with quiet_rdkit():
        for b in range(batch):
            index = index_offset + b
            checked = validate_sample(index, int(atom_counts[b]), atom_mask[b], atom_types[b], charges[b],
                                      bonds[b], coords[b], config)
            if isinstance(checked, DecodeResult):
                results.append(checked)
            else:
                results.append(decode_sample(checked, descriptors=descriptors, keep_molecule=keep_molecule))
    return results
