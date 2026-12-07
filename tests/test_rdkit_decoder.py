"""Phase 6 decoder steps 3-6 (decoding/rdkit_decoder.py) and gate G6 on real QM9.  Skipped without RDKit."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest
from unittest import mock

import torch

from decoding.rdkit_decoder import HAVE_RDKIT, decode_batch
from decoding.schema import SANITIZATION, SCHEMA, DecoderConfig
from qm9_data_loader import DEFAULT_QM9_DATA_DIR, load_qm9_split
from qm9_preprocessing import COORD_SCALE
sys.path.insert(0, str(Path(__file__).resolve().parent))  # phase6_fixtures, also outside `discover -s tests`
from phase6_fixtures import (
    AMMONIUM,
    BENZENE,
    ETHENE,
    ETHYNE,
    HYDROXIDE,
    METHANE,
    METHANE_AND_WATER,
    METHYL_RADICAL,
    OPEN_AROMATIC,
    PENTAVALENT_CARBON,
    batch,
    line_coords,
)

if HAVE_RDKIT:
    from rdkit import Chem

ANGSTROM = DecoderConfig(coordinate_units="angstrom")


def decode(molecules, config=ANGSTROM, scale=1.0, **kwargs):
    data = batch(molecules, scale=scale)
    return decode_batch(data["types"], data["charges"], data["bonds"], data["coords"], data["mask"], data["counts"],
                        config, keep_molecule=True, **kwargs)


@unittest.skipUnless(HAVE_RDKIT, "RDKit is not installed")
class ConstructionTests(unittest.TestCase):
    def test_vocabulary_round_trip(self) -> None:
        results = decode([METHANE, ETHENE, ETHYNE, BENZENE, AMMONIUM, HYDROXIDE])
        self.assertTrue(all(r.sanitized for r in results), [r.failure_message for r in results])
        self.assertEqual([r.smiles for r in results], ["C", "C=C", "C#C", "c1ccccc1", "[NH4+]", "[OH-]"])
        mol = results[1].molecule
        self.assertEqual([a.GetAtomicNum() for a in mol.GetAtoms()], [6, 6, 1, 1, 1, 1])
        self.assertEqual(results[1].molecule.GetBondBetweenAtoms(0, 1).GetBondType(), Chem.BondType.DOUBLE)
        self.assertEqual(results[2].molecule.GetBondBetweenAtoms(0, 1).GetBondType(), Chem.BondType.TRIPLE)
        self.assertEqual(results[4].molecule.GetAtomWithIdx(0).GetFormalCharge(), 1)
        self.assertEqual(results[5].molecule.GetAtomWithIdx(0).GetFormalCharge(), -1)
        self.assertEqual([r.net_charge for r in results], [0, 0, 0, 0, 1, -1])

    def test_aromatic_bonds_flag_both_endpoints(self) -> None:  # J5
        result = decode([BENZENE])[0]
        self.assertEqual((result.aromatic_bonds, result.aromatic_bonds_outside_ring), (6, 0))
        mol = result.molecule
        self.assertTrue(all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in range(6)))
        self.assertTrue(all(mol.GetBondBetweenAtoms(i, (i + 1) % 6).GetIsAromatic() for i in range(6)))

    def test_aromatic_bond_outside_a_ring_fails_instead_of_being_rewritten(self) -> None:  # J5, J7
        result = decode([OPEN_AROMATIC])[0]
        self.assertTrue(result.converted)
        self.assertFalse(result.sanitized)
        self.assertEqual((result.failure_stage, result.failure_type), (SANITIZATION, "AtomKekulizeException"))
        self.assertEqual(result.aromatic_bonds_outside_ring, 1)
        self.assertIsNone(result.smiles)
        self.assertIsNone(result.descriptors)  # K4

    def test_over_valent_atom_is_recorded_not_repaired(self) -> None:  # J7
        result = decode([PENTAVALENT_CARBON])[0]
        self.assertTrue(result.converted)
        self.assertEqual((result.failure_stage, result.failure_type), (SANITIZATION, "AtomValenceException"))
        self.assertIn("valence", result.failure_message.lower())
        self.assertEqual(result.component_count, 1)

    def test_no_hydrogens_are_added(self) -> None:  # J3
        radical = decode([METHYL_RADICAL])[0]
        self.assertTrue(radical.sanitized)
        self.assertEqual(radical.smiles, "[CH3]")       # not methane
        self.assertEqual(radical.radical_electrons, 1)
        self.assertFalse(radical.closed_shell)
        self.assertEqual(radical.molecule.GetNumAtoms(), 4)
        self.assertEqual(radical.molecule.GetAtomWithIdx(0).GetNumImplicitHs(), 0)
        methane = decode([METHANE])[0]
        self.assertEqual((methane.radical_electrons, methane.molecule.GetNumAtoms()), (0, 5))

    def test_disconnected_molecule_sanitizes_and_keeps_every_fragment(self) -> None:  # J8
        result = decode([METHANE_AND_WATER])[0]
        self.assertTrue(result.sanitized)
        self.assertEqual(result.component_count, 2)
        self.assertFalse(result.connected)
        self.assertEqual(result.smiles, "C.O")
        self.assertEqual(result.molecule.GetNumAtoms(), 8)

    def test_failure_after_remove_hs_is_recorded_not_raised(self) -> None:  # J7, J9
        # Seen on generated Fisher samples: SanitizeMol passes with explicit hydrogens, then the
        # re-sanitization inside Chem.RemoveHs fails to kekulize. It must cost one sample, not the file.
        def unkekulizable(_molecule):
            raise Chem.KekulizeException("Can't kekulize mol.  Unkekulized atoms: 0")

        with mock.patch("decoding.rdkit_decoder.canonical_smiles", side_effect=unkekulizable):
            failed, = decode([METHANE])
        self.assertTrue(failed.converted)
        self.assertFalse(failed.sanitized)
        self.assertEqual((failed.failure_stage, failed.failure_type), (SANITIZATION, "KekulizeException"))
        self.assertTrue(failed.failure_message.startswith("after RemoveHs:"))
        self.assertIsNone(failed.smiles)
        self.assertIsNone(failed.descriptors)        # K4
        self.assertIsNone(failed.radical_electrons)  # the stage that defines it was not passed
        self.assertIsNone(failed.molecule)
        self.assertEqual([r.sanitized for r in decode([METHANE, METHANE])], [True, True])

    def test_one_result_per_request_in_order(self) -> None:  # J9
        data = batch([METHANE, PENTAVALENT_CARBON, METHANE])
        data["bonds"][2, 0, 1] = 2  # asymmetric: schema failure
        results = decode_batch(data["types"], data["charges"], data["bonds"], data["coords"], data["mask"],
                               data["counts"], ANGSTROM, index_offset=10)
        self.assertEqual([r.index for r in results], [10, 11, 12])
        self.assertEqual([r.failure_stage for r in results], [None, SANITIZATION, SCHEMA])
        self.assertEqual([r.converted for r in results], [True, True, False])

    def test_conformer_is_in_angstrom(self) -> None:
        result = decode([METHANE], config=DecoderConfig("normalized"), scale=COORD_SCALE)[0]
        positions = torch.tensor(result.molecule.GetConformer().GetPositions())
        self.assertTrue(torch.allclose(positions, line_coords(5), atol=1e-9))

    def test_descriptors_of_a_sanitized_molecule(self) -> None:
        result = decode([METHANE])[0]
        self.assertAlmostEqual(result.descriptors["molecular_weight"], 16.043, places=3)
        self.assertEqual(result.descriptors["rotatable_bonds"], 0.0)

    def test_a_batch_without_bonds_cannot_be_decoded(self) -> None:
        data = batch([METHANE])
        with self.assertRaisesRegex(ValueError, "charges and bonds"):
            decode_batch(data["types"], data["charges"], None, data["coords"], data["mask"], data["counts"], ANGSTROM)


@unittest.skipUnless(HAVE_RDKIT and (DEFAULT_QM9_DATA_DIR / "test.smol").exists(), "RDKit or QM9 data missing")
class RealQM9Tests(unittest.TestCase):
    """Gate G6: known-valid molecules, so any failure is a decoder, vocabulary or scale bug."""

    @classmethod
    def setUpClass(cls) -> None:
        script =Path(__file__).resolve().parents[1] / "scripts" / "evaluate_molecules.py"
        spec = importlib.util.spec_from_file_location("evaluate_molecules", script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        split = load_qm9_split("test")
        cls.molecules = [split[i] for i in range(0, len(split), 13)]  # ~1,000 spread over the file
        cls.reference = module.decode_reference(cls.molecules)

    def test_real_molecules_decode_and_sanitize(self) -> None:
        g6 = self.reference["gate_g6"]
        self.assertTrue(g6["passed"], g6)
        self.assertGreaterEqual(g6["validity"]["value"], 0.99)
        # Molecules without charge labels are neutral closed-shell QM9 molecules. On the whole training
        # split 14 of 76,155 fail to kekulize and ~1.3 % keep a radical pair (an oxime C=N labelled
        # single): label noise, so the bound is not 1.
        self.assertGreaterEqual(g6["uncharged_validity"]["value"], 0.995)
        self.assertGreaterEqual(g6["uncharged_closed_shell"]["value"], 0.97)
        self.assertEqual(self.reference["metrics"]["rates"]["conversion"]["value"], 1.0)
        self.assertEqual(self.reference["molecules"], len(self.molecules))

    def test_real_geometry_round_trips_through_the_scale(self) -> None:
        geometry = self.reference["metrics"]["geometry"]
        self.assertLess(geometry["centering_residual_max"], 1e-3)
        self.assertGreater(geometry["min_pair_distance"]["quantiles"]["0.05"], 0.9)  # X-H bonds, in Å


if __name__ == "__main__":
    unittest.main()
