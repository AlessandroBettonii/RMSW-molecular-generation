"""Write a compact preprocessing example for each QM9 dataset split."""

import json
from pathlib import Path

from src.data.qm9_data_loader import QM9_SPLITS, load_qm9_split
from src.data.qm9_preprocessing import BOND_NAMES, preprocess_molecule


REPORT_PATH = Path(__file__).resolve().parents[1] / "data" / "qm9" / "qm9_analysis_report.json"
ELEMENT_SYMBOLS = {1: "H", 6: "C", 7: "N", 8: "O", 9: "F"}


def main():
    report = {
        "description": "Preprocessing summary for the first molecule in each QM9 split.",
        "sample_index": 0,
        "splits": {},
    }

    for split in QM9_SPLITS:
        dataset = load_qm9_split(split)
        raw = dataset[0]
        prepared = preprocess_molecule(raw, training=False)
        transform = prepared.coordinate_transform

        report["splits"][split] = {
            "molecule_count": len(dataset),
            "source_file": str(dataset.source_path),
            "sample": {
                "molecule_id": raw.molecule_id,
                "atom_count": len(raw.atomic_numbers),
                "bond_count": len(raw.bond_types),
                "atoms": atom_records(raw, prepared),
                "bonds": bond_records(raw),
                "coordinate_preprocessing": {
                    "center_angstroms": rounded(transform.center.tolist()),
                    "scale": round(transform.scale, 6),
                    "mean_after_preprocessing": rounded(prepared.coords.mean(dim=0).tolist()),
                    "minimum": round(prepared.coords.min().item(), 6),
                    "maximum": round(prepared.coords.max().item(), 6),
                },
            },
        }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"QM9 analysis report written to {REPORT_PATH}")


def atom_records(raw, prepared):
    """Combine raw and encoded values per atom to avoid duplicate tensor dumps."""
    records = []
    for index, atomic_number in enumerate(raw.atomic_numbers.tolist()):
        records.append({
            "index": index,
            "element": ELEMENT_SYMBOLS.get(atomic_number, f"Z={atomic_number}"),
            "atomic_number": atomic_number,
            "formal_charge": int(raw.charges[index]),
            "atom_class": int(prepared.atom_types[index]),
            "charge_class": int(prepared.charges[index]),
            "coordinates_angstroms": rounded(raw.coords[index].tolist()),
            "processed_coordinates": rounded(prepared.coords[index].tolist()),
        })
    return records


def bond_records(raw):
    return [
        {
            "atoms": [atom_a, atom_b],
            "type": BOND_NAMES.get(bond_type, f"UNKNOWN_{bond_type}"),
            "type_id": bond_type,
        }
        for (atom_a, atom_b), bond_type in zip(
            raw.bond_indices.tolist(), raw.bond_types.tolist()
        )
    ]


def rounded(value):
    if isinstance(value, list):
        return [rounded(item) for item in value]
    if isinstance(value, float):
        return round(value, 6)
    return value


if __name__ == "__main__":
    main()
