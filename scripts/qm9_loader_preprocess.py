
from dataclasses import fields
import torch

from src.data.qm9_data_loader import load_qm9_split
from src.data.qm9_preprocessing import preprocess_molecule

def main():
    
    print("Loading QM9...")
    # 1. Load the real training split
    dataset = load_qm9_split("train")

    print("=== DATASET ===")
    print(f"Split: {dataset.split}")
    print(f"Number of molecules: {len(dataset)}")
    print(f"Source file: {dataset.source_path}")

    # 2. Retrieve one raw molecule
    raw = dataset[0]

    print("\n=== RAW MOLECULE ===")
    describe_tensor("Coordinates (angstroms)", raw.coords)
    describe_tensor("Atomic numbers", raw.atomic_numbers)
    describe_tensor("Charges", raw.charges)
    describe_tensor("Bond indices", raw.bond_indices)
    describe_tensor("Bond types", raw.bond_types)

    print(f"\nNumber of atoms: {len(raw.atomic_numbers)}")
    print(f"Number of bonds: {len(raw.bond_types)}")

    # 3. Preprocess that molecule
    prepared = preprocess_molecule(raw, training=False)

    print("\n=== PREPROCESSED MOLECULE ===")

    # Display all declared fields without assuming their names
    for field in fields(prepared):
        value = getattr(prepared, field.name)

        if isinstance(value, torch.Tensor):
            describe_tensor(field.name, value)
        else:
            print(f"\n{field.name}: {value}")

    # 4. Check coordinate centering, if coordinates are a field
    if hasattr(prepared, "coords"):
        coords = prepared.coords
        print("\n=== COORDINATE CHECK ===")
        print(f"Mean position: {coords.mean(dim=0)}")
        print(f"Coordinate min: {coords.min().item():.4f}")
        print(f"Coordinate max: {coords.max().item():.4f}")


def describe_tensor(name, tensor):
    print(f"\n{name}")
    print(f"  shape: {tuple(tensor.shape)}")
    print(f"  dtype: {tensor.dtype}")
    print(f"  values:\n{tensor}")


if __name__ == "__main__":
    main()
