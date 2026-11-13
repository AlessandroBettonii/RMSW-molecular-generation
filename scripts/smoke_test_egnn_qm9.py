"""Run the EGNN on a few real, preprocessed QM9 batches.

From the ``RMSW-molecular-generation`` directory, run for example::

    ./.venv/bin/python scripts/smoke_test_egnn_qm9.py --split train --num-batches 2

Categorical inputs here use a simple uniform-to-clean interpolation solely to
exercise model inputs and outputs. The coordinate velocity prediction loss is
computed against the target velocity from the same centered Gaussian path.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
# The data modules are currently imported as top-level modules by project code.
for module_path in (SRC, SRC / "data", SRC / "data" / "batching"):
    sys.path.insert(0, str(module_path))

from batching.batcher import collate_molecules  # noqa: E402
from flows.coordinate_flow import (  # noqa: E402
    interpolate_coordinates,
    sample_gaussian_noise,
    target_velocity,
)
from models.molecular_generator import ModelState, MolecularGenerator  # noqa: E402
from qm9_data_loader import DEFAULT_QM9_DATA_DIR, QM9_SPLITS, load_qm9_split  # noqa: E402
from qm9_preprocessing import preprocess_molecule  # noqa: E402
from training.losses import coordinate_velocity_loss  # noqa: E402


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=QM9_SPLITS, default="train")
    parser.add_argument("--num-batches", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu", help="PyTorch device, such as cpu or cuda")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_QM9_DATA_DIR,
        help=f"directory containing train.smol, val.smol, and test.smol (default: {DEFAULT_QM9_DATA_DIR})",
    )
    return parser.parse_args()


def _make_noisy_state(
    batch: dict[str, torch.Tensor], generator: torch.Generator
) -> tuple[ModelState, torch.Tensor, torch.Tensor]:
    """Create valid model inputs from a real batch for a forward smoke check."""
    coords = batch["coords"]
    atom_mask = batch["atom_mask"]
    pair_mask = batch["pair_mask"]
    atom_counts = batch["atom_counts"]
    batch_size = coords.shape[0]
    device = coords.device
    dtype = coords.dtype

    time = torch.rand((batch_size,), generator=generator, device=device, dtype=dtype)
    atom_mask_f = atom_mask[..., None].to(dtype)
    pair_mask_f = pair_mask[..., None].to(dtype)

    noise = sample_gaussian_noise(atom_mask, dtype=dtype, generator=generator)
    coords_t = interpolate_coordinates(noise, coords, time, atom_mask)
    velocity_target = target_velocity(noise, coords, atom_mask)

    atom_clean = torch.nn.functional.one_hot(batch["atom_types"], num_classes=5).to(dtype)
    charge_clean = torch.nn.functional.one_hot(batch["charges"], num_classes=3).to(dtype)
    bond_clean = torch.nn.functional.one_hot(batch["bonds"], num_classes=5).to(dtype)
    atom_features = ((1.0 - time[:, None, None]) / 5.0 + time[:, None, None] * atom_clean) * atom_mask_f
    charge_features = ((1.0 - time[:, None, None]) / 3.0 + time[:, None, None] * charge_clean) * atom_mask_f
    bond_features = ((1.0 - time[:, None, None, None]) / 5.0 + time[:, None, None, None] * bond_clean)
    bond_features = bond_features * pair_mask_f

    state = ModelState(
        coords=coords_t,
        atom_features=atom_features,
        charge_features=charge_features,
        bond_features=bond_features,
        atom_mask=atom_mask,
        atom_counts=atom_counts,
        pair_mask=pair_mask,
    )
    return state, time, velocity_target


def _check_prediction(prediction, batch: dict[str, torch.Tensor]) -> None:
    atom_mask = batch["atom_mask"]
    pair_mask = batch["pair_mask"]
    expected = {
        "coord_velocity": batch["coords"].shape,
        "atom_logits": (*atom_mask.shape, 5),
        "charge_logits": (*atom_mask.shape, 3),
        "bond_logits": (*pair_mask.shape, 5),
    }
    for name, shape in expected.items():
        value = getattr(prediction, name)
        if tuple(value.shape) != tuple(shape):
            raise AssertionError(f"{name} has shape {tuple(value.shape)}, expected {tuple(shape)}")
        valid = atom_mask if name != "bond_logits" else pair_mask
        if not bool(torch.isfinite(value[valid]).all()):
            raise AssertionError(f"{name} contains non-finite values on valid entries")

    if not torch.allclose(prediction.bond_logits, prediction.bond_logits.transpose(1, 2), atol=1e-6):
        raise AssertionError("bond logits are not symmetric")
    velocity_sum = prediction.coord_velocity.sum(dim=1)
    if not torch.allclose(velocity_sum, torch.zeros_like(velocity_sum), atol=1e-5):
        raise AssertionError("predicted coordinate velocity is not centered")
    if bool(prediction.coord_velocity[~atom_mask].any()):
        raise AssertionError("coordinate velocity is nonzero on padded atoms")
    if bool(prediction.bond_logits[~pair_mask].any()):
        raise AssertionError("bond logits are nonzero on invalid pairs")


def _max_abs(value: torch.Tensor) -> float:
    """Return a printable max magnitude, including for empty masked tensors."""
    return float(value.abs().max().item()) if value.numel() else 0.0


def main() -> None:
    args = _parse_args()
    if args.num_batches < 1:
        raise ValueError("--num-batches must be at least 1")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but CUDA is unavailable: {args.device}")
    device = torch.device(args.device)

    print("[1/5] Loading QM9 split and selecting molecules...")
    dataset = load_qm9_split(args.split, args.data_dir)
    needed = min(len(dataset), args.num_batches * args.batch_size)
    print(f"      split contains {len(dataset):,} molecules; preprocessing first {needed:,}")
    prepared = [preprocess_molecule(dataset[index]) for index in range(needed)]
    loader = DataLoader(prepared, batch_size=args.batch_size, shuffle=False, collate_fn=collate_molecules)

    print("[2/5] Building model and initializing deterministic smoke-test inputs...")
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    model = MolecularGenerator().to(device).eval()
    generator = torch.Generator(device=device).manual_seed(args.seed)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(f"      data: QM9 {args.split} from {dataset.source_path}")
    print(f"      model: {parameter_count:,} parameters, device={device}, seed={args.seed}")
    print(
        "      prediction heads: "
        f"coord={type(model.coord_head).__name__}, "
        f"atom={type(model.atom_head).__name__}, "
        f"charge={type(model.charge_head).__name__}, "
        f"bond={type(model.bond_head).__name__} "
        f"(defined in {type(model.atom_head).__module__})"
    )
    print(f"      config: layers={model.config.num_layers}, hidden_dim={model.config.hidden_dim}, "
          f"max_atoms={model.config.max_atoms}")
    print(f"[3/5] Running up to {args.num_batches} batch(es), batch_size={args.batch_size}...")

    with torch.inference_mode():
        for batch_index, batch in enumerate(loader, start=1):
            batch = {key: value.to(device) for key, value in batch.items()}
            print(f"  batch {batch_index}: collated {len(batch['atom_counts'])} molecule(s); "
                  f"atom counts={batch['atom_counts'].tolist()}, padded coords={tuple(batch['coords'].shape)}")

            print("    creating centered coordinate and categorical interpolation inputs...")
            state, time, velocity_target = _make_noisy_state(batch, generator)
            atom_mask = batch["atom_mask"]
            pair_mask = batch["pair_mask"]
            print(
                f"    state ready: t=[{time.min().item():.3f}, {time.max().item():.3f}], "
                f"valid atoms={int(atom_mask.sum().item())}, valid directed pairs={int(pair_mask.sum().item())}, "
                f"coordinate max|x|={_max_abs(state.coords):.4f}"
            )

            print("    running molecular-generator forward pass...")
            prediction = model(state, time)
            loss_coord = coordinate_velocity_loss(
                prediction.coord_velocity, velocity_target, atom_mask
            )
            print("    checking output shapes, finite values, masks, bond symmetry, and centered velocity...")
            _check_prediction(prediction, batch)
            center_error = _max_abs(prediction.coord_velocity.sum(dim=1))
            bond_symmetry_error = _max_abs(
                prediction.bond_logits - prediction.bond_logits.transpose(1, 2)
            )
            padded_velocity = _max_abs(prediction.coord_velocity[~atom_mask])
            invalid_bond_logits = _max_abs(prediction.bond_logits[~pair_mask])
            print(
                "    checks passed: "
                f"coord_velocity={tuple(prediction.coord_velocity.shape)} "
                f"(loss_coord={loss_coord.item():.6f}, "
                f"max|v|={_max_abs(prediction.coord_velocity):.4f}, "
                f"center residual={center_error:.2e}, padded max={padded_velocity:.1f}), "
                f"atom_logits={tuple(prediction.atom_logits.shape)}, "
                f"charge_logits={tuple(prediction.charge_logits.shape)}, "
                f"bond_logits={tuple(prediction.bond_logits.shape)} "
                f"(symmetry error={bond_symmetry_error:.1e}, "
                f"invalid-pair max={invalid_bond_logits:.1f})"
            )

    print(f"[4/5] All {len(loader)} selected batch(es) completed without shape, finiteness, masking, "
          "bond-symmetry, or velocity-centering errors.")
    print("[5/5] QM9 EGNN smoke check passed.")


if __name__ == "__main__":
    main()
