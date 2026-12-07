"""Phase 6: RDKit validity, uniqueness and novelty of saved evaluation samples.

Reads a samples file written by ``scripts/evaluate_joint.py --save-samples``
(``outputs/{phase5,fisher}/<name>_evalseed<E>_samples.pt``), decodes every
sampled variant in it (Gumbel: ``gumbel`` and ``uniform``; Fisher:
``mixture_logs`` and ``eq28``) with ``decoding/rdkit_decoder.py`` and writes the
``md/PHASE6_PLAN.md`` §6 table, with denominators, to
``outputs/phase6/<name>_evalseed<E>_molecules.json``.  It needs no GPU: the
molecules already exist.

Gate G6 comes first.  The training split is decoded through the same code
(true atom types, charges and bonds, preprocessed and inverse-scaled like a
generated batch), which gives the novelty reference set, the descriptor
reference and the QM9 ceiling of every rate.  The inputs are known-valid, so a
validity below ``--g6-min-validity`` is a decoder, vocabulary or scale bug and
the script stops before scoring a generated sample.  The result is cached in
``outputs/phase6/train_reference.json``, keyed by RDKit version, vocabulary,
decoder version and training-file size; any change rebuilds it.

Read the numbers with two facts from ``md/PHASE5_PLAN.md`` §12.4: the
dataset's charge labels are mostly not formal charges, and hydrogens are
explicit, so a sanitized molecule can be a radical (cation).  That is why the
report has ``valid_closed_shell`` and the net-neutral split beside validity,
and the QM9 ceiling of each in ``reference``.

Examples::

    python scripts/evaluate_molecules.py --reference-only            # build/check the cache and G6
    python scripts/evaluate_molecules.py outputs/phase5/full_L9H256_B32_S93750_seed0_evalseed0_samples.pt
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import platform
import sys
import tempfile
import time as wallclock
from typing import Any, Iterable, Optional

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
for module_path in (SRC, SRC / "data", SRC / "data" / "batching"):
    sys.path.insert(0, str(module_path))

from decoding.rdkit_decoder import (  # noqa: E402
    DECODER_VERSION,
    DESCRIPTOR_NAMES,
    decode_batch,
    decode_sample,
    quiet_rdkit,
    rdkit_version,
    require_rdkit,
)
from decoding.schema import COORDINATE_UNITS, VOCABULARY_VERSION, DecodeResult, DecoderConfig, validate_sample  # noqa: E402
from evaluation.generation_metrics import NA, generation_metrics, rate  # noqa: E402
from qm9_data_loader import DEFAULT_QM9_DATA_DIR, load_qm9_split  # noqa: E402
from qm9_preprocessing import COORD_SCALE, preprocess_molecule  # noqa: E402

DEFAULT_REFERENCE = PROJECT_ROOT / "outputs" / "phase6" / "train_reference.json"
G6_MIN_VALIDITY = 0.99
# Proposal, not specified (md/PHASE6_PLAN.md §9 G8, open item 3): below this charge-aware atom
# stability a validity number is labelled a plumbing run.  Recorded, never acted on.
G8_MIN_CHARGE_AWARE_ATOM_STABILITY = 0.95


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("samples", type=Path, nargs="?", help="a *_samples.pt file from evaluate_joint.py")
    parser.add_argument("--eval-report", type=Path,
                        help="the matching *_eval.json (default: next to the samples file, if present)")
    parser.add_argument("--variants", nargs="+", help="sampled variants to decode (default: all in the file)")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_QM9_DATA_DIR)
    parser.add_argument("--reference-cache", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--rebuild-reference", action="store_true", help="rebuild the cache even if it is current")
    parser.add_argument("--reference-only", action="store_true", help="build/check the reference and G6, then exit")
    parser.add_argument("--g6-min-validity", type=float, default=G6_MIN_VALIDITY)
    parser.add_argument("--allow-g6-failure", action="store_true",
                        help="score samples even if real QM9 does not decode (results are then not interpretable)")
    parser.add_argument("--output", type=Path, help="default: outputs/phase6/<samples name>_molecules.json")
    parser.add_argument("--per-sample", type=Path, help="optional JSONL with one decode record per sample")
    args = parser.parse_args(argv)
    if args.samples is None and not args.reference_only:
        parser.error("give a samples file, or --reference-only")
    return args


# --------------------------------------------
# Utilities
# --------------------------------------------

def jsonable(obj: Any) -> Any:
    """NaN / inf -> None, recursively, so every report is strict JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    return obj


def write_json(path: Path, payload: Any, indent: Optional[int] = 2) -> None:
    """Atomic: concurrent readers never see a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(handle, "w") as stream:
            json.dump(jsonable(payload), stream, indent=indent, allow_nan=False)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def dig(obj: Any, *path: Any) -> Any:
    for key in path:
        try:
            obj = obj[key]
        except (KeyError, IndexError, TypeError):
            return None
    return obj


def value(entry: dict) -> str:
    v = entry["value"]
    return f"{v:.4f} ({entry['numerator']}/{entry['denominator']})" if v != NA else f"n/a (0/{entry['denominator']})"


# --------------------------------------------
# Training reference and gate G6
# --------------------------------------------

def reference_key(data_dir: Path) -> dict[str, Any]:
    source = data_dir / "train.smol"
    return {"split": "train", "rdkit_version": rdkit_version(), "vocabulary_version": VOCABULARY_VERSION,
            "decoder_version": DECODER_VERSION, "descriptor_names": list(DESCRIPTOR_NAMES),
            "coordinate_scale": COORD_SCALE, "source_file_bytes": source.stat().st_size if source.exists() else None}


def decode_reference(molecules: Iterable, g6_min_validity: float = G6_MIN_VALIDITY) -> dict[str, Any]:
    """Decode real molecules exactly as a generated batch: preprocess (centre, scale), then inverse-scale.

    Returns the novelty set, descriptor values, the reference metrics and the G6 verdict.
    """
    config = DecoderConfig(coordinate_units="normalized")
    results: list[DecodeResult] = []
    uncharged: list[bool] = []
    with quiet_rdkit():
        for index, raw in enumerate(molecules):
            prepared = preprocess_molecule(raw, training=False)
            checked = validate_sample(index, prepared.atom_count, prepared.atom_mask, prepared.atom_types,
                                      prepared.charges, prepared.bonds, prepared.coords, config)
            results.append(checked if isinstance(checked, DecodeResult) else decode_sample(checked))
            uncharged.append(not bool(raw.charges.ne(0).any()))
    metrics = generation_metrics(results, None, descriptor_names=DESCRIPTOR_NAMES)
    plain = [r for r, u in zip(results, uncharged) if u]
    validity = metrics["rates"]["validity"]
    g6 = {
        "validity": validity,
        # Molecules without any charge label are real, neutral, closed-shell QM9 molecules: they
        # must all sanitize without radicals.  Failures confined to charged molecules are the
        # dataset's labels (PHASE5_PLAN.md §12.4), not the decoder.
        "uncharged_validity": rate(sum(r.sanitized for r in plain), len(plain)),
        "uncharged_closed_shell": rate(sum(bool(r.sanitized and r.closed_shell) for r in plain), len(plain)),
        "threshold": g6_min_validity,
    }
    g6["passed"] = validity["value"] != NA and validity["value"] >= g6_min_validity
    sanitized = [r for r in results if r.sanitized]
    return {
        "molecules": len(results),
        "smiles": sorted({r.smiles for r in sanitized}),
        "descriptor_values": {name: [round(r.descriptors[name], 5) for r in sanitized] for name in DESCRIPTOR_NAMES},
        "metrics": metrics,
        "gate_g6": g6,
    }


def load_or_build_reference(cache: Path, data_dir: Path, *, rebuild: bool = False,
                            g6_min_validity: float = G6_MIN_VALIDITY) -> dict[str, Any]:
    key = reference_key(data_dir)
    if cache.exists() and not rebuild:
        stored = json.loads(cache.read_text())
        if stored.get("key") == key:
            print(f"Training reference: {cache} (cached, {stored['molecules']} molecules)", flush=True)
            # The verdict depends on the threshold in force now, not the one it was built with.
            g6 = stored["gate_g6"]
            g6["threshold"] = g6_min_validity
            g6["passed"] = g6["validity"]["value"] != NA and g6["validity"]["value"] >= g6_min_validity
            return stored
        print(f"Training reference {cache} is stale (key changed); rebuilding.", flush=True)
    if key["source_file_bytes"] is None:
        raise SystemExit(f"no training split at {data_dir / 'train.smol'} to build the reference from")
    print(f"Decoding the training split from {data_dir} (gate G6 and novelty reference) ...", flush=True)
    started = wallclock.perf_counter()
    train = load_qm9_split("train", data_dir)
    reference = decode_reference((train[i] for i in range(len(train))), g6_min_validity)
    reference["key"] = key
    reference["seconds"] = wallclock.perf_counter() - started
    write_json(cache, reference, indent=None)
    print(f"Wrote {cache} ({reference['molecules']} molecules, {reference['seconds']:.0f}s)", flush=True)
    return reference


def report_g6(reference: dict[str, Any], allow_failure: bool) -> None:
    g6 = reference["gate_g6"]
    print(f"Gate G6 (real QM9 through the decoder): validity {value(g6['validity'])}, uncharged molecules "
          f"{value(g6['uncharged_validity'])}, uncharged closed-shell {value(g6['uncharged_closed_shell'])}"
          f" -> {'PASS' if g6['passed'] else 'FAIL'} (threshold {g6['threshold']})", flush=True)
    if not g6["passed"]:
        message = ("Gate G6 failed: real QM9 molecules do not decode, so generated validity would measure the "
                   "decoder, not the model. Fix the decoder, or pass --allow-g6-failure for a plumbing run.")
        if not allow_failure:
            raise SystemExit(message)
        print("WARNING: " + message, flush=True)


# --------------------------------------------
# Generated samples
# --------------------------------------------

def evaluate_variant(block: dict[str, torch.Tensor], counts: torch.Tensor, units: str,
                     reference: dict[str, Any], training_smiles: set[str]) -> tuple[dict[str, Any], list]:
    config = DecoderConfig(coordinate_units=units)
    results = decode_batch(block["types"], block.get("charges"), block.get("bonds"), block["coords"],
                           block["mask"], counts, config)
    metrics = generation_metrics(results, training_smiles, requested=int(counts.numel()),
                                 descriptor_names=DESCRIPTOR_NAMES,
                                 reference_descriptors=reference["descriptor_values"])
    return metrics, results


def evaluate_samples(samples: dict[str, Any], reference: dict[str, Any], *, variants: Optional[list[str]] = None,
                     eval_report: Optional[dict[str, Any]] = None) -> tuple[dict[str, Any], dict[str, list]]:
    """Decode and score every requested variant of one samples file."""
    units = samples.get("units")
    if units not in COORDINATE_UNITS:
        raise ValueError(f"samples file has units {units!r}; expected one of {sorted(COORDINATE_UNITS)}")
    available = list(samples["samples"])
    variants = variants or available
    missing = [v for v in variants if v not in available]
    if missing:
        raise ValueError(f"variants {missing} are not in the samples file (it has {available})")
    if eval_report is not None and eval_report.get("seed") != samples.get("seed"):
        raise ValueError(f"eval report seed {eval_report.get('seed')} != samples seed {samples.get('seed')}")
    counts = samples["counts"]
    training_smiles = set(reference["smiles"])
    generated, decoded = {}, {}
    for variant in variants:
        started = wallclock.perf_counter()
        metrics, results = evaluate_variant(samples["samples"][variant], counts, units, reference, training_smiles)
        metrics["seconds"] = wallclock.perf_counter() - started
        generated[variant], decoded[variant] = metrics, results
    g8 = {}
    for variant in variants:
        stability = dig(eval_report, "generated", variant, "phase5", "stability", "charge_aware", "atom_stability")
        g8[variant] = {"charge_aware_atom_stability": stability, "threshold": G8_MIN_CHARGE_AWARE_ATOM_STABILITY,
                       "label": None if stability is None else
                       ("headline" if stability >= G8_MIN_CHARGE_AWARE_ATOM_STABILITY else "plumbing")}
    provenance = None
    if eval_report is not None:
        provenance = {key: eval_report.get(key) for key in (
            "checkpoint", "checkpoint_global_step", "objective", "steps", "seed", "num_samples",
            "sampling_variants", "sampling_streams")}
        provenance["training_seed"] = dig(eval_report, "checkpoint_training_config", "seed")
    report = {
        "seed": samples.get("seed"),
        "num_samples": int(counts.numel()),
        "variants": variants,
        "evaluation_config": {
            "rdkit_version": rdkit_version(),
            "vocabulary_version": VOCABULARY_VERSION,
            "decoder_version": DECODER_VERSION,
            "coordinate_scale": COORD_SCALE,
            "input_coordinate_units": units,
            "canonicalization": {"canonical": True, "isomericSmiles": True, "hydrogens": "removed (RemoveHs)",
                                 "stereo_from_3d": False},
            "implicit_hydrogens": "none (SetNoImplicit on every atom; under-valent atoms become radicals)",
            "sanitization": "Chem.SanitizeMol, default flags, on a separate copy; no repair",
            "training_reference_split": "train",
            "descriptor_names": list(DESCRIPTOR_NAMES),
            "geometry_checks": {"finite_coordinates": "required",
                                "centering_tolerance_angstrom": DecoderConfig("angstrom").centering_tolerance,
                                "min_pair_distance": "recorded, not judged (open item 2)"},
            "torch_version": torch.__version__,
            "python_version": platform.python_version(),
        },
        "provenance": provenance,
        "gate_g6": reference["gate_g6"],
        "gate_g8": g8,
        "reference": {"split": "train", "molecules": reference["molecules"], **reference["metrics"]},
        "generated": generated,
    }
    return report, decoded


def write_per_sample(path: Path, decoded: dict[str, list], seed: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    constant = {"seed": seed, "vocabulary_version": VOCABULARY_VERSION, "coordinate_scale": COORD_SCALE,
                "rdkit_version": rdkit_version()}
    with path.open("w") as stream:
        for variant, results in decoded.items():
            for result in results:
                stream.write(json.dumps(jsonable({"variant": variant, **constant, **result.to_dict()})) + "\n")


def print_summary(report: dict[str, Any]) -> None:
    ref = report["reference"]["rates"]
    print(f"\nQM9 training split ({report['reference']['molecules']} molecules): validity {value(ref['validity'])}"
          f" | closed-shell {value(ref['valid_closed_shell'])} | connected {value(ref['valid_and_connected'])}")
    for variant, metrics in report["generated"].items():
        rates, failures = metrics["rates"], metrics["failures"]
        print(f"\n{variant}  ({metrics['counts']['attempted']} attempted, {metrics['seconds']:.1f}s)")
        print(f"  validity {value(rates['validity'])} | conditional {value(rates['validity_conditional'])}"
              f" | conversion {value(rates['conversion'])}")
        print(f"  valid & connected {value(rates['valid_and_connected'])} | closed-shell "
              f"{value(rates['valid_closed_shell'])} | all three {value(rates['valid_connected_closed_shell'])}")
        print(f"  uniqueness {value(rates['uniqueness'])} | novelty {value(rates['novelty'])}"
              f" | valid+unique+novel {value(rates['valid_unique_novel'])}")
        print(f"  net-neutral share {value(rates['net_neutral_share'])} | validity net-neutral "
              f"{value(rates['validity_net_neutral'])} | net-charged {value(rates['validity_net_charged'])}")
        print(f"  failures {failures['by_type']} | kekulization share {value(failures['kekulization_share'])}")
        g8 = report["gate_g8"].get(variant, {})
        if g8.get("label"):
            print(f"  G8 (proposal): charge-aware atom stability {g8['charge_aware_atom_stability']:.3f} -> "
                  f"{g8['label']} run")


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    require_rdkit()
    reference =load_or_build_reference(args.reference_cache, args.data_dir, rebuild=args.rebuild_reference,
                                        g6_min_validity=args.g6_min_validity)
    report_g6(reference, args.allow_g6_failure)
    if args.reference_only:
        return

    samples_path: Path = args.samples
    samples = torch.load(samples_path, map_location="cpu", weights_only=True)
    eval_path = args.eval_report
    if eval_path is None:
        candidate = samples_path.with_name(samples_path.name.replace("_samples.pt", "_eval.json"))
        eval_path = candidate if candidate != samples_path and candidate.exists() else None
    eval_report = json.loads(eval_path.read_text()) if eval_path is not None else None
    print(f"Decoding {samples_path} (eval report: {eval_path or 'none'}) with RDKit {rdkit_version()} ...", flush=True)

    report, decoded = evaluate_samples(samples, reference, variants=args.variants, eval_report=eval_report)
    report = {"samples_file": str(samples_path), "eval_report": str(eval_path) if eval_path else None, **report}
    output = args.output or (PROJECT_ROOT / "outputs" / "phase6"
                             / samples_path.name.replace("_samples.pt", "_molecules.json"))
    if output.name == samples_path.name:
        raise SystemExit("refusing to overwrite the samples file; pass --output")
    write_json(output, report)
    if args.per_sample is not None:
        write_per_sample(args.per_sample, decoded, samples.get("seed"))
    print_summary(report)
    print(f"\nWrote {output}" + (f" and {args.per_sample}" if args.per_sample else ""))


if __name__ == "__main__":
    torch.set_num_threads(1)  # per-molecule tensors are tiny; worker threads only add overhead
    main()
