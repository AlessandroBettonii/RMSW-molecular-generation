"""Evaluation of a joint checkpoint: Phase 4 (coordinates + atom types) or Phase 5 (+ charges + bonds).

The checkpoint's ``loss_terms`` decide which fields are sampled; the sampler
refuses any other set.  Everything below applies to both phases; a Phase 5
checkpoint additionally gets the ``md/PHASE5_PLAN.md`` §12 report:

* fixed-draw charge and bond losses overall and per time bin, against their
  context-free references (marginal and own-state posterior), plus the
  class-resolved diagnostics that decide whether the heads learned anything:
  per-class recall and precision at several ``t``, bonded-pairs-only and
  class-balanced bond cross-entropy;
* generated charge and bond distributions over the training denominators
  (charges per element; bonds over all canonical pairs and over bonded pairs
  only), per-field endpoint margins and sampler diagnostics;
* stability under three valence tables (``neutral``, unchanged from Phase 4;
  ``charge_aware``, the primary; ``permissive``, SemlaFlow's), the
  predicted-bond valence check and the bond/geometry agreement, each also on
  real QM9 so that every number has its ceiling next to it.

Two questions from the implementation plan:

1. **Does joint training destabilize either modality?**  On validation
   molecules, with the fixed validation streams, report the coordinate and
   atom losses overall and per time bin.  If ``--coordinate-checkpoint`` is
   given, the coordinate-only model is scored on the *same* ``(t, z)`` draws,
   so the coordinate comparison is paired.  The atom loss is put against two
   context-free references computed on the same Gumbel draws:

   * ``marginal`` -- ``-log pi_k`` with training-split class frequencies ``pi``
     (a denoiser that ignores its input);
   * ``own_state_posterior`` -- the exact Bayes loss of a denoiser that sees
     only that atom's own noisy simplex state and ``t`` (Eq. 9 likelihood,
     training-frequency prior).  The model sees the whole molecule, so loss
     below this line means it uses molecular context.

   Sampled geometry is compared with QM9 as in Phase 2, for the joint model
   and (if given) the coordinate-only model on identical prior noise.

3. **Are the samples chemically plausible?**  Distance-based stability in the
   EDM convention (``evaluation/stability_metrics``), reported for the samples
   and for the reference set, which calibrates the metric.  Pooled geometry
   distances can match QM9 closely while stability is near zero, so the
   report also includes per-element-pair distances and a noise-tolerance
   ladder: real reference geometries perturbed by Gaussian noise of a known
   sigma, scored with their true types.  Matching the model's atom stability
   to a rung of that ladder turns the metric into an effective coordinate
   error in angstrom.

2. **Do coordinate and count context supply diversity from a 1/K start?**
   Sample the same checkpoint with ``init="gumbel"`` and ``init="uniform"``,
   with identical atom counts and identical coordinate prior noise, and
   report the generated atom-type distribution, distinct-sample counts
   (overall and per atom count, against training molecules with the same
   count histogram), endpoint margins, and how often the two starts decode to
   the same atom types.

**Fisher-Flow checkpoints** (objective ``joint_coordinate_atom_charge_bond_fisher``,
``md/FISHER_FLOW_IMPLEMENTATION.md`` §17.4.6) get the same report with these
differences, and the Gumbel report is unchanged:

* the fixed-draw losses use ``JointMolecularFisherPath`` with the checkpoint's
  validation Fisher seeds; the coordinate validation seed is the same, so the
  per-``t`` coordinate MSE is paired draw for draw with Phase 5's;
* ``own_state_posterior`` is omitted for all three fields (§26 item 10);
  ``marginal`` stays.  ``fisher_diagnostics`` adds each term's share from
  ``t < 1/2`` and the per-field ``max |logit|`` by time bin (§23.1).  Read the
  class-resolved rows with §14.1: above ``t ~ 0.52`` recall is ~1 by
  construction;
* ``--inits`` is ``uniform_sphere`` only, and the checkpoint is sampled once
  per ``--inference-fields`` value (default ``mixture_logs`` and ``eq28``,
  §28.6) from identical counts, coordinate noise and categorical priors;
  ``generated`` is keyed by inference field and ``paired_inference_fields``
  compares the two.  ``mixture_logs`` is the primary sampler (§28.10,
  2026-12-06); ``eq28`` is reported beside it.  Both use the same step
  count and the argmax decoder.

Example::

    python scripts/evaluate_joint.py checkpoints/joint-coord-atom/best.pt \\
        --coordinate-checkpoint checkpoints/release/coordinate_baseline_B_batch32_3M_best.pt \\
        --num-samples 1000 --device cpu --output outputs/phase4/joint_eval.json
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import platform
import sys
import time as wallclock

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
for module_path in (SRC, SRC / "data", SRC / "data" / "batching"):
    sys.path.insert(0, str(module_path))

from batching.batcher import collate_molecules  # noqa: E402
from evaluation.categorical_metrics import (  # noqa: E402
    ATOM_SYMBOLS,
    BOND_SYMBOLS,
    CHARGE_SYMBOLS,
    bond_summary,
    bonded_frequencies,
    charge_summary,
    entropy,
    recall_precision,
    upper_valid_pairs,
    class_counts,
    diversity_summary,
    frequencies,
    margin_summary,
    molecule_compositions,
    total_variation,
    type_conditioned_neighbours,
)
from evaluation.point_cloud_metrics import (  # noqa: E402
    GeometryCheckConfig,
    compare_to_reference,
    point_cloud_statistics,
    strip_raw,
)
from evaluation.stability_metrics import (  # noqa: E402
    bond_geometry_agreement,
    bond_valence_consistency,
    connectivity_rate,
    pair_distance_summary,
    stability_summary,
    stability_variants,
)
from flows.atom_count_prior import EmpiricalCountPrior  # noqa: E402
from flows.categorical.fisher_rao_flow import FISHER_INITIALIZATIONS, INFERENCE_FIELDS, FisherPathConfig  # noqa: E402
from flows.categorical.gumbel_flow import INITIALIZATIONS, GumbelPathConfig  # noqa: E402
from flows.joint_path import JointCoordinateAtomPath, JointMolecularFisherPath, JointMolecularPath  # noqa: E402
from flows.coordinate_flow import CoordinatePathConfig  # noqa: E402
from flows.sampler import (  # noqa: E402
    FISHER_INIT,
    EulerSamplerConfig,
    FisherSamplerConfig,
    JointSamplerConfig,
    empty_fisher_field_diagnostics,
    merge_fisher_field_diagnostics,
    sample_coordinates,
    sample_molecules,
)
from models.molecular_generator import EGNNConfig, MolecularGenerator  # noqa: E402
from qm9_bucket_sampler import BucketBatchSampler  # noqa: E402
from qm9_data_loader import DEFAULT_QM9_DATA_DIR, load_qm9_split  # noqa: E402
from qm9_preprocessing import COORD_SCALE, dense_bond_classes, encode_atoms, encode_charges, preprocess_molecule  # noqa: E402
from training.losses import per_molecule_cross_entropy, per_molecule_mse  # noqa: E402
from training.objectives import coordinate_only_model_state  # noqa: E402
from training.trainer import load_checkpoint, read_checkpoint  # noqa: E402

FISHER_OBJECTIVE = "joint_coordinate_atom_charge_bond_fisher"
JOINT_OBJECTIVES = ("joint_coordinate_atom", "joint_coordinate_atom_charge_bond", FISHER_OBJECTIVE)
GUMBEL_DEFAULT_INITS = ["gumbel", "uniform"]
# The primary sampler (§28.10, 2026-12-06; was eq28 under §28.6) comes first.
FISHER_PRIMARY_INFERENCE_FIELD = "mixture_logs"
FISHER_DEFAULT_INFERENCE_FIELDS = [FISHER_PRIMARY_INFERENCE_FIELD, "eq28"]
COORDINATE_OBJECTIVE = "coordinate_velocity_mse"
CATEGORICAL_SEED_OFFSET = 1_000_000  # atom stream, as in Phase 4
CHARGE_SEED_OFFSET = 2_000_000
BOND_SEED_OFFSET = 3_000_000
# Time groups for the class-resolved charge/bond diagnostics.
CLASS_RESOLVED_TIME_GROUPS = ((0.0, 0.5), (0.5, 0.8), (0.8, 0.9), (0.9, 1.0001))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path, help="joint coordinate + atom-type checkpoint")
    parser.add_argument("--coordinate-checkpoint", type=Path,
                        help="optional coordinate-only checkpoint scored on the same draws and prior noise")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_QM9_DATA_DIR)
    parser.add_argument("--num-samples", type=int, default=1000)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--inits", nargs="+", choices=sorted(INITIALIZATIONS | FISHER_INITIALIZATIONS),
                        help="categorical starts: gumbel/uniform for a Gumbel checkpoint (default both), "
                             f"{FISHER_INIT} for a Fisher checkpoint (the only one)")
    parser.add_argument("--inference-fields", nargs="+", choices=sorted(INFERENCE_FIELDS),
                        help="Fisher checkpoints only: inference fields to sample, each from the same counts and "
                             f"draws (default: {' '.join(FISHER_DEFAULT_INFERENCE_FIELDS)})")
    parser.add_argument("--batch-size", type=int, default=250, help="sampling chunk size")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--validation-molecules", type=int,
                        help="cap on validation molecules (default: all, which reproduces the checkpoint's "
                             "validation metrics when --validation-batch-size matches training)")
    parser.add_argument("--validation-batch-size", type=int,
                        help="default: the checkpoint's training batch size")
    parser.add_argument("--skip-validation", action="store_true",
                        help="sample only, leaving validation_losses null (for sampler sweeps over one checkpoint)")
    parser.add_argument("--train-subset", type=int,
                        help="use only the first N training molecules -- the same molecules "
                             "train_joint_baseline.py --max-train-molecules N trains on -- for the atom-count "
                             "prior, the class frequencies and every reference set (default: the full split)")
    parser.add_argument("--validation-split", choices=("val", "train"), default="val",
                        help="split the fixed-draw losses are scored on; 'train' with --train-subset gives the "
                             "per-time loss on the molecules an overfit run memorized")
    parser.add_argument("--reference-molecules", type=int, default=5000)
    parser.add_argument("--tie-tolerance", type=float, default=1e-3)
    parser.add_argument("--time-bins", type=int, default=10)
    parser.add_argument("--connectivity-thresholds", type=float, nargs="+", default=[1.6, 1.8],
                        help="distances (Å) at which type-agnostic single-fragment rate is reported")
    parser.add_argument("--pair-distance-cutoff", type=float, default=2.0,
                        help="upper distance (Å) for the per-element-pair distance summary")
    parser.add_argument("--noise-tolerance-sigmas", type=float, nargs="*",
                        default=[0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.20],
                        help="Gaussian sigmas (Å) for the reference noise-tolerance ladder; empty to skip")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "outputs" / "phase4" / "joint_eval.json")
    parser.add_argument("--save-samples", type=Path, help="optional .pt file with generated samples (Å)")
    args = parser.parse_args()
    for name in ("num_samples", "steps", "batch_size", "reference_molecules", "time_bins"):
        if getattr(args, name) < 1:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.train_subset is not None and args.train_subset < 1:
        raise ValueError("--train-subset must be positive")
    if args.seed < 0 or not args.tie_tolerance > 0:
        raise ValueError("seed must be non-negative and tie tolerance positive")
    if not args.pair_distance_cutoff > 0 or any(value <= 0 for value in args.connectivity_thresholds):
        raise ValueError("--pair-distance-cutoff and --connectivity-thresholds must be positive")
    if any(value < 0 for value in args.noise_tolerance_sigmas):
        raise ValueError("--noise-tolerance-sigmas must be non-negative")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but unavailable: {args.device}")
    return args


def resolve_sampling_variants(args: argparse.Namespace, fisher: bool) -> list[str]:
    """Fill ``--inits`` / ``--inference-fields`` for the checkpoint's path; return the sample labels.

    A Gumbel checkpoint is sampled once per init and the labels are the init
    names (unchanged).  A Fisher checkpoint has one start, ``uniform_sphere``,
    and is sampled once per inference field, which labels its samples.
    """
    if fisher:
        inits = list(dict.fromkeys(args.inits or [FISHER_INIT]))
        if inits != [FISHER_INIT]:
            raise ValueError(f"a Fisher checkpoint has one start, --inits {FISHER_INIT}; got {inits}")
        args.inits = inits
        args.inference_fields = list(dict.fromkeys(args.inference_fields or FISHER_DEFAULT_INFERENCE_FIELDS))
        return list(args.inference_fields)
    if args.inference_fields is not None:
        raise ValueError("--inference-fields applies to Fisher checkpoints only")
    args.inits = list(dict.fromkeys(args.inits or GUMBEL_DEFAULT_INITS))
    if FISHER_INIT in args.inits:
        raise ValueError(f"--inits {FISHER_INIT} applies to Fisher checkpoints only")
    return list(args.inits)


# --------------------------------------------
# Loading
# --------------------------------------------

def _load_model(path: Path, objective: str | tuple[str, ...], device: str) -> tuple[MolecularGenerator, dict]:
    metadata = read_checkpoint(path)
    allowed = (objective,) if isinstance(objective, str) else objective
    if metadata.get("objective") not in allowed:
        raise ValueError(f"{path} has objective {metadata.get('objective')!r}, expected one of {allowed}")
    model = MolecularGenerator(EGNNConfig(**metadata["model_config"])).to(device)
    load_checkpoint(path, model=model, map_location="cpu")
    model.eval()
    return model, metadata


def _atom_classes(raw) -> torch.Tensor:
    return encode_atoms(getattr(raw, "atomic_numbers"))


def _padded(clouds: list[torch.Tensor], classes: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n = max(cloud.shape[0] for cloud in clouds)
    coords = torch.zeros((len(clouds), n, 3), dtype=torch.float64)
    types = torch.zeros((len(clouds), n), dtype=torch.long)
    mask = torch.zeros((len(clouds), n), dtype=torch.bool)
    for index, (cloud, cls) in enumerate(zip(clouds, classes)):
        coords[index, : cloud.shape[0]] = cloud
        types[index, : cloud.shape[0]] = cls
        mask[index, : cloud.shape[0]] = True
    return coords, types, mask


def _reference(split, indices: list[int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Centered source-unit (Å) coordinates, classes and mask of selected molecules."""
    clouds, classes = [], []
    for index in indices:
        coords = split[index].coords.to(torch.float64)
        clouds.append(coords - coords.mean(dim=0, keepdim=True))
        classes.append(_atom_classes(split[index]))
    return _padded(clouds, classes)


def _reference_labels(split, indices: list[int], width: int) -> tuple[torch.Tensor, torch.Tensor]:
    """True charge classes ``[M,W]`` and dense symmetric bond classes ``[M,W,W]`` (0 on padding)."""
    charges = torch.zeros((len(indices), width), dtype=torch.long)
    bonds = torch.zeros((len(indices), width, width), dtype=torch.long)
    for row, index in enumerate(indices):
        raw = split[index]
        n = int(raw.atomic_numbers.numel())
        charges[row, :n] = encode_charges(raw.charges)
        bonds[row, :n, :n] = dense_bond_classes(raw.bond_indices, raw.bond_types, n)
    return charges, bonds


def _train_charge_bond_counts(split) -> tuple[torch.Tensor, torch.Tensor]:
    """Charge-class counts over real atoms and bond-class counts over canonical pairs ``i < j``.

    ``NO_BOND`` is every pair not listed as a bond, so no dense matrix is built.
    """
    charge_counts = torch.zeros(len(CHARGE_SYMBOLS), dtype=torch.long)
    bond_counts = torch.zeros(len(BOND_SYMBOLS), dtype=torch.long)
    for index in range(len(split)):
        raw = split[index]
        n = int(raw.atomic_numbers.numel())
        charge_counts += torch.bincount(encode_charges(raw.charges), minlength=len(CHARGE_SYMBOLS))
        listed = torch.bincount(torch.as_tensor(raw.bond_types).long().flatten(), minlength=len(BOND_SYMBOLS))
        bond_counts[1:] += listed[1:len(BOND_SYMBOLS)]
        bond_counts[0] += n * (n - 1) // 2 - int(listed[1:].sum())
    return charge_counts, bond_counts


# --------------------------------------------
# 1. Validation losses on fixed draws
# --------------------------------------------

def _bin_means(times: torch.Tensor, values: dict[str, torch.Tensor], bins: int) -> list[dict]:
    """Per-time-bin means of per-molecule values; NaN marks a molecule with no entries for that term."""
    edges = torch.linspace(0, 1, bins + 1, dtype=torch.float64)
    index = torch.clamp((times * bins).long(), max=bins - 1)
    rows = []
    for b in range(bins):
        selected = index == b
        row = {"t_low": float(edges[b]), "t_high": float(edges[b + 1]), "molecules": int(selected.sum())}
        for name, value in values.items():
            chosen = value[selected]
            chosen = chosen[~torch.isnan(chosen)]
            row[name] = float(chosen.mean()) if chosen.numel() else None
        rows.append(row)
    return rows


def _nan_outside(values: torch.Tensor, has_entries: torch.Tensor) -> torch.Tensor:
    return torch.where(has_entries, values, torch.full_like(values, float("nan")))


def _class_resolved(times: torch.Tensor, predicted: torch.Tensor, labels: torch.Tensor,
                    symbols: tuple[str, ...]) -> list[dict]:
    """Per-class recall/precision of the argmax prediction, overall and per time group."""
    rows = [{"t_low": 0.0, "t_high": 1.0, "variables": int(labels.numel()),
             "classes": recall_precision(predicted, labels, torch.ones_like(labels, dtype=torch.bool), symbols)}]
    for low, high in CLASS_RESOLVED_TIME_GROUPS:
        selected = (times >= low) & (times < high)
        rows.append({"t_low": low, "t_high": min(high, 1.0), "variables": int(selected.sum()),
                     "classes": recall_precision(predicted, labels, selected, symbols)})
    return rows


def _pooled_bond_ce(nll: torch.Tensor, labels: torch.Tensor) -> dict:
    """Bond NLL pooled over pairs: all pairs, bonded pairs only, and the class-balanced (macro) mean."""
    per_class = {symbol: float(nll[labels == index].mean()) if bool((labels == index).any()) else None
                 for index, symbol in enumerate(BOND_SYMBOLS)}
    present = [value for value in per_class.values() if value is not None]
    return {
        "all_pairs": float(nll.mean()),
        "bonded_pairs_only": float(nll[labels > 0].mean()) if bool((labels > 0).any()) else None,
        "class_balanced": sum(present) / len(present) if present else None,
        "per_class": per_class,
    }


@torch.no_grad()
def validation_losses(model, coordinate_model, val_molecules, metadata, train_frequencies, args,
                      phase5_frequencies: dict | None = None) -> dict:
    training = metadata["training_config"]
    batch_size = args.validation_batch_size or int(training["batch_size"])
    sampler = BucketBatchSampler(val_molecules, batch_size, bucket_sizes=tuple(training["bucket_sizes"]),
                                 shuffle=False, drop_last=False, seed=int(training["validation_seed"]) + 1)
    loader = DataLoader(val_molecules, batch_sampler=sampler, collate_fn=collate_molecules)
    device = torch.device(args.device)
    full = "bond" in (metadata.get("loss_terms") or [])
    fisher = metadata.get("objective") == FISHER_OBJECTIVE
    coordinate_generator = torch.Generator(device=device).manual_seed(int(training["validation_seed"]))
    coordinate_config = CoordinatePathConfig(**metadata["coordinate_path_config"])
    if fisher:
        # Same coordinate validation seed as Phase 5: the coordinate draws are paired with its evaluation.
        path = JointMolecularFisherPath(coordinate_config, FisherPathConfig(**metadata["fisher_path_config"]))
        fisher_generators = {
            argument: torch.Generator(device=device).manual_seed(int(training[key]))
            for argument, key in (("fisher_generator", "validation_fisher_seed"),
                                  ("charge_fisher_generator", "validation_charge_fisher_seed"),
                                  ("bond_fisher_generator", "validation_bond_fisher_seed"))
        }
    else:
        gumbel_generator = torch.Generator(device=device).manual_seed(int(training["validation_gumbel_seed"]))
        gumbel_config = GumbelPathConfig(**metadata["gumbel_path_config"])
        if full:
            path = JointMolecularPath(coordinate_config, gumbel_config)
            categorical = path.categorical
            charge_generator = torch.Generator(device=device).manual_seed(
                int(training["validation_charge_gumbel_seed"]))
            bond_generator = torch.Generator(device=device).manual_seed(int(training["validation_bond_gumbel_seed"]))
        else:
            path = JointCoordinateAtomPath(coordinate_config, gumbel_config)
            categorical = path.atoms
    if full:
        # Clamped: a small --train-subset can lack a rare class entirely.
        log_charge_prior = torch.log(phase5_frequencies["charge"].clamp_min(1e-12).to(device=device,
                                                                                   dtype=torch.float32))
        log_bond_prior = torch.log(phase5_frequencies["bond"].clamp_min(1e-12).to(device=device,
                                                                               dtype=torch.float32))
    # Clamped for the same reason as the charge/bond priors; a no-op on the full split (every class occurs).
    log_prior = torch.log(train_frequencies.clamp_min(1e-12).to(device=device, dtype=torch.float32))

    # own_state_posterior has no molecular Fisher analogue in hand: omitted, not substituted (§26 item 10).
    own_state = not fisher
    collected: dict[str, list[torch.Tensor]] = {"time": [], "coord": [], "atom": [], "atom_marginal": [],
                                                 "atom_own_state_posterior": [], "atom_accuracy": []}
    if not own_state:
        del collected["atom_own_state_posterior"]
    if full:
        for name in ("charge", "charge_marginal", "charge_own_state_posterior", "bond", "bond_marginal",
                     "bond_own_state_posterior", "bond_bonded_only"):
            if own_state or not name.endswith("_own_state_posterior"):
                collected[name] = []
        variables: dict[str, list[torch.Tensor]] = {name: [] for name in (
            "charge_time", "charge_predicted", "charge_label",
            "bond_time", "bond_predicted", "bond_label", "bond_nll")}
    logit_maxima: dict[str, list[torch.Tensor]] = {"atom": [], "charge": [], "bond": []}
    if coordinate_model is not None:
        collected["coord_coordinate_only"] = []
    for batch in loader:
        coords = batch["coords"].to(device)
        mask = batch["atom_mask"].to(device)
        counts = batch["atom_counts"].to(device)
        pair_mask = batch["pair_mask"].to(device)
        labels = batch["atom_types"].to(device)
        if fisher:
            charges = batch["charges"].to(device)
            bonds = batch["bonds"].to(device)
            noisy = path.sample(coords, labels, charges, bonds, mask, counts, pair_mask,
                                coordinate_generator=coordinate_generator, **fisher_generators)
        elif full:
            charges = batch["charges"].to(device)
            bonds = batch["bonds"].to(device)
            noisy = path.sample(coords, labels, charges, bonds, mask, counts, pair_mask,
                                coordinate_generator=coordinate_generator, gumbel_generator=gumbel_generator,
                                charge_generator=charge_generator, bond_generator=bond_generator)
        else:
            noisy = path.sample(coords, labels, mask, counts, pair_mask,
                                coordinate_generator=coordinate_generator, gumbel_generator=gumbel_generator)
        prediction = model(noisy.state, noisy.time)
        coord, _ = per_molecule_mse(prediction.coord_velocity, noisy.coord_target, mask=mask)
        atom, _ = per_molecule_cross_entropy(prediction.atom_logits, labels, mask=mask)
        marginal, _ = per_molecule_cross_entropy(log_prior.expand(*mask.shape, -1), labels, mask=mask)
        correct = ((prediction.atom_logits.argmax(-1) == labels) & mask).sum(1).float() / counts.float()
        atom_values = [("time", noisy.time), ("coord", coord), ("atom", atom), ("atom_marginal", marginal)]
        if own_state:
            likelihood = categorical.class_log_likelihood(noisy.state.atom_features, noisy.time, mask)
            atom_posterior, _ = per_molecule_cross_entropy(likelihood + log_prior, labels, mask=mask)
            atom_values.append(("atom_own_state_posterior", atom_posterior))
        for name, value in (*atom_values, ("atom_accuracy", correct)):
            collected[name].append(value.double().cpu())
        if fisher:
            for name, logits, field_mask in (("atom", prediction.atom_logits, mask),
                                             ("charge", prediction.charge_logits, mask),
                                             ("bond", prediction.bond_logits, noisy.upper_mask)):
                magnitude = logits.abs().amax(dim=-1) * field_mask
                logit_maxima[name].append(magnitude.flatten(1).amax(dim=1).double().cpu())
        if full:
            upper = noisy.upper_mask
            bonded = upper & (bonds > 0)
            terms = {
                "charge": per_molecule_cross_entropy(prediction.charge_logits, charges, mask=mask),
                "charge_marginal": per_molecule_cross_entropy(log_charge_prior.expand(*mask.shape, -1), charges,
                                                              mask=mask),
                "bond": per_molecule_cross_entropy(prediction.bond_logits, bonds, mask=upper),
                "bond_marginal": per_molecule_cross_entropy(log_bond_prior.expand(*upper.shape, -1), bonds,
                                                            mask=upper),
                "bond_bonded_only": per_molecule_cross_entropy(prediction.bond_logits, bonds, mask=bonded),
            }
            if own_state:
                charge_likelihood = categorical.class_log_likelihood(noisy.state.charge_features, noisy.time, mask)
                bond_likelihood = categorical.class_log_likelihood(noisy.state.bond_features, noisy.time, upper)
                terms["charge_own_state_posterior"] = per_molecule_cross_entropy(
                    charge_likelihood + log_charge_prior, charges, mask=mask)
                terms["bond_own_state_posterior"] = per_molecule_cross_entropy(
                    bond_likelihood + log_bond_prior, bonds, mask=upper)
            for name, (value, has_entries) in terms.items():
                collected[name].append(_nan_outside(value, has_entries).double().cpu())
            atom_time = noisy.time[:, None].expand_as(mask)
            pair_time = noisy.time[:, None, None].expand_as(upper)
            bond_nll = -torch.log_softmax(prediction.bond_logits, dim=-1).gather(-1, bonds.unsqueeze(-1)).squeeze(-1)
            for name, value in (("charge_time", atom_time[mask]),
                                ("charge_predicted", prediction.charge_logits.argmax(-1)[mask]),
                                ("charge_label", charges[mask]),
                                ("bond_time", pair_time[upper]),
                                ("bond_predicted", prediction.bond_logits.argmax(-1)[upper]),
                                ("bond_label", bonds[upper]),
                                ("bond_nll", bond_nll[upper])):
                variables[name].append(value.cpu())
        if coordinate_model is not None:
            state = coordinate_only_model_state(coordinate_model, noisy.state.coords, mask, counts, pair_mask)
            baseline = coordinate_model(state, noisy.time).coord_velocity
            value, _ = per_molecule_mse(baseline, noisy.coord_target, mask=mask)
            collected["coord_coordinate_only"].append(value.double().cpu())

    values = {name: torch.cat(parts) for name, parts in collected.items()}
    times = values.pop("time")
    if fisher:
        streams = {"coordinate_seed": int(training["validation_seed"]),
                   "fisher_seed": int(training["validation_fisher_seed"]),
                   "charge_fisher_seed": int(training["validation_charge_fisher_seed"]),
                   "bond_fisher_seed": int(training["validation_bond_fisher_seed"])}
    else:
        streams = {"coordinate_seed": int(training["validation_seed"]),
                   "gumbel_seed": int(training["validation_gumbel_seed"])}
    result = {
        "molecules": int(times.numel()),
        "batch_size": batch_size,
        "streams": streams,
        # Per-molecule means; NaN (a molecule with no entries for the term) is skipped.
        "overall": {name: float(value[~torch.isnan(value)].mean()) for name, value in values.items()},
        "checkpoint_validation_metrics": (metadata.get("metrics") or {}).get("validation"),
        "by_time": _bin_means(times, values, args.time_bins),
    }
    if full and not fisher:
        streams["charge_gumbel_seed"] = int(training["validation_charge_gumbel_seed"])
        streams["bond_gumbel_seed"] = int(training["validation_bond_gumbel_seed"])
    if full:
        flat = {name: torch.cat(parts) for name, parts in variables.items()}
        result["class_resolved"] = {
            "note": "argmax of the model's clean-class prediction on fixed validation draws; accuracy is "
                    "uninformative for these fields, the rare classes' recall and precision are the verdict",
            "charge": _class_resolved(flat["charge_time"], flat["charge_predicted"], flat["charge_label"],
                                      CHARGE_SYMBOLS),
            "bond": _class_resolved(flat["bond_time"], flat["bond_predicted"], flat["bond_label"], BOND_SYMBOLS),
            "bond_pooled_ce": _pooled_bond_ce(flat["bond_nll"].double(), flat["bond_label"]),
            "bond_pooled_ce_late_t": _pooled_bond_ce(flat["bond_nll"][flat["bond_time"] >= 0.9].double(),
                                                     flat["bond_label"][flat["bond_time"] >= 0.9]),
        }
    if fisher:
        result["class_resolved"]["fisher_note"] = (
            "Fisher path: above t ~ 0.52 the clean class is identifiable from the variable's own state "
            "(§14.1), so recall there is ~1 by construction; only the t < 1/2 rows carry information, and "
            "they score a different prediction problem from the Gumbel rows (I14): diagnostics, not the "
            "cross-path verdict")
        result["own_state_posterior"] = "omitted for Fisher checkpoints (§26 item 10)"
        result["fisher_diagnostics"] = fisher_validation_diagnostics(
            times, values, {name: torch.cat(parts) for name, parts in logit_maxima.items()}, args.time_bins)
    return result


def fisher_validation_diagnostics(times: torch.Tensor, values: dict[str, torch.Tensor],
                                  logit_maxima: dict[str, torch.Tensor], bins: int) -> dict:
    """§23.1 on the fixed validation draws: each term's share from ``t < 1/2`` and ``max |logit|`` by time bin.

    Under the unsmoothed Fisher path the context-free floor is exactly 0 above
    ``t = 1/2`` (§14.4), so a term's share from the lower half should be about
    1.  The training loss never clamps logits; a ``max |logit|`` rising toward
    float32 overflow is the early warning (R14).
    """
    lower = times < 0.5
    share = {}
    for name in ("coord", "atom", "charge", "bond"):
        value = values[name]
        present = ~torch.isnan(value)
        total = float(value[present].sum())
        share[name] = float(value[present & lower].sum()) / total if total > 0 else None
    edges = torch.linspace(0, 1, bins + 1, dtype=torch.float64)
    index = torch.clamp((times * bins).long(), max=bins - 1)
    by_time = []
    for b in range(bins):
        selected = index == b
        row = {"t_low": float(edges[b]), "t_high": float(edges[b + 1]), "molecules": int(selected.sum())}
        for name, maxima in logit_maxima.items():
            row[f"{name}_max_abs_logit"] = float(maxima[selected].max()) if bool(selected.any()) else None
        by_time.append(row)
    return {
        "share_of_term_below_half": share,
        "max_abs_logit": {name: float(maxima.max()) for name, maxima in logit_maxima.items()},
        "max_abs_logit_by_time": by_time,
    }


# --------------------------------------------
# 2. Sampling
# --------------------------------------------

def _chunks(counts: torch.Tensor, batch_size: int):
    order = torch.argsort(counts, stable=True)
    for chunk_index, start in enumerate(range(0, counts.numel(), batch_size)):
        yield chunk_index, order[start:start + batch_size]


def _merge_field_diagnostics(total: dict, part: dict) -> None:
    total["projection_activations"] += part["projection_activations"]
    for key in ("max_projection_shift", "max_tangency_error", "max_sum_error"):
        total[key] = max(total[key], part[key])
    total["min_entry"] = min(total["min_entry"], part["min_entry"])


def generate(model, counts: torch.Tensor, config: JointSamplerConfig | FisherSamplerConfig, args,
             trained_terms: list[str] | None = None) -> dict:
    """Chunk ``k`` uses coordinate seed ``seed + k`` and atom seed ``seed + 1e6 + k``.

    With charges and bonds enabled, their starts use ``seed + 2e6 + k`` and
    ``seed + 3e6 + k``, so the coordinate and atom draws are the same as a
    Phase 4 evaluation at the same ``--seed``.  A Fisher config uses the same
    seeds for its sphere priors, so it samples from Phase 5's coordinate
    prior noise and atom counts.
    """
    fisher = isinstance(config, FisherSamplerConfig)
    device = torch.device(args.device)
    fields = config.categorical_fields
    n = int(counts.max())
    coords = torch.zeros((counts.numel(), n, 3), dtype=torch.float64)
    types = torch.zeros((counts.numel(), n), dtype=torch.long)
    margin = torch.zeros((counts.numel(), n), dtype=torch.float64)
    charges = torch.zeros((counts.numel(), n), dtype=torch.long) if "charge" in fields else None
    charge_margin = torch.zeros((counts.numel(), n), dtype=torch.float64) if "charge" in fields else None
    bonds = torch.zeros((counts.numel(), n, n), dtype=torch.long) if "bond" in fields else None
    bond_margin = torch.zeros((counts.numel(), n, n), dtype=torch.float64) if "bond" in fields else None
    empty = {"projection_activations": 0, "max_projection_shift": 0.0, "max_tangency_error": 0.0,
             "min_entry": 0.0, "max_sum_error": 0.0}
    diagnostics = dict(empty)
    per_field = {name: empty_fisher_field_diagnostics() if fisher else dict(empty) for name in fields}
    max_bond_asymmetry = 0.0 if "bond" in fields else None
    started = wallclock.perf_counter()
    for chunk_index, chunk in _chunks(counts, args.batch_size):
        out = sample_molecules(
            model, counts[chunk], config=config, device=device,
            coordinate_generator=torch.Generator(device=device).manual_seed(args.seed + chunk_index),
            categorical_generator=torch.Generator(device=device).manual_seed(
                args.seed + CATEGORICAL_SEED_OFFSET + chunk_index),
            charge_generator=torch.Generator(device=device).manual_seed(args.seed + CHARGE_SEED_OFFSET + chunk_index),
            bond_generator=torch.Generator(device=device).manual_seed(args.seed + BOND_SEED_OFFSET + chunk_index),
            trained_terms=trained_terms,
        )
        width = out.coords.shape[1]
        coords[chunk, :width] = out.coords.double().cpu() * COORD_SCALE
        types[chunk, :width] = out.atom_types.cpu()
        margin[chunk, :width] = out.atom_margin.double().cpu()
        _merge_field_diagnostics(diagnostics, {key: getattr(out, key) for key in empty})
        for name, part in out.per_field.items():
            if fisher:
                merge_fisher_field_diagnostics(per_field[name], part)
            else:
                _merge_field_diagnostics(per_field[name], part)
        if charges is not None:
            charges[chunk, :width] = out.charges.cpu()
            charge_margin[chunk, :width] = out.charge_margin.double().cpu()
        if bonds is not None:
            # Index rows first, then the leading block, so the [width, width] slice lands in place.
            block_bonds, block_margin = bonds[chunk], bond_margin[chunk]
            block_bonds[:, :width, :width] = out.bonds.cpu()
            block_margin[:, :width, :width] = out.bond_margin.double().cpu()
            bonds[chunk], bond_margin[chunk] = block_bonds, block_margin
            max_bond_asymmetry = max(max_bond_asymmetry, out.max_bond_asymmetry)
    mask = torch.arange(n)[None, :] < counts[:, None]
    diagnostics["per_field"] = per_field
    diagnostics["max_bond_asymmetry"] = max_bond_asymmetry
    if fisher:
        diagnostics.update(path="fisher", init=config.init, inference_field=config.inference_field,
                           note="flat keys are the atom field's sphere analogues: orthant repairs, relative "
                                "tangency, sphere min entry before repair, |sum p - 1|")
    return {"coords": coords, "types": types, "margin": margin, "mask": mask, "charges": charges,
            "charge_margin": charge_margin, "bonds": bonds, "bond_margin": bond_margin,
            "seconds": wallclock.perf_counter() - started, "diagnostics": diagnostics}


def generate_coordinate_only(model, counts: torch.Tensor, sigma: float, max_atoms: int, args) -> dict:
    device = torch.device(args.device)
    config = EulerSamplerConfig(steps=args.steps, sigma_coord=sigma, max_atoms=max_atoms)
    coords = torch.zeros((counts.numel(), int(counts.max()), 3), dtype=torch.float64)
    for chunk_index, chunk in _chunks(counts, args.batch_size):
        out = sample_coordinates(model, counts[chunk], config=config, device=device,
                                 generator=torch.Generator(device=device).manual_seed(args.seed + chunk_index))
        coords[chunk, : out.coords.shape[1]] = out.coords.double().cpu() * COORD_SCALE
    return {"coords": coords, "mask": torch.arange(coords.shape[1])[None, :] < counts[:, None]}


def chemistry_report(coords: torch.Tensor, types: torch.Tensor, mask: torch.Tensor, args) -> dict:
    """Stability (``neutral`` table), type-agnostic connectivity and per-element-pair distances."""
    report = stability_summary(coords, types, mask)
    report["geometric_connectivity"] = {
        f"{threshold:g}": connectivity_rate(coords, mask, threshold)
        for threshold in args.connectivity_thresholds
    }
    report["pair_distances"] = pair_distance_summary(coords, types, mask, cutoff=args.pair_distance_cutoff)
    return report


def noise_tolerance_ladder(coords: torch.Tensor, types: torch.Tensor, mask: torch.Tensor, args) -> list[dict]:
    """Stability of the reference geometries under added Gaussian coordinate noise.

    The atom types stay correct and no bond information is used, so this
    isolates how accurate coordinates must be for the metric to pass.  Reading
    the model's atom stability off this ladder gives an effective coordinate
    error in angstrom.
    """
    generator = torch.Generator().manual_seed(args.seed)
    rows = []
    for sigma in [0.0] + [float(value) for value in args.noise_tolerance_sigmas]:
        noise = torch.randn(coords.shape, generator=generator, dtype=coords.dtype) * sigma
        summary = stability_summary(coords + noise * mask.unsqueeze(-1), types, mask)
        rows.append({"sigma_angstrom": sigma,
                     "atom_stability": summary["atom_stability"],
                     "molecule_stability": summary["molecule_stability"],
                     "connected_rate": summary["connected_rate"]})
    return rows


def phase5_chemistry(coords: torch.Tensor, types: torch.Tensor, mask: torch.Tensor, charges: torch.Tensor,
                     bonds: torch.Tensor) -> dict:
    """Three stability tables, predicted-bond valence check and bond/geometry agreement (§12.2-§12.3)."""
    return {
        "stability": {name: {key: value for key, value in summary.items() if key != "per_type"}
                      | {"per_type_stable": {symbol: entry.get("stable_fraction")
                                             for symbol, entry in summary["per_type"].items()}}
                      for name, summary in stability_variants(coords, types, mask, charges).items()},
        # `neutral` first: it is the primary table (PHASE5_PLAN.md §14 item 9, decided 2026-11-26).
        "bond_valence_consistency": {name: bond_valence_consistency(bonds, types, charges, mask, valences=name)
                                     for name in ("neutral", "charge_aware", "permissive")},
        "bond_geometry_agreement": bond_geometry_agreement(bonds, coords, types, mask),
    }


def matched_count_reference(train_counts: torch.Tensor, counts: torch.Tensor, generator) -> list[int]:
    """Training indices with the same atom-count histogram as ``counts``."""
    indices: list[int] = []
    for count, n in sorted(Counter(counts.tolist()).items()):
        pool = torch.nonzero(train_counts == count).flatten()
        pick = pool[torch.randperm(pool.numel(), generator=generator)[:n]] if pool.numel() >= n else \
            pool[torch.randint(pool.numel(), (n,), generator=generator)]
        indices.extend(pick.tolist())
    return indices


# --------------------------------------------
# Report
# --------------------------------------------

def _fmt(value, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    geometry = GeometryCheckConfig()

    model, metadata = _load_model(args.checkpoint, JOINT_OBJECTIVES, args.device)
    model_config = model.config
    fisher = metadata.get("objective") == FISHER_OBJECTIVE
    variants = resolve_sampling_variants(args, fisher)
    loss_terms = list(metadata.get("loss_terms") or ["coord", "atom"])
    full = "bond" in loss_terms
    fields = ("atom", "charge", "bond") if full else ("atom",)
    print(f"Objective {metadata['objective']}: sampling categorical fields {list(fields)}", flush=True)
    print(f"Joint checkpoint: {model_config.num_layers} layers, hidden {model_config.hidden_dim}, "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters, "
          f"step {metadata.get('global_step')}", flush=True)
    path_config_key = "fisher_path_config" if fisher else "gumbel_path_config"
    if fisher:
        fisher_config = FisherPathConfig(**metadata["fisher_path_config"])
    else:
        gumbel = GumbelPathConfig(**metadata["gumbel_path_config"])
    sigma = float(metadata["coordinate_path_config"]["sigma_coord"])
    coordinate_model, coordinate_metadata = None, None
    if args.coordinate_checkpoint is not None:
        coordinate_model, coordinate_metadata = _load_model(args.coordinate_checkpoint, COORDINATE_OBJECTIVE,
                                                            args.device)
        if float(coordinate_metadata["coordinate_path_config"]["sigma_coord"]) != sigma:
            raise ValueError("coordinate-only checkpoint uses a different sigma_coord")
        # A capacity or budget mismatch does not invalidate the run, but it does
        # mean "coord_coordinate_only" is no longer a matched comparison, so say so
        # rather than let the number be read as one.
        coordinate_model_config = coordinate_metadata.get("model_config") or {}
        capacity = {key: getattr(model_config, key) for key in ("num_layers", "hidden_dim")}
        other = {key: coordinate_model_config.get(key) for key in ("num_layers", "hidden_dim")}
        if coordinate_model_config and other != capacity:
            print(f"WARNING: capacity mismatch -- joint {capacity} vs coordinate-only {other}. "
                  "The coordinate comparison is NOT matched; train a coordinate-only baseline at "
                  "this capacity for a paired number.", flush=True)
        joint_steps, other_steps = metadata.get("global_step"), coordinate_metadata.get("global_step")
        if joint_steps != other_steps:
            print(f"WARNING: budget mismatch -- joint at step {joint_steps} vs coordinate-only at "
                  f"{other_steps}. The coordinate comparison is NOT budget-matched.", flush=True)

    print("Loading QM9 train/val splits ...", flush=True)
    train = load_qm9_split("train", args.data_dir)
    if args.train_subset is not None:
        # Same selection as train_joint_baseline.py's --max-train-molecules: the
        # first N in file order.  QM9's file order is roughly by size, so this is
        # a small-molecule subset, and sampling sizes from the full split would
        # ask an overfit model for molecules it never saw.
        train = [train[i] for i in range(min(len(train), args.train_subset))]
        print(f"Training reference restricted to the first {len(train)} molecules (--train-subset).", flush=True)
    val = load_qm9_split("val", args.data_dir)
    train_classes = [_atom_classes(train[i]) for i in range(len(train))]
    train_counts = torch.tensor([c.numel() for c in train_classes])
    train_type_counts = torch.bincount(torch.cat(train_classes), minlength=len(ATOM_SYMBOLS))
    train_frequencies = frequencies(train_type_counts)
    # Charge and bond class frequencies over the (possibly subset) training split.
    # Computed for every checkpoint: they are cheap and calibrate the Phase 5 tables.
    train_charge_counts, train_bond_counts = _train_charge_bond_counts(train)
    phase5_frequencies = {"charge": frequencies(train_charge_counts), "bond": frequencies(train_bond_counts)}
    prior = EmpiricalCountPrior.from_counts(train_counts.tolist(), source="train")
    if prior.max_count > model_config.max_atoms:
        raise ValueError(f"training counts reach {prior.max_count} > model max_atoms {model_config.max_atoms}")

    # ---- 1. validation losses ----
    validation = None
    if args.skip_validation:
        print("Skipping validation losses (--skip-validation).", flush=True)
    else:
        source = val if args.validation_split == "val" else train
        val_count = len(source) if args.validation_molecules is None else min(len(source), args.validation_molecules)
        print(f"Scoring {val_count} {args.validation_split} molecules on fixed draws ...", flush=True)
        val_molecules = [preprocess_molecule(source[i], training=False) for i in range(val_count)]
        validation = validation_losses(model, coordinate_model, val_molecules, metadata, train_frequencies, args,
                                       phase5_frequencies)

    # ---- reference sets ----
    rng = torch.Generator().manual_seed(args.seed)
    counts = prior.sample(args.num_samples, generator=rng)
    ref_indices = torch.randperm(len(train), generator=rng)[: args.reference_molecules].tolist()
    ref_coords, ref_types, ref_mask = _reference(train, ref_indices)
    reference_geometry = point_cloud_statistics(ref_coords, ref_mask, geometry)
    reference_neighbours = type_conditioned_neighbours(ref_coords, ref_types, ref_mask)
    print(f"Scoring chemistry of {len(ref_indices)} reference molecules ...", flush=True)
    reference_chemistry = chemistry_report(ref_coords, ref_types, ref_mask, args)
    noise_ladder = noise_tolerance_ladder(ref_coords, ref_types, ref_mask, args)
    # True charges and bonds of the same reference molecules: the ceiling of every Phase 5 number.
    ref_charges, ref_bonds = _reference_labels(train, ref_indices, ref_coords.shape[1])
    reference_phase5 = phase5_chemistry(ref_coords, ref_types, ref_mask, ref_charges, ref_bonds)
    reference_phase5["charges"] = charge_summary(ref_types, ref_charges, ref_mask, phase5_frequencies["charge"])
    reference_phase5["bonds"] = bond_summary(ref_bonds, ref_mask, phase5_frequencies["bond"])
    matched = matched_count_reference(train_counts, counts, rng)
    _, matched_types, matched_mask = _reference(train, matched)
    reference_diversity = diversity_summary(matched_types, matched_mask)

    # ---- 2. sampling from both starts (Fisher: each inference field) on identical counts and noise ----
    samples: dict[str, dict] = {}
    for variant in variants:
        if fisher:
            config = FisherSamplerConfig.build(fisher_config, steps=args.steps, inference_field=variant,
                                               sigma_coord=sigma, max_atoms=model_config.max_atoms,
                                               categorical_fields=fields)
            label = f"init={FISHER_INIT}, inference_field={variant}"
        else:
            config = JointSamplerConfig.build(gumbel, steps=args.steps, init=variant, sigma_coord=sigma,
                                              max_atoms=model_config.max_atoms, categorical_fields=fields)
            label = f"init={variant}"
        print(f"Sampling {args.num_samples} molecules, {label}, {args.steps} steps ...", flush=True)
        samples[variant] = generate(model, counts, config, args, trained_terms=loss_terms)
    coordinate_only = None
    if coordinate_model is not None:
        print("Sampling the coordinate-only model on the same counts and prior noise ...", flush=True)
        coordinate_only = generate_coordinate_only(coordinate_model, counts, sigma, model_config.max_atoms, args)

    results: dict[str, dict] = {}
    for init, out in samples.items():
        type_counts = class_counts(out["types"], out["mask"])
        stats = point_cloud_statistics(out["coords"], out["mask"], geometry)
        results[init] = {
            "seconds": out["seconds"],
            "sampler_diagnostics": out["diagnostics"],
            "atom_type_counts": dict(zip(ATOM_SYMBOLS, type_counts.tolist())),
            "atom_type_frequencies": dict(zip(ATOM_SYMBOLS, frequencies(type_counts).tolist())),
            "atom_type_tv_to_train": total_variation(frequencies(type_counts), train_frequencies),
            "diversity": diversity_summary(out["types"], out["mask"]),
            "endpoint_margin": margin_summary(out["margin"], out["mask"], args.tie_tolerance),
            "type_conditioned_neighbours": type_conditioned_neighbours(out["coords"], out["types"], out["mask"]),
            "geometry": strip_raw(stats),
            "geometry_vs_reference": compare_to_reference(stats, reference_geometry),
            "chemistry": chemistry_report(out["coords"], out["types"], out["mask"], args),
        }
        if fisher:
            results[init]["init"] = FISHER_INIT
            results[init]["inference_field"] = init
        if out["charges"] is not None and out["bonds"] is not None:
            results[init]["phase5"] = phase5_chemistry(out["coords"], out["types"], out["mask"], out["charges"],
                                                       out["bonds"])
            results[init]["phase5"]["charges"] = charge_summary(out["types"], out["charges"], out["mask"],
                                                                phase5_frequencies["charge"])
            results[init]["phase5"]["bonds"] = bond_summary(out["bonds"], out["mask"], phase5_frequencies["bond"])
            results[init]["phase5"]["charge_margin"] = margin_summary(out["charge_margin"], out["mask"],
                                                                      args.tie_tolerance)
            results[init]["phase5"]["bond_margin"] = margin_summary(out["bond_margin"], upper_valid_pairs(out["mask"]),
                                                                    args.tie_tolerance)
    paired = None
    if len(samples) == 2:
        a, b = (samples[variant] for variant in variants)
        mask = a["mask"]
        same_atoms = ((a["types"] == b["types"]) & mask).sum().item() / mask.sum().item()
        same_sequences = ((a["types"] == b["types"]) | ~mask).all(dim=1).double().mean().item()
        same_compositions = sum(x == y for x, y in zip(molecule_compositions(a["types"], mask),
                                                       molecule_compositions(b["types"], mask))) / mask.shape[0]
        paired = {"inference_fields" if fisher else "inits": variants, "identical_atom_fraction": same_atoms,
                  "identical_sequence_fraction": same_sequences,
                  "identical_composition_fraction": same_compositions}
        if fisher:
            for name in ("charges", "bonds"):
                left, right = a[name], b[name]
                valid = mask if name == "charges" else upper_valid_pairs(mask)
                paired[f"identical_{name[:-1]}_fraction"] = ((left == right) & valid).sum().item() / max(
                    1, valid.sum().item())
    coordinate_only_report = None
    if coordinate_only is not None:
        stats = point_cloud_statistics(coordinate_only["coords"], coordinate_only["mask"], geometry)
        # No atom types, so only the type-agnostic connectivity applies here.
        coordinate_only_report = {
            "geometry": strip_raw(stats),
            "geometry_vs_reference": compare_to_reference(stats, reference_geometry),
            "geometric_connectivity": {
                f"{threshold:g}": connectivity_rate(coordinate_only["coords"], coordinate_only["mask"], threshold)
                for threshold in args.connectivity_thresholds
            },
        }

    report = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_global_step": metadata.get("global_step"),
        "checkpoint_best_validation_loss": metadata.get("best_validation_loss"),
        "checkpoint_training_config": metadata.get("training_config"),
        "checkpoint_run_metadata": metadata.get("run_metadata"),
        # Recorded so a results file states the capacity it was produced at:
        # num_layers and hidden_dim are swept, so the JSON must be self-describing.
        "checkpoint_model_config": metadata.get("model_config"),
        "checkpoint_model_parameter_count": sum(p.numel() for p in model.parameters()),
        path_config_key: metadata[path_config_key],
        "objective": metadata.get("objective"),
        "loss_terms": loss_terms,
        "categorical_fields": list(fields),
        "loss_weights": metadata.get("loss_weights"),
        "coordinate_checkpoint": str(args.coordinate_checkpoint) if args.coordinate_checkpoint else None,
        "coordinate_checkpoint_global_step": coordinate_metadata.get("global_step") if coordinate_metadata else None,
        "units": "angstrom (normalized coordinates x COORD_SCALE)",
        "coordinate_scale": COORD_SCALE,
        "sigma_coord": sigma,
        "seed": args.seed,
        "sampling_streams": {"coordinate": "seed + chunk", "categorical": f"seed + {CATEGORICAL_SEED_OFFSET} + chunk",
                             "charge": f"seed + {CHARGE_SEED_OFFSET} + chunk",
                             "bond": f"seed + {BOND_SEED_OFFSET} + chunk",
                             "atom_counts": "seed (training-split empirical prior)"},
        "steps": args.steps,
        "num_samples": args.num_samples,
        "device": args.device,
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "count_prior": prior.to_dict(),
        # null = full training split; N = the first N molecules, as trained on with --max-train-molecules N.
        "train_subset": args.train_subset,
        "train_atom_type_frequencies": dict(zip(ATOM_SYMBOLS, train_frequencies.tolist())),
        "train_charge_frequencies": dict(zip(CHARGE_SYMBOLS, phase5_frequencies["charge"].tolist())),
        "train_bond_frequencies_all_pairs": dict(zip(BOND_SYMBOLS, phase5_frequencies["bond"].tolist())),
        "train_bond_frequencies_bonded_only": dict(zip(BOND_SYMBOLS[1:],
                                                       bonded_frequencies(train_bond_counts).tolist())),
        "context_free_ce": {"atom": entropy(train_frequencies), "charge": entropy(phase5_frequencies["charge"]),
                            "bond": entropy(phase5_frequencies["bond"])},
        "validation_split": None if validation is None else args.validation_split,
        "validation_losses": validation,
        "reference": {
            "split": "train" if args.train_subset is None else f"train[:{len(train)}]",
            "geometry_molecules": len(ref_indices),
            "geometry": strip_raw(reference_geometry),
            "type_conditioned_neighbours": reference_neighbours,
            "matched_count_diversity": reference_diversity,
            "chemistry": reference_chemistry,
            "noise_tolerance": noise_ladder,
            "phase5": reference_phase5,
        },
        "generated": results,
        ("paired_inference_fields" if fisher else "paired_inits"): paired,
        "coordinate_only_samples": coordinate_only_report,
    }
    if fisher:
        report["sampling_variants"] = {
            "init": FISHER_INIT, "inference_fields": variants,
            "primary": FISHER_PRIMARY_INFERENCE_FIELD if FISHER_PRIMARY_INFERENCE_FIELD in variants else None,
            "decoder": "argmax",
            "note": "one checkpoint sampled under each inference field from identical counts, coordinate "
                    f"noise and categorical priors at {args.steps} steps; {FISHER_PRIMARY_INFERENCE_FIELD} is the "
                    "primary sampler (§28.10, chosen 2026-12-06 after run 1's eq28/mixture_logs comparison); "
                    "the pre-registered §22.5.1 verdict was recorded on eq28 and is not re-judged",
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    if args.save_samples is not None:
        args.save_samples.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"counts": counts, "units": "angstrom", "seed": args.seed,
                    "samples": {init: {k: out[k] for k in ("coords", "types", "margin", "mask", "charges", "bonds",
                                                           "charge_margin", "bond_margin")}
                                for init, out in samples.items()},
                    "coordinate_only": coordinate_only}, args.save_samples)

    # ---- console summary ----
    if validation is not None:
        overall = validation["overall"]
        print(f"\nFixed-draw losses on the {args.validation_split} split "
              f"({validation['molecules']} molecules)")
        print(f"  coord MSE: joint {overall['coord']:.4f}"
              + (f" | coordinate-only {overall['coord_coordinate_only']:.4f}"
                 if "coord_coordinate_only" in overall else ""))
        own = lambda name: (f" | own-state posterior {overall[name]:.4f}" if name in overall else "")  # noqa: E731
        print(f"  atom CE:   joint {overall['atom']:.4f}{own('atom_own_state_posterior')}"
              f" | marginal {overall['atom_marginal']:.4f} | accuracy {overall['atom_accuracy']:.4f}")
        print("  by t:   " + " ".join(f"[{row['t_low']:.1f}) c={_fmt(row['coord'], 2)} a={_fmt(row['atom'], 2)}"
                                      for row in validation["by_time"]))
        if "charge" in overall:
            print(f"  charge CE: {overall['charge']:.4f}{own('charge_own_state_posterior')}"
                  f" | marginal {overall['charge_marginal']:.4f}")
            print(f"  bond CE:   {overall['bond']:.4f}{own('bond_own_state_posterior')}"
                  f" | marginal {overall['bond_marginal']:.4f} | bonded pairs only {overall['bond_bonded_only']:.4f}")
            resolved = validation["class_resolved"]
            for name in ("charge", "bond"):
                # The latest time group; under Fisher the earliest, since t >= 1/2 is ~1 by construction.
                for row in resolved[name][1:2] if fisher else resolved[name][-1:]:
                    print(f"  {name} recall/precision at t in [{row['t_low']:.1f}, {row['t_high']:.1f}]: "
                          + " ".join(f"{symbol}={_fmt(entry['recall'], 2)}/{_fmt(entry['precision'], 2)}"
                                     for symbol, entry in row["classes"].items()))
        if fisher:
            extra = validation["fisher_diagnostics"]
            print("  share of each term from t < 1/2: " + " ".join(
                f"{name}={_fmt(value)}" for name, value in extra["share_of_term_below_half"].items())
                  + " | max |logit| " + " ".join(f"{name}={value:.1f}" for name, value in extra["max_abs_logit"].items()))
    print(f"\nTrain atom-type frequencies: "
          + " ".join(f"{s}={p:.3f}" for s, p in zip(ATOM_SYMBOLS, train_frequencies.tolist())))
    print(f"\nReference chemistry ({reference_chemistry['molecules']} train molecules, metric calibration):"
          f" atom {reference_chemistry['atom_stability']:.3f} | molecule "
          f"{reference_chemistry['molecule_stability']:.3f} | connected {reference_chemistry['connected_rate']:.3f}")
    print("  with true charges: " + " | ".join(
        f"{name} {entry['atom_stability']:.3f}/{entry['molecule_stability']:.3f}"
        for name, entry in reference_phase5["stability"].items())
          + " | true-bond valence (neutral) "
          f"{reference_phase5['bond_valence_consistency']['neutral']['molecule_valence_ok']:.3f}")
    if len(noise_ladder) > 1:
        print("Noise tolerance of the reference geometries (true types, no bond information):")
        print("  " + " ".join(f"σ={row['sigma_angstrom']:.2f}:{row['atom_stability']:.3f}/"
                              f"{row['molecule_stability']:.3f}" for row in noise_ladder))
        print("  (σ Å : atom stability / molecule stability — read the model's atom stability off this ladder)")
    print(f"Matched-count training reference: {reference_diversity['distinct_compositions']} distinct compositions"
          f" of {reference_diversity['samples']} (excess over counts "
          f"{reference_diversity['excess_distinct_compositions']}), within-count modal share "
          f"{reference_diversity['within_count_modal_share']:.3f}")
    for init, value in results.items():
        diversity, margin = value["diversity"], value["endpoint_margin"]
        freqs = " ".join(f"{s}={p:.3f}" for s, p in value["atom_type_frequencies"].items())
        h = value["type_conditioned_neighbours"]["H"]
        heading = f"inference_field={init} (init={FISHER_INIT})" if fisher else f"init={init}"
        print(f"\n{heading}: {freqs} | TV {value['atom_type_tv_to_train']:.3f}")
        print(f"  distinct compositions {diversity['distinct_compositions']}/{diversity['samples']}"
              f" (excess over counts {diversity['excess_distinct_compositions']})"
              f" | distinct sequences {diversity['distinct_sequences']}"
              f" | within-count modal share {diversity['within_count_modal_share']:.3f}")
        repair = "orthant repairs" if fisher else "SIMPLEXPROJ"
        print(f"  margin mean {margin['mean']:.3f} min {margin['min']:.2e} near-ties {margin['near_ties']}"
              f" | {repair} {value['sampler_diagnostics']['projection_activations']}"
              f" | max tangency {value['sampler_diagnostics']['max_tangency_error']:.1e}")
        if fisher:
            for name, entry in value["sampler_diagnostics"]["per_field"].items():
                print(f"  {name:6s} infeasible-state {entry['infeasible_state_rate']:.4f} | feasibility violations "
                      f"{entry['feasibility_violation_rate']:.4f} | decode agreement {entry['decode_agreement']:.4f}"
                      f" | max |logit| {entry['max_abs_logit']:.1f} | max norm error {entry['max_norm_error']:.1e}")
        if h.get("atoms"):
            print(f"  H nearest neighbour: median {h['nn_distance_median']:.3f} Å, "
                  f"H-H {h['nn_type_fraction']['H']:.3f} (train H-H "
                  f"{reference_neighbours['H']['nn_type_fraction']['H']:.3f})")
        checks = value["geometry"]["checks"]
        vs = value["geometry_vs_reference"]
        print(f"  geometry pass {checks['all_pass_rate']:.3f} | W1 pair {vs['pair_distance']['wasserstein_1']:.3f}"
              f" | TV NN {vs['nearest_neighbour_distance']['total_variation']:.3f} | {value['seconds']:.0f}s")
        chemistry = value["chemistry"]
        print(f"  stability: atom {chemistry['atom_stability']:.3f} | molecule {chemistry['molecule_stability']:.4f}"
              f" | connected {chemistry['connected_rate']:.3f}"
              f" | H parity {chemistry['hydrogen_parity_rate']:.3f}"
              f" | over/under-valent {chemistry['over_valent_atom_fraction']:.3f}/"
              f"{chemistry['under_valent_atom_fraction']:.3f}")
        print("  single fragment at: "
              + " ".join(f"{t}Å={r:.3f}" for t, r in chemistry["geometric_connectivity"].items()))
        phase5 = value.get("phase5")
        if phase5 is not None:
            stability, bonds_out, charges_out = phase5["stability"], phase5["bonds"], phase5["charges"]
            print("  stability variants (atom/molecule): " + " | ".join(
                f"{name} {entry['atom_stability']:.3f}/{entry['molecule_stability']:.4f}"
                for name, entry in stability.items()))
            consistency = phase5["bond_valence_consistency"]["neutral"]
            agreement = phase5["bond_geometry_agreement"]
            print(f"  predicted-bond valence ok: atom {consistency['atom_valence_ok']:.3f} | molecule "
                  f"{consistency['molecule_valence_ok']:.3f} | bond graph connected {consistency['connected_rate']:.3f}"
                  f" | vs geometry: precision {agreement['edge_precision']:.3f} recall {agreement['edge_recall']:.3f}")
            print("  bonds (all pairs): " + " ".join(f"{k}={v:.4f}" for k, v in bonds_out["frequencies_all_pairs"].items())
                  + f" | {bonds_out['bonded_pairs_per_molecule']:.1f} bonds/mol | no bonds at all "
                  f"{bonds_out['molecules_with_no_bond_at_all']:.3f}")
            print("  charges: " + " ".join(f"{k}={v:.4f}" for k, v in charges_out["frequencies"].items())
                  + f" | by element {charges_out['by_element']} | net-neutral {charges_out['net_charge_zero_rate']:.3f}")
            print(f"  margins: charge near-ties {phase5['charge_margin'].get('near_ties')} | bond near-ties "
                  f"{phase5['bond_margin'].get('near_ties')} | max bond asymmetry "
                  f"{value['sampler_diagnostics']['max_bond_asymmetry']}")
        print("  pair distances (median [q25-q75] Å, reference in brackets):")
        for pair, stats_pair in list(chemistry["pair_distances"].items())[:6]:
            ref_pair = reference_chemistry["pair_distances"].get(pair)
            reference_text = (f"  ref {ref_pair['median']:.3f} [{ref_pair['q25']:.3f}-{ref_pair['q75']:.3f}]"
                              if ref_pair else "  ref n/a")
            print(f"    {pair:>5s} {stats_pair['median']:.3f} "
                  f"[{stats_pair['q25']:.3f}-{stats_pair['q75']:.3f}]"
                  f" x{stats_pair['per_molecule']:.2f}/mol{reference_text}")
    if coordinate_only_report is not None:
        checks = coordinate_only_report["geometry"]["checks"]
        vs = coordinate_only_report["geometry_vs_reference"]
        print(f"\ncoordinate-only: geometry pass {checks['all_pass_rate']:.3f}"
              f" | W1 pair {vs['pair_distance']['wasserstein_1']:.3f}"
              f" | TV NN {vs['nearest_neighbour_distance']['total_variation']:.3f}")
        print("  single fragment at: "
              + " ".join(f"{t}Å={r:.3f}" for t, r in coordinate_only_report["geometric_connectivity"].items()))
    if paired is not None:
        print(f"\nPaired {variants[0]} vs {variants[1]}: identical atoms "
              f"{paired['identical_atom_fraction']:.3f}, sequences {paired['identical_sequence_fraction']:.3f}, "
              f"compositions {paired['identical_composition_fraction']:.3f}")
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
