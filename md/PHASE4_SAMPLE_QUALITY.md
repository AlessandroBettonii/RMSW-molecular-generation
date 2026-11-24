# Phase 4 sample quality: are the generated molecules chemically plausible?

**Status:** measured. The `coord_atom_B32_3M` samples are **not chemically valid**: EDM
molecule stability is 0.000, against 0.952 for QM9 itself. The cause is diagnosed as
coordinate **precision**, not the absent bond and charge heads, and not a defect in the
architecture or the flow-matching implementation.
**Date:** 2026-11-24
**Inputs:** `outputs/phase4/coord_atom_B32_3M_eval.json` and `..._samples.pt`, from
`jobs/joint_eval.slurm` on `checkpoints/joint/coord_atom_B32_3M/best.pt` (93,713 steps)
against `checkpoints/release/coordinate_baseline_B_batch32_3M_best.pt`; 2,000 samples,
100 Euler steps, both `init` values.
**Companion:** [`PHASE4_JOINT_EVALUATION.md`](PHASE4_JOINT_EVALUATION.md) holds the
training and diversity record. That document scopes itself to coordinates and atom
types and makes no validity claim; this one makes the validity measurement and is where
the Phase 6 reconstruction work should start.

## 1. Why a new metric was needed

The evaluation JSON looked healthy on every axis it measured:

| Measure | Value | Reference |
| --- | --- | --- |
| Pair-distance Wasserstein-1 to QM9 | 0.026 Å | — |
| Radius-of-gyration Wasserstein-1 | 0.017 Å | — |
| Geometry checks (`all_pass_rate`) | 0.982 | 1.000 |
| Atom-type total variation to train | 0.059 | 0 |
| Distinct compositions (2,000 samples) | 366 | 227 |

None of those is a chemistry check. `evaluation/point_cloud_metrics` compares *pooled*
distance distributions, and `evaluation/categorical_metrics` describes the categorical
field; the module docstring says so explicitly ("Nothing here sanitizes or builds
molecules"). A model can match a pooled histogram while every individual molecule is
wrong, and that is what happened. Matching aggregate distances while validity is near
zero is a known trap in 3D molecular generation, and it is why the literature reports
stability and validity rather than distribution distances.

`src/evaluation/stability_metrics.py` (new, with `tests/test_stability_metrics.py`)
adds the standard distance-based check, and `scripts/evaluate_joint.py` now reports it.

## 2. The stability metric

The EDM convention (Hoogeboom et al., 2022): infer a bond order for every atom pair
from its distance using tabulated single/double/triple bond lengths with margins of
10/5/3 pm, then call an atom **stable** if its summed bond order equals its neutral
valence (H 1, C 4, N 3, O 2, F 1), and a molecule stable if all of its atoms are.

Two properties make it the right metric here:

- It needs **only coordinates and atom types**, exactly what Phase 4 produces. It does
  not consult bonds or charges, so the missing Phase 5 heads are not an excuse for a
  low score.
- It is **multiplicative over atoms**, so it is far more demanding than it looks. At the
  QM9 mean of about 18 atoms, atom stability 0.99 gives roughly 0.83 at the molecule
  level, 0.95 gives about 0.40, and 0.59 gives about 1e-4. Atom stability has to clear
  roughly 0.99 before molecule stability is non-trivial.

It counts formally charged atoms as unstable, which is why real QM9 scores about 0.95
rather than 1.00. Reported numbers are therefore always read against the reference row.

## 3. Result

2,000 samples per `init`, scored against 2,000 QM9 validation molecules:

| Metric | `gumbel` | `uniform` | QM9 |
| --- | --- | --- | --- |
| Atom stability | 0.593 | 0.633 | 0.993 |
| **Molecule stability** | **0.000** | **0.001** | **0.952** |
| Molecule is one fragment (inferred bonds) | 0.118 | 0.164 | 1.000 |
| H + N + F count is even | 0.510 | 0.492 | 1.000 |
| Atoms with too many bonds | 0.091 | 0.081 | 0.003 |
| Atoms with too few bonds | 0.316 | 0.286 | 0.004 |
| Molecules with an H-H bond | 0.007 | 0.011 | 0.000 |

The QM9 column reproduces the published data row for this metric (about 0.99 atom and
0.95 molecule), which is the check that the implementation of the metric is right.

Per-element bond-order sums, `gumbel` against QM9:

| Element (valence) | Generated | QM9 |
| --- | --- | --- |
| H (1) | 0 bonds: 0.23, 1 bond: 0.77 | 1 bond: 1.00 |
| C (4) | 2: 0.10, 3: 0.35, **4: 0.36**, 5: 0.13, 6: 0.04 | 3: 0.01, **4: 0.99** |
| N (3) | 2: 0.24, **3: 0.46**, 4: 0.16 | 2: 0.02, **3: 0.96**, 4: 0.02 |
| O (2) | 1: 0.18, **2: 0.43**, 3: 0.34 | **2: 1.00** |

The modal bond count is correct for every element, and the distribution around it is
far too wide. Nearly a quarter of hydrogens have no bond partner at all.

The hydrogen-parity row is a composition-only check: a neutral closed-shell molecule of
these elements must have an even H + N + F count. At about 0.50 the hydrogen count is
effectively independent of the heavy-atom skeleton. The two most frequent generated
formulas, C7H11O (`gumbel`) and C8H11 (`uniform`), both fail it, while QM9's most
frequent formulas (C7H10O2, C7H11NO, C7H9NO) all pass.

## 4. Diagnosis

### 4.1 It is not the missing bonds and charges

Perturbing **real** QM9 geometries with isotropic Gaussian noise, keeping the **true**
atom types and using **no** bond information, reproduces the model's exact failure
signature:

| Noise σ (Å) | Atom stability | Molecule stability |
| --- | --- | --- |
| 0.00 | 0.993 | 0.952 |
| 0.01 | 0.988 | 0.904 |
| 0.02 | 0.969 | 0.756 |
| 0.03 | 0.929 | 0.500 |
| 0.05 | 0.782 | 0.071 |
| **0.08** | **0.603** | **0.004** |
| 0.12 | 0.491 | 0.000 |
| 0.20 | 0.384 | 0.000 |
| *model (`gumbel`)* | *0.593* | *0.000* |

The model's samples sit on the σ ≈ 0.08 Å rung. Since that rung is reached with perfect
atom types and zero bond information, **the absence of the bond and charge heads cannot
be the cause**, and Phase 5 will not by itself fix this. The same conclusion follows
from the literature: EDM predicts only coordinates and atom types, like this model, and
reports roughly 0.99 atom and 0.82 molecule stability on QM9.

The ladder is the useful artifact here: it converts a stability number into an
**effective coordinate error**. Target: σ ≲ 0.02–0.03 Å, against ≈ 0.08 Å now, so
roughly a 3–4× tightening is required. `scripts/evaluate_joint.py` computes the ladder
on the reference set in every run (`reference.noise_tolerance`).

### 4.2 It is not a broken architecture or a broken flow

Per-element-pair distances below 2.0 Å, `gumbel` against QM9 (median [q25–q75] Å):

| Pair | Generated | QM9 | Contacts per molecule (gen / QM9) |
| --- | --- | --- | --- |
| C-H | 1.109 [1.081–1.310] | 1.094 [1.091–1.097] | 10.52 / 8.89 |
| C-C | 1.492 [1.408–1.564] | 1.522 [1.496–1.541] | 6.34 / 5.66 |
| H-H | 1.775 [1.724–1.831] | 1.772 [1.767–1.780] | 4.49 / 4.57 |
| C-O | 1.376 [1.190–1.471] | 1.409 [1.344–1.428] | 1.06 / 1.87 |
| C-N | 1.396 [1.279–1.491] | 1.406 [1.336–1.471] | 0.90 / 1.73 |
| H-N | 1.116 [1.033–1.779] | 1.014 [1.008–1.018] | 0.42 / 0.56 |
| **H-O** | **1.721** [1.038–1.885] | **0.964** [0.963–0.967] | 0.62 / 0.45 |

Pooled histograms average these together; split by element pair, the model is clearly
doing chemistry:

- The medians are close to QM9 and **element-dependent in the right direction**: C-H
  near 1.1 Å, C-C near 1.5 Å, resolved as distinct lengths.
- The geminal H-H distance, 1.775 Å against 1.772 Å, is essentially exact. It is a
  *derived* quantity — nothing supervises it directly — so it only comes out right if
  the local geometry around a carbon is approximately right.
- The atom head beats both context-free references (CE 0.389 against 0.525 for the
  own-state posterior and 1.106 for the marginal), so it is using molecular context.
- The joint coordinate loss beats the coordinate-only model's on identical paired draws
  (1.031 against 1.075), so adding the categorical modality helped the coordinates.
- Sampler diagnostics are clean: zero `SIMPLEXPROJ` activations, zero tangency error,
  and a near-tie fraction of 5e-4.

A mis-derived velocity field, a broken equivariance or a wrong interpolant does not
produce correctly ordered, element-specific bond lengths. What is wrong is the
**spread** (IQRs 3–4× too wide) plus two specific defects:

1. **Polar hydrogens are not attached.** H-O sits at 1.72 Å where it belongs at 0.96 Å,
   and H-N at 1.12 Å against 1.014 Å. Hydroxyl and amine hydrogens are placed as if
   unbonded.
2. **Heteroatoms are under-generated.** N at 0.032 and O at 0.044 against training
   frequencies of 0.057 and 0.077, and the C-O and C-N contact counts are roughly half
   of QM9's. The `uniform` start is far worse, dropping both to 0.005.

Those two are the same failure seen from two directions, and they are the most
chemically specific target for the next iteration.

### 4.3 The geometry is the binding constraint, independent of atom types

Joining any two atoms closer than a fixed distance, ignoring types altogether:

| Single-fragment rate | 1.6 Å | 1.8 Å |
| --- | --- | --- |
| Joint model (`gumbel`) | 0.545 | 0.736 |
| Joint model (`uniform`) | 0.608 | — |
| Coordinate-only model | 0.535 | 0.745 |
| QM9 | 1.000 | 1.000 |

The coordinate-only Phase 2 release checkpoint is **just as fragmented** as the joint
model. Since it has no atom-type input at all, the gross geometry problem is not caused
by the categorical coupling, and it predates Phase 4. Any fix has to improve the
coordinate model.

This also bears on a design question worth recording but *not* currently the
bottleneck: the Gumbel path's state at `t=1` is not one-hot (see
[`PHASE4_JOINT_EVALUATION.md`](PHASE4_JOINT_EVALUATION.md) §2, where `argmax` misses the
label for a large fraction of atoms even at `t=1`), so the coordinate velocity head
never sees a crisp element identity — precisely the information needed to resolve
1.09 Å from 1.52 Å, and the most plausible mechanism behind the polar-hydrogen defect.
It is a real candidate for a precision ceiling, but the coordinate-only comparison
above shows it is not what breaks the connectivity. Park it until budget and capacity
have been ruled out.

## 5. Is this bad, or expected?

Expected at this stage, and not evidence of a defect:

- The metric is multiplicative (§2), so a per-atom gap that sounds small is the whole
  molecule-level score. The same arithmetic is why molecule stability on GEOM-Drugs is a
  few percent even for strong published models: the molecules are larger.
- Near-zero molecule stability with ≈ 0.6 atom stability is the normal signature of an
  under-trained 3D generator, as are the two specific defects in §4.2 — heteroatom
  under-representation and misplaced polar hydrogens.
- The "pooled geometry matches, validity ≈ 0" pattern in §1 is a documented pitfall, not
  a surprise.

The result is therefore an informative stage measurement. What it rules out is useful:
it is not the missing bonds and charges, and it is not a broken implementation.

## 6. What is being changed, and why

Three settings are the leading suspects for the ≈ 3–4× precision gap. The new jobs vary
them **one at a time**, because a run that changes two does not attribute the result.

### 6.1 Training budget

`coord_atom_B32_3M` ran 93,750 optimizer steps at batch 32 = 3.0M molecule
presentations = **31 epochs** over the 96,663-molecule training split. Published QM9
diffusion and flow models train for several hundred to over a thousand epochs, so this
is on the order of a few percent of the usual budget.

An honest caveat from `logs/phase4/coord_atom_B32_3M.log`: the validation loss is
already flattening (1.4229 at epoch 24, 1.4197 at epoch 31, a 0.0032 improvement over
seven epochs). Two things to note about that. The cosine schedule decays to
`min_learning_rate` = 1e-6 by step 93,750, so part of the flattening is the schedule
running out, not convergence; a longer run re-opens it. And the flow-matching MSE is a
loss on velocities averaged over all `t`, which is a weak proxy for endpoint geometry —
a plateau in it does not imply a plateau in sample quality. Still, the plateau means a
longer budget at the same capacity may give less than the epoch-count comparison
suggests, so **capacity may matter at least as much as budget**, and the two runs below
should both happen before drawing a conclusion.

→ `jobs/joint_train_scaled.slurm`, default `STEPS=937500` (≈ 310 epochs) at the
baseline 4/128 capacity. It resumes automatically from `last.pt`, so a budget longer
than one allocation is reached by resubmitting the same command.

### 6.2 Model capacity

`src/models/egnn.py` defaults to **4 layers / 128 hidden**. EDM's QM9 network is 9
layers / 256 hidden. Measured parameter counts at `max_atoms=29`:

| Capacity | Parameters |
| --- | --- |
| 4 layers / 128 hidden (baseline) | 1.06 M |
| 6 layers / 192 hidden | 3.40 M |
| 9 layers / 256 hidden (EDM-sized) | 8.79 M |

So the baseline is 8.3× smaller than the EDM-sized network. Precision of local geometry
is exactly the kind of thing that scales with depth and width.

The size was hard-coded at the call site in both training scripts, so it could not be
varied without editing source. It is now a CLI setting:

- `scripts/train_joint_baseline.py` and `scripts/train_coordinate_baseline.py` take
  `--num-layers` and `--hidden-dim`, **defaulting to the `EGNNConfig` values** so every
  existing recipe, checkpoint and test is unaffected.
- Both scripts print the layer count, width and parameter count at startup, and the
  joint script records `model_parameter_count` in `run_metadata`.
- Every checkpoint already stored `model_config`; `scripts/evaluate_joint.py` now also
  prints the capacity it loaded and copies it into the report as
  `checkpoint_model_config` and `checkpoint_model_parameter_count`, so a results JSON
  states the architecture that produced it. Verifying which capacity a run used:

  ```
  PYTHONPATH=src:src/data:src/data/batching .venv/bin/python -c "
  from training.trainer import read_checkpoint
  c = read_checkpoint('checkpoints/joint/<NAME>/best.pt')
  print({k: c['model_config'][k] for k in ('num_layers', 'hidden_dim')}, c['global_step'])"
  ```
- `src/training/trainer.py` now refuses a resume whose `model_config` differs, naming
  the field that moved. Without it, a capacity change was only caught later by the
  state-dict load, as a tensor-shape error that does not say which setting changed —
  an expensive way to lose a long job.

→ `STEPS=93750 LAYERS=9 HIDDEN=256 NAME=coord_atom_L9H256_3M sbatch
jobs/joint_train_scaled.slurm`, which holds the budget fixed and changes only capacity,
so it is directly comparable to `coord_atom_B32_3M`.

A matched coordinate-only run at the new capacity is available the same way, via
`--num-layers`/`--hidden-dim` on `scripts/train_coordinate_baseline.py`, and is needed
if the paired coordinate comparison is to be kept at the new size.

### 6.3 Sampler steps

Sampling used **100** Euler steps and took 8 s for 2,000 molecules, so step count is
nearly free: 1,000 steps is of order 80 s. The 3–4× distance spread could be
discretization error rather than model error, and that is cheap to settle.

→ `jobs/joint_sample_steps.slurm` sweeps 100 / 250 / 500 / 1000 on one checkpoint and
prints atom stability, molecule stability, single-fragment rate and the C-H
inter-quartile width per step count. The sampling seeds do not depend on `--steps`, so
the runs share atom counts and coordinate prior noise and the comparison is paired.
`--skip-validation` was added to `scripts/evaluate_joint.py` for this, since validation
losses do not depend on the sampler.

**Read it as:** flat in steps ⇒ the error is in the model, and §6.1/§6.2 are the levers.
Improving with steps ⇒ part of it is the integrator, and the release step count should
rise.

### 6.4 Before spending GPU-days: the memorization check

→ `jobs/joint_overfit_check.slurm` trains on 256 molecules until the training loss is
near zero, then samples. A model that has effectively memorized its training set must
be able to emit stable geometries. Near-zero stability there would mean a defect in the
path, objective or sampler that no budget or capacity can fix; high stability confirms
the architecture and flow are sound and the B32_3M result is a scale problem. It costs
minutes, and it is the single most informative run of the four.

## 7. Open items

1. **Run §6.4 first**, then §6.3 (minutes), then §6.1 and §6.2 (hours to days).
2. **Re-run `jobs/joint_eval.slurm`** on any new checkpoint: it now reports stability,
   type-agnostic connectivity, per-element-pair distances and the noise ladder, so the
   comparison against this record is direct.
3. **Record the numbers here** when they land, as a new section rather than by editing
   §3, so the B32_3M row stays on the record.
4. **The polar-hydrogen and heteroatom defects (§4.2)** are specific enough to track
   per iteration. If they survive a budget and capacity increase, revisit the
   one-hot-ness of the categorical state at `t=1` (§4.3).
5. **Phase 6 reconstruction** should use this metric as its floor: RDKit sanitization
   and bond perception will not recover molecules whose nearest-neighbour geometry is
   off by 0.08 Å. Neither RDKit nor Open Babel is installed in `.venv`, which is why
   the check here is distance-based and dependency-free.
6. **`outputs/` is gitignored** (`.gitignore:44`), so the JSON this file cites is not
   tracked by default; the Phase 4 artifacts were force-added. The same decision applies
   to the new runs (open item 4 of
   [`GUMBEL_SAMPLER_INITIALIZATION.md`](GUMBEL_SAMPLER_INITIALIZATION.md)).
