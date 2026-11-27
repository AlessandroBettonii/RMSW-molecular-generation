# Phase 4 sample quality: are the generated molecules chemically plausible?

**Status:** measured. The `coord_atom_B32_3M` samples are **not chemically valid**: EDM
molecule stability is 0.000, against 0.952 for QM9 itself. The cause is diagnosed as
coordinate **precision**, not the absent bond and charge heads, and not a defect in the
architecture or the flow-matching implementation. The step sweep in §7 adds one more
thing it is not: Euler discretization. **Update 2026-11-26:** budget and capacity
(§9) each raise atom stability to 0.73–0.74 and molecule stability to about 0.02, and
they tie; the effective coordinate error falls from ≈ 0.08 to ≈ 0.06–0.07 Å, still
2–2.5× above what molecule stability needs. **Update 2026-11-27 (§11):** a model that
memorizes 32 molecules over 25,000 epochs still sits at ≈ 0.073 Å, so the remaining
precision gap is **not** a budget, capacity or data problem. It is structural, in the
path, parameterization or target, and §4.3 is the leading candidate. The samples land
exactly where the model's accuracy puts them, so there is no path or sampler defect:
Phase 5's gate G0 is clear and further scale runs are not the lever.
**Date:** 2026-11-24 (§9–§10: 2026-11-26; §11: 2026-11-27)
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

*Corrected by measurement (`PHASE5_PLAN.md` §16, 2026-11-27):* "Phase 5 will not by
itself fix this" is wrong. Same recipe, paired draws: the Phase 5 run (bonds and charges
added) halved the effective coordinate error, from ≈ 0.057–0.07 Å to ≈ 0.035 Å. It raised
molecule stability from 0.0175 to 0.3915. The ladder argument above still holds as a
statement about *scoring*: precision is the binding constraint. It does not show that
conditioning the *generator* on a bond graph cannot reduce the error. The gain sits at
mid `t` (`PHASE5_PLAN.md` §16.2). The original text is kept as written.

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
   unbonded. *(Corrected in §9.4: the H-O median pools bonded and non-bonded contacts
   below 2.0 Å and is bimodal, so "1.72 Å" is the heavier mode, not a bond length. The
   defect itself stands, measured by nearest-neighbour type.)*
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

**Answered: see §7.** It is flat.

### 6.4 Before spending GPU-days: the memorization check

→ `jobs/joint_overfit_check.slurm` trains on 256 molecules until the training loss is
near zero, then samples. A model that has effectively memorized its training set must
be able to emit stable geometries. Near-zero stability there would mean a defect in the
path, objective or sampler that no budget or capacity can fix; high stability confirms
the architecture and flow are sound and the B32_3M result is a scale problem. It costs
minutes, and it is the single most informative run of the four.

## 7. Measured: the integrator is not the cause (answers §6.3)

**Date:** 2026-11-24. **Source:** `jobs/joint_sample_steps.slurm` with no checkpoint
argument, so the default `checkpoints/joint/coord_atom_B32_3M/best.pt` — the same
checkpoint as §3. 2,000 samples per (step count, `init`), both `init` values, seed 0.
The sampling seeds do not depend on `--steps`, so every row below draws the same atom
counts and the same coordinate prior noise and the comparison is paired.

| Steps | `init` | Atom stability | Molecule stability | One fragment @1.6 Å | C-H IQR (Å) |
| --- | --- | --- | --- | --- | --- |
| 100 | `gumbel` | 0.593 | 0.0000 | 0.545 | 0.229 |
| 250 | `gumbel` | 0.602 | 0.0005 | 0.554 | 0.201 |
| 500 | `gumbel` | 0.606 | 0.0005 | 0.556 | 0.194 |
| 1000 | `gumbel` | 0.607 | 0.0005 | 0.553 | 0.189 |
| 100 | `uniform` | 0.633 | 0.0005 | 0.608 | 0.161 |
| 250 | `uniform` | 0.641 | 0.0005 | 0.619 | 0.131 |
| 500 | `uniform` | 0.645 | 0.0005 | 0.618 | 0.124 |
| 1000 | `uniform` | 0.645 | 0.0005 | 0.620 | 0.120 |

The 100-step rows reproduce §3 and §4.2 exactly — atom 0.593, one-fragment 0.545 and a
C-H IQR of 1.310 − 1.081 = 0.229 Å for `gumbel` — which confirms the sweep ran on the
checkpoint and seeds this document already records, and that the evaluation is
reproducible across runs.

**Read it as: flat.** A 10× increase in step count moves atom stability by 0.014
(`gumbel`) and 0.012 (`uniform`), and molecule stability not at all. Both curves are
converged by 500 steps; 500 → 1000 changes nothing beyond the third decimal. Per §6.3's
own criterion, **the error is in the model**, and training budget (§6.1) and model
capacity (§6.2) are the remaining levers.

Three things not to over-read:

- **Molecule stability 0.0005 of 2,000 samples is one molecule.** It is not an
  improvement on the 0.0000 at 100 steps; both are zero.
- **The C-H spread does genuinely tighten** — `uniform` 0.161 → 0.120 Å, `gumbel`
  0.229 → 0.189 Å — so more steps do reduce discretization error in the local geometry.
  It is nowhere near enough. QM9's C-H IQR is 0.006 Å (§4.2), so the best row here is
  still about 20× too wide, against roughly 27× at 100 steps. Discretization is a small
  constant term on top of a much larger model error.
- **The `uniform` column is not a reason to change the default.** It leads on every
  metric in this table, but §4.2 records that `uniform` drops N and O to 0.005 each, so
  these samples are almost entirely C and H; a set with few heteroatoms has fewer ways
  to violate a valence, which would inflate exactly these numbers. That reading is
  consistent with the two measurements but was not tested directly here. `gumbel`
  remains the default on the grounds given in
  [`GUMBEL_SAMPLER_INITIALIZATION.md`](GUMBEL_SAMPLER_INITIALIZATION.md).

**Decision:** keep the release step count at **100**, or 250 if the slightly tighter
spread is wanted at negligible cost. 1,000 steps buys nothing for 10× the sampling time.
Step count is no longer a variable worth sweeping on later checkpoints; it should be
held at the release value so that budget and capacity runs stay comparable to §3.

The four reports are `outputs/phase4/coord_atom_B32_3M_steps{100,250,500,1000}.json` on
the cluster. `outputs/` is gitignored (open item 6), so they are untracked unless
force-added.

## 8. Measured: the memorization check, first run — inconclusive (§6.4)

**Date:** 2026-11-24. **Source:** `jobs/joint_overfit_check.slurm` as first written: the
first 256 training molecules, 20,000 optimizer steps at batch 32 and learning rate 3e-4
(about 2,500 epochs), the baseline 4-layer / 128-wide EGNN, then 500 `gumbel` samples at
500 steps from `last.pt`. Report: `outputs/phase4/joint_overfit_256_eval.json` on the
cluster.

| | Train loss | coord | atom |
| --- | --- | --- | --- |
| epoch 20 | 2.344 | 1.241 | 1.103 |
| epoch 2000 | 1.233 | 0.815 | 0.418 |

| Samples (sizes from the full split) | Value | QM9 reference |
| --- | --- | --- |
| Atom stability | 0.460 | 0.993 |
| Molecule stability | 0.0020 | 0.950 |
| Connected (bond graph) | 0.020 | 1.000 |
| C-H median [IQR] (Å) | 1.214 [1.098-1.528] | 1.094 [1.091-1.097] |
| H-N median [IQR] (Å) | 1.272 [1.089-1.624] | 1.013 [1.008-1.018] |
| H with an H as nearest neighbour | 0.162 | 0.000 |

**This does not answer §6.4,** for two independent reasons.

1. **The samples were mostly sizes the model never trained on.** QM9's training file is
   ordered roughly by size, so the first 256 molecules have 3-20 atoms (mean 11.6),
   against 3-29 (mean 18.0) for the full split, which the evaluation drew counts from.
   Measured against the full-split size distribution: 34.6% of samples requested a size
   absent from the subset, 20.8% one larger than any subset molecule, and only 29.7% a
   size with at least 10 training examples. An overfit model asked for molecules larger
   than any it has seen is being tested on extrapolation, not memorization. Stability
   below the full-data model's 0.593 fits that reading, but does not rule out a defect.
2. **Memorization was never established.** The final training loss, 1.233, is not near
   zero, but neither should it be: the flow-matching loss has a positive floor at small
   `t`, where the noisy state does not determine which molecule (or which rotation of it)
   it will become. "Train until the loss is near zero" (§6.4) was the wrong criterion.
   The right one is the per-time loss on the training molecules at large `t`, where the
   deterministic path (`x_t = (1-t) z + t x`) leaves no irreducible variance once `x_t`
   identifies the molecule. The first run did not report it.

**Changed in response:** `scripts/evaluate_joint.py` takes `--train-subset N`, which
restricts the atom-count prior, the class frequencies and every reference set to the
first N training molecules — the same selection as `--max-train-molecules N` — and
`--validation-split train`, which prints the per-time losses on those molecules. On the
256-molecule subset the reference itself scores atom 0.989 / molecule 0.961, so the
metric has a real ceiling there. The job runs both, and `EVAL_ONLY=1` re-scores the
existing `last.pt` without retraining.

**How to read the re-run** (`EVAL_ONLY=1 sbatch jobs/joint_overfit_check.slurm`). For
scale, the full-data B32_3M model's validation coordinate loss is 0.623 at `t` in
[0.8, 0.9) and 0.453 at [0.9, 1).

- **Late-`t` coordinate loss far below those, stability near the subset reference:** the
  path, objective and sampler are sound; B32_3M is a scale problem, and §6.1 / §6.2 are
  worth their GPU time.
- **Late-`t` loss far below those, stability still near zero:** the model fits its
  targets but samples do not land on them, which points at the sampler or the path.
  That is a defect, and budget or capacity will not fix it.
- **Late-`t` loss not far below those:** the model has not memorized, so the check still
  cannot decide. Make memorization easier before reading stability: fewer molecules
  (`MOLECULES=32`) or more steps.

## 9. Measured: budget and capacity both help, and tie (answers §6.1 and §6.2)

**Date:** 2026-11-26. **Source:** `jobs/joint_eval.slurm` on the `best.pt` of the two
scale runs, committed as `outputs/phase4/coord_atom_L4H128_B32_S937500_eval.json` and
`outputs/phase4/coord_atom_L9H256_3M_eval.json` (plus `..._samples.pt`). Same protocol
as §3: 2,000 samples per `init`, 100 Euler steps, seed 0, so all three checkpoints
draw the same atom counts and the same coordinate prior noise. Validation losses are
on all 19,835 validation molecules with the fixed validation streams. The B32_3M
column is §7's 100-step row (`coord_atom_B32_3M_steps100.json`), which is the same
evaluation as §3.

| Run | Capacity | Optimizer steps | Epochs | `best.pt` step |
| --- | --- | --- | --- | --- |
| `coord_atom_B32_3M` (§3) | 4 layers / 128, 1.06 M params | 93,750 | 31 | 93,713 |
| **budget** `coord_atom_L4H128_B32_S937500` (§6.1) | 4 / 128, 1.06 M | 937,500 | ≈ 310 | 925,038 |
| **capacity** `coord_atom_L9H256_3M` (§6.2) | 9 / 256, 8.79 M | 93,750 | 31 | 93,713 |

Each run changes exactly one of budget and capacity against B32_3M, as §6 required.

### 9.1 Losses: all of the gain is at late `t`

Validation coordinate loss per time bin:

| `t` bin | B32_3M | budget | capacity |
| --- | --- | --- | --- |
| [0.0, 0.1) | 0.720 | 0.719 | 0.720 |
| [0.1, 0.2) | 0.881 | 0.881 | 0.881 |
| [0.2, 0.3) | 1.066 | 1.066 | 1.066 |
| [0.3, 0.4) | 1.260 | 1.260 | 1.260 |
| [0.4, 0.5) | 1.411 | 1.407 | 1.408 |
| [0.5, 0.6) | 1.451 | 1.444 | 1.446 |
| [0.6, 0.7) | 1.351 | 1.331 | 1.335 |
| [0.7, 0.8) | 1.096 | 1.012 | 1.022 |
| **[0.8, 0.9)** | **0.623** | **0.434** | **0.439** |
| **[0.9, 1.0)** | **0.453** | **0.274** | **0.307** |
| overall | 1.031 | 0.983 | 0.988 |

Atom cross-entropy at [0.8, 0.9) / [0.9, 1.0): 0.156 / 0.032 (B32_3M), 0.080 / 0.008
(budget), 0.096 / 0.013 (capacity). Overall atom CE 0.389 / 0.371 / 0.375.

Up to `t = 0.4` the three columns agree to three decimals. That part of the loss is the
irreducible floor, where the noisy state does not determine the molecule, and no
amount of training moves it. The improvement is confined to `t ≥ 0.6` and concentrated
in the last two bins (−30 % and −40 % for budget). Time-averaging dilutes this to a 5 %
change in the overall number. That is the caveat of §6.1 confirmed: the overall loss
plateau said little about whether the endpoint geometry was improving.

### 9.2 Sample quality

`gumbel` start (the default):

| Metric | B32_3M | budget | capacity | QM9 |
| --- | --- | --- | --- | --- |
| Atom stability | 0.593 | 0.732 | **0.743** | 0.993 |
| Molecule stability | 0.0000 | **0.0200** | 0.0175 | 0.951 |
| Molecule is one fragment (inferred bonds) | 0.118 | 0.321 | **0.345** | 1.000 |
| One fragment at 1.6 Å / 1.8 Å (type-agnostic) | 0.545 / 0.736 | 0.768 / 0.879 | **0.850 / 0.948** | 1.000 / 1.000 |
| Atoms with too few / too many bonds | 0.316 / 0.091 | 0.197 / 0.072 | 0.196 / 0.062 | 0.004 / 0.003 |
| Hydrogens with no bond partner | 0.227 | 0.122 | 0.122 | 0.000 |
| C-H median [IQR] (Å) | 1.109 [1.081–1.310] | 1.094 [1.078–1.127] | 1.095 [1.084–1.119] | 1.094 [1.091–1.097] |
| C-H IQR width (Å) | 0.229 | 0.049 | **0.035** | 0.006 |
| H whose nearest neighbour is H | 0.110 | 0.044 | 0.048 | 0.000 |
| H + N + F count is even | 0.510 | 0.598 | 0.539 | 1.000 |
| Atom-type TV to train | 0.059 | 0.045 | 0.051 | — |
| W1, pooled pair distances (Å) | 0.026 | 0.034 | 0.041 | — |

`uniform` start, for the record: atom 0.633 / 0.744 / 0.750, molecule 0.0005 / 0.0235 /
0.0260, connected 0.164 / 0.294 / 0.301. The `uniform` column still drops N and O
(0.012–0.015 each against 0.057 / 0.077), so §7's caveat about reading it applies
unchanged, and `gumbel` stays the default.

**Statistical resolution.** Molecule stability 0.0200 against 0.0175 is 40 against 35
stable molecules of 2,000; the binomial standard error at that rate is about 0.003, so
the two are tied. Atom stability (0.732 vs 0.743, about 19,000 atoms each) is closer to
resolved but small. The C-H spread difference (0.049 vs 0.035 Å) is large.

Sampler diagnostics stay clean in both runs: zero `SIMPLEXPROJ` activations, tangency
error ≤ 7.2e-7, near-tie fraction 0.05–0.06 %. Diversity is unchanged: 327–328 excess
distinct compositions and a within-count modal share of 0.21, against 345 / 0.21 for
B32_3M. Neither lever traded diversity for precision.

### 9.3 Effective coordinate error

Reading the stabilities off the reference noise ladder (identical in all three reports,
and equal to §4.1's within rounding), with linear interpolation between rungs:

| Run | From atom stability | From molecule stability |
| --- | --- | --- |
| B32_3M | ≈ 0.08 Å | ≈ 0.08 Å |
| budget | ≈ 0.058 Å | ≈ 0.073 Å |
| capacity | ≈ 0.057 Å | ≈ 0.074 Å |
| needed for molecule stability ≳ 0.5 | ≤ 0.03 Å | ≤ 0.03 Å |

The two readings now disagree, where for B32_3M they coincided. Isotropic Gaussian noise
spreads the error evenly over atoms; the model's error has become uneven. Most atoms
improved, but a few badly placed atoms per molecule remain, and one is enough to fail
the molecule. §9.4 identifies them. Either way the remaining gap is about 2–2.5×, down
from 3–4×.

### 9.4 Per element: polar hydrogens survived, and a correction to §4.2

Stable fraction by element (`gumbel`):

| Element | B32_3M | budget | capacity | QM9 |
| --- | --- | --- | --- | --- |
| H | 0.772 | 0.877 | 0.878 | 1.000 |
| C | 0.359 | 0.553 | 0.581 | 0.989 |
| N | 0.460 | 0.584 | 0.602 | 0.957 |
| O | 0.425 | 0.648 | 0.618 | 0.999 |

Of the O atoms, 34 % / 27 % / 30 % carry three inferred bonds, against none in QM9.
The fraction of hydrogens whose nearest neighbour is O is 0.026 / 0.028 / 0.025 against
0.041 in QM9, and for N it is 0.026 / 0.030 / 0.029 against 0.056. Heteroatoms are
still under-generated: N 0.032 / 0.035 / 0.034 and O 0.044 / 0.055 / 0.050 against
0.057 / 0.077, with C-O and C-N contacts at 1.06–1.36 and 0.90–1.06 per molecule
against 1.94 and 1.72. **Both §4.2 defects improved with scale but survived it.**

**Correction to §4.2 item 1.** "H-O sits at 1.72 Å" over-reads the table. The per-pair
summary pools *every* H-O pair closer than 2.0 Å (`pair_distance_summary`), so in
generated samples it mixes bonded pairs near 0.97 Å with non-bonded contacts near
1.8 Å. QM9's geminal H···O contacts lie just above the cutoff, so the reference column
holds bonded pairs only. The generated distribution is bimodal, and its median lands on
whichever mode is heavier: 1.721 (B32_3M), 1.158 (budget), 1.737 (capacity), with
q25 at 0.97–1.04 Å in every run. The defensible statement is the nearest-neighbour one
above: too few hydrogens sit on O and N, and too many H-O contacts are non-bonded. It
is not that hydroxyl bonds are drawn at 1.72 Å.

A lead, not a conclusion: in the capacity run the O atoms produced by the `uniform`
start are 0.933 stable against 0.618 for `gumbel`. `uniform` generates few O atoms
(0.014), plausibly only where the context is unambiguous, so this may be a selection
effect. It is consistent with §4.3's mechanism, where the element identity reaching the
coordinate head is not crisp, but it does not test it.

### 9.5 The pooled metric moved the wrong way

The pooled pair-distance W1 got *worse* with scale (0.026 → 0.034 → 0.041 Å) while
every validity metric improved. This is §1's trap from the other side: pooled geometry
neither confirms nor refutes validity. It should not be used to rank checkpoints.

### 9.6 Reading

- **Both levers work, about equally.** 10× the optimizer steps at fixed 4/128 capacity
  and 8.3× the parameters at a fixed budget each moved atom stability from 0.59 to
  0.73–0.74, cut the C-H spread by 4.7–6.5×, and roughly tripled the connected
  fraction. Neither came close to the target.
- **Loss and samples moved together.** Across three checkpoints the late-`t` loss and
  every sample metric changed monotonically in the same direction. This matters for
  §6.4 and is taken up in §10.
- **Late-`t` loss is a direction indicator, not a fine ranking.** Budget has the lower
  late-`t` loss (0.274 vs 0.307) but slightly worse atom stability and C-H spread than
  capacity.
- **4/128 is saturated.** The budget run's validation total gained 0.0014 from epoch
  250 to 310 (training logs). Capacity reached the same samples with a tenth of the
  steps. So the next geometry lever is 9/256 with a longer schedule
  (`jobs/joint_train_scaled.slurm` usage C), not more steps at 4/128.

**Phase 5 recipe (gate G1 of `PHASE5_PLAN.md`), confirmed by the user 2026-11-26:**
capacity, 9 layers / 256 hidden at 93,750 steps, batch 32, learning rate 1e-4.
It wins two of G1's three criteria (atom stability, C-H IQR), ties the third
(molecule stability), and is the starting point of any further scale-up. Its
same-recipe Phase 4 baseline is `checkpoints/joint/coord_atom_L9H256_3M/best.pt`. Its
checkpoints are about 95 MB and must not be pushed to GitHub. Its wall-clock time is not
recorded here because the scale runs' training logs were not copied into
`logs/phase4/`.

## 10. Measured: the memorization check re-scored — inconclusive again (§8)

**Date:** 2026-11-26. **Source:** `EVAL_ONLY=1 sbatch jobs/joint_overfit_check.slurm`.
This re-scored the §8 run's `last.pt` (step 20,000) without retraining, with
`--train-subset 256` and `--validation-split train`. Sampling used 500 `gumbel` samples
at 500 steps, sizes drawn from the subset. Report:
`outputs/phase4/joint_overfit_256_subset_eval.json`.

Per-time coordinate loss. The overfit model is scored on the 256 molecules it trained
on, and the full-data models on held-out validation molecules:

| `t` bin | overfit, own training set (molecules) | B32_3M, validation | budget, validation |
| --- | --- | --- | --- |
| [0.0, 0.1) | 0.467 (31) | 0.720 | 0.719 |
| [0.4, 0.5) | 1.025 (32) | 1.411 | 1.407 |
| [0.7, 0.8) | 1.025 (20) | 1.096 | 1.012 |
| **[0.8, 0.9)** | **0.584** (30) | **0.623** | 0.434 |
| **[0.9, 1.0)** | **0.476** (24) | **0.453** | 0.274 |
| overall | 0.776 | 1.031 | 0.983 |

Samples against the subset reference (the first 256 training molecules, real
geometries):

| Metric | Overfit samples | Subset reference |
| --- | --- | --- |
| Atom stability | 0.576 | 0.989 |
| Molecule stability | 0.008 | 0.961 |
| Connected (inferred bonds) | 0.176 | 0.996 |
| C-H median [IQR] (Å) | 1.142 [1.087–1.377] | 1.095 [1.093–1.097] |

**By §8's rule this is the third row: inconclusive.** The late-`t` loss on the model's
own training molecules is not far below B32_3M's held-out 0.623 / 0.453. At `[0.9, 1)`
it is above it. The model has not memorized, so its stability cannot separate a defect
from a scale problem.

The verdict is robust to the obvious objection. The subset molecules are smaller (3–20
atoms, mean 11.6, against 18.0 for the full split), and smaller molecules have a lower
velocity variance at every `t`. That shows in the first bin, 0.467 against 0.720. A
size-adjusted late-`t` comparison is therefore *less* favourable to the overfit model,
not more. The bins hold 20–30 molecules each, so they are noisy, but not by the factor
that "far below" would need.

**The check is limited by optimizer steps, not data.** At 20,000 steps on 256 molecules
(about 2,500 passes over each), the late-`t` loss matches B32_3M's held-out loss at
93,713 steps on 96,663 molecules (31 passes each). It sits far above the budget model's
held-out 0.274 at 925,038 steps. Showing the same molecules 80× more often bought nothing
measurable; more optimizer steps bought a lot (§9.1). Reducing the molecule count alone
may therefore not be enough.

**What §6.4 was for is answered by §9 instead.** The check existed to catch one failure:
a model that fits its targets while its samples do not land on them, meaning a path or
sampler defect that scale cannot fix. §9 shows the opposite coupling. Between B32_3M and
the two scale runs, late-`t` loss fell 30–40 % and every sample metric improved with it.
With §7 (the integrator is not the cause), there is no evidence of a path or sampler
defect at the current error level of about 0.06–0.07 Å. What remains unproven is
narrower: that there is no floor *below* that level. Only a run that actually
memorizes can show that the method reaches the ≤ 0.03 Å that molecule stability needs.

**Retry** (new `NAME=joint_overfit_32`, so a fresh directory):
`MOLECULES=32 STEPS=50000 sbatch jobs/joint_overfit_check.slurm`. The budget run
measured about 2,000 optimizer steps per minute at batch 32 on full-size molecules
(937,500 steps in ≈ 310 epochs × 1.5 min), so 50,000 steps is ≈ 25 min plus
evaluation, inside the job's 1-hour limit. **The bar has moved.** "Memorized" now means
late-`t` training loss far below the budget model's *held-out* 0.434 / 0.274, not merely
below 0.623 / 0.453, because a model that has memorized must beat one that generalizes.

**Consequence for Phase 5 (gate G0 of `PHASE5_PLAN.md`):** formally the "inconclusive
again" row, under which implementation proceeds at the user's discretion and the
training run waits. §9 is the reason to proceed.

## 11. Measured: the memorization check at 32 molecules — the precision ceiling is structural

**Date:** 2026-11-27. **Source:** `MOLECULES=32 STEPS=50000 sbatch
jobs/joint_overfit_check.slurm` (the §10 retry), baseline 4/128 capacity, 50,000
optimizer steps at batch 32 over 32 molecules = **25,000 epochs**, then 500 `gumbel`
samples at 500 steps with sizes from the subset. Scored with `--train-subset 32
--validation-split train`. Report: `outputs/phase4/joint_overfit_32_subset_eval.json`,
log `logs/phase4/joint_overfit_32.log`.

### 11.1 The model did memorize, on the categorical side

| Final epoch (25,000) | total | coord | atom |
| --- | --- | --- | --- |
| Train (the 32 molecules) | 0.93 | 0.58 | 0.35 |
| Validation (32 held-out molecules) | 2.98 | 0.87 | 2.11 |

The atom validation loss of 2.11 is roughly double the context-free marginal (1.09), so
the atom head has memorized these 32 molecules' types rather than learned a
distribution. Atom accuracy on the training molecules is 0.887 and the generated type
distribution is nearly exact (TV 0.021 to the subset frequencies). Diversity is intact:
63 distinct compositions over 500 samples, within-count modal share 0.488.

### 11.2 But the late-`t` coordinate loss did not drop

Per-time coordinate loss on the model's **own** 32 training molecules, against §10's bar:

| `t` bin | Overfit-32, own training set (molecules in bin) | Budget model, held-out |
| --- | --- | --- |
| [0.8, 0.9) | 0.447 (2) | **0.434** |
| [0.9, 1.0) | 0.423 (4) | **0.274** |
| overall | 0.602 | 0.983 |

By §10's criterion this is again "not far below", so formally the check is
**inconclusive a third time**. The bins hold 2–4 molecules and are correspondingly
noisy, which is a real limitation of a 32-molecule subset. But the direction is
unambiguous: showing 32 molecules 25,000 times each does not push the late-`t`
coordinate loss below what a generalizing model reaches on molecules it has never seen.

### 11.3 The sample quality is exactly what that error predicts

| Metric | Overfit-32 samples | Subset reference (the 32 real molecules) |
| --- | --- | --- |
| Atom stability | 0.619 | 0.985 |
| **Molecule stability** | **0.176** | 0.938 |
| Connected (inferred bonds) | 0.414 | 1.000 |
| C-H median [IQR] (Å) | 1.132 [1.079–1.336] | 1.095 [1.093–1.099] |
| C-H IQR width (Å) | 0.257 | 0.006 |

Molecule stability of 0.176 looks like a 22× improvement on §10's 0.008, and that
reading would be wrong. The noise ladder for **these 32 molecules** explains it:

| σ (Å) | 0.03 | 0.05 | 0.08 | 0.12 |
| --- | --- | --- | --- | --- |
| Atom stability | 0.954 | 0.803 | 0.587 | 0.456 |
| Molecule stability | 0.812 | 0.344 | 0.125 | 0.031 |

The subset is the first 32 molecules of a size-ordered file, so they are small, and
molecule stability is multiplicative in atom count: at σ = 0.08 Å these molecules score
0.125 where the full reference set scores 0.002. Reading the model off its own ladder
gives an effective coordinate error of **≈ 0.073 Å** from atom stability and
**≈ 0.072 Å** from molecule stability — the same precision as the full-data scale runs
(§9.3: 0.057–0.074 Å), reached with 1/3000th of the data and 25,000 passes over it.
The stability jump is the small-molecule effect, not better geometry.

### 11.4 Reading: this retires "scale" as the explanation

Four independent levers have now been moved, and the effective coordinate error has not
gone below about 0.06 Å:

| Lever | Range tested | Effective error |
| --- | --- | --- |
| Euler steps (§7) | 100 → 1000 | flat |
| Training budget (§9) | 93,750 → 937,500 steps | 0.08 → 0.058 Å |
| Capacity (§9) | 1.06 M → 8.79 M params | 0.08 → 0.057 Å |
| **Data difficulty (§11)** | **96,663 → 32 molecules, 25,000 epochs** | **0.073 Å** |

The last row is the informative one. A model that has memorized its training set and
still cannot place atoms better than 0.07 Å is not short of capacity, steps or data.
**The ceiling is structural**, in the path, the parameterization or the target, and
§4.3's parked question is the leading candidate: the categorical state at `t = 1` is
not one-hot, so the coordinate head never sees a crisp element identity, which is
precisely the information needed to resolve 1.09 Å from 1.52 Å. A second candidate,
not previously recorded: the coordinate target is `x - z`, so at late `t` the model must
recover the prior noise from a state in which it is multiplied by `1 - t`; that
inversion is ill-conditioned as `t → 1` regardless of how well the molecule is known.
Both are testable without more GPU-days, and neither is a budget or capacity question.

**What this does *not* say.** It is not evidence of a defect in the path, objective or
sampler. The samples land exactly where the model's own accuracy puts them — 0.619 /
0.176 is the σ ≈ 0.073 Å rung of the ladder, not below it — so the sampler is faithful
to the model, which is what §6.4 set out to test and is the "proceed" condition for
Phase 5's gate G0. What fails is the *premise* of §6.1 and §6.2, that the Phase 4
geometry gap is a scale problem.

**Consequence for Phase 5:** gate G0's stop case is ruled out, so the Phase 5 training
run is unblocked. **Consequence for Phase 4:** the §9.6 recommendation of "9/256 with a
longer schedule" as the next geometry lever is **withdrawn** — on this evidence it
would buy little. The next Phase 4 experiment should be a path or parameterization
change, written up as its own named change, not another scale run.

## 12. Open items

1. ~~**Run §6.4 first**, then §6.3 (minutes), then §6.1 and §6.2 (hours to days).~~
   **All four are done.** §6.3 (2026-11-24) is §7: flat in steps, closed. §6.1 and §6.2
   (2026-11-26) are §9: both help, they tie, 4/128 is saturated. §6.4 ran three times
   (§8, §10, §11) and never produced a model that fits late-`t` targets better than a
   generalizing one; **§11 is nonetheless decisive in the other direction** — 32
   molecules memorized over 25,000 epochs still sit at ≈ 0.073 Å, so the precision
   ceiling is not a scale problem. Do not run another scale variant to chase it.
2. **Re-run `jobs/joint_eval.slurm`** on any new checkpoint: it now reports stability,
   type-agnostic connectivity, per-element-pair distances and the noise ladder, so the
   comparison against this record is direct.
3. **Record the numbers here** when they land, as a new section rather than by editing
   §3, so the B32_3M row stays on the record. §7, §9 and §10 are those sections so far;
   add later runs the same way, each as its own numbered section, renumbering this
   open-items section so it stays last.
4. **The polar-hydrogen and heteroatom defects (§4.2) survived the budget and capacity
   increase (§9.4),** improved but far from fixed. By this item's own trigger, §4.3's
   question is now live: does the non-one-hot categorical state at `t=1` cap the
   precision that the coordinate head can reach? It is a Phase 4 thread that runs in
   parallel with Phase 5 and does not block it. Phase 5's per-field endpoint margins
   make it measurable for charges and bonds too. **A second, measured mechanism for the
   heteroatom half** (`PHASE5_PLAN.md` §12.5): the Gumbel sampler with the *exact*
   context-free posterior generates N 0.014 and O 0.035 against 0.057 / 0.077. The
   trained models' 0.034 / 0.050–0.055 therefore recover part of a deficit the sampler
   itself creates. Under-generation is not purely a model-accuracy problem, and a
   start or field change is a candidate lever alongside §4.3.
5. **Phase 6 reconstruction** should use this metric as its floor: RDKit sanitization
   and bond perception will not recover molecules whose nearest-neighbour geometry is
   off by 0.06–0.08 Å. RDKit 2025.09.2 is now installed in `.venv` (pinned in
   `requirements.txt`); Open Babel is not, and is not needed. The check here stays
   distance-based and dependency-free so that Phase 4 and Phase 5 numbers remain
   comparable.
6. **`outputs/` is gitignored** (`.gitignore:44`), so the JSON this file cites is not
   tracked by default; the Phase 4 artifacts were force-added. The same decision applies
   to the new runs (open item 4 of
   [`GUMBEL_SAMPLER_INITIALIZATION.md`](GUMBEL_SAMPLER_INITIALIZATION.md)).
7. ~~**Next geometry run:** 9/256 with a longer schedule~~ **Withdrawn 2026-11-27 on
   §11's evidence:** another scale run would buy little. The next Phase 4 geometry
   experiment is a path or parameterization change, as its own named change. The two
   candidates §11.4 names, in order: (a) the non-one-hot categorical state at `t = 1`
   (§4.3), which can be tested cheaply by conditioning the coordinate head on the
   decoded argmax, or by a sharper terminal temperature; (b) the ill-conditioned
   recovery of `z` from `x_t` as `t → 1`, which is a target/parameterization question
   (predict `x` rather than `x - z`, or reweight the loss over `t`). Both are
   measurable against §9's table on the same recipe.
8. **New, 2026-11-27: Phase 5 changes how this record reads** (`PHASE5_PLAN.md` §16).
   Adding bonds and charges at the same recipe moved the effective coordinate error from
   ≈ 0.057–0.07 to ≈ 0.035 Å, without any change of path or parameterization. Read
   together with §11, this is consistent with the coordinate + atom-type ceiling being set
   by how much structure the input carries at mid `t`, not by budget. That is a
   hypothesis: no ablation isolates it. Items 4 and 7 stay open. Item 7's candidates should now be measured
   against Phase 5's table as well as §9's. Phase 5 keeps 7(b)'s symptom: its [0.9, 1)
   coordinate loss (0.282) is higher than its [0.8, 0.9) loss (0.235). The polar-hydrogen
   defect of item 4 largely closed in Phase 5 (O stability 0.618 → 0.876; H with an H
   nearest neighbour 4.8 % → 0.18 %).
