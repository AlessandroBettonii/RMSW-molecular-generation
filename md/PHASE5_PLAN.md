# Phase 5 plan: formal charges and undirected bonds

**Status (2026-11-26): implemented; gate G2 passes locally.** 204 tests pass: the 151
existing ones, one of them updated because it pinned the exact stream-seed dict, plus 53
new ones. The tiny smoke path (§11) trains and evaluates end to end on real QM9 batches
on CPU. What was built against §9–§12, and the two deviations, are in §15. Two
measurements made while implementing change how Phase 5 results must be read:
**§12.4** (the dataset's charge labels are mostly not formal charges, and the
`charge_aware` table scores real QM9 at 0.745) and **§12.5** (the Gumbel sampler
suppresses rare classes even with an exact posterior). The training run still waits on
G0's retry and G1's confirmation, and on the user's decision in §14 item 9.

**Original status:** plan. No Phase 5 code is written yet. Everything below is either
*specified* (lifted from [`EGNN_AND_GUMBEL_IMPLEMENTATION.md`](EGNN_AND_GUMBEL_IMPLEMENTATION.md),
which is the contract), *measured* (a number someone ran), *computed* (derived
here from measured numbers, arithmetic only), or a *proposal* awaiting the
user's choice. Those four words are used strictly.
**Date:** 2026-11-25
**Baseline at writing:** 151 tests pass
(`PYTHONPATH=src:src/data:src/data/batching .venv/bin/python -m unittest discover -s tests`),
working tree clean on `main`.
**Blocked on:** the Phase 4 overfit re-score (§2, gate G0) before implementation,
and the Phase 4 recipe choice (gate G1) before the training run.
**Companions:** [`PHASE4_SAMPLE_QUALITY.md`](PHASE4_SAMPLE_QUALITY.md) (why Phase 5 is
not the fix for the geometry problem), [`GUMBEL_SAMPLER_INITIALIZATION.md`](GUMBEL_SAMPLER_INITIALIZATION.md)
(open item 5 asks Phase 5 to repeat the recovery measurement for these fields),
[`PHASE6_PLAN.md`](PHASE6_PLAN.md) (what consumes the output of this phase).

## 1. Scope

Phase 5 adds two categorical fields to the working Phase 4 joint model:

| Field | One variable per | `K` | State tensor | Clean label |
| --- | --- | --- | --- | --- |
| Formal charge | real atom | 3 (`-1,0,+1`) | `charge_features_t [B,N,3]` | `batch["charges"] [B,N]` |
| Bond | valid unordered pair `i < j` | 5 (`NO_BOND,SINGLE,DOUBLE,TRIPLE,AROMATIC`) | `bond_features_t [B,N,N,5]`, mirrored | `batch["bonds"] [B,N,N]` |

Both use the **same** Gumbel-Softmax path as atom types: the same `GumbelPathConfig`
(`tau_max=10`, `lambda_decay=3`, `beta=2`), the same Eq. 9 interpolant, the same
Eq. 11 cross-entropy, the same Eq. 12–13 marginal velocity, the same argmax
decoder, and the same shared time per molecule. Per-field path hyperparameters
would be a departure the spec forbids without a recorded reason
(`EGNN_AND_GUMBEL_IMPLEMENTATION.md`, `GumbelPathConfig` table), and `init`
applies to every categorical field at once.

**Phase 5 is not a fix for the Phase 4 geometry problem.** `PHASE4_SAMPLE_QUALITY.md`
§4.1 measured that perturbing *real* QM9 geometries with σ ≈ 0.08 Å noise, using
*true* atom types and *no* bond information, reproduces the model's exact failure
signature (atom stability 0.593, molecule stability 0.000). Since that rung is
reached with perfect types and zero bond information, the absent bond and charge
heads cannot be the cause. Phase 5 must not be described or reported as a
remedy for it, and a Phase 5 run that still shows ≈ 0.08 Å effective coordinate
error is behaving as expected.

What Phase 5 *does* buy, concretely: the generated representation becomes
complete enough for RDKit reconstruction (Phase 6), and the stability metric can
become charge-aware (§12.2), which raises its ceiling from the current 0.993
atom / 0.952 molecule on real QM9 towards 1.0.

*Corrected by measurement (§12.4):* the ceiling does not rise. With the dataset's own
charges, real QM9 scores 0.979 atom / 0.745 molecule under `charge_aware`, **below**
`neutral`'s 0.993 / 0.951. Most charge labels in these `.smol` files are not formal
charges: 89.6 % of charged molecules have a non-zero net charge. The representation
still becomes complete enough for Phase 6. The stability ceiling claim is withdrawn.

## 2. Gate G0: the Phase 4 follow-ups constrain when this starts

Phase 4 is closed but its follow-ups are in flight, and the agreed sequencing is:

1. **Implementation may start once the overfit re-score says the method is
   sound.** The decisive run is `EVAL_ONLY=1 sbatch jobs/joint_overfit_check.slurm`,
   and `PHASE4_SAMPLE_QUALITY.md` §8 already states how to read it. The three
   outcomes and what each means for Phase 5:

   | Re-score outcome (late-`t` coordinate loss vs 0.623 at `t∈[0.8,0.9)` / 0.453 at `[0.9,1)`; stability vs the 256-molecule reference 0.989 atom / 0.961 molecule) | Phase 5 action |
   | --- | --- |
   | Loss far below, stability near the subset reference | **Proceed.** Path, objective and sampler are sound; Phase 5 extends a working method. |
   | Loss far below, stability still near zero | **Stop.** The model fits its targets but samples do not land on them — a sampler or path defect. Adding two more fields to a broken sampler buys nothing; fix it first. |
   | Loss not far below those | **Inconclusive again.** Retry with `MOLECULES=32` before reading stability. Phase 5 implementation may proceed at the user's discretion, but its training run should still wait. |

   **Outcome (measured 2026-11-26, `PHASE4_SAMPLE_QUALITY.md` §10): the third row.**
   The late-`t` coordinate loss on the model's own 256 training molecules is 0.584 /
   0.476, not below B32_3M's held-out 0.623 / 0.453. Stability is 0.576 atom / 0.008
   molecule against the subset reference's 0.989 / 0.961. The user chose to proceed
   with implementation. The reason is the scale runs: across B32_3M and the two scale
   runs, late-`t` loss fell 30–40 % and every sample metric improved with it. That
   coupling is what the "Stop" row's defect would break (`PHASE4_SAMPLE_QUALITY.md`
   §9.6, §10). The retry is `MOLECULES=32 STEPS=50000 sbatch
   jobs/joint_overfit_check.slurm`, and "memorized" now means late-`t` loss far below
   the budget model's held-out 0.434 / 0.274. The training run waits for it, per this
   row.

   **Retry outcome (2026-11-27, `PHASE4_SAMPLE_QUALITY.md` §11): G0 is clear on the
   question it was asked.** `MOLECULES=32 STEPS=50000` memorized the categorical side
   (validation atom CE 2.11 against a 1.09 marginal) and its samples land exactly on
   the σ ≈ 0.073 Å rung of their own noise ladder — 0.619 atom / 0.176 molecule — rather
   than below it. The sampler is therefore faithful to the model, which is the "proceed"
   condition. The late-`t` loss again did not fall below a generalizing model's, and
   that now reads as a structural precision ceiling rather than an undecided check:
   four levers (steps, budget, capacity, data difficulty) all plateau near 0.06–0.07 Å.
   **The Phase 5 training run is unblocked, and no further Phase 4 scale run is
   warranted.** Phase 5 still will not fix the geometry (§1).

2. **The Phase 5 *training run* waits for the recipe choice (gate G1),** so that it
   has a same-recipe Phase 4 baseline to be compared against. Two scale runs are
   in flight: budget `coord_atom_L4H128_B32_S937500` (job 5721103, ≈ 310 epochs)
   and capacity `coord_atom_L9H256_3M` (job 5722133), both with evaluation
   pending. Whichever recipe wins on `jobs/joint_eval.slurm` (atom stability,
   molecule stability, C-H IQR) becomes the Phase 5 recipe.

   **Outcome (measured 2026-11-26, `PHASE4_SAMPLE_QUALITY.md` §9):** budget 0.732 /
   0.0200 / 0.049 Å, capacity **0.743** / 0.0175 / **0.035 Å** (atom stability,
   molecule stability, C-H IQR; B32_3M was 0.593 / 0.0000 / 0.229 Å). Capacity wins
   two criteria and ties the third: 35 vs 40 stable molecules of 2,000, binomial SE
   ≈ 0.003. 4/128 is saturated. **Proposed recipe: 9 layers / 256 hidden, 93,750
   steps, batch 32, LR 1e-4**, with `checkpoints/joint/coord_atom_L9H256_3M/best.pt`
   as the same-recipe baseline. `jobs/joint_train_full.slurm` defaults to it, and every
   setting is an environment override. This is a proposal until the user confirms it.

Local implementation and unit-test work is laptop-legal and is not gated on G1.
Per the standing preference, **no training or large sampling runs on the
laptop** — only unit tests and a tiny smoke path of seconds to ~1 minute.

Two Phase 4 questions are **closed and must not be re-opened** by this phase: the
sampler-step sweep (flat from 100 to 1000 steps, `PHASE4_SAMPLE_QUALITY.md` §7;
hold the step count at the release value of 100 so Phase 5 stays comparable), and
the `init` default (`"gumbel"`, on the measured grounds in
`GUMBEL_SAMPLER_INITIALIZATION.md` open item 2).

## 3. Normative requirements, as checkable invariants

Lifted from the spec's "Undirected-bond symmetry invariant" (4 numbered rules),
"Molecular adaptations" (points 1–3), "Loss composition and reductions",
"Sampler and decoding", "Order of extension", and the acceptance checklist.
Each is phrased so a test can fail it.

| # | Invariant | Where it is checked |
| --- | --- | --- |
| **I1** | `bond_features_t[:,i,j,:]` and `[:,j,i,:]` are **bitwise** equal (`torch.equal(x, x.transpose(1,2))`, not `allclose`) after path construction, after every Euler step, and at endpoint decoding. | path, sampler, decode |
| **I2** | Bond Gumbel/start draws consume exactly `upper_pair_mask.sum() * K_bond` uniforms. The lower triangle, the diagonal, padded pairs and padded width consume none and do not shift the stream. | path, sampler start |
| **I3** | Diagonal and invalid-pair simplex states **and** velocities are exactly zero at every time (`== 0`, not small). | path, every step |
| **I4** | The bond marginal velocity is computed on `upper_pair_mask` only and mirrored; `max abs(u - u.transpose(1,2)) == 0`. The reverse slot is never independently normalized, clamped, projected or updated. | sampler step |
| **I5** | Bond logits are symmetric (`BondPredictionHead` already does `0.5*(L + L^T)`); assert `allclose(logits, logits.transpose(1,2))` before loss and sampling. | model output |
| **I6** | Bond loss counts each valid `i < j` pair exactly once: `LossReport.valid_pairs == upper_pair_mask.sum()`, a 2-atom molecule contributes exactly one pair term, and a 1-atom molecule contributes no bond term at all. | loss |
| **I7** | The clean bond label matrix's diagonal class `0` (schema compatibility) is excluded from path, loss, class statistics and integration. | path, loss, metrics |
| **I8** | Charge path and loss ignore padding; charge labels on real atoms are validated in `[0,3)` and rejected otherwise. | path, objective |
| **I9** | One `GumbelPathConfig` serves all three fields; one `init` applies to all three at once. No per-field `tau_max`/`lambda_decay`/`beta`/`init`. | config |
| **I10** | The model never sees clean labels: `charge_features_t` and `bond_features_t` are Eq. 9 simplex states, never one-hot label encodings, and generation-time message passing uses all valid pairs rather than a ground-truth bond graph. | path, sampler |
| **I11** | After decoding, the integer bond matrix is symmetric with `NO_BOND` (`0`) on the diagonal and on padded entries; `charges` is `0`-filled on padding. | sampler output |
| **I12** | Per-field sampler diagnostics are recorded separately: `SIMPLEXPROJ` activations, max projection shift, max tangency error (Proposition 2, `abs(sum_i u_i) < 1e-6` in float32), min entry, max sum error, and the endpoint-margin **distribution** (not only the mean) with near-ties counted below a declared tolerance. | sampler, evaluation |

One further invariant is not in the spec but follows from it and is easy to get
wrong, so it is stated here:

| # | Invariant | Reason |
| --- | --- | --- |
| **I13** | Cross-run comparisons use the **unweighted** per-field validation terms, never `total`. Checkpoint selection within a run stays on the fixed-RNG validation `total` as the spec requires, but `total` is weight-dependent, so two runs with different `LossWeights` have incomparable `total` values. | §7 |

## 4. Inventory: what exists, what is new

### 4.1 Already in place (verified by reading the code)

More is present than the phase name suggests. Nothing in this subsection needs
to be written.

| Capability | Location | Note |
| --- | --- | --- |
| Charge vocabulary and encoding | `src/data/qm9_preprocessing.py`: `CHARGE_VALUES=(-1,0,1)`, `CHARGE_TO_CLASS`, `encode_charges`, `decode_charges` | Class order matches the spec's `[-1,0,+1]` |
| Dense symmetric bond labels | `src/data/qm9_preprocessing.py`: `dense_bond_classes`, `BOND_NAMES`, `NO_BOND=0`, `N_BOND_CLASSES=5` | Sparse `.smol` bonds densified to a symmetric `[N,N]` class matrix |
| Clean labels in every batch | `src/data/batching/batcher.py` collates `charges [B,N]` (long) and `bonds [B,N,N]` (long) alongside `coords`, `atom_types`, `atom_mask`, `pair_mask` | **The labels Phase 5 needs already flow.** No data-layer change, and no `.smol` regeneration |
| Model config fields | `src/models/egnn.py` `EGNNConfig`: `charge_feature_dim=3`, `bond_feature_dim=5`, `charge_classes=3`, `bond_classes=5` | Already serialized into every checkpoint |
| Model inputs and all four outputs | `VanillaEgnnGenerator.predict` accepts `charge_features`/`bond_features`, rejects asymmetric bond input (`allclose(b, b.transpose(1,2))`), adds `self.charge_input(charge_features)` to the node state, projects bonds through `self.edge_input`, re-symmetrizes the latent edge state every layer (`0.5*(e + e.transpose(1,2))`), and returns `ModelPrediction(coord_velocity, atom_logits, charge_logits, bond_logits)` | The heads **already run on every forward call**, so Phase 5 adds no forward cost (§11) |
| Heads | `src/models/heads.py`: `CategoricalPredictionHead` (atoms and charges), `BondPredictionHead` (symmetric pair features `[h_i+h_j, abs(h_i-h_j), e_ij]`, explicit `0.5*(L + L^T)`, masked by `pair_mask`) | Written and tested |
| Symmetry and mask helpers | `src/flows/categorical/base.py`: `upper_pair_mask`, `mirror_upper_triangle` (copy, not average; rejects a mask selecting both `(i,j)` and `(j,i)`), `sample_gumbel` (no randomness on masked-out entries), `project_to_simplex`, `simplex_violation`, `endpoint_margin`, `argmax_decode`, `uniform_state`, `gumbel_start_state` | I1–I4 have their primitives already |
| Field-agnostic path | `src/flows/categorical/gumbel_flow.py` operates on `[..., K]` with a boolean mask (`batch_time` broadcasts `[B]` to any rank), so `interpolate_with_noise`, `marginal_velocity`, `euler_step`, `initial_state` already work on `[B,N,N,K]` bonds with `upper_pair_mask` | No new path mathematics |
| Loss slots | `src/training/losses.py`: `LossWeights.charge`/`.bond`, `LossReport.charge`/`.bond`/`.valid_pairs`, `combine_losses(..., charge=, bond=)`, and `categorical_cross_entropy`'s docstring already instructs passing the upper-triangle mask so each unordered pair counts once | I6's machinery exists |
| Margin reporting | `src/evaluation/categorical_metrics.py`: `margin_summary` (quantiles, minimum, near-ties below a tolerance) | Reuse per field for I12 |

### 4.2 The actual gaps

| Gap | File | What is missing |
| --- | --- | --- |
| Path | `src/flows/joint_path.py` | `joint_model_state()` hardcodes `charge_features=None` and `bond_features = zeros(B,N,N,5)`; `JointCoordinateAtomPath.sample` builds coordinate and atom fields only; `NoisyMolecularBatch` has no charge/bond labels |
| Objective | `src/training/objectives.py` | `JointCoordinateAtomObjective` has `terms = ("coord","atom")` and `streams = ("coordinate","gumbel")` |
| Sampler | `src/flows/sampler.py` | `sample_molecules` integrates coordinates and atoms only; `GeneratedBatch.charges`/`.bonds` are `None` placeholders; diagnostics are single-field scalars |
| Training CLI | `scripts/train_joint_baseline.py` | `--coord-weight`/`--atom-weight` only |
| Trainer seeds | `src/training/trainer.py` | `TrainingConfig` has `gumbel_seed`/`validation_gumbel_seed` only (§8) |
| Evaluation | `scripts/evaluate_joint.py`, `src/evaluation/` | No charge/bond distributions, no per-field margins, neutral-only stability |

## 5. Measured class statistics

**Measured directly from the `.smol` splits** for this plan; not previously
recorded in any `md/`. These drive §6 and §7.

### 5.1 Train split (96,663 molecules, 1,743,172 atoms, 15,266,908 valid unordered pairs)

Formal charges, over all real atoms:

| Class | Value | Frequency (train) | Frequency (val) |
| --- | --- | --- | --- |
| `1` | `0` (neutral) | 98.539% | 98.568% |
| `2` | `+1` | 1.073% | 1.036% |
| `0` | `-1` | 0.388% | 0.396% |

Charged atoms by element and charge (measured counts):

| `(Z, q)` | Count | | `(Z, q)` | Count |
| --- | --- | --- | --- | --- |
| N⁺ | 15,612 | | C⁻ | 564 |
| N⁻ | 5,953 | | O⁻ | 246 |
| C⁺ | 3,086 | | **total charged** | **25,461** |

*Computed consistency check:* 1.073% + 0.388% of 1,743,172 = 25,462, and the
`+1`/`-1` subtotals (18,698 / 6,763) match the fractions (18,704 / 6,764) to
within rounding. The two measurements are independent and agree.

Bond classes, over all valid `i < j` pairs:

| Class | Name | All pairs | Bonded pairs only (computed) | Count (computed) |
| --- | --- | --- | --- | --- |
| `0` | `NO_BOND` | 88.200% | — | ≈ 13.47 M |
| `1` | `SINGLE` | 10.685% | 90.53% | ≈ 1.63 M |
| `2` | `DOUBLE` | 0.380% | 3.22% | ≈ 58 k |
| `3` | `TRIPLE` | 0.179% | 1.52% | ≈ 27 k |
| `4` | `AROMATIC` | 0.558% | 4.73% | ≈ 85 k |

Molecule-level incidence (measured): **21.2%** of molecules contain at least one
charged atom, **16.2%** contain an aromatic bond, **24.7%** contain a triple bond.

Validation matches train to roughly three decimals on every class (charges
98.568 / 1.036 / 0.396; `NO_BOND` 88.20%), so the splits are distributionally
consistent and validation-based selection is not measuring a split shift.

*Computed shape facts:* 18.03 atoms and 157.9 valid unordered pairs per molecule,
so pairs outnumber atoms about 8.8 : 1; ≈ 18.6 bonded pairs per molecule.

### 5.2 What the statistics imply

1. **Charge is a rare-event problem concentrated on nitrogen.** Combining the
   measured charged-atom counts with the training N frequency of 0.057
   (`PHASE4_SAMPLE_QUALITY.md` §4.2) gives ≈ 99.4 k nitrogen atoms, so
   *computed:* ≈ 15.7% of nitrogens are N⁺ and ≈ 6.0% are N⁻ — about **22% of
   all nitrogen atoms are charged**, against ≈ 0.2% of carbons and ≈ 0.2% of
   oxygens. A charge head that predicts "neutral unless nitrogen" captures
   almost all of the signal. This also means charge accuracy is nearly
   uninformative (a constant-neutral head scores 98.5%), and that the N⁺/N⁻
   split is the quantity worth reporting.
2. **The bond field is 88% `NO_BOND`.** Two distinct failure modes follow, and
   they need different diagnostics:
   - *Accuracy is unusable:* a constant-`NO_BOND` head scores 88.2%.
   - *Cross-entropy is harder to game but still misleading:* a constant
     `NO_BOND` **one-hot** head has infinite CE, so CE does punish ignoring
     bonds. But a head that predicts the **marginal** distribution plateaus at
     a finite 0.411 nats (§6) while its argmax is `NO_BOND` for every pair, so
     it decodes to a molecule with no bonds at all. This is the precise version
     of "a bond head can score well while predicting almost no bonds": the term
     value looks small, and the decoded graph is empty.
   - Therefore the Phase 5 bond diagnostics must be **class-resolved**: per-class
     recall and precision at several `t`, bonded-pairs-only CE, macro-averaged
     (balanced) CE, and the generated bond-class distribution against training
     over the same upper-triangle denominator. The term value alone decides
     nothing.
3. **Aromatic bonds are rare but concentrated** (0.558% of pairs, yet 16.2% of
   molecules). They are also the only bond class with a Phase 6 consequence
   beyond its own accuracy: an aromatic bond that is not part of a valid ring is
   a guaranteed RDKit sanitization failure, and the spec forbids repairing it
   (see `PHASE6_PLAN.md` §4).

## 6. Per-field loss floors and reference values

The spec (categorical-path property 2) requires each categorical term to be
logged against its label-noise floor, and notes the floors differ by `K`.

**Specified / computed exactly.** Under Eq. 9 the ranking of `x_t` is the ranking
of `e_k + g/beta`, so `P(argmax x_t = k) = exp(beta)/(exp(beta)+K-1)`, constant
in `t`:

| Field | `K` | Target-win rate at `beta=2` | Monte-Carlo check (spec, 200k draws) |
| --- | --- | --- | --- |
| Atom type | 5 | **0.6488** | 0.6484 |
| Charge | 3 | **0.7870** | 0.7867 |
| Bond | 5 | **0.6488** | 0.6484 |

So on roughly a third of atom and bond variables (and a fifth of charge
variables) the input's largest entry is *not* the clean class, and the denoiser
must use molecular context. This is the paper's intended label noise, and it is
why each term plateaus above zero.

**Context-free reference values** (computed here from §5.1 by pooled-frequency
entropy, in nats). These are *not* the floors — a context-using denoiser beats
them, and the true floor `H(k | x_t, context)` is not analytically available (the
spec says to estimate it on the synthetic cases where the posterior is
computable). They are the value a model that ignores everything achieves, so a
term sitting at this number means the head has learned nothing:

| Field | `K` | Pooled-marginal CE | Measured reference |
| --- | --- | --- | --- |
| Atom type | 5 | 1.106 | **measured** in `PHASE4_SAMPLE_QUALITY.md` §4.2; the trained Phase 4 head reaches 0.389 |
| Charge | 3 | **0.085** (computed) | none yet |
| Bond | 5 | **0.411** (computed, all valid `i<j` pairs) | none yet |
| Bond, bonded pairs only | 4 | **0.409** (computed) | numerically close to the row above; not the same quantity |

The project's reduction is per-molecule-first-then-mean, while these entropies
are pooled over all variables, so the logged terms will differ slightly from
them even for a marginal predictor. Treat them as references to one or two
decimals, not as exact predictions.

**The charge number is the one to watch.** At 0.085 nats the charge term starts
near a value that looks converged, contributes a negligible gradient next to
`L_coord ≈ 1.0` and `L_atom ≈ 1.1`, and is fully achievable by a head that always
answers neutral. **Do not read a low charge term as success**; read per-class
recall on `+1` and `-1`, and the N⁺/N⁻ counts.

## 7. Loss weighting

`L_total = w_coord L_coord + w_atom L_atom + w_charge L_charge + w_bond L_bond`
(`combine_losses` already implements this).

**The spec is directive here and this plan follows it:** "Do not guess final
weights or hide class imbalance. Begin with logged unweighted terms and
class-frequency diagnostics; select and record weights using training/validation
behavior only." So:

**Run 1 (the Phase 5 baseline): all weights 1.0.** `LossWeights()` already
defaults to that. The run logs the four unweighted terms, `valid_atoms`,
`valid_pairs`, the per-field target-win rates and context-free references of §6,
and the class-resolved diagnostics of §5.2 point 2. This is a recorded
measurement, not a tuning attempt.

**Run 2 (conditional, one recorded change): only if run 1's class-resolved
diagnostics show collapse.** Collapse means, concretely: generated bond-class
distribution with `SINGLE+DOUBLE+TRIPLE+AROMATIC` far below the training 11.8%
of pairs, or `+1`/`-1` charge recall near zero, while the term values look small.
In that case the **recommended single candidate is SemlaFlow's relative
weighting, bond : atom = 5 : 1**, i.e. `w_coord=1.0, w_atom=0.2, w_charge=1.0,
w_bond=1.0` (`semla-flow/semlaflow/train.py:37-39` uses type 0.2, bond 1.0,
charge 1.0 on this dataset). Recommended because it is an existing, external
precedent for the same dataset and the same four fields rather than a number
invented here, and because it changes exactly one group of settings, as the spec
requires. Selection is on fixed-RNG validation behaviour only, and per **I13**
the comparison is on the unweighted per-field terms, never on `total`.

**Two things this plan explicitly declines to do:**

- **Do not equalize the fields by inverse entropy.** The computed weights would
  be ≈ 0.90 (atom), ≈ 11.8 (charge), ≈ 2.4 (bond). Charge's low entropy reflects
  genuine rarity, not easiness; a weight of ~12 on 1.5% of atoms amplifies label
  noise and would be a guess dressed up as a derivation. Recorded here so the
  option is visibly rejected rather than overlooked.
- **Do not add class weights inside the bond cross-entropy in Phase 5.** Term
  weights address *between-field* imbalance; the 88% `NO_BOND` problem is
  *within-field*, and a term weight cannot touch it. Class weighting or a
  valence-aware objective **is** the right tool for it, and the spec classes it
  as "a separately reported change" — it departs from Eq. 11, which is the
  paper's exact NLL. It belongs after Phase 5's unweighted baseline exists, as
  its own recorded experiment, and `PHASE6_PLAN.md` §9 lists it.

## 8. RNG streams: recommendation

The spec requires separate named streams with derived deterministic seeds, and
`src/training/trainer.py` already builds generators generically from
`objective.streams` plus a seed mapping (`_stream_generators`), saving and
restoring their states on resume. The open choice is one `gumbel` stream for all
three categorical fields, or one per field.

**Recommendation: keep the existing `gumbel` stream as the atom stream and add
two new ones, `charge_gumbel` and `bond_gumbel`.** Reasons, in order of weight:

1. **Field-independent noise makes comparisons paired and ablations
   attributable.** With separate streams, the atom Gumbel draws at a given root
   seed are *bitwise identical* to Phase 4's, for every batch, so the Phase 5 vs
   Phase 4 atom and coordinate comparison is paired rather than merely
   same-distribution. With one shared stream in a fixed draw order, only the
   first batch would match. The same property makes "charges off, bonds on"
   ablations clean.
2. **No rename, so nothing existing breaks.** `gumbel` keeps its name, meaning
   and seed offset; Phase 4 checkpoints resume unaffected.
3. Cost is small and local: four new `TrainingConfig` fields and their resolution
   rules.

Concretely in `src/training/trainer.py` `TrainingConfig`:

| New field | Resolved default | Must stay distinct from |
| --- | --- | --- |
| `charge_gumbel_seed` | `seed + 601` | `+101` coordinate, `+211` data order, `+307` augmentation, `+401` gumbel |
| `bond_gumbel_seed` | `seed + 701` | the above |
| `validation_charge_gumbel_seed` | `resolved_validation_seed + 607` | `+503` validation gumbel |
| `validation_bond_gumbel_seed` | `resolved_validation_seed + 709` | the above |

`training_stream_seeds()` and `validation_stream_seeds()` gain the two new keys;
`to_dict()` records all resolved values; the existing distinct-seed check in
`__post_init__` then covers them automatically.

**Consequence to record, not to work around:** `_check_resume_objective` compares
every non-descriptive key of `objective.metadata()`, so a Phase 5 checkpoint
cannot resume a Phase 4 run and vice versa — the objective name, `loss_terms`
and `loss_weights` all differ. That is correct behaviour (it is what stopped a
silent capacity change in Phase 4) and it means **Phase 5 starts a fresh
checkpoint directory**, not a warm start from `coord_atom_*`. A warm start would
also inherit a decayed cosine schedule, which `jobs/joint_train_scaled.slurm`'s
header already explains is not the same experiment.

## 9. File-by-file changes

### 9.1 `src/flows/joint_path.py`

- `joint_model_state(...)`: add optional keyword-only `charge_features: Tensor |
  None = None` and `bond_features: Tensor | None = None`. When omitted, behaviour
  is **exactly** today's (`charge_features=None`, zero bond placeholder), so
  Phase 4 paths, the Phase 4 sampler and `tests/test_joint_path.py` are
  untouched. When given, validate shapes `[B,N,3]` / `[B,N,N,5]`, assert bitwise
  bond symmetry (**I1**) and zero diagonal/padding (**I3**) before building the
  `ModelState`.
- `NoisyMolecularBatch`: add `charge_labels: Tensor | None = None`,
  `bond_labels: Tensor | None = None`, `upper_mask: Tensor | None = None`
  (the canonical `i<j` mask the objective must use for the bond term, computed
  once in the path so the objective cannot disagree with it).
- **New** `class JointMolecularPath` beside the existing `JointCoordinateAtomPath`
  (which stays, so Phase 4 remains reproducible). It owns one
  `CoordinateFlow` and one `GumbelSoftmaxPath` (one config, **I9**) and its
  `sample(coords, atom_types, charges, bonds, atom_mask, atom_counts, pair_mask,
  *, coordinate_generator, gumbel_generator, charge_generator, bond_generator,
  time=None)` draws, in this fixed and documented order:
  1. `time` then coordinate noise from the coordinate stream (unchanged order, so
     the coordinate draw matches the coordinate-only objective draw for draw, as
     `tests/test_joint_path.py` already asserts);
  2. atom Gumbel noise from `gumbel_generator` — unchanged, hence bitwise
     identical to Phase 4;
  3. charge Gumbel noise from `charge_generator`, `sample_gumbel(atom_mask, 3)`;
  4. bond Gumbel noise from `bond_generator`, `sample_gumbel(upper, 5)` where
     `upper = upper_pair_mask(pair_mask)` — **drawn on the upper triangle only**
     (**I2**), then `interpolate_with_noise(bond_labels, g, time, upper)` and
     `mirror_upper_triangle(state, upper)` (**I1**, a copy so the slots are
     bitwise equal).
- Module constants: add `CHARGE_CLASSES = 3`, `BOND_CLASSES = 5` (reuse
  `BOND_FEATURE_DIM`), and export the new names in `__all__`.

### 9.2 `src/training/objectives.py`

- `PreparedBatch`: add `charges: Tensor | None = None`, `bonds: Tensor | None = None`.
- **New** `class JointMolecularObjective` (keep `JointCoordinateAtomObjective`):
  - `name = "joint_coordinate_atom_charge_bond"`,
    `streams = ("coordinate", "gumbel", "charge_gumbel", "bond_gumbel")`,
    `terms = ("coord", "atom", "charge", "bond")`.
  - `prepare_batch` additionally requires `charges` and `bonds`, moves them to
    the device as `long`, validates `charges` on real atoms in `[0,3)` (**I8**)
    and `bonds` on valid pairs in `[0,5)`, and asserts the **clean label matrix**
    is symmetric on valid pairs (the batcher densifies symmetrically, so a
    failure means a data-layer regression, which is worth catching at the
    boundary).
  - `loss` builds the path draw, calls the model once, pulls all four prediction
    fields through `_prediction_field` (shapes `[B,N,3]`, `[B,N,5]`, `[B,N,3]`,
    `[B,N,N,5]`), asserts bond-logit symmetry (**I5**), and computes
    `charge = categorical_cross_entropy(charge_logits, charge_labels, mask=atom_mask)`
    and `bond = categorical_cross_entropy(bond_logits, bond_labels, mask=upper)`
    — the upper-triangle mask is what makes **I6** hold, and
    `categorical_cross_entropy`'s docstring already specifies it. Pass
    `valid_pairs=int(upper.sum())` to `combine_losses`.
  - `metadata()` records `loss_terms`, `loss_weights`, both path configs, the
    new `rng_streams` descriptions, and a `categorical_inputs` string stating
    that charge and bond features are Eq. 9 states with no clean labels. Per §8
    this metadata is what makes a cross-phase resume fail loudly.

### 9.3 `src/flows/sampler.py`

- `JointSamplerConfig`: add `categorical_fields: tuple[str, ...] = ("atom",)`,
  validated against `{"atom","charge","bond"}` with `"atom"` required. The
  default reproduces Phase 4 exactly; Phase 5 runs pass
  `("atom","charge","bond")`. Include it in `to_dict()`.
- **Guardrail (new, important):** `sample_molecules` must refuse to integrate a
  field the checkpoint did not train. The caller (`scripts/evaluate_joint.py`)
  reads `loss_terms` from the checkpoint metadata and passes it; the sampler
  raises a clear error on a mismatch. Without this, sampling bonds from a
  Phase 4 checkpoint silently integrates an untrained head and produces
  confident garbage.
- `GeneratedBatch`: fill `charges [B,N]` and `bonds [B,N,N]` (long, `0` on
  padding and on the bond diagonal, **I11**); add `charge_state [B,N,3]`,
  `bond_state [B,N,N,5]`, `charge_margin [B,N]`, `bond_margin [B,N,N]`
  (upper-triangle entries meaningful), and a `per_field: dict[str, dict]` of the
  **I12** diagnostics. Keep the existing flat atom scalars so Phase 4 reports
  and `tests/test_joint_sampler.py` keep working; `diagnostics()` gains the
  `per_field` block plus `max_bond_asymmetry` (expected exactly `0.0`).
- The step loop gains, per step, for each enabled field: `softmax(logits)`,
  `path.euler_step(state, probs, time, dt, mask)` with `mask = atom_mask` for
  charges and `mask = upper` for bonds, then `mirror_upper_triangle` for bonds
  immediately after the update (**I1**, **I4**). Assert after every step: bitwise
  bond symmetry, zero diagonal/padding, tangency, simplex membership.
- Initialization: `path.initial_state(upper, 5, ...)` then mirror, so each
  unordered pair is started once from a single draw (**I2**), with `init` taken
  from the one `GumbelPathConfig` (**I9**).
- Decode: `argmax_decode` per field, bonds decoded on the upper triangle then
  mirrored to an integer matrix, so a decoded bond can never disagree between
  `(i,j)` and `(j,i)`.

### 9.4 `scripts/train_joint_baseline.py`

- Add `--charge-weight` and `--bond-weight` (default `1.0`) and build
  `LossWeights(coord=..., atom=..., charge=..., bond=...)`.
- Add `--fields {coord-atom,all}` (default `coord-atom`) selecting
  `JointCoordinateAtomObjective` or `JointMolecularObjective`, so every existing
  recipe, checkpoint and test is unaffected by the new code path.
- At startup, print the measured training class frequencies for all three
  categorical fields and the §6 reference values next to them, and record them
  in `run_metadata` — the spec asks for class-frequency diagnostics alongside
  the unweighted terms, and having them in the log is what makes a plateau
  readable without re-deriving §5.
- Per-epoch logging gains `charge=` and `bond=` terms and `valid_pairs`.

### 9.5 Trainer

`src/training/trainer.py`: the four new seed fields of §8 and their inclusion in
`training_stream_seeds()`, `validation_stream_seeds()` and `to_dict()`. Nothing
else — `_stream_generators`, RNG save/restore, `_check_resume_objective` and
`_check_resume_model` are already generic.

## 10. Tests

House convention: one `tests/test_<topic>.py` per topic, `unittest.TestCase`
classes grouped by subject, test names as sentences
(`test_padded_width_does_not_shift_the_gumbel_stream`). New tests follow it.

### 10.1 New file: `tests/test_bond_symmetry.py`

The symmetry invariant is cross-cutting (path → model → loss → sampler →
decode), so it gets one file that follows a single batch end to end. Classes and
the invariants they pin:

| Class | Tests | Invariant |
| --- | --- | --- |
| `BondPathSymmetryTests` | bitwise equality of the two directed slots after construction; exactly one Gumbel draw per `i<j` (same state from the same seed whether or not the lower triangle is present); padded width does not shift the bond stream; diagonal and invalid pairs are exactly zero; the state is never the one-hot of the label | I1, I2, I3, I10 |
| `BondVelocityMirrorTests` | velocity computed on `upper` then mirrored equals `max abs(u - u^T) == 0`; the reverse slot is not independently projected (a hand-made asymmetric input is rejected) | I4 |
| `BondLogitSymmetryTests` | model bond logits satisfy `allclose(L, L^T)`; a deliberately asymmetrized logit tensor is rejected before loss | I5 |
| `BondLossDenominatorTests` | `valid_pairs == upper.sum()`; a 2-atom molecule contributes exactly one pair term; a 1-atom molecule contributes none; the diagonal label `0` never enters the term | I6, I7 |
| `BondSamplerSymmetryTests` | symmetry and zero diagonal/padding after **every** Euler step (not only at the end); decoded integer matrix symmetric with `0` diagonal; identical output from identical seed and generator | I1, I3, I11 |

### 10.2 Extensions to existing files

| File | New classes / tests |
| --- | --- |
| `tests/test_joint_path.py` | `JointMolecularPathTests`: field shapes/dtypes; charge and bond simplex membership; **atom Gumbel draws bitwise identical to `JointCoordinateAtomPath` at the same seed** (the §8 pairing claim, and the test that would catch a stream regression); the four streams are mutually independent; `charge_labels`/`bond_labels`/`upper_mask` populated; `joint_model_state` validates the new arguments and still defaults to the Phase 4 state |
| `tests/test_joint_path.py` | `JointMolecularObjectiveTests`: `terms`/`streams` values; the loss is the weighted sum of four logged terms; `prepare_batch` rejects out-of-range charges and bonds and asymmetric clean bond labels; `metadata()` records `loss_terms`, weights and the stream descriptions |
| `tests/test_joint_sampler.py` | `JointMolecularSamplerTests`: `charges`/`bonds` populated with correct shapes and padding; per-field diagnostics present and tangency within `1e-6`; `max_bond_asymmetry == 0.0`; both `init` values run; **refusal to sample a field the checkpoint did not train**; `categorical_fields=("atom",)` reproduces the Phase 4 output exactly at the same seed |
| `tests/test_joint_trainer.py` | the four new seeds resolve distinctly, are recorded in `to_dict()`, and are saved/restored on resume; a resume across differing `loss_terms` or `loss_weights` is refused with a message naming the field; a two-step smoke train with all four terms runs and checkpoints |
| `tests/test_gumbel_flow.py` | charge-shaped (`K=3`) and bond-shaped (`[B,N,N,K]` on `upper`) recovery of a known law, closing `GUMBEL_SAMPLER_INITIALIZATION.md` open item 5, for **both** `init` values; target-win rate 0.7870 for `K=3` |
| `tests/test_stability_metrics.py` | `ChargeAwareStabilityTests` (§12.2): N⁺ with four bonds is stable under the charge-aware table and unstable under the neutral table; the neutral variant's numbers are unchanged; both variants are returned together; the charge-aware variants raise when `charges` is not supplied |
| `tests/test_categorical_metrics.py` | bond class counts over the upper-triangle denominator only; bonded-pairs-only renormalization; `margin_summary` applied to charge and bond margins |

### 10.3 Must keep passing

All 151 existing tests, unchanged. The design above is deliberately additive for
that reason: `joint_model_state`'s new arguments default to the Phase 4 values,
`JointCoordinateAtomPath` and `JointCoordinateAtomObjective` are untouched, the
`gumbel` stream keeps its name and seed, and `JointSamplerConfig.categorical_fields`
defaults to `("atom",)`. The spec's acceptance lines that Phase 5 newly satisfies
are the bond-symmetry/denominator line and the per-field margin-distribution
line; the rest must not regress.

## 11. Slurm jobs

The user submits these; none is run from the laptop. Existing jobs show the
conventions to reuse: `-A naiss2026-3-466-gpu`, `-p gpu`, `--gpus=1`,
`--cpus-per-task=8`, `PROJECT_DIR=/nobackup/proj/flash/azizpour-group-alvis/personal/bettoni/RMSW-molecular-generation`,
`module load GPU/PyTorch/2.9.1-CUDA-12.9.1-eb` then `source .venv/bin/activate`,
`set -euo pipefail`, env-var settings so one file covers a grid.

| Job | Status | What it does | Produces | Expected time |
| --- | --- | --- | --- | --- |
| `jobs/joint_overfit_check.slurm` | **exists, unchanged** | the `EVAL_ONLY=1` re-score ran 2026-11-26 and was inconclusive (§2); retry `MOLECULES=32 STEPS=50000` | `outputs/phase4/joint_overfit_32_subset_eval.json` | ≈ 30 min |
| `jobs/joint_train_full.slurm` | **written 2026-11-26**; defaults to the G1 proposal (9/256, 93,750 steps, batch 32, LR 1e-4, weights 1.0); refuses non-default weights without an explicit `NAME` | Phase 5 training with `--fields all`. Env: `NAME`, `STEPS`, `LAYERS`, `HIDDEN`, `BATCH`, `LR`, `COORD_W`, `ATOM_W`, `CHARGE_W`, `BOND_W`. Resumes from `last.pt`; a fresh `NAME` per capacity, per §8 | `checkpoints/joint/<NAME>/{best,last}.pt`, `logs/joint_full_%j.{out,err}` | **≈ the Phase 4 wall-clock for the same recipe.** Reason: `VanillaEgnnGenerator.predict` *already* computes `charge_logits` and `bond_logits` on every forward call, so Phase 5 adds only path construction and two loss terms, not forward cost. Verify on the first run rather than trusting this. The §6.1 budget run (937,500 steps, 4/128, batch 32) was given a 12 h allocation; request the same |
| `jobs/joint_eval.slurm` | **extended 2026-11-26**: reads the checkpoint's objective, routes Phase 5 to `outputs/phase5/`, time limit 20 min; the extra full-split class count costs ≈ 4 s | pass `--fields all` and the new stability flags when the checkpoint's `loss_terms` include charge and bond; unchanged for Phase 4 checkpoints | `outputs/phase5/<NAME>_eval.json`, `..._samples.pt` | ≈ 10 min for 2,000 samples (Phase 4: 8 s of sampling at 100 steps; validation dominates) |
| `jobs/charge_bond_recovery.slurm` | **not needed** | the `K=3` and bond-shaped synthetic recovery runs of §10.2 are CPU-seconds via `scripts/verify_gumbel_phase3.py`; laptop-legal | `outputs/phase5/gumbel_charge_bond_recovery.json` | seconds |

Before submitting anything: the tiny end-to-end smoke path the spec requires
(`scripts/train_joint_baseline.py --fields all --max-train-molecules 64
--max-validation-molecules 32 --epochs 1`) plus one tiny sample+decode. That is
seconds on the laptop and is explicitly allowed.

Results flow cluster → git → laptop: `logs/`, `outputs/` and `*.pt` are
gitignored and need `git add -f`; copy logs into `logs/phase5/`. Checkpoints
carry optimizer state at ≈ 11 bytes/param, so 4/128 ≈ 12 MB is pushable and
**9/256 ≈ 95 MB must not be pushed** (GitHub's 100 MiB limit).

## 12. Evaluation extensions

### 12.1 Distributions (spec: "Distribution and geometry monitoring")

`src/evaluation/categorical_metrics.py` and `scripts/evaluate_joint.py` gain, all
reported against the §5.1 training references and with the sanitized-output
variant deferred to Phase 6:

- **Charges:** class counts and frequencies over all generated real atoms vs
  train (98.539 / 1.073 / 0.388), total variation, plus the **per-element charge
  breakdown** (N⁺, N⁻, C⁺, C⁻, O⁻ counts) because §5.2 shows that is where the
  mass is, and per-class recall/precision against clean labels on validation
  draws.
- **Bonds, two tables as the spec requires:** (a) all valid unordered pairs
  including `NO_BOND` against 88.200 / 10.685 / 0.380 / 0.179 / 0.558, using the
  **same upper-triangle denominator** as training; (b) bonded pairs only,
  renormalized, against 90.53 / 3.22 / 1.52 / 4.73. Plus bonded pairs per
  molecule against the computed 18.6, and the fraction of molecules containing
  an aromatic or triple bond against 16.2% / 24.7%.
- **Per-field margins:** reuse `margin_summary` for charge and bond endpoint
  margins, reporting the distribution and near-ties below the declared tolerance
  (default `1e-3`), not the mean (**I12**). `GUMBEL_SAMPLER_INITIALIZATION.md`
  records that under `init="gumbel"` the *minimum* margin falls to ~1e-4, so the
  distribution is the informative statistic.
- **Per-field sampler diagnostics:** `SIMPLEXPROJ` activations, max shift,
  tangency, min entry, max sum error, and `max_bond_asymmetry`, each per field.

### 12.2 Charge-aware stability, with the neutral variant retained

`src/evaluation/stability_metrics.py` currently uses **neutral** valences
`VALENCES = (1,4,3,2,1)` with exact equality, which is why real QM9 scores
0.993 atom / 0.952 molecule rather than 1.0: every formally charged atom is
counted unstable. With Phase 5 generating charges, the metric can consult them.

**Proposal, with a deliberate separation of two effects.** SemlaFlow's table
(`semla-flow/semlaflow/util/metrics.py:10-28`, read for reference, to be vendored
with attribution and no SemlaFlow runtime dependency) differs from the current
neutral table in *two* ways at once: it is charge-dependent **and** it is more
permissive on neutral atoms (`C: {0: [3,4]}`, `N: {0: [2,3]}`). Rolling both into
one new number would make the ceiling rise for two reasons that cannot be told
apart. So implement three named variants and report all three:

| Variant | Table | Role |
| --- | --- | --- |
| `neutral` | current `(1,4,3,2,1)`, exact equality, charges ignored | **Unchanged, and the primary table** (decided 2026-11-26, §14 item 9). Keeps `PHASE4_SAMPLE_QUALITY.md` §3's 0.593 / 0.000 and QM9's 0.993 / 0.952 comparable across phases |
| `charge_aware` | exact neutral valences `H1,C4,N3,O2,F1` **plus** charged entries only (`N⁺: 4`, `N⁻: 2`, `O⁺: 3`, `O⁻: 1`, `C⁺: 3`, `C⁻: 3`, `H⁺/H⁻: 0`, `F⁻: 0`, `F⁺` undefined ⇒ unstable) | ~~Recommended primary~~ **secondary** (§12.4: its real-QM9 ceiling is 0.745, not ~1.0). Isolates the charge effect: the only difference from `neutral` is that charged atoms are judged by the formal-charge valence |
| `permissive` | SemlaFlow's `ALLOWED_VALENCIES` restricted to `H,C,N,O,F` | External-reference variant, for comparison with published SemlaFlow numbers |

API: `stability_summary(coords, classes, atom_mask, *, charges=None,
valences="neutral")`, with the charge-aware variants raising a clear error when
`charges is None` (Phase 4 checkpoints cannot produce them). The returned
`convention` string already exists and must name the variant.
`scripts/evaluate_joint.py` reports a `stability` block keyed by variant, and
**the first thing to measure is real QM9 under all three** — that is the check
that the new tables are right, exactly as the 0.993 / 0.952 row was for the
current one.

### 12.3 Two new Phase 5-only checks (dependency-free, no RDKit)

Phase 5 is the first phase where the model predicts bonds *and* charges, which
makes two cheap graph-level checks available before any RDKit work:

1. **Predicted-bond valence consistency.** Sum the predicted bond orders per
   atom (`SINGLE/DOUBLE/TRIPLE` as 1/2/3, `AROMATIC` as 1.5 — state the
   convention, since it is a choice) and compare against the valence allowed for
   that element at its predicted charge. This uses no distances at all, so it
   separates "the bond head is chemically coherent" from "the geometry is
   precise". Report atom-level and molecule-level rates.
2. **Bond/geometry agreement.** Compare the predicted bond matrix against the
   distance-inferred one from `bond_orders(...)`. Agreement says the bond head
   and the coordinate head tell the same story; disagreement localizes the
   problem to one of them. Given `PHASE4_SAMPLE_QUALITY.md` §4.1's σ ≈ 0.08 Å
   diagnosis, low agreement at the Phase 4 geometry quality is the **expected**
   outcome and is not evidence against the bond head.

Both belong in `src/evaluation/stability_metrics.py` (or a sibling
`bond_graph_metrics.py`) and are reported by `scripts/evaluate_joint.py`.

### 12.4 Measured: calibration on real QM9 — the charge labels are not formal charges

**Date:** 2026-11-26. 5,000 training molecules (seeded random draw), true atom types,
charges, bonds and geometry, scored with the implemented functions. This is the
first measurement §12.2 asked for, done before any model is involved, so the numbers
are ceilings.

| Check on real QM9 | `neutral` | `charge_aware` | `permissive` |
| --- | --- | --- | --- |
| Distance-based stability, atom / molecule | **0.993 / 0.951** | 0.979 / **0.745** | 0.991 / 0.889 |
| Predicted-bond valence check with the *true* bond labels, atom / molecule | — | 0.976 / 0.656 | 0.989 / 0.856 |

The `neutral` row reproduces §3's 0.993 / 0.952, so the refactored metric is unchanged.
The `charge_aware` row is *lower* than `neutral`, the opposite of what §12.2 expected.
The cause is in the data, not the table:

- **21.8 % of molecules carry a charged atom, and 89.6 % of those have a non-zero net
  charge** (+1: 646, −1: 209, +2: 97, 0: 113 of 1,091). QM9 molecules are neutral, so
  these labels cannot be the formal charges of the real molecules.
- **The charges contradict the dataset's own bond labels.** Charged atoms by
  bond-order sum from the true labels: N⁺ with 3 bonds 581, N⁻ with 2 bonds 333, N⁺
  with 2 bonds 181, C⁺ with 3 bonds 158, and N⁺ with 4 bonds (the formal-charge case)
  only 57. Only 42.8 % of charged atoms are valence-consistent under `charge_aware`.
  99.1 % are consistent under SemlaFlow's `permissive` table, whose source comment ("In
  QM9, N+ seems to be present in the form NH+ and NH2+") shows it was fitted to this
  data. Under the distance-inferred orders, 96.4 % of charged atoms are stable under
  `neutral` and 1.5 % under `charge_aware`.
- **The bonds are fine.** True bond labels against distance-inferred bonds on the same
  molecules: edge precision 0.9996, recall 1.000, order agreement 0.991, and 99.2 % of
  molecules have an identical graph. The charge field is the inconsistent one.
- **RDKit does not catch it.** Building the true molecules with explicit hydrogens,
  3,295 of the 3,348 charged molecules in the first 20,000 sanitize. Examples are
  `C[N+]1CC1` (an N⁺ with three bonds) and `[CH]C#C[N+]`, which are radical cations,
  not QM9 molecules. Sanitization is not correctness here (relevant to
  `PHASE6_PLAN.md` gate G6).
- **The aromatic 1.5 convention** costs the predicted-bond check about 760 atoms per
  5,000 molecules: pyrrole-type N with 4.0 (457) and furan-type O with 3.0 (301). That is
  most of why its `neutral`-atom ceiling is 0.984 rather than 1.

**Consequences.** (1) The charge head learns these labels; reproducing them is
fidelity to the dataset's convention, not chemistry. N⁺ / N⁻ recall measures that
fidelity. (2) `charge_aware` cannot be the primary stability metric with a ceiling "towards 1.0". On
this data its ceiling is 0.745. Default 3 of the four accepted defaults rested on that
premise, so the choice is re-opened as §14 item 9. Nothing is changed in the code:
all three tables are reported side by side, each with its real-QM9 value under
`reference.phase5` in every evaluation report. (3) Every generated-sample number must be
read against its ceiling in this table.

### 12.5 Measured: the sampler suppresses rare classes even with an exact posterior

**Date:** 2026-11-26. This closes `GUMBEL_SAMPLER_INITIALIZATION.md` open item 5. The
setup is independent variables with a known law, the exact Bayes posterior
(`class_log_likelihood + log law`, no training error, no molecular context), the
`gumbel` start and 100 steps. Runs used both the Phase 3 sampler (`GumbelSoftmaxPath.sample`,
20,000 variables) and the Phase 5 sampler (`sample_molecules`, 400 molecules of 12
atoms, bonds on the upper triangle). The two agree.

| Law (true frequencies) | Generated, `gumbel` start | TV |
| --- | --- | --- |
| charge, QM9-shaped (0.0039 / 0.9854 / 0.0107) | **0 / 1.000 / 0** | 0.015 |
| bond, QM9-shaped (0.882 / 0.107 / 0.0038 / 0.0018 / 0.0056) | 0.921 / 0.079 / **0 / 0 / 0** | 0.039 |
| atom, QM9-shaped (H .544 C .350 N .057 O .078 F .002) | .581 / .370 / **.014 / .035 / 0** | 0.072 |
| charge, balanced (0.2 / 0.5 / 0.3) | 0.155 / 0.556 / 0.290 | 0.056 |
| bond, balanced (0.4 / 0.3 / 0.15 / 0.1 / 0.05) | 0.460 / 0.330 / 0.134 / 0.066 / **0.010** | 0.090 |

1,000 steps give the same numbers, so this is not discretization. The `uniform` start
collapses to the law's argmax in every case, as Phase 3 found. The marginal field
(Eq. 12) is a replicator equation, so with a context-free posterior it amplifies the
majority class. A class at about 1 % or below does not survive; a class at 5 % comes out
at a fifth of its frequency.

**Consequences.** (1) Generated charge and rare-bond frequencies must be read against
this baseline. A trained head beats it only by being confident from molecular context,
so "few charged atoms generated" is partly the sampler. The class-resolved
fixed-draw recall in `validation_losses.class_resolved` involves no sampler and
isolates the head. (2) **It bears on Phase 4:** the context-free oracle generates N
0.014 and O 0.035. The trained Phase 4 models generate N 0.034 and O 0.050–0.055
(`PHASE4_SAMPLE_QUALITY.md` §9.4), so context recovers part of the deficit but not all
of it. The heteroatom under-generation defect has a sampler component. Pinned by
`tests/test_gumbel_flow.py::ChargeAndBondRecoveryTests`.

## 13. Sequencing and gates

| Gate | What must be true | What measures it | Blocks |
| --- | --- | --- | --- |
| **G0** | The Phase 4 overfit re-score says path, objective and sampler are sound | `EVAL_ONLY=1 sbatch jobs/joint_overfit_check.slurm`, read by §2's table: late-`t` coordinate loss vs 0.623 / 0.453 and stability vs the subset reference 0.989 / 0.961 | Phase 5 **implementation** |
| **G1** | The Phase 4 recipe is chosen, so Phase 5 has a same-recipe baseline | `jobs/joint_eval.slurm` on jobs 5721103 (budget 4/128, 937,500 steps) and 5722133 (capacity 9/256): atom stability, molecule stability, C-H IQR | Phase 5 **training run** (not the code) |
| **G2** | Implementation is correct locally | 151 existing tests plus §10's new ones pass; the tiny smoke train/sample/decode path runs | cluster submission |
| **G3** | The Phase 5 run did not damage what worked and the new heads learned something | unweighted per-field validation terms vs §6's references (**I13**); coordinate and atom terms vs the same-recipe Phase 4 baseline; class-resolved bond and charge diagnostics (§5.2, §12.1); the three stability variants on QM9 and on samples | the weighting decision, and Phase 6 |
| **G4** | Weighting is needed | only if G3 shows collapse per §7's definition; then the single recorded change `w_atom=0.2`, selected on fixed-RNG validation | a second training run |

**Gate status, 2026-11-26.** G0 is inconclusive a second time. Implementation went ahead
at the user's discretion, on the grounds in §2. The `MOLECULES=32` retry is still owed
before the training run. G1 is measured, and capacity 9/256 at 93,750 steps is proposed,
awaiting the user's confirmation. G2 status is in the header.

Within G2, implementation order follows the spec's "Order of extension" and
keeps each step independently testable: path (§9.1) → objective (§9.2) → trainer
seeds (§9.5) → sampler (§9.3) → CLI (§9.4) → evaluation (§12). Bonds are the
hard part and charges are nearly free, so doing **charges first** gets the
four-term objective and the new streams exercised end to end before the symmetry
machinery lands.

## 14. Open items and decisions needed from the user

1. ~~**Gate G0 must be run before implementation starts.**~~ Ran 2026-11-26 and came
   back inconclusive (§2). Implementation proceeded at the user's discretion. Still
   owed before the training run: `MOLECULES=32 STEPS=50000 sbatch
   jobs/joint_overfit_check.slurm`.
2. ~~**Gate G1: confirm capacity 9/256 at 93,750 steps**~~ **Confirmed by the user
   2026-11-26.** The Phase 5 recipe is 9 layers / 256 hidden, 93,750 steps, batch 32,
   LR 1e-4, all loss weights 1.0, which is what `jobs/joint_train_full.slurm` runs with
   no environment overrides. Same-recipe Phase 4 baseline:
   `checkpoints/joint/coord_atom_L9H256_3M/best.pt`. 9/256 checkpoints are about 95 MB:
   do not push them.
3. **RNG streams (§8): confirm the recommendation** of keeping `gumbel` for atoms
   and adding `charge_gumbel` and `bond_gumbel`. It is a one-way door in the
   sense that checkpoints record the stream layout, so changing it later
   invalidates resume compatibility within Phase 5.
4. **Loss weighting (§7): confirm that run 1 is unweighted** and that the single
   conditional candidate is `w_atom = 0.2` (SemlaFlow's bond : atom = 5 : 1). The
   alternative the plan rejects — inverse-entropy equalization — is recorded so
   the rejection is visible.
5. **The `AROMATIC` bond-order convention for §12.3** (1.5 is proposed) is a
   choice, not a specified value. It affects only the new valence-consistency
   check, not the loss or the path.
6. **Phase 5 will not fix the geometry problem** (§1). The G1 scale runs left the
   effective coordinate error at ≈ 0.06–0.07 Å (`PHASE4_SAMPLE_QUALITY.md` §9.3),
   down from 0.08 Å, so Phase 5's samples will still score a few percent molecule
   stability. Judge the new heads by §12's class-resolved diagnostics, not by
   stability. The polar-hydrogen defect survived the scale-up (§9.4), so
   §4.3's question (the non-one-hot categorical state at `t=1` as a precision
   ceiling) is now live. Phase 5 makes it *measurable* per field via the endpoint
   margins of §12.1, but does not answer it.
7. **`GUMBEL_SAMPLER_INITIALIZATION.md` open item 5** ("charges and bonds are
   unexercised") is closed by §10.2's `K=3` and bond-shaped recovery tests. Open
   item 4 of that document — `outputs/` being gitignored, so cited JSON is not
   recoverable from a fresh clone — applies unchanged to Phase 5's artifacts and
   still needs a decision (force-add, or keep results somewhere tracked).
8. ~~**RDKit is not installed**~~ RDKit 2025.09.2 is now in `.venv` and pinned in
   `requirements.txt`, which resolves [`PHASE6_PLAN.md`](PHASE6_PLAN.md) §2's
   blocking decision. Phase 5 still does not use it: everything in §12 is
   dependency-free by construction, so Phase 4 and Phase 5 numbers stay comparable.
9. ~~**New, from §12.4: which stability table is primary**~~ **Decided 2026-11-26: the
   user chose (a), `neutral` stays primary.** Accepted default 3 is amended: `neutral`
   leads every write-up, `charge_aware` and `permissive` are reported beside it, each
   quoted against its real-QM9 ceiling from §12.4 (0.951 / 0.745 / 0.889). `neutral`
   also keeps Phase 4's 0.593/0.000 and §9's 0.73/0.02 directly comparable, which was
   the original reason for retaining it. The provenance of the charge labels is still
   worth one look before Phase 6, as a separate data question. Original wording:
   accepted default 3 made `charge_aware` primary on the premise that it
   raises the real-QM9 ceiling towards 1.0. Measured, it lowers it to 0.745, because
   most charge labels in these `.smol` files are not formal charges. Options:
   (a) keep `neutral` primary, the only table whose real-QM9 ceiling (0.951) is near
   the published one, and report the other two beside it;
   (b) make `permissive` primary (ceiling 0.889, comparable with SemlaFlow's numbers,
   but fitted to this data);
   (c) keep `charge_aware` primary and always quote it against its 0.745 ceiling.
   Recommendation: **(a)**. Every report contains all three regardless, so the choice
   only decides which one the write-ups lead with. Separately, the provenance of the
   charge labels (SemlaFlow's QM9 preprocessing) is worth one look before Phase 6. A
   cleaner set of charges, for example re-derived with RDKit from the bonds, would be a
   data change and a separate experiment.
10. **New, from §12.5: rare classes and the sampler.** Not a decision yet, a reading
   rule: generated charge, rare-bond and heteroatom frequencies are bounded by the
   sampler as well as by the heads. If Phase 5's class-resolved fixed-draw recall is
   good but generated frequencies are low, the next lever is the sampler (start or
   field), not the loss weights.

## 15. Implementation record (2026-11-26)

Built as specified in §8–§12, additively:

| Plan section | Implemented in |
| --- | --- |
| §8 streams | `TrainingConfig.charge_gumbel_seed` (`seed+601`), `bond_gumbel_seed` (`+701`), `validation_charge_gumbel_seed` (`+607`), `validation_bond_gumbel_seed` (`+709`); in both `*_stream_seeds()` and `to_dict()` |
| §9.1 path | `flows/joint_path.py`: `JointMolecularPath`, `CHARGE_CLASSES`, `BOND_CLASSES`, `NoisyMolecularBatch.charge_labels/bond_labels/upper_mask`, `joint_model_state(..., charge_features_t=, bond_features_t=)` |
| §9.2 objective | `training/objectives.py`: `JointMolecularObjective` (`joint_coordinate_atom_charge_bond`) |
| §9.3 sampler | `flows/sampler.py`: `JointSamplerConfig.categorical_fields`, `check_trained_fields`, `sample_molecules(..., charge_generator=, bond_generator=, trained_terms=)`, `GeneratedBatch.charges/bonds/*_state/*_margin/per_field/max_bond_asymmetry` |
| §9.4 CLI | `scripts/train_joint_baseline.py --fields {coord-atom,all} --charge-weight --bond-weight`; startup class statistics in `run_metadata["train_class_statistics"]`; `valid_pairs` in the epoch line |
| §9.5 trainer | `fit_molecular_flow`; `valid_pairs` in epoch results only when bonds are trained |
| §12.1 | `evaluation/categorical_metrics.py`: `bond_class_counts`, `bond_summary`, `bonded_frequencies`, `charge_summary`, `charge_element_breakdown`, `recall_precision`, `entropy`, `upper_valid_pairs` |
| §12.2–12.3 | `evaluation/stability_metrics.py`: `stability_summary(..., charges=, valences=)`, `stability_variants`, `VALENCE_TABLES`, `bond_valence_consistency`, `bond_geometry_agreement` |
| §12 report | `scripts/evaluate_joint.py`: detects the phase from `loss_terms`; class-resolved recall/precision per time group, pooled / bonded-only / class-balanced bond CE, own-state-posterior references for charges and bonds, a `phase5` block per `init`, and `reference.phase5` (real-QM9 ceilings) in every report |
| §10 tests | new `tests/test_bond_symmetry.py` (16); added classes in `test_joint_path.py`, `test_joint_sampler.py`, `test_joint_trainer.py`, `test_gumbel_flow.py`, `test_stability_metrics.py`, `test_categorical_metrics.py` |

**Deviations, both small:** the new `joint_model_state` arguments are named
`charge_features_t` / `bond_features_t`, matching its existing `atom_features_t`
rather than §9.1's `charge_features` / `bond_features`. The sampler guardrail
requires the sampled field set to *equal* the trained one rather than merely be
contained in it. Sampling a Phase 5 model with zero bond placeholders would show it an
input it never trained on, so that direction is refused too.

**Changed existing test:** `test_joint_trainer.py::test_stream_seeds_are_distinct`
pinned the exact stream-seed dict. It now includes the two new streams, and the Phase 4
values (101 / 401, 1,000,003 / 1,000,506) are still pinned unchanged.

**Smoke path (G2), run locally on CPU:** `--fields all --max-train-molecules 64
--max-validation-molecules 32 --epochs 1` with a 2-layer / 32-wide model trains in
about 18 s, mostly split loading. `evaluate_joint.py` on that checkpoint with 24
samples, 5 steps and both starts completes in about 18 s. Maximum bond asymmetry is
0.0 and per-field tangency is ≤ 1.3e-7 in both runs.
