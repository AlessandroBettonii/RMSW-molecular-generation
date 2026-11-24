# Phase 4 — Joint coordinate and atom-type generation

**Status:** implemented and tested. One short local joint training run is complete (§3). The two Phase 4 measurements — the paired coordinate comparison and the both-`init` diversity test — are **pending** the cluster jobs in §4. No local sampling evaluation was run.
**Date:** 2026-11-24
**Scope:** coordinates and atom types only. Charges and bonds are Phase 5; RDKit reconstruction and chemical validity are Phase 6. Nothing here is a claim about chemical validity.

## 1. Questions

Phase 4 of [`EGNN_AND_GUMBEL_IMPLEMENTATION.md`](EGNN_AND_GUMBEL_IMPLEMENTATION.md) asks for:

1. One EGNN that predicts the coordinate velocity and clean atom-type logits from the joint noisy state, with no clean coordinates or labels as inputs.
2. Evidence that joint training does not destabilize either modality.
3. Samples from both `init` values on the same checkpoint, with the generated atom-type distribution and distinct-sample counts for each. This tests whether coordinate and count context alone supply diversity from a `1/K` start (point 6 of the categorical-path section; open item 2 of [`GUMBEL_SAMPLER_INITIALIZATION.md`](GUMBEL_SAMPLER_INITIALIZATION.md)).

## 2. Implementation

| Piece | Where | What it does |
| --- | --- | --- |
| Joint path | `src/flows/joint_path.py` | `JointCoordinateAtomPath.sample` draws one `t ~ U[0,1]` per molecule, builds `x_t = (1-t) z + t x` for coordinates and the Eq. 9 Gumbel-Softmax state for atom types at the same `t`. `joint_model_state` builds the model input used by both training and sampling: noisy coordinates, noisy atom simplex, `charge_features=None`, zero bond placeholders. |
| Objective | `src/training/objectives.py` | `JointCoordinateAtomObjective`: `L_total = w_coord * MSE(coord_velocity, x - z) + w_atom * CE(atom_logits, k)` (Eq. 11), both with the per-molecule-then-over-molecules reduction. `CoordinateObjective` is the Phase 2 objective, moved here unchanged. |
| Loss report | `src/training/losses.py` | `LossWeights` (all `1.0` by default, stored in checkpoints), `LossReport` with `coord`/`atom`/`charge`/`bond`/`total` and valid counts, `combine_losses`. `per_molecule_mse` / `per_molecule_cross_entropy` expose the first reduction stage for time-binned evaluation. |
| Trainer | `src/training/trainer.py` | The loop, validation, checkpointing and resume are objective-generic (`fit`). `fit_coordinate_flow` and `fit_joint_flow` are thin wrappers. Path randomness uses named streams (below); resume refuses a checkpoint whose objective, path config or loss weights differ. |
| Sampler | `src/flows/sampler.py` | `sample_molecules` integrates coordinates and atom types on one grid `t_n = n/N` with one EGNN call per step: `coords <- center(coords + dt v)`, `atoms <- SIMPLEXPROJ(atoms + dt u_theta(atoms; softmax(logits)))`, argmax at `t=1`. `JointSamplerConfig.build` takes the checkpoint's `GumbelPathConfig` and overrides `steps`/`init`; one grid is enforced. Returns `GeneratedBatch` with endpoint states, margins and per-run diagnostics (projection activations, max tangency, simplex errors). |
| Metrics | `src/evaluation/categorical_metrics.py` | Class frequencies and TV, Hill formulas, distinct-sample counts overall and per atom count, endpoint-margin distribution with near-tie counts, and nearest-neighbour distance/type by atom type. |
| Scripts | `scripts/train_joint_baseline.py`, `scripts/evaluate_joint.py` | Training (same bucketing and seeding as the coordinate script) and the Phase 4 report below. |
| Cluster jobs | `jobs/joint_train.slurm`, `jobs/joint_eval.slurm` | Full release-recipe run and its evaluation against the coordinate release checkpoint. |

### RNG streams

| Stream | Seed (default) | Draws |
| --- | --- | --- |
| training `coordinate` | `seed + 101` | time, then coordinate noise — the same order as Phase 2 |
| training `gumbel` | `seed + 401` | Eq. 9 Gumbel noise, one `K`-vector per real atom |
| validation `coordinate` | `seed + 1,000,003` | reseeded every epoch |
| validation `gumbel` | `seed + 1,000,506` | reseeded every epoch |
| sampling coordinate prior | `seed + chunk` | centered Gaussian prior |
| sampling categorical start | `seed + 1,000,000 + chunk` | `init="gumbel"` only; `"uniform"` draws nothing |

Because the Gumbel noise has its own stream, a joint run and a coordinate-only run with the same seed and batch size see **identical times and coordinate noise**, in training and in validation. The coordinate comparison below is therefore paired draw for draw. For the same reason, both sampler starts integrate from identical counts and identical coordinate prior noise, so `gumbel` vs `uniform` is a paired comparison too.

### Verification

- **Phase 2 is unchanged.** Before refactoring the trainer, a short coordinate-only run (64 train / 32 validation molecules, 6 steps) was recorded. After the refactor it gives identical history, identical final weights (SHA-256 of the state dict), identical checkpoint keys and an identical coordinate RNG state. The only checkpoint difference is two added seed fields in `training_config`.
- **Tests** (`tests/test_joint_path.py`, `test_joint_trainer.py`, `test_joint_sampler.py`, `test_categorical_metrics.py`; 39 new, 139 total, all passing):
  - state fields at documented shapes and dtypes, zero padding, atom states on the simplex, Eq. 9 at the shared `t`;
  - the coordinate stream reproduces the coordinate-only draws; the streams are independent; padded width does not shift the Gumbel stream;
  - the input is never a clean one-hot, and even at `t=1` its argmax misses the label for a large fraction of atoms;
  - `total = w_coord * coord + w_atom * atom`;
  - validation is repeatable, and its coordinate term equals the coordinate objective's on the same seeds;
  - checkpoints record the objective, path config, weights and both streams; a split run resumed from `last.pt` reaches the same weights as an uninterrupted run; resume rejects a different objective or path config;
  - sampler outputs are finite, centered, masked and on the simplex for both starts, with tangency below `1e-6`;
  - `uniform` consumes no categorical randomness, and both starts share the coordinate noise;
  - a coordinate-dependent stub denoiser yields diverse atom types from the `1/K` start, while a constant denoiser collapses from both starts (the replicator argument).
- **Smoke path:** 40 steps on 2k molecules, resume to 60 steps, evaluation script end to end (CPU), plus a 12-step MPS run. Smoke weights are useless for measurement, but they show the diagnostics working: the model had not left the marginal (atom CE 1.1365 vs marginal 1.1351), and **both** starts generated all-H molecules — the replicator collapse the plan predicts for an input-insensitive denoiser.

## 3. Local training run (short schedule)

Joint model, `scripts/train_joint_baseline.py`, Apple M2 / MPS, torch 2.3.1, full train and validation splits. Recipe: batch 32, AdamW at LR 1e-4 with 5% linear warmup then cosine decay to 1e-6 over **15,000** optimizer steps (≈4.96 epochs), seed 0, Appendix G.2 Gumbel defaults (`tau_max=10`, `lambda=3`, `beta=2`), weights `w_coord = w_atom = 1`. Checkpoints in `checkpoints/phase4-local/joint_B32_15k/`. Epoch 5 is partial, so it has no validation; `best.pt` is the end of epoch 4 (step 12,092).

Validation uses the fixed streams (19,835 molecules), reseeded every epoch:

| Epoch | Train coord | Train atom CE | Val coord | Val atom CE | Val total |
| --- | --- | --- | --- | --- | --- |
| 1 | 1.2611 | 0.6752 | 1.1643 | 0.4887 | 1.6530 |
| 2 | 1.1377 | 0.4536 | 1.1127 | 0.4409 | 1.5535 |
| 3 | 1.1020 | 0.4342 | 1.0926 | 0.4276 | 1.5202 |
| 4 | 1.0905 | 0.4253 | **1.0875** | **0.4213** | 1.5087 |

What this shows and what it does not:

- **Both terms fall monotonically and stay finite.** There is no sign of one modality degrading the other over training. This is the trend half of "does not destabilize"; the comparison half needs a coordinate-only model at the same budget, which was not run locally.
- **Coordinate loss.** The validation draws are identical to those of the coordinate release checkpoint (same seed, batch size and stream). That checkpoint reached **1.0751** at 93,713 steps, about 6× this budget. The joint model's 1.0875 at 12,092 steps is therefore not a matched comparison. A matched one comes from `jobs/joint_train.slurm` (§4).
- **Atom loss.** On a 300-molecule validation subset, the context-free reference losses measured in the smoke evaluation were **1.135** (marginal: predict training frequencies) and **0.571** (own-state posterior: exact Bayes using only that atom's noisy state). The trained model's **0.421** is below both. Within the precision of a 300-molecule estimate of the references, the atom head is using molecular context. `scripts/evaluate_joint.py` computes all three on the same draws over the full validation split, with a breakdown by `t`.
- **Nothing here measures sample diversity.** No sampling was run on this checkpoint.

## 4. Pending measurements (cluster)

| Job | Produces |
| --- | --- |
| `sbatch jobs/joint_train.slurm` | Joint model with the coordinate **release recipe** (batch 32, LR 1e-4, 93,750 steps, seed 0) → `checkpoints/joint/coord_atom_B32_3M/`. Same seed and batch size mean the same data order, model init, validation batches and validation `(t, z)`. Its validation coordinate loss is therefore paired with the release checkpoint's 1.0751. |
| `sbatch jobs/joint_eval.slurm [joint.pt [coordinate.pt]]` | `outputs/phase4/<run>_eval.json` and samples. Defaults: the job above vs `checkpoints/release/coordinate_baseline_B_batch32_3M_best.pt`; 2,000 samples, 100 steps, both `init` values. |

`jobs/joint_eval.slurm` also accepts the local checkpoint (`checkpoints/phase4-local/joint_B32_15k/best.pt`, after copying it to the cluster). Its coordinate comparison against the release checkpoint would not be budget-matched.

`evaluate_joint.py` reports, for the record that closes Phase 4:

1. **Validation, fixed draws:** joint coordinate MSE vs the coordinate-only model on identical `(t, z)`; atom CE vs the marginal and own-state-posterior references and atom accuracy; all of them per `t` bin. With the training batch size and full split, the overall joint numbers reproduce the checkpoint's own validation metrics, as a consistency check.
2. **Both starts, paired:** identical counts (training prior) and identical coordinate prior noise for `init="gumbel"` and `init="uniform"`. For each start:
   - atom-type frequencies and TV to the training split;
   - distinct compositions and sequences, the within-count modal share (1.0 = every sample of a given size has the same formula) and excess distinct compositions over the number of sizes, all against training molecules with the same count histogram;
   - the endpoint-margin distribution with near-ties below `1e-3`;
   - `SIMPLEXPROJ` activations and max tangency error;
   - geometry vs QM9 (Phase 2 metrics);
   - nearest-neighbour distance and type per atom type (for example how often an H's nearest neighbour is another H; 0 in QM9).

   Across the two starts it also reports the fraction of identical atoms, sequences and compositions.
3. **Geometry of the coordinate-only model** on the same counts and prior noise.

### How to read the diversity result

- If `init="uniform"` gives a within-count modal share near the training reference, and many excess compositions, then the count and coordinate context supply diversity from `1/K`. In that case point 6's original claim held for this model.
- If `"uniform"` collapses (modal share near 1, few excess compositions) while `"gumbel"` does not, the stochastic start is doing the work.
- If both collapse, the atom head is insensitive to its input. This is the replicator case shown by the smoke checkpoint and by `test_a_near_constant_denoiser_collapses_from_either_start`, and it is a model problem, not a start problem.

## 5. Open items

1. Run §4 and fill in this record; then close open item 2 of [`GUMBEL_SAMPLER_INITIALIZATION.md`](GUMBEL_SAMPLER_INITIALIZATION.md).
2. **Float32 tangency assertion at scale.** `euler_step` raises if `|sum u| > 1e-6` in float32 (the plan's tolerance). Phase 3 measured up to 8.3e-7 on small synthetic batches. Molecule-scale sampling (about 18k atom variables per step) has not been run with a trained model, so the margin is unknown. If the evaluation stops on this assertion, it is float32 rounding near the threshold, not a model error. The fix would be a dtype-aware relative tolerance or a float64 categorical update (CPU/CUDA only; MPS has no float64), recorded as a deviation.
3. **Throughput.** On MPS a training step took ≈0.21 s, against ≈0.09 s for a bare forward/backward of the same size. The gap is mostly per-step host syncs in the model's input validation (count/mask equality, bond symmetry `allclose` on `[B,N,N,5]`) and in loss logging. This matters less on CUDA but is worth a look before Phase 5 adds real bond features.
4. **Model inputs.** Phase 4 passes `charge_features=None` and zero bond features, so the charge and bond input projections and heads receive no gradient. Phase 5 turns them on.
