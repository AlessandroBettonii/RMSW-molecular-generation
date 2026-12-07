# Gumbel-Softmax Flow Matching: Implementation Record

This document records the categorical Gumbel-Softmax path from Tang et al. (2025), [*Gumbel-Softmax Flow Matching*](https://arxiv.org/abs/2503.17361) (arXiv:2503.17361v1; local copy `PDF papers/3.3.Gumbel.pdf`), as this project implements it for QM9, and the reason for each choice. The path generates atom types, formal charges and bonds jointly with 3D coordinates. Equation, algorithm and appendix numbers refer to the paper. Departures from the paper are marked **[adaptation]**.

The data, the EGNN, the coordinate flow and the training setup that this path shares with Fisher-Flow are in [`QM9_AND_EGNN.md`](../Architecture%20and%20Data/QM9_AND_EGNN.md). The path's original specification, including the Phase 3 verification table that the tests cite, is `git show 0bf0dd6:md/EGNN_AND_GUMBEL_IMPLEMENTATION.md`. This record holds the path as implemented, and what was decided and measured.

*Merged on 2026-12-07 from four documents:*
- `GUMBEL_SAMPLER_INITIALIZATION.md`: Phase 3 and the sampler start.
- `PHASE4_JOINT_EVALUATION.md`: Phase 4, coordinates and atom types.
- `PHASE4_SAMPLE_QUALITY.md`: the stability metric, the step sweep, the scale runs and the memorization check.
- `PHASE5_PLAN.md`: Phase 5, charges and bonds, and run 1.

Those documents also hold the pre-implementation plans, the file-by-file change lists and test plans, the full per-run tables, the superseded readings with their corrections, and the gate history. Each is byte-identical to its last committed copy: `git show 0bf0dd6:md/<NAME>.md`. Comments in the code cite their section numbers; Appendix A maps them to sections here.

## 1. Status and scope

### 1.1 Status

- **This is the project's default categorical path** (`--path gumbel`). Fisher-Flow is the selectable alternative ([`FISHER_FLOW_IMPLEMENTATION.md`](../Fisher%20FM/FISHER_FLOW_IMPLEMENTATION.md)).
- **Phase 3** verified the path against the paper's formulas on synthetic laws, and found that the paper's `1/K` start collapses (§3).
- **Phase 4** (coordinates + atom types) was trained and scored between 2026-11-24 and 2026-11-27. It fixed the sampler start (§3), the step count (§5.2), the stability metric (§6) and the recipe (§1.3).
- **Phase 5** (all four fields) was implemented on 2026-11-26. Run 1, `checkpoints/joint/full_L9H256_B32_S93750`, was trained and scored on 2026-11-27. Its molecule stability is 0.3915, against 0.0175 for the same-recipe Phase 4 model (§11.2).
- **A seed sweep has been run**: 3 training seeds × 3 sampling seeds, plus RDKit scoring ([`SEED_SWEEP_FINDINGS.md`](../Results/SEED_SWEEP_FINDINGS.md)). The Gumbel arm reaches molecule stability 0.406 ± 0.002 and RDKit validity 0.806 ± 0.007. Fisher is better on neither for any of the 3 training seeds.

### 1.2 What the model generates

| Field | One variable per | `K` | State tensor | Clean label |
| --- | --- | --- | --- | --- |
| Coordinates | real atom | continuous | `[B,N,3]` | `batch["coords"]` |
| Atom type | real atom | 5 (`H,C,N,O,F`) | `[B,N,5]` | `batch["atom_types"]` |
| Formal charge | real atom | 3 (`-1,0,+1`) | `[B,N,3]` | `batch["charges"]` |
| Bond | valid unordered pair `i < j` | 5 (`NO_BOND,SINGLE,DOUBLE,TRIPLE,AROMATIC`) | `[B,N,N,5]`, mirrored | `batch["bonds"]` |

The three categorical fields share:
- one `GumbelPathConfig` and one `init`;
- the Eq. 9 interpolant, the Eq. 11 cross-entropy, the Eq. 12–13 inference field and the `argmax` decoder;
- one `t ~ U(0,1)` per molecule, which the coordinates also use.

The labels already flowed through the batcher before Phase 5, so no data-layer change and no `.smol` regeneration was needed.

### 1.3 The recipe, and how it was chosen

| Setting | Value |
| --- | --- |
| Model | `MolecularGenerator(EGNNConfig(num_layers=9, hidden_dim=256))`, 8.79 M parameters |
| Coordinates | `CoordinateFlow` with `sigma_coord = 1.0`, the linear interpolant `x_t = (1-t) z + t x`, the velocity target `x - z`, and centering (Phase 2, unchanged) |
| Loss | Coordinate velocity MSE plus three cross-entropies, with bonds over `i < j`. All `LossWeights` are `1.0`; there is no time weighting and no class weighting (§4) |
| Optimisation | AdamW at LR `1e-4`, 5 % linear warmup then cosine decay to `1e-6`, batch 32, 93,750 steps (31 epochs), checkpoint selection on fixed-draw validation `total` |
| Path | `GumbelPathConfig()` defaults (§2.1) |
| Evaluation | `scripts/evaluate_joint.py` with 2,000 samples, 100 Euler steps, chunk size 500, both starts, `gumbel` primary (§5, §6) |

**Capacity 9/256 at 93,750 steps (gate G1; the user confirmed it on 2026-11-26).**
- The first Phase 4 model, `coord_atom_B32_3M` (4 layers / 128 hidden, 1.06 M parameters, 93,750 steps), had atom stability 0.593 and molecule stability 0.000. That is an effective coordinate error of ≈ 0.08 Å (§6.4). More Euler steps did not help (§5.2).
- Two scale runs then each changed one lever against it, with paired draws:

  | Run | Change | Atom stability | Molecule stability | C-H IQR | Effective error (atom / molecule) |
  | --- | --- | --- | --- | --- | --- |
  | `coord_atom_B32_3M` | — | 0.593 | 0.0000 | 0.229 Å | ≈ 0.08 / ≈ 0.08 Å |
  | budget `coord_atom_L4H128_B32_S937500` | 10× steps (≈ 310 epochs) | 0.732 | 0.0200 | 0.049 Å | ≈ 0.058 / ≈ 0.073 Å |
  | **capacity `coord_atom_L9H256_3M`** | 8.3× parameters (9 / 256) | **0.743** | 0.0175 | **0.035 Å** | ≈ 0.057 / ≈ 0.074 Å |

- Capacity won two of the three G1 criteria and tied the third. On molecule stability, 35 against 40 stable molecules of 2,000 is within one binomial SE (≈ 0.003).
- 4/128 is saturated: the budget run's validation total gained 0.0014 over its last 60 epochs. Capacity reached the same samples with a tenth of the steps.
- Neither lever traded diversity for precision (excess compositions 327–328 against 345, within-count modal share 0.21 in all three).

**No further scale runs (2026-11-27).** A 4/128 model trained on 32 molecules for 25,000 epochs memorized their atom types, but its samples still sat at ≈ 0.073 Å (§11.1). Four levers have been moved: steps, budget, capacity and data difficulty. None takes a coordinate + atom-type model below about 0.06 Å, so its precision ceiling is not a scale problem. The earlier proposal of "9/256 with a longer schedule" was withdrawn.

**All four fields, at the same recipe.**
- Phase 5 uses the same recipe, so `checkpoints/joint/coord_atom_L9H256_3M/best.pt` is its exact same-recipe baseline.
- Charges and bonds make the generated representation complete enough for RDKit reconstruction (Phase 6).
- The plan expected no geometry gain from them. Run 1 halved the effective coordinate error instead (§11.2).
- `--fields coord-atom` remains in the code, so Phase 4 stays reproducible.

## 2. Path

### 2.1 Equations and settings

```text
tau(t)   = tau_max * exp(-lambda * t)                                   Eq. 8
g        = -log(-log(U + eps) + eps),   U ~ U(0,1)^K                    Algorithm 1
x_t      = softmax((e_k + g/beta) / tau(t))                             Eq. 9
L        = E[-log <x_theta(x_t, t), e_k>],   x_theta = softmax(logits)  Eq. 11
u_theta  = (lambda / tau(t)) * (x_t * x_theta - x_t * <x_t, x_theta>)   Eq. 12-13
```

Time runs in the same direction as the coordinates. At `t = 0` the state is near-uniform at temperature `tau_max`. At `t = 1` the temperature is `tau_max * exp(-lambda) = 0.4979`.

| Choice | Implemented | Why |
| --- | --- | --- |
| Hyperparameters | `tau_max = 10`, `lambda_decay = 3`, `beta = 2` | The paper's Appendix G.2 defaults. They are not tuned |
| One config for all three fields (I9) | One `GumbelPathConfig`, one `init` | The spec forbids per-field path hyperparameters without a recorded reason, and none has been recorded |
| Where `beta` enters | As in Algorithm 1: `g` is drawn without `beta`, and `1/beta` is applied inside the softmax | Appendix G.2 instead folds `1/beta` into `g`. Following both would apply it twice |
| `path_velocity` | The exact derivative of Eq. 9 | Eq. 10 as printed has `g_i` where the derivative has `g_i/beta`. The two agree once `beta` is folded into `g` |
| `SIMPLEXPROJ` **[adaptation]** | Euclidean projection onto the simplex (sort-based). A projection that moves any entry by more than `1e-6` is counted as an activation | The paper uses `SIMPLEXPROJ` without defining it |
| `gumbel_eps` **[adaptation]** | `1e-10` | The paper gives no value for `eps` |
| Inference field | Eq. 13, which sets the Gumbel term of Eq. 10 to zero, as in the paper | It is not the time derivative of the training interpolant (§7). The variant that removes the mismatch, [`GUMBEL_INCREASING_SIGNAL_PATH.md`](../Future%20Developments/GUMBEL_INCREASING_SIGNAL_PATH.md), is not implemented |
| Start | `init = "gumbel"` **[adaptation]** | §3 |
| Decoder | `argmax` at `t = 1` | Algorithm 2. The endpoint is interior, not a vertex (§7) |

### 2.2 Molecular adaptations, as checkable invariants

The paper works on independent tokens. A molecule adds masks, a pair field and symmetry. Tests cite these numbers.

| # | Invariant |
| --- | --- |
| **I1** | The two directed bond slots, `[:,i,j,:]` and `[:,j,i,:]`, are **bitwise** equal (`torch.equal`, not `allclose`). This holds after path construction, after every Euler step and at decoding |
| **I2** | Bond noise and start draws consume exactly `upper.sum() * 5` uniforms. The lower triangle, the diagonal, padded pairs and padded width consume none and do not shift the stream. The same accounting holds for atoms and charges (`atom_mask.sum() * K`) |
| **I3** | Diagonal and invalid-pair states **and** velocities are exactly zero (`== 0`) at every time |
| **I4** | The bond velocity is computed on `upper` only and then mirrored. The reverse slot is never independently normalized, clamped, projected or updated. `mirror_upper_triangle` copies and never averages |
| **I5** | Bond logits are symmetric (`BondPredictionHead` applies `0.5 (L + L^T)`), and this is asserted before the loss and before sampling |
| **I6** | Each valid pair `i < j` is counted once in the bond loss: `valid_pairs == upper.sum()`. A 2-atom molecule contributes one pair term, and a 1-atom molecule none |
| **I7** | The diagonal class `0` of the clean bond matrix is excluded from the path, the loss, the class statistics and the integration |
| **I8** | Charge labels on real atoms are validated in `[0,3)` and bond labels on valid pairs in `[0,5)`. The clean bond matrix must be symmetric on valid pairs: a failure means a data-layer regression |
| **I9** | One `GumbelPathConfig` and one `init` serve all three fields |
| **I10** | The model never sees clean labels. All three categorical inputs are Eq. 9 states, and message passing uses all valid pairs, never a ground-truth graph |
| **I11** | The decoded bond matrix is symmetric, with `NO_BOND` on the diagonal and on padding. Decoded charges are `0` on padding |
| **I12** | Sampler diagnostics are recorded per field (§5.4) |
| **I13** | Cross-run comparisons use the **unweighted** per-field validation terms, never `total`. `total` depends on the weights; checkpoint selection *within* a run stays on it |

## 3. Sampler start: `init = "gumbel"`

### 3.1 The choice

| Sampler | Start | `init` | Role |
| --- | --- | --- | --- |
| Gumbel start **[adaptation]** | `x_0 = softmax((g/beta) / tau_max)`, one draw per variable | `"gumbel"` | **Project default** |
| Paper baseline | `x_0 = 1/K` | `"uniform"` | Algorithm 2 as printed. It is kept as the paper-faithful baseline, and the paper-reproduction tests are pinned to it (§10) |

- **Only the starting point differs.** Training, the objective, the interpolant, the field and the decoder are identical, so the choice needs no retraining. The Phase 3 MLP, trained with the unchanged Eq. 11, was sampled from both starts.
- **Every checkpoint records it.** `init` is part of `GumbelPathConfig.to_dict()`. `evaluate_joint.py --inits` overrides it and samples both starts by default, from the same atom counts and the same coordinate noise.
- **One `init` applies to all three fields.** `gumbel_start_state` draws through `sample_gumbel` with the accounting of I2. Bonds draw once per pair `i < j` and are mirrored. `"uniform"` draws nothing.
- **No data-derived start.** An empirical class-frequency prior is excluded. The Gumbel start does not need one.

### 3.2 What led to it

1. **Phase 3: the literal start collapses.**
   - Algorithm 2 starts every variable at the single point `1/K`, and the denoiser is deterministic. Every sample in a batch therefore follows one trajectory and decodes to one class, and the total variation (TV) is `1 - p(mode)` at every step count.
   - This is not an implementation bug: every Phase 3 numerical check passes (§10).
   - Results of `scripts/verify_gumbel_phase3.py --num-samples 20000`, seed 0, as TV at 100 steps with the number of distinct outcomes. TV is flat from 25 to 200 steps:

   | Case | Denoiser | `uniform` | `gumbel` |
   | --- | --- | --- | --- |
   | One variable, `K = 5`, law `[0.50, 0.35, 0.08, 0.05, 0.02]` | Bayes oracle | 0.500 (1 / 5) | 0.099 (5 / 5) |
   | | Trained MLP | 0.500 (1 / 5) | 0.138 (5 / 5) |
   | Three correlated variables, `K = 3`, 27 configurations | Bayes oracle | 0.598 (1 / 27) | 0.116 (13 / 27) |
   | | Trained MLP | 0.598 (1 / 27) | 0.132 (20 / 27) |

2. **The paper supports a distribution, not a point.**
   - Algorithm 2 reads "*Sample* uniform distribution `x_0 <- 1/V`". The verb says draw, and the assignment says barycentre.
   - Section 2.1 describes `x_0` as "a prior uniform distribution over the simplex … with an equal probability of sampling `x` near any vertex". The barycentre is never near a vertex.
   - `1/K` is a mismatch between training and inference. At `t = 0` the training state `softmax((e_k + g/beta)/tau_max)` deviates from uniform by a mean of 0.0222 (`K = 5`) and 0.0287 (`K = 3`), so the denoiser never sees exactly `1/K`. The Gumbel start drops only the one-hot term, a logit shift of `1/tau_max = 0.1`.
   - The paper's own reason for Gumbel noise is "increasing the exploration of diverse flow trajectories" (the paper's §1).
   - The start is still marked **[adaptation]**, because Algorithm 2's printed line is what it is.
3. **Two other starts were tried once and not retained** (oracle, 20,000 samples; they are not reproducible from the committed script).
   - The training marginal, `k ~ law` then `softmax((e_k + g/beta)/tau_max)`, gave TV 0.124 and 0.053. It was best on the correlated law, but it uses the data class prior, which is excluded.
   - `Dirichlet(1)` gave TV 0.079 and 0.293. It over-disperses, populating all 27 configurations of a law supported on 5.
   - So the gain does not come from "any noise". The Gumbel start reuses the path's own noise structure.
4. **Phase 4 (2026-11-24): `uniform` keeps diversity but loses the heteroatoms.** Same checkpoint (`coord_atom_B32_3M`), same counts and coordinate noise, 2,000 samples:

   | | `gumbel` | `uniform` | Train, same atom counts |
   | --- | --- | --- | --- |
   | Atom-type TV to train | 0.059 | 0.124 | 0 |
   | N / O frequency | 0.032 / 0.044 | **0.005 / 0.005** | 0.057 / 0.077 |
   | Excess distinct compositions | 345 | 165 | 206 |
   | Within-count modal share | 0.211 | 0.385 | 0.319 |

   - With a trained, input-sensitive denoiser, coordinate and count context restore diversity from `1/K`. The Phase 3 collapse was therefore a property of input-insensitive denoisers (§7).
   - But `uniform` generates near-hydrocarbons.
   - The two starts agree on 0.541 of atoms but on only 0.0005 of whole sequences.
   - The default stayed `gumbel`, now on measured grounds rather than as a precaution.
5. **Phase 5 (2026-11-27): `uniform` generates no charged atom and no aromatic bond.** The exact-posterior measurement predicted this (§7). Molecule stability is 0.1385 under `uniform` against 0.3915 under `gumbel`, and atom-type TV is 0.117 against 0.017.
6. **The seed sweep confirms `uniform` as a broken control.** It averages 3.17 radical electrons per sanitized molecule, 66 % of its sanitized molecules have two or more fragments, and its mean molecular weight is 94.89 against QM9's 122.74.

### 3.3 Consequences for reading results

- **Report the margin distribution, not its mean.** Under `gumbel` the minimum endpoint margin falls to about `1e-4`: a few samples end at near-ties that float noise decides. Under `uniform` with a context-free denoiser, every sample shares one trajectory, so the minimum equals the mean. `margin_summary` reports quantiles, the minimum and near-ties below `1e-3`, for every field.
- **`uniform`'s better per-element numbers are a likely selection effect.** It leads on stability in the step sweep (§5.2), and its N and O are more stable in Phase 5 (0.912 / 0.965). But N and O are only 0.006 / 0.024 of its atoms, plausibly placed only where the context is unambiguous. This was not tested directly. It is never a reason to change the default.
- **Diversity depends on the denoiser, not on the start alone** (the replicator property, §7).

## 4. Training

### 4.1 Objective

`JointMolecularObjective` (`name = "joint_coordinate_atom_charge_bond"`):

```text
L_total = w_coord * MSE(v_theta, x - z) + w_atom * CE_atom + w_charge * CE_charge + w_bond * CE_bond
```

- Each term is reduced per molecule first, then over molecules.
- The charge term uses `atom_mask`. The bond term uses the upper-triangle mask, which is what makes I6 hold.
- One model call per batch. Bond-logit symmetry (I5) is asserted before the loss.
- `JointCoordinateAtomObjective` (Phase 4) and `CoordinateObjective` (Phase 2) are kept unchanged, so earlier runs stay reproducible.

### 4.2 Loss weights: all `1.0`

- **Run 1 is unweighted.** The spec directs it: "Do not guess final weights or hide class imbalance. Begin with logged unweighted terms and class-frequency diagnostics; select and record weights using training/validation behavior only."
- **The conditional weighted run (gate G4) was not triggered.**
  - G4 defined collapse as generated bonded pairs far below training's 11.8 % of pairs, or `±1` charge recall near zero, while the term values look small.
  - Run 1 generated 12.09 % bonded pairs and had `-1` / `+1` recall of 0.67 / 0.76 (§11.2).
  - The pre-registered single candidate would have been SemlaFlow's bond : atom = 5 : 1 (`w_atom = 0.2`; `semla-flow/semlaflow/train.py:37-39`), selected on fixed-draw validation.
- `jobs/joint_train_full.slurm` refuses non-default weights unless `NAME` is given, so two objectives cannot share a directory.

Not adopted:

| Option | Why |
| --- | --- |
| Equalizing the fields by inverse entropy (≈ 0.90 atom, ≈ 11.8 charge, ≈ 2.4 bond) | Charge's low entropy reflects rarity, not easiness. A weight of ~12 on 1.5 % of atoms amplifies label noise. It would be a guess dressed up as a derivation |
| Class weights inside the bond cross-entropy, or a valence-aware objective | They are the right tool for the within-field 88 % `NO_BOND` imbalance, which a term weight cannot touch. But they depart from Eq. 11, the paper's exact NLL, so they belong in a separate recorded experiment ([`PHASE6_PLAN.md`](../Results/PHASE6_PLAN.md) §9) |
| A longer schedule | Ruled out for the coordinate + atom-type objective (§1.3). Untested for the four-field objective, whose last three epochs gained 0.0019 in validation total with the cosine schedule at its floor. Not recommended before the open items in §11.4 |

### 4.3 RNG streams

Each categorical field has its own named stream, with a deterministic seed derived from the root `seed`:

| Stream | Seed | Draws |
| --- | --- | --- |
| Training `coordinate` | `seed + 101` | The time, then the coordinate noise, in Phase 2's order |
| Data order / augmentation | `seed + 211` / `seed + 307` | Batch order; coordinate augmentation |
| Training `gumbel` (atoms) | `seed + 401` | One `K = 5` vector per real atom |
| Training `charge_gumbel` | `seed + 601` | One `K = 3` vector per real atom |
| Training `bond_gumbel` | `seed + 701` | One `K = 5` vector per pair `i < j` |
| Validation `coordinate` | `v = seed + 1,000,003` | Reseeded every epoch |
| Validation `gumbel` / `charge_gumbel` / `bond_gumbel` | `v + 503` / `v + 607` / `v + 709` | Reseeded every epoch |
| Sampling, chunk `k` | Coordinate prior `seed + k`; atom start `seed + 1,000,000 + k`; charge start `seed + 2,000,000 + k`; bond start `seed + 3,000,000 + k` | `init = "uniform"` draws nothing |

Why one stream per field:
1. **Comparisons are paired and ablations attributable.** At a given root seed, the atom draws are bitwise identical to Phase 4's in every batch. A single shared stream in a fixed draw order would match only the first batch.
2. **Nothing existing breaks.** `gumbel` keeps its name, meaning and offset, so Phase 4 checkpoints resume.
3. **The coordinate stream is shared with Phase 2.** A coordinate-only run and a joint run with the same seed and batch size see identical times and coordinate noise, in training and in validation.

`TrainingConfig.__post_init__` refuses any collision between stream seeds. The Fisher streams use fresh offsets (`+801/+811/+821` and `+803/+813/+823`).

### 4.4 Checkpoint and resume contract

- **What a Phase 5 checkpoint records:** `objective`, `loss_terms = [coord, atom, charge, bond]`, `loss_weights`, `gumbel_path_config` (including `init`), the four stream states, `model_config` and every resolved seed.
- **What refuses a resume:**
  - `_check_resume_objective` refuses on a different objective, path config or loss weights.
  - `_check_resume_model` refuses on a different `model_config`, and names the field that moved. Without it, a capacity change surfaced only late, as a tensor-shape error in the state-dict load, which is an expensive way to lose a long job.
- **Consequences:**
  - Phase 4 and Phase 5 checkpoints cannot resume each other, so a Phase 5 run starts in a fresh directory. A warm start would also inherit a decayed cosine schedule.
  - `gumbel_path_config` must keep its name, or every existing Gumbel checkpoint breaks ([Fisher record](../Fisher%20FM/FISHER_FLOW_IMPLEMENTATION.md) §8.3).
- **Checkpoints are large.** A 4/128 checkpoint is about 12 MB. A 9/256 checkpoint is about 100 MB (the Fisher record measures 105.8 MB), above GitHub's 100 MiB limit, so it is never pushed.

## 5. Sampling

### 5.1 Grid and step

- **The time grid** is `t_n = n/N` for `n = 0 .. N-1`, with `N = 100`. `JointSamplerConfig.build` takes the checkpoint's `GumbelPathConfig` and overrides only `steps` and `init`, so there is one grid.
- **Each step makes one EGNN call on the joint state.** Then:
  - the coordinates update as `coords <- center(coords + dt v)`;
  - each categorical field updates on its own mask, as `x <- SIMPLEXPROJ(x + dt u_theta(x; softmax(logits)))`. Atoms and charges use `atom_mask` and bonds use `upper`;
  - the bond state is mirrored straight after its update.
- **After every step** the sampler asserts bitwise bond symmetry, exact zeros on the diagonal and on padding, simplex membership, finiteness, and tangency (`|sum u| <= 1e-6` in float32, `1e-12` in float64).
- **Decoding** is `argmax` per field at `t = 1`. Bonds are decoded on `i < j` and mirrored to an integer matrix.

### 5.2 Step count: 100

The step sweep ran on 2026-11-24, on `coord_atom_B32_3M`, with draws paired across step counts (the sampling seeds do not depend on `--steps`). Going from 100 to 1,000 steps:
- moved atom stability from 0.593 to 0.607 (`gumbel`) and from 0.633 to 0.645 (`uniform`);
- left molecule stability at zero or one molecule of 2,000;
- tightened the C-H IQR from 0.229 to 0.189 Å, which is still about 20× QM9's 0.006 Å.

Both curves converge by 500 steps, so the error is in the model, not the integrator. **The step count is held at 100 for every later checkpoint**, so runs stay comparable, and the question is closed. Sampling 2,000 molecules at 100 steps takes about 44 s at 9/256.

### 5.3 Sample exactly the trained fields

- `JointSamplerConfig.categorical_fields` selects the fields, defaulting to `("atom",)`.
- `check_trained_fields` refuses unless the sampled set *equals* the checkpoint's `loss_terms`, so the guard works in both directions:
  - sampling an untrained head would give confident garbage;
  - sampling a Phase 5 model with zero bond placeholders would show it an input it never trained on.

  The plan asked only for containment; equality is the one deviation from it.
- `evaluate_joint.py` reads `loss_terms` from the checkpoint and samples exactly those fields.

### 5.4 Diagnostics (I12)

Per field, `GeneratedBatch.per_field` records:
- `SIMPLEXPROJ` activations and the largest projection shift;
- the maximum tangency error, the minimum entry and the maximum sum error;
- the endpoint-margin distribution, with near-ties below `1e-3`.

`max_bond_asymmetry` must be exactly `0.0`.

In every recorded run, `SIMPLEXPROJ` never activated and the float32 tangency bound never fired. Phase 4 sampled 35,978 atom variables per step for 100 steps, and run 1's per-field tangency stayed at or below `8.9e-7` with bonds. No dtype-aware tolerance has been needed.

## 6. Evaluation protocol

### 6.1 Why a stability metric was added

`coord_atom_B32_3M` looked healthy on every measure the evaluation then reported:
- pair-distance W1 to QM9 0.026 Å, radius-of-gyration W1 0.017 Å;
- geometry checks passing at 0.982;
- atom-type TV 0.059.

Its EDM molecule stability was 0.000. A pooled distance histogram can match while every molecule is wrong. With scale it even moved the wrong way: pooled W1 went 0.026 → 0.041 → 0.092 Å across B32_3M → 9/256 → Phase 5, while every validity metric improved. **Never rank checkpoints on pooled W1.**

### 6.2 EDM distance-based stability

- **Definition** (Hoogeboom et al., 2022):
  - Infer a bond order for every atom pair from its distance, using tabulated single, double and triple bond lengths with margins of 10, 5 and 3 pm.
  - An atom is stable if its summed order equals its valence.
  - A molecule is stable if all of its atoms are.
- **It reads only coordinates and atom types.** It never consults the bond or charge heads, so it measures geometry. Implemented in `src/evaluation/stability_metrics.py`.
- **It is multiplicative over atoms.** At QM9's mean of about 18 atoms, atom stability 0.99 gives about 0.83 at the molecule level, 0.95 about 0.40, and 0.59 about `1e-4`.
- **Its implementation reproduces the published data row**: real QM9 scores 0.993 atom / 0.951 molecule.

### 6.3 Three valence tables; `neutral` is primary

| Variant | Table | Real-QM9 ceiling, atom / molecule | Role |
| --- | --- | --- | --- |
| `neutral` | `H 1, C 4, N 3, O 2, F 1`, exact; charges ignored | 0.993 / 0.951 | **Primary** (user decision, 2026-11-26) |
| `charge_aware` | `neutral` plus formal-charge entries only: `N⁺ 4, N⁻ 2, O⁺ 3, O⁻ 1, C⁺ 3, C⁻ 3, H± 0, F⁻ 0`; `F⁺` is unstable | 0.979 / 0.745 | Secondary. It isolates the effect of charges |
| `permissive` | SemlaFlow's `ALLOWED_VALENCIES`, restricted to `H,C,N,O,F` | 0.991 / 0.889 | For comparison with published SemlaFlow numbers |

There are three tables because SemlaFlow's table differs from `neutral` in two ways at once: it depends on charge, *and* it is more permissive on neutral atoms. One number would mix the two effects.

How `neutral` became primary:
1. The plan expected `charge_aware` to raise the real-QM9 ceiling towards 1.0, and proposed it as primary.
2. Calibration on real QM9 (2026-11-26, 5,000 molecules) found that the dataset's charge labels are mostly not formal charges:
   - 21.8 % of molecules carry a charged atom, and 89.6 % of those have a non-zero net charge. QM9 molecules are neutral.
   - Only 42.8 % of charged atoms are valence-consistent under `charge_aware`. Under `permissive` 99.1 % are; that table was fitted to this data ("In QM9, N+ seems to be present in the form NH+ and NH2+").
   - The bonds are fine. True bond labels against distance-inferred bonds give edge precision 0.9996, recall 1.000, and an identical graph for 99.2 % of molecules.
   - RDKit sanitizes 3,295 of the 3,348 charged molecules among the first 20,000, for example `C[N+]1CC1` (an `N⁺` with three bonds). Sanitization is therefore not correctness here.
3. The user chose `neutral`. It is the only table whose real-QM9 ceiling is near the published one, and it keeps Phase 4's numbers directly comparable.

Consequences:
- **Every report carries all three tables**, each quoted against the real-QM9 value under `reference.phase5` in the *same* report. Run 1's report gives `charge_aware` and `permissive` molecule-level ceilings of 0.761 / 0.898, not the calibration's 0.745 / 0.889; the cause has not been investigated.
- **The charge head learns a dataset convention.** `N⁺` / `N⁻` recall measures fidelity to that convention, not chemistry.
- **The provenance of the charge labels is a separate data question.** Re-deriving the charges with RDKit from the bonds would be a data change and a separate experiment.

### 6.4 Noise ladder and effective coordinate error

`evaluate_joint.py` perturbs the real reference geometries with isotropic Gaussian noise, keeping the true atom types and using no bond information. It records the result in every report (`reference.noise_tolerance`). From run 1's report:

| σ (Å) | 0.00 | 0.01 | 0.02 | 0.03 | 0.05 | 0.08 |
| --- | --- | --- | --- | --- | --- | --- |
| Atom / molecule stability | 0.993 / 0.951 | 0.988 / 0.907 | 0.969 / 0.764 | 0.930 / 0.503 | 0.781 / 0.079 | 0.606 / 0.002 |

- **Reading a model's stability off the ladder** (linear interpolation between rungs) gives its *effective coordinate error*. This is a ladder equivalent only, because a model's errors are not isotropic Gaussian.
- **When the atom and molecule readings agree**, the samples land where the model's accuracy predicts. That rules out a sampler defect. When the readings diverge, the error has become uneven: a few badly placed atoms per molecule.
- **A subset reference needs its own ladder.** Small molecules score higher at the same σ: the first 32 training molecules score 0.125 at σ = 0.08 Å, against 0.002 for the full set.
- **The ladder measures how scoring depends on σ.** It says nothing about how much error a generator makes with or without extra input. Phase 4 inferred that bonds could not help because "the rung is reached with no bonds", and run 1 falsified that inference (§11.2).

### 6.5 Graph-level checks (Phase 5)

Neither check uses RDKit.

- **Predicted-bond valence consistency.**
  - Sum the predicted bond orders per atom, with SINGLE, DOUBLE and TRIPLE as 1, 2 and 3 and AROMATIC as 1.5. Compare the sum with the valence allowed at the predicted charge.
  - It uses no distances, so it separates "the bond head is chemically coherent" from "the geometry is precise".
  - AROMATIC = 1.5 (`AROMATIC_BOND_ORDER`) is a convention, not a specified value. On real QM9 it fails about 760 atoms per 5,000 molecules (pyrrole-type N at 4.0, furan-type O at 3.0).
  - Real-QM9 ceiling with the true bonds, under `neutral`: 0.976 atom / 0.751 molecule.
- **Bond/geometry agreement.**
  - Compare the predicted bond graph with the distance-inferred one: edge precision, recall, order agreement and identical-graph rate.
  - Real QM9: 0.9996 / 1.000 / 0.992 / 0.993.

### 6.6 Class-resolved diagnostics for charges and bonds

Training-split statistics (96,663 molecules; validation matches to about three decimals):

| Field | Classes | Frequency |
| --- | --- | --- |
| Charge, all real atoms | `-1 / 0 / +1` | 0.388 % / 98.539 % / 1.073 % |
| Bond, all valid pairs | `NO_BOND / SINGLE / DOUBLE / TRIPLE / AROMATIC` | 88.200 % / 10.685 % / 0.380 % / 0.179 % / 0.558 % |
| Bond, bonded pairs only | `SINGLE / DOUBLE / TRIPLE / AROMATIC` | 90.53 % / 3.22 % / 1.52 % / 4.73 % |

- **Per molecule:** 18.03 atoms, 157.9 valid pairs and ≈ 18.6 bonded pairs.
- **Molecule incidence:** 21.2 % of molecules contain a charged atom, 16.2 % an aromatic bond and 24.7 % a triple bond.
- **Charges sit mostly on nitrogen:** about 22 % of nitrogens are charged, against about 0.2 % of carbons and oxygens.

These fields are rare-class problems, so their accuracy is uninformative.
- A constant-neutral charge head scores 98.5 %, and a constant-`NO_BOND` bond head 88.2 %.
- A bond head that predicts the marginal reaches a finite 0.41 nats, while its argmax is `NO_BOND` everywhere. The term looks small and the decoded graph is empty.

So every report gives:
- **fixed-draw argmax recall and precision** per class and per `t` group (`validation_losses.class_resolved`). These involve no sampler, so they isolate the head;
- **bond cross-entropy** pooled, on bonded pairs only, and class-balanced;
- **generated charge frequencies**, with the per-element breakdown (`N⁺, N⁻, C⁺, C⁻, O⁻`);
- **two bond tables over the upper-triangle denominator**: all pairs including `NO_BOND`, and bonded pairs only. Also bonded pairs per molecule, and the fraction of molecules with an aromatic or a triple bond;
- **context-free references** beside each term (§7).

`train_joint_baseline.py` records the training class statistics in `run_metadata["train_class_statistics"]` and prints them at startup.

## 7. Properties that govern how results are read

Several of these are the opposite of the Fisher path's (Fisher record §7).

- **The endpoint is interior, not a vertex.**
  - With the oracle and the `1/K` start, 100 steps end at `[0.6205, 0.0949, 0.0949, 0.0949, 0.0949]` for `K = 5` and at `[0.7675, 0.1163, 0.1163]` for `K = 3`.
  - Decode with `argmax`, report the margin, and never call the `t = 1` state one-hot.
  - The coordinate head therefore never sees a crisp element identity. This is an open candidate for a precision ceiling (§11.4).
- **The target's win rate is flat in `t`.**
  - The ranking of `x_t` is the ranking of `e_k + g/beta`, so `P(argmax x_t = k) = e^beta / (e^beta + K - 1)`. That is 0.6488 for `K = 5` and 0.7870 for `K = 3`, at every `t`. This is the paper's intended label noise.
  - Every categorical term has a non-zero floor, and the own-state posterior is flat in `t`: in run 1, atom 0.517–0.536 and bond 0.203–0.210 across the ten bins.
  - Late-`t` certainty therefore comes from context, mostly the coordinates. The bond term falls from 0.118 at `t < 0.1` to 0.001 at `t >= 0.9`.
- **The context-free references are not floors.** The true floor, `H(k | x_t, context)`, is not available. A term at the marginal means the head learned nothing. A term below the own-state posterior (exact Bayes from the variable's own noisy state) means the head uses context. Measured with the project's per-molecule reduction:

  | Term | Marginal | Own-state posterior | Phase 4 9/256 | Phase 5 run 1 |
  | --- | --- | --- | --- | --- |
  | Atom | 1.1057 | 0.5250 | 0.3752 | 0.1701 |
  | Charge | 0.0879 | 0.0514 | — | 0.0171 |
  | Bond, all pairs | 0.4417 | 0.2070 | — | 0.0719 |

- **The charge term looks converged from the start.** About 0.085 nats is reachable by a head that always answers neutral, and it gives a negligible gradient next to the other terms. Read the `±1` recall and the `N⁺` / `N⁻` counts instead.
- **Per-field terms can be compared only within a path.** Compare `total` across runs only at identical weights (I13), and compare cross-entropy across paths never (Fisher's I14). Cross-path decisions are made in sample space.
- **The inference field is not the derivative of the training interpolant.**
  - Eq. 13 sets `g = 0` where Eq. 10 holds it fixed. Measured per draw, the maximum `|Δ|` averages 0.372, ≈ 88 % of Eq. 10's norm.
  - Exact transport to the data law is therefore not guaranteed, and generated distributions are an empirical question.
- **The marginal field is a replicator equation.**
  - `u = (lambda/tau)(x ⊙ p - x <x, p>)`. If `p` barely depends on `x_t`, it drives every interior start to `argmax p`, whichever start is used.
  - Tested by `test_a_near_constant_denoiser_collapses_from_either_start`. An early smoke checkpoint showed the same thing: both starts generated all-H molecules.
  - Diversity requires a denoiser that responds to its input.
- **Rare classes are suppressed, even with the exact posterior.**
  - Setup: independent variables with a known law, the exact posterior with no context, the `gumbel` start, 100 steps. Both samplers agree, and 1,000 steps give the same numbers.

    | Law | True frequencies | Generated | TV |
    | --- | --- | --- | --- |
    | Charge, QM9-shaped | 0.0039 / 0.9854 / 0.0107 | **0 / 1.000 / 0** | 0.015 |
    | Bond, QM9-shaped | 0.882 / 0.107 / 0.0038 / 0.0018 / 0.0056 | 0.921 / 0.079 / **0 / 0 / 0** | 0.039 |
    | Atom, QM9-shaped (H, C, N, O, F) | .544 / .350 / .057 / .078 / .002 | .581 / .370 / **.014 / .035 / 0** | 0.072 |
    | Charge, balanced | 0.2 / 0.5 / 0.3 | 0.155 / 0.556 / 0.290 | 0.056 |
    | Bond, balanced | 0.4 / 0.3 / 0.15 / 0.1 / 0.05 | 0.460 / 0.330 / 0.134 / 0.066 / **0.010** | 0.090 |

  - A class at about 1 % or below does not survive, and a class at 5 % comes out at a fifth of its frequency. Under `uniform`, every law collapses to its argmax. This is pinned by `tests/test_gumbel_flow.py::ChargeAndBondRecoveryTests`.
  - **Reading rule:** generated charge, rare-bond and heteroatom frequencies are bounded by the sampler as well as by the head. If the class-resolved recall is good but the generated frequencies are low, the lever is the sampler (its start or its field), not the loss weights.
- **Late-`t` loss shows direction, not rank.**
  - The overall loss averages over `t`. The scale runs cut the last two bins by 30–40 % and the overall loss by only 5 %.
  - The budget run had the lower late-`t` loss but the worse samples.
- **Molecule stability is steep.** Run 1 cut unstable atoms per molecule 2.8× (4.63 → 1.63), and molecule stability rose 22×. Quote molecule stability with the ladder (§6.4), and do not read small differences as modelling quality.

## 8. Code map

### 8.1 Files

| File | Content |
| --- | --- |
| `src/flows/categorical/gumbel_flow.py` | `GumbelPathConfig` (with `INITIALIZATIONS`). `GumbelSoftmaxPath`: `temperature`, `sample_gumbel`, `interpolate_with_noise` (Eq. 9), `path_velocity` (exact Eq. 10), `conditional_velocity` / `marginal_velocity` (Eq. 12–13), `initial_state`, `euler_step` (tangency assertion and `SIMPLEXPROJ` counting), a standalone `sample`, `decode`, and `class_log_likelihood` (the exact posterior used by the synthetic oracle). `target_win_probability` |
| `src/flows/categorical/base.py` | `sample_gumbel` (no draws on masked entries), `uniform_state`, `gumbel_start_state`, `project_to_simplex`, `upper_pair_mask`, `mirror_upper_triangle` (a copy; it rejects a mask that selects both directions), `endpoint_margin`, `argmax_decode`, `simplex_violation` |
| `src/flows/joint_path.py` | `joint_model_state` (`charge_features_t=` and `bond_features_t=` default to the Phase 4 state), `NoisyMolecularBatch` (`charge_labels`, `bond_labels`, `upper_mask`), `JointCoordinateAtomPath` (Phase 4), `JointMolecularPath` (Phase 5; §8.2) |
| `src/training/objectives.py` | `CoordinateObjective`, `JointCoordinateAtomObjective`, `JointMolecularObjective` |
| `src/training/losses.py` | `LossWeights`, `LossReport` (`coord`, `atom`, `charge`, `bond`, `total`, `valid_atoms`, `valid_pairs`), `combine_losses`, `categorical_cross_entropy`, and the per-molecule reductions |
| `src/training/trainer.py` | `TrainingConfig` and its seeds (§4.3). The generic `fit`, with `fit_joint_flow` and `fit_molecular_flow`. `_stream_generators`, `_check_resume_objective`, `_check_resume_model` |
| `src/flows/sampler.py` | `JointSamplerConfig` (`build`, `categorical_fields`), `check_trained_fields`, `sample_molecules`, and `GeneratedBatch` (decoded fields, endpoint states, margins, `per_field`, `max_bond_asymmetry`) |
| `src/evaluation/stability_metrics.py` | EDM stability, `stability_summary(..., charges=, valences=)`, `stability_variants`, `VALENCE_TABLES`, `bond_valence_consistency`, `bond_geometry_agreement`, `AROMATIC_BOND_ORDER` |
| `src/evaluation/categorical_metrics.py` | Class frequencies and TV, compositions and diversity, `margin_summary`, nearest neighbours by atom type, `bond_summary`, `charge_summary`, `charge_element_breakdown`, `recall_precision` |
| `scripts/train_joint_baseline.py` | `--path gumbel` (the default), `--fields {coord-atom,all}`, `--tau-max`, `--lambda-decay`, `--beta`, `--sampler-init`, the four loss weights, `--num-layers`, `--hidden-dim` |
| `scripts/evaluate_joint.py` | Detects the phase from `loss_terms`. Fixed-draw validation per `t` bin with its references, both starts paired, the three stability tables and the noise ladder, and the class-resolved and graph checks. `--skip-validation` (sampler sweeps), `--train-subset` and `--validation-split train` (memorization checks) |
| `scripts/verify_gumbel_phase3.py` | Phase 3: the synthetic checks and the recovery of both laws from both starts |
| `jobs/joint_train_full.slurm` | The Phase 5 recipe (§1.3), seed `SEED` (default 0). `NAME` defaults to `full_L<LAYERS>H<HIDDEN>_B<BATCH>_S<STEPS>_seed<SEED>`. Runs 12 h and resumes from `last.pt` |
| `jobs/joint_eval.slurm` | 2,000 samples, 100 steps, `--batch-size 500`, seed `EVAL_SEED` (default 0). Eval seeds must be at least 10 apart, because chunk `k` of seed `s` is seeded `s + k`. Writes to `outputs/phase4/` or `outputs/phase5/` by objective |
| `jobs/joint_train.slurm`, `jobs/joint_train_scaled.slurm`, `jobs/joint_sample_steps.slurm`, `jobs/joint_overfit_check.slurm` | The Phase 4 runs: release recipe, scale runs, step sweep and memorization check |
| `jobs/submit_seed_sweep.sh` | Drives both arms of the seed sweep |
| `tests/test_gumbel_flow.py`, `tests/test_bond_symmetry.py`, `tests/test_joint_path.py`, `tests/test_joint_trainer.py`, `tests/test_joint_sampler.py`, `tests/test_categorical_metrics.py`, `tests/test_stability_metrics.py` | `test_bond_symmetry.py` follows one batch through path, model, loss, sampler and decoding, for I1–I7 and I10–I11 |

The cluster jobs write `outputs/phase4/` and `outputs/phase5/`. The local copies of those reports are in `outputs/coordinate&GumbelAtom-phase4/` and `outputs/fullGumbel-phase5/`. `outputs/` is gitignored, so reports are force-added. Run 1's samples file (`full_L9H256_B32_S93750_samples.pt`) has not been copied locally.

### 8.2 Draw order

`JointMolecularPath.sample` draws in a fixed order:
1. The time, then the coordinate noise, from the `coordinate` stream. This matches Phase 2 and Phase 4 draw for draw.
2. The atom noise from `gumbel`, which is bitwise Phase 4's.
3. The charge noise from `charge_gumbel`: `atom_mask.sum() * 3` uniforms.
4. The bond noise from `bond_gumbel`, on the upper triangle only: `upper.sum() * 5` uniforms. Then `interpolate_with_noise` on `upper`, and `mirror_upper_triangle`.

## 9. Pairing contract

- **Training and validation.** Take a coordinate-only run, a Phase 4 run and a Phase 5 run with the same seed and batch size. They see the same times and coordinate noise at every step and on every fixed validation batch. Phase 5 also sees Phase 4's atom noise.
  - The coordinate noise draw includes padding, so the identity also needs identical batch composition and padded width.
  - The coordinate loss still differs between the runs, because the EGNN reads the categorical state. That difference is the effect being measured.
- **Sampling.** The same `--seed` and chunk size give the same atom counts and coordinate prior noise:
  - across checkpoints;
  - across both starts;
  - across step counts.

  The chunk size is a pairing constant, not only a performance setting.
- **Consistency check.** Validation over the full 19,835-molecule split reproduces the checkpoint's own validation metrics to `1e-10`.
- **Tests:**
  - the coordinate stream reproduces the coordinate-only draws;
  - the streams are independent of each other;
  - padded width does not shift any categorical stream;
  - Phase 5's atom draws equal `JointCoordinateAtomPath`'s bitwise;
  - `categorical_fields=("atom",)` reproduces the Phase 4 sampler output exactly.
- **The Phase 2 refactor was checked.** When the trainer became objective-generic, a short coordinate-only run gave identical history, final weights (SHA-256 of the state dict), checkpoint keys and coordinate RNG state.

## 10. Verification record

**Phase 3, numerical checks against the paper's formulas** (float64, `scripts/verify_gumbel_phase3.py`):
- velocity equivalence `5.6e-16`;
- tangency `1.1e-15`;
- Eq. 13 against finite differences `9.9e-11`;
- the oracle endpoint to `1e-3`;
- zero `SIMPLEXPROJ` activations.

These are paper-reproduction checks, so they are pinned to `init = "uniform"`. That covers the oracle endpoint references, the literal Algorithm 2 loop and the projection stress case. The recovery results are in §3.2.

**Gates.** Code and job comments cite these:

| Gate | Condition | Outcome |
| --- | --- | --- |
| G0 | Path, objective and sampler are sound: samples land where the model's accuracy puts them | **Clear** (2026-11-27). Memorizing 32 molecules for 25,000 epochs gave 0.619 / 0.176, the σ ≈ 0.073 Å rung of their own ladder, not below it. Across B32_3M and the scale runs, late-`t` loss and every sample metric moved together |
| G1 | A recipe with a same-recipe Phase 4 baseline | **Confirmed** (2026-11-26): 9/256 at 93,750 steps (§1.3) |
| G2 | The implementation is correct locally | **Passed** (2026-11-26). 204 tests passed: the 151 existing ones (one updated, because it pinned the stream-seed dict) and 53 new ones. Smoke run: `--fields all` on 64 / 32 molecules with a 2/32 model, then 24 samples at 5 steps from both starts. Bond asymmetry was 0.0 and per-field tangency at most `1.3e-7` |
| G3 | Run 1 damaged nothing that worked, and the new heads learned | **Passes** (2026-11-27; §11.2) |
| G4 | A weighted second run is needed | **Not triggered** (§4.2) |

The Phase 6 gate G8 (charge-aware atom stability ≳ 0.95) is **not met**: run 1 reaches 0.898.

**Seed sweep sanity.** In every report there were zero projection activations, tangency and simplex-sum errors of about `1e-7`, and zero bond asymmetry.

## 11. Results and open items

### 11.1 Phase 4: what coordinates + atom types established

- **Joint training helps the coordinates.** On draws paired with the coordinate-only release checkpoint (4/128, 93,750 steps), the joint model's coordinate MSE is 1.0310 against 1.0751. Its atom CE of 0.3887 is below the own-state posterior's 0.5250, so the head uses context.
- **The samples were not valid, and the cause was precision, not a broken model.**
  - Bond lengths are element-specific with near-correct medians. C-H is 1.109 Å against QM9's 1.094 Å, and the geminal H-H distance, which nothing supervises directly, is 1.775 Å against 1.772 Å.
  - But the spreads are 3–4× too wide.
  - The coordinate-only model is just as fragmented (single fragment at 1.6 Å: 0.535 against 0.545), so the problem predates the categorical coupling.
- **Two defects survived scale.** Too few hydrogens sit on O and N, and the heteroatoms are under-generated. Part of the second defect is the sampler's (§7): the exact posterior generates N 0.014 and O 0.035, and the trained models reach 0.034 and 0.050–0.055. Phase 5 largely closed the first defect (§11.2), and generates N and O at 0.062 / 0.062 against QM9's 0.057 / 0.077.
- **The precision ceiling of a coordinate + atom-type model is structural:**

  | Lever | Range tested | Effective error |
  | --- | --- | --- |
  | Euler steps | 100 → 1,000 | flat |
  | Training budget | 93,750 → 937,500 steps | 0.08 → 0.058 Å |
  | Capacity | 1.06 M → 8.79 M parameters | 0.08 → 0.057 Å |
  | Data difficulty | 96,663 → 32 molecules, 25,000 epochs | 0.073 Å |

### 11.2 Phase 5 run 1

Run 1 is compared with the same-recipe Phase 4 model on paired draws: 19,835 validation molecules and the same 35,978 sampled atoms. `neutral` table, `gumbel` start, 2,000 samples:

| Metric | Phase 4 9/256 | **Phase 5 run 1** | QM9 |
| --- | --- | --- | --- |
| Validation coordinate MSE | 0.9879 | **0.6738** | — |
| Validation atom CE / accuracy | 0.3752 / 0.853 | **0.1701 / 0.938** | — |
| Atom stability | 0.743 | **0.910** | 0.993 |
| Molecule stability | 0.0175 | **0.3915** | 0.951 |
| Connected (distance bonds) | 0.345 | 0.8465 | 0.9996 |
| C-H / C-C IQR | 0.036 / 0.101 Å | 0.020 / 0.062 Å | 0.006 / 0.045 Å |
| H whose nearest neighbour is H | 4.8 % | 0.18 % | 0 % |
| Stable O | 0.618 | 0.876 | 0.999 |
| Effective coordinate error, from atom / molecule stability | ≈ 0.057 / 0.074 Å | ≈ 0.033 / 0.035 Å | — |

Fixed-draw recall / precision of the new heads:

| Class (support) | All `t` | `t < 0.5` | `t >= 0.9` |
| --- | --- | --- | --- |
| Charge −1 (1,415) | 0.67 / 0.87 | 0.54 / 0.81 | 0.95 / 1.00 |
| Charge +1 (3,706) | 0.76 / 0.89 | 0.67 / 0.84 | 0.96 / 0.96 |
| DOUBLE (12,056) | 0.67 / 0.85 | 0.50 / 0.76 | 0.98 / 1.00 |
| TRIPLE (5,468) | 0.72 / 0.86 | 0.54 / 0.76 | 1.00 / 1.00 |
| AROMATIC (17,298) | 0.83 / 0.90 | 0.74 / 0.85 | 1.00 / 0.99 |

The coordinate gain by `t` bin, on the same draws: −1 % at `[0, 0.1)`, a peak of −60 % at `[0.7, 0.8)`, and −8 % at `[0.9, 1)`.

How to read it:
- **The rise is what halving σ buys.** Unstable atoms per molecule fell from 4.63 to 1.63. If they were independent, molecule stability would rise from 0.010 to 0.196, a 20× rise; 22× was measured. The atom and molecule readings of the ladder agree, so the samples sit on the rung their accuracy predicts.
- **The stability metric reads only geometry.** It never reads the bond head, so this is a coordinate result.
- **Mechanism** (*hypothesis*; the per-`t` profile supports it, and no ablation isolates it):
  - The network now reads the noisy bond state, about 158 pair variables per molecule.
  - At mid `t`, the coordinates fix the rough layout but cannot yet show which atoms are bonded. The bond state supplies that.
  - At `t ≈ 0`, no graph can place atoms. At `t >= 0.9`, the distances already identify the graph.
  - Charges were added in the same run. They are 98.5 % neutral, so the bonds are the likely carrier, but no run separates the two.
- **What it does not show.** EDM reaches ≈ 0.82 molecule stability without bonds. The bonds compensate for this model's ceiling; they do not explain it.
- **Seed sweep, 3 training seeds** (each averaged over 3 eval seeds):
  - molecule stability 0.4059 ± 0.0020, atom stability 0.9162 ± 0.0021;
  - RDKit validity 0.8058 ± 0.0073;
  - valid, connected and closed-shell 0.4602 ± 0.0227;
  - final validation total 0.9339 ± 0.0029.

### 11.3 What is still wrong

1. **The molecules are too compact.**
   - The radius-of-gyration mean difference is −0.079 Å (Phase 4 9/256: −0.032 Å), and the deficit grows with size, from −0.056 Å at 13 atoms to −0.12 Å at 22–23.
   - *Hypothesis:* half as many molecules with a triple bond (extended) and a third more with an aromatic bond (rings).
2. **Rare bond classes are under-generated.**
   - Among bonded pairs, DOUBLE is −43 % and TRIPLE −55 % against QM9, while AROMATIC is +34 %.
   - Late-`t` recall is ≈ 1, but below `t = 0.5` the head under-predicts every rare class (DOUBLE: 3,982 predicted against a support of 6,094). The sampler also suppresses rare classes (§7).
3. **Charges.**
   - `+1` is over-generated by 42 %, mostly as `N⁺` (+57 % per molecule), and `−1` is under-generated.
   - Net-neutral molecules are 0.7415 against 0.822.
   - This is fidelity to the dataset's convention (§6.3).
4. **N is the least stable element**, at 0.697 against 0.957.
5. **The bond head and the geometry disagree on the graph in 34 % of molecules** (identical-graph rate 0.6625 against 0.993). The head predicts 2 % more bonds than the distances support.

### 11.4 Open items, cheapest first

1. **Test item 1's compaction hypothesis** by comparing the Rg deficit by bond content. It needs run 1's samples file, which has not been copied locally.
2. **Rare bond classes.** No experiment has been designed. Both candidate levers, the head's early-`t` calibration and the sampler (start or field), are inference-time or head questions. Loss weighting is not one of them, and G4 stays untriggered.
3. **Separate the bonds from the charges.** This needs a coordinate + atom + bond training run, and `--fields` offers only `coord-atom` and `all`.
4. **The ill-conditioned target near `t = 1`.**
   - Run 1's `[0.9, 1)` coordinate loss (0.282) sits above its `[0.8, 0.9)` loss (0.235).
   - This fits the recovery of `z` from `x_t` becoming ill-conditioned as `t -> 1`, but that was not tested.
   - Candidates: predict `x` rather than `x - z`, or reweight the loss over `t`.
5. **The interior endpoint as a precision ceiling.** The coordinate head never sees a crisp element identity at `t = 1` (§7). Cheap tests: condition the coordinate head on the decoded argmax, or use a sharper terminal temperature.
6. **The Eq. 13 / Eq. 10 mismatch.** [`GUMBEL_INCREASING_SIGNAL_PATH.md`](../Future%20Developments/GUMBEL_INCREASING_SIGNAL_PATH.md) specifies a path for which Eq. 13 is exact. It is not implemented, and it would be a separate named change.
7. **A longer schedule for the four-field objective.** Untested (§4.2), and not recommended before items 1–2.
8. **The provenance of the charge labels** (§6.3).
9. **Training throughput.** On MPS a training step took ≈ 0.21 s, against ≈ 0.09 s for a bare forward and backward pass. Most of the gap is per-step host syncs in the model's input validation (mask and count equality, the bond-symmetry `allclose`) and in loss logging. It has not been measured on CUDA with the four-field objective.

## Guardrails

- Preserve existing user changes. Check the repository status before editing, and do not overwrite unrelated or untracked files.
- Never regenerate, rename or delete `.smol` files.
- Do not modify the SemlaFlow reference repository. Keep all project code and documentation under `RMSW-molecular-generation/`.
- Do not install packages or edit dependency files without approval.
- Do not rename the `gumbel` stream or change its offset, and do not rename `gumbel_path_config` or change `GumbelPathConfig`'s defaults. Phase 4 and Phase 5 checkpoints must stay resumable, and the Phase 4 pairing must hold.
- Keep `init = "uniform"` available, with the paper-reproduction tests pinned to it.
- Changing the start, the step count, the loss weights or the primary stability table needs a new recorded decision.
- Do not run training or large-scale sampling locally. Heavy work goes to the cluster as a Slurm job. Local runs are limited to unit tests and smoke checks that take seconds.
- Record each new run as its own result; never edit a baseline's numbers. Quote every stability number against its real-QM9 ceiling from the same report, and never rank checkpoints on pooled distance metrics.
