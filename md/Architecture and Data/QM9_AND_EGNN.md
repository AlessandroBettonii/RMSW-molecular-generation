# QM9 Data and EGNN Model: Implementation Record

This document records the parts of the project that both categorical paths share, and the reason for each choice. It covers how QM9 `.smol` files become training batches, the interfaces between the data, the model, the paths, the sampler and the evaluation, the EGNN, the coordinate flow, and the training and sampling setup.

The categorical paths have their own records:
- [`GUMBEL_FLOW_IMPLEMENTATION.md`](../Gumbel%20FM/GUMBEL_FLOW_IMPLEMENTATION.md): Gumbel-Softmax, the default (`--path gumbel`).
- [`FISHER_FLOW_IMPLEMENTATION.md`](../Fisher%20FM/FISHER_FLOW_IMPLEMENTATION.md): Fisher-Flow, the alternative (`--path fisher`).

RDKit decoding and its metrics are in [`PHASE6_PLAN.md`](../Results/PHASE6_PLAN.md) §12. The results are in [`Results/`](../Results/).

*Merged on 2026-12-07 from three documents:*
- `QM9_preprocessing_contract.md`: the data contract.
- `MODEL_INTERFACE_SPEC.md`: the shared data, model, sampler and evaluation interface.
- `EGNN_AND_GUMBEL_IMPLEMENTATION.md`: the implementation plan for the EGNN and the Gumbel path.

Those documents also contain material that was not carried over:
- the SemlaFlow file-and-line inspection notes;
- the phase-by-phase plan and the starter values that were later changed;
- the original specification of the Gumbel path, including the "Phase 3 verification" table that `tests/test_gumbel_flow.py` and `scripts/verify_gumbel_phase3.py` cite.

The first and third are byte-identical to their last committed copies (`git show 0bf0dd6:md/<NAME>.md`). `MODEL_INTERFACE_SPEC.md` was never committed.

## 1. Status and layers

### 1.1 Status

All six phases are implemented. Phases 1–5 are trained and scored, and Phase 6 has scored the seed sweep.

| Phase | What it added | Record |
| --- | --- | --- |
| 1 | Vanilla EGNN, adapted from SemlaFlow | §4 |
| 2 | Coordinate flow matching: untyped point clouds | §5 |
| 3 | Gumbel-Softmax categorical path, verified on synthetic laws | Gumbel record §3, §10 |
| 4 | Coordinates + atom types | Gumbel record §11.1 |
| 5 | All four fields: coordinates, atom types, charges and bonds | Gumbel record §11.2 |
| 6 | RDKit reconstruction and molecule metrics | `PHASE6_PLAN.md` §12 |

Fisher-Flow replaces only the categorical path and its sampler update. Everything in this document is shared by both paths.

### 1.2 Layers

| Layer | Module | Hands on |
| --- | --- | --- |
| Raw data | `src/data/qm9_data_loader.py` | `RawMolecule`: source values, sparse bonds |
| Preprocessing | `src/data/qm9_preprocessing.py` | `PreparedMolecule`: scaled, centered coordinates and integer class IDs |
| Batching | `src/data/batching/` | The clean batch (§2.4) |
| Paths and objectives | `src/flows/`, `src/training/objectives.py` | `ModelState` and time to the model; targets to the loss |
| Model | `src/models/` | `ModelPrediction` |
| Sampler | `src/flows/sampler.py` | `GeneratedBatch` |
| Decoding and evaluation | `src/decoding/`, `src/evaluation/` | `DecodeResult`, then the metrics |

**Why the layers are separate:**
- A path can change its objective, schedule and sampler without touching the data, the model or the evaluation.
- The evaluation depends only on `GeneratedBatch` and the vocabulary, never on model classes.
- This boundary let Fisher-Flow change four things and nothing else (Fisher record §1.2).

## 2. Data

### 2.1 Splits

| Split | Molecules | File |
| --- | --- | --- |
| Train | 96,663 | `data/qm9/smol/train.smol` |
| Validation | 19,835 | `data/qm9/smol/val.smol` |
| Test | 12,930 | `data/qm9/smol/test.smol` |

- **Source.** The files were downloaded from SemlaFlow's Google Drive, as the project owner confirmed.
- **The splits are provisional.** Their exact membership, and whether they match SemlaFlow's split procedure, are not verified.
  - Every run records `split_provenance: "existing project splits; provenance is provisional"`. `--hash-sources` adds the SHA-256 of the train and validation files.
  - Resolve provenance before making a claim that depends on split identity, such as a benchmark comparison. Model work does not need to wait for it.
- **The `.smol` files are never regenerated, renamed or modified.** Preprocessing returns new tensors and never mutates its source.
- **Reading.** The loader reads the nested-pickle layout directly and does not import SemlaFlow. Pickle can execute code, so it loads trusted project files only.
- **Use of each split.** Training uses train only. Selection uses validation only. Test is for final reporting only. The novelty reference and the atom-count prior come from train only.

### 2.2 Coordinate preprocessing

| Choice | Implemented | Why |
| --- | --- | --- |
| Units | Ångström, assumed | `.smol` has no unit field. The project assumes Å by the user's direction |
| Scale | Divide by the fixed `COORD_SCALE = 1.723299503326416` for every split | SemlaFlow's QM9 constant. Its notebook measured it on the raw training coordinates, and its training, evaluation and prediction all use it. The model therefore works in the same units as the code it was adapted from. The constant is fitted on train only and applied unchanged to every stage |
| Not `1.398554801940918` | That value is not used | It is the standard deviation after centering, which is a different statistic. SemlaFlow's helper does **not** center, although its docstring says it does, so the reference constant is the uncentered one |
| Centering | Subtract the arithmetic mean over real atoms | SemlaFlow calls this the centre of mass, but its implementation (`GeometricMol.com`) is the arithmetic mean. Generated molecules have no meaningful translation, and the coordinate prior is centered (§5) |
| Order | Center, then divide | This gives the same result as SemlaFlow's order (divide, then center) |
| Rotation, training only | Uniform over SO(3) with SciPy `Rotation.random` | SemlaFlow draws three independent uniform Euler angles, and that distribution is not uniform over SO(3) |
| No rotation on validation and test | Scaling and centering only | Validation preprocessing is deterministic, so the validation loss is comparable across epochs. SemlaFlow also rotates during validation and evaluation |
| How the rotation is drawn | One rotation per molecule, drawn once when the train split is prepared, from one NumPy generator seeded with `seed + 307`. It is fixed for the whole run | The contract asked for a fresh rotation at every retrieval. The code does not record why it was not done that way. Fixed rotations make a run reproducible whatever the DataLoader worker setup. The EGNN is equivariant and the prior is isotropic, so a rigid rotation of a training molecule leaves the distribution of its loss unchanged, up to float rounding |
| Inverse | Generated coordinates × `COORD_SCALE`. No translation is restored | A generated molecule has no source frame. `inverse_coordinates` uses the stored `CoordinateTransform` (center and rotation), and only reference molecules need it |

Checks:
- The raw sample means are non-zero, so the `.smol` coordinates are not pre-centered.
- The inverse recovers the source coordinates to within `2e-6`.
- Rotation preserves distances and is repeatable for a given generator (`tests/test_qm9_preprocessing.py`).

### 2.3 Vocabularies

| Field | Class IDs | Values |
| --- | --- | --- |
| Atom type | `0–4` | H, C, N, O, F (atomic numbers 1, 6, 7, 8, 9) |
| Formal charge | `0–2` | −1, 0, +1 |
| Bond | `0–4` | `NO_BOND`, `SINGLE`, `DOUBLE`, `TRIPLE`, `AROMATIC` |

- **QM9 only.** These are the only elements and charges that occur in the three splits. SemlaFlow's broader vocabulary is not used. Any other value raises an error and is never mapped silently.
- **Bond IDs.** The sparse `.smol` IDs 1–4 map directly to the four bond types, and dense class 0 means no bond.
- **One source of truth.** The vocabularies are defined in `src/data/qm9_preprocessing.py`, and the decoder reads them from there. `VOCABULARY_VERSION` (`src/decoding/schema.py`) is written into Phase 6 results.
- **Integer labels at the batch boundary.** SemlaFlow builds one-hot tensors with its own index maps. Project IDs are not SemlaFlow IDs, so the mapping is explicit, and the objective builds the simplex inputs itself.
- **Dense bonds.** Each molecule has a symmetric `[N,N]` matrix with `NO_BOND` on the diagonal. Self-bonds and duplicate undirected edges are rejected.
- **The charge labels are a dataset convention, not formal charges.** 21.8 % of molecules carry a charged atom, and 89.6 % of those have a non-zero net charge. The bonds, by contrast, agree with the geometry (Gumbel record §6.3).

### 2.4 Batches and masks

`collate_molecules` returns:

| Field | Shape, dtype | Meaning |
| --- | --- | --- |
| `coords` | `[B,N,3]`, float32 | Scaled, centered coordinates; zero on padding |
| `atom_types` | `[B,N]`, long | Class IDs; padding is a placeholder, never a target |
| `charges` | `[B,N]`, long | Class IDs; same rule |
| `bonds` | `[B,N,N]`, long | Symmetric class IDs; `NO_BOND` on the diagonal and on padding |
| `atom_mask` | `[B,N]`, bool | Real atoms |
| `pair_mask` | `[B,N,N]`, bool | Both atoms real and `i != j`. It does not say whether a bond exists |
| `atom_counts` | `[B]`, long | `atom_mask.sum(1)` |
| `molecule_ids` | tuple | Source IDs |

- **Padding goes to the batch maximum**, not to the bucket limit.
- **The diagonal is excluded from `pair_mask`.** No-self-bond is a convention, not a target. This differs on purpose from the mask helper that some SemlaFlow losses use.
- **Atom counts are explicit.** They are never inferred from the padded width, and the model rejects a count that disagrees with the mask.
- **Bucketing.** `BucketBatchSampler` groups molecules by atom count with limits `(8, 16, 24, 29)`. It shuffles within each bucket, then shuffles the batch order, with seed `data_order_seed + epoch`.
  - Why: the EGNN is dense over pairs, so padding costs `O(N^2)`.
  - 29 is the largest QM9 molecule, and it is also the EGNN's `max_atoms`.
- **Validation batches keep a fixed order** (`shuffle=False`), so the fixed validation draws (§6.2) land on the same molecules every epoch.

## 3. Shared interfaces

### 3.1 Time

- `t ∈ [0, 1]`, with noise at `t = 0` and data at `t = 1`, for coordinates and for every categorical field.
- One `t` per molecule, shared by all of its fields, drawn as `t ~ Uniform(0, 1)` on the closed interval and not clipped.
- Why one time: the fields are generated jointly, and the sampler integrates them on one grid with one model call per step.

### 3.2 `ModelState`: the noisy input

| Field | Shape | Content |
| --- | --- | --- |
| `coords` | `[B,N,3]` | Noisy centered coordinates `x_t` |
| `atom_features` | `[B,N,5]` | Atom-type simplex state |
| `charge_features` | `[B,N,3]` or `None` | Charge simplex state. `None` in Phase 4 |
| `bond_features` | `[B,N,N,5]` | Bond simplex state, mirrored. Zero placeholders in Phase 4 |
| `atom_mask`, `pair_mask`, `atom_counts` | as in §2.4 | |

- **The model never sees clean labels.** Every categorical input is a row-stochastic state on the simplex: `x_t` under Gumbel, and `p = x_t^2` under Fisher.
- **`joint_model_state` builds the state for both training and sampling**, so the model sees the same fields in both modes.
- It rejects a bond state that is not **bitwise** symmetric, or that is non-zero on the diagonal or on invalid pairs. It also rejects charge features that are non-zero on padding. A violation means that a mirroring or masking step was skipped, and the model must not average it away.

### 3.3 `ModelPrediction`: the output

| Field | Shape | Meaning |
| --- | --- | --- |
| `coord_velocity` | `[B,N,3]` | `d x_t / dt`, centered, zero on padding |
| `atom_logits` | `[B,N,5]` | Logits of the clean atom class |
| `charge_logits` | `[B,N,3]` | Logits of the clean charge class |
| `bond_logits` | `[B,N,N,5]` | Logits of the clean bond class; symmetric; zero on the diagonal and on invalid pairs |

- **The coordinate head predicts a velocity, not denoised coordinates.** It is trained directly against the path's analytic target (§5). SemlaFlow predicts coordinates and its integrator converts them; that parameterization is not used here.
- **The categorical heads are clean-class denoisers.** `softmax(logits)` is the predicted clean distribution. Each path builds its own sampler update from it, so the heads never output a categorical velocity. This is why Fisher-Flow needed no new head and no new `EGNNConfig` field.

### 3.4 Objective and `LossReport`

An objective:
1. takes a clean batch and its named RNG streams;
2. builds the noisy state and the targets;
3. calls the model once;
4. returns `LossReport(coord, atom, charge, bond, total, valid_atoms, valid_pairs)`.

The objectives are `CoordinateObjective` (Phase 2), `JointCoordinateAtomObjective` (Phase 4), `JointMolecularObjective` (Phase 5) and `JointMolecularFisherObjective`. The earlier ones are kept unchanged, so their runs stay reproducible.

### 3.5 `GeneratedBatch`: the sampler output

- `coords`: normalized, centered, zero on padding. The decoder applies the inverse scale.
- `atom_types`, `charges`, `bonds`: argmax class IDs, with a symmetric bond matrix.
- `atom_mask`, `atom_counts`: exactly the requested counts.
- Diagnostics: the endpoint states, the per-field margins, and the sampler checks (Gumbel record §5.4).
- `path`: `"gumbel"` or `"fisher"`.

## 4. EGNN

### 4.1 Origin

- **Adapted from SemlaFlow.** `VanillaEgnnLayer`, `VanillaEgnnDynamics` and `VanillaEgnnGenerator` come from `semla-flow/semlaflow/models/egnn.py`.
  - They are vendored into `src/models/` with no SemlaFlow runtime dependency.
  - The reference repository is unchanged.
- **Why the Vanilla EGNN.** It is a compact, inspectable baseline. The larger Semla dynamics were not adopted.
- **What was not taken from SemlaFlow.** Its categorical interpolation, categorical losses and categorical sampler are not used. Every categorical formula comes from the path's own paper.

### 4.2 Forward pass

1. **Node input:**
   - `Linear(atom_features) + Linear(charge_features)`;
   - plus the count embedding: `Embedding(max_atoms + 1, 32)`, then `Linear(32, H)`.
2. **Edge input:**
   - `Linear -> SiLU -> Linear` on the noisy bond state, masked by `pair_mask`.
   - Messages pass over **all valid pairs**, never over a ground-truth bond graph.
3. **Time:**
   - A 64-dimensional sinusoidal embedding, then `Linear -> SiLU -> Linear` to width `H`.
   - It is added to the normalized node state inside every block.
   - The plan also added it to the initial node state. That addition was commented out in `d03f7a6`.
4. **Each block:**
   - Pre-LayerNorm on the node and edge states.
   - Pair input `[h_i, h_j, e_ij, ||x_i - x_j||^2]`, then the message MLP.
   - A sigmoid gate on each message, SemlaFlow's `phi_att`.
   - A mean over valid neighbours, with the degree clamped to at least 1.
   - Then three updates:
     - **Node:** a residual update from `[LN(h), aggregate]`.
     - **Edge:** a residual update from `[LN(e), message]`. It is then symmetrized as `0.5 (e + e^T)` and masked.
     - **Coordinate:** a scalar MLP on the pair input, times the unit vector `(x_i - x_j) / sqrt(d^2 + 1e-8)`, averaged over neighbours. Coordinates are re-centered after every block.
5. **Velocity output:**
   - `coord_velocity = x_L - x_0`, the sum of the layerwise updates.
   - `CoordinateVelocityHead` masks it and centers it over real atoms.
6. **Categorical heads:**
   - **Atom and charge:** `Linear -> SiLU -> Linear` on the node states.
   - **Bond:** an MLP on `[h_i + h_j, |h_i - h_j|, e_ij]`, then `0.5 (L + L^T)`, masked on the diagonal and on invalid pairs.

**Why the design:**
- **Equivariance.** A scalar times a relative vector makes the coordinate output rotate with the input, and every logit is an invariant scalar.
- **Bond-logit symmetry.** The bond features are symmetric in `i` and `j`, and the head also averages the logits explicitly, so the symmetry holds even if the projection changes.
- **A latent edge state that evolves.** It lets the noisy bond state inform the node and coordinate updates. This turned out to matter: adding charges and bonds in Phase 5 halved the effective coordinate error, and the bond state is the likely carrier (Gumbel record §11.2).
- **Centering at every layer.** It removes numerical drift of the center before the next block.

### 4.3 `EGNNConfig`

| Field | Class default | Phase 5 / Fisher recipe |
| --- | --- | --- |
| `num_layers` | `4` | **`9`** |
| `hidden_dim` | `128` | **`256`** (8.79 M parameters) |
| `time_embedding` / `time_embedding_dim` | `"sinusoidal"` / `64` | same |
| `count_embedding_enabled` / `count_embedding_dim` / `max_atoms` | `True` / `32` / `29` | same |
| `atom_feature_dim` / `charge_feature_dim` / `bond_feature_dim` | `5` / `3` / `5` | same |
| `atom_classes` / `charge_classes` / `bond_classes` | `5` / `3` / `5` | same |
| `normalization` | `"pre_layer_norm"` | same |
| `neighbor_aggregation` | `"mean"` | same |
| `residual` / `edge_state_updates` | `True` / `True` | same |
| `dropout` | `0.0` | same |
| `coordinate_epsilon` | `1e-8` | same |

- **The config is serialized into every checkpoint.** A resume refuses a different `model_config`.
- **`time_embedding`, `normalization` and `neighbor_aggregation` accept only the values shown.** Other options were never implemented.
- **The capacity, 9/256, was chosen on 2026-11-26** (gate G1, Gumbel record §1.3).
  - 4/128 was saturated at an effective coordinate error of about 0.08 Å.
  - 9/256 matched a run with ten times the training budget, using a tenth of the steps.
  - 4/128 remains the Phase 2 coordinate baseline.

### 4.4 Atom-count conditioning

- **The exact count is used in both modes.** Training reads it from the mask, and sampling uses the requested count.
- **The embedding adds to each real node's initial state**, and padded nodes stay zero.
- **The mask stays authoritative for padding.** The count embedding supplements it and does not replace it.
- **A count above `max_atoms = 29` raises an error.** The data contract and the config would have to be extended deliberately first.
- Why: the count is known exactly at training and at generation, so conditioning on it is free and consistent.

### 4.5 Input validation and its cost

`predict` checks:
- the tensor shapes;
- `atom_counts == atom_mask.sum(1)`, with counts positive and at most `max_atoms`;
- the exact `pair_mask` convention;
- bond-feature symmetry (`allclose`);
- `t ∈ [0, 1]`.

These checks are the main per-step host syncs that slow training on MPS (Gumbel record §11.4 item 9).

### 4.6 Verified properties

`tests/test_egnn_model.py` checks:
- rotation equivariance of the velocity and invariance of the logits;
- reflection equivariance;
- translation invariance;
- permutation equivariance;
- outputs on real atoms that do not depend on padding;
- a centered velocity that is zero on padding;
- an effect of the time and count conditioning;
- gradients that reach every parameter.

## 5. Coordinate flow

```text
z_raw ~ N(0, sigma_coord^2 I)       per real atom and component
z     = z_raw - mean_real_atoms(z_raw)
x_t   = (1 - t) z + t x
v     = x - z
L     = masked MSE(coord_velocity, v)
```

| Choice | Implemented | Why |
| --- | --- | --- |
| Path | SemlaFlow's linear interpolation, with the project's centered Gaussian prior | Simple, with an analytic velocity target. SemlaFlow's sampled-molecule prior, optimal-transport matching and interpolation noise are not used; each would be a new, recorded path |
| Prior | Centered isotropic Gaussian, `sigma_coord = 1.0` in normalized units (`CoordinatePathConfig`, stored in every checkpoint) | Generated coordinates must stay centered. After centering, the per-molecule noise is correlated, which is intended. Tune the prior through `sigma_coord`, never through the preprocessing scale |
| Masks | `atom_mask` applies to the noise, the state, the target, the prediction and the loss | Padding contributes nothing |
| Sampler | Euler on `t_n = n/N`, `n = 0 .. N-1`; `coords <- center(coords + dt * v)` | Re-centering at every step removes drift |
| Steps | `N = 100` | In Phase 2, 50–100 steps were enough for structure. In the Phase 4 sweep, going from 100 to 1,000 steps changed little, so the error is in the model (Gumbel record §5.2) |

**Phase 2 result.** The release checkpoint is `checkpoints/release/coordinate_baseline_B_batch32_3M_best.pt`.
- Model and run: 4/128 with 1.06 M parameters, batch 32, 93,713 steps, LR `1e-4`.
- Validation coordinate loss: 1.075.
- Samples (500, at 100 steps), against 5,000 training molecules:
  - finite and centered;
  - 98.6 % pass the geometry checks (no pair under 0.7 Å, no atom without a neighbour within 2.0 Å);
  - pair-distance W1 0.039 Å;
  - nearest-neighbour W1 0.031 Å.
- The remaining gap is bond-length precision. The C–H peak is spread over about ±0.05 Å. Phase 4 found that more steps, more training and more capacity do not close it. Adding the bond state in Phase 5 halved it, and it is still not closed (Gumbel record §11).
- Pooled distance metrics are not a ranking metric: a pooled histogram can match while every molecule is wrong (Gumbel record §6.1).

**Open item:** the loss in the last `t` bin, `[0.9, 1)`, is above the loss in `[0.8, 0.9)`. This fits an ill-conditioned target as `t -> 1`, but it has not been tested (Gumbel record §11.4 item 4).

## 6. Loss and training

### 6.1 Loss

| Choice | Implemented | Why |
| --- | --- | --- |
| Reduction | First over valid entries within each molecule, then an equal-weight mean over molecules with at least one valid entry | The padded width and the molecule size do not change the weighting. Neither paper specifies a reduction |
| Coordinate term | The squared error is averaged over the three components of each real atom, then over atoms, then over molecules | Each real atom has equal weight |
| Atom and charge terms | Cross-entropy of the clean label against `softmax(logits)`, over real atoms | The denoising objective of both papers |
| Bond term | Cross-entropy over valid `i < j` pairs, each pair counted once | A bond is one variable per unordered pair. A 1-atom molecule has no bond term and is left out of the bond mean |
| Weights | `LossWeights` all `1.0` | Final weights should not be guessed. A weighted run was pre-registered but its trigger did not fire (Gumbel record §4.2). The Fisher comparison holds the weights fixed (Fisher record §1.3) |
| Time weighting | `LossTimeWeighting(kind="none")` | `"flowmol"` (Fisher-Flow's released QM9 weighting) is in the code, unused, and refused under `--path fisher` |
| Class weighting | None | The 88 % `NO_BOND` imbalance is a within-field problem. Class weights would depart from the papers' NLL and would be a separate, recorded experiment |

Compare runs on the unweighted per-field terms, never on `total` (Gumbel record I13).

### 6.2 `TrainingConfig` and the recipe

The recipe lives in `jobs/joint_train_full.slurm` and `jobs/fisher_train_full.slurm`. It is not the default of any single place:
- `TrainingConfig` defaults to batch 128 for 100 epochs.
- The training scripts default to `--learning-rate 3e-4` and to a 4/128 model.

A run outside the jobs must therefore pass every recipe value explicitly.

| Setting | Recipe | Why |
| --- | --- | --- |
| Optimizer | AdamW, one parameter group, weight decay `1e-4` on every parameter | — |
| Learning rate | `1e-4` | The `TrainingConfig` default since `d03f7a6` (2026-11-14). The Phase 2 batch sweep and every later run used it. The plan's starter value was `3e-4`; no full-data run at `3e-4` is recorded |
| Schedule | Linear warmup over the first 5 % of optimizer steps, then cosine decay to `1e-6`. The scheduler steps after each optimizer update | — |
| Batch | `32`, bucketed `(8, 16, 24, 29)`, `drop_last=False` | `jobs/coordinate_batch_sweep.slurm` trained batches of 32, 64 and 128 on the same 3 M molecules, and the batch-32 run became the release checkpoint. The 64 and 128 results are not kept in the repository |
| Duration | `max_optimizer_steps = 93,750` (about 31 epochs). Exactly one of epochs or steps may be set | The same budget as the Phase 2 and Phase 4 baselines, so runs are paired |
| Gradients | No accumulation (`1`). Clip the global norm to `1.0` after backward and before the optimizer step | — |
| Precision | float32 | The correctness baseline. Mixed precision was never needed |
| EMA | None | Not implemented |
| Validation | Once per epoch, on the full validation split, with fixed draws reseeded every epoch. It consumes no training RNG | Checkpoint selection compares like with like. Validation over the full split reproduces a checkpoint's own metrics to `1e-10` |
| Checkpoints | `best.pt` (minimum validation `total`; on a tie the earliest wins) and `last.pt` | Selection within a run uses `total`; comparison across runs does not (§6.1) |
| Seeds | Root seed `0`. Named streams derive from it: coordinate `+101`, data order `+211`, augmentation `+307`, validation `+1,000,003`. Each categorical field has its own stream (Gumbel record §4.3; Fisher record §8.2) | Comparisons are paired and ablations attributable. `TrainingConfig` refuses two streams with the same seed |
| Data loader | `num_workers = 0`; loader generator `data_order_seed + 1` | Simple reproducibility. Worker seeding was never validated, so do not raise the worker count without doing that |
| Resume | Restores the model, optimizer, scheduler, epoch, global step, sampler epoch and every RNG state | It refuses a different objective, path config, loss weights or model config, and names the field that changed |
| Where | On the cluster, through Slurm. Local runs are unit tests and smoke checks only | — |

### 6.3 What a checkpoint records

- `format_version = 1`;
- the model, optimizer and scheduler states, and their configs;
- `model_config` (the `EGNNConfig`) and `training_config` (with every seed resolved);
- the objective metadata: the objective name, loss terms, loss weights and reduction, the coordinate and categorical path configs, the time sampling and the stream names;
- `rng_state`;
- `run_metadata`:
  - source paths and molecule counts;
  - the provenance note and the augmentation policy;
  - seeds and software versions;
  - optionally, the split SHA-256 hashes;
  - for the four-field objective, the training class statistics.

Checkpoints do not store `COORD_SCALE` or the vocabulary. Both are constants in `src/data/qm9_preprocessing.py`, so changing either breaks every existing checkpoint without warning.

## 7. Sampling

1. **Atom counts** come from `EmpiricalCountPrior`: the atom-count histogram of the training split only, sampled with `torch.multinomial`.
   - Why: counts may be fitted on training data only, and the empirical histogram was the plan's initial policy.
   - A learned count model would plug in behind the same `sample(num, generator)` call.
2. **Masks are built from the requested counts.** Coordinates start from the centered Gaussian prior, and each categorical field starts as its path specifies.
3. **Each step makes one EGNN call on the joint state.**
   - Coordinates take the Euler step of §5.
   - Each categorical field takes its path's update: Gumbel record §5 or Fisher record §5.
4. **Decoding** is argmax per field at `t = 1`. Bonds are decoded on `i < j` and mirrored.

- **Fields.** `check_trained_fields` refuses unless the sampled fields *equal* the checkpoint's loss terms.
- **Pairing.** For a given seed and chunk size, the sampler gives the same atom counts and the same coordinate noise across checkpoints, starts, step counts and paths. The chunk size is therefore a pairing constant (Gumbel record §9).
- **Output.** The coordinates stay normalized. Conversion to Å happens in the decoder.

## 8. Decoding and evaluation boundary

- **Inputs.** The decoder reads only `GeneratedBatch`, the vocabulary and `COORD_SCALE`. Evaluation never calls model or sampler internals.
- **Pipeline.** `GeneratedBatch` → schema and vocabulary validation → RDKit graph and conformer → sanitization → connectivity and geometry reports.
- **Rules carried over from the plan** (`PHASE6_PLAN.md` §4, §6):
  - the count is never inferred from the padded width;
  - an asymmetric bond matrix is a recorded failure, not something to symmetrize;
  - no `AddHs` and no repair;
  - aromatic bonds keep their flag;
  - disconnected molecules are kept;
  - every attempt gets a `DecodeResult`;
  - `attempted` never shrinks;
  - a zero denominator reports `n/a`;
  - novelty is measured against the canonicalized training split only;
  - no stereochemistry is inferred from 3D.
- **Departures recorded in `PHASE6_PLAN.md` §12.2.** There are no implicit hydrogens (`SetNoImplicit(True)`). Closed-shell validity is reported alongside validity.
- **Two metric families:**
  - EDM distance-based stability, with the `neutral` table as primary (Gumbel record §6);
  - RDKit validity (`PHASE6_PLAN.md` §12, [`SEED_SWEEP_FINDINGS.md`](../Results/SEED_SWEEP_FINDINGS.md)).
- **The data sets ceilings on both.**
  - Real QM9 scores 0.993 atom and 0.951 molecule stability.
  - The whole training split decodes to RDKit validity 0.9979.
  - Only 0.7972 of training molecules are closed-shell. The cause is in the labels: the charge convention, and oximes whose C=N is labelled single.

## 9. Not adopted from the original plan

| Planned | Now | Why |
| --- | --- | --- |
| A fresh random rotation at every retrieval | One fixed rotation per molecule per run | §2.2 |
| Time embedding added to the initial node state as well as in every block | Every block only | Removed in `d03f7a6`, with no recorded reason |
| Starter learning rate `3e-4` and batch `128` | `1e-4` and `32` | §6.2 |
| Starter capacity 4/128 | 9/256 for Phases 4–5 and Fisher | §4.3 |
| EMA and mixed precision | Not implemented | Never needed for the float32 baseline |
| DataLoader workers above 0 | `num_workers = 0` | Worker seeding was never validated |
| Vocabulary and preprocessing versions stored in checkpoints | Not stored | §6.3 |
| A learned atom-count model | Not implemented | The training-split prior is in use (§7) |
| Sparse candidate edges | Dense over all valid pairs | QM9 molecules have at most 29 atoms |
| Ablations of the categorical-path hyperparameters | Not run | Both paths use their papers' defaults |

## 10. Code map

| File | Content |
| --- | --- |
| `src/data/qm9_data_loader.py` | `RawMolecule`, `Qm9Split`, `load_qm9_split(s)`. Reads `.smol` without SemlaFlow |
| `src/data/qm9_preprocessing.py` | `COORD_SCALE`, the vocabularies, `encode_*` / `decode_*`, `dense_bond_classes`, `preprocess_coordinates`, `inverse_coordinates`, `preprocess_molecule`, `CoordinateTransform`, `PreparedMolecule` |
| `src/data/batching/batcher.py` | `collate_molecules` |
| `src/data/batching/qm9_bucket_sampler.py` | `BucketBatchSampler`, `DEFAULT_BUCKET_SIZES = (8, 16, 24, 29)` |
| `src/models/egnn.py` | `EGNNConfig`, `ModelState`, `ModelPrediction`, `VanillaEgnnLayer`, `VanillaEgnnDynamics`, `VanillaEgnnGenerator` |
| `src/models/heads.py` | `CoordinateVelocityHead`, `CategoricalPredictionHead`, `BondPredictionHead` |
| `src/models/molecular_generator.py` | `MolecularGenerator`, the public model entry point |
| `src/flows/coordinate_flow.py` | `CoordinatePathConfig`, `CoordinateFlow`, `sample_gaussian_noise`, `interpolate_coordinates`, `target_velocity`, `center_coordinates` |
| `src/flows/joint_path.py` | `joint_model_state`, `NoisyMolecularBatch`, and the joint paths of Phase 4, Phase 5 and Fisher |
| `src/flows/atom_count_prior.py` | `EmpiricalCountPrior` |
| `src/flows/sampler.py` | `sample_coordinates` (Phase 2), `sample_molecules`, the sampler configs, `GeneratedBatch`, `check_trained_fields` |
| `src/training/losses.py` | `LossWeights`, `LossTimeWeighting`, `LossReport`, the per-molecule reductions, `categorical_cross_entropy` |
| `src/training/objectives.py` | The four objectives (§3.4) |
| `src/training/trainer.py` | `TrainingConfig`, `fit` and its wrappers, checkpointing and resume checks |
| `scripts/train_coordinate_baseline.py`, `scripts/train_joint_baseline.py` | Phase 2 training; Phase 4, Phase 5 and Fisher training |
| `scripts/evaluate_coordinates.py`, `scripts/evaluate_joint.py`, `scripts/evaluate_molecules.py` | Point-cloud, joint-sample and RDKit evaluation |
| `scripts/verify_qm9_batching.py`, `scripts/smoke_test_egnn_qm9.py` | Data-layer and model smoke checks on real QM9 |
| `tests/test_qm9_data_loader.py`, `tests/test_qm9_preprocessing.py`, `tests/test_qm9_bucket_sampler.py` | The data contract |
| `tests/test_egnn_model.py`, `tests/test_coordinate_flow.py`, `tests/test_sampler.py` | The model, the coordinate path and the coordinate sampler |

## Guardrails

- Never regenerate, rename or delete the `.smol` files.
- Do not modify the SemlaFlow reference repository. Keep all project code and documentation under `RMSW-molecular-generation/`.
- Do not install packages or edit dependency files without approval.
- Do not change any of the following without a recorded decision, because each breaks existing checkpoints, pairing or both:
  - `COORD_SCALE`;
  - the vocabulary order;
  - the bucket limits or `max_atoms`;
  - the stream offsets;
  - the centering convention.
- Do not run training or large-scale sampling locally. Heavy work goes to the cluster as a Slurm job.
- Select on validation data only, and keep test metrics for final reporting.
