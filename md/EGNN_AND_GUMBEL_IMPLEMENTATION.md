# QM9 Molecular Generation: Model Implementation Plan

## Purpose and current state

This document is the implementation specification for the first generative baseline in `RMSW-molecular-generation`. The goal is unconditional 3D molecular generation on the available QM9 `.smol` splits, with atom count supplied by a simple training-set prior in the first version.

The project currently has data loading, preprocessing, batching, and data-layer checks. It does **not** yet have a generative model, objective, trainer, sampler, molecule reconstruction, or generation evaluation. The shared model boundary is described in [`MODEL_INTERFACE_SPEC.md`](MODEL_INTERFACE_SPEC.md); this plan makes the first model and its training/sampling path concrete.

Do not regenerate, rename, or modify source `.smol` files as part of model implementation. The current preprocessing contract and its assumptions are in [`QM9_preprocessing_contract.md`](QM9_preprocessing_contract.md).

## Target model and implementation phases

The target is a **joint EGNN molecular generator** with:

1. Continuous flow matching for 3D coordinates.
2. A categorical flow for atom types, formal charges, and undirected bond categories. Gumbel and Fisher–Rao are candidate continuous-simplex paths; select a path only after deriving and checking its objective and sampler.
3. An EGNN backbone that predicts coordinate velocity and clean categorical logits from the current noisy molecular state and time.
4. A sampler that uses explicit atom counts, integrates all generated fields, decodes a symmetric molecule, and passes it through shared conversion and evaluation code.

This is one joint model with separate paths and loss terms for continuous and categorical variables. Gumbel relaxation is not applied to coordinates. The target has no property guidance, classifier guidance, score-matching variant, or learned atom-count model. Build it in these six phases, and do not start joint molecular generation before the component paths work independently:

1. **Phase 1 — Reproduce the Vanilla EGNN baseline.** Copy and adapt SemlaFlow's Vanilla EGNN into this project's `src/models/`. Implement the project's input/output interfaces, direct coordinate-velocity head, count conditioning, and masks. Check gradients, rotation equivariance/invariance, permutation consistency, padding, and centered velocity.
2. **Phase 2 — Reproduce coordinate Flow Matching.** Implement the declared coordinate interpolation, objective, and sampler with the EGNN. Generate untyped 3D point clouds for explicit or training-prior counts. Check held-out velocity loss, finite centered samples, integration stability, radius of gyration, and permutation/rotation-invariant pair-distance distributions against QM9. This phase does not claim chemical generation.
3. **Phase 3 — Implement categorical Flow Matching.** Start with atom types only. Derive the selected categorical path, prior, conditional and marginal velocity, objective, endpoint behavior, and decoder. Compare candidate Gumbel and Fisher–Rao paths where appropriate. Check the implementation on small synthetic categorical distributions before using QM9.
4. **Phase 4 — Joint coordinate and atom generation.** Combine the working coordinate and atom paths with the same EGNN. Do not provide clean coordinates or labels as model inputs. Verify joint training does not destabilize either modality.
5. **Phase 5 — Add charges and bonds.** Add charge and undirected-bond heads and their categorical paths. Enforce exact bond symmetry and canonical upper-triangle sampling, loss, and integration.
6. **Phase 6 — Molecular evaluation.** Add RDKit reconstruction and measure conversion, validity, uniqueness, novelty, connectedness, geometry, and distribution metrics with the denominators specified below.

Keep configs, seeds, checkpoints, and results for each phase. Reuse the common model interface; do not carry phase-specific debug conditions into joint training or sampling.

### Initial atom-count policy

For training, `atom_counts` comes from the clean batch. For unconditional sampling, draw each count from the empirical atom-count distribution of the **training split only**. Construct `atom_mask` from those requested counts, and set padded coordinates/features to zero. Never infer a generated count from padded width. Record the count prior and its seed in the run configuration. A learned count model is a later experiment behind the same sampler interface.

## Model state and prediction interface

Keep clean targets as integer IDs in the batch. Build a separate floating-point noisy state for each model call:

| Tensor | Shape | Meaning |
| --- | --- | --- |
| `coords_t` | `[B,N,3]` | Centered, normalized noisy coordinates |
| `atom_features_t` | `[B,N,5]` | Noisy atom simplex vectors in `[H,C,N,O,F]` order |
| `charge_features_t` | `[B,N,3]` | Noisy charge simplex vectors in `[-1,0,+1]` order |
| `bond_features_t` | `[B,N,N,5]` | Noisy bond simplex vectors in `[NO_BOND,SINGLE,DOUBLE,TRIPLE,AROMATIC]` order |
| `time` | `[B]` | Shared continuous time in `[0,1]`, noise at 0 and data at 1 |
| `atom_mask` | `[B,N]` | Real atom positions |
| `pair_mask` | `[B,N,N]` | Both atoms are real and the pair is off-diagonal |
| `atom_counts` | `[B]` | Explicit number of real atoms |

The model returns a common `ModelPrediction` equivalent to:

| Output | Shape | Interpretation |
| --- | --- | --- |
| `coord_velocity` | `[B,N,3]` | Predicted coordinate derivative `d coords_t / dt` |
| `atom_logits` | `[B,N,5]` | Logits for the clean atom class |
| `charge_logits` | `[B,N,3]` | Logits for the clean formal-charge class |
| `bond_logits` | `[B,N,N,5]` | Logits for the clean bond class; symmetric by construction or explicit symmetrization |

All real-atom and valid-pair predictions must be finite. Coordinate output on padding and bond output on invalid pairs is ignored. Clean labels and masks retain the data contract in `MODEL_INTERFACE_SPEC.md`.

The state/output table above describes the full target model. Earlier phases may disable unneeded modalities and heads while reusing the same EGNN blocks and config. Phase 2 has coordinates/time/counts only; Phase 3 develops the atom flow independently on synthetic distributions; Phases 4–6 use progressively joint noisy-state inputs and never supply clean coordinates to the atom head.

### Undirected-bond symmetry invariant

Bond classes represent **one variable per unordered atom pair**. Define `upper_pair_mask = pair_mask & triu(ones(N,N), diagonal=1)` and use it as the canonical set for bond path sampling, loss, prior-frequency estimation, and sampling updates. The full bond feature tensor may be stored as `[B,N,N,K_bond]` for dense EGNN operations, but its two directed slots are mirror copies of the same variable, not independent random variables.

Enforce the invariant `bond_features_t[:,i,j,:] == bond_features_t[:,j,i,:]` at every time:

1. During training path construction, sample the selected categorical path once for each valid `i < j` pair, then copy that exact state to `(j,i)`. Never draw independent noise for the two directed slots.
2. Produce symmetric clean-class probabilities/logits from the EGNN, as already specified. Compute categorical marginal velocity only on canonical upper-triangle pairs and mirror that velocity exactly to the lower triangle.
3. Initialize each unordered pair once from the selected path's derived prior. At every sampler step, integrate only `i < j`, then mirror the updated state. Do not independently normalize, clamp, sample, or update the reverse directed entry.
4. Keep the diagonal and padded pairs outside the categorical process: their simplex feature vectors and velocities are all zeros at every time, and their masks are false. The clean integer bond-label matrix may store class ID `0` (`NO_BOND`) on its diagonal for data-schema compatibility; that diagonal label is always excluded from path, loss, prior statistics, and integration. After decoding, the integer adjacency matrix uses `NO_BOND` ID `0` on the diagonal and padded entries.

Check symmetry after path construction and after every integration step, not only after final class decoding. The lower triangle is a mirrored storage view; only the upper triangle contributes to bond-loss counts or categorical RNG draws.

## EGNN design and SemlaFlow implementation base

Use the local SemlaFlow EGNN and coordinate flow-matching code as implementation starting points. Vendor/adapt the `VanillaEgnnLayer`, `VanillaEgnnDynamics`, and `VanillaEgnnGenerator` implementation into this project's own `src/` modules, replacing Semla-specific imports and wrappers as needed so the baseline has no SemlaFlow runtime dependency. Leave the reference repository unchanged. Retain source attribution and any applicable license notice when copying code.

- [`semla-flow/semlaflow/models/egnn.py`](../../semla-flow/semlaflow/models/egnn.py): use `VanillaEgnnLayer`, `VanillaEgnnDynamics`, and `VanillaEgnnGenerator` as the copied/adapted baseline for pairwise invariant messages, scalar coordinate updates along relative coordinate vectors, stacked equivariant dynamics, and the molecular input/output projections. Replace its package-specific `MolecularGenerator` inheritance and adapt its inputs, outputs, masks, heads, and edge-state handling to this project's `ModelState` and `ModelPrediction` contracts.
- [`semla-flow/semlaflow/models/semla.py`](../../semla-flow/semlaflow/models/semla.py): consult `MolecularGenerator` and `SemlaGenerator` for model boundaries, count conditioning, and symmetric edge prediction. Do not replace the compact EGNN baseline with the larger Semla dynamics.
- [`semla-flow/semlaflow/data/interpolate.py`](../../semla-flow/semlaflow/data/interpolate.py) and [`semla-flow/semlaflow/models/fm.py`](../../semla-flow/semlaflow/models/fm.py): reuse/adapt the separation between path construction, objective, molecular network, and integrator, plus the linear coordinate interpolation mechanics. Do not copy Semla's categorical interpolation, categorical losses, or categorical sampler into the Gumbel model.

The copied EGNN is a starting implementation, not a drop-in generator. Adapt it to these invariants:

1. Project noisy atom and charge simplex features into invariant node features; add projected time and enabled atom-count embeddings. Do not use clean atom or charge labels as inputs.
2. Project the current noisy bond simplex features into edge states. Use all valid atom pairs for message passing; do **not** build the generation-time graph from ground-truth bonds. Keep and update the latent edge state through the EGNN blocks so noisy bond context can inform node and coordinate predictions.
3. Follow the Semla EGNN pair-message pattern using two node states, squared distance `||x_i-x_j||^2`, and edge features. Mask invalid pairs before aggregation and use a masked, degree-stable node aggregation. Keep the first network dense over valid pairs (`O(BN^2)`); sparse candidates are a later optimization and must preserve a no-bond mechanism for excluded pairs.
4. Preserve the scalar-times-relative-coordinate update so coordinate outputs are rotation-equivariant and node states/logits remain invariant scalars. Mask padded updates and center predicted coordinate velocity over real atoms.
5. Add project-specific atom, charge, and bond heads. Build bond logits from symmetric pair information (or symmetrize ordered-pair outputs with `(logits_ij + logits_ji) / 2`); mask invalid and diagonal pairs. The bond state/path/sampler still use only canonical upper-triangle variables and mirror them exactly.

Semla's generator returns predicted coordinates, and its integrator converts those to a coordinate velocity. This project predicts `coord_velocity` directly, trained against the selected path's analytic target. Do not return `x_L` as though it were a velocity or silently substitute Semla's clean-coordinate parameterization. Categorical heads use the path/objective selected after the Gumbel derivation gate. Preserve the project's names, masks, vocabularies, and common prediction interface.

### Starter `EGNNConfig`

Use one serializable `EGNNConfig` so architecture choices are recorded in every checkpoint. Start with the Semla Vanilla EGNN organization and map these starter dimensions to its input projections, dynamics, and heads. Values below are an initial reproducibility baseline, **not experimentally validated optima**. Keep fields configurable; record any deviations in the run manifest.

| Parameter | Initial choice | Meaning |
| --- | --- | --- |
| `num_layers` | `4` | Number of EGNN message/update blocks; allow 4–6 in config |
| `hidden_dim` | `128` | Node and latent edge width; allow 128 or 256 |
| `time_embedding` | Sinusoidal, 64 features, then `Linear(64,H) -> SiLU -> Linear(H,H)` | One shared embedding of scalar `t`; add to initial node state and inject into every block's node/message inputs |
| `count_embedding` | Enabled, dimension 32, `max_atoms=29` | Learned embedding for exact count, projected to `hidden_dim` and broadcast to real nodes |
| `message_mlp` | Semla Vanilla EGNN pattern, hidden width `H`, SiLU | Edge message from `h_i`, `h_j`, edge state, and squared distance |
| `node_update_mlp` | Semla Vanilla EGNN pattern, hidden width `H`, SiLU | Node update from node state and aggregated incoming messages |
| `edge_update_mlp` | Project-specific residual update, hidden width `H`, SiLU | Update latent edge state at each block from its prior state and current message |
| `coordinate_update_mlp` | Semla Vanilla EGNN pattern, hidden width `H`, SiLU, scalar output | Scalar coefficient for the relative-coordinate update |
| `activation` | SiLU | Activation used in MLPs |
| `residual` | Enabled | `h <- h + delta_h` and `e <- e + delta_e`; coordinates update by `x <- x + delta_x` |
| `normalization` | Pre-LayerNorm on node and edge hidden states; no coordinate-vector normalization | Apply per node/pair before the corresponding block MLPs; mask after updates |
| `dropout` | `0.0` | Configurable dropout on scalar MLP hidden activations only |
| `neighbor_aggregation` | Mean over valid neighbors | Adapt Semla's aggregation to valid-pair counts; zero when there are no valid neighbors |
| `edge_state_updates` | Enabled | Update latent edge state at every block, as specified below |
| `coordinate_epsilon` | `1e-8` | Added under the square root when normalizing relative vectors |

Adapt the Semla layer input to include the current latent edge state and time conditioning. Use pair messages from `[h_i^t, h_j^t, e_ij, ||x_i-x_j||^2]`; mask invalid pairs; update node and edge states; and compute coordinate updates as a scalar coefficient times `(x_i - x_j) / sqrt(||x_i-x_j||^2 + epsilon)`. Aggregate over valid neighbors and keep a one-atom molecule's pair and coordinate updates zero. Sum the layerwise equivariant coordinate updates and center the result over real atoms to produce `coord_velocity`; do not return `x_L` as a denoised-coordinate prediction. Time must condition every block (by additive embedding or an equivalent documented injection), and the chosen injection must pass the equivariance and permutation checks.

Initialize the latent edge state by projecting the **current noisy bond simplex features** through a learned input projection. Update this latent state at every EGNN block; do not repeatedly replace it with the original bond features. The clean/noisy bond simplex input tensor itself remains unchanged during a model call. Predict final bond logits from the final pair states and symmetrize logits across `(i,j)` and `(j,i)` before loss/sampling. The resulting logits and probabilities must be symmetric; the bond path and sampler still operate on canonical pairs only. This lets bond context evolve jointly with atom and coordinate context while preserving symmetric bond predictions.

### Atom-count conditioning

Enable an explicit learned count embedding in the starter model. `atom_counts` is already known from the mask during training and is explicitly requested during generation, so use the exact same count value in both modes. Add the projected count embedding to each real node's initial scalar state; padded nodes remain zero after masking. Set `max_atoms=29` for the current QM9 contract and raise a clear error for larger counts until the configuration and data contract are deliberately extended. The atom mask must still be passed independently and remains authoritative for padding; the count embedding supplements rather than replaces it. Store `count_embedding_enabled`, `count_embedding_dim`, and `max_atoms` in `EGNNConfig` and checkpoint metadata.

## Training paths and objective

Use a model time parameter `t` in `[0,1]`. The coordinate path uses `t=0` for its noise prior and `t=1` for data coordinates. The categorical path's source and endpoint meanings remain subject to the derivation gate; share one sampled time across modalities only if the selected categorical construction supports that coupling.

### Training-time sampling distribution

Make time sampling an explicit `TimeSamplingConfig`, serialized with the run. The initial choice is one independent time per molecule and batch item:

```text
t_b ~ Uniform(0, 1), independently for b = 1..B
```

Use that same `t_b` for coordinates and categorical features only if the selected categorical path's derivation supports a shared time parameter. Otherwise define and record a separate categorical time sampler rather than silently changing its distribution. Sample time independently of the clean molecule and atom count. Use a dedicated training-time RNG stream. For validation, use a fixed time/noise stream or a deterministic, documented schedule reused across epochs so validation objective changes are comparable. Record endpoint handling; do not sample exactly singular endpoints if the selected path is undefined there.

### Coordinate path

Use Semla's linear coordinate interpolation mechanics with this project's declared prior. For clean normalized centered coordinates `x`, draw independent Gaussian noise per real atom and coordinate component, then center it over real atoms:

```text
z_raw ~ N(0, sigma_coord^2 * I)
z = z_raw - mean_real_atoms(z_raw)
x_t = (1 - t) * z + t * x
v_target = x - z
L_coord = masked_squared_error(coord_velocity, v_target)
```

The same linear interpolation is used at each real atom; apply `atom_mask` to noise, state, target, prediction, and loss. Center both endpoint point clouds and center predicted velocity per molecule. This adapts Semla's linear coordinate path while retaining the project's explicit centered Gaussian prior; do not substitute Semla's sampled-molecule prior, optional optimal-transport matching, or interpolation noise without defining and recording a new path. `sigma_coord` is an explicit positive field in `CoordinatePathConfig`, nested in the serializable top-level model/run configuration, initially `1.0` in the already normalized coordinate units. Store it in every checkpoint; do not alter the preprocessing scale to tune the prior. After centering, the noise atoms are correlated (the per-molecule covariance is the centered projection of `sigma_coord^2 I`), which is intentional because generated coordinates must remain centered.

### Categorical path: mathematical design gate

Gumbel and Fisher–Rao are candidate methods, not settled implementation specifications. Derive and compare candidates on synthetic categorical distributions before selecting one for QM9. For Gumbel specifically, the training interpolant and zero-Gumbel inference velocity must not be combined as if they were automatically the derivative and marginal flow of one path. The paper defines a Gumbel-perturbed interpolant in Eq. 9, derives a noise-dependent conditional derivative in Eq. 10, and then gives a zero-Gumbel conditional velocity in Eq. 13 for inference. Equation 13 is the derivative of the zero-Gumbel path; it omits the time derivative contribution of the sampled Gumbel terms in Eq. 9. In addition, for finite `lambda`, `tau(1) = tau_max * exp(-lambda)` is positive, and with finite Gumbel perturbations the target class need not be the largest perturbed logit. Therefore this plan does **not** assume that the stated Gumbel training path ends at a one-hot target, that its initial law is independent/uniform noise, or that the zero-noise inference field transports the training path's marginal. See the primary paper, [Gumbel-Softmax Flow Matching](https://arxiv.org/abs/2503.17361), §§3.1–3.2 and Appendix C.

For clarity, differentiating the Eq. 9 interpolant while holding the sampled noise fixed gives the following identity. Set `a_i = 1[i == k] + g_i / beta`; since `tau'(t) = -lambda * tau(t)`, the exact derivative is

```text
u_i = (lambda / tau(t)) * x_t[i] * (a_i - sum_j x_t[j] * a_j)
```

This depends on the sampled `g_i`. Setting `g=0` reduces it to the paper's Eq. 13, `(lambda / tau) * x_t[k] * (e_k - x_t)`, which is a different deterministic conditional path. Also, in the zero-temperature limit of the noisy Eq. 9 path, `argmax_i x_t[i]` is the argmax of `1[i == k] + g_i / beta`, not necessarily `k`; for standard independent Gumbels its target-win probability is `exp(beta) / (exp(beta) + K - 1)`. At the paper's finite endpoint temperature, the state is not exactly a vertex even when the target wins. These facts make the source, terminal, and inference laws explicit derivation obligations.

Before writing categorical path, objective, or sampling code, add a short derivation note (in this file or a linked `md/CATEGORICAL_PATH_DERIVATION.md`) for the selected candidate that explicitly supplies all of the following for the **same path**:

1. **Conditional path:** define `p_t(x_t | x_1)` or a deterministic conditional map `x_t = psi_t(x_1, noise)` and specify which noise is sampled, held fixed along a trajectory, or set to zero.
2. **Initial law:** derive `p_0(x_t)` by marginalizing the conditional path over the clean-data prior and any path noise. State how to sample from this exact law. If the method instead uses an approximate source law, state the approximation and measure its effect.
3. **Terminal law:** derive `p_1` or the law at the actual finite stopping time `t_end`. State whether it is discrete, a distribution in the simplex interior, or a low-temperature approximation. Do not equate positive-temperature output with a one-hot target.
4. **Conditional velocity:** differentiate the selected path with respect to time, retaining all time-dependent terms, including Gumbel terms when they are present. Verify tangent-space/mass conservation (`sum_i u_i = 0`) and boundary behavior. Distinguish a path's exact derivative from any heuristic or alternate inference field.
5. **Marginal velocity:** derive `v_t(x_t) = E[u_t(x_t | x_1, noise) | x_t]`. Show whether the network's predicted clean-class probabilities alone are sufficient to form this expectation. If conditioning on path noise is also required, specify the posterior/augmentation or choose a different path/parameterization that makes the estimator implementable.
6. **Prior and data prior:** derive the sampling prior from this path, then mix over separate training-only empirical class priors for atom types, charges, and bonds. Empirical class frequencies are mixture weights; they do not by themselves prove compatibility with a chosen `p_0`. For bonds, compute frequencies and denominators over valid upper-triangle pairs only. State whether priors are unconditional or conditioned on count/position/context.
7. **Terminal decoding:** select one actual operation: sample a class from a specified categorical distribution, take argmax, or use a mathematically defined limiting/discretization rule. Quantify the discrepancy between the finite-time continuous endpoint and the desired discrete data law; report sampling and argmax as different decoding ablations if both are used.
8. **Numerical checks:** on toy class counts, compare the analytic derivative to finite differences of the same path, verify simplex/tangent constraints, numerically check endpoint laws, test sensitivity to `tau_max`, `lambda`, and Gumbel scale, and prove seeded reproducibility. Include a test showing the inference field and training marginal are compatible under the selected derivation.

For non-Gumbel candidates, apply the same checks using that path's own schedule and noise parameters; the Gumbel parameter names above are specific to the paper's construction.

Apply these requirements to Gumbel, Fisher–Rao, or any replacement candidate before selecting its formulas. In Phase 3, implement and validate atom types only on synthetic distributions. Once that path works, extend to joint atoms in Phase 4, then charges and bonds in Phase 5 with feature-specific class counts and masks. Train with the loss proved by the selected derivation and use its matching marginal field at sampling. Atom/charge losses exclude padding; bond loss counts only valid `i < j` pairs. Keep schedules and RNGs configurable and checkpointed. Declare any finite `t_end`, temperature floor, prior approximation, or decoding rule in configuration.

### Loss composition and reductions

Return a `LossReport` with `coord`, `atom`, `charge`, `bond`, and `total` terms plus contributing atom/pair counts. For each term, first reduce over valid entries within each molecule, then average over molecules with at least one valid entry. For coordinates, average squared error over the three vector components for each real atom before averaging atoms and molecules. For atom and charge terms, the current candidate is cross-entropy against clean labels, averaged over real atoms per molecule; for bonds, the candidate is cross-entropy over valid upper-triangle pairs per molecule. Treat these categorical losses as provisional until the derivation gate confirms the clean-denoiser objective for the selected path. State how one-atom molecules contribute no bond term.

Combine terms with explicit configurable weights:

```text
L_total = w_coord * L_coord + w_atom * L_atom
        + w_charge * L_charge + w_bond * L_bond
```

Do not guess final weights or hide class imbalance. Begin with logged unweighted terms and class-frequency diagnostics; select and record weights using training/validation behavior only. A later class-weighting or valence-aware objective is a separately reported change.

## Optimization and `TrainingConfig`

Define a serializable `TrainingConfig`; do not leave optimizer or loop behavior as trainer defaults. The values in the third column are a reproducible starter run, **not tuned recommendations**. Keep every field configurable and record its resolved value in the checkpoint/run manifest.

| Component | Required specification | Starter choice |
| --- | --- | --- |
| Optimizer | Name, parameter groups, and options | AdamW, one parameter group |
| Learning rate | Peak/base rate | `3e-4` |
| Weight decay | AdamW decay, with bias/norm exclusions stated if any | `1e-4`, applied to all trainable parameters initially |
| LR scheduler | Scheduler, warmup, end value, and step timing | Linear warmup over first 5% of total optimizer steps, then cosine decay to `1e-6`; step once after each optimizer update |
| Batch size | Molecules per batch, bucket policy, drop-last | `128`; shuffle within train split, bucket by configured limits `(8,16,24,29)`, `drop_last=False` |
| Training duration | Choose epochs or optimizer steps as the controlling budget; record derived total steps | `100` epochs; `max_optimizer_steps=None`; early stopping disabled initially |
| Gradient accumulation | Micro-batches per optimizer step | `1` |
| Gradient clipping | Norm/type and threshold; state whether applied before optimizer update | Global parameter gradient norm, max norm `1.0`, before each optimizer update |
| Mixed precision | Precision mode and scaler behavior | Disabled (`float32`) for the first correctness baseline; configurable as `bf16`/`fp16` after stability checks |
| EMA | Enabled flag, decay, update timing, warmup, and which weights are saved/evaluated | Disabled initially; when enabled, use configurable decay (starter `0.999`) and update after each optimizer step; checkpoint raw and EMA weights separately |
| Validation frequency | Interval and validation RNG policy | Full validation objective once per epoch; fixed validation time/path-noise RNG reused across epochs |
| Checkpoint selection | Metric, direction, tie-break, and what is saved | Minimize fixed-RNG validation `total` objective; ties keep the earliest global step; save `best` and `last`; if EMA is enabled, select by EMA validation objective and preserve raw weights too |
| Random seeds | Root seed and named independent streams | Root seed `0`; derive separate deterministic seeds for parameter initialization, train data order, coordinate augmentation, training time/path noise, validation time/path noise, atom-count sampling, and generation sampling |
| Data loader | Worker count, worker seeding, persistent workers, pinning | Record all fields; start with `num_workers=0` for simple reproducibility, then validate worker-seed behavior before increasing it |
| Resume behavior | State restored on resume | Save/restore model, optimizer, scheduler, scaler if used, EMA if used, epoch/global-step, sampler epoch, and each RNG state |

`TrainingConfig` must reject ambiguous duration settings: exactly one of epochs or a maximum optimizer-step count controls stopping. If total steps are used for scheduling with epoch control, derive them from the actual train loader length, gradient accumulation, and drop-last policy and store the derived count. Apply gradient clipping after backward (and after unscaling when using a scaler) and before the optimizer step. Validation must run without parameter updates and must not consume training RNG streams. Use the same fixed validation randomness each epoch to make checkpoint selection comparable; record the validation schedule/seed. Report each loss term and valid atom/pair counts separately from the scalar selection metric.

All starter values are for an initial reproducible experiment, not evidence of best performance. Change one group of optimization choices at a time and use validation data for selection; do not tune checkpoint selection or hyperparameters on test metrics.

## Sampler and decoding

After the categorical math gate is satisfied, implement a reproducible Euler sampler first, with solver, integration grid, and step count configurable. It starts from the derived coordinate and categorical priors, calls the EGNN at each step, updates coordinates using `coord_velocity`, and updates each categorical state using the marginal velocity proved for the selected path. Clamp only for numerical stability; do not silently replace a continuous simplex state by a hard class at intermediate steps. Stop at the configured finite `t_end`, record the resulting endpoint law/approximation, and apply the explicitly selected categorical decoder. Sampling from probabilities and argmax are different decoders and must not be described as interchangeable. Verify sampler output against the derived terminal law on toy cases before molecule generation.

For bonds specifically, compute `v_bond` on `upper_pair_mask` only, mirror it to the lower triangle, update upper-triangle states once per Euler step, and mirror the updated states immediately. Keep diagonal and invalid pair states/velocities exactly zero. Assert the symmetry and mask invariants after initialization, every step, and endpoint decoding.

The sampler contract is:

```text
sample(atom_counts: [B], config, rng) -> GeneratedBatch
```

Construct masks from requested counts; return centered normalized coordinates, integer category IDs, symmetric bond IDs, masks, and counts. For conversion, multiply coordinates by the fixed preprocessing scale from `QM9_preprocessing_contract.md`; do not restore a source translation for generated samples. Report conversion and sanitization failures instead of silently discarding samples.

## Molecular reconstruction and RDKit decoder

Keep molecular decoding in a standalone module (suggested: `src/decoding/rdkit_decoder.py`). It consumes only the public `GeneratedBatch`, vocabulary/config metadata, and coordinate scale; it must not depend on EGNN internals or sampler state. The representation crossing this boundary is:

| Generated field | Representation | Decoder action |
| --- | --- | --- |
| `atom_types` | Categorical class IDs | Map each real atom class to an atomic number |
| `charges` | Categorical class IDs | Map each real atom class to an integer formal charge |
| `bonds` | Categorical class IDs on an undirected pair matrix | Validate symmetry, read each `i < j` pair once, omit no-bond entries, and add other bond types |
| `coords` | Continuous normalized `[N,3]` positions | Validate, multiply by the fixed coordinate scale, and attach to an RDKit conformer |
| `atom_mask`, `atom_counts` | Explicit shape/count metadata | Validate agreement and select exactly the real atoms; never infer count from padded width |

Use the project vocabularies from `src/data/qm9_preprocessing.py` as the single source of truth, and store a vocabulary version in checkpoints/results:

| Field | Class ID | Decoded value |
| --- | --- | --- |
| Atom type | `0,1,2,3,4` | Atomic number `1,6,7,8,9` (`H,C,N,O,F`) |
| Formal charge | `0,1,2` | Charge `-1,0,+1` |
| Bond | `0` | No bond; do not add an RDKit bond |
| Bond | `1,2,3,4` | `SINGLE`, `DOUBLE`, `TRIPLE`, `AROMATIC` respectively |

Decoder procedure for each attempted sample:

1. Check that `atom_counts[b]` is positive and equals `atom_mask[b].sum()`. Select real atom indices in their existing order. Validate all real atom, charge, and bond IDs against the mappings above; validate finite coordinates of shape `[count,3]`; verify the off-diagonal bond matrix is symmetric. A mismatch is a conversion failure with a recorded reason, not a cue to guess a class or silently use one triangle.
2. Convert normalized coordinates to the source coordinate scale by multiplying by `COORD_SCALE = 1.723299503326416`. Do not add translation or recenter during decode; check and report centering against a configurable tolerance. Do not add hydrogens: hydrogen atoms are already a generated atom class and automatic `AddHs` would change the requested atom count.
3. Create an `RWMol`; add exactly one atom for each real position, using the mapped atomic number and formal charge. For every `i < j`, skip class 0 and add the mapped bond type for classes 1–4. For class 4, create an aromatic bond and set the bond and both endpoint atoms aromatic before sanitization. Do not silently convert aromatic predictions into alternating single/double bonds.
4. Attach a conformer with one 3D position per atom using the inverse-scaled coordinates. Check coordinate finiteness and pairwise-distance finiteness. Record geometry diagnostics (including minimum pair distance); if an overlap threshold is used, make it a named configurable check and report it separately from RDKit chemical validity.
5. Convert to an RDKit `Mol`, preserve a copy of the unsanitized reconstruction for diagnostics, and sanitize a separate copy with RDKit's normal sanitization. Sanitization detects invalid valence and other chemistry errors; capture the RDKit exception/error text and failing stage/flags. Do not repair valence, delete bonds, neutralize charges, or drop atoms in the baseline. Any repair policy must be a separate, named decoder ablation because it changes the generated sample.
6. Count connected components from the reconstructed graph and report `connected = (component_count == 1)`. Preserve disconnected molecules as generated; do not drop fragments or silently keep only the largest component. Connectedness is reported separately from successful conversion and sanitization, since a disconnected graph can still sanitize.
7. Return one `DecodeResult` for every requested sample, including conversion status, sanitization status, connectivity/component count, geometry checks, mapped representation, RDKit error/stage, and sanitized molecule when available. Never filter failed attempts out of denominators. Record total attempts and each stage's success/failure counts; optionally write per-sample results to JSONL with sample index/seed, vocabulary version, coordinate scale, and RDKit version.

The decoder pipeline is therefore `GeneratedBatch -> schema/vocabulary validation -> RDKit graph + conformer construction -> sanitization -> connectivity and geometry reports`. Generation metrics consume these `DecodeResult`s; the neural network and sampler only produce the common categorical/continuous representation.

## Evaluation metrics and denominators

Evaluation consumes one `DecodeResult` for every requested sample and reports the total attempted count. Never compute a headline rate using only records that survived an earlier stage without also reporting the attempt-level rate. Use the following primary definitions:

| Metric | Numerator | Denominator / reporting rule |
| --- | --- | --- |
| Conversion success | Samples with valid schema/vocabulary, an RDKit graph, and conformer constructed | Report `converted / attempted` |
| Chemical validity (conditional) | Converted samples whose RDKit sanitization succeeds | Report `sanitized / converted` |
| Chemical validity (overall) | Samples whose RDKit sanitization succeeds | Report `sanitized / attempted` as the headline validity rate, alongside the conditional rate |
| Connectedness (conditional) | Sanitized samples with exactly one connected component | Report `connected / sanitized` |
| Connectedness (overall) | Sanitized and connected samples | Also report `connected / attempted` |
| Uniqueness | Distinct canonical isomeric SMILES among sanitized generated samples | Report `unique_valid / sanitized`; include duplicate sample count |
| Novelty (sample-level) | Sanitized generated sample instances whose canonical isomeric SMILES is absent from the canonicalized training set | Report `novel_valid_sample_instances / sanitized`; disconnected-but-sanitized molecules remain in the primary denominator and are separately identified |
| Novelty (unique-level, supplementary) | Distinct sanitized generated canonical SMILES absent from the canonicalized training set | Report `novel_unique_valid / unique_valid` |
| Geometry checks | Samples passing every predeclared geometry check | Report `geometry_pass / attempted` and, separately, `geometry_pass_converted / converted` |

Define `attempted` as the number requested from the sampler, including schema, conversion, sanitization, and geometry failures. `converted` ends at successful graph and conformer construction, before sanitization. A sample can be converted but chemically invalid; do not conflate those statuses. If a denominator is zero, report the metric as undefined (`n/a`) and retain its numerator and denominator rather than substituting zero.

Canonicalize only sanitized molecules with RDKit canonical isomeric SMILES, using the same RDKit version and settings for generated and training reference molecules. Build the training reference set from the training split only, using the same project vocabularies and sanitization policy; collapse duplicate training SMILES for membership checks. Do not use validation or test molecules to define novelty. Since the model does not explicitly predict stereochemistry, do not infer or add stereochemical labels from coordinates in the primary canonicalization; any 3D stereochemistry assignment is a separate, versioned evaluation variant.

Define a versioned, serializable `EvaluationConfig` with the RDKit version, vocabulary version, canonicalization settings (`canonical=True`, `isomericSmiles=True`, no stereochemistry inferred from 3D in the primary metric), training-reference split, descriptor names, and geometry checks. Geometry checks must include finite coordinates and a source-scale center-of-geometry residual at most `1e-3 Å` as the initial tolerance. Any overlap threshold or bond-length range is optional until specified; if enabled, its value, units, and source for choosing it must be recorded. Thresholds may be selected from training data only, never tuned against test results. Report each enabled check as well as the combined pass rate.

### Distribution and geometry monitoring

Always report distributions alongside the rates above; do not summarize generation quality with validity alone.

- **Atom count:** histogram/probability mass by exact requested count for all attempted outputs, compared with the training (and optionally validation) QM9 count distribution. Also report the count distribution among sanitized outputs to expose validity-dependent selection.
- **Atom types:** class counts and normalized frequencies over all generated real atoms, compared with training; separately show sanitized-output frequencies.
- **Formal charges:** class counts/frequencies over all generated real atoms and among sanitized outputs, compared with training.
- **Bond categories:** report both (a) all valid unordered atom pairs including `NO_BOND`, and (b) bonded pairs only split by single/double/triple/aromatic. Compare each to training using the same upper-triangle denominator; also show sanitized-output distributions.
- **Molecular properties:** when the decoded molecule supports them, report distributions for fixed RDKit descriptors such as molecular weight, logP, TPSA, H-bond donors/acceptors, and rotatable bonds. If QM9 target properties are present in the loaded records, compare only matching, explicitly named properties with the same calculation/units. State the RDKit version and descriptor implementation. Properties are undefined for samples that did not sanitize; report their count and do not impute values.
- **Coordinates and geometry:** use inverse-scaled coordinates and report finite-coordinate rate, center-of-geometry residual, radius of gyration, and pairwise distance distributions. Report bond-length distributions by decoded bond category in the contract's assumed source-coordinate units (Å), and optionally all-atom-pair distances. Geometry validity is the fraction passing a named, predeclared set of checks: finite coordinates, centering tolerance, and any configured overlap or bond-length range checks. Put every tolerance/range and its units in `GeometryCheckConfig`; report each check separately as well as the combined pass rate. Do not call a geometry pass chemical validity.

For atom/charge/bond distributions, state whether values are computed from all decoder-valid categorical outputs or only sanitized molecules; provide both where possible so invalid samples remain visible. For molecular properties and bond lengths, sanitized molecules are the primary denominator, with coverage (`property_defined / attempted` and `/ sanitized`) reported. Keep model-selection decisions on validation data; reserve test metrics for final reporting.

## Implementation order and acceptance checks

Use the requested module layout under `src/`; the modules are responsibilities, not a requirement to implement all phases at once:

```text
src/
├── models/
│   ├── egnn.py
│   ├── molecular_generator.py
│   └── heads.py
├── flows/
│   ├── coordinate_flow.py
│   ├── categorical/
│   │   ├── base.py
│   │   ├── gumbel_flow.py
│   │   └── fisher_rao_flow.py
│   └── sampler.py
├── training/
│   ├── trainer.py
│   └── losses.py
├── decoding/
│   └── rdkit_decoder.py
└── evaluation/
```

1. **Prepare shared contracts and the data boundary.** Define the common state/prediction/config types needed by the modules. Keep existing preprocessing and batching contracts, validate masks and symmetric clean bond labels, and leave `.smol` inputs untouched.
2. **Phase 1 — Vanilla EGNN.** Adapt the Semla implementation into `models/egnn.py`, `models/molecular_generator.py`, and `models/heads.py`. Implement direct coordinate velocity, count conditioning, and masks; check forward/backward, equivariance, invariance, permutation consistency, and padding behavior.
3. **Phase 2 — coordinate flow.** Implement the path, objective, and coordinate sampling in `flows/coordinate_flow.py` and `flows/sampler.py`; train the coordinate-only model and check point-cloud statistics and integration stability.
4. **Phase 3 — categorical flow.** Derive and review the categorical math before implementing a candidate in `flows/categorical/`. Begin with atom types and synthetic categorical distributions; check path derivatives, simplex/tangent constraints, initial and terminal laws, the matching marginal field, decoder behavior, and seeded reproducibility. Keep Gumbel and Fisher–Rao candidates separate until a path is selected.
5. **Phase 4 — joint coordinates and atom types.** Combine the independently working paths in the same generator and confirm training remains stable for both.
6. **Phase 5 — charges and bonds.** Add charge and bond paths and heads; enforce upper-triangle sampling/integration and exact bond symmetry at every path and sampler step.
7. **Phase 6 — decoding and evaluation.** Implement the independent RDKit decoder and evaluation; exercise conversion, sanitization, connectivity, geometry, and denominator accounting.
8. **Training and reproducibility.** Implement/reuse `training/trainer.py` and `training/losses.py` as needed for the phase under development. Save configs, seeds, checkpoints, split hashes, and phase results. Keep validation-based selection and do not tune on test metrics. Run a short smoke-training/checkpoint/sampling path before considering full baseline training.

### Acceptance checklist for the first implementation

- A clean batch can be converted into the declared noisy state with every field at its documented shape and dtype.
- Training times follow the configured distribution (initially independent `Uniform(0,1)` per molecule), are sampled from the dedicated RNG stream, and validation randomness is fixed/reused as configured.
- `EGNNConfig` is serialized and restored with exact layer widths/depth, MLPs, activation, residual, normalization, dropout, time embedding, edge-state update, and aggregation settings.
- Count embeddings receive the same exact counts during training and sampling; the independently supplied atom mask still controls padding, and unsupported counts fail clearly.
- Coordinate prior samples use `sigma_coord` in normalized coordinate units, are centered over real atoms, and are zero on padding; coordinate states/targets are finite, and the target velocity is equivariant with zero masked mean.
- The selected categorical path passes the mathematical gate: analytic and finite-difference velocities agree; initial/terminal laws and the marginal velocity agree with derivation; categorical velocities sum to zero; and endpoint decoding behavior is measured rather than assumed.
- Atom/charge losses ignore padding; bond loss counts only `i < j` valid pairs and cannot count a bond twice. Bond path samples and states are exactly symmetric after training-path construction and at every sampler step; categorical random draws and integration updates occur once per unordered pair; diagonal/padded bond feature states and velocities remain zero.
- EGNN outputs have correct rotation behavior: coordinate velocity rotates with coordinates, categorical logits do not change under a rigid rotation, and permutation of atoms permutes node/pair outputs consistently.
- Generation uses no clean target labels or ground-truth bond adjacency; generated bonds are symmetric and masks/counts match requested sizes.
- Full sampler output is finite and centered; coordinate scale inversion and molecule conversion are exercised and failures are counted.
- Decoder mappings round-trip the project's atom/charge/bond classes; aromatic bonds receive aromatic flags; asymmetric/unknown categories fail explicitly; disconnected structures are retained and counted; valence/sanitization failures are recorded without repair; every attempted sample has a `DecodeResult`.
- Evaluation denominators are verified on a hand-constructed set containing conversion failures, sanitized and unsanitized molecules, disconnected structures, duplicates, and training-set matches; overall rates retain failed attempts and zero denominators report `n/a`.
- Checkpoints contain enough configuration to reproduce objective construction and sampling.
- `TrainingConfig` and all optimizer/scheduler/EMA/scaler/RNG states are saved and restored; a resumed run continues from the same epoch/global-step and sampler epoch.

## Known data assumptions and unresolved work

- Current split sizes are train `96,663`, validation `19,835`, and test `12,930`; exact source membership/provenance is unknown. Treat splits as provisional and document any provenance findings separately.
- Investigate split provenance independently of the model implementation: identify available source files or download records, determine whether preprocessing filtered/reordered records, and propose a deterministic split only if the current splits cannot be justified. Do not replace current data as part of this investigation. Resolve provenance before making benchmark-comparison claims; it need not block the model/path implementation against the fixed provisional splits.
- `.smol` coordinates have no unit metadata. The project assumes Å by user direction, scales by `1.723299503326416`, then arithmetic-centers; only training receives random SO(3) augmentation under the current contract.
- The reference SemlaFlow QM9 flow implementation uses its own coordinate prior/matching options and categorical/integration choices. This plan adapts its EGNN code and linear coordinate-flow mechanics, but keeps this project's declared coordinate prior and does not copy Semla's categorical loss or sampler formulas into the selected categorical baseline without an explicit derivation.
- Structural integrity and successful RDKit sanitization are not interchangeable. Report the defined validity metrics and invalid samples.

## Guardrails

- Preserve existing user changes. In particular, inspect repository status before editing; do not overwrite unrelated or untracked files.
- Never regenerate, rename, or delete `.smol` files unless explicitly requested.
- Do not modify the SemlaFlow reference repository; keep all project-specific model code and documentation under `RMSW-molecular-generation/`.
- Do not install packages or edit dependency files without approval. Prefer current project dependencies for the first implementation.
- Keep provenance uncertainties and model choices explicit in the run manifest; do not infer split provenance from split sizes alone.
- Do not run full training before the tiny end-to-end path and smoke-training checkpoint have been verified.
