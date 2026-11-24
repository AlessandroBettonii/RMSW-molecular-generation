# QM9 Molecular Generation: Model Implementation Plan

## Purpose and current state

This document is the implementation specification for the first generative baseline in `RMSW-molecular-generation`. The goal is unconditional 3D molecular generation on the available QM9 `.smol` splits, with atom count supplied by a simple training-set prior in the first version.

The project currently has data loading, preprocessing, batching, and data-layer checks. It does **not** yet have a generative model, objective, trainer, sampler, molecule reconstruction, or generation evaluation. The shared model boundary is described in [`MODEL_INTERFACE_SPEC.md`](MODEL_INTERFACE_SPEC.md); this plan makes the first model and its training/sampling path concrete.

Do not regenerate, rename, or modify source `.smol` files as part of model implementation. The current preprocessing contract and its assumptions are in [`QM9_preprocessing_contract.md`](QM9_preprocessing_contract.md).

## Target model and implementation phases

The target is a **joint EGNN molecular generator** with:

1. Continuous flow matching for 3D coordinates.
2. Gumbel-Softmax flow matching on the simplex for atom types, formal charges, and undirected bond categories, reproducing Tang et al., [Gumbel-Softmax Flow Matching](https://arxiv.org/abs/2503.17361) (local copy `PDF papers/3.3.Gumbel.pdf`) as written, with one categorical variable per real atom and per unordered atom pair.
3. An EGNN backbone that predicts coordinate velocity and clean categorical logits from the current noisy molecular state and time.
4. A sampler that uses explicit atom counts, integrates all generated fields, decodes a symmetric molecule, and passes it through shared conversion and evaluation code.

This is one joint model with separate paths and loss terms for continuous and categorical variables. Gumbel relaxation is not applied to coordinates. The target has no property guidance, classifier guidance (the paper's STGFlow, §5), Gumbel-Softmax score-matching variant (§4), or learned atom-count model. Build it in these six phases, and do not start joint molecular generation before the component paths work independently:

1. **Phase 1 — Reproduce the Vanilla EGNN baseline.** Copy and adapt SemlaFlow's Vanilla EGNN into this project's `src/models/`. Implement the project's input/output interfaces, direct coordinate-velocity head, count conditioning, and masks. Check gradients, rotation equivariance/invariance, permutation consistency, padding, and centered velocity.
2. **Phase 2 — Reproduce coordinate Flow Matching.** Implement the declared coordinate interpolation, objective, and sampler with the EGNN. Generate untyped 3D point clouds for explicit or training-prior counts. Check held-out velocity loss, finite centered samples, integration stability, radius of gyration, and permutation/rotation-invariant pair-distance distributions against QM9. This phase does not claim chemical generation.
3. **Phase 3 — Implement Gumbel-Softmax categorical Flow Matching.** Start with atom types only. Implement the paper's interpolant (Eq. 9), denoising objective (Eq. 11), inference marginal velocity (Eq. 12–13), sampler (Algorithm 2), and argmax decoder exactly as specified in [Categorical path: Gumbel-Softmax flow matching](#categorical-path-gumbel-softmax-flow-matching). Run the numerical checks and the synthetic-distribution recovery tests in that section before using QM9.
4. **Phase 4 — Joint coordinate and atom generation.** Combine the working coordinate and atom paths with the same EGNN. Do not provide clean coordinates or labels as model inputs. Verify joint training does not destabilize either modality. Also sample from both `init` values on the same checkpoint and report the generated atom-type distribution and distinct-sample counts for each: this is the test of whether coordinate and count context alone supply diversity from a `1/K` start, which point 6 of the categorical-path section leaves open.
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

All real-atom and valid-pair predictions must be finite. Coordinate output on padding and bond output on invalid pairs is ignored. Clean labels and masks retain the data contract in `MODEL_INTERFACE_SPEC.md`. The softmax of each categorical logit tensor is the paper's clean-class prediction `x_theta(x_t, t)`: it is the quantity the training loss scores and the only quantity the categorical sampler consumes, so the heads never output a categorical velocity.

The state/output table above describes the full target model. Earlier phases may disable unneeded modalities and heads while reusing the same EGNN blocks and config. Phase 2 has coordinates/time/counts only; Phase 3 develops the atom flow independently on synthetic distributions; Phases 4–6 use progressively joint noisy-state inputs and never supply clean coordinates to the atom head.

### Undirected-bond symmetry invariant

Bond classes represent **one variable per unordered atom pair**. Define `upper_pair_mask = pair_mask & triu(ones(N,N), diagonal=1)` and use it as the canonical set for bond path sampling, loss, class-frequency diagnostics, and sampling updates. The full bond feature tensor may be stored as `[B,N,N,K_bond]` for dense EGNN operations, but its two directed slots are mirror copies of the same variable, not independent random variables.

Enforce the invariant `bond_features_t[:,i,j,:] == bond_features_t[:,j,i,:]` at every time:

1. During training path construction, draw one Gumbel vector and build the Eq. 9 state once for each valid `i < j` pair, then copy that exact state to `(j,i)`. Never draw independent noise for the two directed slots.
2. Produce symmetric clean-class probabilities/logits from the EGNN, as already specified. Compute categorical marginal velocity only on canonical upper-triangle pairs and mirror that velocity exactly to the lower triangle.
3. Initialize each unordered pair once, from the configured sampler start (`1/K_bond` under `init="uniform"`, or one Gumbel draw per pair under `init="gumbel"`), and mirror that state to `(j,i)`. Never draw the start independently for the two directed slots. At every sampler step, integrate only `i < j`, then mirror the updated state. Do not independently normalize, clamp, sample, or update the reverse directed entry.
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

Semla's generator returns predicted coordinates, and its integrator converts those to a coordinate velocity. This project predicts `coord_velocity` directly, trained against the coordinate path's analytic target. Do not return `x_L` as though it were a velocity or silently substitute Semla's clean-coordinate parameterization. Categorical heads are clean-class denoisers: they output logits whose softmax is the paper's `x_theta(x_t, t)`, and the sampler forms the categorical velocity from those probabilities. Preserve the project's names, masks, vocabularies, and common prediction interface.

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

Use a model time parameter `t` in `[0,1]`. The coordinate path uses `t=0` for its noise prior and `t=1` for data coordinates. The Gumbel-Softmax categorical path uses the same direction and the same closed interval: at `t=0` the temperature is `tau_max` and the simplex state is near-uniform, and at `t=1` the temperature is `tau(1) = tau_max * exp(-lambda)` and the state is concentrated near the target class. Both modalities therefore share one sampled time per molecule.

### Training-time sampling distribution

Make time sampling an explicit `TimeSamplingConfig`, serialized with the run. The initial choice is one independent time per molecule and batch item:

```text
t_b ~ Uniform(0, 1), independently for b = 1..B
```

This matches the paper's `t ~ Uniform(0,1)` per training example (Algorithm 1). Use the same `t_b` for the coordinate path and for every categorical variable of molecule `b`. Sample time independently of the clean molecule and atom count. Use a dedicated training-time RNG stream, and a separate named stream for the Gumbel noise of the categorical path. For validation, use a fixed time/noise stream (time, coordinate noise, and Gumbel noise) reused across epochs so validation objective changes are comparable.

No endpoint exclusion is needed. `tau(t) = tau_max * exp(-lambda * t)` is finite and positive on the closed interval, so the Gumbel-Softmax interpolant is defined at `t=0` and `t=1`, and the linear coordinate interpolation is defined there as well. Draw `t_b` from the closed interval and do not clip it.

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

### Categorical path: Gumbel-Softmax flow matching

This path reproduces Gumbel-Softmax Flow Matching (Tang et al., 2025, [arXiv:2503.17361](https://arxiv.org/abs/2503.17361); local copy `PDF papers/3.3.Gumbel.pdf`) as written, in its denoising parameterization. Equation and algorithm numbers below refer to that paper. No formula is replaced by a project-specific alternative. The only additions are the ones this architecture and task force — one variable per atom and per atom pair, masks, bond symmetry, a shared time with the coordinate path, and two values the paper leaves unspecified — and each is marked **[adaptation]** where it appears.

Fisher–Rao is not implemented. `src/flows/categorical/fisher_rao_flow.py` stays an unimplemented stub, kept only so a later comparison has a place to live; it is not a prerequisite for Phase 3.

#### Variables and notation

The paper applies the path to one token of a sequence of length `L` and states that training and sampling run on all `L` tokens (Appendix H). This project's variables are **[adaptation]**:

| Field | One variable per | Classes `K` | State tensor |
| --- | --- | --- | --- |
| Atom type | real atom | `5` (`H,C,N,O,F`) | `atom_features_t [B,N,5]` |
| Formal charge | real atom | `3` (`-1,0,+1`) | `charge_features_t [B,N,3]` |
| Bond | valid unordered pair `i < j` | `5` (`NO_BOND,SINGLE,DOUBLE,TRIPLE,AROMATIC`) | `bond_features_t [B,N,N,5]`, mirrored |

For one variable, `k` is its clean class, `e_k` the one-hot vector, `x_t` in the simplex its noisy state, and `x_theta(x_t, t)` the network's predicted clean-class probability vector. All formulas act on the last dimension `[..., K]` independently per variable, so atoms `[B,N,K]` and canonical bond pairs share one implementation.

#### Schedule and interpolant

```text
tau(t) = tau_max * exp(-lambda * t)                                   (Eq. 8)
g_i    = -log(-log(U_i + eps) + eps),   U ~ Uniform(0,1)^K            (Algorithm 1)
x_t    = softmax( (e_k + g / beta) / tau(t) )                         (Eq. 9)
```

`g` is one i.i.d. Gumbel vector per variable, drawn fresh each time the molecule is visited in training and held fixed within that forward pass. `beta >= 1` scales the noise down (Appendix G.2). Build the logits `(e_k + g/beta) / tau(t)` and apply a log-sum-exp softmax; do not exponentiate the numerator separately. With the paper's defaults the smallest temperature is `tau(1) = 10 * exp(-3) = 0.4979`, so the logit magnitude stays of order `(1 + |g|/beta) / 0.4979` and float32 softmax is adequate; still assert finiteness of the state.

#### Training objective

The paper trains a denoiser, not a velocity regressor, and minimizes the negative log likelihood of the clean class under the predicted distribution (Eq. 11, Algorithm 1 `denoise` branch):

```text
L_gumbel = E_{t, x_1 = e_k, g} [ -log <x_theta(x_t, t), e_k> ]        (Eq. 11)
```

With `x_theta = softmax(head_logits)`, this is exactly masked cross-entropy of the clean integer label against the head logits, which is the loss already specified in [Loss composition and reductions](#loss-composition-and-reductions). Proposition 3 (Appendix C.3) is the paper's statement that this objective has the same gradient as flow matching against the Eq. 13 field.

Algorithm 1 also offers an `else` branch that regresses the Eq. 13 field under an MSE loss. The paper uses the denoising branch for all of its experiments, and the denoising branch is also what this project's logit heads and cross-entropy reductions already produce. Implement the denoising branch only; the MSE branch is not part of this plan.

#### Marginal velocity at inference

The paper sets the Gumbel term to zero in the conditional velocity at inference (§3.2, Appendix C.1), giving

```text
u_t(x_t | x_1 = e_k) = (lambda / tau(t)) * x_{t,k} * (e_k - x_t)      (Eq. 13)
```

and forms the marginal field as the mixture of conditional fields weighted by the predicted clean-class probabilities (Eq. 12):

```text
u_theta(x_t) = sum_k <x_theta, e_k> * (lambda / tau(t)) * x_{t,k} * (e_k - x_t)
             = (lambda / tau(t)) * ( x_t * x_theta - x_t * <x_t, x_theta> )
```

The second line is algebraically identical to the first (verified: max absolute difference of order `1e-18` in float64 for random `x_t`, `x_theta`) and is the form to implement: `O(K)` per variable with no loop over classes. Proposition 2 gives `sum_i u_i = 0`; assert it to `1e-6` (float32) on every step for real atoms and valid pairs.

#### Sampler (Algorithm 2)

```text
dt <- 1 / N_steps
x  <- softmax((g/beta) / tau_max)  if init = "gumbel"  (project default, see point 6)
x  <- 1/K for every variable       if init = "uniform" (Algorithm 2 as printed)
for n = 0 .. N_steps - 1:
    t      <- n * dt
    x_theta <- softmax(head_logits(X_t, t))            (one EGNN call for the joint state)
    u      <- (lambda / tau(t)) * ( x * x_theta - x * <x, x_theta> )
    x      <- x + dt * u
    x      <- SIMPLEXPROJ(x)
class  <- argmax(x)                                    (Algorithm 2 decoding)
```

The time grid, step count, and the integration of coordinates in the same loop follow [Sampler and decoding](#sampler-and-decoding). `SIMPLEXPROJ` is named but not defined in the paper: implement the Euclidean projection onto `{x >= 0, sum x = 1}` and log how often it moves the state by more than a configured tolerance **[adaptation, value unspecified in the paper]**. With the defaults it should be inactive: `dt * lambda / tau(t) <= 0.0585` over the grid points at `N_steps = 100` (bound `lambda * exp(lambda) / (tau_max * N_steps) = 0.0603` at `t = 1`), and the oracle run below keeps every entry at or above `0.0949`. A projection that fires often is a signal of a step-size or temperature problem, not something to absorb silently.

The paper's decoder is `argmax` (Algorithm 2). Use it as the only decoder for the baseline. Sampling a class from the endpoint state instead is a different decoder; report it only as a named ablation if it is run at all.

#### `GumbelPathConfig`

One serializable config, nested in the model/run configuration and stored in every checkpoint.

| Field | Initial value | Source |
| --- | --- | --- |
| `tau_max` | `10.0` | Appendix G.2 |
| `lambda_decay` | `3.0` | Appendix G.2 |
| `beta` | `2.0` | Appendix G.2 (all experiments outside the toy study) |
| `gumbel_eps` | `1e-10` | **[adaptation]** Algorithm 1 uses `eps` without giving a value |
| `steps` | `100` | Appendix G.2 |
| `decoder` | `"argmax"` | Algorithm 2 |
| `simplex_proj` | enabled, activity logged | Algorithm 2 |
| `init` | `"gumbel"` | **[adaptation]** sampler start; `"uniform"` is the paper-faithful baseline. See point 6 |

The same `tau_max`, `lambda_decay`, and `beta` apply to atom, charge, and bond variables. Per-field values would be a project-specific departure; introduce them only with a recorded reason and a reported comparison. `init` applies to every categorical field at once; a per-field start would be a further departure.

#### Molecular adaptations

These are forced by the architecture and the generative task, not by a preference about the path:

1. **Per-variable noise.** Draw one independent Gumbel vector per real atom (type and charge separately) and per valid upper-triangle pair. The paper's per-token independence carries over unchanged.
2. **Masks.** Padded atoms, diagonal pairs, and pairs involving a padded atom are outside the process: their simplex states and velocities are exactly zero at every time, they contribute no Gumbel draws, no loss terms, and no integration updates.
3. **Bond symmetry.** Sample the Eq. 9 state once per `i < j`, then mirror it to `(j,i)`; compute `u_theta` on `upper_pair_mask` only and mirror the updated state after each step, as required by [Undirected-bond symmetry invariant](#undirected-bond-symmetry-invariant).
4. **Shared time.** One `t` per molecule for coordinates and all categorical variables, as specified above.
5. **Network inputs.** The EGNN consumes the simplex states `x_t` as declared in [Model state and prediction interface](#model-state-and-prediction-interface) — atom and charge features on nodes, bond features on edges — plus time and count conditioning. No clean labels, no log-probability features, no additional categorical embedding.
6. **Sampling start and sample diversity.** Two starts are implemented and both are retained, selected by `GumbelPathConfig.init`:

   | Sampler | Initialization | `init` | Role |
   | --- | --- | --- | --- |
   | Paper baseline | `x_0 = 1/K` | `"uniform"` | Declared paper-faithful baseline; the oracle-endpoint and literal-Algorithm-2 references are defined against it |
   | Gumbel-start variant | `x_0 = softmax((g/beta) / tau_max)` | `"gumbel"` | **Default**; one Gumbel draw per variable, no label and no data prior |

   Algorithm 2 as printed starts every variable at the single point `1/K`, which carries no per-sample randomness. With a deterministic denoiser every sample of a batch then follows one trajectory and decodes to one class: measured on the Phase 3 synthetic cases, TV `0.500` with 1 of 5 outcomes and TV `0.598` with 1 of 27, unchanged across `N_steps` in `{25,50,100,200}`, with both an exact Bayes denoiser and a trained MLP. The Gumbel start reaches TV `0.099`/`0.117` (oracle) and `0.138`/`0.131` (trained MLP) on the same cases. The variant changes inference only: the interpolant, the Eq. 11 objective, the Eq. 12–13 field, and the argmax decoder are untouched, and the trained denoiser needs no retraining.

   The start is an **[adaptation]** either way, because the paper is internally ambiguous: Algorithm 2 reads "*Sample* uniform distribution `x_0 <- 1/V`" while §2.1 describes `x_0` as "a prior uniform distribution over the simplex … with an equal probability of sampling `x` near any vertex", which is a distribution rather than its barycenter. The training path never presents exactly `1/K` either — its measured mean absolute deviation from uniform at `t=0` is `0.0222` for `K=5` and `0.0287` for `K=3` — so `1/K` at inference is a small train/inference mismatch, and the Gumbel start differs from the training marginal only by the dropped one-hot term (a `1/tau_max = 0.1` logit shift).

   Do **not** add an empirical class-frequency prior or any other data-derived start: the Gumbel start needs none, and a frequency-mixed prior remains outside the path. Do not change `init` silently in either direction; record the resolved value in the run manifest, and report generated categorical distributions for whichever start a run used.

   A stochastic start is necessary but not sufficient for diversity. The marginal field is a replicator equation, so a denoiser whose prediction barely depends on `x_t` drives every interior start to `argmax x_theta` regardless of where it began. Diversity is therefore a joint property of the start and the trained model's input sensitivity, and stays a measured quantity in Phase 3 and Phase 6 reporting rather than an assumption.

   The per-sample variation available to the joint model at `t=0` — the sampled atom count, the centered Gaussian coordinate prior, and the resulting EGNN context — is a separate mechanism from the categorical start, and whether it alone suffices from a `1/K` start is still untested. Phase 4 measures it by running the joint model from both starts; see [`GUMBEL_SAMPLER_INITIALIZATION.md`](GUMBEL_SAMPLER_INITIALIZATION.md) for the full record and the remaining open items.

Point 6 continues to exclude the earlier plan's requirement to mix the sampling prior with training-split class frequencies. That requirement was written for a path whose prior had to be derived; the paper's prior is a near-uniform start that needs no data, and a frequency-mixed prior would be an alternative construction. Training-split class frequencies are still computed and reported as diagnostics (atom, charge, and bond frequencies over valid upper-triangle pairs for bonds) and compared against generated frequencies in [Distribution and geometry monitoring](#distribution-and-geometry-monitoring); they do not enter the path.

#### Properties to measure, not assume

The paper's construction has three properties that this plan records explicitly so that results are read correctly. None of them changes the implementation, which follows the paper.

1. **The endpoint is in the simplex interior, not at a vertex.** `tau(1) = tau_max * exp(-lambda) = 0.4979` with the defaults. Integrating the inference field with an oracle one-hot denoiser from the `1/K` start (`init="uniform"`) for 100 steps ends at `[0.6205, 0.0949, 0.0949, 0.0949, 0.0949]` for `K = 5` and `[0.7675, 0.1163, 0.1163]` for `K = 3`. The argmax is the target class, which is why Algorithm 2 decodes with argmax. Report the endpoint margin (largest minus second-largest entry) as a sampler diagnostic; do not describe the state at `t=1` as one-hot. These reference endpoints are defined from the `1/K` start and are the paper-reproduction values; under `init="gumbel"` the endpoint varies per sample, mean margins are comparable but the *minimum* margin falls to `1e-4` or below, so report the margin distribution and count near-ties below a declared tolerance rather than the mean alone.
2. **The training input's largest entry is often not the target class.** Under Eq. 9 the ranking of `x_t` is the ranking of `e_k + g/beta`, so `P(argmax x_t = k) = exp(beta) / (exp(beta) + K - 1)`, constant in `t`: `0.6488` for `K = 5` and `0.7870` for `K = 3` at `beta = 2` (Monte Carlo at 200k draws: `0.6484`, `0.7867`). This is the paper's intended label noise (Appendix A.2): the denoiser must use context rather than reading the answer off the input. It also means each categorical loss term has a non-zero floor, since `x_t` does not determine `k` and a perfect denoiser still carries the residual uncertainty of the clean class given the whole noisy state. Read a non-zero plateau in a per-field training loss with that in mind rather than as a bug, and estimate the floor on the synthetic cases where the exact posterior is computable.
3. **The inference field is not the time derivative of the training interpolant.** Eq. 10 is the derivative of Eq. 9 with `g` held fixed; Eq. 13 sets `g = 0`. The paper states the substitution as a design choice ("we want the velocity field to point toward the predicted denoised distribution", §3.2). This plan follows the paper, so generated distributions are an empirical question: measure the generated atom, charge, and bond class distributions against the training split (Phase 3 for atom types on synthetic data and QM9, Phase 6 for molecules) and report them alongside validity rather than assuming the path transports its prior to the data law. [`GUMBEL_INCREASING_SIGNAL_PATH.md`](GUMBEL_INCREASING_SIGNAL_PATH.md) specifies a modified path for which Eq. 13 is exact; it is a separate, unimplemented variant and is not part of this baseline.

#### Phase 3 verification

Run these before QM9 atom types, on single variables and on small synthetic categorical distributions. They check the implementation against the paper's own formulas; they are not a re-derivation of the path.

| Check | Pass criterion |
| --- | --- |
| Interpolant boundary | measure `max_i abs(x_0,i - 1/K)` at `tau_max = 10` against the paper's `psi_0 ~ 1/V` claim (Appendix G.2). Reference values over 20k draws: per-draw mean `0.022`, sample maximum `0.105` for `K = 5`; `0.029` and `0.167` for `K = 3`. The start is near-uniform on average but not uniform for every draw; record both statistics instead of asserting a single threshold |
| Softmax numerics | states finite for `t` in `[0,1]`, including `t=1`, in the training dtype; no NaN/Inf with `gumbel_eps` applied as in Algorithm 1 |
| Velocity equivalence | vectorized `u_theta` equals the Eq. 12 class-sum to `1e-12` (float64) |
| Tangency | `abs(sum_i u_i) < 1e-12` (float64) and `< 1e-6` (float32) for random `x_t`, `x_theta` |
| Eq. 13 against its own path | Eq. 13 matches central finite differences of `softmax(e_k / tau(t))` to `1e-6` (measured `3.8e-11` in float64), and Eq. 10 matches finite differences of Eq. 9 at fixed `g` to the same tolerance (`5.7e-11`); separately record the gap between Eq. 13 and Eq. 10 at the same `x_t`, which is draw-dependent and of order `0.3` (one draw at `t=0.6`, `K=5`: `0.27` max abs), so property 3 above is a measured number in the test record |
| Target-win rate | empirical `P(argmax x_t = k)` matches `exp(beta)/(exp(beta)+K-1)` within Monte Carlo tolerance at several `t` |
| Oracle endpoint | oracle one-hot denoiser, `init="uniform"`, `N_steps = 100`: endpoint entries match `0.6205/0.0949` (`K=5`) and `0.7675/0.1163` (`K=3`) to `1e-3`, argmax correct |
| Simplex invariants along a trajectory | entries stay non-negative and sum to 1 within `1e-6`; count and log every `SIMPLEXPROJ` activation |
| Start states | `"uniform"` is exactly `1/K`; `"gumbel"` matches `softmax((g/beta)/tau_max)`, lies on the simplex, is near-uniform on average but not per draw, reaches every class, consumes no randomness on padding, and is exactly symmetric for bonds after mirroring |
| Synthetic recovery, one variable | train the denoiser on a known imbalanced categorical distribution (for example `[0.50,0.35,0.08,0.05,0.02]`, QM9-like) and compare the generated argmax law to it by total variation at `N_steps` in `{25,50,100,200}`, **for both `init` values**. Measured: `init="uniform"` gives TV `0.500` with 1 of 5 outcomes at every `N_steps`, which is `1 - p(mode)` and is the expected degenerate value for a context-free toy with a deterministic start; `init="gumbel"` gives TV `0.099` (oracle) and `0.138` (trained MLP) with 5 of 5 outcomes |
| Synthetic recovery, correlated variables | same with several coupled variables and a known joint table, so the mixture-of-conditionals behavior is exercised on correlated targets as it will be in a molecule. Measured: `init="uniform"` TV `0.598` with 1 of 27; `init="gumbel"` TV `0.117` (oracle, 13 of 27) and `0.131` (trained MLP, 20 of 27) |
| Diversity is not from the start alone | a denoiser whose output barely depends on `x_t` collapses to one class from *both* starts, because the marginal field is a replicator equation. Record this so a later collapse is diagnosed against denoiser sensitivity, not only against the start |
| Masks, symmetry, seeds | identical outputs for identical seeds (with `init="gumbel"`, identical seeds *and* generator); padded atoms, diagonal and invalid pairs exactly zero after path construction and after every step; bond states and velocities exactly symmetric |

Record the measured values, not only pass/fail, since the synthetic total-variation numbers are the reference point for judging QM9 categorical distributions later.

#### Ablations

Keep the paper's defaults as the baseline and change one group at a time, selecting on validation data only: `tau_max` in `{5,10,20}`, `lambda_decay` in `{1,3,5}`, `beta` in `{2,10}` (Appendix G.2 reports similar toy performance for `beta` from 2 to 10), `steps` in `{25,50,100,200}`, and `init` in `{"gumbel","uniform"}`. Record each run's `GumbelPathConfig` in its manifest. `init` is an inference-time choice, so both values can be reported from one trained checkpoint; report them as a pair rather than selecting one silently.

#### Order of extension

Phase 3 implements and validates atom types only. Phase 4 adds the joint coordinate and atom-type model with the same path and the shared time. Phase 5 adds charges and bonds with their own class counts and masks, bonds on canonical upper-triangle pairs only. Atom and charge losses exclude padding; bond loss counts each valid `i < j` pair once. Keep `GumbelPathConfig`, the sampler config, and all RNG streams configurable and checkpointed.

### Loss composition and reductions

Return a `LossReport` with `coord`, `atom`, `charge`, `bond`, and `total` terms plus contributing atom/pair counts. For each term, first reduce over valid entries within each molecule, then average over molecules with at least one valid entry. For coordinates, average squared error over the three vector components for each real atom before averaging atoms and molecules. For atom and charge terms, use cross-entropy against clean labels, averaged over real atoms per molecule; for bonds, cross-entropy over valid upper-triangle pairs per molecule. This is the paper's `L_gumbel` (Eq. 11) applied per variable: `-log` of the predicted probability of the clean class, with `x_theta = softmax(head_logits)`. The reductions above (per molecule first, then over molecules) are this project's choice and are not specified by the paper, which states only the per-token expectation; record them in the run manifest. State how one-atom molecules contribute no bond term.

Combine terms with explicit configurable weights:

```text
L_total = w_coord * L_coord + w_atom * L_atom
        + w_charge * L_charge + w_bond * L_bond
```

Do not guess final weights or hide class imbalance. Begin with logged unweighted terms and class-frequency diagnostics; select and record weights using training/validation behavior only. A later class-weighting or valence-aware objective is a separately reported change.

Log each categorical term against the label-noise floor of property 2 in the categorical-path section: under Eq. 9 the input's largest entry is the clean class with probability `exp(beta)/(exp(beta)+K-1)`, so these terms plateau above zero by construction.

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
| Random seeds | Root seed and named independent streams | Root seed `0`; derive separate deterministic seeds for parameter initialization, train data order, coordinate augmentation, training time/path noise, validation time/path noise, atom-count sampling, generation sampling, and the categorical sampler start under `init="gumbel"` |
| Data loader | Worker count, worker seeding, persistent workers, pinning | Record all fields; start with `num_workers=0` for simple reproducibility, then validate worker-seed behavior before increasing it |
| Resume behavior | State restored on resume | Save/restore model, optimizer, scheduler, scaler if used, EMA if used, epoch/global-step, sampler epoch, and each RNG state |

`TrainingConfig` must reject ambiguous duration settings: exactly one of epochs or a maximum optimizer-step count controls stopping. If total steps are used for scheduling with epoch control, derive them from the actual train loader length, gradient accumulation, and drop-last policy and store the derived count. Apply gradient clipping after backward (and after unscaling when using a scaler) and before the optimizer step. Validation must run without parameter updates and must not consume training RNG streams. Use the same fixed validation randomness each epoch to make checkpoint selection comparable; record the validation schedule/seed. Report each loss term and valid atom/pair counts separately from the scalar selection metric.

All starter values are for an initial reproducible experiment, not evidence of best performance. Change one group of optimization choices at a time and use validation data for selection; do not tune checkpoint selection or hyperparameters on test metrics.

## Sampler and decoding

Implement one reproducible Euler sampler, with integration grid and step count configurable. It integrates coordinates and categorical variables on the same uniform grid `t_n = n / N_steps` for `n = 0 .. N_steps - 1`, with `N_steps = 100` initially (the paper's Appendix G.2 value, and the step count already used by the coordinate sampler). One EGNN call per step produces `coord_velocity` and all clean-class logits from the current joint state.

- **Coordinates:** start from the centered Gaussian prior of [Coordinate path](#coordinate-path) and take `coords <- coords + dt * coord_velocity`, re-centering over real atoms.
- **Categorical variables:** start every variable from the configured `init` (`"gumbel"` by default, `"uniform"` for the `1/K` baseline) and apply the Gumbel-Softmax update of [Sampler (Algorithm 2)](#sampler-algorithm-2), using `x_theta = softmax(logits)` from the same call, followed by `SIMPLEXPROJ`. The start is the only categorical random draw; take it from a dedicated named RNG stream so a run is reproducible from its seed, and draw once per unordered pair for bonds.

Integrate to `t = 1`; the Gumbel path needs no early stop, since `tau(1) = tau_max * exp(-lambda)` is positive and the state is defined there. Do not replace a continuous simplex state by a hard class at intermediate steps. Decode with `argmax` at `t = 1` and record the endpoint margin per field. Sampling a class from the endpoint state is a different decoder and must not be described as interchangeable with argmax. Verify the sampler on the synthetic cases of the Phase 3 verification table before molecule generation.

For bonds specifically, compute `u_theta` on `upper_pair_mask` only, mirror it to the lower triangle, update upper-triangle states once per Euler step, and mirror the updated states immediately. Keep diagonal and invalid pair states/velocities exactly zero. Assert the symmetry and mask invariants after initialization, every step, and endpoint decoding.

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
│   │   ├── base.py            # shared interface, Gumbel draws, masks, simplex checks
│   │   ├── gumbel_flow.py     # GumbelSoftmaxPath: Eq. 8-13, Algorithms 1-2
│   │   └── fisher_rao_flow.py # unimplemented stub; not required by any phase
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
4. **Phase 3 — Gumbel-Softmax categorical flow.** Implement the shared interface and helpers in `flows/categorical/base.py` and the path in `flows/categorical/gumbel_flow.py`: `GumbelPathConfig`, Gumbel draws and the Eq. 9 interpolant, the Eq. 12–13 marginal velocity, the Algorithm 2 step with `SIMPLEXPROJ`, both sampler starts (`init`), and the argmax decoder. Add masked cross-entropy to `training/losses.py` with the reductions above. Work on `[..., K]` tensors with a boolean mask so atoms and canonical bond pairs share the code. Begin with atom types and the synthetic distributions of the Phase 3 verification table, recording measured values.
5. **Phase 4 — joint coordinates and atom types.** Combine the independently working paths in the same generator and confirm training remains stable for both. Report generated atom-type distributions and distinct-sample counts from both sampler starts.
6. **Phase 5 — charges and bonds.** Add charge and bond paths and heads; enforce upper-triangle sampling/integration and exact bond symmetry at every path and sampler step.
7. **Phase 6 — decoding and evaluation.** Implement the independent RDKit decoder and evaluation; exercise conversion, sanitization, connectivity, geometry, and denominator accounting.
8. **Training and reproducibility.** Implement/reuse `training/trainer.py` and `training/losses.py` as needed for the phase under development. Save configs, seeds, checkpoints, split hashes, and phase results. Keep validation-based selection and do not tune on test metrics. Run a short smoke-training/checkpoint/sampling path before considering full baseline training.

### Acceptance checklist for the first implementation

- A clean batch can be converted into the declared noisy state with every field at its documented shape and dtype.
- Training times follow the configured distribution (initially independent `Uniform(0,1)` per molecule), are sampled from the dedicated RNG stream, and validation randomness is fixed/reused as configured.
- `EGNNConfig` is serialized and restored with exact layer widths/depth, MLPs, activation, residual, normalization, dropout, time embedding, edge-state update, and aggregation settings.
- Count embeddings receive the same exact counts during training and sampling; the independently supplied atom mask still controls padding, and unsupported counts fail clearly.
- Coordinate prior samples use `sigma_coord` in normalized coordinate units, are centered over real atoms, and are zero on padding; coordinate states/targets are finite, and the target velocity is equivariant with zero masked mean.
- The Gumbel-Softmax path passes the Phase 3 verification table: interpolant boundary values, finite states at both endpoints, vectorized velocity equal to the Eq. 12 class-sum, velocities summing to zero, Eq. 13 matching finite differences of its own zero-noise path, the measured target-win rate, the oracle endpoint values, both start states, and the synthetic recovery TV numbers for both `init` values.
- `GumbelPathConfig` (`tau_max`, `lambda_decay`, `beta`, `gumbel_eps`, `steps`, `decoder`, `simplex_proj`, `init`) is serialized in every checkpoint, and `SIMPLEXPROJ` activations are counted during sampling.
- Categorical sampling starts every variable from the configured `init` — `"gumbel"` (`softmax((g/beta)/tau_max)`, the default) or `"uniform"` (`1/K`, the paper baseline) — uses no clean labels and no class-frequency prior, and decodes by argmax; the resolved `init`, its RNG stream, and endpoint margin *distributions* per field (not only means) are recorded, with near-ties counted below a declared tolerance.
- Both starts remain available and are exercised: the paper-reproduction checks (oracle endpoint values, the literal Algorithm 2 loop) are pinned to `init="uniform"`, and the synthetic recovery numbers are reported for both.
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
- The reference SemlaFlow QM9 flow implementation uses its own coordinate prior/matching options and categorical/integration choices. This plan adapts its EGNN code and linear coordinate-flow mechanics, but keeps this project's declared coordinate prior and takes every categorical formula from the Gumbel-Softmax paper instead of Semla's categorical loss or sampler.
- The paper's released code link (`huggingface.co/ChatterjeeLab/GumbelFlow`) was not accessible when this plan was written, and arXiv has only v1. The implementation therefore follows the paper text, and any later comparison against released code is a separate record.
- The paper's experiments are on biological sequences (DNA promoters, proteins, peptides) with a DiT backbone and `L` independent token positions. This project applies the same per-variable path to three coupled molecular fields on an EGNN, with masks, bond symmetry, and a shared time with the coordinate flow. Those are the only departures, and they are marked in the categorical-path section. No hyperparameter in `GumbelPathConfig` has been validated for molecules; the Appendix G.2 values are starting points.
- Algorithm 2's printed start (`x_0 <- 1/V`) contradicts §2.1's description of `x_0` as a prior distribution over the simplex, and it is the single point the training path never presents. Taken literally it removes all per-sample randomness from the categorical process, which the Phase 3 synthetic cases measure as a one-outcome collapse. Both readings are retained as `GumbelPathConfig.init`, the default is the stochastic `"gumbel"` start, and the measured comparison plus the remaining open items are in [`GUMBEL_SAMPLER_INITIALIZATION.md`](GUMBEL_SAMPLER_INITIALIZATION.md). Whether the joint model's coordinate and count context would supply diversity from the `1/K` start is still unmeasured and is a Phase 4 deliverable.
- The inference field (Eq. 13) is not the time derivative of the training interpolant (Eq. 9); the paper makes that substitution deliberately. This baseline reproduces it, so whether the generated categorical distributions match the training split is reported as a measurement, in Phase 3 on synthetic data and in Phase 6 on molecules. [`GUMBEL_INCREASING_SIGNAL_PATH.md`](GUMBEL_INCREASING_SIGNAL_PATH.md) specifies an unimplemented variant that removes the mismatch; it is not part of this baseline.
- Structural integrity and successful RDKit sanitization are not interchangeable. Report the defined validity metrics and invalid samples.

## Guardrails

- Preserve existing user changes. In particular, inspect repository status before editing; do not overwrite unrelated or untracked files.
- Never regenerate, rename, or delete `.smol` files unless explicitly requested.
- Do not modify the SemlaFlow reference repository; keep all project-specific model code and documentation under `RMSW-molecular-generation/`.
- Do not install packages or edit dependency files without approval. Prefer current project dependencies for the first implementation.
- Keep provenance uncertainties and model choices explicit in the run manifest; do not infer split provenance from split sizes alone.
- Do not run full training before the tiny end-to-end path and smoke-training checkpoint have been verified.
