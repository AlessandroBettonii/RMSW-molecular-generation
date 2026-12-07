# Fisher-Flow Matching: Implementation Record

This document records the categorical Fisher-Flow path from Davis et al., [*Fisher Flow Matching for Generative Modeling over Discrete Data*](https://arxiv.org/abs/2405.14664) (NeurIPS 2024, arXiv:2405.14664v4; local copy `PDF papers/3.2.Fisher.pdf`), as this project implements it, and the reason for each choice. Equation and algorithm numbers refer to the paper. Departures from the paper are marked **[adaptation]**.

*Condensed on 2026-12-07 from the 1,903-line implementation plan.* That plan also holds the derivations, the full measured-value table (M1–M42) with its test tolerances, the prototype toy runs, the risk register, the gate history and the superseded options. It is byte-identical to the last committed copy: `git show 0bf0dd6:md/FISHER_FLOW_IMPLEMENTATION.md`. Comments in the code cite that plan's section numbers; Appendix A maps them to sections here.

## 1. Status and scope

### 1.1 Status

- **Implemented** between 2026-12-03 and 2026-12-05 (§8, §10). The Gumbel-Softmax path is unchanged and remains the default. Select Fisher with `--path fisher`.
- **Run 1 is trained and scored**: see [`FISHER_RESULTS.md`](../Results/FISHER_RESULTS.md) and [`FISHER_vs_GUMBEL.md`](../Results/FISHER_vs_GUMBEL.md). The pre-registered outcome is a trade-off. The recommendation recorded there is to keep Fisher as a second selectable path and not make it the default.
- **A seed sweep has been run**: 3 training seeds × 3 sampling seeds per arm, plus RDKit scoring ([`SEED_SWEEP_FINDINGS.md`](../Results/SEED_SWEEP_FINDINGS.md)). Fisher has the lower validation loss. It loses on molecule stability, valence coherence and RDKit validity, and none of the 3 training seeds favours it on any of these.
- **`mixture_logs` has been the primary sampler since 2026-12-06** (§5.2).

### 1.2 What differs from Phase 5, and nothing else

Fisher-Flow replaces one component: the categorical probability path and its sampler update. This applies to atom types (`K = 5`), formal charges (`K = 3`) and bonds (`K = 5`, on canonical pairs `i < j`). Everything else is identical to the Phase 5 Gumbel run `checkpoints/joint/full_L9H256_B32_S93750`:

| Held identical | Value |
| --- | --- |
| Model | `MolecularGenerator(EGNNConfig(num_layers=9, hidden_dim=256))`, with the same heads and parameter count. No head and no `EGNNConfig` field is added |
| Model input | One row-stochastic state per field: `[B,N,5]`, `[B,N,3]` and `[B,N,N,5]`. Under Fisher the state is `p = x_t^2` (§2.1) |
| Coordinates | `CoordinateFlow` with `sigma_coord = 1.0`, the linear Gaussian interpolant, the velocity target `x - z`, and centering |
| Loss | Coordinate velocity MSE plus three cross-entropies, with bonds summed over `i < j`. `LossWeights` are all `1.0`, `LossTimeWeighting(kind="none")`, and there is no class weighting |
| Optimisation | AdamW at LR `1e-4`, 5 % warmup then cosine decay to `1e-6`, batch 32, 93,750 steps, the same buckets, and checkpoint selection on fixed-draw validation `total` |
| Seeds and data | The same root seed, data order, augmentation, coordinate stream and validation seed. Initial parameters are bitwise equal (§9) |
| Evaluation | `scripts/evaluate_joint.py` with 2,000 samples and 100 steps, using the same seeds, atom counts, per-chunk coordinate noise and reference sets |

Only four things differ:

1. The categorical path of all three fields. The fields share one `FisherPathConfig`.
2. The names and seeds of the categorical RNG streams.
3. The checkpoint metadata keys.
4. A cap on logit gaps, applied at sampling only (§5.3).

### 1.3 Why four fields, and why Phase 5's loss settings

The user made both decisions on 2026-12-01.

- **Categorical only.** The comparison must isolate the categorical path. The coordinate treatment must therefore be identical in both arms, including the loss weights and the time weighting.
- **Phase 5's loss settings, not upstream's** (item 15 (c) of the full plan's §26). The released QM9 configuration (`olsdavis/fisher-flow@8102f85`, `configs/experiment/qm_clean_sfm.yaml`) has two differences from Phase 5. Its loss weights are `x 3.0, a 0.4, c 1.0, e 2.0`, and it applies a `clamp(t/(1-t), 0.05, 1.5)` time weight.
  - Both settings act on the coordinate term. Adopting them would have needed a matched Gumbel run, which is one more cluster run.
  - The time weight would also have put 79 % of the loss weight on `t > 1/2`. There the Fisher cross-entropy floor is zero and the Gumbel floor is not (§7).
  - With Phase 5's settings, Phase 5 is the exact paired baseline.
  - `--time-weighting flowmol` stays in the code, unused. Under `--path fisher` the training script refuses it, and it refuses any non-default loss weight.
- **Run 1 covers all four fields** (item 13 (b) of the full plan's §26).
  - The coordinate + atom baseline, Phase 4 9/256, has molecule stability 0.0175, too low to separate two paths. Phase 5 has 0.3915 (SE ≈ 0.011).
  - Every categorical weakness of the Gumbel path is in the new fields. Among bonded pairs, DOUBLE is 43 % below QM9, TRIPLE 55 % below and AROMATIC 34 % above. N⁺ per molecule is 57 % above QM9. The exact Gumbel posterior generates none of the classes below about 1 %.
  - In Phase 5, feeding bond state to the coordinate head lowered the coordinate MSE from 0.988 to 0.674, by 34–60 % in the `t` bins of `[0.4, 0.8)`. Under Fisher the clean class is a deterministic function of the state for `t > 1/2` (§7). A stability change therefore has a candidate mechanism, and the per-`t` coordinate loss is where to look for it.

## 2. Geometry and path

### 2.1 Representation

| Choice | Implemented | Why |
| --- | --- | --- |
| Time direction **[adaptation]** | `t = 0` is the prior and `t = 1` is the data (`time_convention="data_at_one"`) | The paper contradicts itself. The prose of its §2.2 puts the data at `t = 0`, while Eq. 7, Algorithm 1 (lines 4–7) and §3.5 compute with the data at `t = 1`. This choice matches the coordinate and Gumbel paths, so the one `t` per molecule has one meaning. The `1/(1-t)` factor and every `t -> 1` check are correct under only one of the two readings |
| Storage **[adaptation]** | Unit sphere: `s = sqrt(p)` on `S^{K-1}_+` (`representation="sphere_unit"`) | The paper uses `S^d_+` for both the unit orthant (Eq. 6) and the radius-2 orthant (Appendix B). The Fisher-Rao distance is twice the unit-sphere angle, so losses in the two sets of units differ by a factor of 4 |
| Working route | Closed forms on the sphere, in ambient `R^K` | Appendix B's simplex-side `exp_p` divides by `sqrt(p)`, and its `log_p` divides by `sqrt(1-c^2)`. Over the default prior, the worst `1/sqrt(1-c^2)` reached 51 at `K = 5` and 1,400 at `K = 3`, and `P(min_i p_i < 1e-6) = 0.0073`. The Appendix B forms are kept as a private pair used only to verify the sphere route, which they match to `1e-12` |
| Network input **[adaptation]** | The simplex image `p = x_t^2` (`network_input="simplex"`) | The paper does not say what the network reads. `EGNNConfig.atom_feature_dim == atom_classes` and the requirement of an unchanged model interface force this choice. The input is non-negative and sums to 1 by construction. The config accepts `"sphere"`, which is untested |

The closed forms on the sphere, with `perp = r - <s,r> s`:

```text
angle     a        = atan2(||perp||, <s,r>)          in [0, pi/2] for orthant points
log       log_s(r) = (a / ||perp||) perp             (perp re-orthogonalized once, section 2.3)
exp       exp_s(w) = cos(||w||) s + (sin(||w||)/||w||) w
geodesic  x_t      = (sin((1-t) a) s + sin(t a) r) / sin(a)
velocity  x_t_dot  = a (-cos((1-t) a) s + cos(t a) r) / sin(a),   ||x_t_dot|| = a for every t
```

### 2.2 Path and target

```text
x_0 ~ U(S^{K-1}_+)                prior (section 3)
x_1 = e_k                         one-hot vertex, no smoothing
t   ~ U(0,1)                      one t per molecule, shared with the coordinates
x_t = geodesic(x_0, e_k, t)       Algorithm 1 line 6
```

- **There is no smoothing** (`eps = 0`, decided on 2026-12-01).
  - The paper's §3.1 allows "any smoothing function" but fixes neither a function nor a strength.
  - Algorithm 1 (line 4) uses the unsmoothed vertex, and the released code applies no smoothing.
  - On the sphere route the vertex is an ordinary point of `S^{K-1}_+`, and every map is finite there.
  - `FisherPathConfig` has no smoothing field, and the manifest records `smoothing: null`. Smoothing remains only a possible remedy (§4.2).
- **The orthant is geodesically convex.** Both endpoints are non-negative, so `a <= pi/2` and the interpolant's coefficients are non-negative. The interpolant therefore needs no re-projection, unlike the Gumbel path's `SIMPLEXPROJ`.
- **The conditional field is the explicit `x_t_dot`** (Algorithm 1 line 7, `training_target="xdot_explicit"`). It is never Eq. 7's `log_{x_t}(x_1)/(1-t)` **[adaptation]**.
  - The two are equal in exact arithmetic, but the quotient is numerically a `0/0`.
  - In float32 its error grows as `~4.3e-7/(1-t)`, reaching 0.43 at `1 - t = 1e-6`.
  - With a chord-based angle, its relative error was 7.4 even in float64 at `t = 0.999`.
  - Under the endpoint method no training loss reads this field. It is kept for the tests and for the deferred velocity parameterization.

### 2.3 Numerical rules

Each of these rules prevents a failure that would otherwise be silent.

- **Clamp only the argument of a transcendental function, never the vector you project with.** Writing `log_s(r)` as `ratio * (r - clamp(c) s)` leaks the clamp error into the tangential component, where `1/(1-t)` amplifies it. The tangency error then reaches 1.000 at `1 - t = 1e-7`. The implementation therefore uses `atan2` and no clamp at all.
- **`log_map` re-orthogonalizes `perp` once [adaptation].** Without this step, float32 relative tangency reached `3e-4` at `c = 0.99` and `2e-2` at `c = 0.999`. With it, tangency stays around `1e-7`.
- **Tangency is checked relative to `||u||`**, with `tangency_rtol = 1e-5` in float32 and `1e-12` in float64.
  - The Gumbel path's absolute float32 bound of `1e-6` fails at `t = 0.99` on correct code. The residual there is `3.7e-5`, against `6.4e-7` at `t = 0.5`.
  - That bound also fired on the Gumbel side during gate C-b, at `1.013e-6`.
- **Every guard constant comes from `torch.finfo(dtype)`.** A `clamp_min(1e-300)` written while working in float64 is exactly `0.0` in float32. In one prototype toy run this produced `log(0)` and then `NaN`, and silently invalidated the run.
- **Padding is excluded from the computation, not just set to zero.**
  - The zero vector is not a point on the sphere, and the maps do not fail on it. For example, `log_0(e_k) = (pi/2) e_k` is a finite, non-zero velocity.
  - The geometry therefore runs on mask-selected flat tensors (`x[mask] -> [M,K]`).
  - Both states and velocities are asserted to be exactly 0 (`== 0`) on padding, on the bond diagonal and in the lower triangle.
- **Non-finite states raise an error**, as on the Gumbel path.

## 3. Prior

The prior is `x_0 ~ U(S^{K-1}_+)`, the uniform measure on the manifold, which is the default in the paper's §3.5. On the simplex it is exactly `Dirichlet(1/2, ..., 1/2)`, the Jeffreys prior. This was verified analytically, and to Monte Carlo noise with 400,000 draws.

```text
count = int(mask.sum())
U = rand((count, K)).clamp(0, 1 - 2**-24)    # exactly count*K uniforms, in one call
h = erfinv(U) * sqrt(2)                       # |N(0,1)|
s = h / ||h||                                 # uniform on S^{K-1}_+; zeros outside the mask
```

- **Sampling uses `erfinv` on uniforms** because it consumes exactly `mask.sum() * K` uniforms. That is the same accounting as `sample_gumbel`, so neither padded width nor lower-triangle bond slots can shift the stream. `randn` draws normals in cached pairs, and `torch.distributions.Dirichlet` does not accept a `generator`.
- **The Gumbel start is not used.** Its draws sit 20 times closer to the barycentre (mean `d_FR` of 0.053, against 1.117), so for this path it is effectively a point mass.
- **There is no Fisher `init` option.** The prior is spread out by construction: the per-draw mean `|p - 1/K|_inf` is 0.358, against 0.022 for the Gumbel start. The barycentre has measure zero under this prior. `initial_state` accepts only `init=None` or `"uniform_sphere"`.
- **Draws are independent** across fields, atoms and upper-triangle bond pairs, and independent of the coordinate noise. This is the product-manifold statement of the paper's §3.5. The config also accepts `prior="uniform_simplex"` (`Dirichlet(1)`) as an ablation, which is unused.
- **The prior puts mass near the simplex boundary.** At `K = 5`, `P(min_i p_i < 1e-3) = 0.22`, and in float32 an entry `s_i` is exactly 0 with probability `5e-7`. Neither matters on the sphere route, but both would break a rewrite in simplex-side forms.

## 4. Training

### 4.1 Endpoint parameterization, trained by cross-entropy

The user chose this on 2026-12-01. It is the parameterization the paper used for its own QM9 experiment (Appendix F.6).

- **The model and loss are unchanged.**
  - The existing heads emit clean-class logits.
  - The training loss is the existing `categorical_cross_entropy`, with the existing per-molecule reduction.
  - Sampling forms `x_hat_1 = sqrt(softmax(logits))`.
  - Because no model or loss code is new, the training objective is identical to the Gumbel arm's and the path is the only variable.
- **Cross-entropy is used rather than a loss on the sphere [adaptation].** Appendix F.6 names no loss.
  - Cross-entropy is a proper scoring rule, so its minimizer is the posterior `P(k | X_t, t)`.
  - The marginal field is linear in exactly that posterior (§5.2).
  - A geodesic or `l2` loss on `x_hat_1` would instead converge to a Fréchet mean.
- **The cost of this choice was measured, then recovered at sampling time.**
  - On the context-free toys, endpoint sampling under Eq. 28 plateaued about ten times above the velocity parameterization. Total variation (TV) on T1 was 0.0734 against 0.0054. On T2 it was 0.1520 against 0.0120, which is also worse than Gumbel's 0.117.
  - Gate C-b then showed that the bias comes from Eq. 28's inference field, not from endpoint training. The same trained head, sampled with `mixture_logs`, matches the velocity parameterization within Monte Carlo noise (§5.2).
  - The endpoint method therefore loses nothing that the sampler cannot recover.
- **Time is drawn as `t ~ U(0,1)`**, as in the paper and in the baseline.

### 4.2 Not adopted

Each option below needs a new recorded decision before it is built or run.

| Option | Status | Why |
| --- | --- | --- |
| Velocity parameterization (Eq. 7 / Algorithm 1) | Not implemented. `FisherPathConfig` rejects `parameterization="velocity"` | It needs a new tangent-vector head and a different loss. Against Gumbel it would be a two-variable change, so it would also have to be reported against the endpoint run. The two parameterizations must never be compared on loss values, which are in rad² and nats respectively |
| Riemannian OT coupling (paper §3.4) | `FisherOTConfig(enabled=False, scope="molecule", solver="scipy_lsa")`. Setting `enabled=True` raises `NotImplementedError` | Per-variable OT is refused: with one-hot targets it relabels the batch, and 78 % of atoms change class at `B = 64`. Per-molecule OT has three issues the paper does not address: variable atom counts, the Gaussian coordinate factor, and permutation invariance. If it is built, `scipy.optimize.linear_sum_assignment` makes `POT` unnecessary. Without OT, this is not the paper's headline configuration, which uses minibatch OT throughout |
| Label smoothing | No config field | See §2.2. It is a remedy only if training logits overflow, or if a `log/(1-t)` form is ever evaluated close to `t = 1`. It would apply to Fisher only, so it would be a two-variable change. The exact toy oracle exists only for one-hot targets |
| Upstream loss weights and `flowmol` time weighting | In the code, but refused under `--path fisher` | See §1.3 |
| `t` biased toward `t < 1/2` | `t_distribution` accepts only `"uniform"` | Under a uniform `t`, half of each batch has a zero loss floor (§7). This is the open ablation that tests the seed sweep's hypothesis (§11) |

## 5. Sampling

### 5.1 Grid and step

- **The time grid** is `t_n = n/N` for `n = 0 .. N-1`, with `N = 100`, the project grid. `FisherPathConfig.steps` must equal the sampler's step count.
- **Each step makes one EGNN call on the joint state.** The coordinates update exactly as on the Gumbel path.
- **Each categorical field then steps on its own mask** with coefficient `c_n = min(1, 1/(N-n))`.
  - This is Eq. 28's coefficient `D kappa'(t)/(1-kappa(t))` with `kappa(t) = t` (`schedule="identity"`).
  - It is computed from the integer grid, so the last coefficient is exactly `1.0`.
- **`coefficient_clamp = 1.0` [adaptation].** Eq. 28 names a schedule symbol but does not define it. Under the cosine schedule (`"cosine"`, implemented but unused), the raw last coefficient is 1.9998, which rotates the state past its target.
- **Bonds step on the upper triangle** and are mirrored after every step. The existing bitwise-symmetry assertions apply.

### 5.2 Inference field: `mixture_logs`, the default since 2026-12-06

```text
mixture_logs   x <- exp_x( c_n * sum_k p_k log_x(e_k) )      map, then mix
eq28           x <- slerp(x, sqrt(p), c_n)                   mix, then map  (= exp_x(c_n log_x(sqrt(p))))
               p = sampling_probabilities(logits)             (section 5.3)
```

**How the two fields differ.**
- `mixture_logs` is the marginal of the conditional field given the posterior, and the cross-entropy head supplies that posterior. Eq. 28 instead takes the log map of the posterior's image on the sphere.
- The two fields agree only when the posterior is a point mass, so they differ only for `t < 1/2`. The relative gap is 0.26 at `t = 0.1` and exactly 0 from `t = 0.5`. Over random states, the mean angle between the two fields is 13° at `K = 5`.
- **[adaptation]:** the `mixture_logs` direction is projected onto the tangent space once, after the sum. For a spread-out posterior the weighted vertex logs nearly cancel, and without this projection float32 relative tangency reached `1.7e-5`.

How `mixture_logs` became the default:

1. **Run 1 was pre-registered on `eq28`**, the field the paper uses (user decision, 2026-12-04). `mixture_logs` was sampled from the same checkpoint and reported beside it.
2. **The toys at gate C-b located the bias in Eq. 28.** The table compares the two fields with the same oracle and the same trained MLP. Only the inference field changes. Values are TV at `N = 200`, from 20,000 samples:

   | Toy | `eq28`, oracle | `mixture_logs`, oracle | `eq28`, MLP | `mixture_logs`, MLP | Gumbel, MLP |
   | --- | --- | --- | --- | --- | --- |
   | T1 (`K = 5`, one variable) | 0.0762 | 0.0048 | 0.0699 | 0.0102 | 0.138 |
   | T2 (`K = 3`, three correlated variables) | 0.1508 | 0.0131 | 0.1870 | 0.0660 | 0.131 |
   | Charge law | 0.068 | 0.0003 | 0.086 | 0.0225 | 0.015 |
   | Bond law | 0.104 | 0.0045 | 0.101 | 0.0120 | 0.109 |

   Under `eq28`, the rare charge and bond classes are over-generated 4–7x. Under `mixture_logs` the oracle recovers every law. The MLP's remaining 2–3x overshoot comes from its own calibration at early `t`.
3. **Run 1 confirmed this on molecules.** Both fields were sampled for the same 2,000 molecules with the same noise ([`FISHER_vs_GUMBEL.md`](../Results/FISHER_vs_GUMBEL.md) §3–§4).
   - `mixture_logs` met all four improvement (A) thresholds; `eq28` met one.
   - `mixture_logs` was better on molecule stability (0.1230 against 0.0820), charge TV (0.0009 against 0.0241), atom-type TV (0.0115 against 0.0365) and agreement between the bond graph and the geometry.
   - `eq28` was better on pair-distance W1 and on radius of gyration.
4. **The user decided on 2026-12-06** to make `inference_field="mixture_logs"` the default.
   - It is also the primary sampler in `evaluate_joint.py` (`sampling_variants.primary`).
   - `eq28` is still sampled from the same counts and noise and reported beside it.
   - For comparability with Gumbel, everything else is unchanged: 100 steps, the grid, the sample count, the seed, the batch size and `argmax` decoding.
   - Training, the loss and the checkpoint are also unchanged, because only the sampler reads `inference_field`.

This decision leaves three things unchanged:
- **The pre-registered verdict** is still judged on `eq28` ([`FISHER_RESULTS.md`](../Results/FISHER_RESULTS.md) §5). `mixture_logs` was chosen after seeing both fields' results on the same molecules, so run 1's `mixture_logs` numbers carry that selection.
- **The no-regression rows still fail** when read on `mixture_logs`: molecule stability is 0.1230 against a threshold of at least 0.3715.
- **The toy record and the `eq28`-specific tests.** `scripts/verify_fisher_flow.py` and the tests of `eq28`-only properties set `eq28` explicitly.

### 5.3 Logits, projections and decoding

- **The cap on logit gaps applies at sampling only [adaptation].**
  - `sampling_probabilities` caps the gap between each logit and the top logit at `2 x logit_clamp = 30` before the softmax.
  - The literal elementwise clamp to ±15 is not shift-invariant: it turns `[164, 100, -50]` into a 50/50 posterior. On T1 it turned a near-Bayes-optimal MLP into TV 0.18–0.23 with 44 % infeasible states. The gap cap gives TV 0.070.
  - Training never sees the cap, so the objective stays Phase 5's cross-entropy.
  - Where the cross-entropy floor is zero, training logits are unbounded. On the toys `max |logit|` went from 41 to 66 and was still rising, and it reached 164 on T1. Logits are therefore monitored per `t` bin.
- **The state is re-normalized after every step**, as `x <- |x| / ||x||` (`renormalize=True`, `orthant_policy="project"`).
  - An orthant activation is counted when any entry moves by more than `1e-6`.
  - Without re-normalization, drift off the unit sphere is pure rounding error, reaching `3e-6` over 100 float32 steps.
  - Under both inference fields the update follows a geodesic toward a point in the orthant, so the state leaves the orthant only through rounding.
- **Off-support states are projected before each model call [adaptation]** (`off_support_policy="project"`).
  - A state with no feasible class (§7) is moved onto the boundary of its nearest cap, and each projection is counted.
  - The network has no training signal off the support.
  - The alternative is `"allow"`. `"reflect"` is not implemented.
- **The decoder is `argmax` on `p = x^2`.**
  - This is the nearest vertex in Fisher-Rao distance (the "greedy" option of the paper's §3.2), and it is also the Gumbel path's decoder.
  - It is part of the evaluation protocol, and the config rejects any other decoder.
  - Under `eq28` the decoded class always agrees with the argmax of the last logits, because the last coefficient is 1. Under `mixture_logs` the agreement is below 1 by design.
  - Bonds are decoded on `i < j` and mirrored.

## 6. `FisherPathConfig`

The config is frozen, validated, and serialized into every checkpoint as `fisher_path_config`. One set of values serves all three fields.

| Field | Default | Note |
| --- | --- | --- |
| `time_convention` | `"data_at_one"` | The only value accepted; §2.1 |
| `representation` | `"sphere_unit"` | The only value accepted; §2.1 |
| `network_input` | `"simplex"` | `"sphere"` is accepted but untested; §2.1 |
| `prior` | `"uniform_orthant"` | `"uniform_simplex"` is accepted but unused; §3 |
| `parameterization` | `"endpoint"` | `"velocity"` is rejected; §4 |
| `endpoint_loss` | `"cross_entropy"` | The only value accepted; §4.1 |
| `training_target` | `"xdot_explicit"` | Not used under the endpoint method; §2.2 |
| `schedule` | `"identity"` | `"cosine"` is accepted but unused; §5.1 |
| `coefficient_clamp` | `1.0` | §5.1 |
| `inference_field` | `"mixture_logs"` | Was `"eq28"` until 2026-12-06; §5.2 |
| `steps` | `100` | Must equal the sampler's step count |
| `decoder` | `"argmax"` | The only value accepted; §5.3 |
| `renormalize`, `orthant_policy`, `sphere_proj_tolerance` | `True`, `"project"`, `1e-6` | `orthant_policy` also accepts `"none"` and `"raise"`, for diagnosis; §5.3 |
| `tangency_rtol` | `1e-5` | The float32 value; float64 uses `1e-12`; §2.3 |
| `angle_eps`, `coincidence_tol` | `1e-7`, `1e-12` | Guards for coincident points |
| `t_max_for_log_field` | `0.999` | Caps `t` wherever a `log/(1-t)` form is evaluated; §2.2 |
| `off_support_policy` | `"project"` | §5.3 |
| `logit_clamp` | `15.0` | Sampling only, applied as a gap cap of 30; §5.3 |
| `t_distribution` | `"uniform"` | The only value accepted; §4.2 |
| `ot` | `FisherOTConfig()`: off, molecule scope | §4.2 |
| `path_name` | `"fisher_rao_v1"` | |

## 7. Properties that govern how results are read

Several of these properties are the opposite of the Gumbel path's, so habits formed on Gumbel results are misleading here.

- **For `t > 1/2`, the clean class can be read off the state.** The geodesic scales the polar angle about `e_k` by `(1-t)`, so `p_{t,k} >= cos^2((1-t) pi/2)`. Two classes can both meet that bound only if `t <= 1/2`.
  - Measured: `P(argmax x_t = k) = 1.00000` for `t >= 0.5`, and the bound is tight to five decimals. On the Gumbel path, by contrast, the target's win rate is flat in `t`.
  - The cross-entropy floor is exactly zero above `t = 1/2`. Half of a uniform-`t` batch is therefore an already-solved problem, and a flat non-zero loss above `t = 0.6` signals a bug.
  - Class recall above `t ≈ 0.52` is about 1 by construction, so only the `t < 1/2` rows carry information.
  - The caps also give a check that needs no labels: a state with no feasible class has left the path's support. With the exact oracle this happens to 0.57 % of variable-steps at 100 steps, and to 2.2 % at 25. It starts where the caps separate.
- **Per-field cross-entropy cannot be compared across paths (invariant I14).**
  - The two paths pose different prediction problems with different floors. At uniform `t` on toy T1, the floor is 0.2677 for Fisher and 0.5577 for Gumbel.
  - Read each term only against its own path's floor, per `t` bin. Make cross-path decisions in sample space, and never compare `total`.
  - Fisher's per-`t`-bin floors at the QM9 laws are in §10.
- **The endpoint margin measures the logits' scale, not the sampler's health.** Under `eq28` the last step lands exactly on `sqrt(softmax(logits))`, so a confident head gives a margin of 1 on every sample. Use the feasibility-violation rate, the infeasible-state rate and the orthant counters instead.
- **Under `mixture_logs`, total variation falls as the step count rises.** On the Gumbel path it was flat. The step count is held at 100 for the comparison, and varying it is an inference-time ablation.
- **Under `eq28`, generation of rare classes without context is inflated 4–7x.** On the sphere, `sqrt` lifts a probability of 0.004 to 0.063, and the bias occurs at `t < 1/2`. This helps the DOUBLE and TRIPLE thresholds and endangers the N⁺ and aromatic ones.

## 8. Code map

### 8.1 Files

| File | Content |
| --- | --- |
| `src/flows/categorical/fisher_rao_flow.py` | `FisherPathConfig` and `FisherOTConfig`. The sphere maps, `geodesic_angle`, `log_map`, `exp_map`, `geodesic`, `geodesic_velocity`, `project_tangent` and `project_to_orthant`. The Appendix B pair (private, for verification only). `FisherRaoPath`: the prior, the interpolant, the conditional and marginal fields, both inference fields, the step, cap feasibility and projection, the exact toy oracle `class_log_likelihood` (with a declared fallback for off-support states), and a standalone sampler that uses `mirror_pairs` for bond tensors |
| `src/flows/categorical/base.py` | `sample_uniform_sphere` (§3) and `sphere_violation` |
| `src/flows/joint_path.py` | `JointMolecularFisherPath` (§8.2). `NoisyMolecularBatch` gains `atom_source`, `charge_source` and `bond_source`, each defaulting to `None` |
| `src/training/objectives.py` | `_prepare_molecular_batch`, shared with `JointMolecularObjective`, and `JointMolecularFisherObjective` |
| `src/training/trainer.py` | The six Fisher seeds and `fit_molecular_fisher_flow`. `_check_resume_objective` compares `objective` first |
| `src/flows/sampler.py` | `FisherSamplerConfig`: frozen, built with `build(fisher, steps=, inference_field=, ...)`, and its `to_dict()` has a `"fisher"` key and never a `"gumbel"` key. `sample_molecules` dispatches on the config type. Also `GeneratedBatch.path`, and the Fisher `per_field` diagnostics with their merge across chunks |
| `scripts/train_joint_baseline.py` | `--path {gumbel,fisher}` and `check_fisher_arguments` |
| `scripts/evaluate_joint.py` | The Fisher branch (§8.4) |
| `scripts/verify_fisher_flow.py` | Gate C-b: the toys, the floors, and the rare-class laws on both paths. It writes `outputs/fisher/fisher_synthetic_verification.json` |
| `jobs/fisher_train_full.slurm`, `jobs/fisher_eval.slurm` | See §8.4 |
| `tests/test_fisher_flow.py` | Tests of the path module, including the `K = 3` and bond-shaped cases. They assert the measured values (M-numbers) from the full plan |
| `tests/test_joint_path.py`, `tests/test_joint_trainer.py`, `tests/test_joint_sampler.py` | Tests of the joint path, objective, trainer, training script and sampler, including the pairing tests of §9 |

The following are unchanged: `gumbel_flow.py`, `GumbelPathConfig`, `JointSamplerConfig`, `JointMolecularPath` and `JointMolecularObjective`. Two existing tests were amended when the trainer went from four stream seeds to seven.

### 8.2 Joint path, objective and streams

`JointMolecularFisherPath.sample` draws in a fixed order that mirrors `JointMolecularPath`:

1. The time, then the coordinate noise, from `coordinate_generator`. These are the same two calls as in Phase 5, so they give bitwise the same `t`, `coords_t` and `coord_target`.
2. The atom prior, from `fisher_generator`: `atom_mask.sum() * 5` uniforms.
3. The charge prior, from `charge_fisher_generator`: `atom_mask.sum() * 3` uniforms.
4. The bond prior, from `bond_fisher_generator`, on the canonical pairs only: `upper.sum() * 5` uniforms.

Each field's state is then `geodesic(x_0, e_k, t)` on the mask-selected entries, and the model reads it as `x_t^2`. Bonds are computed on `upper`, and the sphere state is mirrored. As a result, `bond_source` and `x_t` are bitwise symmetric with a zero diagonal.

`JointMolecularFisherObjective` has:
- `name = "joint_coordinate_atom_charge_bond_fisher"`;
- `streams = ("coordinate", "fisher", "charge_fisher", "bond_fisher")`;
- `terms = ("coord", "atom", "charge", "bond")`.

Its `loss` is `JointMolecularObjective.loss` with only the call to the path changed. Its `metadata()` has Phase 5's set of keys, with `fisher_path_config` in place of `gumbel_path_config`.

Each Fisher seed offset differs from every offset already in use. The training offsets in use were `+101` (coordinate), `+211` (data order), `+307` (augmentation), and `+401`, `+601` and `+701` (the Gumbel streams). The validation offsets in use were `+503`, `+607` and `+709`.

| Stream | Training offset (from `seed`) | Validation offset (from the resolved validation seed) |
| --- | --- | --- |
| `fisher` | `+801` | `+803` |
| `charge_fisher` | `+811` | `+813` |
| `bond_fisher` | `+821` | `+823` |

`_stream_generators` builds only the streams an objective names, so neither path creates the other's streams.

### 8.3 Checkpoint contract

A Fisher checkpoint has:
- `objective = "joint_coordinate_atom_charge_bond_fisher"`;
- `loss_terms = [coord, atom, charge, bond]`;
- `fisher_path_config`, and no `gumbel_path_config`;
- an `rng_state` with the three Fisher generators and no `gumbel_generator`;
- `format_version = 1`.

Rules that follow from this contract:

- **How to tell the paths apart.** The path is `checkpoint["objective"]`, confirmed by which path config is present and by the stream names. No discriminator key is added.
- **Neither path can resume the other's checkpoint.**
  - `_check_resume_objective` refuses on `objective`, in both directions.
  - The Gumbel objective also fails on the missing `gumbel_path_config`.
  - `_restore_rng_state` fails on the missing stream.
- **`gumbel_path_config` must stay exactly where it is.** Renaming it, or adding any key to the Gumbel objectives' metadata, would break every existing Gumbel checkpoint. `_check_resume_objective` reads a missing key as `None` and refuses the resume, and the lookups in `evaluate_joint.py` would fail.
- **A Fisher run starts in a fresh checkpoint directory.** The job enforces this by requiring the `fisher_` prefix in `NAME`. A Phase 5 checkpoint without the Fisher seed keys still resumes under `JointMolecularObjective`.
- **Checkpoints are too large for GitHub.** A 9/256 four-field checkpoint is 105.8 MB: weights plus two Adam moments, or 12 bytes per parameter. That is above GitHub's 100 MiB file limit.

### 8.4 Scripts and jobs

- **The training script, with `--path fisher`:**
  - It requires `--fields all`, because no coordinate + atom Fisher objective exists.
  - It refuses the Gumbel-only flags (`--tau-max`, `--lambda-decay`, `--beta` and `--sampler-init`), even at their default values.
  - It refuses any non-default loss weight, and any `--time-weighting` other than `none`.
  - The model is built after `seed_everything(seed)` and before anything specific to a path, so the initial parameters equal the Gumbel run's.
- **The evaluator, on a Fisher checkpoint:**
  - It accepts only `--inits uniform_sphere`.
  - It samples once for each `--inference-fields` value (default `mixture_logs eq28`), always from identical atom counts, coordinate noise and categorical priors. `generated` is keyed by inference field, and `paired_inference_fields` compares the fields.
  - Validation uses the three validation Fisher seeds and the unchanged coordinate validation seed, so the per-`t` coordinate MSE is paired draw for draw with Phase 5's.
  - `own_state_posterior` is omitted for all three fields. It is a quantity from the Gumbel path's Eq. 9 with no molecular Fisher counterpart, and nothing else is reported under its name.
  - `fisher_diagnostics` adds each loss term's share from `t < 1/2`, and per-field `max |logit|` by `t` bin.
  - The Gumbel branches are byte-identical to before.
- **`jobs/fisher_train_full.slurm`** is `joint_train_full.slurm` with `--path fisher`.
  - Its defaults are Phase 5's recipe: `STEPS=93750 LAYERS=9 HIDDEN=256 BATCH=32 LR=1e-4`, with `SEED` defaulting to 0.
  - `NAME` defaults to `fisher_full_L<LAYERS>H<HIDDEN>_B<BATCH>_S<STEPS>_seed<SEED>`.
  - It exposes no variable for loss weights or time weighting. It runs for 12 h and resumes automatically from `last.pt`.
  - Guards: `NAME` must start with `fisher_`, and a non-default `LR` requires an explicit `NAME`. Any recipe other than Phase 5's prints `NOT paired with Phase 5`.
- **`jobs/fisher_eval.slurm`** passes `--num-samples 2000 --steps 100 --batch-size 500 --seed $EVAL_SEED --inits uniform_sphere --inference-fields mixture_logs eq28`.
  - `EVAL_SEED` defaults to 0. Eval seeds must be at least 10 apart.
  - The job refuses Gumbel checkpoints and writes to `outputs/fisher/`.
  - `--batch-size` is a pairing constant, not just a performance setting. Chunk `k` is seeded with `seed + k`, so the chunk size fixes the atom counts and the coordinate noise as much as the seed does.
  - `jobs/submit_seed_sweep.sh` drives both arms for the seed sweep.

## 9. Pairing contract

Take a Fisher run and the Phase 5 run with the same seed, batch size, capacity and data directory. They have the same initial parameters, the same batches in the same order, and the same draws from the `coordinate` generator. They therefore have bitwise the same `t`, `coords_t` and `coord_target` at every optimizer step and on every fixed validation batch. Two caveats apply:

- **Padding counts.** The coordinate noise draw is `B * N * 3` values, including padding. The identity therefore also needs identical batch composition and padded width, not just identical seeds.
- **The coordinate loss differs from step 0**, because the EGNN reads the categorical state. That difference is the effect being measured, not a pairing failure. Gate F4 checks generator state and draws, never the loss.

The pairing is tested at three levels:
- **Path.** `time`, `coord_target` and the coordinate generator state are bitwise equal, and each Fisher stream changes only its own field.
- **Training.** After a two-step fit, the `coordinate` generator state is equal for both paths. The training script builds an equal initial `state_dict` for both. A resume across the two objectives is refused in both directions.
- **Sampling.** `JointSamplerConfig` output is bitwise unchanged.

## 10. Verification record

**Gate C-b (2026-12-03, 20,000 samples).**

The stop condition for run 1 was that the Fisher endpoint path also generates none of the classes below about 1 %. That condition was not met: Fisher generated every rare class under both inference fields, at every step count. The Gumbel path generated none of them. The table shows generated frequencies at `N = 200`:

| Law | Class | Law value | Fisher `eq28`, oracle / MLP | Fisher `mixture_logs`, oracle / MLP | Gumbel, oracle / MLP |
| --- | --- | --- | --- | --- | --- |
| Charge | −1 | 0.0039 | 0.0286 / 0.0363 | 0.0037 / 0.0121 | 0 / 0 |
| Charge | +1 | 0.0107 | 0.0544 / 0.0640 | 0.0110 / 0.0251 | 0 / 0 |
| Bond | DOUBLE | 0.0038 | 0.0177 / 0.0164 | 0.0047 / 0.0081 | 0 / 0 |
| Bond | TRIPLE | 0.0018 | 0.0099 / 0.0120 | 0.0021 / 0.0051 | 0 / 0 |
| Bond | AROMATIC | 0.0056 | 0.0230 / 0.0212 | 0.0071 / 0.0101 | 0 / 0 |

Reading any charge or bond cross-entropy requires the per-`t`-bin floors at the QM9 laws, for bins `[0,0.1)` to `[0.9,1)`:
- Fisher charge: `0.0772, 0.0646, 0.0465, 0.0278, 0.0069, 0, 0, 0, 0, 0` (0.0225 at uniform `t`).
- Fisher bond: `0.3623, 0.2676, 0.1663, 0.0671, 0.0089, 0, ...` (0.0881 at uniform `t`).
- Gumbel: flat at 0.0499 for charge and 0.1899 for bond.

At 20,000 samples the Monte Carlo floor on total variation is 0.0047 for T1 and 0.0078 for T2. A TV below these floors cannot be distinguished from a perfect sampler.

**Smoke run (2026-12-05, on CPU).** The run was a two-step `--path fisher --fields all` fit on 32 molecules, at run 1's capacity and recipe. It was followed by one sample-and-decode under both inference fields and one `evaluate_joint.py` pass. It checked:
- the checkpoint contract of §8.3;
- decoded classes equal the argmax of the returned state;
- bonds are bitwise symmetric with a zero diagonal, and padding holds exact zeros;
- every value is finite;
- norm error and relative tangency are at most `2.4e-7`, with no orthant repairs;
- under `eq28` the decoded class agrees with the last logits' argmax in every case;
- a second run in a fresh directory is bitwise identical.

Both jobs were also exercised under bash 3.2 with stubbed modules, including each of their refusals.

**Gates at submission.** All four gates were met before the cluster run:
- F2: the test suite and the smoke run.
- C-b: the toys and floors above.
- F4: the draw-level equalities, which are tested.
- C-e: the decision rule, written into the results document before its numbers.

## 11. Comparison protocol, results and open items

- **The decision rule and the claim limits** are reproduced unchanged in [`FISHER_RESULTS.md`](../Results/FISHER_RESULTS.md) §3 and §4. The rule (§22.5.1 of the full plan) was frozen on 2026-12-01 against Phase 5 with `init = gumbel`. The claim limits come from §22.6 of the full plan. Both are judged on `eq28`.
- **Results:**
  - [`FISHER_RESULTS.md`](../Results/FISHER_RESULTS.md) §5: run 1, with the verdict "trade-off".
  - [`FISHER_vs_GUMBEL.md`](../Results/FISHER_vs_GUMBEL.md): the side-by-side comparison, the per-`t` evidence, and the comparison with the paper.
  - [`SEED_SWEEP_FINDINGS.md`](../Results/SEED_SWEEP_FINDINGS.md): the results over three training seeds.
- **Rules for any write-up:**
  - Compare the paths in sample space only, with molecule-level bootstrap intervals (I14).
  - Do not attribute a molecule-stability change to the path without the per-`t` coordinate-loss mechanism beside it.
  - This is not a reproduction of the paper's QM9 numbers. The backbone, the training budget and the treatment of bonds and charges all differ, and there is no OT.
  - Claim no priority for the three results derived in this project: the `t = 1/2` threshold, the closed-form toy oracle, and the localization of Eq. 28's bias to `t < 1/2`.
- **Open ablations**, in order of expected value:
  1. **A `t` distribution biased toward `t < 1/2`** (needs retraining). This directly tests the seed sweep's hypothesis: that identifiability above `t = 1/2` leaves no pressure toward joint coherence.
  2. **The step count**, `{25, 50, 100, 200, 500}`, on one checkpoint (inference only), because Fisher's total variation depends on it.
  3. **The prior and the time schedule, changed together** (needs retraining). The paper reports that a variant with a Gaussian prior, endpoint parameterization and cosine schedule did substantially better than Fisher-Flow on QM9.
  4. **OT coupling**, at molecule scope, if its three open issues are settled (§4.2).
  5. **The velocity parameterization**, only after a new decision (§4.2).

## Guardrails

- Preserve existing user changes. Check the repository status before editing, and do not overwrite unrelated or untracked files.
- Never regenerate, rename or delete `.smol` files.
- Do not modify the SemlaFlow reference repository. Keep all project code and documentation under `RMSW-molecular-generation/`.
- Do not install packages or edit dependency files without approval. `POT` is deliberately not required (§4.2). `rdkit` is present, but it belongs to Phase 6, not to this path.
- Do not touch `gumbel_flow.py`, `GumbelPathConfig`, `JointSamplerConfig`, the `gumbel` stream name or its seed. The Gumbel path's tests must keep passing unchanged, and its checkpoints must stay resumable (§8.3).
- Do not run training or large-scale sampling locally. Heavy work goes to the cluster as a Slurm job. Local runs are limited to unit tests and smoke checks that take seconds.
- Record every path choice, and every value the paper leaves unspecified, in the run manifest. Mark each as an adaptation where it is one.
- Do not report a change in molecule stability or validity as a result of this path without a mechanism (§11).

## Appendix A. Section map from the full plan

Code, tests and the results documents cite sections of the full plan (`git show 0bf0dd6:md/FISHER_FLOW_IMPLEMENTATION.md`). This table shows where each section's content now lives.

| Full plan | Here |
| --- | --- |
| §1, §2 | §1 |
| §3 | §1.3, §7, §11 |
| §4.1, §4.3, §5, §6.1–6.4 | §2.1 |
| §4.2, §7.1, §7.2 | §2.2 |
| §4.4 | §6 |
| §4.5, §14.7, §22.6 | §11; [`FISHER_RESULTS.md`](../Results/FISHER_RESULTS.md) §4 |
| §7.3, §12.5, §22.1 | §2.3 |
| §7.4, §8, §10.1, §11 | §4.2 |
| §9, §14.8 | §3 |
| §10.2, §10.3 | §4.1, §5.2 |
| §10.4; §26 items 13 and 15 | §1.3 |
| §12.1 | §5.1 |
| §12.2, §14.6, §28.5, §28.6, §28.10 | §5.2 |
| §12.3, §12.4, §14.2 and §14.3 (sampling side) | §5.3 |
| §13 | §6 |
| §14.1–14.5; §22.2 (I14); §23.1 | §7 |
| §15, §20 | `tests/test_fisher_flow.py` and the joint test files. The M-table itself exists only in the full plan |
| §16, §17.1–17.3, §21 | Removed: these were the plan written before implementation, and the coordinate + atom variant was never built |
| §17.4.1 | §1.2 |
| §17.4.2–17.4.4 | §8.2 |
| §17.4.5 | §5, §8.1 |
| §17.4.6, §18 | §8.3, §8.4 |
| §17.4.7, §17.4.9, §22.4, §25, §28.3, §28.4, §28.9 | §10 |
| §17.4.8, §19 | §9 |
| §22.3, §22.5, §22.5.1 | [`FISHER_RESULTS.md`](../Results/FISHER_RESULTS.md) §3; the baselines are in `PHASE5_PLAN.md` §16 |
| §23.2 | §11 |
| §24, §26, §27 | Removed. Settled decisions are folded into §1–§6 |
| §28.1, §28.7, §28.8 | §8 |
| §28.2 (the eight departures) | Items 1 and 8: §2.3. Item 2: §5.3. Item 3: §5.2. Items 4 and 5: §5.3. Item 6: §4.2. Item 7: §3 |
