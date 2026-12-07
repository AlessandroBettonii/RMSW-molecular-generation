# Increasing-Signal Gumbel-Softmax Path: Specification

**Status:** proposed alternative, not implemented. The project's categorical baseline reproduces Gumbel-Softmax Flow Matching (Tang et al., 2025) as written. This document specifies a variant that can be added later and reported as a separate method.
**Date:** 2026-11-23
**Scope:** the categorical part of the joint flow in [`GUMBEL_FLOW_IMPLEMENTATION.md`](../Gumbel%20FM/GUMBEL_FLOW_IMPLEMENTATION.md) (shared parts in [`QM9_AND_EGNN.md`](../Architecture%20and%20Data/QM9_AND_EGNN.md)): atom types first, then formal charges and upper-triangle bonds. The coordinate path, EGNN, masks and vocabularies are unchanged.

## 1. Summary

The paper trains on one interpolant (Eq. 9) and samples with a velocity field (Eq. 12–13) that is not the velocity of that interpolant (§3). This variant changes only the training interpolant and the starting distribution. With those two changes, the paper's own inference rule becomes the exact marginal velocity of the training path.

```text
paper, Eq. 9:   ℓ_t = (e_k + g/β) / τ(t)           label-to-noise ratio fixed at β for all t
this variant:   ℓ_t = b + α(t)·e_k + σ·g           label grows from 0, noise scale fixed
                x_t = softmax(ℓ_t)
```

| Component | Paper as written | This variant |
|---|---|---|
| Network and inputs | denoiser `x_θ(x_t, t)` on simplex inputs | unchanged |
| Training loss | cross-entropy `−log x_θ(x_t,t)_k` | unchanged |
| Inference rule | `v = Σ_k x_θ,k · (λ/τ(t)) · x_k (e_k − x)` (Eq. 12–13) | unchanged in form; `τ_max = (e^λ − 1)/α_max` (≈ 1.59 for the defaults) |
| Training interpolant | `softmax((e_k + g/β)/τ(t))`, τ_max = 10 | `softmax(b + α(t)e_k + σg)` |
| Sampling start | the single point `1/K` (Algorithm 2) | a random draw `softmax(b + σg)` |
| Integration | simplex Euler + `SIMPLEXPROJ` | update the logits, then softmax; no projection |

Properties, derived in §5 and checked numerically in §10:

- The initial distribution doesn't depend on the data and is sampled exactly.
- The conditional velocity is the exact time derivative of the interpolant, with the sampled Gumbel noise held fixed.
- The marginal velocity is linear in the per-variable clean-class posterior, so a cross-entropy denoiser gives it exactly, including for correlated variables in a molecule.
- The endpoint law at t = 1 is known in closed form. With the defaults, argmax decoding picks the wrong class with probability 2.5e-5 for K = 5.
- The path is defined on the closed interval [0, 1]. It shares the coordinates' time variable (noise at 0, data at 1) with no endpoint cut-off.

## 2. Notation

| Symbol | Meaning |
|---|---|
| `K` | number of classes of one categorical variable (atoms 5, charges 3, bonds 5) |
| `k` | clean class of one variable; `e_k` its one-hot vector |
| `x ∈ Δ^{K−1}` | simplex state of one variable; `ℓ ∈ R^K` its logits, `x = softmax(ℓ)` |
| `g` | i.i.d. standard Gumbel noise, one vector per variable per trajectory |
| `t ∈ [0,1]` | time; noise at 0, data at 1 (same convention as the coordinate path) |
| `J(x)` | softmax Jacobian `diag(x) − x xᵀ`; `J(x)·1 = 0`, so it ignores constant logit shifts |
| `X_t` | full noisy molecular state: coordinates, all atom/charge/bond simplex states, masks, counts |
| `π_data` | clean-class distribution; `π_train` its training-split estimate |

A "variable" is one real atom (atom type or charge) or one valid upper-triangle atom pair (bond). All formulas below act independently on each variable's last dimension `[..., K]`.

## 3. Why the paper's formulation needs a change

### 3.1 The label-to-noise ratio is fixed

In Eq. 9, the label `e_k` and the noise `g/β` are divided by the same temperature `τ(t)`. Their ratio is `β` at every t; time only rescales all logits together. Write `a = e_k + g/β` (fixed along a trajectory). Then `x_t = softmax(a/τ(t))`, and `a` can be recovered from `x_t` up to a constant: `a = τ(t)·log x_t + c·1`.

### 3.2 Consequences

1. **The exact velocity needs no network.** Differentiating Eq. 9 with g held fixed (the paper's Eq. 10 / Eq. 36) gives `u = (λ/τ)·x ⊙ (a − ⟨x,a⟩)`. Substituting `a` from 3.1:

   ```text
   u(x_t) = λ · x_t ⊙ (log x_t − ⟨x_t, log x_t⟩)
   ```

   This depends on `x_t` only, not on the label k. So the marginal velocity of the paper's path is this same formula. Following it only sharpens the starting point. (Checked against finite differences: max error 2e-11.)
2. **The class is decided at t = 0.** `argmax x_t = argmax a` for every t. The target class wins with probability `e^β/(e^β + K − 1)` at every time, including t = 1: 0.649 for K = 5 and 0.787 for K = 3 at β = 2 (Monte Carlo: 0.647 for K = 5).
3. **x_0 is not noise.** At τ_max = 10, every entry of `x_0` is within a few percent of `1/K`, so it looks uniform. But `a` is recoverable from it exactly, so `x_0` carries as much label information as `x_1`.
4. **The inference field belongs to a different path.** Eq. 13 (`g = 0`) is the derivative of the noise-free path `softmax(e_k/τ(t))`, not of Eq. 9. In one check at t = 0.6 it differed from the exact derivative by 0.36 (max abs).
5. **Algorithm 2 as written is deterministic.** It starts every sample from the point `1/K` and integrates a deterministic ODE. Without context that differs between samples, every run returns the same output.

### 3.3 Why this is easy to miss

Each proposition in the paper is correct about its own object. Proposition 1 (continuity) is proved for the derivative with the Gumbel noise kept (Appendix C.2, Eq. 40). Proposition 3 (cross-entropy is a valid flow-matching loss) is proved with the zero-noise field (Appendix C.3, Eq. 52). The gap is in combining them. A learned field reproduces the training distribution only if it was trained toward the velocity that actually generates the training path. The paper states the `g = 0` substitution openly as a design choice ("we want the velocity field to point toward the predicted denoised distribution").

### 3.4 Code availability

As of 2026-11-23, the code link in the paper (`huggingface.co/ChatterjeeLab/GumbelFlow`) returns HTTP 401. No public repository was found on the authors' Hugging Face or GitHub accounts, and arXiv has only v1. The released implementation may differ from the paper text, in particular for the sampling start, since the paper reports diverse samples. A reproduction can only follow the paper text.

## 4. Path definition

### 4.1 Interpolant

For one variable with clean class `k`:

```text
g ~ Gumbel(0,1)^K, sampled once per variable per trajectory, held fixed over t
ℓ_t = b + α(t)·e_k + σ·g
x_t = softmax(ℓ_t)
```

`b ∈ R^K` is a fixed logit offset: `b = 0` by default, or the frequency-informed variant of §5.6.

### 4.2 Schedule

```text
α(t)  = α_max · (e^{λt} − 1) / (e^λ − 1)        α(0) = 0, α(1) = α_max
α'(t) = α_max · λ · e^{λt} / (e^λ − 1)
s(t)  = α(t) / σ                                 signal-to-noise ratio of the label logit
```

The exponential form keeps the paper's behaviour: the velocity grows as `e^{λt}`, so most of the commitment to a class happens late. Values for the defaults (`α_max = 12`, `λ = 3`, `σ = 1`, `b = 0`):

| t | α(t) | α'(t) | P(argmax x_t = k), K = 5 | K = 3 |
|---|---|---|---|---|
| 0 | 0 | 1.89 | 0.200 | 0.333 |
| 0.25 | 0.70 | 3.99 | 0.335 | 0.502 |
| 0.5 | 2.19 | 8.45 | 0.691 | 0.817 |
| 0.75 | 5.34 | 17.90 | 0.981 | 0.990 |
| 0.9 | 8.73 | 28.07 | 0.99935 | 0.99968 |
| 1 | 12.00 | 37.89 | 0.99998 | 0.99999 |

### 4.3 Relation to the paper's temperature

The paper's inference coefficient is `λ/τ(t) = λ·e^{λt}/τ_max`. It equals `α'(t)` exactly when

```text
τ_max = (e^λ − 1) / α_max          (= 1.5905 for λ = 3, α_max = 12)
```

The sampler is therefore literally the paper's Eq. 12–13, with τ_max chosen for this path. With the paper's values (`τ_max = 10`, `λ = 3`), `α(1) = 1.91`. That gives only a 0.628 chance of a correct argmax at t = 1 for K = 5, σ = 1, so the paper's τ_max can't be reused here. Configure `α_max` and derive τ_max, not the reverse.

## 5. Derivation

Each subsection answers one obligation of the categorical gate in the implementation plan.

### 5.1 Conditional path

`x_t = ψ_t(k, g) = softmax(b + α(t)e_k + σg)`, deterministic given `(k, g)`. One Gumbel vector is drawn per variable and held fixed along the trajectory. Gumbel draws are independent across atoms, charges and bond pairs, and independent of the coordinate noise. Nothing is set to zero.

### 5.2 Initial law

At t = 0, `ℓ_0 = b + σg` doesn't depend on `k`, so `p_0(x | k) = p_0(x)` for every k:

```text
p_0 = Concrete(π_0, temperature 1/σ),   log π_0 = b/σ
sample: x_0 = softmax(b + σ·g)
```

This is exact, needs no data, and is independent across variables and of the atom count. The posterior at t = 0 equals the data prior, `P(k | x_0) = π_data(k)`. A trained network should therefore output class frequencies at t = 0, which is a useful check.

### 5.3 Terminal law

At t = 1, `x_1 | k ~ Concrete(π^(k), 1/σ)` with `log π^(k) = (b + α_max·e_k)/σ`. This is a distribution in the simplex interior, close to but never exactly at a vertex. By the Gumbel-max trick, its argmax law is

```text
P(argmax x_1 = j | k) = softmax((b + α_max·e_k)/σ)_j
b = 0:  P(correct) = e^{s1} / (e^{s1} + K − 1),   s1 = α_max/σ
```

With the defaults, the error probability is 2.46e-5 (K = 5) and 1.23e-5 (K = 3). The argmax law of all generated variables is `π_data·C`, where `C` is this confusion matrix.

### 5.4 Conditional velocity

`b` and `g` don't depend on t, so `dℓ_t/dt = α'(t)·e_k`. By the chain rule:

```text
u_t(x | k) = J(x)·α'(t)·e_k = α'(t) · x_k · (e_k − x)
```

- Tangent to the simplex: `Σ_i u_i = α'·x_k·(1 − Σ_i x_i) = 0`.
- Moves mass toward k: `u_k = α' x_k (1 − x_k) ≥ 0`, and `u_j = −α' x_k x_j ≤ 0` for j ≠ k.
- Vanishes at the vertex `e_k` and on the face `x_k = 0`.
- Bounded: `|u_i| ≤ α'(t)/4`, and `α' ≤ 37.9` with the defaults.

This is the exact derivative of 5.1, with the Gumbel term kept. It is written in `(x, k)` only, because the noise enters `ℓ_t` additively with a time-independent coefficient. Every trajectory with label k passing through `x` at time t has this velocity, whatever its `g` was. The pushforward argument of the paper's Appendix C.2 then shows that `u_t(·|k)` generates `p_t(·|k)`.

### 5.5 Marginal velocity

Because `u_t(x|k)` depends only on `(x, k)`:

```text
v_t(x) = E[u_t(x_t | k) | x_t = x] = Σ_k P(k | x_t = x) · α'(t) · x_k · (e_k − x)
       = J(x) · α'(t) · P(· | x)
       = α'(t) · x ⊙ (p − ⟨p, x⟩·1),    p = P(· | x)
```

The field is linear in the clean-class posterior. By the standard flow-matching marginalization argument (Lipman et al., 2023, Thm. 1), `v_t` generates the marginal path `p_t`.

**For a molecule.** Conditional on the clean molecule, all path noises are independent. Each variable's conditional velocity depends only on its own state and label. So the marginal velocity of variable `i` is

```text
v_i(X_t) = J(x^i) · α'(t) · P(k_i = · | X_t)
```

Only per-variable posteriors conditioned on the full noisy state are needed, not the joint posterior over all labels. This is exactly what the EGNN's per-atom (and per-pair) softmax provides. A toy check with 3 strongly correlated variables confirms it: the product of marginals is at TV 0.52 from the joint, and the flow with per-variable posteriors recovers the joint to TV 0.011 (§10).

**Loss.** Cross-entropy `E[−log p_θ(k_i | X_t, t)]` is a proper scoring rule. Its minimizer is `p_θ = P(k_i | X_t)`, which, plugged into the formula above, gives the exact marginal field. The paper's Proposition 3 argument (gradient equivalence with velocity regression) also holds here, now with the field that actually generates the path. Use cross-entropy; velocity-MSE training is an optional ablation.

### 5.6 Prior and data prior

- **Default, `b = 0`.** Class frequencies are not needed for correctness and enter nothing.
- **Variant, `b = σ·log π_train`.** The prior's Gumbel-max class is then distributed as `π_train` at t = 0 (checked: `[0.498, 0.351, 0.081, 0.050, 0.019]` for `π = [0.50, 0.35, 0.08, 0.05, 0.02]`).
  - **Estimation.** Use the training split only. Atom and charge frequencies are computed over real atoms; bond frequencies over valid upper-triangle pairs. The frequencies are unconditional, not per atom count.
  - **Exactness.** `b` is part of the path definition, so the variant is exact too. Choosing it is a modelling decision, not a correctness fix.
  - **Rare classes.** It raises the endpoint error for rare classes: `P(correct | k) = π_k·e^{s1} / (π_k·e^{s1} + 1 − π_k)`. For a class with 0.2% frequency at s1 = 12, the error is about 3e-3, so this variant may need a larger `α_max`.

### 5.7 Terminal decoding

| Decoder | Operation | Discrepancy from the data law |
|---|---|---|
| D1 (default) | `argmax ℓ_1` (same as `argmax x_1`) | confusion matrix of §5.3; 2.5e-5 error with defaults |
| D2 | sample `k ~ p_θ(· \| X_1, t = 1)`, one extra network call at t = 1 | exact for an exact flow and posterior, because `(k, X_1)` then has the training joint law. Per-variable independent sampling adds an error bounded by the posterior entropy at t = 1, which is negligible at s1 = 12 |
| D3 | `argmax p_θ(· \| X_1)` | not distribution-preserving in general; don't use as default |

Report D1 and D2 as separate decoder ablations. With the exact posterior they gave the same law within Monte Carlo error (§10).

### 5.8 Exact posterior (tests and toys only)

`x_t | k` is a Concrete distribution with temperature `1/σ` and `log π^(k) = (b + α(t)e_k)/σ`. Its density gives, up to a constant independent of `k`:

```text
log P(k | x_t) = log π_data(k) − K · logsumexp_i( (b_i + α(t)·δ_ik − log x_t,i) / σ ) + const
```

For L jointly distributed toy variables, the joint posterior is `p_data(k_1..k_L) · Π_l p(x^l | k_l)`, normalized over the enumerated table, then marginalized per variable. Compute `log x_t` from logits with `log_softmax`. This oracle exists for verification only and is never used in molecule training or sampling.

## 6. Training procedure

```text
for each batch of clean molecules:
    t_b ~ Uniform(0,1) per molecule                     # shared with coordinates
    for atoms (and later charges, upper-triangle bonds):
        g ~ Gumbel(0,1)  shape [..., K]                 # dedicated training RNG stream
        ℓ_t = b + α(t_b)·onehot(k) + σ·g
        x_t = softmax(ℓ_t), zeroed on padding / invalid pairs
        (bonds: build the upper triangle once, mirror to (j,i))
    prediction = model(ModelState(coords_t, x_t ..., masks, counts), t)
    L_atom = masked cross-entropy(prediction.atom_logits, k), per-molecule reduction
```

- **Gumbel numerics.** Draw `U = rand().clamp(finfo.tiny, 1 − finfo.eps)` and set `g = −log(−log U)`. In float32 this bounds g to about [−4.5, 15.9]. Compute `x_t` with `softmax` and log-probabilities with `log_softmax`; never take `log` of a possibly underflowed `x`.
- **Validation.** Use a fixed time/noise RNG reused every epoch, as in the existing trainer policy.
- **Diagnostics.** Log cross-entropy by time bin. Its floor rises toward t = 0, where the best possible prediction is `π_data`, so the raw loss is not comparable to zero.

## 7. Sampling procedure

```text
ℓ ← b + σ·g_0 on real variables          # exact prior, §5.2
coords ← centered Gaussian prior          # unchanged
for n = 0 .. S−1:
    t0, t1 = n/S, (n+1)/S
    x = softmax(ℓ) (masked)
    pred = model(state(coords, x, ...), t0)
    p = softmax(pred.atom_logits)
    ℓ ← ℓ + (α(t1) − α(t0)) · p          # default "alpha-increment" update
    coords ← center(coords + (t1 − t0) · pred.coord_velocity)
decode with D1 (or D2: one extra call at t = 1)
```

- **Why update the logits.** The marginal field is `J(x)·α'(t)·p`, so in logit space the flow is `dℓ/dt = α'(t)·p_θ(X_t, t)`, up to a constant shift that softmax ignores. Updating `ℓ` and applying softmax solves the same ODE as the simplex form. The state can't leave the simplex, so no projection or clamping is needed. The logits stay bounded by `|b| + α_max + σ·max|g|`.
- **Why α-increments.** If `p` is held fixed over a step, the exact logit change is `(α(t1) − α(t0))·p`. Plain Euler uses `(t1 − t0)·α'(t0)·p`, which underestimates it on the exponential schedule. The plain-Euler variant is kept as an ablation (step-count comparison in §10).
- **Bonds.** Compute `p` and update `ℓ` on `upper_pair_mask` only, then mirror. Keep diagonal and invalid pairs at zero. Assert symmetry after every step.
- **Difference from Algorithm 2.**
  - the start is a random draw, not `1/K`;
  - the update is in logit space, with no `SIMPLEXPROJ`;
  - τ_max follows §4.3.

  At the level of the continuous ODE, the field is the paper's Eq. 12–13.

## 8. Configuration

One serializable `IncreasingSignalGumbelConfig`, stored in every checkpoint and run manifest:

| Field | Default | Rule |
|---|---|---|
| `path_name` | `"gumbel_increasing_signal_v1"` | identifies this variant vs. the paper reproduction |
| `alpha_max` | `12.0` | finite, > 0; derived `tau_max = (e^λ − 1)/alpha_max` is recorded |
| `decay_rate` (λ) | `3.0` | finite, > 0 (the paper's value) |
| `gumbel_scale` (σ) | `1.0` | finite, > 0 |
| `prior_bias` | `"none"` | `"none"` or `"train_frequencies"`; frequencies and their split hash stored when used |
| `uniform_clamp` | dtype `tiny` / `1 − eps` | Gumbel sampling clamp |
| `integrator` | `"alpha_increment"` | or `"euler"` |
| `steps` | `100` | integer ≥ 1 |
| `decoder` | `"argmax"` | or `"posterior_sample"` |
| `feature_types` | `["atom"]` | Phase 3: atoms only; later `"charge"`, `"bond"` |

The terminal confusion matrix implied by `alpha_max`, `σ` and `b` should be computed and stored with each run, so the endpoint discrepancy is recorded rather than assumed.

## 9. Implementation map

Build the paper reproduction so this variant drops in later as a second path class.

| Component | Paper reproduction | This variant | Shared? |
|---|---|---|---|
| Gumbel sampler, masks, bond mirroring | ✓ | ✓ | yes |
| Network / EGNN / heads | ✓ | ✓ | yes |
| Cross-entropy loss and reductions | ✓ | ✓ | yes |
| Training interpolant | Eq. 9 | §4.1 | no |
| Sampling start | paper's choice (`1/K`) | `softmax(b + σg)` | no |
| Per-step update | Eq. 12–13 simplex Euler + projection | α-increment logit update | no |
| Decoders | argmax | argmax / posterior sample | mostly |

Suggested layout, following the plan's module tree:

- `src/flows/categorical/base.py`: a `CategoricalPath` interface with
  - `sample_training_state(labels, t, mask, generator)`
  - `sample_prior(mask, generator)`
  - `step(sampler_state, probs, t0, t1)`
  - `decode(sampler_state, probs, mode, generator)`

  It also holds the shared helpers (Gumbel sampling, masking, simplex/tangent checks). All methods act on `[..., K]` with a `[...]` mask, so atoms `[B,N,K]` and upper-triangle bonds `[B,P,K]` use the same code.
- `src/flows/categorical/gumbel_flow.py`: `PaperGumbelPath` (reproduction) and `IncreasingSignalGumbelPath` (this document), each with its own config.
- `src/flows/sampler.py`: one categorical/joint loop that calls `path.step`, independent of which path is selected.
- `src/training/losses.py`: masked cross-entropy with the per-molecule reduction already used by `mse`.
- `tests/test_gumbel_increasing_signal.py`: the checks in §10.

With this split, adding the variant is limited to one class, one config and its tests.

## 10. Verification tests

Numbers in the last column come from one-off float64 NumPy checks run while writing this specification (100,000 samples). The tests below should reproduce them in the project's test suite.

| Test | Pass criterion | Observed in one-off checks |
|---|---|---|
| Analytic vs finite-difference velocity (§5.4) | max abs error < 1e-6 (float64, central differences) | 3.6e-11 |
| Tangency | `|Σ_i u_i| < 1e-12` | 0.0 |
| Paper-path diagnostics (§3.2) | exact derivative equals `λ x ⊙ (log x − ⟨x, log x⟩)`; target-win rate matches `e^β/(e^β+K−1)` | 2e-11; 0.647 vs 0.649 |
| Prior independence (§5.2) | argmax law at t = 0 uniform (or `π_train` with bias) within Monte Carlo tolerance | matches |
| Terminal confusion (§5.3) | empirical argmax confusion at t = 1 matches the closed form | — |
| Oracle transport, one variable (T1) | exact-posterior flow, 100 steps: TV(argmax law, π_data) within Monte Carlo noise | 0.0011 (b = 0), 0.0019 (bias) |
| Oracle transport, correlated joint (T2: L = 3, K = 5, 125 states) | joint TV close to the Monte Carlo floor | 0.0112 vs floor 0.0103 |
| Integrator comparison (T2) | TV at 10/25/50/100 steps, both integrators | α-increment 0.039/0.018/0.014/0.011; Euler 0.066/0.028/0.016/0.012 |
| Decoder agreement | D1 and D2 laws agree within Monte Carlo noise (oracle) | agree |
| Seeds and masks | identical outputs for identical seeds; padding and invalid pairs exactly zero; bond states symmetric after every step | — |
| Learned vs oracle posterior | KL(oracle ‖ learned) by time bin on T1/T2 after training | — |

In T1, `π_data = [0.50, 0.35, 0.08, 0.05, 0.02]` (QM9-like imbalance). In T2, the joint table is drawn from `Dirichlet(0.3)` over 125 states.

## 11. Comparison protocol against the paper reproduction

Run both paths with the same network, training budget, seeds and evaluation code:

1. **Toy T1/T2:** final-law TV/KL against the known distribution, learned-vs-oracle posterior error, step-count sensitivity.
2. **Atom types on QM9 (Phase 3/4):** generated atom-type frequencies vs training, per-molecule composition distribution by atom count.
3. **Full molecules (Phase 5–6):** the evaluation metrics and denominators of the implementation plan.

Ablations for this variant: `α_max ∈ {8, 12, 16}`, `λ ∈ {1, 3, 5}`, `σ ∈ {0.5, 1, 2}`, prior bias on/off, decoder D1/D2, integrator, steps ∈ {25, 50, 100, 200}. Change one group at a time; select on validation data only.

## 12. Risks and open questions

- **Unvalidated.** The construction is unpublished and untested beyond the toy checks above. Hyperparameters are starting values, not tuned results.
- **Prior spread (σ).** σ = 1 gives a spread-out prior (for K = 5, the largest entry has median 0.52 and interquartile range 0.40–0.69). Much larger σ pushes the prior toward vertices; much smaller makes inputs nearly uniform. Its effect on learning is unknown.
- **Bond imbalance.** Most valid pairs are `NO_BOND`. The `b = σ·log π_train` variant may matter more for bonds than for atoms, but raises rare-class endpoint error (§5.6).
- **Network input.** The plan feeds simplex vectors `x_t`. Feeding centered log-probabilities as extra features is an untested option.
- **Joint stability.** No new theory is needed for the coupling with coordinates (§5.5), but stability of joint training is an empirical question, as for the paper path.
- **Novelty.** Building softmax inputs as a growing label signal plus noise is a known pattern. Bayesian Flow Networks (Graves et al., 2023) and SSD-LM (Han et al., 2023) use Gaussian noise; Dirichlet FM (Stark et al., 2024) grows a concentration parameter. No published version of this Gumbel form, in which Eq. 13 becomes exact, was found in a brief search on 2026-11-23. That search is not a literature review; do one before claiming novelty.

## 13. References and provenance

- S. Tang, Y. Zhang, A. Tong, P. Chatterjee. *Gumbel-Softmax Flow Matching with Straight-Through Guidance for Controllable Biological Sequence Generation.* arXiv:2503.17361v1, 2025. Local copy: `PDF papers/3.3.Gumbel.pdf`. Equations cited: 8–13, 32–38, 40–48, 52–60; Algorithms 1–2; Appendix G.2.
- C. Maddison, A. Mnih, Y. W. Teh. *The Concrete Distribution.* ICLR 2017 (density used in §5.2–5.3, §5.8).
- E. Jang, S. Gu, B. Poole. *Categorical Reparameterization with Gumbel-Softmax.* ICLR 2017.
- Y. Lipman et al. *Flow Matching for Generative Modeling.* ICLR 2023 (marginal velocity, §5.5).
- A. Tong et al. *Improving and Generalizing Flow-Based Generative Models with Minibatch Optimal Transport.* TMLR 2024.
- A. Graves et al. *Bayesian Flow Networks.* 2023.
- X. Han, S. Kumar, Y. Tsvetkov. *SSD-LM: Semi-autoregressive Simplex-based Diffusion Language Model.* ACL 2023.
- H. Stark et al. *Dirichlet Flow Matching with Applications to DNA Sequence Design.* ICML 2024.

The analysis in §3 and the construction in §4–§7 were derived during Phase 3 planning (2026-11-22/23) from the paper's equations, not taken from another source. The numerical checks in §10 were one-off scripts outside the repository; the tests specified there are the reproducible record.
