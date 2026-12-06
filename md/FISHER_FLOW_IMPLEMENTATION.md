# Fisher-Flow Matching: Implementation Plan

## 1. Purpose and current state

This document is the implementation specification for a **second categorical flow path** in
`RMSW-molecular-generation`: Fisher-Flow, from Davis et al., [*Fisher Flow Matching for Generative Modeling over Discrete Data*](https://arxiv.org/abs/2405.14664) (NeurIPS 2024, arXiv:2405.14664v4; local copy `PDF papers/3.2.Fisher.pdf`). It is the counterpart of the Gumbel-Softmax categorical path specified in [`EGNN_AND_GUMBEL_IMPLEMENTATION.md`](EGNN_AND_GUMBEL_IMPLEMENTATION.md) and follows that document's conventions: equation and algorithm numbers refer to the paper, every departure forced by this architecture or task is marked **[adaptation]**, and reference values are measured rather than asserted.

The master plan already reserves the slot this fills. It states that "Fisher-Rao is not implemented. `src/flows/categorical/fisher_rao_flow.py` stays an unimplemented stub, kept only so a later comparison has a place to live; it is not a prerequisite for Phase 3." That stub is still a single docstring line. This plan is the later comparison.

What exists today, and what this plan therefore builds against:

| Component | State |
| --- | --- |
| Data layer (QM9 `.smol`, preprocessing, batching) | Complete; contract in [`QM9_preprocessing_contract.md`](QM9_preprocessing_contract.md) |
| Vanilla EGNN backbone, heads, coordinate flow | Complete (Phases 1-2) |
| Gumbel-Softmax categorical path | Complete and verified (Phase 3), `src/flows/categorical/gumbel_flow.py` |
| Joint coordinates + atom types | Complete and closed (Phase 4), records in [`PHASE4_JOINT_EVALUATION.md`](PHASE4_JOINT_EVALUATION.md) and [`PHASE4_SAMPLE_QUALITY.md`](PHASE4_SAMPLE_QUALITY.md) |
| Formal charges and bonds | **Implemented 2026-11-26** for the Gumbel path ([`PHASE5_PLAN.md`](PHASE5_PLAN.md) §15). **Trained and evaluated 2026-11-27** ([`PHASE5_PLAN.md`](PHASE5_PLAN.md) §16; G3 passes). A Fisher run extends to charges and bonds only at equal field coverage, which now exists. §1.2 sets out what that run changes here |
| RDKit decoding and generation evaluation | Planned, not implemented ([`PHASE6_PLAN.md`](PHASE6_PLAN.md)) |
| Fisher-Rao categorical path | **Unimplemented stub — this document** |

Fisher-Flow replaces *one component*: the categorical probability path and its sampler update. The coordinate path, the EGNN, the heads, the trainer loop, the atom-count prior, the decoder and the evaluation code are untouched by it. Keeping that boundary sharp is what makes the comparison against the Gumbel path meaningful, and §19 proves the part of the boundary that is load-bearing.

### 1.1 The finding that should be read before the rest

The toy problems of §22.4 were **run, not merely specified**, before any cluster time was requested, and they invert the plan's cheapest option. On both known-answer laws the paper's **velocity** parameterization (Eq. 7 / Algorithm 1) recovers the target to `1.2x` and `1.5x` the Monte-Carlo floor of the estimator, improving as the step count rises. The paper's own **endpoint** parameterization (Appendix F.6, the one its QM9 experiment used) plateaus about ten times higher, and on the correlated law it is **worse than the Gumbel baseline it is meant to be compared against**.

The endpoint parameterization is also the only one that costs nothing: it reuses the existing clean-class logit heads, the existing cross-entropy and its reduction, so it changes exactly one thing against the Phase 4 baseline. **The parameterization that makes the comparison clean is the one the toys say is biased.** §10.3 sets out the pre-committed run order that resolves this without choosing blind, and §22.5 fixes the decision rule in advance. Two further measured facts drive much of the plan below: the clean class becomes a **deterministic function of the state at `t = 1/2`** (§14.1), so both loss floors are exactly zero above it; and the per-field cross-entropy floors differ between the paths (`0.2677` against `0.5577`), so **a raw cross-path cross-entropy comparison is invalid** (§22.2, invariant I14).

*Decided 2026-12-01 (user):* the implementation trains the **categorical fields** with the **endpoint** parameterization (b). Fisher-Flow applies to the categorical fields only, namely atom types, charges and bonds. The coordinates keep the project's continuous flow matching unchanged: the linear Gaussian interpolant, the velocity target, the same coordinate head and the same EGNN. Coordinate treatment, including the coordinate loss weight and any time weighting, must be **identical in the Fisher and Gumbel arms**, so that the comparison isolates the categorical path (§10.4, §26 item 15). **Settled 2026-12-01 (user): §26 item 15 (c).** Fisher runs use Phase 5's loss settings: all weights `1.0` and no time weighting. Phase 5 is therefore the direct paired baseline. **Run 1 is four-field** (§26 item 13 (b)), specified in §17.4. The velocity parameterization (a) is not implemented in this round and is no longer pre-committed as run 2 (§10.3). The toy evidence above stays on the record, so an endpoint plateau is the expected result and not a verdict on the path.

This is **not a numbered project phase.** Phases 1-6 are defined in the master plan and Fisher-Flow is not one of them; it is an alternative path that is developed against the already-closed Phase 4 model and gated separately (§25). Its stages deliberately mirror the Gumbel path's own history: verify the path on synthetic distributions first, then train the joint coordinate + atom-type model, and only extend to charges and bonds once Phase 5 exists for the Gumbel path, so the two paths are always compared at equal field coverage.

### 1.2 Status after Phase 5 (2026-11-27)

**Gates.**
- **G0:** clear, per [`PHASE4_SAMPLE_QUALITY.md`](PHASE4_SAMPLE_QUALITY.md) §11. It cleared on that section's reading, *not* on §25's literal thresholds: the 32-molecule retry reached late-`t` coordinate loss 0.447 / 0.423 and stability 0.619 / 0.176. §11 shows those samples land on the ladder rung their accuracy predicts, which rules out the path or sampler defect G0 exists to catch.
- **F1:** settled. The recipe is 9 layers / 256 hidden, 93,750 steps, batch 32, LR `1e-4`, all weights `1.0`.
- **Field coverage:** equal coverage exists, since the Phase 5 Gumbel run is trained and scored.
- **F0: accepted 2026-12-01 (user)**, covering this specification, §17.4, the §10.3 decision and the §26 decisions, with §26 item 14's thresholds written into §22.5.1. **Nothing gates implementation any more** except the stage gates of §25 (C-a, C-b, F2, F4, C-e).

**What Phase 5 measured that changes this plan.** Same recipe, paired draws, against Phase 4 9/256:
- coordinate MSE 0.988 → **0.674**;
- atom stability 0.743 → **0.910**;
- molecule stability 0.0175 → **0.3915** (QM9 0.951);
- effective coordinate error ≈ 0.06–0.07 → **≈ 0.035 Å**.

The coordinate gain sits at mid `t`: −34 % to −60 % in the [0.4, 0.8) bins, −1 % below `t = 0.1` and −8 % above 0.9. That moves three things.

1. **§3's premise holds for the atom field only.** §3 says the categorical field "is not the binding constraint". Phase 5 shows that categorical *state* fed to the coordinate head (bonds) can halve the coordinate error. The two paths deliver differently informative states at mid `t`:
   - Under Gumbel, a variable's own-state posterior is **flat in `t`**: bond 0.203–0.210 and atom 0.517–0.536 across the ten bins (`PHASE5_PLAN.md` §16.2), because the label-to-noise ratio is fixed at `β`.
   - Under Fisher, the clean class is a **deterministic function of the state for `t > 1/2`** (§14.1).

   A four-field Fisher run therefore changes how much graph information the coordinate head sees in exactly the `t` range where Phase 5's gain sits. A stability change from Fisher now has a *candidate* mechanism. It must still be shown, and the per-`t` coordinate loss is where to look.
2. **Only the four-field comparison has resolution.** The coordinate + atom baseline scores molecule stability 0.0175 (binomial SE ≈ 0.003). The four-field baseline scores 0.3915 (SE ≈ 0.011). The Gumbel path's current categorical weaknesses are also all in the new fields:
   - DOUBLE −43 % and TRIPLE −55 % of bonded pairs, AROMATIC +34 %;
   - N⁺ +57 % per molecule;
   - the bond head and the geometry agree on the full graph in only 66 % of molecules.

   A coordinate + atom run cannot see any of these. §26 item 13 proposes making the first cluster run four-field.
3. **Baselines and stale facts are updated in place, with the old values kept:**
   - §22.3 gains the same-recipe columns beside B32_3M.
   - §22.5's thresholds were written against B32_3M and must be re-set (§26 item 14).
   - The test baseline is 204 (§20.3).
   - The seed offsets now taken are listed in §17.3.
   - The stream-seed fork of §26 item 7 was settled by Phase 5.
   - The I14 per-field floors for the charge field (`K = 3`) and the bond field (`K = 5`, 88 % `NO_BOND`) are **not yet measured on either path**. They are owed before any four-field cross-entropy is read (gate C-b).

## 2. Scope and non-goals

In scope:

1. The Fisher-Rao / sphere-map geometry kernel, implemented beside `src/flows/categorical/base.py`.
2. The Fisher-Flow conditional path, source distribution, training target and sampler for one categorical field, on `[..., K]` tensors with a boolean mask, so atom types, charges and canonical bond pairs share one implementation exactly as the Gumbel path does.
3. The paper's **endpoint parameterization** (Appendix F.6, Eq. 28) as the first implementation, because it reuses this project's existing clean-class logit heads and cross-entropy loss unchanged, and because it is the parameterization the paper's own *de novo* molecule experiment used.
4. The paper's **velocity-regression parameterization** (Eq. 7, Algorithm 1) as a declared, separately gated extension, since it requires a model output the current heads do not produce. **Not implemented in this round** (decided 2026-12-01, §10.3): starting it needs a new decision.
5. Riemannian optimal-transport coupling (§3.4 of the paper) as an optional, off-by-default stage.
6. A paired comparison protocol against the Phase 4 Gumbel baseline, with a decision rule fixed in advance (§22).

Not in scope, and not to be added silently:

- Any change to the coordinate path, its prior, or its target velocity. Coordinates use continuous flow matching in both arms. *Added 2026-12-01 (user):* the comparison is on the categorical path only, so the coordinate loss weight and time weighting must also equal the paired Gumbel arm's.
- Any change to the EGNN architecture, except the single new head required by the velocity parameterization, and only once that extension is explicitly started.
- The paper's language-modelling masked-path variant (§4.5), its `e`-geodesic alternatives (Appendix E.2), or property-conditional generation.
- Replacing the Gumbel path. Both paths stay in the tree and both stay selectable; the default changes only on the measured grounds of §22.
- ~~Charges and bonds, whose categorical fields are specified in [`PHASE5_PLAN.md`](PHASE5_PLAN.md).~~ *In scope since 2026-12-01:* run 1 is four-field (§17.4). The fields' data, labels and heads remain as [`PHASE5_PLAN.md`](PHASE5_PLAN.md) specifies them. Only their categorical path changes.

## 3. What this can and cannot fix

This has to be stated before any result is produced, because the project's current failure mode invites exactly the wrong conclusion.

Phase 4 reached validation coordinate MSE `1.031` and atom cross-entropy `0.389`, both beating their references, and its scale runs reached atom cross-entropy `0.375` (9 layers / 256 hidden) and `0.371` (4/128, 937,500 steps). **Its samples are nevertheless not chemically valid**: EDM atom stability `0.593` and molecule stability `0.000`, against `0.993` and `0.952` for real QM9. [`PHASE4_SAMPLE_QUALITY.md`](PHASE4_SAMPLE_QUALITY.md) §4.1 diagnoses that as **coordinate precision, not a categorical defect**: perturbing real QM9 geometries with Gaussian noise, keeping true atom types and using no bond information at all, reproduces the signature at `sigma ~= 0.08 A`, while molecule stability needs `sigma <= 0.02-0.03 A`. §4.3 adds that the coordinate-only Phase 2 checkpoint is just as fragmented as the joint model (single-fragment rate at 1.6 A: `0.535` coordinate-only vs `0.545` joint, QM9 `1.000`), and the sampler-step sweep from 100 to 1000 Euler steps left stability flat, so the integrator is not the cause either.

Therefore:

- Fisher-Flow **cannot** be expected to raise molecule stability, and a run that fails to raise it has not failed as a categorical path.
- A run that *does* raise it must explain the mechanism, because the sigma-ladder says the categorical field is not the binding constraint.
- The comparison is scored on **categorical** quantities — per-field unweighted cross-entropy, generated class distributions against the training split, distinct compositions, endpoint margins, sampler diagnostics — and on whether the coordinate terms are left unharmed.
- Cross-path loss comparisons use the **unweighted per-field terms, never `total`**, which is weight-dependent.

*Qualified by Phase 5 (2026-11-27, §1.2):* the first two bullets hold for a coordinate + atom-type run, where they were written. At four-field coverage, the Phase 5 Gumbel run halved the coordinate error by feeding bond state to the coordinate head. A Fisher run that changes how informative that state is at mid `t` *can* move molecule stability for a categorical reason. The rule that a stability change needs a mechanism stays. The mechanism to test is now named: the per-`t` coordinate loss, compared bin by bin against Phase 5's.

What Fisher-Flow is actually expected to buy is structural, and each item is a measurement, not a promise:

| Claim | Why it might hold | Where it is tested |
| --- | --- | --- |
| The training target is the exact velocity of the training path | The conditional field is the geodesic's own `x_t` derivative, so the Gumbel path's deliberate train/inference mismatch (its Eq. 13 zeroes the noise term) does not arise | §14.5, §15 rows M4-M5 |
| Any source distribution is admissible | The construction is at interpolant level between two points, not a distribution-level Dirichlet family (contribution A2) | §9.3, the prior ablation |
| The sampler start carries per-sample randomness by construction | The source is a distribution on `S^d_+`, not a single barycentre, so the Gumbel path's `1/K`-start collapse question does not recur in the same form | §9, §22.2 |
| A sharp endpoint | The interpolant reaches the target exactly at `t = 1`, where the Gumbel endpoint is interior (`[0.6205, 0.0949, ...]` for `K = 5`) | §14.3, but read it with §14.2: sharpness becomes a statement about the network's logit scale, not the sampler |
| Numerical stability near the vertices | The sphere map removes the Fisher-Rao metric's division by `p_i`, and the metric extends to the boundary | §15, float32 and float64 |

The last row cuts both ways, and this is the single most important technical finding of this plan: the sphere map removes one singularity, and the `1/(1-t)` factor of Eq. 7's conditional field introduces another at `t -> 1` that is **not** curable by using float64. §7.3 measures it.

## 4. Provenance and the paper's internal inconsistencies

The paper is followed as written. Where it contradicts itself, this plan records both readings, states which is implemented, and marks the choice **[adaptation]** — the policy the Gumbel path used for Algorithm 2's initialization.

### 4.1 Time direction

The paper uses **both** conventions in different places:

| Location | Reading |
| --- | --- |
| §2.2, "Notation and convention" | "`t = 0` corresponds to `p_data` and `t = 1` corresponds to the terminal distribution ... an easy-to-sample from source distribution" — data at `t = 0` |
| §2.2, boundary conditions | "`p_t` satisfies the boundary conditions, `p_0 = p_data` and `p_1 = p_prior`" — data at `t = 0` |
| Eq. 7, the RCFM objective | regresses `log_{x_t}(x_1) / (1 - t)`, whose integral curve **arrives at `x_1` at `t = 1`** |
| Algorithm 1 (Appendix F.2), line 3 | `t, x_0, x_1 ~ U(0,1), p_0, p_1 = p_data` |
| Algorithm 1, line 4 comment | "Since `x_1` is one-hot encoded, it is on `S^d_+`" — `x_1` is the data |
| Algorithm 1, line 6 | `x_t <- exp_{x_0}(t log_{x_0}(x_1))` — the path starts at `x_0` |
| §3.5, Training | "one can take `p_0 = U(S^d_+)`, by default" — source at `t = 0` |
| §3.2, inference | "our flow pushes forward a prior on `p_1 ∈ S^d_+` to a desired target, `p_0`" — prior at `t = 1` |
| Appendix E.1, Eq. 26 | `p_t(x_t | x_0 = e_i)`, the data vertex written as `x_0` |

The prose convention and the operative objects disagree, and Algorithm 1 line 3 contradicts *itself* by listing `p_1 = p_data` beside a comment and an interpolant that treat `x_1` as the data endpoint.

**[adaptation]** Implement `t = 0 -> source (prior)`, `t = 1 -> data`. Reasons: it is what Eq. 7, Algorithm 1 and §3.5 actually compute; it matches this project's coordinate path (`x_t = (1-t) z + t x`, noise at 0, data at 1) and the Gumbel path, so the single shared `t` per molecule keeps one meaning across modalities; and no integration direction has to be reversed in `src/flows/sampler.py`. Record the choice as `time_convention: "data_at_one"` and state in any write-up that the paper's §2.2 prose uses the opposite labelling. This is not bookkeeping: the `1/(1-t)` factor and every `t -> 1` endpoint check are correct under only one of the two readings.

### 4.2 Smoothing the data endpoint

§3.1 moves the Dirac masses off the vertices into the relative interior "by simply applying any smoothing function", citing label smoothing (ref 70, Szegedy et al.), and §3.2 motivates the sphere map partly because flowing to a vertex makes the Fisher-Rao norm diverge. Algorithm 1 line 4 instead comments that the one-hot `x_1` is already *on* `S^d_+`, i.e. the unsmoothed vertex is admissible because the metric extends to the boundary. Neither a smoothing function nor a strength is specified anywhere in the paper, and the released QM9 code uses none. **Decided 2026-12-01 (user): no smoothing is implemented.** The target is the literal one-hot vertex of Algorithm 1 line 4 (`eps = 0`). §8 is kept as a record of what smoothing would do and of when it could be introduced as a remedy.

### 4.3 The symbol `S^d_+` is overloaded

Eq. 6 maps into the **unit** sphere's positive orthant, while Appendix B defines `Psi: Delta^d -> S^d_+, x -> (2 sqrt(x_0), ..., 2 sqrt(x_d))` with `S^d_+ := {x : ||x||_2 = 2, x >= 0}`, the **radius-2** orthant. Both are written `S^d_+`. Every length doubles and every squared norm quadruples between the two conventions, so a loss written in unit-sphere units is `1/4` of the same loss in Fisher-Rao units. This changes no ODE — the factor rescales `v_theta` and `u_t` alike — but it must be recorded, because it is the difference between a reported loss value that matches the paper's units and one that does not. §6.1 fixes the convention.

### 4.4 What the paper leaves unspecified

| Quantity | Paper | This plan |
| --- | --- | --- |
| Smoothing function `xi` and its strength | "any smoothing function" (§3.1) | **None implemented** (decided 2026-12-01). The target is the one-hot vertex, as in Algorithm 1. §8 records smoothing as a possible remedy only |
| Numerical guards (`arccos` clamping, `sin` near zero, `t -> 1`) | Not discussed; implementation delegated to ports of `Manifolds.jl` / `geoopt` (Appendix F.1) | **[adaptation]** §7.2-7.3, with measured tolerances |
| Time schedule `kappa` in Eq. 28 | Symbol introduced with no definition or default; §4.4 separately notes a cosine schedule helped a competing method | **[adaptation]** §12.1, identity by default, cosine as a named ablation |
| Decoder | "sampling using the mapped categorical or greedily by ... the closest vertex" (§3.2) | `argmax`, matching the Gumbel baseline so both paths share a decoder (§12.3) |
| Which representation the network consumes | Never stated | **[adaptation]** §6.4, the simplex image `p = x_t^2`, forced by `atom_feature_dim == atom_classes` |
| Loss for the endpoint parameterization | F.6 names the parameterization only | **[adaptation]** §10.2, cross-entropy |
| OT solver and minibatch size | POT (ref 31); size not given | **[adaptation]** §11, `scipy.optimize.linear_sum_assignment`, off by default |
| Any molecular hyperparameter | Appendix F.6 reports metrics only; no architecture, schedule or path settings for the QM9 run | Nothing is inherited; every value is a declared starting point |

### 4.5 Published reference numbers

Table 3 reports QM9 *de novo* generation over 1,000 molecules: Fisher-Flow **98.6%** stable atoms, **95.3%** valid molecules, **88.2%** stable molecules, against cited baselines at `99.4 / 98.9 / 98.7` (ref 44), `99.4 / 94.4 / 93.2` (ref 67), and FlowMol with uniform prior and endpoint parameterization at `98.9 / 96.9 / 84.2` (ref 29). §4.4 adds verbatim that SimplexFlow, "trained with a Gaussian prior, endpoint parameterisation and cosine time schedule performed substantially better than both flow-based methods, closing the gap with the other baselines", and that "a more extensive exploration of priors, time parameterisations and other hyperparameters would increase FISHER-FLOW's performance".

Three consequences. First, these numbers come from a different architecture, data pipeline and bond/charge treatment, with minibatch OT on, so they are context and **not a target this implementation must reach**. Second, the paper's own molecule experiment used the **endpoint** parameterization, which is why §10 implements that first. Third, the paper itself flags the prior and the time schedule as under-explored, which is why both are named ablations here rather than fixed defaults.

## 5. Notation and the manifold

One *variable* is one real atom (its type, or its formal charge) or one valid unordered atom pair `i < j` (its bond). Every formula below acts independently on the last dimension `[..., K]` of a tensor with a boolean mask `[...]`, exactly as `src/flows/categorical/base.py` requires, so atoms `[B,N,K]` and canonical bond pairs `[B,N,N,K]` share one implementation. Entries outside the mask stay exactly zero and consume no randomness.

| Symbol | Meaning | Project values |
| --- | --- | --- |
| `K` | categories of one variable | atoms 5, charges 3, bonds 5 |
| `d = K - 1` | simplex dimension (the paper's `d`) | 4, 2, 4 |
| `Delta^d` | `{p in R^K : 1'p = 1, p >= 0}` | ambient dimension is `K`, not `d` |
| `int Delta^d` | relative interior, `p > 0` | |
| `S^{K-1}_+` | `{s in R^K : ||s||_2 = 1, s >= 0}` | `S^4_+ ⊂ R^5`, `S^2_+ ⊂ R^3` |
| `k`, `e_k` | clean class of a variable and its one-hot vector | |
| `x_0`, `x_1` | source (prior) and target (data) points, **on the sphere** | |
| `x_t` | interpolant state on `S^{K-1}_+` | |
| `p_t = x_t^2` | the same state on `Delta^d`; what the EGNN consumes | |

The paper writes the simplex as `R^{d+1}`-valued; `d + 1 = K`. Do not let `d` leak into tensor shapes — every tensor keeps `K` columns.

The Fisher-Rao metric (Eq. 5) is `g_FR(p)(u,v) = sum_i u_i v_i / p_i = <u/sqrt(p), v/sqrt(p)>_2` on `T_p int Delta^d = {w : 1'w = 0}`. The `1/p_i` is the instability the paper cites in §2.2 and §3.2: it diverges on the boundary, which is exactly where one-hot data lives.

## 6. Representations, and where the sphere map sits

### 6.1 The sphere map and the factor of two

Eq. 6 is `phi: int Delta^d -> S^d_+, p -> sqrt(p)` elementwise, with `phi^{-1}(s) = s^2`. `2 phi` is the isometry onto the radius-2 orthant, so:

```text
unit-radius storage (implement this):    s = sqrt(p),  ||s||_2 = 1
unit-sphere angle:                       alpha(s,r) = arccos<s,r>  in [0, pi/2]
Fisher-Rao distance (Appendix B):        d_FR(p,q) = 2 arccos<sqrt(p), sqrt(q)> = 2 alpha
Fisher-Rao norm of a tangent vector:     ||v||_p = 2 ||w||_2   with v = 2 sqrt(p) * w
```

Store unit radius, compute `alpha` and ambient `l2` norms, and record the factor explicitly (§4.3).

### 6.2 Closed forms on `S^{K-1}_+` in ambient `R^K` — the route to implement

```text
proj      pi_s(v~)    = v~ - <s, v~> s                                  (extrinsic tangent projection)
angle     alpha       = atan2( ||perp||_2 , <s,r> ),  perp = r - <s,r> s  (NOT arccos, see 7.3)
log       log_s(r)    = (alpha / ||perp||) * perp,  -> 0 as ||perp|| -> 0
exp       exp_s(w)    = cos(||w||) s + (sin(||w||)/||w||) w
dist      d_S(s,r)    = alpha ;   d_FR = 2 alpha
geodesic  x_t         = ( sin((1-t) alpha) s + sin(t alpha) r ) / sin(alpha)
velocity  x_t_dot     = alpha ( -cos((1-t) alpha) s + cos(t alpha) r ) / sin(alpha)
```

`||x_t_dot|| = alpha` for every `t`. The last line is the exact `x_t_dot` that Algorithm 1 line 7 asks for ("calculated either explicitly or with a numerical approximation"). It carries **no** `1/(1-t)` and is finite and correct at `t = 1`. §7.3 shows what that buys.

### 6.3 Appendix B's simplex-side forms, and their exact relation

In Fisher-Rao units, with `v_p := v/sqrt(p)` and `v_hat = v_p/||v_p||` elementwise:

```text
Eq. 11  exp_p(v) = 0.5 (p + v_hat^2) + 0.5 (p - v_hat^2) cos||v_p|| + sqrt(p) * v_hat * sin||v_p||
Eq. 12  log_p(q) = [ d_FR(p,q) / sqrt(1 - c^2) ] * ( sqrt(p*q) - c * p ),   c = <sqrt(p), sqrt(q)>
Eq. 13  d_FR(p,q) = 2 arccos<sqrt(p), sqrt(q)>
Eq. 14  <u,v>_p   = <u/sqrt(p), v/sqrt(p)>
```

The greek letters and sub/superscripts did not survive text extraction from the PDF, so these forms were reconstructed by pulling the unit-sphere great circle back through `phi` and then **verified numerically against the sphere route**: `max |log_p(q) - 2 sqrt(p) * log_{sqrt(p)}(sqrt(q))| = 4.4e-16` (`K=5`) and `1.6e-15` (`K=3`); `max | ||log_p(q)||_FR - d_FR | = 8.9e-16`; `max |exp_p(log_p q) - q| = 4.4e-16`; tangency `max |sum_i log_p(q)_i| = 9.2e-16`.

**Do not implement the simplex-side forms as the working route.** Eq. 11 divides by `sqrt(p)` and Eq. 12 by `sqrt(1 - c^2)`. Measured on the paper's own default prior (§9): `P(min_i p_i < 1e-6) = 0.0073` for `K = 5`, and the worst `1/sqrt(1-c^2)` over 200,000 draws reached `5.1e+01` (`K=5`) and `1.4e+03` (`K=3`). Keep them in the module as a **verification-only** pair, exercised by the one test that cross-checks the sphere route, because Appendix B is the only published statement of this geometry.

### 6.4 Where the state lives

| Object | Representation | Where |
| --- | --- | --- |
| Interpolant / integrator state | `S^{K-1}_+` (unit radius), `[..., K]` | path class, training and sampler |
| EGNN input `ModelState.atom_features` etc. | `Delta^d`, i.e. `p = x_t^2` | one `phi^{-1}` (an elementwise square) at the model boundary |
| EGNN output `*_logits` | `R^K` -> `softmax` -> `Delta^d` -> `phi` -> `S^{K-1}_+` | endpoint parameterization, §10.2 |
| Decoded class | integer | `argmax_decode` |

`phi^{-1}` is a square, so the simplex state fed to the network is automatically non-negative and sums to 1 to machine precision, and `base.project_to_simplex` is never needed on the model-input path. `atom_feature_dim == atom_classes == 5` and `charge_feature_dim == charge_classes == 3` continue to hold, because `p` has `K` components.

**[adaptation]:** the paper never says which representation the network consumes. Feeding `p` rather than `s` is forced here by `EGNNConfig.atom_feature_dim == atom_classes` and by keeping the model interface identical to the Gumbel baseline, so that a path-vs-path comparison changes one thing. Record `network_input: "simplex"`; `"sphere"` is an untested ablation and a different input scale (`E[max_i s_i] ~= 0.745` against `E[max_i p_i] = 0.555` at `K = 5`).

## 7. The path

### 7.1 Definition

```text
x_0 ~ p_0 (prior, section 9)            on S^{K-1}_+
x_1 = phi(e_k) = e_k                    one-hot vertex target, no smoothing (section 8)
t   ~ U(0,1)                            one t per molecule, shared with coordinates
x_t = exp_{x_0}( t log_{x_0}(x_1) )     = ( sin((1-t)a) x_0 + sin(t a) x_1 ) / sin(a)
u_t = x_t_dot                           (Algorithm 1 line 7)
    = log_{x_t}(x_1) / (1 - t)          (Eq. 7, algebraically equal)
```

The two forms of `u_t` are equal in exact arithmetic and **not** equal in floating point (§7.3).

### 7.2 Degenerate cases, enumerated

| Case | Does it occur? | Handling | Cost |
| --- | --- | --- | --- |
| Antipodal, `alpha > pi/2` | **Never.** Both points are non-negative, so `<s,r> >= 0` and `alpha in [0, pi/2]` by construction. Measured over 300,000 prior-to-target pairs: `max alpha = 1.5550 < pi/2 = 1.5708`, `P(alpha > pi/2) = 0` | no branch; assert `<s,r> >= -tol` | zero |
| `x_0 = x_1`, `sin(alpha) -> 0` | Yes, rarely. Measured `min alpha = 0.0185` (`K=5`), `0.0011` (`K=3`) over 300,000 pairs | `log`: `where(||perp|| < 1e-12, 0, (alpha/||perp||) perp)`; `exp`: `where(||w|| < 1e-12, 1, sin||w||/||w||)`; `sin(alpha).clamp_min(1e-30)` only *after* the `where` | one `where` per call |
| `arccos` argument outside `[-1,1]` | Yes, by rounding | use `atan2(||perp||, <s,r>)`, which needs no clamp and is well conditioned as `alpha -> 0` | none |
| `1/(1-t)` blow-up at `t -> 1` | Yes, catastrophic | use the explicit `x_t_dot`; where the `log/(1-t)` form is used, cap `t` at `1 - delta` | §7.3 |
| Boundary entry `p_i = 0` | Yes: `x_1` is a vertex when `eps = 0`, and the float32 prior sampler yields `s_i == 0` with measured probability `5.0e-7` per variable (`K=5`) | admissible on the sphere; `exp`, `log` and `atan2` are finite there. Only the Appendix-B route breaks | zero |
| Masked / padded entries | always | zero the state, velocity and loss; draw no randomness; mirror bonds from the upper triangle | zero |

The orthant is also **geodesically convex**: for `s, r >= 0` on the unit sphere with `alpha <= pi/2`, the interpolant's coefficients `sin((1-t)alpha)` and `sin(t alpha)` are non-negative, so `x_t` never leaves `S^{K-1}_+`. Measured `min_i x_{t,i}` over 101 grid points by 5,000 random orthant pairs: `5.19e-05` (`K=5`), `1.08e-05` (`K=3`); on a vertex-to-vertex arc the minimum is exactly `0.0` and never negative. **No re-projection of the interpolant is required** — the contrast with `SIMPLEXPROJ` on the Gumbel path.

### 7.3 The two numerical traps, measured

**Trap 1 — clamping `<x_t, x_1>` and then reusing the clamped value in the projection.** If `log_s(r)` is written `ratio * (r - clamp(c) * s)`, the clamp error leaks into the tangential component and is amplified by `1/(1-t)`. Measured `max |<x_t, log_{x_t}(x_1)/(1-t)>|` over `t` up to `1 - 1e-7`, float64:

| log-map variant | `K=5` | `K=3` |
| --- | --- | --- |
| A: `arccos(clamp(c))`, projection uses the **clamped** `c` | `1.000e+00` | `1.000e+00` |
| B: `arccos(clamp(c))`, projection uses the **raw** `c` | `8.49e-09` | `8.71e-09` |
| C: `atan2(||perp||, c)`, no clamp | `8.49e-09` | `8.71e-09` |

Variant A loses tangency completely — the error is `eps_clamp/(1-t) = 1e-7/1e-7 = 1`, not a small number. **Rule: clamp only the argument of a transcendental, never the vector you project with.**

**Trap 2 — `log/(1-t)` is a `0/0` in floating point.** `||log_{x_t}(x_1)|| = (1-t) alpha` exactly, so the quotient is mathematically constant (`||u_t|| = alpha` for all `t`) while numerically the numerator loses all significant digits. Measured max absolute error of `log_{x_t}(x_1)/(1-t)` against the exact `x_t_dot`, `K=5`, pairs with `E||u|| = 0.75`:

| `1 - t` | float32 max abs | float32 mean rel | float64 max abs | float64 mean rel |
| --- | --- | --- | --- | --- |
| `1e-1` | `4.5e-06` | `8.9e-07` | `8.2e-15` | `1.7e-15` |
| `1e-2` | `5.0e-05` | `8.3e-06` | `8.7e-14` | `1.6e-14` |
| `1e-3` | `5.5e-04` | `8.3e-05` | `8.1e-13` | `1.6e-13` |
| `1e-4` | `4.3e-03` | `8.8e-04` | `1.1e-11` | `1.6e-12` |
| `1e-5` | `4.5e-02` | `9.0e-03` | `9.0e-11` | `1.7e-11` |
| `1e-6` | `4.3e-01` | `9.6e-02` | `8.9e-10` | `1.6e-10` |

The float32 error grows as `~ 4.3e-7/(1-t)`. The explicit `x_t_dot` has no such term: measured `max | ||x_t_dot|| - alpha |` over a grid **including `t = 0` and `t = 1`** is `1.57e-06` (f32, `K=5`), `5.31e-06` (f32, `K=3`), `2.8e-15` / `7.3e-15` (f64); endpoint errors `|x_{t=0} - x_0| = |x_{t=1} - x_1| = 5.96e-08` (f32) / `1.11e-16` (f64); tangency `max |<x_t, x_t_dot>| = 3.0e-07` (f32) / `6.0e-16` (f64).

An independent measurement of the same effect, taken with a chord-based angle `alpha = 2 asin(||x_0 - x_1||/2)`, put the relative error of the naive form at `8.2` in float32 **and `7.4` in float64** at `t = 0.999`: this is `arccos`/`0-0` conditioning, not precision, and float64 does not rescue it.

**Decision:** the training target is the explicit `x_t_dot`, which is Algorithm 1 line 7 read literally. Eq. 7's `log/(1-t)` is also implemented, used only for the inference field (§12) where the state is not on a training geodesic, and there the time grid stops at `t = (N-1)/N = 0.99`, where the measured float32 relative error is `8.3e-06` to `8.3e-05`. Mark **[adaptation]**: the paper prints both forms and calls them the same object.

### 7.4 Extrinsic parameterization

`v_theta(t, x_t) = pi_{x_t}(v~_theta) = v~_theta - <x_t, v~_theta> x_t` with `v~_theta in R^K` unconstrained (§3.2, Nash-embedding argument). `pi_{x_t}` is a surjection onto `T_{x_t} S^{K-1}` and `u_t` lies in that space, so the parameterization is **exactly expressive** and introduces no approximation error. Measured `max |<x, pi_x(v~)>| = 1.27e-15` (f64) / `7.75e-07` (f32) over 4,096 random pairs. What it does *not* do is respect the orthant: see §12.4.

## 8. Smoothing the target — not implemented; a possible remedy only

**Decided 2026-12-01 (user): the implementation does not smooth the target.** The paper names smoothing only in passing (§3.1, "any smoothing function") and fixes neither a function nor a strength. Its Algorithm 1 uses the unsmoothed vertex, and the released QM9 code uses none (`fisher-flow-upstream-code`: no label smoothing). The `eps = 1e-3` that earlier drafts of this plan used came from neither source. `FisherPathConfig` therefore has **no smoothing field**, and every target, test and oracle in this plan is the one-hot case.

The subsections below stay as a record of what smoothing would cost and buy. Read them as a **candidate remedy, to be introduced only by a new recorded decision, and only if one of these problems is observed in a run:**
- **Unbounded logits that the sampling-time clamp cannot contain.** The exact-zero floor leaves the cross-entropy optimum at infinite logits (§14.3, R14). Smoothing gives the optimum a finite value. The sampling-time clamp cannot help if training itself overflows or the logits drift.
- **Ill-conditioned log map near a vertex.** Only if the `mixture_logs` inference field or another `log/(1-t)` form is used close to `t = 1` (§7.3).

If it is ever introduced, it enters as a named, separately labelled change against the unsmoothed run, applied to **Fisher only**, since Gumbel has no analogue. It is therefore a two-variable change (path and target), and it needs the toy and oracle work flagged in R22.

### 8.1 The tension of §4.2, resolved

- **The sphere route does not need smoothing.** `e_k` has `||e_k|| = 1` and `e_k >= 0`, so it *is* a point of `S^{K-1}_+`, and `atan2`, `log`, `exp` and the geodesic are finite there. With geodesic convexity (§7.2) the whole interpolant stays in the orthant.
- **Smoothing is required exactly where a `1/p_i` or `1/sqrt(p_i)` appears**: the Fisher-Rao metric of Eq. 5, Appendix B's `exp_p`, any log-probability feature, any `||.||^2_{g_FR}` evaluated on the simplex side. None of these is on the sphere route.
- **Smoothing buys conditioning, not correctness, near `t = 1`.** With `eps > 0` the target sits at a positive angle from the vertex, so `log_{x_t}(x_1)` never has to resolve a direction toward a measure-zero corner.

**Not adopted.** The candidate form, if the remedy were ever used, is `xi_eps(e_k) = (1 - eps) e_k + (eps/K) 1`, which is ref 70's label smoothing, the only `xi` the paper names. The implementation uses `eps = 0`, which is the literal Algorithm 1.

### 8.2 The distance scale that `eps` sets

| `K` | `eps` | `p_k` | `p_{j != k}` | `<sqrt(p), 1/sqrt(K)>` | `d_FR(xi_eps(e_k), 1/K)` | `d_FR(xi_eps(e_k), e_k)` |
| --- | --- | --- | --- | --- | --- | --- |
| 5 | 0 | 1.000000 | 0 | 0.447214 | **2.214297** | 0 |
| 5 | 1e-4 | 0.999920 | 2.0e-05 | 0.455196 | 2.196409 | 0.017889 |
| 5 | **1e-3** | 0.999200 | 2.0e-04 | 0.472333 | **2.157721** | **0.056576** |
| 5 | 1e-2 | 0.992000 | 2.0e-03 | 0.525421 | 2.035173 | 0.179125 |
| 5 | 0.1 | 0.920000 | 2.0e-02 | 0.681934 | 1.640784 | 0.573513 |
| 3 | 0 | 1.000000 | 0 | 0.577350 | **1.910633** | 0 |
| 3 | 1e-4 | 0.999933 | 3.3e-05 | 0.583998 | 1.894303 | 0.016330 |
| 3 | **1e-3** | 0.999333 | 3.3e-04 | 0.598240 | **1.858988** | **0.051646** |
| 3 | 1e-2 | 0.993333 | 3.3e-03 | 0.642089 | 1.747152 | 0.163481 |
| 3 | 0.1 | 0.933333 | 3.3e-02 | 0.768592 | 1.388318 | 0.522315 |

Reference scale: two distinct vertices are orthogonal, so `d_FR(e_i, e_j) = pi = 3.141593` is the diameter of `S^{K-1}_+` in Fisher-Rao units and `alpha <= pi/2 = 1.570796` always. At `eps = 1e-3` the target moves `0.0566/2.214 = 2.6%` of the centre-to-vertex distance (`K=5`) — negligible for the path, sufficient to keep `p_i >= 2e-4`.

*If the remedy is ever used,* record `smoothing: {"kind": "label_smoothing", "eps": ...}`, the resulting `min_i p_{1,i}`, `d_FR(xi_eps(e_k), e_k)`, and the fraction of decoded classes that change when `eps` varies, which must be exactly zero since `argmax xi_eps(e_k) = k`. The implementation records `smoothing: null`.

## 9. Source distribution

### 9.1 "Uniform on `S^d_+`" is `Dirichlet(1/2, ..., 1/2)` — verified two ways

§3.2 defines the uninformative prior as the uniform density with respect to the manifold volume measure, `p_1(x) = sqrt(det G(x)) / integral`, and §3.5 writes it `U(S^d_+)`.

- **Simplex side.** In coordinates `(p_1,...,p_d)` with `p_0 = 1 - sum`, `G_ij = delta_ij/p_i + 1/p_0` and `det G = 1/(p_0 p_1 ... p_d)`, so `sqrt(det G) = prod_i p_i^{-1/2}` — the **Jeffreys prior**, i.e. `Dirichlet(1/2,...,1/2)`. Measured `sqrt(det G) / prod_i p_i^{-1/2} = 1.000000000000` at four random points for `K = 5` and `K = 3`.
- **Sphere side.** `s` uniform on `S^{K-1}_+` iff `s_i = |g_i|/||g||` with `g ~ N(0, I_K)`; then `p_i = s_i^2 = g_i^2/sum_j g_j^2` and `g_i^2 ~ Gamma(1/2, 2)`, so `p ~ Dirichlet(1/2,...,1/2)` exactly.

Measured (`n = 400,000`, float64), `p = s^2` against direct `Dirichlet(1/2)` draws:

| `K` | `mean p_i` (target) | `var p_i` (theory) | `E[p_0^3]` (theory) | max quantile diff | max CDF diff |
| --- | --- | --- | --- | --- | --- |
| 5 | 0.200000 (0.200000) | **0.045759** (0.045714) | 0.047557 (0.047619) | `6.7e-04` | `7.5e-04` |
| 3 | 0.333333 (0.333333) | **0.088984** (0.088889) | 0.143252 (0.142857) | `5.9e-04` | `5.5e-04` |

All differences are at the Monte-Carlo level. A consequence worth recording: the Jeffreys prior puts mass near the simplex boundary — `E[min_i p_i] = 1.67e-02`, `P(min_i p_i < 1e-3) = 0.2178`, `P(min_i p_i < 1e-6) = 0.0077`, `E[max_i p_i] = 0.5547` for `K = 5`; `6.44e-02 / 0.0928 / 0.0031 / 0.7014` for `K = 3`. That is a further reason for sphere-side storage (§6.3).

### 9.2 Exact sampling with a deterministic draw count

`base.sample_gumbel` consumes exactly `mask.sum() * K` uniforms in row-major order of the masked entries. Mirror that contract:

```text
count = int(mask.sum())
U = rand((count, K)).clamp(0.0, 1 - 2**-24)      # exactly count*K uniforms, one call
h = erfinv(U) * sqrt(2)                           # |N(0,1)| by the inverse half-normal CDF
s = h / ||h||                                     # uniform on S^{K-1}_+
state = zeros((*mask.shape, K)); state[mask] = s  # zeros outside the mask
```

Use `erfinv` on uniforms rather than `randn`: `randn` consumes the CPU normal stream in cached pairs, while this route makes the draw count per masked variable exactly `K` uniforms, identical to the Gumbel path's accounting, so padded width and lower-triangle bond slots cannot shift the stream. Measured `mean p_i = 0.200000`, `var = 0.045698` (`K=5`, theory `0.045714`), `max |sum_i p_i - 1| = 6.7e-16` (f64), bitwise reproducible from a seeded `torch.Generator`. In float32, `max | ||s|| - 1 | = 1.79e-07` and `P(s_i == 0) = 5.0e-07` (`K=5`) — exact zeros are admissible on the sphere, which is the point of §6.4.

Note also that `torch.distributions.Dirichlet.sample()` **does not accept a `generator`** in torch 2.3.1, so it cannot obey the house RNG convention at all, and its rejection sampling would not consume a fixed number of draws.

### 9.3 The alternatives, measured on one scale

| Source | On the simplex | `E[max p]` K=5 | `E[min p]` K=5 | `E[d_FR(., 1/K)]` K=5 | same, K=3 |
| --- | --- | --- | --- | --- | --- |
| **`U(S^d_+)` (default)** | `Dirichlet(1/2,...,1/2)` | **0.5551** | 0.0167 | **1.1172** +- 0.2992 | 0.9791 +- 0.3819 |
| Uniform on the simplex | `Dirichlet(1,...,1)` | 0.4568 | 0.0401 | 0.8251 +- 0.2547 | 0.7209 +- 0.3229 |
| The Gumbel baseline's start (`beta=2, tau_max=10`) | `softmax(g/(beta tau_max))` | 0.2166 | 0.1875 | 0.0526 +- 0.0243 | 0.0448 +- 0.0278 |
| Vertex-smoothed start `xi_eps(e_j)`, `j ~ U` | — | `1 - eps + eps/K` | `eps/K` | `2.1577` at `eps = 1e-3` | 1.8590 |

**Default `U(S^d_+)` = `Dirichlet(1/2)`**: it is the paper's §3.5 default, it is the manifold-uniform measure the Fisher-Rao geometry singles out, and it is exactly samplable. Keep `Dirichlet(1,...,1)` as a one-line ablation. Do **not** reuse the Gumbel start — at `d_FR = 0.053` against `1.117` it is 20 times closer to the barycentre and is effectively a point mass for this path. Contribution A2 ("`p_1` can be any source distribution since we operate on the interpolant-level") licenses any of these.

Prior draws are independent across atom type, charge and every upper-triangle bond pair, and independent of the coordinate noise. That is the §3.5 product-manifold statement: the metric factorizes, so the flows on each factor are independent.

## 10. Training: two parameterizations

### 10.1 (a) Velocity regression — the paper's Eq. 7 / Algorithm 1

```text
L_vel = E_{t, pi(x_0,x_1)} || pi_{x_t}( v~_theta(t, X_t) ) - x_t_dot ||^2        (ambient l2, unit sphere)
```

Needs from the model interface: a **new head per categorical field** emitting `K` unconstrained reals (`atom_velocity [B,N,5]`, `charge_velocity [B,N,3]`, `bond_velocity [B,N,N,5]`), new fields on `ModelPrediction`, a new term in `LossReport`, and a sampler that consumes a vector field instead of a denoiser. The bond head's existing `0.5 (logits + logits^T)` symmetrization carries over unchanged to a velocity output. Loss reduction follows the existing policy: per molecule over valid entries first, then over molecules.

### 10.2 (b) Endpoint prediction — Appendix F.6 Eq. 28, and what this codebase already has

F.6 states, verbatim, "the following inference scheme is used, when training a model `x_hat_1` on endpoint prediction":

```text
x_{t+D} = exp_{x_t}( D * (kappa'(t) / (1 - kappa(t))) * log_{x_t}(x_hat_1) ),    D = 1/N      (Eq. 28)
```

(the schedule symbol did not survive extraction; `kappa(t) = t` gives `D/(1-t)`). The codebase's `CategoricalPredictionHead` and `BondPredictionHead` already emit clean-class logits, so

```text
p_hat  = softmax(logits)        in int Delta^d      (never an exact vertex)
x_hat_1 = phi(p_hat) = sqrt(p_hat)
```

requires **no model-interface change at all**.

**Loss choice — [adaptation], and it matters.** Two options:

1. **Cross-entropy of the logits against the clean integer label.** Already implemented (`src/training/losses.py`) and shared with the Gumbel baseline. It is a proper scoring rule, so its minimizer is the exact posterior `P(k | X_t, t)` — the right object, because the marginal field of the conditional field is `(1-t)^{-1} sum_k P(k|X_t) log_{x_t}(phi(xi_eps(e_k)))`, linear in that posterior.
2. **A geodesic or ambient-`l2` loss on the sphere point**, `d_FR(x_hat_1, x_1)^2` or `||x_hat_1 - x_1||^2`. Its minimizer is a Frechet/Euclidean mean on the sphere, *not* the posterior probability vector, so the two options converge to different `x_hat_1`. Neither is wrong; they parameterize different estimators.

**Choose cross-entropy.** It is the estimator Eq. 28's `log_{x_t}(x_hat_1)` is most defensible with, it holds the loss fixed against the Gumbel baseline so the path-vs-path comparison changes exactly one thing, and it needs no new code. Record `endpoint_loss: "cross_entropy"`.

### 10.3 Which first: a pre-committed run order, not a choice made blind

Two criteria disagree, and the disagreement is the single most important decision in this plan.

- **Comparison cleanliness favours (b).** It changes exactly one thing against the Phase 4 baseline and costs no new code.
- **Measured sample quality favours (a), by a wide margin.** On the §22.4 toys at `N = 200`: (a) reaches total variation `0.0054` (single variable, floor `0.0045`) and `0.0120` (correlated, floor `0.0078`); (b) plateaus at `0.0734` and `0.1520`, the latter **worse than the Gumbel baseline's `0.117`**, and the plateau does not move between `N = 25` and `N = 200`. A cosine inference schedule does not rescue it (`0.0735` / `0.1549`).

The bias has a measured mechanism, and it is confined to the first half of the trajectory. (a)'s minimizer is `E[log_{x_t}(x_1) | x_t] / (1-t)`, a Euclidean mean in the linear tangent space; (b) uses `log_{x_t}(sqrt(p_hat)) / (1-t)`, the log map of a *point* built from the posterior. The two agree only when the posterior is a point mass. Measured at the same `x_t`: relative discrepancy `||gap||/||v||` of `0.259` (`K=5`) and `0.430` (`K=3`) at `t = 0.1`, and **exactly `0.0000` at `t = 0.5` and `t = 0.9`** — which is §14.1's threshold showing up again. Part A's `13.21 deg` mean angle between the two fields is the same effect measured a different way.

**Pre-committed order:**

1. **Run 1 is (b)**, with the toy evidence above already on the record, so a poor result is not read as a verdict on the path.
2. **Before run 1 consumes GPU time**, run the inference-field ablation on a single checkpoint (§23.2): it is free, needs no retraining, and tests the toy finding at molecule scale.
3. ~~**Run 2 is (a)** if run 1 plateaus as the toys predict. Report it against both the Gumbel baseline and run 1, and label it as a **two-variable** change (path *and* objective), not a one-variable comparison.~~ *Superseded 2026-12-01, below.*

Do not collapse this into "implement (b) and see": the toys already decided the quality question once, and the plan's value is that the decision rule was written before the run.

**Decision, 2026-12-01 (user): the implementation's training method is the endpoint parameterization (b).**
- The model is trained exactly as the Gumbel baselines are trained: clean-class logits from the existing heads, `categorical_cross_entropy` with the existing reduction. Only the path (§7), the prior (§9) and the sampler update (Eq. 28, §12) differ. Of the two parameterizations, this is the one whose objective is identical to the Gumbel path's.
- Items 1 and 2 above stand. The inference-field ablation (`mixture_logs`, §12.2) needs no retraining, so it stays available as the in-scope remedy if Eq. 28 plateaus.
- (a) is not implemented and is not run 2. `FisherPathConfig` rejects `parameterization="velocity"` until (a) is started by a new, recorded decision. If that happens, item 3's reporting rule applies unchanged: a two-variable change, reported against both the Gumbel baseline and the endpoint run.
- The cost of this choice is on the record: R1 and the §22.4 toys predict a plateau (T2 `0.1520`, worse than Gumbel's `0.117`). The predicted bias sits in `t < 1/2` (§10.3 above), so the per-`t` diagnostics of §23.1 are where to read it.

*Field coverage (added 2026-11-27):* this order is about the parameterization, and it is unchanged. Which fields run 1 covers is a separate decision, §26 item 13.


| | **(b) endpoint — implemented (decided 2026-12-01)** | **(a) velocity — deferred, not implemented** |
| --- | --- | --- |
| Model output used | existing `atom_logits`; `x_hat_1 = sqrt(softmax(logits))` | **new** `[...,K]` ambient tangent vector |
| New model code | **none** | `TangentVectorHead` + an `EGNNConfig` flag + a `ModelPrediction` field |
| New loss code | **none** — `categorical_cross_entropy` used verbatim | masked Riemannian MSE in the tangent space |
| Training-time field evaluation | **never** | at `t ~ U[0,1]`, i.e. arbitrarily close to 1, so it needs §7.3's explicit form **and** a declared `t_max` |
| Comparability to Phase 4 | **the per-field atom CE is the identical scalar**, with the same reduction. ~~*Amended 2026-12-01:* the loss weights and time weighting now differ from the existing Gumbel baselines (§10.4), so a clean pairing needs a matched Gumbel run (§26 item 15)~~ *Settled 2026-12-01, item 15 (c):* the loss weights (`1.0`) and time weighting (none) equal Phase 5's, so all four terms are the identical scalars. They are still not comparable as quality measures (I14) | a different loss in different units; not comparable to Phase 4's CE at all |
| Extra parameters at `h=128`, `K=5` | 0 | ~17 k (0.4% of the 4/128 model) |

**The hazard, stated explicitly:** (a) and (b) are **not trained by the same loss**. (a) minimizes a squared tangent-vector error in units of `rad^2` (or `4 rad^2` in Fisher-Rao units, §4.3); (b) minimizes nats. Their curves, floors and scales are incommensurable. Cross-parameterization comparison must be made **only** on generative metrics at a fixed network, budget, seed set and evaluation code — never on loss values, and never with one parameterization's loss as the other's early-stopping criterion.

### 10.4 Loss weights and time weighting, taken from the released code (decided 2026-12-01)

The paper reports neither setting. The released QM9 configuration sets both: `olsdavis/fisher-flow@8102f85`, `configs/experiment/qm_clean_sfm.yaml`, which is the run the README names. Fisher runs use them **as is**.

*Constraint added 2026-12-01 (user):* the Fisher and Gumbel paths are compared on the categorical variables only, with the same EGNN and the same continuous coordinate flow matching. These settings touch the coordinate term, since `coord = 3.0` and `w(t)` apply to it. They are therefore **shared run settings, not part of the Fisher method**: whatever values are chosen, both arms of a comparison use exactly the same ones. §26 item 15 decides how.

**Settled 2026-12-01 (user), §26 item 15 (c): Fisher runs do *not* use these values.** They use Phase 5's settings: `LossWeights` all `1.0` and `LossTimeWeighting(kind="none")`. The table above stays as the provenance record of upstream's configuration. `--time-weighting flowmol` remains in the code, off by default, and is unused by the comparison. Items 1-4 below apply only if a later, separately decided run turns it on in both arms.

| Setting | Upstream value | Where it lives here |
| --- | --- | --- |
| Loss weights | `x 3.0, a 0.4, c 1.0, e 2.0` | `LossWeights(coord=3.0, atom=0.4, charge=1.0, bond=2.0)`; `--coord-weight 3 --atom-weight 0.4 --charge-weight 1 --bond-weight 2` |
| Time weighting | `time_weighted_loss: true`: each element's loss times its molecule's `clamp(alpha_t/(1-alpha_t), 0.05, 1.5)` (`InterpolantScheduler.loss_weights`, linear schedule `alpha_t = t`), on every term | `LossTimeWeighting(kind="flowmol")`; `--time-weighting flowmol`. Implemented 2026-12-01 in `src/training/losses.py` |

Four consequences to read with these settings:

1. **The coordinate term needs a frame.**
   - Upstream regresses the clean endpoint; this project regresses the velocity. Under `x_t = (1-t) z + t x`, the two errors satisfy `x1_hat - x1 = (1-t)(v_hat - v)` exactly.
   - `coord_frame="endpoint"` (the default) multiplies the per-molecule velocity MSE by `(1-t)^2 w(t)`, which is upstream's coordinate term exactly.
   - `"velocity"` applies `w(t)` to the velocity MSE as it stands.
   - The endpoint frame cuts the late-`t` coordinate weight sharply: `0.015` at `t = 0.9`, against `1.5` in the velocity frame. Late-`t` coordinate precision is this project's documented bottleneck (§3).
   - **Not part of the Fisher method (corrected 2026-12-01).** The frame only reweights the coordinate flow matching loss. The coordinates still use continuous flow matching, with the same velocity target and head, in either frame. It is a shared setting that must be identical in both arms, and it only exists if `flowmol` weighting is used at all (§26 item 15). For reference, the effective coordinate weight in the `endpoint` frame is `(1-t)^2 w(t)`. That equals `t(1-t)` up to `t = 0.6`, peaking at `0.25` at `t = 1/2`, and `1.5 (1-t)^2` above it. This moves the coordinate objective toward mid `t` and away from `[0.9, 1)`, where Phase 5's residual sits (`PHASE5_PLAN.md` §16.2).
2. **Only `total` is weighted.**
   - `LossReport`'s per-term values stay the unweighted per-molecule means, so I13 and I14 read exactly as before.
   - `total` is the time-weighted objective and no longer equals the weighted sum of the reported terms.
   - Checkpoint selection on validation `total` therefore selects on the time-weighted objective, as upstream does.
   - Upstream's own reduction is per element; the project keeps per molecule, then `mean_b w(t_b) L_b`, not renormalized by the weights.
3. **It puts 79% of the loss weight on `t > 1/2`**, where §14.1 shows the Fisher cross-entropy floor is exactly zero. That runs opposite to the biased-`t` ablation of §23.2 item 5 and sharpens R15. The per-`t`-bin diagnostics of §23.1 are the way to read it.
4. **It breaks the one-variable pairing** against the existing Gumbel baselines, which used weights `1.0` and no time weighting (§22.2). See §26 item 15.

The option is path-agnostic, and it is already available on both Gumbel objectives (`JointCoordinateAtomObjective`, `JointMolecularObjective`). It is off by default; when off, the existing objectives, metadata and checkpoints are bitwise unchanged, which a test asserts. When it is on, a checkpoint records `loss_time_weighting`, and a resume that would switch it, in either direction or between frames, is refused by name.

## 11. Riemannian optimal-transport coupling — optional, off by default

### 11.1 What the paper specifies

§3.4 couples `q(x_0), q(x_1)` by the OT plan `pi` minimizing `E_{(x_0,x_1)~pi}[d^2(x_0,x_1)]` under the squared geodesic cost; Proposition 2 gives existence and uniqueness and identifies `p_t := (e_t)_# pi` as the unique Wasserstein geodesic, so "as a consequence of Proposition 2 we use the Wasserstein geodesic as our target conditional probability path". Operationally it is solved on **minibatches** ("Unless stated otherwise, all instantiations of FISHER-FLOW use the optimal transport coupling on minibatches", §4). The simplex and sphere instantiations give the same plan by the isometry. F.1 says the implementation relies on POT.

### 11.2 Procedure and solver

POT is **not installed** and installing packages needs approval. It is not needed: minibatch OT with uniform marginals on `B` source and `B` target samples is a balanced assignment problem whose solution is a permutation, and `scipy.optimize.linear_sum_assignment` (scipy 1.13.1, already a dependency) solves it exactly in `O(B^3)`.

```text
C[i,j] = d_FR( x_0^(i), x_1^(j) )^2  = ( 2 arccos<x_0^(i), x_1^(j)> )^2      # B x B
rows, cols = linear_sum_assignment(C)                                       # exact
x_1 <- x_1[cols]                                                            # resample from the plan
```

Measured (float64, per-variable `K=5`, orthant to orthant): solve times `0.12 / 0.29 / 1.00 / 4.58 / 19.16 ms` at `B = 32 / 64 / 128 / 256 / 512`, for mean-cost reductions of `81.3 / 86.6 / 91.3 / 93.7 / 95.5%`. The cost is negligible beside an EGNN forward/backward.

### 11.3 Per molecule versus per variable — the subtle part, and a measured trap

A molecule is a **product manifold** `(S^{K_a-1}_+)^N x (S^{K_c-1}_+)^N x (S^{K_b-1}_+)^{N(N-1)/2} x R^{3N}`. §3.5 licenses exactly two things: the metric extends to the product by factorization, so the **interpolants are independent per variable**; and the squared geodesic distance on the product is `sum_v d^2_v`. It licenses **nothing** about coupling, because a coupling is a joint law, not a metric.

**Per-variable OT is wrong here, and measurably so.** Solving one `B x B` assignment per variable permutes that variable's targets independently, which with one-hot targets amounts to **relabelling the batch**. Measured fraction of items whose target class changed, prior to `xi_{1e-3}(e_k)` with QM9-like class frequencies:

| `B` | `K` | mean cost identity | mean cost OT | reduction | **fraction of items whose target class changed** |
| --- | --- | --- | --- | --- | --- |
| 64 | 5 | 5.7458 | 2.7645 | 51.9% | **0.781** |
| 256 | 5 | 5.6722 | 3.3487 | 41.0% | **0.625** |
| 64 | 3 | 4.6600 | 4.2877 | 8.0% | 0.062 |
| 256 | 3 | 4.5703 | 4.0725 | 10.9% | 0.102 |

At `B = 64`, 78% of atoms would be given a different element than the molecule they belong to. Per-variable OT destroys the molecule, and the implementation must **refuse** `scope: "variable"` with this measurement in the error message.

**Per-molecule product OT is the only coherent form:** one `B x B` assignment on `C[i,j] = sum_v d_FR(x_0^{(i),v}, x_1^{(j),v})^2`, permuting whole prior molecules against whole data molecules. Measured (atoms only, `N = 9`, `K = 5`, build plus solve, float64): `0.49 / 1.21 / 6.80 / 22.28 ms` at `B = 32 / 64 / 128 / 256` for cost reductions of `26.7 / 33.3 / 36.9 / 37.7%`. An independent measurement with the squared geodesic summed over nodes put molecule-level reductions at `14.5 / 18.9 / 22.4%` for `B = 32 / 128 / 256`; the two differ in the cost normalization, and whichever is implemented must report its own number rather than quoting these.

Three unresolved issues make it **off by default**, and all three are silent in the paper:

1. **Variable atom counts.** Molecules in a QM9 batch have different `N`, so the product manifolds differ and `sum_v d^2` sums over different numbers of terms (bonds scale as `N^2`). The cost matrix mixes dimensions. Options: normalize by the variable count, or restrict the assignment to within-`N` groups. Neither is the paper's.
2. **Coordinates.** The coordinate prior is Gaussian in `R^{3N}`, not on `S^d_+`, and the atom count is itself sampled. A coupling chosen on the categorical factors alone is inconsistent with the coordinate factor and with the count prior. A joint cost needs an explicit, arbitrary weight between `rad^2` and squared length units.
3. **Permutation invariance.** The molecular squared distance is defined only up to atom relabelling; the OT plan as specified ignores that, so it is not an OT cost on molecules modulo permutation.

**[adaptation]:** `ot: {enabled: false, scope: "molecule", solver: "scipy_lsa", cost: "squared_fisher_rao", normalize_by_variable_count: true}`. When enabled, report the mean cost reduction and the fraction of permuted pairs in the manifest. Record in any write-up that **this makes the project's baseline not the paper's headline instantiation**, since all of the paper's headline numbers use minibatch OT.

## 12. Sampling and integration

### 12.1 Grid and schedule

`t_n = n/N`, `n = 0 .. N-1`, `D = 1/N`, `N = 100`, matching `src/flows/sampler.py` and the Gumbel config. `kappa: [0,1] -> [0,1]` with `kappa(0) = 0`, `kappa(1) = 1`.

| `kappa` | `kappa'(t)/(1 - kappa(t))` | Status |
| --- | --- | --- |
| `kappa(t) = t` | `1/(1-t)` | **default**; Eq. 28 as printed |
| `kappa(t) = sin^2(pi t/2)` | `pi tan(pi t/2)` | **[adaptation]**; §4.4's remark names a "cosine time schedule" but gives no formula |

**Measured, for `kappa(t) = t`:** the step coefficient is `D kappa'(t_n)/(1 - kappa(t_n)) = (1/N)/(1 - n/N) = 1/(N-n)`, so with a fixed target the remaining angle after `n` steps is exactly `alpha_0 (N-n)/N` and reaches `0` at `n = N`. The last coefficient is `1/(N-(N-1)) = 1` exactly: **the final step jumps the whole remaining geodesic onto `x_hat_1`.** Verified: max final angle to a fixed target `0.000e+00` for both `K`, with the last three coefficients `0.3333, 0.5000, 1.0000`.

**Measured overshoot for the cosine schedule:** with `kappa = sin^2(pi t/2)` and `N = 100` the last three coefficients are `0.6662, 0.9997, 1.9998`. A coefficient above 1 rotates *past* the target. With a clamp they become `0.6662, 0.9997, 1.0000` and the final angle is `0.000e+00`. **Specify `coefficient_clamp = 1.0` for every schedule.**

### 12.2 The two step rules, and an inference variant that is not equivalent

**Endpoint (default, Eq. 28):**

```text
for n = 0 .. N-1:
    t      <- n/N
    p_hat  <- softmax(head_logits(X_t, t))              # one EGNN call for the joint state
    x_hat_1 <- sqrt(p_hat)                              # phi; interior by construction
    c      <- min(1.0, D * kappa'(t) / (1 - kappa(t)))
    x      <- exp_x( c * log_x(x_hat_1) )
    x      <- renormalize(x)                            # section 12.4
class <- argmax(x^2)                                    # equivalently argmax(x)
```

**Velocity (Eq. 7 parameterization):** `x <- renormalize( exp_x( D * pi_x( v~_theta(X_t, t) ) ) )`.

**Mixture-of-conditional-logs variant — [adaptation], measured to differ.** The marginal field of the conditional field is

```text
v*(x, t) = (1 - t)^{-1} * sum_k P(k | X_t, t) * log_x( phi(xi_eps(e_k)) )        (map, then mix)
```

which the existing cross-entropy head supplies exactly at `O(K)` per variable, whereas Eq. 28 computes `log_x(phi(sum_k P(k|X_t) e_k))` (mix, then map). These are not the same vector. Measured over 20,000 random `(x, p_hat)` with `p_hat ~ Dirichlet(0.7)` and `eps = 1e-3`:

| `K` | mean `||A - B||_inf` | max `||A - B||_inf` | mean angle between them | `E||A||` | `E||B||` |
| --- | --- | --- | --- | --- | --- |
| 5 | 0.1344 | 0.3204 | **13.21 deg** | 0.6090 | 0.7125 |
| 3 | 0.1086 | 0.3339 | **11.78 deg** | 0.6219 | 0.6207 |

Keep Eq. 28 as the declared paper-faithful default and the mixture field as a named inference variant. It needs no retraining — it is an inference-time choice on the same checkpoint, exactly like `init` in the Gumbel doc — so both are reported as a pair from one run.

*Added 2026-12-04:* on the toys `mixture_logs` is closer to the target laws than Eq. 28 (§28.5), and it may achieve better results on molecules, which is not yet measured. Eq. 28 stays the default (§28.6).

### 12.3 Decoder

§3.2 offers both "sampling using the mapped categorical" and "greedily by simply selecting the closest vertex of the probability simplex". Nearest vertex in `d_FR` is `argmax_i <x_1, e_i> = argmax_i x_{1,i} = argmax_i p_{1,i}`, so greedy decoding **is** `base.argmax_decode(p)` with no change. Default `decoder: "argmax"`, matching the Gumbel baseline so the two paths share a decoder; `decoder: "categorical"` is a named ablation reported as a pair from one checkpoint.

### 12.4 Re-projection policy — the sphere analogue of `SIMPLEXPROJ`

Two separate guarantees, which must not be conflated:

- **Unit norm.** `exp` is algebraically norm-preserving, so drift is pure rounding. Measured over 100 `exp` steps of tangent norm `0.03`: `max | ||x|| - 1 | = 2.98e-06` (f32) / `6.66e-15` (f64) with no re-projection, and `1.19e-07` / `2.22e-16` with `x <- |x| / ||x||` each step. **Re-normalize every step**; it is two operations and removes the drift.
- **Non-negativity.** The *interpolant* never leaves the orthant (§7.2), and the *endpoint* step toward an interior or orthant `x_hat_1` stays in it for the same reason. The *extrinsic velocity* step does not. Measured `P(any entry < 0)` after one step from a `Dirichlet(1/2)` state along a random tangent direction of norm `h`:

| `K` | `h = 0.01` | `h = 0.03` | `h = 0.1` | most negative at `h = 0.1` |
| --- | --- | --- | --- | --- |
| 5 | 0.0160 | 0.0474 | 0.1508 | -0.0982 |
| 3 | 0.0097 | 0.0285 | 0.0933 | -0.0997 |

At `N = 100` the typical step norm is `D ||v|| ~= 0.01 * 1.14 = 0.0114` (`E[alpha] = 1.1431` for `K=5`), so expect roughly 1.6-2% of masked variables per step to need clamping under the velocity parameterization. An independent measurement from an unconstrained projected ambient direction of larger magnitude put the exit rate at `11.6%` at `dt = 0.01` and `47.5%` at `dt = 0.05`, so the rate scales strongly with the field magnitude and must be reported per run rather than assumed.

Policy: `x <- |x|` then `x <- x/||x||`, counted as an **activation** when any entry moved by more than `sphere_proj_tolerance = 1e-6`, mirroring `GumbelStep.projection_activations` and `max_projection_shift`. A high activation rate is a step-size or field-magnitude signal, not something to absorb silently.

### 12.5 Invariants to assert on every step

| Invariant | Tolerance f32 / f64 | Note |
| --- | --- | --- |
| `||x||_2 = 1` on masked variables | `1e-6` / `1e-12` | after re-normalization |
| `x >= 0` | `-1e-6` / `-1e-12` | count clamp activations |
| `<x, v> = 0` (tangency of the field) | relative, see below | measured `3.0e-07` / `6.0e-16` for `x_t_dot`, `7.7e-07` / `1.3e-15` for `pi_x(v~)` |
| `<x_0, x_1> >= 0`, i.e. `alpha <= pi/2` | `-1e-7` | structural; a violation means a state left the orthant |
| masked-out entries exactly `0.0` | bitwise | state, velocity, prior draw, loss |
| bond `[i,j] == [j,i]` after mirroring | bitwise | compute on `upper_pair_mask` only, mirror after each step |
| step coefficient `<= 1` | exact | §12.1 overshoot guard |
| random draws consumed `== mask.sum() * K` | exact | §9.2 |

**The tangency check must be relative, and it must depend on `t`.** The Gumbel path asserts `|sum_i u_i| < 1e-6` in float32 as an absolute bound. Two independent measurements show that bound does not transfer. For a field of norm `||u|| ~ O(3 sqrt(K))` the post-projection residual `|<x,u>|` reaches `3.3e-06` to `4.6e-06` in float32. And the residual **grows with `t`**: measured `6.4e-07` at `t = 0.5` but `3.7e-05` at `t = 0.99`, because the tangent direction is normalized as it vanishes. A flat `1e-6` assertion therefore fails at `t = 0.99` on correct code. Assert `|<x, u>| <= tangency_rtol * ||u||` with `tangency_rtol = 1e-5` (float32) and `1e-12` (float64), **and exercise the assertion at `t = 0.99`, not only at `t = 0.5`**; if a `t`-dependent tolerance is used instead, derive it from the measured ladder and record it.

**Every numerical guard constant must come from `torch.finfo(dtype)`, never from a literal.** A `clamp_min(1e-300)` written while developing in float64 underflows to exactly `0.0` in float32, so the guard is absent precisely in the dtype the runs use, `log(0) = -inf` propagates, and `softmax` returns `NaN`. This is not hypothetical: it invalidated one of the prototype toy runs behind §22.3, and the failure presents as a silent collapse rather than an error. One test must run the whole path, prior to decode, in float32 and assert finiteness, and the run must carry a non-finite guard counter that stays at zero.

**Padding is excluded, not merely zeroed.** The all-zero padding vector is not a point of the sphere, and the primitives do **not** fail loudly on it: measured `angle(0, e_k) = 1.5708`, `log_0(e_k)` returns a finite **non-zero** velocity `(pi/2) e_k`, and `exp_0(v)` returns a vector whose norm is not 1. The Gumbel path's zero-padding invariant therefore does **not** hold automatically here. Run the geometry on mask-selected flat tensors (`x[mask] -> [M,K]`), and assert that states **and velocities** are exactly `0` — `== 0`, not `allclose` — on padding, the bond diagonal and the lower triangle, after the prior, after every step and at decoding.

## 13. `FisherPathConfig`

One frozen, validated, serializable config, nested in the model/run configuration and stored in every checkpoint, mirroring `GumbelPathConfig` in shape (`__post_init__` validation, `to_dict()`).

| Field | Default | Source |
| --- | --- | --- |
| `time_convention` | `"data_at_one"` | **[adaptation]**, §4.1 |
| `representation` | `"sphere_unit"` | **[adaptation]**, §6.1; `"sphere_radius2"` only changes units |
| `network_input` | `"simplex"` | **[adaptation]**, §6.4, forced by `atom_feature_dim == atom_classes` |
| ~~`smoothing_eps`~~ | **no field** | Removed 2026-12-01: the target is the one-hot vertex, as in Algorithm 1. §8 holds the remedy, which would add the field by a new recorded decision. The manifest records `smoothing: null` |
| `prior` | `"uniform_orthant"` | §3.5, `p_0 = U(S^d_+)` = `Dirichlet(1/2)` |
| `parameterization` | `"endpoint"` | F.6 Eq. 28. **Decided 2026-12-01 (§10.3).** `__post_init__` rejects `"velocity"` (Eq. 7 / Algorithm 1) until (a) is started by a recorded decision |
| `endpoint_loss` | `"cross_entropy"` | **[adaptation]**, §10.2 |
| `training_target` | `"xdot_explicit"` | Algorithm 1 line 7; `"log_over_one_minus_t"` is Eq. 7. **Inactive under the endpoint method**: no training loss uses it. It is kept for the conditional-field tests (§20.1) and for (a) |
| `schedule` | `"identity"` | Eq. 28 with `kappa(t) = t`; `"cosine"` per §4.4's remark |
| `coefficient_clamp` | `1.0` | **[adaptation]**, §12.1 |
| `inference_field` | `"eq28"` | paper-faithful; `"mixture_logs"` is the §12.2 variant |
| `steps` | `100` | project grid; must equal the sampler's `steps` |
| `decoder` | `"argmax"` | §3.2, nearest vertex |
| `renormalize` | `true`, activity logged | **[adaptation]**, the `SIMPLEXPROJ` analogue |
| `sphere_proj_tolerance` | `1e-6` | **[adaptation]**, §12.4 |
| `tangency_rtol` | `1e-5` (f32) | **[adaptation]**, **measured** §12.5 |
| `angle_eps` / `coincidence_tol` | `1e-7` / `1e-12` | **[adaptation]**, §7.2 |
| `t_max_for_log_field` | `0.999` | **[adaptation]**, §7.3 |
| `off_support_policy` | `"project"` | **[adaptation]**, §14.2; `"allow"` and `"reflect"` are the named alternatives, each with activation counts |
| `logit_clamp` | `15.0` | **[adaptation]**, §14.3; the zero loss floor leaves logits unbounded, and the clamp was measured to cost essentially nothing |
| `t_distribution` | `"uniform"` | the paper's `t ~ U(0,1)`; a distribution biased toward `t < 1/2` is a named retraining ablation (§14.1) |
| `ot` | `{enabled: false, scope: "molecule", solver: "scipy_lsa"}` | **[adaptation]**, §11.3 |
| `path_name` | `"fisher_rao_v1"` | follows the `path_name` convention of [`GUMBEL_INCREASING_SIGNAL_PATH.md`](GUMBEL_INCREASING_SIGNAL_PATH.md) |

One set of values applies to atom, charge and bond fields. Per-field values would be a further departure; introduce them only with a recorded reason and a reported comparison.

## 14. Properties to measure, not assume

The Gumbel path's section of this name records three structural properties so its results are read correctly. Fisher-Flow's are different, and several are the *opposite* of the Gumbel path's — which is why a reviewer's Gumbel intuitions are the main hazard in reading these runs.

### 14.1 The clean class becomes identifiable at exactly `t = 1/2`

With the uniform-orthant prior and an unsmoothed one-hot target, `x_t` lies within `(1-t) pi/2` of `e_k`, so `p_{t,k} >= cos^2((1-t) pi/2)`. Two classes can satisfy that at once only if `2 cos^2((1-t) pi/2) <= 1`, that is `t <= 1/2`. **For `t > 1/2` the clean class is a deterministic function of `x_t`.** Measured at 200,000 draws per cell, `K = 5`:

| `t` | 0.00 | 0.10 | 0.20 | 0.30 | 0.40 | 0.49 | **0.50** | 0.60 | 0.95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `P(argmax x_t = k)` | 0.1998 | 0.2855 | 0.4130 | 0.6174 | 0.8897 | 0.9995 | **1.00000** | 1.00000 | 1.00000 |
| mean feasible classes | 5.000 | 4.016 | 2.972 | 1.977 | 1.238 | 1.001 | **1.000** | 1.000 | 1.000 |
| `min p_{t,k}` measured | 0.0000 | 0.02447 | 0.09549 | 0.20611 | 0.34549 | 0.48430 | 0.50001 | 0.65451 | 0.99384 |
| `cos^2((1-t) pi/2)` | 0.0000 | 0.02447 | 0.09549 | 0.20611 | 0.34549 | 0.48429 | 0.50000 | 0.65451 | 0.99384 |

The bound is tight to five decimals, and `K = 3` behaves the same (`0.3320` at `t = 0`, `1.00000` for `t >= 0.5`). **Contrast the Gumbel path, whose target-win rate is constant in `t`** at `exp(beta)/(exp(beta)+K-1)` = `0.6488` (`K=5`) and `0.7870` (`K=3`). Four consequences, all of which must appear in a run report:

1. **Both loss floors are exactly zero for `t > 1/2`** and positive only below it (§14.4).
2. **Half of a uniform `t` batch is spent on a solved problem.** Per-time-bin losses are mandatory, and a `t` distribution biased toward `t < 1/2` is a named retraining ablation (§23.2).
3. **Smoothing (not implemented, §8; relevant only if used as a remedy) shifts the threshold but creates no permanent floor.** Worst-case `t* = 1/2 + 2r/pi` with `r = arccos(sqrt(1-eps))`: `0.5201` at `eps = 1e-3`, `0.5638` at `1e-2`, `0.6436` at `0.05`, `0.7048` at `0.1`. Measured `P(argmax x_t = k)` reaches `1.00000` at `t = 0.55` for `eps = 0.01` and `t = 0.60` for `eps = 0.1`. So smoothing buys a narrow band of gradient signal, not a Gumbel-style floor.
4. **The bound is a free correctness detector.** A predicted class whose cap excludes the current state, or a state with no feasible class at all, is a defect the path itself defines — and it needs no labels, so it runs on generated samples (§14.2, §23.1).

### 14.2 Trajectories leave the path's support, and that is what the zero-margin endpoints were

Because §14.1's caps are a hard constraint of the path, states outside their union are off-support. Measured over a 20,000-sample velocity-parameterization run with the exact oracle, `11,391` of `2,000,000` (sample, step) evaluations had **no feasible class at all**:

| Steps | infeasible-state rate | near-ties `< 1e-3`, "prior" fallback | near-ties `< 1e-3`, "nearest-class" fallback | TV (both fallbacks) |
| --- | --- | --- | --- | --- |
| 25 | 0.02205 | 0.0185 | **0.0000** | 0.0161 |
| 100 | 0.00570 | 0.0100 | **0.0000** | 0.0064 |
| 200 | 0.00289 | 0.0050 | **0.0000** | 0.0054 |
| 500 | 0.00113 | 0.0020 | **0.0000** | 0.0048 |

By `t` decile at 100 steps the rate is `0.0000` up to `t = 0.3`, `0.0006` in `[0.3,0.4)`, `0.0061` in `[0.4,0.5)`, then `0.0100` in every decile above `0.5` — it begins exactly where the caps separate.

An endpoint-margin anomaly in the same run (mean `0.989952`, median `1.000000`, minimum `7.58e-08`, and `201` of `20,000` samples below `1e-3`, twenty times the Gumbel rate; the worst sample ending at the barycentre `[0.2052, 0.2052, 0.1941, 0.1940, 0.2015]`) is **explained by this and not by the path**: switching the oracle's off-support fallback from "posterior = prior" to "posterior = nearest feasible class" drives near-ties to **exactly zero at every step count while leaving total variation unchanged to four decimals**. Two implementation consequences: the Tier-4 oracle must **declare and count** its off-support fallback, or the toy's total variation silently depends on an unwritten choice; and a trained network is queried at those same off-support states — 0.57% of variable-steps at 100 steps, 2.2% at 25 — **where it has no training signal at all**, so its behaviour there is undefined and must be logged.

### 14.3 The endpoint is exact, which retires the endpoint margin as a health metric

With `kappa(t) = t` the final step coefficient is exactly `1`, so `x_1 = x_hat_1 = phi(softmax(last logits))` **exactly** — measured final angle to a fixed target `0.000e+00`, with the last three coefficients `0.3333, 0.5000, 1.0000`. Where the Gumbel oracle endpoint sits in the interior at `[0.6205, 0.0949, 0.0949, 0.0949, 0.0949]` for `K = 5`, Fisher-Flow's endpoint is as sharp as the final softmax.

That makes the endpoint margin **a re-reading of the network's logit scale rather than a property of the sampler.** Measured on a trained MLP: endpoint `max p` mean `1.0000` and margin minimum `1.0000` — every one of 20,000 samples ends at an exact vertex, because the trained logits reach `max |logit| ~= 65.8` and the softmax saturates. The same path with a *calibrated* oracle gives `max p` mean `0.9948`, margin mean `0.9935`, minimum `0.0000`. The two observations do not conflict: a confident denoiser gives margin 1 by construction, a calibrated one does not, and §14.2's near-ties come from off-support states rather than from the endpoint construction.

**Therefore: the endpoint margin, which is a genuine state property for the Gumbel path (mean `0.421`, median `0.490`, 19 near-ties in 2,000), must not be carried over as a Fisher sampler-health diagnostic.** Keep reporting it, labelled as a logit-scale proxy; its real replacements are the feasibility-violation rate and the off-orthant count (§23.1). Also report the agreement rate between the decoded class and `argmax(last logits)`, which must be `1.000` under `kappa = t`: a deviation means the coefficient clamp or the re-normalization fired.

**Unbounded logits are the same observation from the optimizer's side.** Where the floor is exactly zero the cross-entropy target is *attainable*, so nothing bounds the optimal logits: measured `max |logit|` of `41.4 / 60.4 / 65.8` at 1,000 / 2,000 / 3,000 training steps and still rising. Clamping to `+-15` cost essentially nothing (`0.2186` against `0.2183`), so `logit_clamp` is close to free insurance and is a config field rather than a hack.

### 14.4 The loss floors are time-dependent and reach exactly zero

Measured on the single-variable toy T1 (`K=5`, `pi = [0.50,0.35,0.08,0.05,0.02]`, `H(pi) = 1.1441`) and the correlated toy T2 (`K=3`, 27 outcomes), unsmoothed targets:

| Toy | quantity | `t = 0` | `t = 0.25` | `t = 0.50` | `t >= 0.75` | at uniform `t` |
| --- | --- | --- | --- | --- | --- | --- |
| T1 | cross-entropy floor (nats) | **1.1449** | 0.5375 | **0.0000** | 0.0000 | **0.2677** |
| T1 | velocity-MSE floor (`E||target||^2 = 1.4422`) | 1.0111 | 0.7856 | 0.0000 | 0.0000 | — |
| T1 | explained variance | 0.299 | 0.455 | 1.000 | 1.000 | — |
| T2 | cross-entropy floor | 0.9434 | 0.3735 | 0.0000 | 0.0000 | **0.2002** |
| T2 | velocity-MSE floor (`E||target||^2 = 1.1426`) | 0.8038 | 0.5405 | 0.0000 | 0.0000 | — |

An independent measurement on a `K=3` toy with a different law, estimated on `60^2 / 160^2 / 400^2` posterior bins, agrees: cross-entropy ratio to `H(pi)` of `0.88 / 0.62 / 0.005 / 0.000` at `t = 0.1 / 0.25 / 0.5 / >= 0.75`, with the plug-in estimator biased downward at the finest grid. Units for the velocity floor are unit-sphere `rad^2`; multiply by 4 for Fisher-Rao (§4.3).

Two readings follow, and both invert Gumbel habits. **A flat non-zero loss at `t > 0.6` is a bug signal, not the expected floor** — the opposite of the Gumbel path, whose floor is flat in `t` by construction. And **the floor at uniform `t` is much lower than the Gumbel path's** (`0.2677` against `0.5577` on T1; `0.2002` against `0.2428` on T2), so a Fisher atom cross-entropy of `0.39` would be *poor* where the Gumbel path's `0.3887` is good. §22.2 turns that into invariant I14.

### 14.5 No train/inference field mismatch, but the target is still not a function of `x_t` alone

`pi_{x_t}` is onto `T_{x_t} S^{K-1}` and `x_t_dot` lies in that space, so unlike the Gumbel path's Eq. 13 — which is the derivative of a *different* path than its Eq. 9 — the regression target here is the training path's own velocity. What remains is the ordinary conditional-flow-matching variance: `x_t_dot` depends on `(x_0, x_1)`, not on `x_t` alone, so the regressor converges to `E[x_t_dot | x_t]` and §14.4's floor is that conditional variance. OT coupling is the paper's stated mechanism for shrinking it; with OT off, the floor stands as measured. Report the measured floor beside the achieved loss, and never report a non-zero plateau as a failure without it.

This is also visible in sample space: the velocity parameterization's total variation **falls with step count** (`0.0161 -> 0.0054` on T1, `0.0686 -> 0.0120` on T2 from `N = 25` to `200`), which is the signature of a field that genuinely transports its prior and is limited only by discretization. The Gumbel path's total variation was flat in step count. One practical consequence: **the Gumbel sampler-step sweep's conclusion does not transfer**, so step count must be swept once on molecules as an inference-time ablation rather than assumed flat at 100.

### 14.6 Eq. 28 is not the exact marginal field

`13.21 deg` (`K=5`) and `11.78 deg` (`K=3`) mean angular disagreement from the exact map-then-mix field, with Eq. 28 also systematically longer (`E||A||/E||B|| = 0.855` at `K=5`). §10.3 measures the same gap in the `t` direction and finds it confined to `t < 1/2`. Measure the generated class distributions under both inference fields from the same checkpoint and report them as a pair.

### 14.7 The paper's own QM9 numbers were beaten by a non-Fisher-Flow variant

On a different architecture and with OT on (§4.5). The published `98.6 / 95.3 / 88.2` is a data point for a different model, not a target, and the paper attributes the gap to precisely the two knobs this plan exposes as config fields.

### 14.8 The prior sits close to the boundary

`P(min_i p_i < 1e-3) = 0.2178` at `K = 5`. If anyone later swaps the sphere route for Appendix B's Eq. 11, that is the measurement predicting the failure rate. Note also that the `K = 3` prior sits markedly closer to the vertices (max-entry median `0.6954` against `0.5320` for `K = 5`), so the charge field's behaviour does not follow from the atom field's and must be measured separately at Phase 5.

## 15. Measured reference values and test tolerances

All values were produced locally with `PYTHONPATH=src:src/data:src/data/batching .venv/bin/python` (Python 3.9, torch 2.3.1, scipy 1.13.1, CPU). No training was run. These are the numbers the verification tests assert against; record measured values, not only pass/fail.

| # | Check | `K` | Measured f64 | Measured f32 | Test tolerance |
| --- | --- | --- | --- | --- | --- |
| M1 | `exp_s(log_s(r))` round-trip, `max|dr|` | 5 / 3 | `5.6e-16` / `4.7e-16` | `2.7e-07` / `2.7e-07` | `1e-12` / `1e-5` |
| M2 | `log_s(exp_s(w))` round-trip, `||w|| in (0, pi/2)` | 5 / 3 | `1.4e-15` / `1.0e-13` | `6.6e-07` / `4.5e-06` | `1e-11` / `1e-4` |
| M3 | interpolant endpoint errors at `t=0` and `t=1` | 5, 3 | `1.1e-16` both | `6.0e-08` both | `1e-12` / `1e-6` |
| M4 | tangency `max|<x_t, x_t_dot>|` over `t in [0,1]` incl. endpoints | 5 / 3 | `6.0e-16` / `5.8e-16` | `3.0e-07` / `3.1e-07` | `1e-12` / `1e-6` |
| M4b | tangency of `log/(1-t)` with a **clamped** projection (variant A) | 5, 3 | **`1.00e+00`** | `4.2e+00` | must FAIL — regression guard |
| M4c | tangency of `log/(1-t)`, `atan2` + raw projection (variant C) | 5 / 3 | `8.5e-09` / `8.7e-09` | `4.4e+00` at `1-t = 1e-7` | `1e-8` f64; f32 only for `1-t >= 1e-3` |
| M5 | constant speed `max| ||x_t_dot|| - alpha |` over the full grid | 5 / 3 | `2.8e-15` / `7.3e-15` | `1.6e-06` / `5.3e-06` | `1e-12` / `1e-5` |
| M6 | `log/(1-t)` vs exact `x_t_dot`, max abs at `1-t = 1e-3` | 5 | `8.1e-13` | `5.5e-04` | document, do not assert |
| M6b | same at `1-t = 1e-6` | 5 | `8.9e-10` | **`4.3e-01`** | guards `t_max_for_log_field` |
| M7 | `var p_i` for `p = s^2`, `s ~ U(S^{K-1}_+)`, vs `Dir(1/2)` theory | 5 / 3 | `0.045759` vs `0.045714`; `0.088984` vs `0.088889` | — | `3e-3` at `n >= 2e5` |
| M7 | max CDF difference vs direct `Dirichlet(1/2)` draws, `n = 4e5` | 5 / 3 | `7.5e-04` / `5.5e-04` | — | `5e-3` |
| M7b | `sqrt(det G_FR) / prod_i p_i^{-1/2}` | 5, 3 | `1.000000000000` | — | `1e-10` |
| M8 | *(remedy-only, §8)* `d_FR(xi_{1e-3}(e_k), 1/K)` | 5 / 3 | `2.157721` / `1.858988` | — | `1e-6` |
| M8 | *(remedy-only, §8)* `d_FR(xi_{1e-3}(e_k), e_k)` | 5 / 3 | `0.056576` / `0.051646` | — | `1e-6` |
| M8 | `d_FR(e_i, e_j)`, `i != j` (diameter of `S^{K-1}_+`) | any | `pi = 3.141593` | — | `1e-6` |
| M-B | Appendix-B `log_p(q)` vs `2 sqrt(p) * log_{sqrt p}(sqrt q)` | 5 / 3 | `4.4e-16` / `1.6e-15` | — | `1e-12` |
| M-B | `||log_p(q)||_FR - d_FR(p,q)`; `exp_p(log_p q) - q`; `|sum_i log_p(q)_i|` | 5 / 3 | `8.9e-16`; `4.4e-16`; `9.2e-16` | — | `1e-12` |
| M10 | Eq. 28, `kappa = t`, `N = 100`, fixed target: final angle | 5, 3 | `0.000e+00` | — | `1e-12`; last coefficient `== 1.0` exactly |
| M10 | Eq. 28, `kappa = sin^2(pi t/2)`: last three coefficients | 5, 3 | `0.6662, 0.9997, **1.9998**` | — | assert `max coeff <= 1` **after** clamping |
| M11 | map-then-mix vs mix-then-map field: mean angle | 5 / 3 | **`13.21 deg` / `11.78 deg`** | — | record, do not assert |
| M12 | `min_i x_{t,i}` on orthant geodesics (convexity) | 5 / 3 | `5.2e-05` / `1.1e-05`; `0.0` vertex-to-vertex | — | assert `>= -1e-12` / `>= -1e-6` |
| M16 | `P(min_i p_i < 1e-6)` under `Dirichlet(1/2)` | 5 / 3 | `0.0073` / `0.0030` | — | `+-0.002` at `n = 2e5` |
| M16 | worst `1/sqrt(1-c^2)` in Appendix-B `log_p` over the prior | 5 / 3 | `5.1e+01` / `1.4e+03` | — | record |
| M17 | `linear_sum_assignment` on `B x B`, per variable | 5 | `0.12 / 0.29 / 1.00 / 4.58 / 19.16 ms` at `B = 32/64/128/256/512` | — | timing, `O(B^3)` |
| M19 | CE floor / `H(pi)` on the `K=3` toy at `t = 0.1 / 0.25 / 0.5 / >=0.75` | 3 | `0.88 / 0.62 / 0.005 / 0.000` | — | `+-0.05`; `<= 1e-3` for `t >= 0.75` |
| M19 | velocity floor / `E||u||^2`, same `t` | 3 | `0.79 / 0.80 / 0.014 / 0.000` | — | `+-0.05`; `<= 5e-3` for `t >= 0.75` |
| M20 | `max|<x, pi_x(v~)>|` | 5 | `1.3e-15` | `7.7e-07` | `1e-12` / `1e-6` |
| M20 | `||x||-1` drift over 100 `exp` steps, no reproj / with reproj | 5 | `6.7e-15` / `2.2e-16` | `3.0e-06` / `1.2e-07` | `1e-6` f32 with reproj |
| M21 | `P(any entry < 0)` after one velocity step at `h = 0.01` | 5 / 3 | `0.0160` / `0.0097` | — | expected clamp rate, record |
| M22 | `E[alpha]`, `E[d_FR]`, `max alpha` for prior to `xi_{1e-3}(e_k)` (measured with the smoothed target; the vertex target is the implemented one and must be re-measured, since the angle is slightly larger) | 5 | `1.1431`, `2.2863`, `1.5550 (< pi/2)` | — | `max alpha <= pi/2 + 1e-7` |
| M22 | same | 3 | `0.9770`, `1.9540`, `1.5524` | — | same |
| M23 | per-variable OT: fraction of target classes changed | 5 | **`0.781`** at `B=64`, `0.625` at `B=256` | — | regression guard: `"variable"` scope must be refused |
| M24 | per-molecule product OT (`N=9`): cost reduction | 5 | `26.7 / 33.3 / 36.9 / 37.7%` at `B = 32/64/128/256` | — | record |
| M26 | prior via `erfinv(U) sqrt(2)`: `var p_i`; reproducibility | 5 / 3 | `0.045698` / `0.088846`; bitwise identical from one seed | — | `3e-3`; bitwise |
| M26 | `max |sum_i p_i - 1|` | 5 / 3 | `6.7e-16` / `5.6e-16` | — | `1e-12` / `1e-6` |
| M27 | prior in float32: `max| ||s||-1 |`; `P(s_i == 0)` | 5 / 3 | — | `1.8e-07`; `5.0e-07` / `8.3e-07` | `1e-6`; record |
| M28 | tangency residual magnitude for `||u|| ~ 3 sqrt(K)` | 5 | — | `3.3e-06` to `4.6e-06` | motivates the **relative** tolerance of §12.5 |
| M29 | tangency residual by `t` after projection, float32 | 5 | — | `6.4e-07` at `t=0.5`; **`3.7e-05` at `t=0.99`** | a flat `1e-6` assertion fails at `t=0.99`; §12.5 |
| M30 | identifiability: `P(argmax x_t = k)` and mean feasible classes | 5 | `0.1998`/`5.000` at `t=0`; **`1.00000`/`1.000` for `t >= 0.5`** | — | the `cos^2((1-t)pi/2)` bound is tight to 5 decimals; §14.1 |
| M31 | *(remedy-only, §8)* smoothed threshold `t* = 1/2 + 2 arccos(sqrt(1-eps))/pi` | 5 | `0.5201` / `0.5638` / `0.6436` / `0.7048` at `eps = 1e-3 / 1e-2 / 0.05 / 0.1` | — | `1e-4`; §14.1 |
| M32 | cross-entropy floor on toy T1 at `t = 0 / 0.25 / >= 0.5` | 5 | `1.1449` / `0.5375` / **`0.0000`**; `H(pi) = 1.1441` | — | `+-0.01`; `<= 1e-3` above `1/2`; §14.4 |
| M33 | velocity-MSE floor on T1, same `t` (`E||target||^2 = 1.4422`) | 5 | `1.0111` / `0.7856` / **`0.0000`** | — | `+-0.01`; §14.4 |
| M34 | cross-entropy floor at uniform `t`, Fisher vs Gumbel | 5 / 3 | **`0.2677`** vs `0.5577` (T1); `0.2002` vs `0.2428` (T2) | — | the basis of invariant I14; §22.2 |
| M35 | oracle posterior consistency, `max |E[p(k|x_t)] - pi_k|`, 100k draws | 5 / 3 | `0.0026` / `0.0018` | — | `<= 0.005`; §22.4 |
| M36 | Monte-Carlo total-variation floor at `n = 20,000` | 5 / 3 | **`0.0045`** (5 outcomes) / **`0.0078`** (27 outcomes) | — | no TV below these is readable; §22.4 |
| M37 | infeasible-state rate, oracle velocity run | 5 | `0.02205` / `0.00570` / `0.00289` / `0.00113` at `N = 25/100/200/500` | — | record per `t` decile; §14.2 |
| M38 | off-orthant events at 100 steps, three denoisers | 5 | `0` oracle / `215` velocity MLP / `8,055` endpoint MLP | — | denoiser-dependent; must be counted, not asserted; §23.1 |
| M39 | `max |logit|` during toy training at 1k / 2k / 3k steps | 5 | `41.4` / `60.4` / `65.8`, still rising; clamping to `+-15` costs `0.2186` vs `0.2183` | — | motivates `logit_clamp`; §14.3 |
| M40 | `min angle(x_0, x_1)` over 2e6 prior-to-vertex draws | 5 / 3 | `1.906e-02` / `1.245e-03`, `P(angle < 1e-4) = 0`, zero non-finite rows | same | rules the interpolant out as a NaN source; §22.4 |
| M41 | minibatch OT, squared geodesic cost, independent vs Hungarian | 5 | `1.4962 -> 0.8687` (41.9%) at `B=64`; `1.4550 -> 0.8424` (42.1%) at `B=256`; `1.4489 -> 0.8298` (42.7%) at `B=1024` | — | nearly batch-size independent; §23.2 |
| M42 | prior dispersion, per-draw mean `|p - 1/K|_inf` | 5 / 3 | `0.3580` / `0.3852`, against the Gumbel start's `0.0222` | — | why there is no Fisher `init` knob; §22.2 |

**Three load-bearing negative results**, each of which would otherwise fail silently, and each with a one-line fix already specified:

- **M4b** — clamping the inner product and reusing it in the projection destroys tangency completely (`1.000`, not a small number). Fix: §7.3 Trap 1.
- **M10** — a non-identity `kappa` overshoots the target on the last step (`1.9998`). Fix: `coefficient_clamp = 1.0`.
- **M23** — per-variable OT relabels 78% of the batch. Fix: refuse `scope: "variable"`.

## 16. Inventory: what exists, what is new

### 16.1 Already in place (verified by reading the code)

| Capability | Location | Note for Fisher-Flow |
| --- | --- | --- |
| Mask/shape contract on `[..., K]` | `base.py:24-33` `validate_categorical`, `:36-50` `validate_labels`, `:53-62` `batch_time` | Geometry-agnostic; reusable unchanged for sphere-side tensors |
| Bond symmetry primitives | `base.py:69-75` `upper_pair_mask`, `:78-93` `mirror_upper_triangle` | Reusable unchanged; one-draw-per-unordered-pair comes for free |
| Draw-count discipline | `base.py:100-127` `sample_gumbel` consumes `mask.sum() * K` uniforms and scatters via `gumbel[mask] = draws` | The exact template the Fisher prior must copy (§9.2) |
| Simplex diagnostics | `base.py:154-160` `simplex_violation`, `:163-167` `endpoint_margin`, `:170-178` `argmax_decode` | All three apply to `p = s^2` with no change |
| Frozen validated config with `to_dict()` | `gumbel_flow.py:95-163` | The shape to copy for `FisherPathConfig` |
| Dataclass result objects | `gumbel_flow.py:166-190`; `sampler.py:271-304` `GeneratedBatch` | The shape to copy / extend |
| Dual-import layout | `gumbel_flow.py:55-80`, `joint_path.py:30-37`, `sampler.py:26-37` | Must be reproduced in the new module |
| Endpoint loss and reduction | `losses.py:197-250` `per_molecule_cross_entropy` / `categorical_cross_entropy` | **Used verbatim** by parameterization (b); zero new loss code |
| Objective interface and generic stream plumbing | `objectives.py:160-173`; `trainer.py:228-233` `_stream_generators`, `:265-303` RNG capture/restore | A new objective needs no trainer-loop change, only seeds |
| Checkpoint metadata merge | `trainer.py:586` `**objective.metadata()`; `:604-612` pins `format_version == 1` | Adding keys does not bump the format version |
| `_check_resume_model` tolerance to new config keys | `trainer.py:338-342`, the diff is `for key in current if key in recorded` | A new `EGNNConfig` field with a behaviour-preserving default does not break Phase 4 resume |
| EGNN input contract | `egnn.py:26-83`, `:405-425` | Unchanged: the Fisher model input is still a `[B,N,5]` row-stochastic tensor |
| Evaluation layer | `src/evaluation/*` imports nothing from `flows/` | **Confirmed: zero changes needed** |
| scipy, for OT without POT | `scipy 1.13.1` present, `POT` absent | `scipy.optimize.linear_sum_assignment` is exact minibatch OT (§11.2) |
| The stub and its mandate | `fisher_rao_flow.py:1`; `EGNN_AND_GUMBEL_IMPLEMENTATION.md:158`, `:456` | This plan is the sanctioned filling of that slot |

A proposal for a shared `CategoricalPath` interface already exists in [`GUMBEL_INCREASING_SIGNAL_PATH.md`](GUMBEL_INCREASING_SIGNAL_PATH.md) §9, with `sample_training_state / sample_prior / step / decode`. It is a **proposal only and not implemented**: `base.py` contains no class at all. §17.2 explains why this plan does not adopt it yet.

### 16.2 The actual gaps

| Gap | File | What is missing |
| --- | --- | --- |
| The path itself | `fisher_rao_flow.py` | Everything: config, `phi`/`phi^-1`, exp/log maps, interpolant, conditional field, prior, step, sampler, diagnostics |
| A generator-driven simplex prior | `base.py` | `uniform_state` and `gumbel_start_state` are the only starts; neither is `Dirichlet(1/2)` |
| A joint path with a source point | `joint_path.py:126-164` | `sample()` draws a Gumbel vector; there is no `x_0` concept and `NoisyMolecularBatch` has no field for one |
| Objective | `objectives.py:216-300` | One joint objective, hard-wired to `JointCoordinateAtomPath` and the `gumbel` stream |
| Trainer seeds | `trainer.py:94-95`, `:174-189` | Only `gumbel_seed` / `validation_gumbel_seed` exist |
| Sampler | `sampler.py:210-268`, `:307-411` | `JointSamplerConfig` has no categorical slot other than `gumbel`; the loop is Gumbel-specific |
| Ambient tangent output | `egnn.py:101-117`, `heads.py:53-81` | Heads emit clean-class logits only; parameterization (a) has nowhere to put a `[...,K]` tangent vector |
| Path selection in scripts | `train_joint_baseline.py:65-72`, `evaluate_joint.py:101-103`, `verify_gumbel_phase3.py:43-54` | **No path-selection flag exists anywhere**; all three hard-import `GumbelPathConfig`, and `evaluate_joint.py:169-170` rejects any objective but `"joint_coordinate_atom"` |
| Jobs | `jobs/` | Six slurm files, all Gumbel or coordinate; none parameterized by path |

## 17. File-by-file changes

### 17.1 `src/flows/categorical/fisher_rao_flow.py` — new, replacing the one-line stub

Dual-import block copying `gumbel_flow.py:55-80`, an `__all__` listing every public name, and `**[adaptation]**` markers on everything the paper leaves unspecified.

```python
FISHER_INITIALIZATIONS = frozenset({"uniform_sphere"})      # extend only with a recorded decision
ORTHANT_POLICIES       = frozenset({"project", "none", "raise"})
NETWORK_INPUTS         = frozenset({"simplex", "sphere"})

@dataclass(frozen=True)
class FisherPathConfig: ...                                  # section 13; __post_init__ + to_dict()

@dataclass
class FisherStep:
    state: Tensor; velocity: Tensor; orthant_activations: int; max_orthant_shift: float

@dataclass
class FisherSamples:                                         # mirrors CategoricalSamples
    state: Tensor; sphere_state: Tensor; classes: Tensor; margin: Tensor; mask: Tensor; steps: int
    orthant_activations: int; max_orthant_shift: float; max_tangency_error: float
    min_sphere_entry: float; max_norm_error: float; init: str

def to_sphere(p, mask) -> Tensor                             # phi(p) = sqrt(p), zeros outside mask
def to_simplex(s, mask) -> Tensor                            # phi^-1(s) = s^2, zeros outside mask
def geodesic_angle(x, y) -> Tensor                           # atan2(||perp||, <x,y>), section 6.2
def log_map(x, y, *, eps) -> Tensor
def exp_map(x, u, *, eps) -> Tensor
def project_tangent(u, x, mask) -> Tensor                    # u - <u,x>x, zeros outside mask
def project_to_orthant(s, mask) -> tuple[Tensor, Tensor]     # (|.| then renormalize, entry shift)

class FisherRaoPath:
    def interpolate(self, source, labels, time, mask) -> Tensor              # sphere-side x_t
    def sample_path(self, labels, time, mask, num_classes, *, dtype, generator) -> tuple[Tensor, Tensor]
    def conditional_field(self, x_t, source, labels, time, mask) -> Tensor   # explicit x_t_dot
    def marginal_field(self, x_t, probabilities, time, mask) -> Tensor
    def initial_state(self, mask, num_classes, dtype, *, generator, init=None) -> Tensor
    def euler_step(self, x_t, probabilities, time, dt, mask) -> FisherStep   # exp-map retraction
    @torch.no_grad()
    def sample(self, denoiser, mask, num_classes, *, steps=None, dtype=torch.float32,
               fill_value=0, generator=None, init=None) -> FisherSamples
    def decode(self, x, mask, fill_value=0) -> Tensor
    def tangency_error(self, u, x_t, mask) -> Tensor                          # relative, section 12.5
```

Keep the Appendix-B simplex-side `exp_p` / `log_p` as a private, verification-only pair exercised by one cross-check test (§6.3).

**Untouched: `gumbel_flow.py` in its entirety.** Hard constraint: `tests/test_gumbel_flow.py:44-55` asserts `GumbelPathConfig().to_dict()` against a literal nine-key dict, so not one field may be added to it.

### 17.2 Interface decisions, with the rejected alternatives

**Sampler — one `sample_molecules`, two sibling frozen configs, one internal stepper protocol.** Add `FisherSamplerConfig` beside `JointSamplerConfig`, leave `JointSamplerConfig` byte-identical, and have `sample_molecules(config=...)` accept either and dispatch on `isinstance`. Factor the two lines that differ behind a module-private protocol with exactly the surface both paths honestly have under parameterization (b):

```python
class _CategoricalStepper(Protocol):                  # module-private, src/flows/sampler.py
    def initial_state(self, mask, num_classes, dtype, *, generator) -> Tensor: ...
    def step(self, state, probabilities, time, dt, mask) -> _StepResult: ...
```

`GumbelSoftmaxPath` already satisfies it with a one-line adapter; `FisherRaoPath` satisfies it by construction. **Declared limit:** parameterization (a) does *not* fit this protocol, because it consumes an ambient tangent vector rather than probabilities, and will need a second method when (a) is gated on. State that now rather than widening `step`'s argument into a union and pretending the two paths agree.

*Rejected — a path-agnostic `categorical` slot on `JointSamplerConfig`*: it would make `gumbel` optional, weakening the one-grid invariant `sampler.py:235-239` currently guarantees unconditionally, and it would write `"gumbel": null` into Fisher run manifests. *Rejected — a separate `src/flows/fisher_sampler.py`*: it duplicates the coordinate loop, the centering, the padding assertion and the diagnostics bookkeeping, and the copies will drift. *Rejected — the full `CategoricalPath` refactor*: it cannot be settled before the (a)/(b) decision, and it touches the Gumbel path, whose draw order must stay bitwise fixed (§19).

**Joint path — a sibling class, and no `x_0` forced onto the Gumbel path.** `joint_path.py` gains `JointCoordinateAtomFisherPath` beside `JointCoordinateAtomPath`, which is not touched. The Fisher class's `sample()` has a genuinely different signature (`fisher_generator`, no `gumbel_generator`) and that difference stays visible. `NoisyMolecularBatch` gains `atom_source: Tensor | None = None` (the sphere-side `x_0`, needed for OT coupling and for (a)'s target) with a default, so the Gumbel path keeps populating exactly the four fields it populates today.

*Rejected — a common `sample_training_state(labels, t, mask, generator)` on both classes.* It would type-check, but it hides the `x_0` the Fisher objective must also return, and adopting it means editing `JointCoordinateAtomPath.sample`'s internals — the one function whose draw order is load-bearing for the paired comparison. If the common interface is wanted later it is **added** to both classes, never substituted.

**Objective — a third objective class.** `JointCoordinateAtomFisherObjective` with `name = "joint_coordinate_atom_fisher"`, `streams = ("coordinate", "fisher")`, `terms = ("coord", "atom")`. `prepare_batch` is byte-identical to the existing one and is extracted into a shared module-level helper rather than copied. `loss` differs only in which path object it calls; the two `_prediction_field` pulls, `coordinate_velocity_loss`, `categorical_cross_entropy` and `combine_losses` are unchanged.

### 17.3 The remaining files

| File | Change |
| --- | --- |
| `base.py` | **New** `sample_uniform_sphere(mask, num_classes, *, dtype, generator)` per §9.2, and `sphere_violation(s, mask) -> (most negative entry, max |norm - 1|)`. Add both to `__all__`. Nothing existing changes |
| `joint_path.py` | `NoisyMolecularBatch.atom_source` (default `None`); **new** `JointCoordinateAtomFisherPath` with the fixed draw order of §19; add to `__all__` |
| `objectives.py` | Extract `_prepare_joint_batch`; **new** `JointCoordinateAtomFisherObjective` publishing `fisher_path_config` (and **not** `gumbel_path_config`) in `metadata()`; add to `__all__`. `CoordinateObjective` and `JointCoordinateAtomObjective` are **not touched** (§18.3) |
| `trainer.py` | `TrainingConfig` gains `fisher_seed` / `validation_fisher_seed` with resolved offsets distinct from the existing `+101` coordinate, `+211` data order, `+307` augmentation, `+401` gumbel and from Phase 5's proposed offsets (implemented 2026-11-26: `+601` charge_gumbel, `+701` bond_gumbel; validation `+503` gumbel, `+607` charge_gumbel, `+709` bond_gumbel); add them to the seeds tuple, `training_stream_seeds()`, `validation_stream_seeds()` and `to_dict()`. **New** `fit_joint_fisher_flow(...)`, a short mirror of `fit_joint_flow`. Nothing else: `_stream_generators`, the RNG capture/restore, `save_checkpoint`, `_check_resume_objective` and `_check_resume_model` are already generic over stream names and metadata keys |
| `sampler.py` | **New** `FisherSamplerConfig` (frozen, validated, `to_dict()` emitting a `"fisher"` key and never a `"gumbel"` one, with the same `steps` equality assertion and a `build(...)` classmethod). `JointSamplerConfig` unchanged. `sample_molecules` accepts either config; `config=None` still builds a `JointSamplerConfig`, so default behaviour is unchanged. For the Fisher branch the state carried through the loop is the **sphere-side** `s` and the model input is `to_simplex(s)`. `GeneratedBatch` gains `path: str = "gumbel"`, `atom_sphere_state`, `max_norm_error`, `min_sphere_entry`, all defaulted, and `diagnostics()` gains the corresponding keys |
| `models/` | **Only for parameterization (a)**, behind `EGNNConfig.atom_tangent_output: bool = False`: a `TangentVectorHead`, a `ModelPrediction.atom_tangent` field appended last, and conditional construction of the head. The flag must default to `False` and the head must not be instantiated unconditionally, because `load_state_dict` is strict and every existing Phase 4 checkpoint would otherwise fail to load. The tangent projection stays in the path, not the head, since the head has no access to `x_t` |
| `scripts/train_joint_baseline.py` | Add `--path {gumbel,fisher}` (default `gumbel`); under `fisher`, build `FisherPathConfig` from new flags, reject the Gumbel-only flags if passed, and call `fit_joint_fisher_flow`. Record `"path"` in the run metadata |
| `scripts/evaluate_joint.py` | Select by the checkpoint's own `objective` key: the existing value keeps today's code path byte-identical; `"joint_coordinate_atom_fisher"` uses `FisherPathConfig`, `FisherSamplerConfig.build` and the Fisher joint path, reports `fisher_path_config`, and restricts `--inits`. **Keep `metadata["gumbel_path_config"]` as a required key on the Gumbel branch** so an old report's schema is unchanged. The `own_state_posterior` reference is derived from the Gumbel Eq. 9 likelihood and has no Fisher analogue in hand: **omit it for Fisher checkpoints rather than substituting a different reference under the same name** |
| `scripts/verify_gumbel_phase3.py` | **Do not modify.** It produces the Phase 3 record cited by [`GUMBEL_SAMPLER_INITIALIZATION.md`](GUMBEL_SAMPLER_INITIALIZATION.md). Add a sibling `scripts/verify_fisher_flow.py` reusing the same `SINGLE_LAW`, correlated joint table and step counts so the two paths' synthetic numbers are directly comparable |
| `src/evaluation/` | **No change at all** (§16.1) |

### 17.4 Four fields: atom types, charges and bonds (run 1, decided 2026-12-01)

§17.1-17.3 were written for a coordinate + atom run. Run 1 is four-field against Phase 5 (§26 items 13 (b) and 15 (c)), so this section specifies the four-field version. **Where it differs from §17.1-17.3, §18-§21 or §25, this section governs.** The coordinate + atom classes of §17.2-17.3 become optional: they are worth building only if a coordinate + atom Fisher run is ever wanted against Phase 4 9/256.

#### 17.4.1 What differs from Phase 5, exhaustively

The comparison isolates the categorical path. Everything below is **identical** to the Phase 5 run `checkpoints/joint/full_L9H256_B32_S93750`, which was launched as `sbatch jobs/joint_train_full.slurm` with no overrides:

| Held identical | Value / source |
| --- | --- |
| Model | `MolecularGenerator(EGNNConfig(max_atoms=..., num_layers=9, hidden_dim=256))`: same heads (`coord_velocity`, `atom_logits`, `charge_logits`, symmetrized `bond_logits`), same parameter count. **No new head and no new `EGNNConfig` field**, since the endpoint method uses the existing logits (§10.3) |
| Model input layout | `joint_model_state(coords_t, atom_features_t, ..., charge_features_t=..., bond_features_t=...)`: a `[B,N,5]` / `[B,N,3]` / `[B,N,N,5]` row-stochastic state per field. Under Fisher it is `p = x_t^2` per field (§6.4) |
| Coordinate path | `CoordinateFlow`, `sigma_coord = 1.0`, the linear Gaussian interpolant, the velocity target `x - z`, centering. **Continuous flow matching, untouched** |
| Loss | `per_molecule_coordinate_velocity_loss` + three `per_molecule_cross_entropy` terms, with bonds reduced over the canonical upper triangle `i < j`, through `reduce_terms` / `combine_losses`; `LossWeights` all `1.0`; `LossTimeWeighting(kind="none")`; no class weighting (`PHASE5_PLAN.md` §7) |
| Optimisation | AdamW, LR `1e-4`, 5 % warmup then cosine to `1e-6`, batch 32, `STEPS = 93,750`, the same bucket sizes and `drop_last`, and checkpoint selection on fixed-draw validation `total` |
| Seeds | root seed `0` and therefore the same data order (`+211`), augmentation (`+307`), coordinate stream (`+101`), validation seed and loaders. Initial parameters are bitwise equal, since the model is built after `seed_everything(seed)` and before any categorical draw (§17.4.8) |
| Evaluation | `scripts/evaluate_joint.py`: 2,000 samples, 100 steps, the same `--seed`, the same atom-count draws, the same per-chunk coordinate seeds, the same reference sets and the same noise ladder |

What **differs**, and nothing else:
1. **The categorical path for all three fields.** The prior is `U(S^{K-1}_+)` (§9), the interpolant is the sphere geodesic to the one-hot vertex `e_k` (§7, no smoothing), and the sampler update is Eq. 28 with `kappa = t` (§12). Atom types (`K = 5`), charges (`K = 3`) and bonds (`K = 5`) share one `FisherPathConfig`, as Phase 5's three fields share one `GumbelPathConfig` (§13).
2. **The categorical RNG stream names and seeds** (§17.4.4), needed so that checkpoints cannot be confused (§18.2).
3. **The checkpoint metadata keys** (§17.4.6).
4. **`logit_clamp` is applied at sampling only**, to the logits before `softmax`, and never inside the training loss. This keeps the training objective the identical cross-entropy Phase 5 minimised. Training logits are left unbounded and monitored: `max |logit|` by `t` bin per field (§23.1, R14). `logsumexp` keeps the loss finite at the measured `~66`.

#### 17.4.2 `JointMolecularFisherPath` (`src/flows/joint_path.py`)

This is a sibling of `JointMolecularPath`, which is **not touched**. It holds one `CoordinateFlow` and one `FisherRaoPath`.

```python
class JointMolecularFisherPath:
    def sample(self, coords, atom_types, charges, bonds, atom_mask, atom_counts, pair_mask=None, *,
               coordinate_generator=None, fisher_generator=None,
               charge_fisher_generator=None, bond_fisher_generator=None,
               time=None) -> NoisyMolecularBatch
```

The draw order is fixed, mirrors `JointMolecularPath` step for step, and is documented in the class docstring:

1. **The time, then the coordinate noise, from `coordinate_generator`.** These are the same two calls with the same arguments as `JointMolecularPath.sample`, so for the same batch they produce bitwise the same `t`, `coords_t` and `coord_target`.
2. **The atom prior from `fisher_generator`:** `sample_uniform_sphere(atom_mask, 5)`, exactly `atom_mask.sum() * 5` uniforms (§9.2).
3. **The charge prior from `charge_fisher_generator`:** `sample_uniform_sphere(atom_mask, 3)`, one `K = 3` draw per real atom.
4. **The bond prior from `bond_fisher_generator`:** `sample_uniform_sphere(upper, 5)` on the canonical pairs only. The diagonal, the lower triangle and padding draw nothing.

Then, per field, the path computes the sphere state `x_t = geodesic(x_0, e_k, t)` on mask-selected flat tensors (C3) and feeds `p = x_t^2` to the model. For bonds it computes on `upper` and then calls `mirror_upper_triangle`. Squaring is elementwise, so mirroring before or after squaring gives bitwise the same result. Mirror the **sphere** state, so that the stored `bond_source` / `x_t` are symmetric too. `joint_model_state` already asserts bitwise bond symmetry and zero padding, and it is reused unchanged.

`NoisyMolecularBatch` gains `atom_source`, `charge_source` and `bond_source`, all `Tensor | None = None`. These are the sphere-side `x_0`. The Fisher path populates them, and the Gumbel paths leave them `None`. The endpoint loss does not read them; the diagnostics read them, and OT would if it is ever enabled.

#### 17.4.3 `JointMolecularFisherObjective` (`src/training/objectives.py`)

```python
class JointMolecularFisherObjective:
    name    = "joint_coordinate_atom_charge_bond_fisher"
    streams = ("coordinate", "fisher", "charge_fisher", "bond_fisher")
    terms   = ("coord", "atom", "charge", "bond")
```

- **`prepare_batch`:** byte-identical to `JointMolecularObjective.prepare_batch`. Extract the body into a module-level `_prepare_molecular_batch(batch, device, path)` used by both, rather than copying it. Its label-range and bond-symmetry checks therefore stay in one place.
- **`loss`:** the `JointMolecularObjective.loss` body with one line changed, the `self.path.sample(...)` call and its generators. The four `_prediction_field` pulls, the bond-logit symmetry check, the four `per_molecule_*` terms, `reduce_terms` and `combine_losses` are verbatim. The constructor takes `weights` and `time_weighting` so the code shape matches, and the training script passes the defaults (`1.0`, `"none"`).
- **`metadata()`:** publishes `fisher_path_config` and never `gumbel_path_config`. It also publishes `coordinate_path_config`, `loss_weights`, the time-weighting metadata from the shared helper (which publishes nothing when off), `objective`, `loss_terms` and the descriptive keys. The `rng_streams` text names the four Fisher-side draws of §17.4.2.

`JointMolecularObjective` is **not touched**, and its metadata is frozen (§18.3).

#### 17.4.4 Streams and seeds (`src/training/trainer.py`)

`TrainingConfig` gains six optional seeds, and each resolved seed gets an offset distinct from every one already taken:

| Stream | Training offset (from `seed`) | Validation offset (from the resolved validation seed) |
| --- | --- | --- |
| taken | `+101` coordinate, `+211` data order, `+307` augmentation, `+401` gumbel, `+601` charge_gumbel, `+701` bond_gumbel | `+503` gumbel, `+607` charge_gumbel, `+709` bond_gumbel |
| **`fisher`** | **`+801`** | **`+803`** |
| **`charge_fisher`** | **`+811`** | **`+813`** |
| **`bond_fisher`** | **`+821`** | **`+823`** |

`training_stream_seeds()` and `validation_stream_seeds()` gain the three keys, which makes seven in total. `_stream_generators` builds only the streams an objective names, so the Gumbel objectives never instantiate the Fisher streams and vice versa. **Phase 5 bitwise-unchanged claim:** existing objectives' generators, draws and metadata are unaffected. Their `training_config` gains the six seed fields, defaulted, which is not part of `_check_resume_objective`. Verify before merging that a Phase 5 `last.pt` still resumes: load it in a test, as for R10.

A new `fit_molecular_fisher_flow(...)` mirrors `fit_molecular_flow` and builds `JointMolecularFisherObjective`.

The **one amended test** is still `test_stream_seeds_are_distinct`, whose exact-equality dicts grow from four keys to seven (§20.3).

#### 17.4.5 Sampler (`src/flows/sampler.py`)

- **`FisherSamplerConfig`:** frozen, with `categorical_fields` validated exactly as `JointSamplerConfig` validates them, and `steps`, `sigma_coord`, `max_atoms` and `fisher: FisherPathConfig`. `to_dict()` has a `"fisher"` key and never a `"gumbel"` key. `JointSamplerConfig` is **byte-identical**.
- **`sample_molecules`:** accepts either config and dispatches on `isinstance`. The Fisher branch keeps the existing signature and **reuses the existing generator arguments**: `categorical_generator` for atoms, `charge_generator` and `bond_generator`. The evaluator's per-chunk seeds (`seed + chunk`, `+ CATEGORICAL_SEED_OFFSET`, `+ 2,000,000`, `+ 3,000,000`) therefore carry over. Both paths then sample from **identical coordinate prior noise and identical atom counts per chunk**.
- **Per step:** there is one model call on the joint state at `t_n`, exactly as now (a simultaneous Euler step). The coordinates update exactly as now. Each categorical field updates as `x <- renormalize(exp_x(c_n log_x(sqrt(softmax(clamp(logits, ±15))))))` on its mask, with `c_n = min(1, 1/(N-n))`. For bonds the step runs on `upper`, followed by `mirror_upper_triangle` and the existing bitwise-symmetry and invalid-pair assertions, which apply unchanged. The `trained_terms` check (`check_trained_fields`) applies unchanged.
- **Decode:** `argmax` on `p = x^2`. Bonds are decoded on `upper` and the integer class is mirrored, as in Phase 5. `GeneratedBatch.atom_state`, `charge_state` and `bond_state` hold the **simplex** `p`, so every downstream consumer reads probabilities as it does today. The new fields are defaulted: `path`, and `per_field` entries carrying `orthant_activations`, `max_norm_error`, `feasibility_violation_rate`, `infeasible_state_rate`, `decode_agreement` and `max_abs_logit`.

#### 17.4.6 Checkpoint, evaluator and job

- **Checkpoint:** `objective = "joint_coordinate_atom_charge_bond_fisher"`, `loss_terms = ["coord", "atom", "charge", "bond"]`, `fisher_path_config`, and no `gumbel_path_config`. `rng_state` carries `fisher_generator`, `charge_fisher_generator` and `bond_fisher_generator`. `format_version` stays `1`. The four refusals of §18.2 hold against both Gumbel objectives.
- **Evaluator (`scripts/evaluate_joint.py`):** add the Fisher objective to `JOINT_OBJECTIVES` and branch on it.
  - The fixed-draw validation uses `JointMolecularFisherPath` with the three validation Fisher seeds. The coordinate validation seed is unchanged, so the **per-`t` coordinate MSE is paired draw for draw with Phase 5's**. That is the §1.2 mechanism check.
  - **`own_state_posterior` is omitted for all three fields** (§26 item 10). `marginal` is path-agnostic, since it is the cross-entropy of the train class frequencies, and it stays.
  - Class-resolved recall and precision by `t` group stay. Read them with §14.1: under Fisher, recall above `t ≈ 0.52` is about 1 by construction, so only the `t < 1/2` rows carry information. Even those rows score a different prediction problem from the Gumbel rows (I14), so they are diagnostics, not the cross-path verdict.
  - `--inits` is `uniform_sphere` only. The Phase 5 comparator row is its `gumbel` init. Its `uniform` row is not a comparator.
  - The Gumbel branches stay byte-identical, `metadata["gumbel_path_config"]` included.
- **Training script:** `scripts/train_joint_baseline.py` gains `--path {gumbel,fisher}` (default `gumbel`). `--path fisher --fields all` calls `fit_molecular_fisher_flow`. Under `fisher` the script rejects the Gumbel-only flags (`--tau-max`, `--lambda-decay`, `--beta`, `--sampler-init`), any non-default loss weight, and `--time-weighting` other than `none`. The weight and time-weighting refusals enforce item 15 (c) in code rather than by convention.
- **Jobs:** `jobs/fisher_train_full.slurm` is a copy of `jobs/joint_train_full.slurm` with `--path fisher`. Its defaults are the Phase 5 recipe (`STEPS=93750 LAYERS=9 HIDDEN=256 BATCH=32 LR=1e-4`). It does not expose any loss-weight or time-weighting variable, and its `NAME` defaults to `fisher_full_L9H256_B32_S93750`, a fresh directory (§18.4). The header states that every default must equal Phase 5's or the pairing is void. `jobs/fisher_eval.slurm` is a copy of `joint_eval.slurm` with the same `NUM_SAMPLES`, `STEPS` and `--seed`, and the Phase 5 output routing extended to `outputs/fisher/`. The existing jobs are not edited.

#### 17.4.7 What must be measured before the cluster run (gate C-b, extended)

All of this is CPU-minutes on the laptop:

1. **I14 floors for the new fields, on both paths, per `t` bin.** Use the context-free own-state floor at the QM9 laws from `PHASE5_PLAN.md` §5 (read the laws there; do not recompute them).
   - **Gumbel:** the floor is flat in `t`. Phase 5's own-state posterior already gives it: charge `0.0514` and bond `0.2070` on the validation draws.
   - **Fisher:** use the §22.4 exact oracle, which holds for any `K` with one-hot targets, i.e. for the implemented target.
   - Without these, the Fisher charge and bond cross-entropies cannot be read at all.
2. **Rare-class recovery toys at the QM9 laws** (R23):
   - a single `K = 3` variable at the charge law (`-1` and `+1` at about 0.4 % and 1 %);
   - a single `K = 5` variable at the all-pairs bond law (about 88 % `NO_BOND`; DOUBLE and TRIPLE under 1 % of pairs).
   
   Run both paths, each with the exact oracle and with the trained MLP, at 20,000 samples and steps `{25, 50, 100, 200}`. Report the generated frequency of every class against the law, not only the total variation. This is the cheapest test of the one claim run 1 exists to make. **The Gumbel exact posterior generates the ≲1 % classes not at all** (`PHASE5_PLAN.md` §12.5; `tests/test_gumbel_flow.py::ChargeAndBondRecoveryTests`). If the Fisher endpoint path also generates zero at these laws, the run's main hypothesis is already refuted on the toy, and that must be known before GPU time is spent.
3. **A bond-shaped tensor test.** On a `[B,N,N,5]` tensor with variable atom counts, the prior, the path and the sampler keep the draw count at `upper.sum() * 5`, bitwise symmetry and an exactly zero diagonal, lower triangle and padding, for states **and** velocities (C2, C3).

#### 17.4.8 The pairing claim, and how it is checked (replaces §19's coordinate + atom version for run 1)

For the same seed, batch size, capacity and data directory, a four-field Fisher run and the Phase 5 run have:
- the same initial parameters;
- the same batches in the same order;
- the same `coordinate` generator draws (time, then noise);
- hence bitwise the same `t`, `coords_t` and `coord_target` at every optimizer step and on every fixed validation batch.

They differ only in the categorical states the EGNN reads and in the categorical sampler. The **coordinate loss** is therefore expected to differ from step 0, because the model reads the categorical state. That difference is the measured effect, not a pairing failure. Gate F4 checks the draws, not the loss.

Tests, in `tests/test_joint_path.py` and `tests/test_joint_trainer.py`:
- `JointMolecularFisherPath.sample` and `JointMolecularPath.sample` at the same seed return bitwise-equal `time`, `coord_target` and coordinate generator state.
- Changing any one Fisher stream's seed changes only that field's state.
- After a two-step fit, the `coordinate` generator state is `torch.equal` between the Fisher and Gumbel four-field objectives.
- The initial `state_dict` built by the training script at seed `0` is equal for `--path fisher` and `--path gumbel`.
- A resume across the two four-field objectives is refused in both directions, by name.
- A Phase 5 checkpoint still resumes under `JointMolecularObjective` after the trainer change.
- `test_stream_seeds_are_distinct` is extended to seven keys.

Plus the sampler tests of §20.2, run with `categorical_fields=("atom", "charge", "bond")`.

#### 17.4.9 Implementation order for run 1

1. The path module (§17.1), with its tests (§20.1) including the `K = 3` and bond-shaped cases.
2. `sample_uniform_sphere` and `sphere_violation` in `base.py`.
3. The §17.4.7 toys and floors, at gate C-b. **Stop here and report if item 2 of §17.4.7 shows no rare-class recovery.**
4. `JointMolecularFisherPath`.
5. `JointMolecularFisherObjective` and the `_prepare_molecular_batch` extraction.
6. The trainer seeds and `fit_molecular_fisher_flow`.
7. The sampler branch.
8. The script flags and the evaluator branch.
9. The jobs.
10. The laptop smoke run: a two-step four-field fit on a few dozen molecules, plus one sample-and-decode and one `evaluate_joint.py` pass on that checkpoint.
11. The cluster submission, after F2, C-b, F4 and C-e. C-c no longer blocks: it existed to choose run 1's parameterization, which is now decided. The inference-field ablation runs on run 1's checkpoint afterwards (§23.2).

## 18. Checkpoint and manifest contract

*For run 1 (four-field), §17.4 governs where it differs from this section; the four-field checkpoint keys are in §17.4.6.*

### 18.1 What a Fisher checkpoint carries

A Phase 4 Gumbel checkpoint carries, verified by loading `checkpoints/joint/coord_atom_B32_3M/last.pt`: `format_version=1`, `objective='joint_coordinate_atom'`, `loss_terms=['coord','atom']`, `gumbel_path_config` with its nine fields, `coordinate_path_config={'sigma_coord': 1.0}`, `loss_weights`, the five descriptive keys, plus `model_config`, `training_config` and `rng_state` with keys `['coordinate_generator', 'cuda', 'data_loader_generator', 'gumbel_generator', 'numpy', 'python', 'torch']`.

A Fisher checkpoint is identical in every key except four: `objective = 'joint_coordinate_atom_fisher'`; `fisher_path_config` present; `gumbel_path_config` **absent**; `rng_state` carries `fisher_generator` instead of `gumbel_generator`; and `training_config` gains the two new seeds. `format_version` stays `1`, since adding keys does not change it.

### 18.2 Why the two can never be confused — four independent refusals

1. `_check_resume_objective` compares every non-descriptive metadata key, and `objective` differs in both directions, so the resume is refused with a message naming the key.
2. Resuming a Fisher checkpoint under the Gumbel objective additionally fails on `checkpoint.get('gumbel_path_config') is None`.
3. `_restore_rng_state` raises on the missing stream.
4. `scripts/evaluate_joint.py` already raises on any objective but `"joint_coordinate_atom"`, so the current evaluator refuses a Fisher checkpoint with a clear message even before §17.3's change lands.

**Reader rule:** the path that trained a checkpoint is `checkpoint["objective"]`, corroborated by which of `fisher_path_config` / `gumbel_path_config` is present and by the `rng_state` stream name. No new discriminator key is needed, and none may be added.

### 18.3 `gumbel_path_config` must stay exactly where it is

Renaming it to a path-agnostic `categorical_path_config`, or adding any discriminator key to `JointCoordinateAtomObjective.metadata()`, **would invalidate every existing Phase 4 checkpoint for resume.** `_check_resume_objective` iterates the *current* objective's keys and compares against `checkpoint.get(key)`; a key that did not exist when the checkpoint was written reads back as `None` and the resume is refused. The scale runs resume from `last.pt` on every resubmission, so this would break them mid-flight. It would also break the two unconditional `metadata["gumbel_path_config"]` lookups in `scripts/evaluate_joint.py` and one trainer test.

**Decision: the Fisher objective publishes `fisher_path_config` and nothing else new; the Gumbel objective's metadata is frozen.** Rejected alternative: adding the discriminator to `_check_resume_objective`'s skip list — that list is for descriptive prose, and a configuration discriminator placed there would silently stop doing its job.

### 18.4 A Fisher run starts a fresh checkpoint directory

Not a choice but a consequence of §18.2, and the same consequence [`PHASE5_PLAN.md`](PHASE5_PLAN.md) records for Phase 5. No existing checkpoint is read, rewritten or invalidated by anything in this plan; the new job file enforces it by giving `NAME` a `fisher_` prefix. Note that `gumbel_seed` is still recorded in a Fisher run's `training_config` and simply unused, because the field belongs to `TrainingConfig` rather than to the objective; that deserves a one-line comment in the config docstring.

## 19. The coordinate stream stays bitwise identical

*For run 1, the four-field claim and its tests are §17.4.8, which also corrects F4: the draws match, the coordinate loss does not.*

**Claim.** For the same seed, batch size, capacity and data directory, a Fisher training run draws from the `coordinate` generator the same numbers in the same order as the Phase 4 Gumbel run.

**Proof, by draw:**

1. The two streams are separate generator objects built from separate seeds in `_stream_generators`, one per name in `objective.streams`. `("coordinate", "fisher")` and `("coordinate", "gumbel")` share the `coordinate` name and its resolved seed, which §17.3 does not touch.
2. Draw 1 on the `coordinate` stream is the time, `torch.rand((B,), generator=coordinate_generator)`, the same first draw as in `CoordinateObjective.loss`. The Fisher path reproduces it literally as its first step.
3. Draw 2 is the coordinate noise, `sample_noise(atom_mask, generator=coordinate_generator)`. The Fisher path reproduces it literally as its second step. **Caveat to record: this draw's count is `B*N*3` including padding**, so bitwise identity requires identical batch composition and padded width, not merely identical seeds.
4. That identity holds because nothing in §17 touches the data-order seed, the bucket sampler construction, the bucket sizes, or the loader generators.
5. Nothing after draw 2 touches the `coordinate` generator: the prior draw uses `fisher_generator` only, and OT coupling consumes no randomness.
6. Therefore the `(t, z)` sequence, and hence `coords_t` and `coord_target`, are bitwise equal to the Phase 4 run's at every optimizer step — the property `tests/test_joint_path.py` already asserts between the joint and coordinate-only objectives, extended to the Fisher path in §20.

**Stream name `fisher`**, following the existing convention of naming the stream after the path, and distinct from Phase 5's proposed `charge_gumbel` / `bond_gumbel`. At sampling time the existing `categorical_generator` argument of `sample_molecules` is reused unchanged, so the evaluator's per-chunk seed convention carries over and both paths sample from identical coordinate prior noise per chunk.

## 20. Tests

House convention: one `tests/test_<topic>.py` per topic, `unittest.TestCase` grouped by subject, no pytest and no conftest. Measured baseline before any change: **151 tests, 6.33 s, OK**. *Baseline moved:* Phase 5 brought it to **204** (`PHASE5_PLAN.md` §15). Re-measure before the first Fisher commit.

### 20.1 New file `tests/test_fisher_flow.py`

| Class | Invariants asserted |
| --- | --- |
| `FisherConfigTests` | `FisherPathConfig().to_dict()` equals a literal dict and round-trips through `FisherPathConfig(**d)`; every `__post_init__` rejection fires (bad `steps`, `init`, `orthant_policy`, `network_input`, non-positive tolerances, `ot.scope` outside its set) |
| `MapTests` | `to_simplex(to_sphere(p)) == p` to `1e-6`; both exactly zero outside the mask; `to_sphere` rejects negative input rather than clamping; `geodesic_angle` agrees with `arccos<x,y>` away from the endpoints and is `<= pi/2 + 1e-6` over 50,000 random pairs with a vertex target (M22) |
| `AppendixBCrossCheckTests` | the simplex-side `log_p`/`exp_p` agree with the sphere route through `v = 2 sqrt(p) * w` to `1e-12` (M-B); the worst `1/sqrt(1-c^2)` over prior draws is recorded, not asserted |
| `InterpolantTests` | `x_t|_{t=0} == x_0` and `x_t|_{t=1} == e_k` to M3; `max | ||x_t|| - 1 | < 1e-6` at eight times; `min` entry `> -1e-6` over a 101-point grid (M12); padding exactly zero; the state is never an exact one-hot for `t < 1`, since the prior has no mass on a vertex almost surely |
| `ConditionalFieldTests` | `|| u(x_t) ||` equals `geodesic_angle(x_0, x_1)` to `1e-6` **at every `t` up to `1 - 1e-6`** (M5 — this is the test the naive `log/(1-t)` fails, M6b); `|<x_t, u>| <= tangency_rtol * ||u||` (M4, M28); central-difference agreement with `dx_t/dt` to `1e-6` in float64; **and a regression guard that the clamped-projection variant is rejected** (M4b) |
| `MarginalFieldTests` | the marginal field at a one-hot `x_hat_1` equals the conditional field for that class; linearity in the posterior; tangency; zero outside the mask; the measured map-then-mix vs mix-then-map angle is recorded (M11) |
| `PriorTests` | exactly `mask.sum() * K` draws consumed — same state from the same seed with and without padding, and padded width does not shift the stream; zeros outside the mask; `mean p_i = 1/K` and `var p_i` to M7/M26; draws once per unordered pair for a `[B,N,N,K]` bond mask and mirrors bitwise |
| `PaddingExclusionTests` | **the primitives are never called on the zero vector**: `angle(0, e_k) = 1.5708` and `log_0(e_k) = (pi/2) e_k` are finite non-zero garbage, so the geometry runs on mask-selected flat tensors and **states *and velocities* are exactly `0` (`== 0`, not `allclose`)** on padding, the bond diagonal and the lower triangle, after the prior, after every step and at decoding (precondition C3) |
| `Float32PathTests` | the whole path, prior to decode, runs in float32 with every value finite, and the non-finite guard counter is `0`; every guard constant is derived from `torch.finfo(dtype)` rather than a literal (precondition C4, the §22.4 failure) |
| `IdentifiabilityTests` | `p_{t,k} >= cos^2((1-t) pi/2)` holds over random draws; the measured `P(argmax x_t = k)` reaches `1.00000` for `t >= 1/2` unsmoothed (M30); the smoothed threshold matches `t*` (M31); the per-`t` floors of M32/M33 are reproduced, including **exactly zero above `t = 1/2`** |
| `FeasibilityDiagnosticTests` | the feasibility-violation and infeasible-state counters fire on a constructed off-support state and are zero on an on-support trajectory; the oracle's off-support fallback is **declared and counted**, and both fallback choices are reported (M37, §14.2) |
| `StepTests` | `||s|| = 1` after every `euler_step` to `1e-6` (M20); `orthant_activations` is non-zero for a direction known to exit and zero for an inward one (M21); `orthant_policy="raise"` raises instead of repairing; a non-tangent input direction is rejected rather than silently projected; **the step coefficient never exceeds 1 under either schedule** (M10) |
| `SamplerTests` | the grid is `t_n = n/steps, n = 0..steps-1`; reproducible from a seed; every diagnostic field populated; decoding on `s^2` equals decoding on `s`; **the decoded class equals `argmax(last logits)` under `kappa = t`** (§14.1); a constant denoiser collapses and an input-sensitive one does not |
| `SyntheticRecoveryTests` | the exact-posterior denoiser recovers `SINGLE_LAW = (0.50, 0.35, 0.08, 0.05, 0.02)` with total variation within Monte-Carlo noise at `steps in {25, 50, 100, 200}` — **the same law and step counts as the Gumbel record**, so the two are comparable (§22.3) |

### 20.2 Extensions to existing files

| File | New tests |
| --- | --- |
| `tests/test_joint_path.py` | `JointFisherPathTests`: field shapes and dtypes; simplex membership and zero padding; `atom_source` populated and on the sphere; **the coordinate draws are bitwise identical to `JointCoordinateAtomPath`'s at the same seed** (the §19 claim, and the test that catches a stream regression); the `coordinate` and `fisher` streams are independent; padded width does not shift the `fisher` stream; `network_input="sphere"` changes `atom_features` and nothing else. `JointFisherObjectiveTests`: `name`/`streams`/`terms`; the loss is `w_coord * MSE + w_atom * CE`; **the `atom` term equals `categorical_cross_entropy(logits, labels, mask)` computed by hand** (the comparability claim of §22); `metadata()` contains `fisher_path_config` and not `gumbel_path_config` |
| `tests/test_joint_sampler.py` | `FisherSamplerTests`: both configs produce a `GeneratedBatch`; `path == "fisher"`; `max_norm_error < 1e-6`; tangency within the relative tolerance; orthant diagnostics present; identical output from identical seeds; **`JointSamplerConfig` output is bit-identical to today's at the same seed**; the grid-mismatch assertion fires; `to_dict()` has a `"fisher"` key and no `"gumbel"` key |
| `tests/test_joint_trainer.py` | `FisherTrainerTests`: the new seeds resolve and are recorded in `to_dict()`; the checkpoint carries the Fisher `objective`, `fisher_path_config`, `rng_state["fisher_generator"]` and no `gumbel_path_config`; resume continues exactly; a Gumbel-to-Fisher resume is refused in **both** directions with a message naming `objective`; a two-step smoke fit checkpoints |
| `tests/test_gumbel_flow.py` | **no change** |

### 20.3 The one required amendment, stated honestly

*Four-field run (§17.4.4):* the amended test's dicts grow to seven keys, and the four-field tests are listed in §17.4.7-17.4.8.

`tests/test_joint_trainer.py:45-50` asserts `training_stream_seeds()` and `validation_stream_seeds()` by **exact dict equality**. §17.3 adds a third key, so those two assertions must become superset assertions plus a `fisher` check. **The honest baseline claim is therefore "150 of 151 tests unchanged, 1 amended (2 assertions)", not "151 unchanged".** The alternative — leaving `training_stream_seeds()` two-keyed and threading the Fisher seed in by another route — is worse, because it breaks the invariant that `_stream_generators` can satisfy any objective's `streams` from the config alone. The same fork applies to [`PHASE5_PLAN.md`](PHASE5_PLAN.md) §8 and should be settled once for both (§26).

*Settled by Phase 5 (2026-11-26):* the test kept **exact dict equality** and was extended to four keys. It is now `tests/test_joint_trainer.py:81-88`, `test_stream_seeds_are_distinct`. A `fisher` key means extending both dicts once more, to five keys. The honest claim becomes "203 of 204 unchanged, 1 amended (2 assertions)". *Re-measured 2026-12-01:* the suite holds **210** tests (the 204 plus 6 time-weighting tests), so the claim is **209 of 210 unchanged, 1 amended**.

### 20.4 Must keep passing unchanged

All of `tests/test_gumbel_flow.py` (including the paper-reproduction classes pinned to `init="uniform"`), `test_coordinate_flow.py`, `test_sampler.py`, `test_egnn_model.py`, the three metrics test files, the QM9 data tests, all existing classes in `test_joint_path.py` and `test_joint_sampler.py`, and all of `test_joint_trainer.py` except the two amended assertions. The design is additive precisely so this holds: `GumbelPathConfig` and `JointSamplerConfig` are frozen in place, the `gumbel` stream keeps its name and seed, and every new dataclass field carries a default.

## 21. Slurm jobs

*For run 1, the jobs are `jobs/fisher_train_full.slurm` and `jobs/fisher_eval.slurm` (§17.4.6), copied from the Phase 5 jobs. The coordinate + atom jobs below are optional.* *Both written 2026-12-05 (§28.9).*

Follow the existing conventions of `jobs/joint_train_scaled.slurm`: the same account, partition, GPU count and CPU count, `set -euo pipefail`, the project directory, the module load followed by `source .venv/bin/activate`, env-var settings so one file covers a grid, auto-resume from `last.pt`, and **`STEPS` fixed per `NAME`** because the warmup-cosine schedule is built from it and restored from the checkpoint.

| Job | Status | What it does |
| --- | --- | --- |
| `jobs/fisher_train.slurm` | **new**, modelled on `joint_train_scaled.slurm` | `--path fisher`. Env: `NAME`, `STEPS`, `LAYERS`, `HIDDEN`, `BATCH`, `LR`, `COORD_W`, `ATOM_W`, `FISHER_INIT`, `NETWORK_INPUT`, `ORTHANT`, `OT`. `NAME` defaults to a `fisher_`-prefixed pattern, which is what guarantees §18.4's fresh directory. **The header must state that `BATCH`, `LR`, `STEPS`, `LAYERS`, `HIDDEN` and the seed must equal the chosen Phase 4 recipe, or the §19 pairing argument is void** |
| `jobs/fisher_eval.slurm` | **new**, modelled on `joint_eval.slurm` | `scripts/evaluate_joint.py` on the Fisher checkpoint with the coordinate reference, `--inits uniform_sphere`, the same sample count and step count as the Gumbel evaluation |
| the six existing jobs | **do not edit** | one of them is in flight per [`PHASE4_SAMPLE_QUALITY.md`](PHASE4_SAMPLE_QUALITY.md) |
| a synthetic-recovery job | **not needed** | §20.1's `SyntheticRecoveryTests` and `scripts/verify_fisher_flow.py` are CPU-seconds and run on the laptop |

Expected wall clock: **the same as the Phase 4 run for the same recipe.** Parameterization (b) adds no model parameters and no forward cost; the extra per-step work is `K` uniforms and a handful of elementwise `sin`/`asin`/`atan2` operations per variable. Verify this on the first run rather than trusting it.

Before any submission, run the tiny end-to-end check on the laptop — a one-epoch fit on a few dozen molecules plus one sample-and-decode. That is seconds of CPU and is explicitly allowed; everything heavier goes to the cluster as a job.

Artifacts flow cluster to git to laptop. `logs/`, `outputs/` and `*.pt` are gitignored and need `git add -f`; checkpoints run about 11 bytes per parameter, so a 4/128 checkpoint at roughly 12 MB is pushable and a 9/256 one at roughly 95 MB must not be, against GitHub's 100 MiB limit. *Corrected 2026-12-05:* measured, a 9/256 four-field checkpoint is 105.8 MB (12 bytes per parameter: weights and two Adam moments), above the limit (§28.9).

## 22. Comparison protocol against the Gumbel baseline

The point of this work is a paired comparison, so the design has to make exactly one thing differ — and then has to check that it did.

### 22.1 Preconditions, which silently invalidate everything if they fail

| # | Precondition | Pass criterion |
| --- | --- | --- |
| **C1** | **Coordinate-stream isolation.** The Fisher prior draws come from their own named stream, so a Fisher run and a Gumbel run at the same seed and batch size see bitwise identical times and coordinate noise, in training and in fixed-RNG validation | after one epoch the `coordinate` generator state is `torch.equal` to the Gumbel run's, and the draw order stays *time first, then coordinate noise*. **A test must assert the generator-state equality, not the loss equality** |
| **C2** | **Exactly `mask.sum() * K` draws per field.** Padding, the bond diagonal, the lower triangle and padded *width* consume none | generator-state equality against a flat draw of `M*K` |
| **C3** | **Padding is excluded, not merely zeroed** (§12.5: the zero vector is not a sphere point and the primitives return finite non-zero garbage on it) | states **and velocities** exactly `0` (`== 0`, not `allclose`) on padding, diagonal and invalid pairs, after the prior, after every step and at decoding |
| **C4** | **Guards are dtype-derived** (§12.5) | one test runs prior-to-decode in float32 and asserts finiteness; the non-finite guard counter is 0 |

§19 is the argument that C1 *can* hold; C1 is the check that it *does*.

### 22.2 What is held fixed, what varies, and the one invalid comparison

Held fixed: the full `EGNNConfig` including the chosen `num_layers`/`hidden_dim` and the recorded parameter count; the data and the provisional split with its hash (train `96,663` / validation `19,835` / test `12,930`); batch size 32 with the existing bucket limits and `drop_last=False`; AdamW at LR `1e-4` with 5% linear warmup then cosine decay to `1e-6`; the step budget of the chosen recipe; the root seed and every derived stream seed except the categorical one; the `coordinate` stream's draw order; the atom-count prior and its seed; the sampler step count at the **release value of 100**; 2,000 samples scored against 2,000 QM9 validation molecules; the loss weights and time weighting; and the entire evaluation code path, reference sets and noise ladder. *Amended 2026-12-01:* Fisher runs use upstream's weights `3 / 0.4 / 1 / 2` and `flowmol` time weighting (§10.4). The existing Gumbel baselines used `LossWeights` all `1.0` and no time weighting, so holding this fixed needs the matched Gumbel run of §26 item 15. *Revised 2026-12-01 (user):* holding the coordinate treatment fixed is mandatory, because the comparison is categorical-only. **Settled the same day as item 15 (c):** Fisher runs use Phase 5's weights (`1.0`) and no time weighting, so this row is held fixed against Phase 5 directly. The amendment above is superseded.

Varies: the categorical path class and its config only. Two deliberate non-variations:

- **There is no Fisher analogue of `init`, and none should be invented.** The `Dirichlet(1/2)` prior is dispersed by construction — measured per-draw mean `|p - 1/K|_inf` of `0.3580` (`K=5`) and `0.3852` (`K=3`) against the Gumbel start's `0.0222`, sixteen times further from the barycentre — and the barycentre is a measure-zero point of this prior, so starting there would be path-inconsistent. The diversity question that `init` existed to probe was answered in Phase 4.
- **The step count is not swept in the comparison run.** It is held at 100 there and swept once as an inference-time ablation (§23.2), because §14.5 shows Fisher's total variation is step-sensitive where the Gumbel path's was not.

> **I14. Per-field categorical losses are not comparable across paths.** The conditional law of the clean class given `x_t` differs between the two paths, so `L_atom` is a loss on a *different prediction problem with a different floor*: measured at uniform `t`, `0.5577` (Gumbel) against `0.2677` (Fisher) on the same toy. Compare each term only against **its own path's floor and context-free references**, reported as `term - floor` per `t` bin. Phase 5's I13 (unweighted per-field terms, never `total`) is necessary but **not sufficient** here. Cross-path decisions are made in sample space.

This corrects the natural reading of §10.3's table: the atom cross-entropy is computed by *identical code with an identical reduction*, which is what makes the objective a one-variable change, but that does **not** make the two numbers comparable as quality measures.

### 22.3 Metrics, denominators, and the Phase 4 baseline values

*Columns added 2026-11-27.* The B32_3M column is the original baseline and is kept as written. The two right-hand columns are the same-recipe baselines that F1 chose. They come from `outputs/phase4/coord_atom_L9H256_3M_eval.json` and `outputs/phase5/full_L9H256_B32_S93750_eval.json`: the same evaluation code, 2,000 samples, 100 steps, the same seeds and the same 35,978 sampled atoms, all on `cuda:0`. A coordinate + atom Fisher run pairs with the 9/256 column and a four-field run pairs with the Phase 5 column. **Pairing any 9/256 Fisher run with the B32_3M column is invalid** (R19). Read B32_3M's 8.1 s wall clock as a 4/128 number.

| Metric | Denominator / rule | Gumbel baseline, Phase 4 B32_3M (4/128), original | Phase 4 9/256, same recipe | Phase 5 9/256, four fields |
| --- | --- | --- | --- | --- |
| Validation coordinate MSE, fixed draws | per-molecule mean over 3 components and real atoms, then over 19,835 molecules | **1.031** (coordinate-only on identical `(t,z)`: 1.0751) | 0.9879 | **0.6738** |
| Validation atom cross-entropy, unweighted | same reduction, real atoms only | **0.3887**; references: own-state posterior 0.5250, marginal 1.1057; scale runs 0.375 / 0.371 | 0.3752 (same references) | 0.1701 (same references) |
| **Cross-entropy gap to its own path's floor** | `term - floor`, per `t` bin (10 bins) | the only legitimate cross-path loss comparison (I14) | not yet computed | not yet computed; charge and bond floors also owed (§1.2) |
| Share of the loss from `t < 1/2` | fraction of the term contributed by the lower half | should be ~1 for Fisher (§14.1); not meaningful for Gumbel | not meaningful | not meaningful |
| Atom-type total variation to train | all generated real atoms (~36k at 2,000 samples) | **0.059** | 0.051 | **0.017** |
| N / O frequency | same denominator | **0.032 / 0.044** (train 0.057 / 0.077) | 0.034 / 0.050 | 0.062 / 0.062 |
| Distinct compositions / excess over atom counts | 2,000 attempted | **366 / 345** (matched-count train reference 227 / 206) | 349 / 328 | 338 / 317 |
| Within-count modal share | per atom count, averaged | **0.211** (train reference 0.319) | 0.209 | 0.2445 |
| EDM atom stability | all real atoms of all attempted samples | **0.593** (QM9 0.993) | 0.743 | **0.910** |
| EDM molecule stability | 2,000 attempted | **0.000** (QM9 0.952); resolution 5e-4 | 0.0175 (SE ≈ 0.003) | **0.3915** (SE ≈ 0.011) |
| One fragment at 1.6 A, type-agnostic | 2,000 attempted | **0.545** (coordinate-only 0.535; QM9 1.000) | 0.850 | 0.935 |
| `H + N + F` count even | 2,000 attempted | **0.510** (QM9 1.000) | 0.539 | 0.708 |
| Effective coordinate sigma from the noise ladder | ladder recomputed on the reference set every run | **~0.08 A**; molecule stability needs `<= 0.02-0.03 A` | ≈ 0.057 (atom) / ≈ 0.07 A (molecule) | **≈ 0.033 / ≈ 0.035 A** |
| C-H inter-quartile width | contacts below 2.0 A | **0.229 A** (QM9 0.006 A) | 0.036 A | 0.020 A |
| H-O / H-N median distance | same | **1.721 / 1.116 A** (QM9 0.964 / 1.014) | 1.737 / 1.047 A | 0.984 / 1.019 A (H-O inter-quartile 1.007 A: bonded and non-bonded contacts mixed) |
| Pair-distance W1, Rg W1, geometry pass rate | 2,000 vs 2,000 | **0.026 / 0.017 / 0.982** | 0.041 / 0.032 / 0.999 | 0.092 / 0.079 / 0.999 (too compact: Rg −0.079 A, `PHASE5_PLAN.md` §16.7) |
| Feasibility-violation and infeasible-state rates | per `t` bin, label-free | **no Gumbel analogue** (§14.2) | — | — |
| Off-orthant events | count and most negative entry | **no Gumbel analogue** (§23.1) | — | — |
| Endpoint margin distribution, near-ties below 1e-3 | per field | **mean 0.421 / median 0.490**, 19 of 2,000 — but read §14.3 before reusing this for Fisher | mean 0.434 / median 0.497, 22 near-ties | atom mean 0.509 / median 0.522, 6 near-ties; charge 1, bond 0 |
| Sampler wall clock | 2,000 samples, 100 steps | **8.1 s** | 42.5 s | 44.4 s |

**Four-field baseline, the fields a coordinate + atom run cannot see** (Phase 5 9/256, `gumbel`, against the 5,000-molecule reference of the same report; [`PHASE5_PLAN.md`](PHASE5_PLAN.md) §16.3–16.6):

| Metric | Phase 5 baseline | Reference |
| --- | --- | --- |
| charge CE, unweighted (Gumbel path; not comparable across paths, I14) | 0.0171 | own-state posterior 0.0514, marginal 0.0879 |
| bond CE, all pairs / bonded pairs only (same caveat) | 0.0719 / 0.3569 | own-state posterior 0.2070, marginal 0.4417 |
| fixed-draw recall below `t = 0.5`: DOUBLE / TRIPLE / charge −1 / charge +1 | 0.50 / 0.54 / 0.54 / 0.67 | — |
| charge −1 / 0 / +1 | 0.0027 / 0.9825 / 0.0148 | 0.0037 / 0.9859 / 0.0104 |
| N⁺ per molecule; net-neutral molecules | 0.246; 0.7415 | 0.156; 0.822 |
| bonded only: SINGLE / DOUBLE / TRIPLE / AROMATIC | 0.912 / 0.019 / 0.007 / 0.063 | 0.905 / 0.033 / 0.015 / 0.047 |
| molecules with an aromatic / a triple bond | 0.221 / 0.122 | 0.161 / 0.247 |
| bonded pairs per molecule | 19.03 | 18.64 |
| bond head and distance-inferred graph identical | 0.6625 | 0.993 |
| distance-based stability, `charge_aware` / `permissive` (atom / molecule) | 0.898 / 0.2955; 0.948 / 0.5695 | 0.980 / 0.761; 0.992 / 0.898 |
| predicted-bond valence, `neutral` / `permissive` (molecule) | 0.5555 / 0.753 | 0.751 / 0.859 (true bonds) |
| coordinate MSE by `t` bin | `PHASE5_PLAN.md` §16.2, against 9/256 on the same draws | the mechanism check of §1.2 |
| `uniform` start (paper-faithful): charged atoms / aromatic bonds generated | 0 / 0 | — |

Every difference is reported with a **molecule-level bootstrap confidence interval** (1,000 resamples of the 2,000 molecules), because atom-level metrics are clustered within molecules and a naive binomial standard error overstates precision. A difference is real only if the paired 95% interval excludes zero.

**Never report `total`**: it is weight-dependent. Checkpoint selection *within* a run stays on the fixed-RNG validation `total`, which is correct and unaffected.

### 22.4 The synthetic recovery comparison, with measured prototype values

Before any GPU time, both paths are compared on the two toy problems the Gumbel path already recorded, with the same laws, the same estimator, the same 20,000 samples and the same step counts, through `scripts/verify_fisher_flow.py` reusing `SINGLE_LAW`, the correlated joint table and the step counts from `scripts/verify_gumbel_phase3.py`.

| Item | Value |
| --- | --- |
| **T1, single variable** | `K = 5`, `pi = [0.50, 0.35, 0.08, 0.05, 0.02]`, one variable |
| **T2, correlated variables** | 3 variables, `K = 3`, 27 configurations, the existing `correlated_joint_table()` with support concentrated on 5 of 27 |
| **Estimator** | `0.5 sum_c |p_hat(c) - p(c)|` over the **full joint** configuration table (5 cells for T1, 27 for T2), on the decoded `argmax` configuration — not per-variable marginals |
| **Samples / steps** | 20,000; `{25, 50, 100, 200}` plus `500` for Fisher, because its total variation moves with step count and the asymptote must be shown |
| **Seeds** | generation `manual_seed(0)`; path noise `seed + 10` (T1) and `seed + 20` (T2); MLP init `100`, training stream `101`, held-out `102`. Record all of them |
| **Trained denoiser** | the *same* MLP as the Gumbel script, so the MLP rows stay comparable across paths |

**The exact oracle posterior**, derived from the path definition. Writing `x_0 = cos(th) e_k + sin(th) u` in polar coordinates about the pole `e_k`, the geodesic maps `(th, u) -> ((1-t) th, u)` — the azimuth is unchanged and only the polar angle scales — and the uniform measure factorizes as `sin^{K-2}(th) dth dsigma(u)`, giving

```text
log p(k | x_t) = log pi_k + (K-2) [ log sin(th_k/(1-t)) - log sin(th_k) ] + const,
                 th_k = arccos(x_{t,k}),   and -inf unless th_k <= (1-t) pi/2.
```

Verified at 100,000 draws: `max |E[p(k|x_t)] - pi_k| = 0.0026` (T1) and `0.0018 / 0.0015 / 0.0016` (T2's three variables), i.e. at Monte-Carlo noise; posterior `argmax` accuracy `0.8845` and `0.9099`. **This oracle exists only for one-hot targets** — the polar factorization needs a vertex pole — so the smoothing ablation is MLP-only or needs quadrature. Say so in the test file rather than discovering it later. The off-support fallback must be declared and counted (§14.2).

**Monte-Carlo floor of the estimator**, without which no total variation can be read. Mean total variation of an i.i.d. sample from the true law, 400 replicates, against the normal approximation `0.5 sqrt(2/(pi n)) sum_c sqrt(p_c(1-p_c))`:

| Problem | `n = 4,096` | `n = 20,000` |
| --- | --- | --- |
| T1 (5 outcomes) | **0.0100** (approx 0.0100) | **0.0045** (approx 0.0045) |
| T2 (27 outcomes) | **0.0172** (approx 0.0172) | **0.0078** (approx 0.0078) |

So at 20,000 samples nothing below `~0.005` (T1) or `~0.008` (T2) is distinguishable from a perfect sampler, and the Gumbel record's `0.099` and `0.117` sit 22 and 15 times above their floors.

**Measured comparison.** Gumbel rows are the project record; **Fisher rows are a scratchpad prototype, not the implementation**, and the implementation's tests must reproduce them within Monte-Carlo noise.

T1, single variable, `K = 5` (floor `0.0045`):

| Path / denoiser | N=25 | N=50 | N=100 | N=200 | outcomes |
| --- | --- | --- | --- | --- | --- |
| Gumbel `init="uniform"`, oracle | 0.500 | 0.500 | 0.500 | 0.500 | 1 / 5 |
| Gumbel `init="gumbel"`, oracle | 0.095 | 0.098 | 0.099 | 0.099 | 5 / 5 |
| Gumbel `init="gumbel"`, trained MLP | 0.136 | 0.137 | 0.138 | 0.138 | 5 / 5 |
| **Fisher, velocity (a), oracle** | **0.0161** | **0.0086** | **0.0064** | **0.0054** | 5 / 5 |
| **Fisher, endpoint (b), oracle** | **0.0785** | **0.0751** | **0.0735** | **0.0734** | 5 / 5 |
| **Fisher, velocity (a), trained MLP** | **0.0159** | **0.0097** | **0.0085** | **0.0081** | 5 / 5 |
| **Fisher, endpoint (b), trained MLP** | **0.0837** | **0.0783** | **0.0756** | **0.0742** | 5 / 5 |

T2, three correlated variables, 27 outcomes (floor `0.0078`):

| Path / denoiser | N=25 | N=50 | N=100 | N=200 | outcomes |
| --- | --- | --- | --- | --- | --- |
| Gumbel `init="uniform"`, oracle | 0.598 | 0.598 | 0.598 | 0.598 | 1 / 27 |
| Gumbel `init="gumbel"`, oracle | 0.111 | 0.114 | 0.116 | 0.117 | 13 / 27 |
| Gumbel `init="gumbel"`, trained MLP | 0.139 | 0.134 | 0.132 | 0.131 | 20 / 27 |
| **Fisher, velocity (a), oracle** | **0.0686** | **0.0321** | **0.0172** | **0.0120** | 27 / 27 |
| **Fisher, endpoint (b), oracle** | **0.2054** | **0.1725** | **0.1588** | **0.1520** | 27 / 27 |
| Fisher, trained MLP | — | — | — | — | **run invalid, see below** |

The velocity parameterization reaches `1.2x` the floor on T1 and `1.5x` on T2, against the Gumbel baseline's `22x` and `15x`, and the trained MLP keeps almost all of it on T1 (`0.0081`, held-out cross-entropy `0.2722` against a Bayes floor of `0.2651`). The endpoint parameterization plateaus an order of magnitude higher and, on T2, **worse than the Gumbel baseline** (higher total variation, `0.1520` against `0.117`). §10.3 holds the mechanism and the resulting run order.

**One prototype cell is invalid and the reason is kept deliberately.** The T2 trained-MLP run produced `NaN` (held-out cross-entropy `nan`, collapse to 1 of 27 outcomes at total variation `0.5981` — a `NaN` artifact, not a path result). It is **not** the interpolant: over 2,000,000 draws, `min angle(x_0, x_1)` is `1.906e-02` (`K=5`) and `1.245e-03` (`K=3`), `P(angle < 1e-4) = 0`, and there were **zero** non-finite rows in either dtype. It is **not** optimizer divergence: a controlled float32 re-run of the identical recipe reached loss `0.2183` against a Bayes floor of `0.2003` with no non-finite step. What remains, and what the two runs differ in, is a guard constant — `clamp_min(1e-300)` underflowing to exactly `0.0` in float32. **Diagnosed to a dtype-dependent guard constant, not fully confirmed.** The transferable rule is C4 in §22.1.

### 22.5 The decision rule, fixed in advance

Thresholds are stated now, before any number exists, and each is judged against a bootstrap interval that must exclude the threshold.

| Outcome | Decision |
| --- | --- |
| **Fisher becomes the default** | on run 1 or run 2, *all* of: atom-type total variation to train `<= 0.040` (from `0.059`); N `>= 0.038` and O `>= 0.051` (within 1.5x of train); within-count modal share in `[0.25, 0.40]`, so diversity is not traded away; EDM atom stability not worse by more than `0.010`; paired validation coordinate MSE not worse by more than `0.005` |
| **Retained as a second, selectable path** | some of those improve and others regress, or the improvements sit inside the bootstrap interval. **This is the expected outcome and is not a failure** — it is the status the increasing-signal Gumbel variant already holds |
| **Abandoned** | runs 1 and 2 (run 2 only if (a) is ever started; §10.3, 2026-12-01) both regress on atom-type total variation *and* on diversity without improving stability; or the numerics cannot be made to pass in float32 at molecule scale; or the per-time diagnostics show the model learned only the `t > 1/2` half (cross-entropy gap to floor near zero above `1/2` and near `H(pi)` below it) |
| **Indistinguishable because coordinate precision dominates** | **the likeliest case.** If both paths' atom stability, molecule stability and ladder sigma agree within the bootstrap interval, then stability is *uninformative* about the categorical path, and the decision falls back — by this pre-commitment — to atom-type total variation, N/O frequencies, diversity, the per-`t` cross-entropy gap to each path's own floor, the §23.1 feasibility and off-orthant diagnostics, and cost per step. Writing this down now is the point; retrofitting it after the run is how an over-claim gets published |
| **Any molecule-stability or validity change** | report it, and attribute nothing to the categorical path without a mechanism (§3) |

*Superseded for run 1 by §22.5.1 (2026-12-01).* *Stale against the same-recipe baselines (added 2026-11-27).* The "becomes the default" thresholds above were written against B32_3M: total variation `<= 0.040` from `0.059`, N `>= 0.038`, O `>= 0.051`. The 9/256 baseline already scores 0.051 / 0.034 / 0.050, and Phase 5 scores 0.017 / 0.062 / 0.062, so Phase 5 **already meets every atom-type threshold**. As written, the rule would declare a four-field Fisher run the default without it improving anything. The "indistinguishable" row assumed molecule stability had no resolution. At four fields it does (0.3915, SE ≈ 0.011), and §1.2 names a mechanism by which the path can move it. The rule must therefore be re-set against the column the run pairs with **before** any Fisher number exists. That decision belongs to F0 and C-e, and §26 item 14 carries a proposal. The table above stays as the record of what was pre-committed against B32_3M.

### 22.5.1 Thresholds for run 1, fixed 2026-12-01 (before any Fisher number exists)

**Paired comparator:** Phase 5 `checkpoints/joint/full_L9H256_B32_S93750` evaluated with `init = gumbel` (§17.4.6), same 2,000 samples, 100 steps and seeds. Values in the `Phase 5` column are the measured ones of §22.3. The `QM9` column is the reference from the same report. This section replaces the B32_3M thresholds of the table above and implements §26 item 14.

**A. Improvement. Fisher "becomes the default" only if ALL of these hold, each with the paired molecule-level 95 % bootstrap interval excluding the threshold:**

| Metric | Phase 5 | QM9 | Threshold |
| --- | --- | --- | --- |
| Bonded-only DOUBLE share | 0.019 | 0.033 | `>= 0.022` |
| Bonded-only TRIPLE share | 0.007 | 0.015 | `>= 0.010` |
| Molecules with a triple bond | 0.122 | 0.247 | `>= 0.165` |
| N+ per molecule | 0.246 | 0.156 | `<= 0.234` (within 1.5x of QM9) |

**B. No regression. ALL of these must hold, each against Phase 5 and judged on the paired interval:**

| Metric | Phase 5 | Threshold |
| --- | --- | --- |
| Atom-type total variation to train | 0.017 | `<= 0.025` |
| EDM molecule stability | 0.3915 | not worse by more than `0.02` |
| EDM atom stability | 0.910 | not worse by more than `0.010` |
| Paired validation coordinate MSE (fixed draws) | 0.6738 | not worse by more than `0.005` |
| Within-count modal share | 0.2445 | in `[0.20, 0.40]` |
| Molecules with an aromatic bond | 0.221 (QM9 0.161) | not farther from QM9 than Phase 5: `|x - 0.161| <= 0.060`. Prevents winning triple bonds by overshooting aromatic ones |
| Radius of gyration, mean difference to the reference | -0.079 A | not worse than `-0.079 A` (Phase 5's "too compact" flaw must not grow) |

**C. Outcome rows.**
- **Fisher becomes the default:** all of A and all of B.
- **Retained as a second, selectable path:** some of A hold, or the changes sit inside the bootstrap interval, with B intact. This is the expected outcome and is not a failure.
- **Abandoned:** any B threshold fails *and* no A threshold holds, or the numerics cannot be made to pass in float32 at molecule scale, or the per-`t` diagnostics show the model learned only the `t > 1/2` half (cross-entropy gap to floor near zero above `1/2` and near the context-free value below it).
- **A B-failure with an A-success** is reported as a trade-off and resolved by the user, not by this rule.
- **Molecule stability or validity change:** reported, and attributed to the categorical path only with the per-`t` coordinate-loss evidence of §1.2 item 1 (§22.6).

**D. Reading limits.**
- One training run per path is one seed. The paired bootstrap covers sampling noise over the 2,000 molecules, **not training noise**, and the results document must say so.
- The molecule-stability margin (`0.02`) is about 2 SE of the paired estimate (SE about 0.011). It is deliberately loose, so a null result is not read as a regression.
- Per-field cross-entropy is never a threshold (I14). All thresholds are in sample space.
- Rare-class counts (DOUBLE, TRIPLE, N+) are small. Report them with the interval, not as bare means.
- These numbers are frozen. Changing one after a Fisher number exists voids the pre-commitment, and the change must be recorded as such.

### 22.6 What a Fisher run may not claim

- **Not a fix for molecule stability.** The `sigma ~= 0.08 A` ladder rung is reached with perfect atom types and zero bond information, and the step sweep from 100 to 1,000 was flat. A Fisher run reporting molecule stability `0.000` has reported the geometry, not the path. *Qualified 2026-11-27 (§1.2):* this holds for a coordinate + atom run. At four fields, a stability difference against Phase 5 is admissible as a path effect **only** with the per-`t` coordinate-loss evidence of §1.2 item 1 beside it.
- **Not a reproduction of the paper's QM9 numbers** (`98.6 / 95.3 / 88.2`): different backbone, no charges or bonds before Phase 5, no RDKit before Phase 6, unverified split provenance, a small fraction of the usual training budget.
- **Not a comparison against the paper's Gaussian-prior / endpoint / cosine SimplexFlow variant**, which the paper itself reports as substantially better. Until that variant is implemented, "Fisher-Flow was worse" is a statement about the path *this plan* implements.
- **Nothing about charges or bonds**, which are untouched before Phase 5, and nothing about chemical validity before the decoder gates. *Updated 2026-11-27:* Phase 5 exists, so a four-field run may report charge and bond results against the four-field table of §22.3. The validity part stands until Phase 6's G6 and G8 pass, and G8 is not met by the Gumbel baseline either (charge-aware atom stability 0.898).
- **No "better path" claim from a raw per-field cross-entropy comparison** (I14).
- **No cross-parameterization loss comparison** between (a) and (b) (§10.3).
- **Not "the paper's headline configuration"** while OT coupling is off by default (§11.3).
- **No novelty or priority claim** for the §22.4 oracle posterior, which was derived here from the path definition and has not been checked against the literature.

## 23. Diagnostics, and ablations

### 23.1 Diagnostics to log on every run

| Name | Definition | Why it would move |
| --- | --- | --- |
| **Per-field term by `t` bin, with its floor** | 10 equal bins; log the term and `term - floor`, the floor being 0 above `t = 1/2` unsmoothed and above `t*` smoothed | the only honest reading of a Fisher plateau (I14). A term that looks converged overall can be entirely explained by the free upper half |
| **Share of the loss from `t < 1/2`** | fraction of the term contributed by the lower half | should be ~1. If not, the model is failing where the problem is trivial, which is a bug rather than a capacity limit |
| **Feasibility-violation rate** | fraction of variables whose predicted `argmax` has `arccos(x_{t,k}) > (1-t) pi/2`, by `t` bin. **Label-free, so it runs on generated samples** | the network predicts a class the current state cannot have come from: miscalibration, a schedule mismatch, or an off-support state |
| **Infeasible-state rate** | fraction of (variable, step) evaluations with *no* feasible class | the trajectory left the path's support, where training gave no signal. Oracle reference: `0.00570` at 100 steps, `0.02205` at 25 (§14.2) |
| **Off-orthant events** | count of steps where any entry of `x` goes negative, plus the most negative entry | **silent by construction**, since `p = x^2` is still a valid probability vector, so it must be counted. Measured `0` (oracle), `215` (velocity MLP), `8,055` (endpoint MLP) at 100 steps, and `11.6%` of variables at `dt = 0.01` for a larger-magnitude field: the rate is denoiser-dependent, which is the point |
| **Off-sphere drift** | `max | ||x|| - 1 |` before re-normalization, per step | integration error accumulating; the tangent projection is only correct for a normalized `x` |
| **Tangency residual after projection** | `max |<x_t, v_theta>|` on *network* outputs, by `t` bin | the M4b regression guard, and it grows with `t`: `6.4e-07` at `t = 0.5` but `3.7e-05` at `t = 0.99`, so a flat `1e-6` assertion fails there (§12.5) |
| **`arccos` clamp activations** | count per run per field | expected non-zero — `20.6%` of identical-point float64 dot products and `6.7%` of float32 ones exceed 1 — so only the trend is informative |
| **`max |logit|` by `t` bin** | per field | the zero floor leaves logits unbounded (§14.3); a rise toward float32 overflow is the early warning |
| **Non-finite guard counter** | states or velocities replaced or rejected, per call site | must stay 0; a non-zero count with a passing loss is the §22.4 failure mode |
| **Trajectory straightness** | `sum_n ||step_n||` divided by the geodesic distance between the trajectory's own endpoints | `1.0` for a single geodesic. The direct measurement of the OT claim, reported at several step counts rather than asserted |
| **Step-count sensitivity** | the same metrics at `{25, 100, 200, 500}` | Fisher's toy total variation moves with step count where the Gumbel path's did not, so the release step count must be re-examined on molecules |
| **Endpoint state summary** | `max p`, margin quantiles, near-ties below `1e-3` | keep it, **labelled as a logit-scale proxy rather than sampler health** (§14.3) |
| **Decode agreement** | fraction where the decoded class equals `argmax(last logits)` | must be `1.000` under `kappa = t`; a deviation means the coefficient clamp or re-normalization fired |
| **`alpha` statistics per batch** | mean and max source-to-target geodesic angle | a prior or smoothing misconfiguration; `max alpha <= pi/2` is structural |
| **Prior draw count** | draws consumed against `mask.sum() * K` | a padding or masking regression in the RNG contract (C2) |
| **OT assignment cost and self-assignment fraction** | when coupling is on, per batch | the coupling does nothing if self-assignment is high, and relabels the batch if the target class changes often (§11.3) |
| **Gradient-noise ratio** | `tr(Cov(g)) / ||E g||^2` from several independent minibatches **at a fixed checkpoint** | the only honest way to claim OT or a schedule reduced gradient variance; measured at a fixed checkpoint, otherwise it is confounded with training progress |
| **Wall clock** | per training step, and per 2,000 samples | the baseline is `8.1 s` per 2,000 samples at 100 steps; a large regression is a reason to prefer the baseline independently of quality |

### 23.2 Ablations

Defaults are the baseline, one group changes at a time, selection on validation data only. The split below is what makes the programme affordable.

**Reportable from a single trained checkpoint** (inference-time choices, reported as a set, never selected silently):

| Ablation | Values and notes |
| --- | --- |
| **Inference field** | (a)'s map-then-mix marginal field against (b)'s Eq. 28 endpoint field, on the *same* checkpoint's logits. **The cheapest test of the §22.4 finding on molecules; run this first** |
| Step count | `{25, 50, 100, 200, 500}`, reported as a curve, not a chosen value (§14.5) |
| Decoder | `argmax(p_1)` and sampling `k ~ p_1`. State explicitly that under (b) `argmax(p_1)` **is** `argmax` of the network posterior at the last queried time (§14.3), rather than presenting three independent options |
| Inference time schedule | identity against cosine, **labelled as a deliberate train/inference mismatch** since the network was trained at one schedule. On the toys cosine did not rescue (b): `0.0735` (T1) and `0.1549` (T2) at `N = 200`. The `coefficient_clamp` guard applies |
| Off-support policy | allow / reflect by `|.|` / project into the nearest cap, with activation counts. On the toy oracle this moved near-ties from `1.0e-2` to exactly 0 and left total variation unchanged to four decimals, so it is cosmetic *there*; whether it is cosmetic on molecules is open |
| Orthant policy | `project` against `none`, as a diagnostic to see what the repair was hiding |

**Requires retraining**, ordered by expected value rather than paper order:

1. **Parameterization**, (b) endpoint against (a) velocity. The toys say this is the dominant axis. (a) changes the head and the loss, so its run is a **two-variable** change against Gumbel and must also be reported against the (b) run. *Deferred 2026-12-01:* the endpoint method is the implementation (§10.3), so this ablation needs a new decision before it runs.
2. **Source prior and time schedule together**, as the paper's own admission directs: the Gaussian-prior / endpoint / cosine variant it reports as substantially better is a *group*, and treating it as three independent switches wastes three jobs.
3. ~~**Smoothing `eps`**~~ **Not implemented (decided 2026-12-01); a remedy only, §8.** Were it ever run, the values would be `{1e-3, 1e-2, 0.05}` against the unsmoothed run. The effect is quantified in advance — it moves the identifiability threshold to `0.5201 / 0.5638 / 0.6436` (§14.1) — so it buys a narrow band of gradient signal. No exact oracle exists for `eps > 0`.
4. **OT coupling on/off**, per-molecule scope only. Pre-measured so the result can be read: squared-geodesic cost `1.4962 -> 0.8687` (`41.9%`) at `B = 64`, `1.4550 -> 0.8424` (`42.1%`) at `B = 256`, `1.4489 -> 0.8298` (`42.7%`) at `B = 1024`. The reduction is large and nearly batch-size independent; **whether it buys anything is decided by the gradient-noise ratio and the straightness metric, measured, not assumed.**
5. **`t` sampling distribution**, uniform against biased toward `t < 1/2`, motivated directly by §14.1.

## 24. Risks and open questions

| # | Risk | Severity | Detection |
| --- | --- | --- | --- |
| R1 | **The endpoint parameterization is biased**, and it is the one that reuses the existing heads and loss: T1 plateau `0.0734` against velocity's `0.0054`; T2 `0.1520`, **worse than Gumbel's `0.117`** | **High** | §22.4's toy table, before any cluster time; then the inference-field ablation on one checkpoint |
| R2 | **Trajectories leave the path's support**, where the network has no training signal: `0.57%` of variable-steps at 100 steps, `2.2%` at 25 | **High** | the infeasible-state and feasibility-violation counters, by `t` decile, since the rate starts at `t ~= 0.4` |
| R3 | **Off-orthant exits are silent** — `p = x^2` stays a valid probability vector, so nothing fails. Rates span `0` to `8,055` events across three denoisers | **High** | the off-orthant counter with its most-negative entry, treated like `SIMPLEXPROJ` activations, under a declared policy |
| R4 | **Padding breaks the invariants**: the zero vector is not a sphere point and the primitives return finite garbage on it (`log_0(e_k) = (pi/2) e_k`, a non-zero velocity on a padded slot) | **High** | C3's exact-zero assertions on states *and* velocities; mask-selected flat computation |
| R5 | **float32 guards written as float64 literals vanish.** `clamp_min(1e-300)` is exactly `0.0` in float32; this invalidated one prototype run | **High** | C4: guards from `torch.finfo(dtype)`, one float32 prior-to-decode finiteness test, a non-finite guard counter |
| R6 | **The naive `log/(1-t)` field is used somewhere by accident** | **High** | M5's constant-speed assertion up to `t = 1 - 1e-6`; float64 does not rescue it (M6b) |
| R7 | **A clamped inner product is reused in the projection** | **High** | the M4b regression guard; tangency error `1.000`, not a small number |
| R8 | **Per-variable OT is enabled by someone reading §3.4 literally** | **High** | the implementation refuses `scope: "variable"`; M23's `78%` relabelling measurement in the error message |
| R9 | **`gumbel_path_config` is renamed for tidiness** | **High** | §18.3; the both-directions resume-refusal test. It would break the in-flight scale runs |
| R10 | **A new EGNN head is instantiated unconditionally for (a)** | **High** | the flag defaults to `False`; load an existing Phase 4 checkpoint in a test |
| R11 | **An improvement is read as a validity improvement** — the project's existing trap | **High** | §3 and §22.6, reproduced verbatim in the results document |
| R12 | **Per-field cross-entropy is compared across paths** and a lower Fisher number read as better, when the floors are `0.2677` against `0.5577` | **Medium** | I14; report `term - floor` per `t` bin; refuse the raw comparison in review |
| R13 | **The Gumbel tangency tolerance does not transfer**, and fails at `t = 0.99` on correct code | **Medium** | `t`-binned tangency logging; a relative or `t`-dependent tolerance declared from the measured ladder |
| R14 | **Unbounded logits** where the floor is exactly zero; `max |logit|` reached `65.8` and was still rising | **Medium** | `max |logit|` by `t` bin; the configured clamp, measured to cost ~nothing |
| R15 | **Half the training budget is spent where the answer is readable off the input** (`t > 1/2`) | **Medium** | per-`t`-bin losses and the lower-half loss share; the `t`-distribution ablation |
| R16 | **A schedule other than identity overshoots the target** (`1.9998` on the last step) | **Medium** | `max_step_coefficient <= 1` after clamping (M10) |
| R17 | **The comparison is uninterpretable because coordinate precision dominates** — the most likely outcome | **Medium** (to the *conclusion*, not the code) | §22.5's pre-committed fallback; the noise ladder recomputed every run |
| R18 | **The Tier-4 oracle's off-support fallback is undeclared**, so the toy total variation depends on an unwritten choice | **Medium** | both fallbacks reported side by side; measured as total-variation-neutral but near-tie-decisive |
| R19 | **The Fisher run uses a different recipe than the Phase 4 baseline**, voiding the pairing | **Medium** | the job header states the constraint; the F4 gate checks the coordinate term matches bitwise at step 0 |
| R20 | **A null result is read as a failure of the path** | **Medium** | §22.5's decision rule, fixed in advance |
| R21 | **The endpoint-margin diagnostic is carried over by habit** and reads as perfect (margin exactly `1.0000` on every sample) because logits saturate | **Low-Medium** | §14.3; report it labelled as a logit-scale proxy, with feasibility and off-orthant counts as its replacements |
| R22 | **No exact oracle for smoothed targets**, so the smoothing remedy of §8, if ever used, has no exact reference. Not live while no smoothing is implemented | **Low** | stated in the test file; MLP-only rows, or quadrature |
| R23 | **Charges (`K=3`) and bonds (88% `NO_BOND`) are unexercised**, and the `K=3` prior sits much closer to the vertices | **Low now, High at Phase 5** | repeat the recovery toys at `K=3` and on bond-shaped tensors, as Phase 5 already requires for Gumbel |
| R24 | **Cost regression**: (a) adds `K` log maps per step per variable | **Low** | per-step and per-2,000-sample wall clock against the `8.1 s` baseline |
| R25 | **Over-claiming against the paper**, whose numbers come with a different backbone, bonds, budget and split, and which reports a *different* variant as better | **Low technically, High reputationally** | §22.6 in the results document; no paper-comparison row in any headline table |
| R26 | **The prior's boundary mass breaks a later simplex-side rewrite** | Low, deferred | M16 predicts the rate |
| R27 | **`outputs/` is gitignored**, so a results JSON is not recoverable from a fresh clone | Low | the same unresolved decision as the Gumbel and Phase 5 records (§26) |

*Re-graded 2026-11-27, after Phase 5:*
- **R23** is now **High**: Phase 5 exists, and §26 item 13 proposes that run 1 cover charges and bonds.
- **R17** applies only to a coordinate + atom run. At four fields the baseline has stability resolution.
- **R19** now has a concrete trap: two Gumbel baselines exist at different recipes, and B32_3M must not be paired with a 9/256 Fisher run.
- **New R28 (Medium):** the §22.5 thresholds, written against B32_3M, are already met by the same-recipe Gumbel baseline. Applied unchanged, they would make Fisher the default without any improvement. Detection: §26 item 14 must be settled before C-e.

Open questions that are not yet decisions: whether a closed-form analogue of the Gumbel path's exact-posterior reference exists for this path on *molecular* states (the §22.4 oracle is for the context-free toy), which is what `scripts/evaluate_joint.py`'s `own_state_posterior` would need; and whether the per-molecule OT cost should be normalized by variable count or restricted to within-count groups (§11.3), which the paper does not address.

### 24.1 Acceptance checklist

- The §22.1 preconditions pass with **measured values recorded, not only pass/fail**: generator-state equality against the Gumbel run, exact `mask.sum() * K` draw counts, exact-zero states *and velocities* on padding, diagonal and invalid pairs.
- Part A's numerics table (§15) is reproduced in the test suite, including the three negative guards M4b, M10 and M23.
- Bond states are **bitwise** symmetric after the prior, after every map or projection and at decoding; one prior draw per canonical `i < j` pair.
- Every numerical guard derives from `torch.finfo(dtype)`; one test runs prior-to-decode entirely in float32 and asserts finiteness; the non-finite guard counter is 0.
- Tangency is asserted with a relative (or `t`-dependent) tolerance justified by the measured ladder, and **exercised at `t = 0.99`**, not only at `t = 0.5`.
- `to_sphere` / `to_simplex` round-trip to M1, are exactly zero outside the mask, and reject negative input rather than clamping.
- The interpolant hits both endpoints to M3, stays on the unit sphere to M20, stays in the orthant to M12, and is never an exact one-hot before `t = 1`.
- The conditional field has constant speed `alpha` at every `t` up to `1 - 1e-6` (M5), is tangent within tolerance, and agrees with central differences in float64.
- The Appendix-B simplex-side forms agree with the sphere route to `1e-12` (M-B) and are used nowhere on the working path.
- The prior consumes exactly `mask.sum() * K` draws, is unaffected by padded width, matches `Dirichlet(1/2)` moments to M7/M26, and is bitwise reproducible from a seed.
- The exact oracle of §22.4 is implemented as a test-only reference, passes its own consistency check (`max |E[p(k|x_t)] - pi_k| <= 0.005`; measured `0.0026` / `0.0018`), and **declares, counts and reports its off-support fallback for both choices**.
- Tier 4 reproduces the §22.4 prototype values within Monte-Carlo noise of the floors (`0.0045` / `0.0078`), with the Gumbel columns side by side in the same table.
- The per-`t` floors of §14.4 are reproduced and reported, and the identifiability threshold at `t = 1/2` (and `t*` under smoothing) is asserted by test.
- Every sampler step re-normalizes, counts orthant activations above the declared tolerance, asserts the mask and bond-mirror invariants, and applies a step coefficient of at most 1 under every schedule.
- The decoded class equals `argmax(last logits)` under `kappa = t`, and the endpoint margin is reported as a **distribution** with near-ties counted — and **labelled as a logit-scale proxy**.
- The `coordinate` stream's draws are bitwise identical to the Phase 4 Gumbel path's at the same seed, asserted by a test on the generator state.
- Every run logs the full §23.1 diagnostic set, including the feasibility-violation rate, the infeasible-state rate, off-orthant events and `max |logit|` by `t` bin.
- The full path config is serialized into every checkpoint and manifest, and a resume refuses a changed config **by field name**.
- Cross-run comparisons use unweighted per-field terms (I13); cross-**path** comparisons use `term - floor` per `t` bin (I14); no table reports `total` across runs.
- 150 of the 151 existing tests pass unchanged, and the one amendment is recorded (§20.3). *Baseline moved and re-measured 2026-12-01:* 209 of 210 unchanged, with `test_stream_seeds_are_distinct` extended to seven keys (§17.4.4).
- The §22.5 decision rule and the §22.6 claim limits are in the results document **before** its numbers are filled in.
- Real QM9 molecules score near the ceiling on every newly introduced metric before a single generated sample is scored with it.

## 25. Sequencing and gates

| Gate | What must be true | Blocks |
| --- | --- | --- |
| **G0** (inherited) | the Phase 4 `EVAL_ONLY=1` overfit re-score says the path, objective and sampler are sound — late-`t` coordinate loss well below `0.623` (`t in [0.8,0.9)`) and `0.453` (`[0.9,1)`), stability near the 256-molecule subset reference `0.989 / 0.961` | **all implementation work**, as it does for Phase 5. A second categorical path on an unvalidated sampler is worth less than Phase 5's two extra fields |
| **F0** | the path specification (§5-§14, §17.4) is accepted and the §10.3 decision is agreed. **Cleared 2026-12-01 (user)** | ~~implementation~~ nothing further |
| **F1** (inherited) | the Phase 4 recipe is chosen | the Fisher **training run**, not the code: without a same-recipe baseline the §22 pairing has nothing to pair against |
| **C-a** | the §22.1 preconditions C1-C4 pass and §15 is reproduced in the test suite | any toy run; a failing stream isolation makes every §22 number meaningless |
| **F2** | 150 existing tests unchanged, the amended one, §20.1-20.2 passing, and the tiny end-to-end smoke check | cluster submission |
| **C-b** | Tier 4 reproduces the §22.4 table and the §14.4 floors | cluster submission. The toys cost seconds and have already decided the parameterization question once |
| **C-c** | the single-checkpoint inference-field ablation has been run | ~~the choice of which parameterization gets run 1's GPU time~~ *Moot since 2026-12-01:* the parameterization is decided (endpoint). The ablation now runs on run 1's checkpoint and blocks nothing |
| **F4** | ~~the coordinate validation term matches the Gumbel baseline **bitwise at step 0** and within noise thereafter~~ *Corrected 2026-12-01:* the coordinate **draws** match the paired Gumbel run bitwise: the `coordinate` generator state, `coords_t` and `coord_target` on the fixed validation draws, and the initial parameters. The coordinate *loss* cannot match, even at step 0, because the EGNN also reads the categorical state and that state differs by construction. This is C1's rule, "generator state, not loss" (§17.4.8) | reporting any number |
| **C-d** | real QM9 molecules score near the ceiling on every metric newly introduced here (feasibility is vacuous on real molecules; stability and distance metrics already have their QM9 rows) | scoring any generated sample with a new metric |
| **C-e** | the §22.5 decision rule and §22.6 claim limits are written into the results document | filling in that document's numbers |
| **G6 / G8** (inherited) | decoder correctness on real molecules; a checkpoint worth measuring (charge-aware atom stability `>~ 0.95`, equivalently `sigma <~ 0.03 A`) | any headline validity number, and any reading of validity as a model result rather than a geometry result |

**Gate status, 2026-11-27.**
- **G0:** clear, on `PHASE4_SAMPLE_QUALITY.md` §11's reading. The row's literal thresholds were not met (§1.2).
- **F1:** settled, 9/256 at 93,750 steps.
- **Phase 5 coverage:** exists, and is trained and scored.
- **F0: cleared 2026-12-01** (acceptance, including §26 items 13 and 14). What is open now is the work behind the stage gates C-a, C-b, F2, F4 and C-e.
- **Inherited:** G8 is not met by the Gumbel baseline (charge-aware atom stability 0.898).

Implementation order, each step independently testable: the path module (§17.1) → the `base.py` prior → the joint path → the objective → the trainer seeds → the sampler → the scripts → the jobs. Parameterization (a) is deferred and not implemented (§10.3, decided 2026-12-01). Charges and bonds come after Phase 5 exists for the Gumbel path, so the two paths are always compared at equal field coverage. *Superseded for run 1 (2026-12-01):* Phase 5 exists and run 1 is four-field, so the order is §17.4.9's.

## 26. Open items needing a decision

1. ~~**Run order and parameterization scope.** §10.3 pre-commits to (b) as run 1 for comparison cleanliness, the free inference-field ablation before it, and (a) as run 2. The alternative is to go straight to (a) on the toy evidence and accept a two-variable comparison against Gumbel. Recommendation: **the pre-committed order**, because it keeps one clean one-variable run on the record.~~ **Settled 2026-12-01 (user):** the training method is the endpoint parameterization (b). (a) is deferred, not run 2 (§10.3).
2. **Network input: `simplex` (`p = s^2`) or `sphere` (`s`)?** Recommendation: **`simplex`**, to keep the Phase 4 input semantics identical. Recorded in the checkpoint either way.
3. ~~**Smoothing `eps`.** Recommendation: `1e-3`, with `0` retained as the literal-Algorithm-1 baseline.~~ **Settled 2026-12-01 (user): no smoothing.** `eps = 0`, the literal Algorithm 1. Smoothing is recorded in §8 only as a possible remedy.
4. **Orthant and off-support policies.** Both are first-class sampler decisions, not rounding cleanup (§14.2, §23.1). Recommendation: **`project` for both**, counted and reported, with `none` available as a diagnostic.
5. **Logit clamp.** Recommendation: **`+-15`**, measured to cost essentially nothing while the zero floor leaves logits otherwise unbounded (§14.3).
6. **Stream name and seed offsets.** Recommendation: `fisher`, with offsets distinct from the existing four and from Phase 5's proposed ones. Effectively one-way, since the layout is recorded in `rng_state` and `training_config`. *Taken as of 2026-11-27:* training `+101 / +211 / +307 / +401 / +601 / +701`, validation `+503 / +607 / +709` (§17.3).
7. ~~**The stream-seed test amendment** (§20.3). Accept the two-assertion edit, or keep `training_stream_seeds()` two-keyed and thread the seed in another way (recommended against). The same fork applies to Phase 5 and should be settled once for both.~~ **Settled by Phase 5:** the dict was extended and kept as exact equality. Fisher extends it to five keys.
8. **OT coupling: implement at all?** Per-variable is incoherent (`78%` relabelling); per-molecule cuts the cost by `~42%` at every batch size but has three issues the paper is silent on. Recommendation: **implement molecule-scope, off by default**, and state that the baseline is therefore not the paper's headline instantiation.
9. **`t` sampling distribution.** Uniform wastes half the batch on a solved problem (§14.1). Recommendation: keep **uniform** for the comparison run, since the baseline used it, and treat a biased `t` as a retraining ablation.
10. **The `own_state_posterior` reference** has no molecular Fisher analogue in hand. Recommendation: **omit it for Fisher checkpoints**; do not substitute a different reference under the same name.
11. **Confirm the claim boundary** of §3 and §22.6.
12. **`outputs/` is gitignored**, so a results JSON is not recoverable from a fresh clone — the same unresolved decision as the Gumbel and Phase 5 records.
13. **New, 2026-11-27: the field coverage of run 1.** Options:
    - **(a)** Keep the original staging. Run 1 is coordinate + atom against Phase 4 9/256, and four fields follow.
    - **(b)** Make run 1 four-field against Phase 5 run 1, with the coordinate + atom run optional.

    Both are one-variable path comparisons at equal coverage, and both cost one 93,750-step 9/256 run. Against (a): its baseline has molecule stability 0.0175, which cannot separate the paths, and every categorical weakness the Gumbel path now shows is in charges and bonds (§1.2 item 2). Against (b): more code must pass before the first submission, namely the `K = 3` and bond-shaped toy tiers (R23) and the charge and bond I14 floors. Each of those is CPU-minutes. **Recommendation: (b).** The path module is per field by construction (§2 item 2), so (b) adds tests, not architecture. The parameterization order of §10.3 applies unchanged within (b).
    **Settled 2026-12-01 (user): (b).** Run 1 is four-field against Phase 5, specified in §17.4.
14. **New, 2026-11-27: re-set §22.5's thresholds** against the paired column, before any Fisher number exists (R28). *Proposal, not adopted*, for a four-field run against Phase 5. **Fisher becomes the default** only if all of these hold:
    - bonded-only DOUBLE `>= 0.022` and TRIPLE `>= 0.010`, which is within 1.5x of train (0.033 / 0.015; Phase 5 scores 0.019 / 0.007);
    - molecules with a triple bond `>= 0.165`, within 1.5x of 0.247 (Phase 5 scores 0.122);
    - N⁺ per molecule within 1.5x of the reference 0.156 (Phase 5 scores 0.246);

    and nothing regresses beyond the paired bootstrap interval or these margins:
    - atom-type total variation `<= 0.025`;
    - molecule stability not worse by more than 0.02;
    - atom stability not worse by more than 0.010;
    - paired coordinate MSE not worse by more than 0.005;
    - within-count modal share in `[0.20, 0.40]`.

    The "retained" and "abandoned" rows keep their structure. Recommendation: adopt this form. The exact numbers are the user's call, and they must be fixed before the run.

    **Settled 2026-12-01 (user):** adopted and written as **§22.5.1**, with two additions: an aromatic-bond rule and a radius-of-gyration rule, since Phase 5 overshoots aromatic bonds and is too compact. The N+ threshold is `<= 0.234`.
15. **New, 2026-12-01: pairing under upstream's loss settings.** §10.4 adopts upstream's loss weights and time weighting for Fisher runs. The existing Gumbel baselines (Phase 4 9/256 and Phase 5) used weights `1.0` and no time weighting, so against them a Fisher run changes three things. Options:
    - **(a)** Train a matched Gumbel baseline at the same recipe with `--coord-weight 3 --atom-weight 0.4 --charge-weight 1 --bond-weight 2 --time-weighting flowmol`. That is one more 93,750-step 9/256 cluster run, and the code supports it today.
    - ~~**(b)** Compare against the existing baselines and label the result a three-variable change.~~ *Ruled out 2026-12-01 (user):* the comparison must differ in the categorical path only.
    - **(c)**, added 2026-12-01: run Fisher at **Phase 5's loss settings**, that is all weights `1.0` and no time weighting. Phase 5 is then the exact paired baseline. The coordinate objective is the same as Phase 5's term for term, and no extra Gumbel run is needed. It departs from upstream's loss, which §10.4 adopted.

    ~~Recommendation: **(a)**, because every pre-committed reading in §22 assumes one variable.~~ *Revised 2026-12-01:* **(a)** and **(c)** both keep the coordinates identical between the arms, so both give a categorical-only comparison. They differ in cost and in how they read:
    - **(c)** needs no extra run, and Phase 5 becomes the direct baseline.
    - **(a)** keeps upstream's loss, at the cost of one more cluster run. Its `flowmol` weighting also affects the two paths unequally: 79 % of the weight falls on `t > 1/2`, where the Fisher cross-entropy floor is 0 and the Gumbel floor is flat.

    **Recommendation: (c).** Still open under (a) only: the coordinate frame (§10.4 item 1), which must be the same in both arms. The §22.5 thresholds (item 14) are set against Phase 5 under (c), or against the matched baseline under (a).

    **Settled 2026-12-01 (user): (c).** Fisher runs use all weights `1.0` and no time weighting, and Phase 5 (`checkpoints/joint/full_L9H256_B32_S93750`) is the paired baseline. No matched Gumbel run is needed. The coordinate frame question does not arise. Item 14's thresholds are therefore set against Phase 5, which resolves the item 14 / item 15 conflict, but their exact values are still the user's call.

## 27. References and provenance

- **The paper.** Davis, Kessler, Petrache, Ceylan, Bronstein, Bose, *Fisher Flow Matching for Generative Modeling over Discrete Data*, NeurIPS 2024, [arXiv:2405.14664v4](https://arxiv.org/abs/2405.14664) (30 Oct 2024). Local copy `PDF papers/3.2.Fisher.pdf`. Released code is at `github.com/olsdavis/fisher-flow`; it was **not consulted** for this plan, which follows the paper text. Any later comparison against that repository is a separate record.
- **Extraction caveat.** No PDF text tooling exists in this environment (`pdftotext`, `pdftoppm`, `mutool`, `qpdf` all absent; Spotlight had no indexed text; no `pypdf`). The paper was read through a purpose-written extractor, so **prose is reliable and mathematical notation is not**: greek letters, sub- and superscripts and some operators did not survive. Every equation in this plan was therefore reconstructed from the surrounding prose and **verified numerically** (§6.3, §15) rather than transcribed. Equation numbers are cited as the paper prints them; where a symbol is unrecoverable it is named in words and marked.
- **Theory cited but not implemented.** Proposition 1 (§3.3) shows that KL-Wasserstein natural-gradient descent approximates the gradient flow under the Fisher-Rao-induced metric, which is the paper's justification for the metric choice. Proposition 2 (§3.4) gives existence, uniqueness and the Wasserstein-geodesic identification behind OT coupling. Appendix E.1 compares the construction against Dirichlet Flow Matching and Appendix E.2 surveys `e`-geodesic alternatives. None of this changes the implementation.
- **Project documents this plan depends on.** [`EGNN_AND_GUMBEL_IMPLEMENTATION.md`](EGNN_AND_GUMBEL_IMPLEMENTATION.md) (the master spec and the Gumbel path), [`GUMBEL_SAMPLER_INITIALIZATION.md`](GUMBEL_SAMPLER_INITIALIZATION.md) (the measured start comparison), [`GUMBEL_INCREASING_SIGNAL_PATH.md`](GUMBEL_INCREASING_SIGNAL_PATH.md) (the path-specification format and the unadopted `CategoricalPath` proposal), [`PHASE4_JOINT_EVALUATION.md`](PHASE4_JOINT_EVALUATION.md) and [`PHASE4_SAMPLE_QUALITY.md`](PHASE4_SAMPLE_QUALITY.md) (the baseline and the coordinate-precision diagnosis that bounds what this work may claim), [`PHASE5_PLAN.md`](PHASE5_PLAN.md) and [`PHASE6_PLAN.md`](PHASE6_PLAN.md) (the gates and field coverage this path must follow), [`QM9_preprocessing_contract.md`](QM9_preprocessing_contract.md) and [`MODEL_INTERFACE_SPEC.md`](MODEL_INTERFACE_SPEC.md) (the data and model boundaries).
- **Derived here, not taken from the paper.** Three results in this plan are not in the paper and were derived and verified while writing it, so they carry no external authority and **no priority claim**: the identifiability threshold at `t = 1/2` with the tight `cos^2((1-t) pi/2)` bound (§14.1); the closed-form exact posterior used as the Tier-4 oracle (§22.4); and the localization of the endpoint parameterization's bias to `t < 1/2` as a mean-of-logs against log-of-mean discrepancy (§10.3). None has been checked against the literature. The threshold also follows analytically: `p_{t,k} >= cos^2((1-t) pi/2)` because the geodesic scales the polar angle about `e_k` by `(1-t)`, and two classes can satisfy that bound at once only when `2 cos^2((1-t) pi/2) <= 1`, i.e. `t <= 1/2`.
- **Baseline values.** Every Gumbel-baseline number in §22.3 is quoted from this project's own records — [`PHASE4_JOINT_EVALUATION.md`](PHASE4_JOINT_EVALUATION.md), [`PHASE4_SAMPLE_QUALITY.md`](PHASE4_SAMPLE_QUALITY.md) and [`GUMBEL_SAMPLER_INITIALIZATION.md`](GUMBEL_SAMPLER_INITIALIZATION.md) — and was traced back to its source document rather than restated from memory. None of it was recomputed here.
- **Measurement environment.** All measured values in §8.2, §9, §11, §12, §14, §15 and §22.4 were produced on this laptop with the project venv (Python 3.9, torch 2.3.1, scipy 1.13.1, CPU), in seconds to minutes, with no training runs and no EGNN forward passes. The §22.4 Fisher rows are a **throwaway prototype**, not the implementation: they are the reference values the implementation's tests must reproduce, and one cell of the table is explicitly marked invalid with its diagnosis. The scripts live in the session scratchpad and are not part of the repository, so **anything worth keeping must be re-created as a test or a `scripts/verify_fisher_flow.py` check** — that re-creation is gate C-a/C-b, not an optional tidy-up.

## 28. Implementation record (2026-12-03): §17.4.9 steps 1-3 and gate C-b

### 28.1 What exists

| File | Content |
| --- | --- |
| `src/flows/categorical/fisher_rao_flow.py` | Replaces the stub. `FisherPathConfig` (§13, plus a nested frozen `FisherOTConfig`), the sphere maps, `geodesic_angle` / `log_map` / `exp_map` / `geodesic` / `geodesic_velocity`, `project_tangent`, `project_to_orthant`, the Appendix-B pair as private verification-only functions, and `FisherRaoPath`: prior, interpolant, both conditional-field forms, both inference fields, Eq. 28 step, cap feasibility and projection, the exact oracle likelihood (`class_log_likelihood`, with a declared off-support fallback), and a standalone sampler with `mirror_pairs` for bond tensors |
| `src/flows/categorical/base.py` | `sample_uniform_sphere` (§9.2) and `sphere_violation`. Nothing existing changed |
| `tests/test_fisher_flow.py` | 57 tests, the §20.1 classes plus the bond-shaped test of §17.4.7 item 3 |
| `scripts/verify_fisher_flow.py` | Gate C-b: numerical records, T1/T2, and the rare-class laws on both paths. `--cases` selects a subset. Output `outputs/fisher/fisher_synthetic_verification.json` (gitignored, R27) |

Suite: **267 tests, OK**: the 210 existing tests unchanged, plus 57 new. `gumbel_flow.py`, `GumbelPathConfig`, `JointSamplerConfig`, the joint path, the objectives, the trainer and the sampler are untouched. Steps 4-11 are not started. *Steps 4-5 landed 2026-12-04 (§28.7); steps 6-8 landed 2026-12-04 (§28.8); steps 9-10 landed 2026-12-05 (§28.9).*

### 28.2 Departures from this specification, each **[adaptation]**

1. **`log_map` re-orthogonalizes `perp` once** (Gram-Schmidt run twice). Without it, float32 relative tangency of `log_x(y)` reached `3e-4` at `c = 0.99` and `2e-2` at `c = 0.999` (`K = 3`), which would trip the `1e-5` assertion inside the sampler. That is the M29 effect. With it, the relative tangency is `~1e-7` (f32) and `~3e-16` (f64) at every `c`. No inner product is clamped, so Trap 1 does not apply.
2. **The sampling-time `logit_clamp` caps logit *gaps* to the top class at `2 x 15`, not each logit at `+-15`** (`FisherRaoPath.sampling_probabilities`). This amends §17.4.1 item 4. The literal elementwise clamp is not invariant to the shift softmax ignores. A trained T1 MLP (held-out CE 0.2756 against a Bayes floor of 0.2651, raw logits up to 164) sampled with TV `0.18-0.23`, a `44 %` infeasible-state rate and `10 %` feasibility violations, because `[164, 100, -50]` clamps to a 50/50 posterior. With the gap cap the same checkpoint gives TV `0.070`. The elementwise clamp also explained the erratic `allow + prior` oracle row (`0.12` / `0.33` at `N = 200 / 500`): its `e^-15` floor parks `x_hat_1` about `1e-3` rad off the vertex, more than the feasibility tolerance, so late states left their shrinking caps. Training is unaffected either way. M39's "clamping costs nothing" was a training-side measurement and does not cover this.
3. **The Eq. 28 update is evaluated as `slerp(x, x_hat_1, c)`.** This equals `exp_x(c log_x(x_hat_1))` and is exact at `c = 1`, so decode agreement is exactly 1. The coefficient comes from the integer grid (`1/(N-n)`), so the last one is exactly `1.0` in float64 too.
4. **Under Eq. 28 the orthant is never left, except by rounding.** The update is a geodesic between two orthant points, and the `mixture_logs` field did not exit either (20,000 random draws at `c` up to 1). M38's "8,055 endpoint-MLP events" therefore cannot recur in this implementation. The orthant policy and its counters are still in place and tested on states that start outside.
5. **`off_support_policy` implements `project` and `allow`, not `reflect`.** `project` moves a state with no feasible class onto the boundary of its nearest cap. With the oracle it is identical to the `nearest` fallback.
6. **`FisherOTConfig(enabled=True)` raises `NotImplementedError`.** Per-variable scope is refused with M23's numbers.
7. **No Fisher `init` knob (§22.2).** `initial_state` accepts `init=None` or `"uniform_sphere"` only, and `FisherSamples.init` records the prior name.
8. **Non-finite states raise rather than being counted**, as on the Gumbel path. A completed run therefore has a non-finite count of 0 by construction.

### 28.3 Gate C-b results (20,000 samples, `outputs/fisher/fisher_synthetic_verification.json`)

Oracle rows sample in float64. A float32 sampler projects states onto a cap boundary that a float64 oracle can read as just outside it. MLP rows sample in float32, except the Gumbel MLP rows (see the next paragraph).

**Gumbel MLP rows.** The first full run died on the Gumbel MLP rows of the bond law. `GumbelSoftmaxPath.euler_step`'s absolute float32 tangency bound (`1e-6`) fired at `1.013e-06` on correct code. That is R13 / §12.5, observed on the *Gumbel* side. `gumbel_flow.py` is frozen, so the script runs those rows in float64 and says so in the JSON.

**Monte-Carlo floors and numerical records.**
- Monte-Carlo TV floor: T1 `0.0047`, T2 `0.0078`.
- M22, re-measured for the implemented vertex target (300k draws): mean `alpha` `1.1673` (`K=5`) and `1.0006` (`K=3`); max `alpha` `1.570794`, below `pi/2`.
- M30 at `t = 0.5`: `P(argmax = k) = 1`, one feasible class, and `min p_{t,k} = 0.500002` against the bound `0.5`.
- M11 without smoothing: `14.5 deg` (`K=5`) and `12.9 deg` (`K=3`).

| Toy | Quantity | N=25 | 50 | 100 | 200 | 500 | §22.4 prototype |
| --- | --- | --- | --- | --- | --- | --- | --- |
| T1 | oracle TV | 0.0793 | 0.0772 | 0.0767 | 0.0762 | 0.0759 | 0.0785 / 0.0751 / 0.0735 / 0.0734 |
| T1 | trained MLP TV | 0.0720 | 0.0703 | 0.0702 | 0.0699 | 0.0700 | 0.0837 / 0.0783 / 0.0756 / 0.0742 |
| T2 | oracle TV | 0.1932 | 0.1681 | 0.1574 | 0.1508 | 0.1464 | 0.2054 / 0.1725 / 0.1588 / 0.1520 |
| T2 | trained MLP TV, 27/27 outcomes | 0.2102 | 0.1906 | 0.1859 | 0.1870 | 0.1886 | invalid (NaN) in the prototype; Gumbel MLP record 0.131 |

- **Floors.** T1: `1.1455 / 0.5382 / 0 / 0` at `t = 0 / 0.25 / 0.5 / 0.75`, uniform `t` `0.2653`. T2: `0.9445 / 0.3732 / 0 / 0`, uniform `t` `0.2012`. Both reproduce §14.4.
- **T1 MLP.** Held-out CE `0.2756` against Bayes `0.2651`. The max training logit reached `164` and was still unbounded (R14).
- **T2 MLP.** This is the cell the prototype lost to the guard-constant underflow. It now runs finite in float32 (C4) and is worse than the Gumbel MLP record. That is the predicted endpoint bias (R1), not a defect.

**Rare-class recovery at the QM9 laws (§17.4.7 item 2), generated frequency at `N = 100`.** The other step counts are within `0.003` of these.

| Law | Class | Law value | Fisher oracle | Fisher MLP | Gumbel oracle | Gumbel MLP |
| --- | --- | --- | --- | --- | --- | --- |
| charge | -1 | 0.0039 | 0.0286 | 0.0351 | **0** | **0** |
| charge | 0 | 0.9854 | 0.9176 | 0.9022 | 1.0000 | 1.0000 |
| charge | +1 | 0.0107 | 0.0538 | 0.0627 | **0** | **0** |
| bond | NO_BOND | 0.8820 | 0.7778 | 0.7827 | 0.9219 | 0.9913 |
| bond | SINGLE | 0.1068 | 0.1707 | 0.1680 | 0.0782 | 0.0087 |
| bond | DOUBLE | 0.0038 | 0.0181 | 0.0162 | **0** | **0** |
| bond | TRIPLE | 0.0018 | 0.0103 | 0.0119 | **0** | **0** |
| bond | AROMATIC | 0.0056 | 0.0233 | 0.0213 | **0** | **0** |

TV at `N = 100`:
- charge: Fisher `0.068` (oracle) / `0.083` (MLP), against Gumbel `0.015` / `0.015`;
- bond: Fisher `0.104` / `0.099`, against Gumbel `0.040` / `0.109`.

**I14 floors, per `t` bin `[0,0.1) .. [0.9,1)`:**
- Fisher charge: `0.0772, 0.0646, 0.0465, 0.0278, 0.0069, 0, 0, 0, 0, 0` (uniform `t` `0.0225`).
- Fisher bond: `0.3623, 0.2676, 0.1663, 0.0671, 0.0089, 0, ...` (uniform `t` `0.0881`).
- Gumbel: flat at `0.0499` (charge) and `0.1899` (bond). The charge value agrees with Phase 5's own-state `0.0514`.

### 28.4 Reading: the stop gate of §17.4.9 step 3 is not triggered

- **The stop condition is not met.** It was "the Fisher endpoint path also generates 0 for the ≲1 % classes", and it does not. Every rare charge and bond class is generated by the oracle and by the trained MLP at every step count. The Gumbel path generates none of them, which reproduces `PHASE5_PLAN.md` §12.5. Run 1's main hypothesis therefore survives the toy.
- **New risk R29 (Medium): context-free, the Fisher endpoint sampler over-generates rare classes by 4-7x.** The marginal TV is therefore *worse* than Gumbel's: `0.068` against `0.015` on charge. The direction is what §10.3's mix-then-map bias predicts. `x_hat_1 = sqrt(p_hat)` lifts a `0.004` probability to `0.063` on the sphere, and the bias is confined to `t < 1/2`, where the context-free posterior is the law.
- **A trained molecular head with context is confident earlier**, which should shrink the overshoot. That is a hypothesis, not a measurement.
- **R29 bears directly on §22.5.1:**
  - It favours A: DOUBLE `>= 0.022`, TRIPLE `>= 0.010`.
  - It threatens A's N⁺ ceiling (`<= 0.234`) and B's aromatic rule (`|x - 0.161| <= 0.060`).
  - These are frozen thresholds and are not changed here. Read the four-field run's N⁺ and aromatic rows with R29 in mind.
### 28.5 The inference-field ablation on the toys: the endpoint bias is in Eq. 28, not in training

The verification script now samples every Fisher case under both inference fields, from the same oracle and the **same trained MLP checkpoint**: `inference_field = "mixture_logs"` is the map-then-mix marginal field of §12.2. Settings: 20,000 samples, oracle in float64, MLP in float32.

| Case | Denoiser | N=25 | 50 | 100 | 200 | Eq. 28, same denoiser, N=200 | Reference at N=200 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| T1 TV | oracle | 0.0170 | 0.0101 | 0.0063 | 0.0048 (0.0038 at 500) | 0.0762 | velocity (a) oracle prototype 0.0054 |
| T1 TV | trained MLP | 0.0113 | 0.0093 | 0.0094 | 0.0102 | 0.0699 | velocity (a) MLP prototype 0.0081 |
| T2 TV | oracle | 0.0666 | 0.0352 | 0.0189 | 0.0131 (0.0101 at 500) | 0.1508 | velocity (a) oracle prototype 0.0120 |
| T2 TV | trained MLP | 0.0984 | 0.0770 | 0.0681 | 0.0660 | 0.1870 | Gumbel MLP record 0.131 |
| charge TV | oracle | 0.0003 | 0.0004 | 0.0003 | 0.0003 | 0.068 | Gumbel 0.015 |
| charge TV | trained MLP | 0.0183 | 0.0199 | 0.0212 | 0.0225 | 0.086 | Gumbel 0.015 |
| bond TV | oracle | 0.0100 | 0.0068 | 0.0051 | 0.0045 | 0.104 | Gumbel 0.040 |
| bond TV | trained MLP | 0.0173 | 0.0139 | 0.0127 | 0.0120 | 0.101 | Gumbel 0.109 |

Generated frequencies at `N = 200` under `mixture_logs`:

| Law | Class order | Law | Oracle | Trained MLP |
| --- | --- | --- | --- | --- |
| charge | -1 / 0 / +1 | `0.0039 / 0.9854 / 0.0107` | `0.0037 / 0.9853 / 0.0110` | `0.0121 / 0.9629 / 0.0251` |
| bond | NO_BOND / SINGLE / DOUBLE / TRIPLE / AROMATIC | `0.8820 / 0.1068 / 0.0038 / 0.0018 / 0.0056` | `0.8839 / 0.1023 / 0.0047 / 0.0021 / 0.0071` | `0.8712 / 0.1057 / 0.0081 / 0.0051 / 0.0101` |

The oracle's infeasible-state rate is `<= 1e-3`.

**The trained MLP closes most of the gap, not all of it.**
- It still over-generates the rare classes, by 2-3x (charge) and 2-3x (bond, DOUBLE / TRIPLE / AROMATIC).
- That compares with 5-9x under Eq. 28.
- The oracle under the same field is exact, so what remains is the MLP's rare-class calibration at early `t` (held-out CE above Bayes by `0.0018` on charge and `0.0053` on bond). It is not the field.

Reading:
- **This matches the velocity parameterization within Monte-Carlo noise**, at every step count, and it falls with `N`. That is expected: with an exact posterior, the map-then-mix field *is* the marginal of the conditional field, which is what velocity regression converges to. The cross-entropy head already supplies that posterior.
- **So the §10.3 / R1 plateau and R29's rare-class overshoot belong to Eq. 28's mix-then-map inference field, not to the endpoint training.** The decided training method (b) loses nothing on the toys if it is sampled with `mixture_logs`.
- **This makes the §23.2 inference-field ablation the first measurement to take on run 1's checkpoint**, as already planned. It needs no retraining.
- ~~**Not decided here.** Whether `mixture_logs` should become run 1's *reported* sampler, rather than a paired ablation, changes the pre-committed comparison (§22.5.1 was set against Eq. 28 as the paper-faithful default). That is the user's call, and it must be made before any Fisher number exists.~~ **Decided 2026-12-04 (user): `eq28` stays the default** (§28.6).
- **The trained-MLP rows confirm it.** The same checkpoint improves about 3-8x in total variation (`N = 200`) on every toy when only the inference field changes. On the bond law it beats both Gumbel rows, and on T2 it beats the Gumbel MLP by 2x. On charge it is still behind Gumbel's TV, because Gumbel generates *no* charged atoms (TV `0.015`) while the MLP overshoots them.
- **A further departure, recorded as [adaptation]:** the `mixture_logs` direction is projected onto the tangent space once after summing. Each vertex log is tangent to rounding, but the weighted sum nearly cancels for a diffuse posterior, and float32 relative tangency then reached `1.7e-05`.

### 28.6 `mixture_logs` may achieve better results; `eq28` stays the default (2026-12-04)

> **Superseded 2026-12-06 by §28.10:** `mixture_logs` is now the default and the primary sampler. The text below is kept as the record of the 2026-12-04 decision.

**Decision (user).**
- `eq28` remains the default (`FisherPathConfig.inference_field = "eq28"`) and run 1's primary sampler. §22.5.1 is judged on the `eq28` samples, with its thresholds unchanged.
- `mixture_logs` is sampled from the **same checkpoint** and reported beside `eq28`. It needs no retraining.

**Claim: `mixture_logs` may achieve better results than `eq28`.** This is a hypothesis for run 1, supported by the toys only. It has not been measured on molecules.

**Support.** Generated frequencies at `N = 200`, 20,000 samples, from `outputs/fisher/fisher_synthetic_verification.json`. The total variation values are in the §28.5 table.

| Class | Law | `eq28`, oracle | `mixture_logs`, oracle | `eq28`, trained MLP | `mixture_logs`, trained MLP |
| --- | --- | --- | --- | --- | --- |
| charge -1 | 0.0039 | 0.0286 | 0.0037 | 0.0363 | 0.0121 |
| charge 0 | 0.9854 | 0.9170 | 0.9853 | 0.8998 | 0.9629 |
| charge +1 | 0.0107 | 0.0544 | 0.0110 | 0.0640 | 0.0251 |
| NO_BOND | 0.8820 | 0.7777 | 0.8839 | 0.7812 | 0.8712 |
| SINGLE | 0.1068 | 0.1718 | 0.1023 | 0.1694 | 0.1057 |
| DOUBLE | 0.0038 | 0.0177 | 0.0047 | 0.0164 | 0.0081 |
| TRIPLE | 0.0018 | 0.0099 | 0.0021 | 0.0120 | 0.0051 |
| AROMATIC | 0.0056 | 0.0230 | 0.0071 | 0.0212 | 0.0101 |

- With the exact posterior, `mixture_logs` recovers every law closely, while `eq28` over-generates the rare classes about 4-7x.
- With the same trained MLP, `mixture_logs` lowers total variation on all four toys: T1 `0.070 -> 0.010`, T2 `0.187 -> 0.066`, charge `0.086 -> 0.023`, bond `0.101 -> 0.012`.

**Limits of the claim.**
- It does not beat Gumbel on every toy: on charge, the trained MLP under `mixture_logs` has total variation `0.023` against Gumbel's `0.015`.
- The two fields differ only where the posterior is spread over several classes (§10.3). A molecular head that is confident early would shrink the gain.
- Closer toy laws do not imply passing §22.5.1. Generating fewer rare classes than `eq28` could help the N+ ceiling and the aromatic rule, and could make the DOUBLE and TRIPLE floors harder to reach.
- A `mixture_logs` result does not change the §22.5.1 outcome row. Report both samplers whichever scores better.

**Needed to report both.** The Fisher sampler branch (§17.4.9 step 7) must honour `inference_field`; the per-step formula of §17.4.5 describes `eq28` only. The evaluator (step 8) must be able to sample one checkpoint under each value.

### 28.7 Implementation record (2026-12-04): §17.4.9 steps 4-5

| File | Content |
| --- | --- |
| `src/flows/joint_path.py` | `JointMolecularFisherPath` (§17.4.2), a sibling of `JointMolecularPath`, which is not touched. Draw order: time, then coordinate noise (the same two calls as Phase 5), then the atom, charge and bond priors from `fisher_generator`, `charge_fisher_generator` and `bond_fisher_generator`. Each field is `FisherRaoPath.sample_path` and then `network_state`. Bonds run on `upper`; the network state and `bond_source` are then mirrored. `NoisyMolecularBatch` gains `atom_source`, `charge_source` and `bond_source`, all defaulting to `None` |
| `src/training/objectives.py` | `_prepare_molecular_batch(batch, device, path)`, extracted from `JointMolecularObjective.prepare_batch`, which now calls it. Its behaviour is unchanged. `JointMolecularFisherObjective` (§17.4.3): `loss` is the Phase 5 body with only the `path.sample` call changed. `metadata()` has the same key set as Phase 5's, except that `fisher_path_config` replaces `gumbel_path_config` |
| `tests/test_joint_path.py` | 21 new tests in `JointMolecularFisherPathTests` and `JointMolecularFisherObjectiveTests` |

Verified by the tests:
- `time`, `coords_t`, `coord_target` and the `coordinate` generator state are bitwise Phase 5's at the same seed (§17.4.8, first bullet).
- Each Fisher stream moves only its own field and consumes exactly `mask.sum() * K` uniforms (`upper.sum() * 5` for bonds). Padded width shifts none of them.
- The features equal `x_t**2` of the geodesic from the recorded source, bitwise.
- The bond state and source are bitwise symmetric, with a zero diagonal.
- The categorical terms are bitwise `categorical_cross_entropy` computed by hand.
- With the same seeds, the coordinate term equals the Phase 5 objective's bitwise.
- `network_input="sphere"` changes only the categorical features.

Suite: **288 tests, OK**. The 267 existing tests are unchanged.

Not yet wired: the trainer has no `fisher` / `charge_fisher` / `bond_fisher` seeds (step 6). Until then, `fit_*` cannot build this objective's generators. The §17.4.8 trainer-level tests (two-step fit, resume refusal, Phase 5 resume) belong to step 6. *Wired by step 6 (§28.8).*

### 28.8 Implementation record (2026-12-04): §17.4.9 steps 6-8

| File | Content |
| --- | --- |
| `src/training/trainer.py` | `TrainingConfig` gains the six Fisher seeds (training `+801/+811/+821`, validation `+803/+813/+823`, §17.4.4); `training_stream_seeds()` / `validation_stream_seeds()` have seven keys; `to_dict()` records the resolved values. `fit_molecular_fisher_flow` builds `JointMolecularFisherObjective`. `_check_resume_objective` compares `objective` first (departure 2) |
| `src/flows/sampler.py` | `FisherSamplerConfig` (frozen; `build(fisher, steps=, inference_field=, ...)`; `to_dict()` has `"fisher"`, never `"gumbel"`). `sample_molecules` dispatches on the config type to `_sample_molecules_fisher`; the Gumbel branch is unchanged except that its class-count prelude moved verbatim into `_field_classes`. `GeneratedBatch.path` (default `"gumbel"`). `merge_fisher_field_diagnostics` / `empty_fisher_field_diagnostics` for chunked runs |
| `scripts/train_joint_baseline.py` | `--path {gumbel,fisher}`; `check_fisher_arguments` enforces §26 item 15 (c); `build_model`; `main(argv)` |
| `scripts/evaluate_joint.py` | The Fisher objective is in `JOINT_OBJECTIVES`; Fisher validation, sampling per inference field, report keys (departure 6). Gumbel output unchanged |
| `tests/test_joint_trainer.py` | `FisherSeedTests` (2), `FisherFitTests` (7), `TrainingScriptPathTests` (4); two existing tests amended (departure 1) |
| `tests/test_joint_sampler.py` | `FisherSamplerConfigTests` (2), `FisherSamplerTests` (9) |

**Departures, each [adaptation]:**
1. **Two tests are amended, not one.** Besides `test_stream_seeds_are_distinct` (dicts grow to seven keys), `Phase5SeedTests.test_new_seeds_resolve_distinctly_and_are_recorded` asserts the number of distinct stream seeds and goes from 4 to 7. This corrects §17.4.4 and §20.3: the honest claim is **286 of 288 unchanged, 2 amended**.
2. **`_check_resume_objective` compares `objective` first.** Without it, a resume across the two four-field objectives is still refused in both directions, but the message names `fisher_path_config` / `gumbel_path_config`, the first differing key in metadata order. The set of refused resumes is unchanged; only the message moved.
3. **The sampler projects off-support states before each model call**, per field, when `off_support_policy == "project"` (the default), exactly as the standalone `FisherRaoPath.sample` does. §17.4.5's per-step formula leaves it out. Hits are counted either way. The logits use the gap cap of §28.2 item 2, not the elementwise clamp of §17.4.5's formula.
4. **The sampler honours `inference_field`** (§28.6): `eq28` evaluates `slerp(x, x_hat_1, c)` and `mixture_logs` the map-then-mix field. Decode agreement is exactly 1 under `eq28` (the last coefficient is exactly 1) and is not expected to be 1 under `mixture_logs`.
5. **Diagnostics.** Under Fisher, `GeneratedBatch`'s flat atom scalars are the sphere analogues (orthant repairs, *relative* tangency, the most negative sphere entry before the repair, `|sum p - 1|`). The `per_field` entries carry the §17.4.5 keys (`orthant_activations`, `max_norm_error`, `feasibility_violation_rate`, `infeasible_state_rate`, `decode_agreement`, `max_abs_logit`), plus `infeasible_by_decile`, `off_support_projections`, `max_step_coefficient`, and the raw counts. The evaluator merges chunks by summing the counts and recomputing the rates, not by averaging them. Every step asserts that states and velocities are exactly zero off the mask (C3).
6. **Evaluator.**
   - `--inits` is resolved per checkpoint: `gumbel uniform` for Gumbel (unchanged) and `uniform_sphere` only for Fisher. Any other value is refused.
   - A Fisher checkpoint is sampled once per `--inference-fields` value (default `eq28 mixture_logs`) from identical counts, coordinate noise and categorical priors. `generated` is keyed by inference field. `paired_inference_fields` replaces `paired_inits` and adds charge and bond agreement. `sampling_variants` names `eq28` as primary.
   - Validation uses the three validation Fisher seeds and the unchanged coordinate validation seed. `own_state_posterior` is omitted for all three fields (§26 item 10).
   - `fisher_diagnostics` adds two §23.1 rows on the fixed draws: each term's share from `t < 1/2`, and per-field `max |logit|` overall and by time bin.
   - `class_resolved` carries the §14.1 note, and the console prints the `t < 0.5` group for Fisher instead of the last one.
7. **Training script.**
   - The Gumbel flags default to `None` so that an explicit value can be refused under `--path fisher`, including the default value. Their effective defaults are unchanged (`10 / 3 / 2 / gumbel`, equal to `GumbelPathConfig()`; tested).
   - `--path fisher` also refuses `--fields coord-atom`, because the coordinate + atom Fisher objective does not exist.
   - Fisher class statistics omit `target_win_rate`, which is a Gumbel quantity.
   - No `categorical_path` key is added to `run_metadata`, per the §18.2 reader rule.

**Verified:**
- Suite: **312 tests, OK** (286 unchanged, 2 amended, 24 new).
- The §17.4.8 claims tested here:
  - after a two-step fit the `coordinate` generator state is `torch.equal` between the Fisher and Gumbel four-field objectives, and so are `training_config` and `model_config`;
  - the training script builds bitwise-equal initial parameters for `--path fisher` and `--path gumbel` at seed 0;
  - a resume across the two objectives is refused in both directions, naming `objective`;
  - a Phase 5 checkpoint without the six Fisher seed keys still resumes under `JointMolecularObjective` (simulated: no Phase 5 checkpoint is on this machine).
- `sample_molecules` with `JointSamplerConfig` is bitwise identical to the committed sampler, for Phase 4 and Phase 5 field sets under both inits. `scripts/evaluate_joint.py` on `checkpoints/joint/coord_atom_B32_3M/best.pt` writes JSON identical to the committed evaluator's, with the same key order, apart from wall-clock seconds.
- The Phase 4 `last.pt` passes `_check_resume_objective`, `_check_resume_model` and the weight load under the changed trainer. Its RNG restore fails on CPU because the generator states were written on CUDA. That predates this change and is not a regression.
- Script smoke check, CPU, seconds: a two-step `--path fisher --fields all` fit on 32 molecules, then one `evaluate_joint.py` pass on it with both inference fields. Both ran end to end, with bond asymmetry 0.0 and decode agreement 1.0 under `eq28`. Outputs were not kept. This is not the step 10 record, which should be run and recorded as such.

Not started: steps 9 (jobs), 10 and 11. *Steps 9-10 landed 2026-12-05 (§28.9).*

### 28.9 Implementation record (2026-12-05): §17.4.9 steps 9-10

#### Step 9: the jobs

| File | Content |
| --- | --- |
| `jobs/fisher_train_full.slurm` | `jobs/joint_train_full.slurm` with `--path fisher`. Its defaults are the Phase 5 recipe (`STEPS=93750 LAYERS=9 HIDDEN=256 BATCH=32 LR=1e-4`), and it passes `--seed 0`. It has no loss-weight or time-weighting variable. `NAME` defaults to `fisher_full_L9H256_B32_S93750`. Same account, partition, GPU and CPU count, 12 h, auto-resume from `last.pt`. The header states that every default must equal Phase 5's or the pairing is void |
| `jobs/fisher_eval.slurm` | `jobs/joint_eval.slurm` for Fisher checkpoints. It passes `--num-samples 2000 --steps 100 --batch-size 500 --seed 0`, `--inits uniform_sphere` and `--inference-fields eq28 mixture_logs`, with the release coordinate checkpoint as the reference. Output: `outputs/fisher/<NAME>_eval.json` and `<NAME>_samples.pt`. Time limit 20 min (Phase 5's evaluation took 3 min, with two 44 s samplings) |

The existing jobs are not edited.

**Departures, each [adaptation]:**
1. **`--seed 0` is explicit in both jobs.** The Phase 5 jobs pass no seed and get the script default, 0. Passing it explicitly keeps the pairing with the finished Phase 5 run even if a default changes later.
2. **The training job has three guards that §17.4.6 does not list:**
   - `NAME` must start with `fisher_`, so §18.4 is enforced, not only defaulted.
   - A non-default `LR` needs an explicit `NAME`, because `LR` is not part of the derived name. This mirrors Phase 5's loss-weight guard.
   - A recipe other than Phase 5's is allowed, but prints `WARNING: ... NOT paired with Phase 5`.
3. **`fisher_eval.slurm` refuses Gumbel checkpoints**, naming `jobs/joint_eval.slurm`. It does not copy that job's Phase 4 / Phase 5 routing, so each path's reports are written by one job only.
4. **The eval header records `--batch-size 500` as a pairing constant.** Chunk `k` is seeded with `seed + k`, so the chunk size fixes the atom counts and the coordinate prior noise as much as the seed does.

**Checkpoint size, corrected.** A 9/256 four-field checkpoint is **105.8 MB (100.9 MiB)**, measured on the step 10 checkpoint. That is 12 bytes per parameter (weights and two Adam moments), not §21's 11, and it is above GitHub's 100 MiB file limit. Phase 5's checkpoint has the same parameter count, so the same holds for it.

**Job verification on the laptop.** Each job was run under bash 3.2 with `module` and `nvidia-smi` stubbed. The substitutions were mechanical only:
- `PROJECT_DIR` points to a scratch directory of symlinks to `scripts/`, `src/`, `data/` and `.venv`;
- `cuda:0` becomes `cpu`;
- the empty `RESUME` array uses the bash-3.2-safe spelling;
- sizes are capped. Training uses `STEPS=2 --max-train-molecules 32 --max-validation-molecules 32`. Evaluation uses 24 samples, 10 steps, chunk 12, and 32 validation and 200 reference molecules.

All ten cases behaved as intended:

| Case | Result |
| --- | --- |
| defaults, argv echoed by a stub `python` | `NAME=fisher_full_L9H256_B32_S93750`, "Recipe equals Phase 5's", and the argv `--path fisher --fields all --device ... --batch-size 32 --learning-rate 1e-4 --max-optimizer-steps 93750 --num-layers 9 --hidden-dim 256 --seed 0 --num-workers 0 --log-interval 1 --hash-sources` |
| `NAME=full_L9H256_B32_S93750` | refused, exit 1 |
| `LR=3e-4` without `NAME` | refused, exit 1 |
| `LR=3e-4 NAME=fisher_full_lr3e-4` | runs, with the not-paired warning |
| `LR=0.0001` | accepted as the default spelling, paired |
| `STEPS=2`, real script | trains and writes `best.pt` and `last.pt` |
| the same, resubmitted | "Resuming from .../last.pt"; the trainer finds the budget reached and exits 0 |
| eval on that checkpoint | routed to `outputs/fisher/`; writes the JSON and the samples |
| eval on the Phase 4 `coord_atom_B32_3M/best.pt` | refused, naming `jobs/joint_eval.slurm` |
| eval on the coordinate release checkpoint | refused |

The harness lives in the session scratchpad and is not part of the repository. What it showed is recorded here.

#### Step 10: the laptop smoke run

CPU. The command is the training job's argv with only the device, the budget and the data caps changed, so the run uses run 1's capacity and recipe: 9/256 (8.79M parameters), batch 32, LR 1e-4, seed 0.

```
python scripts/train_joint_baseline.py --path fisher --fields all --device cpu \
    --data-dir data/qm9/smol --checkpoint-dir outputs/fisher/smoke/checkpoint \
    --batch-size 32 --learning-rate 1e-4 --max-optimizer-steps 2 \
    --num-layers 9 --hidden-dim 256 --seed 0 --num-workers 0 --log-interval 1 --hash-sources \
    --max-train-molecules 32 --max-validation-molecules 32
```

- **Why 32 molecules.** Validation, and therefore `best.pt`, runs only when an epoch completes. The bucket sampler splits 32 molecules into exactly two batches (14 + 18), so two steps complete one epoch. At 64 molecules the epoch has four batches: a first attempt there stopped mid-epoch and wrote only `last.pt`, which neither the evaluator nor the eval job reads. It was discarded.
- **Fit.** 22 s. One epoch line, with validation `coord 1.1286 atom 1.5613 charge 1.1191 bond 1.2543`. The categorical terms are still at the uniform level (`ln 5 = 1.609`, `ln 3 = 1.099`), as two steps should leave them.
- **Checkpoint contract (§17.4.6), checked on `best.pt`:**
  - `objective = joint_coordinate_atom_charge_bond_fisher`, `loss_terms = [coord, atom, charge, bond]`, `format_version = 1`;
  - `fisher_path_config` present, `gumbel_path_config` absent;
  - `rng_state` carries `fisher_generator`, `charge_fisher_generator` and `bond_fisher_generator`, and no `gumbel_generator`;
  - Fisher seeds: training `801 / 811 / 821`, validation `1,000,806 / 1,000,816 / 1,000,826`.
- **Sample-and-decode.** `sample_molecules` was called directly on the checkpoint, with `FisherSamplerConfig.build(..., steps=20, categorical_fields=(atom, charge, bond))` and counts `[3, 9, 17, 29, 12, 5]` (29 is the maximum width), once per inference field. Asserted under both fields:
  - every decoded class equals the argmax of the returned simplex state, on real atoms and on real pairs;
  - bond classes and states are bitwise symmetric with a zero diagonal, and `max_bond_asymmetry = 0.0`;
  - atom, charge and bond states, coordinates and classes are exactly zero on padding;
  - every value is finite;
  - `|sum p - 1| <= 2.4e-7` and `min p >= 0`;
  - `max_norm_error <= 2.4e-7`, relative tangency `<= 1.0e-7`, and no orthant repairs.

  Decode agreement is exactly `1.0` on all three fields under `eq28`, and `0.17 / 0.27 / 0.26` (atom / charge / bond) under `mixture_logs`. §28.8 item 4 expects the latter for a near-uniform posterior. The infeasible-state rate is about `0.5` under both fields: an untrained denoiser's states leave their caps. At two steps that is not a health reading.
- **`evaluate_joint.py` pass.** `fisher_eval.slurm`'s flags with the sizes cut: 24 samples in two chunks of 12, 10 steps, 32 validation and 200 reference molecules. 37 s, exit 0. The report has:
  - `generated` keyed by `eq28` and `mixture_logs`, `paired_inference_fields`, and `sampling_variants` naming `eq28` primary;
  - the `fisher_diagnostics` rows, and `fisher_path_config` without `gumbel_path_config`;
  - `own_state_posterior` only as the omission note;
  - no NaN or infinite value;
  - bond asymmetry `0.0` and, under `eq28`, decode agreement `1.0`.

  The chemistry numbers are those of a two-step model and mean nothing.
- **Determinism.** The job-harness run trained with the same arguments in a different directory. Its `best.pt` equals this one in every parameter tensor (`torch.equal`), in validation loss (`5.0633248`) and in `coordinate` generator state. The two eval reports are identical apart from paths and wall-clock seconds.
- **Artifacts** (gitignored, laptop only), in `outputs/fisher/smoke/`: `train.log`, `checkpoint/{best,last}.pt`, `sample_decode.json`, `eval.log`, `fisher_smoke_eval.json` and `fisher_smoke_samples.pt`.

Suite: **312 tests, OK**, unchanged. Steps 9-10 add no code under `src/`, `scripts/` or `tests/`.

**Gate status for step 11, the cluster submission:**
- **F2: met.** The suite passes, and this record is the smoke check.
- **C-b:** §28.3-28.4.
- **F4:** the draw-level equalities are tested in §28.7-28.8. On the run itself, the evaluator's paired per-`t` coordinate validation exercises them again.
- **C-e: open.** No results document carries the §22.5.1 rule and the §22.6 limits yet. Step 11 waits on it.

### 28.10 `mixture_logs` becomes the default and the primary sampler (2026-12-06)

**Decision (user), superseding §28.6.**
- `FisherPathConfig.inference_field` now defaults to `"mixture_logs"`. The evaluator samples `mixture_logs` first and records it as `sampling_variants.primary`. `eq28` is still sampled from the same counts and noise and reported beside it.
- **It is an inference-procedure change on the existing checkpoint.** `inference_field` is read only by the sampler. Training, the loss and the checkpoint are unchanged, and nothing is retrained.
- **Held fixed for a fair comparison with Gumbel-Softmax:** 100 sampling steps (`--steps 100` in both `jobs/fisher_eval.slurm` and `jobs/joint_eval.slurm`), the same `c_n = min(1, 1/(N-n))` grid, 2,000 samples, seed 0 and batch 500. Decoding stays `argmax` (`decoder = "argmax"`): it is part of the evaluation protocol. Under `mixture_logs` the last step does not land exactly on the predicted vertex, so `decode_agreement` below 1 is expected (§28.6) and is not a defect.

**Why.** Run 1 sampled both fields from identical noise (`FISHER_vs_GUMBEL.md` §3–§4). `mixture_logs` met all four §22.5.1 A thresholds, against one for `eq28`. It was also better on molecule stability (0.1230 vs 0.0820), charge TV (0.0009 vs 0.0241), atom-type TV (0.0115 vs 0.0365) and bond/geometry agreement. `eq28` was better on pair-distance W1 and radius of gyration. This is the toy prediction of §28.5–§28.6, confirmed on molecules.

**What this does not change.**
- **The pre-registered §22.5.1 verdict.** It was judged on `eq28` and stays as recorded (`FISHER_RESULTS.md` §5). The choice of `mixture_logs` was made after seeing both fields' numbers on the same 2,000 molecules, so its run-1 numbers carry that selection. An unbiased confirmation needs a fresh sampling seed on both arms.
- **The outcome row.** Read on `mixture_logs`, the B rows still fail (molecule stability 0.1230 against ≥ 0.3715, atom stability 0.8643 against ≥ 0.900). The outcome would still be "trade-off", not "becomes the default path".
- **The toy record.** `scripts/verify_fisher_flow.py` pins `eq28` on the rows it always reported as the unlabelled Fisher field. The tests that check `eq28`-only properties (exact vertex at `c = 1`, decode agreement 1, the R1 plateau) pin it as well.

## Guardrails

- Preserve existing user changes; inspect repository status before editing and do not overwrite unrelated or untracked files.
- Never regenerate, rename or delete `.smol` files.
- Do not modify the SemlaFlow reference repository; keep all project code and documentation under `RMSW-molecular-generation/`.
- Do not install packages or edit dependency files without approval. `POT` is deliberately not required (§11.2); `rdkit` is present and is a Phase 6 concern, not this path's.
- Do not touch `gumbel_flow.py`, `GumbelPathConfig`, `JointSamplerConfig`, the `gumbel` stream name or its seed. The Gumbel path's tests must stay green unchanged, and its checkpoints must stay resumable (§18.3).
- Do not run training or large sampling locally. Heavy work goes to the cluster as a slurm job; local runs are unit tests and seconds-long smoke checks.
- Keep every path choice and every unspecified-by-the-paper value in the run manifest, marked as an adaptation where it is one.
- Do not report a molecule-stability or validity change as a result of this path without a mechanism (§3, §22.5).
