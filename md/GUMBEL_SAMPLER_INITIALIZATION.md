# Gumbel-Softmax sampler initialization: the `1/K` collapse and the retained alternative

## Status and decision

Phase 3 found that Algorithm 2 of Tang et al. (2025), taken literally, produces exactly
one outcome per run on the synthetic recovery cases. Two sampler initializations are
therefore **both retained** in `GumbelPathConfig.init`:

| Sampler | Initialization | `init` | Role |
| --- | --- | --- | --- |
| Paper baseline | `x_0 = 1/K` | `"uniform"` | Declared paper-faithful baseline. Reproduction numbers (oracle endpoint, literal Algorithm 2 loop) are defined against it and stay on the record. |
| Gumbel-start variant | `x_0 = softmax((g/β) / τ_max)` | `"gumbel"` | **Project default.** Restores per-sample randomness in the categorical process. |

The default is `"gumbel"`. Nothing about training, the objective, the interpolant, the
velocity field or the decoder changes: the two differ only in the sampler's starting
point. `init` is part of `GumbelPathConfig.to_dict()`, so it is serialized into every
checkpoint and run manifest.

This supersedes the earlier wording of point 6 of
[`EGNN_AND_GUMBEL_IMPLEMENTATION.md`](EGNN_AND_GUMBEL_IMPLEMENTATION.md) ("Keep the
paper's `1/K` start; do not add categorical prior noise") and of the acceptance line
"Categorical sampling starts every variable at `1/K`". That spec has been updated to
describe both starts: point 6 now carries the decision table and the measurements, the
`GumbelPathConfig` table has an `init` row, the bond-symmetry invariant and the
Sampler/decoding section take the start from `init`, the Phase 3 verification table has
rows for the start states and for both recovery results, `init` is in the ablation grid
and the RNG-stream list, and the acceptance checklist requires both starts to stay
available with the paper-reproduction checks pinned to `"uniform"`.

The exclusion that still stands from the original point 6: **no empirical
class-frequency prior and no other data-derived start.** The Gumbel start needs
neither.

## The problem

Algorithm 2 initializes every categorical variable at the single point `1/K`, and the
denoiser is deterministic. The standalone categorical sampler draws no other random
numbers, so **every sample in a batch follows the identical trajectory and decodes to
the identical class**. The total variation to the target law is then exactly
`1 − p(mode)` by construction, independent of step count.

Measured on both synthetic cases, with both an exact Bayes denoiser and a trained MLP,
at `N_steps ∈ {25, 50, 100, 200}`: TV = 0.500 with 1 of 5 outcomes (single variable) and
TV = 0.598 with 1 of 27 outcomes (correlated). The number never moves with step count,
which is the signature of a degenerate start rather than an integration error.

This is not a bug in the implementation. All of the Phase 3 numerical checks pass
against the paper's own formulas (velocity equivalence 5.6e-16, tangency 1.1e-15 in
float64, Eq. 13 vs finite differences 9.9e-11, oracle endpoint to 1e-3, zero
`SIMPLEXPROJ` activations). The path and the sampler are correct; the start carries no
information to distinguish samples.

## Results

`scripts/verify_gumbel_phase3.py --num-samples 20000`, seed 0, torch 2.3.1, Python 3.9.6.
Paper defaults otherwise (`τ_max=10`, `λ=3`, `β=2`). Full record in
[`outputs/phase3/gumbel_synthetic_verification.json`](../outputs/phase3/gumbel_synthetic_verification.json).

### Total variation to the true law

Single variable, `K=5`, law `[0.50, 0.35, 0.08, 0.05, 0.02]`:

| Denoiser | `init` | N=25 | N=50 | N=100 | N=200 | distinct outcomes |
| --- | --- | --- | --- | --- | --- | --- |
| Bayes oracle | `uniform` | 0.500 | 0.500 | 0.500 | 0.500 | 1 / 5 |
| Bayes oracle | `gumbel` | 0.095 | 0.098 | 0.099 | 0.099 | 5 / 5 |
| Trained MLP | `uniform` | 0.500 | 0.500 | 0.500 | 0.500 | 1 / 5 |
| Trained MLP | `gumbel` | 0.136 | 0.137 | 0.138 | 0.138 | 5 / 5 |

Three correlated variables, `K=3`, 27 configurations (support concentrated on 5):

| Denoiser | `init` | N=25 | N=50 | N=100 | N=200 | distinct outcomes (N=100) |
| --- | --- | --- | --- | --- | --- | --- |
| Bayes oracle | `uniform` | 0.598 | 0.598 | 0.598 | 0.598 | 1 / 27 |
| Bayes oracle | `gumbel` | 0.111 | 0.114 | 0.116 | 0.117 | 13 / 27 |
| Trained MLP | `uniform` | 0.598 | 0.598 | 0.598 | 0.598 | 1 / 27 |
| Trained MLP | `gumbel` | 0.139 | 0.134 | 0.132 | 0.131 | 20 / 27 |

The trained-MLP rows matter most: that network was trained with the **unchanged** Eq. 11
cross-entropy on the unchanged Eq. 9 path, and reaches a held-out loss of 0.5854 against
a Bayes loss of 0.5577 on the same set (single) and 0.2893 against 0.2428 (correlated).
The Gumbel start therefore needs no retraining and no change to the objective — it is
purely an inference-time choice.

### Sampler diagnostics at N=100

| Case | `init` | endpoint margin (mean) | endpoint margin (min) | `SIMPLEXPROJ` activations | max tangency error |
| --- | --- | --- | --- | --- | --- |
| single, Bayes | `uniform` | 0.4521 | 0.4521 | 0 | 1.6e-07 |
| single, Bayes | `gumbel` | 0.4297 | **0.0001** | 0 | 7.8e-07 |
| single, MLP | `gumbel` | 0.3697 | **0.0001** | 0 | 8.3e-07 |
| correlated, Bayes | `gumbel` | 0.6405 | **0.0000** | 0 | 8.3e-07 |
| correlated, MLP | `gumbel` | 0.5535 | **0.0000** | 0 | 8.1e-07 |

Mean margins are comparable between the two starts, and projection stays inactive, so
the variant does not destabilize integration. **But the minimum margin collapses to
~1e-4 or below under the Gumbel start**: a small fraction of samples end at a near-tie
where `argmax` is decided by float noise. Under `1/K` every sample shares one trajectory,
so the minimum equals the mean and this never shows up. This is a property of the
variant, not a defect, but the margin distribution (not only its mean) should be reported
in Phase 6, and near-ties should be counted.

### Exploratory alternatives (not in the committed script)

Measured once with the Bayes oracle at 20k samples, for context only. These are **not**
reproducible from `verify_gumbel_phase3.py` and are not retained options:

| Start | single TV | correlated TV | note |
| --- | --- | --- | --- |
| training marginal: `k ~ law`, `softmax((e_k + g/β)/τ_max)` | 0.124 | 0.053 | Best on the correlated law, but uses the data class prior, which the plan excludes from the path. |
| `Dirichlet(1,…,1)` | 0.079 | 0.293 | The literal "uniform over the simplex" reading. Over-disperses badly on the correlated law (27/27 configurations populated against a 5-configuration support). |

So the improvement is not "any noise helps". The Gumbel start is the principled choice
because it reuses the training path's own noise structure and needs no data prior.

## Why the Gumbel start is defensible as a reading of the paper

1. **The paper is internally ambiguous.** Algorithm 2 reads "*Sample* uniform
   distribution `x_0 ← 1/V`" — the verb says draw, the assignment says barycenter.
   Section 2.1 describes `x_0` as "a prior uniform distribution over the simplex … with
   an equal probability of sampling `x` near any vertex", which is a distribution over
   the simplex, not its centre. The barycenter has probability 1 of being at the centre
   and zero probability of being near any vertex, so the two passages cannot both be
   read literally.
2. **`1/K` is a train/inference mismatch.** At training time the state at `t=0` is
   `softmax((e_k + g/β)/τ_max)`, whose measured mean absolute deviation from uniform is
   **0.0222** (`K=5`, per-draw mean; sample max 0.1238) and **0.0287** (`K=3`). The
   denoiser is therefore **never shown exactly `1/K`** during training. The Gumbel start
   drops only the one-hot term, whose contribution at `t=0` is a `1/τ_max = 0.1` logit
   shift, so it is much closer to the training marginal than `1/K` is.
3. **The paper's own motivation is diversity.** Its stated reason for Gumbel noise is to
   avoid "overfitting to the training data, increasing the exploration of diverse flow
   trajectories" (§1). A start that admits exactly one trajectory per model is at odds
   with that goal.

The variant is still recorded as an **[adaptation]**, because Algorithm 2's printed line
is what it is.

## Necessary but not sufficient: the field is a replicator equation

The marginal field is `u = (λ/τ)(x ⊙ p − x⟨x, p⟩)`. If `p` barely depends on `x_t`, this
is a replicator equation with a fixed fitness vector, and it drives **every** interior
start to the vertex `argmax p`. The start only changes how fast.

This is tested directly
(`test_a_near_constant_denoiser_collapses_from_either_start`): a denoiser with a constant
bias and a `1e-3` input coupling yields a single outcome from *both* starts. A stochastic
start only produces diversity when the denoiser is genuinely sensitive to its input —
which the exact posterior is, because `x_t` is an invertible function of `e_k + g/β` at
known `t`.

Two consequences:

- Diversity cannot be read off the start alone; it depends on the denoiser's input
  sensitivity, which is an empirical property of the trained model.
- The same argument applies to the Phase 4 hypothesis below: coordinate context supplies
  diversity only to the extent the EGNN's categorical head actually varies with it.

## What this does *not* establish

- **Nothing about coordinate context.** The synthetic cases have no coordinates, no atom
  counts, no masks, and 1 or 3 variables rather than up to 29 atoms plus pairs. Whether
  EGNN context alone would supply diversity from a `1/K` start — the claim in point 6 of
  the plan — is still untested, and this work does not settle it. It is now a question
  that can be asked with a working fallback in hand rather than as a single hypothesis.
- **Nothing about QM9.** TV ≈ 0.10–0.14 on a 5-class toy is not a statement about atom
  type distributions on real molecules. These numbers are the reference point for
  reading the Phase 6 categorical distributions, as the plan intends.
- **Nothing about charges or bonds.** Only atom-type-shaped variables were exercised.
  The start is mask- and symmetry-correct by construction and tested for bonds
  (`test_bond_start_can_be_mirrored_symmetrically`), but no bond law has been recovered.
- **Residual gap to the true law.** Even at its best the variant leaves TV ≈ 0.10–0.14,
  and the trained MLP is worse than the oracle (0.138 vs 0.099). Part of that is the
  Eq. 13 / Eq. 10 mismatch the plan already records as property 3 (measured per-draw max
  |Δ| mean 0.372, ~88% of the Eq. 10 norm): the inference field is not the time
  derivative of the training interpolant, so exact transport was never guaranteed.
  [`GUMBEL_INCREASING_SIGNAL_PATH.md`](GUMBEL_INCREASING_SIGNAL_PATH.md) specifies the
  variant that removes that mismatch; it remains unimplemented.

## Implementation

- `src/flows/categorical/base.py` — `gumbel_start_state(...)`, alongside the existing
  `uniform_state(...)`. Draws exactly `mask.sum() * K` uniforms through the shared
  `sample_gumbel`, so padding, diagonal pairs and lower-triangle bond slots consume no
  randomness and padded width does not shift the RNG stream.
- `src/flows/categorical/gumbel_flow.py` — `GumbelPathConfig.init` (validated against
  `INITIALIZATIONS = {"gumbel", "uniform"}`, default `"gumbel"`), the
  `stochastic_start` property, dispatch in `GumbelSoftmaxPath.initial_state(...)`, and
  `generator` / `init` parameters on `sample(...)`. `CategoricalSamples.init` records
  which start was actually used.
- Bond handling is unchanged: draw once per canonical `i < j` pair and mirror, so the
  two directed slots stay bitwise identical.
- Reproduce with `python scripts/verify_gumbel_phase3.py --num-samples 20000`, which now
  reports both starts for both denoisers in every case.

Tests (`tests/test_gumbel_flow.py`, 100 pass): the paper-reproduction checks — oracle
endpoint reference values, the literal Algorithm 2 loop, the projection-activation
stress case — are pinned to `init="uniform"`, since those references are defined from the
`1/K` start. New coverage: config default and validation, closed form of the start, its
simplex and near-uniform statistics, no RNG consumption on padding, bond mirroring,
seed reproducibility, the collapse contrast, and the near-constant-denoiser case.

## Open items

1. ~~The plan document is inconsistent with the default.~~ **Resolved:**
   `EGNN_AND_GUMBEL_IMPLEMENTATION.md` now specifies both starts throughout, including
   the `init` config row, the bond-pair initialization, the ablation grid, the RNG-stream
   list, and the acceptance checklist. The class-frequency-prior exclusion is unchanged.
2. **Phase 4 tests point 6's remaining claim.** Sample the joint model from both starts
   on one checkpoint and report the generated atom-type distribution and distinct-sample
   counts for each; this is now a Phase 4 deliverable in the spec. If `"uniform"`
   produces diverse molecules, the original point 6 held and the variant was
   unnecessary; if not, the fallback is already measured. Note the replicator argument
   above: a collapse there should be diagnosed against the EGNN head's sensitivity to
   coordinate context, not against the start alone.
   **Status (2026-11-24): measured, and the answer is mixed.** The cluster run
   (`outputs/phase4/coord_atom_B32_3M_eval.json`, 2,000 samples per start, 100 steps,
   identical counts and coordinate prior noise) gives:

   | | `gumbel` | `uniform` | Matched-count train reference |
   | --- | --- | --- | --- |
   | Within-count modal share | 0.211 | 0.385 | 0.319 |
   | Distinct compositions | 366 | 186 | 227 |
   | Excess over atom counts | 345 | 165 | 206 |
   | Atom-type TV to train | 0.059 | 0.124 | 0 |
   | N / O frequency (train 0.057 / 0.077) | 0.032 / 0.044 | 0.005 / 0.005 | — |

   - **On diversity, point 6's original claim held.** `"uniform"` does *not* collapse: its
     modal share is close to the training reference and it yields 165 excess compositions.
     With a trained, input-sensitive denoiser, coordinate and count context alone restore
     per-sample diversity from `1/K`. The Phase 3 collapse was a property of
     input-insensitive denoisers, exactly as the replicator argument above predicted, so
     the Gumbel start was not *necessary* for diversity.
   - **On the generated distribution, `"uniform"` fails.** It drops N and O by roughly an
     order of magnitude, generating essentially hydrocarbons, at more than double
     `gumbel`'s total variation. This axis was not part of the original claim and is the
     reason the `"gumbel"` default stays — now on measured grounds rather than as a
     precaution.

   The two starts agree on 0.541 of atoms but on only 0.0005 of whole sequences. Full
   record: [`PHASE4_JOINT_EVALUATION.md`](PHASE4_JOINT_EVALUATION.md) §4.2. Neither start
   produces chemically valid molecules at this checkpoint, for reasons that are unrelated
   to the start; see [`PHASE4_SAMPLE_QUALITY.md`](PHASE4_SAMPLE_QUALITY.md).
3. **Report the endpoint-margin distribution, not just the mean**, and count near-ties
   where `argmax` is decided below a declared tolerance. The sampler currently returns
   per-variable margins but only summary statistics are recorded.
   **Status:** `evaluation/categorical_metrics.margin_summary` reports quantiles, the
   minimum and near-ties below a declared tolerance (default `1e-3`) for atom types in
   Phase 4; Phase 6 should reuse it for charges and bonds.
4. **`outputs/` is gitignored** (`.gitignore:44`), so the JSON this file cites is not
   tracked. Decide whether to force-add the Phase 3 record or keep results somewhere
   tracked, otherwise these numbers are not recoverable from a fresh clone.
5. ~~**Charges and bonds are unexercised.**~~ **Closed 2026-11-26** by
   [`PHASE5_PLAN.md`](PHASE5_PLAN.md) §12.5, with the exact posterior, through both
   the Phase 3 and the Phase 5 samplers. On balanced laws the `gumbel` start
   approaches the law: charge-shaped `K=3` TV 0.056, bond-shaped `[B,N,N,5]` on the
   upper triangle TV 0.084–0.090, every class reached, bonds bitwise symmetric
   throughout. `uniform` collapses to the argmax, as for atoms. **New finding:** on
   QM9-shaped laws, classes at about 1 % or below are not generated at all, even by the exact
   posterior. That covers ±1 charges and double, triple and aromatic bonds, and N and O
   fall to 0.014 / 0.035 against 0.057 / 0.077. The marginal field is a replicator
   equation that amplifies the majority class when the posterior carries no context.
   Pinned by `tests/test_gumbel_flow.py::ChargeAndBondRecoveryTests`.
