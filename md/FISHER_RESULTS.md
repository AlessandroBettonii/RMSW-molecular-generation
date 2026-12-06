# Fisher-Flow run 1: training and molecule generation

**Status:** run and scored. §3 and §4 were written before the run (gate C-e of [`FISHER_FLOW_IMPLEMENTATION.md`](FISHER_FLOW_IMPLEMENTATION.md) §25) and are frozen; they are reproduced here unchanged. §5 was filled in afterwards, on 2026-12-05, from the two eval JSONs. **The outcome is §3 C's "trade-off, to be decided by the user".** The full side-by-side comparison, the per-`t` evidence and the comparison against the paper are in [`FISHER_vs_GUMBEL.md`](FISHER_vs_GUMBEL.md).
**Date:** 2026-12-05 (§1–§4 frozen 2026-12-01)

## 1. Goal

The same as for the Gumbel-Softmax path: train one EGNN on QM9, then generate molecules from it. The model covers four fields: coordinates, atom types, formal charges and bonds. Fisher-Flow replaces the categorical path on atom types, charges and bonds.

## 2. Runs

| Step | Job | Output |
| --- | --- | --- |
| Training | `jobs/fisher_train_full.slurm` | `checkpoints/joint/fisher_full_L9H256_B32_S93750/{best,last}.pt`, `logs/fisher_full_L9H256_B32_S93750.log` |
| Generation and scoring | `jobs/fisher_eval.slurm` | `outputs/fisher/fisher_full_L9H256_B32_S93750_eval.json`, `..._samples.pt` |

**Recipe:** 9 layers, hidden width 256 (8.79M parameters), batch 32, learning rate 1e-4, 93,750 optimizer steps, seed 0, all loss weights 1.0, no time weighting.

**Generation:** 2,000 molecules, 100 steps, seed 0, from the `uniform_sphere` start. The checkpoint is sampled under two inference fields from identical atom counts and noise: `eq28` (primary) and `mixture_logs` (reported beside it). **Since 2026-12-06 `mixture_logs` is the primary sampler** ([`FISHER_FLOW_IMPLEMENTATION.md`](FISHER_FLOW_IMPLEMENTATION.md) §28.10). This is an inference-time switch on the same checkpoint, with 100 steps and argmax decoding unchanged. The frozen §3 rule and its §5 verdict stay judged on `eq28`.

**Comparator:** the Gumbel-Softmax Phase 5 run `full_L9H256_B32_S93750`, `gumbel` start, report `outputs/phase5/full_L9H256_B32_S93750_eval.json`. It has the same recipe, data, seeds and sample count. The two runs differ only in the categorical path.

## 3. Decision rule (fixed 2026-12-01, from §22.5.1)

Judged on `eq28`.

### A. Improvement

Fisher-Flow becomes the default only if **all** of these hold, each with the paired molecule-level 95 % bootstrap interval excluding the threshold.

| Metric | Phase 5 | QM9 | Threshold |
| --- | --- | --- | --- |
| Bonded-only DOUBLE share | 0.019 | 0.033 | `>= 0.022` |
| Bonded-only TRIPLE share | 0.007 | 0.015 | `>= 0.010` |
| Molecules with a triple bond | 0.122 | 0.247 | `>= 0.165` |
| N+ per molecule | 0.246 | 0.156 | `<= 0.234` |

### B. No regression

**All** of these must hold, each against Phase 5 and judged on the paired interval.

| Metric | Phase 5 | Threshold |
| --- | --- | --- |
| Atom-type total variation to train | 0.017 | `<= 0.025` |
| EDM molecule stability | 0.3915 | not worse by more than 0.02 |
| EDM atom stability | 0.910 | not worse by more than 0.010 |
| Paired validation coordinate MSE, fixed draws | 0.6738 | not worse by more than 0.005 |
| Within-count modal share | 0.2445 | in `[0.20, 0.40]` |
| Molecules with an aromatic bond (QM9 0.161) | 0.221 | `abs(x - 0.161) <= 0.060` |
| Radius of gyration, mean difference to the reference | -0.079 A | not worse than -0.079 A |

### C. Outcome

| Outcome | Condition |
| --- | --- |
| Fisher-Flow becomes the default | all of A and all of B |
| Retained as a second, selectable path (the expected outcome, not a failure) | some of A hold, or the changes sit inside the bootstrap interval, with B intact |
| Abandoned | any B threshold fails and no A threshold holds, or the numerics cannot be made to pass in float32 at molecule scale, or the per-`t` diagnostics show that the model learned only the `t > 1/2` half |
| Trade-off, to be decided by the user | a B threshold fails while an A threshold holds |

### D. Reading limits

- One training run per path is one seed. The paired bootstrap covers sampling noise over the 2,000 molecules, **not training noise**.
- The molecule-stability margin (0.02) is about 2 standard errors of the paired estimate. It is deliberately loose.
- Per-field cross-entropy is never a threshold. All thresholds are in sample space, except the coordinate MSE.
- Rare-class counts (DOUBLE, TRIPLE, N+) are small and are reported with their intervals.
- These numbers are frozen. Changing one after a Fisher number exists voids the pre-commitment and must be recorded as such.

## 4. What this run may not claim (from §22.6)

- **Not a fix for molecule stability.** A stability difference against Phase 5 is attributed to the categorical path only with the per-`t` coordinate-loss evidence of §1.2 item 1 beside it.
- **Not a reproduction of the Fisher-Flow paper's QM9 numbers.** The backbone, features, data split and training budget differ.
- **Not a verdict on Fisher-Flow in general.** The comparison covers the path this project implements, not the paper's Gaussian-prior / endpoint / cosine SimplexFlow variant, and not its configuration with optimal-transport coupling, which is off here.
- **Nothing about chemical validity** before the decoder gates of Phase 6.
- **No "better path" claim from raw per-field cross-entropy**, which is not comparable across paths.

## 5. Results

### 5.1 Training

| Item | Value |
| --- | --- |
| Slurm job ids | training `6205209`, generation and scoring `6207257` |
| Wall clock | training 1 h 42 min (13:25:00 → 15:07:33, one GH200); scoring 3 min 10 s (16:15:01 → 16:18:11) |
| Steps reached | 93,713 of the 93,750 budget, 31 epochs (Phase 5 stopped at the same step) |
| Best validation loss, epoch | 0.77378 at epoch 31, the last — still falling, no overfitting (Phase 5: 0.93294, also epoch 31) |

The `total` loss is **not** comparable across the two paths (§4, and I14 of the implementation
plan): the Fisher categorical floor is exactly zero above `t = 1/2` while the Gumbel floor is
flat in `t`, so the lower number is not a better fit. The per-field validation terms were
coordinates 0.5106, atom 0.1726, charge 0.0171, bond 0.0735. Only the coordinate term is
comparable to Phase 5's (0.6738), because both arms run the identical continuous coordinate
flow on bitwise identical noise, and on that term Fisher is **better by 0.163 (−24 %)**.
Numerics passed in float32: decode agreement 1.0000 on all three fields, zero orthant repairs,
zero near-ties, max norm error 3.0e-07.

### 5.2 Generated molecules

The ten rows of §3, in §3's order. `A`/`B` marks which rule the row belongs to and whether it
is met on `eq28`, which §3 names as the judged field. Intervals are in §5.4.

| Metric | Rule | Phase 5 (`gumbel`) | Fisher `eq28` | Fisher `mixture_logs` | QM9 |
| --- | --- | --- | --- | --- | --- |
| Bonded-only DOUBLE share | A ✅ | 0.019 | **0.0350** | 0.0352 | 0.033 |
| Bonded-only TRIPLE share | A ❌ | 0.007 | 0.0096 | 0.0136 | 0.015 |
| Molecules with a triple bond | A ❌ | 0.122 | 0.1680 | 0.2290 | 0.247 |
| N+ per molecule | A ❌ | 0.246 | 0.3420 | 0.1445 | 0.156 |
| Atom-type total variation to train | B ❌ | 0.017 | 0.0365 | 0.0115 | — |
| EDM molecule stability | B ❌ | 0.3915 | **0.0820** | 0.1230 | 0.951 |
| EDM atom stability | B ❌ | 0.910 | 0.8406 | 0.8643 | 0.993 |
| Within-count modal share | B ❌ | 0.2445 | 0.1175 | 0.1515 | 0.319 |
| Molecules with an aromatic bond | B ❌ | 0.221 | 0.3000 | 0.2640 | 0.161 |
| Radius of gyration, mean difference (A) | B ✅ | -0.079 | **+0.031** | +0.096 | — |

Validation coordinate MSE on fixed draws (a property of the checkpoint, not of the inference
field): Phase 5 0.6738, Fisher **0.5106** — rule B, met, better by 0.163.

**A: 1 of 4 met. B: 2 of 7 met.** The two A failures on triple bonds are failures only on the
rule's "the interval must exclude the threshold" wording: both *improved* on Phase 5
(0.0068 → 0.0096 and 0.122 → 0.168) but land with the threshold inside the interval. N+ did
not improve; it got worse. The two stability failures are not close: molecule stability fell by
0.31 against a 0.02 margin, atom stability by 0.07 against a 0.010 margin.

**`mixture_logs` meets all four A thresholds and `eq28` meets one.** §3 judges on `eq28`, so
this does not change the verdict, but it is the largest open question the run leaves. The two
fields come from the same checkpoint and the same noise and agree on only 80.9 % of atoms and
5.8 % of full sequences.

### 5.3 Verdict

**§3 C row 4: "a B threshold fails while an A threshold holds" — a trade-off, to be resolved by
the user, not by the rule.** It is not the "abandoned" row, because the DOUBLE threshold holds
with its interval clear of 0.022; and it is not "becomes the default", because five B
thresholds fail.

What was bought: a 24 % coordinate-MSE improvement whose per-`t` profile matches the mechanism
§1.2 item 1 of the implementation plan predicted in advance (−41 % to −49 % in `[0.4, 0.8)`),
the bonded-only DOUBLE share closed onto QM9 (0.0350 against 0.033, from Phase 5's 0.019),
roughly a third of the TRIPLE gap closed, a bond graph that agrees with its own geometry far
more often (0.79 against 0.66), and Phase 5's "too compact" geometry flaw removed.

What was lost: molecule stability by a factor of 4.8, and with it the valence coherence of the
molecule as a whole (molecule-valence-OK 0.5555 → 0.0825, H-parity 0.708 → 0.520).

**Recommendation: do not make Fisher-Flow the default; retain it as the second selectable
path.** The loss is in the one number the project is ultimately judged on, and §5.5 argues the
cause is a property of the path's time profile rather than a bug — which also makes it
testable, and cheaply, by the `t`-distribution ablation of §23.2.

### 5.4 Intervals, and what is still owed

**The paired bootstrap intervals that §3 requires were not computed, and cannot be yet.** They
need the per-molecule results of *both* arms, and `outputs/phase5/` holds only the Phase 5 eval
JSON — its `_samples.pt` was not kept. What exists instead is a **one-arm** percentile bootstrap
over the 2,000 Fisher molecules (10,000 resamples, seed 0), which carries the Fisher arm's
sampling noise but not the pairing:

| Metric | Threshold | Fisher `eq28` (95 % CI) | Met? | Fisher `mixture_logs` (95 % CI) |
| --- | --- | --- | --- | --- |
| Bonded-only DOUBLE | ≥ 0.022 | 0.0350 [0.0332, 0.0368] | yes | 0.0352 [0.0334, 0.0371] yes |
| Bonded-only TRIPLE | ≥ 0.010 | 0.0096 [0.0086, 0.0106] | no ⚠ | 0.0136 [0.0125, 0.0148] yes |
| Molecules with a triple bond | ≥ 0.165 | 0.1680 [0.1515, 0.1845] | no ⚠ | 0.2290 [0.2110, 0.2480] yes |
| N+ per molecule | ≤ 0.234 | 0.3420 [0.3175, 0.3665] | no | 0.1445 [0.1285, 0.1615] yes |
| Atom-type TV to train | ≤ 0.025 | 0.0365 [0.0331, 0.0399] | no | 0.0115 [0.0084, 0.0148] yes |

The two ⚠ rows are the only verdicts the missing pairing could change; the stability failures
are far outside any interval. Owed, in order: (1) re-run the Phase 5 eval job to regenerate its
`_samples.pt` and bootstrap both arms jointly — one short GPU job, which closes §3 as
pre-registered; (2) the `t`-distribution ablation of §23.2, which tests §5.5 directly;
(3) an explicit, recorded decision on the inference field. **Keep both `_samples.pt` files.**

### 5.5 Why Fisher did much worse than Gumbel

A reading of the measurements, not a proven causal chain — no ablation here isolates it, and
there is one seed per arm. It is stated as a prediction so that §23.2 can falsify it.

**It is not the geometry, the numerics or a training failure.** The coordinate MSE *improved*
24 %, the radius-of-gyration flaw was fixed, and `eq28`'s pair-distance W1 is better than Phase
5's (0.0526 against 0.0920). Decode agreement was 1.0000, orthant repairs zero, near-ties zero.
Validation loss fell monotonically to the last epoch. The model is near-perfect above `t = 0.4`.
Nothing broke.

**The per-variable marginals are fine; the joint assignment inside a molecule is what
collapsed.** This is the key observation, and the two halves of it are measured separately:

| | Phase 5 | Fisher `eq28` | QM9 |
| --- | --- | --- | --- |
| bonded-only DOUBLE / TRIPLE (marginals) | 0.019 / 0.007 | **0.035 / 0.010** | 0.033 / 0.015 |
| bond graph identical to the geometry's | 0.663 | **0.793** | 0.993 |
| molecule-valence-OK from predicted bonds | **0.556** | 0.083 | 0.751 |
| H + N + F parity even | **0.708** | 0.520 | 1.000 |
| over- + under-valent atoms | **0.090** | 0.159 | 0.007 |

Fisher's bond head emits a *more* QM9-like distribution of bond orders than Gumbel's and agrees
better with its own coordinates, yet the molecules it assembles are 6.7× less valence-coherent.
H-parity 0.520 is the sharpest single number in the run: parity is a necessary condition for a
neutral closed-shell molecule, it depends only on the composition, and **0.520 is a coin
flip** — the hydrogen count is not being coordinated with the rest of the molecule at all.
Molecule stability is conjunctive (every atom must be right), so defects spread thinly across
many molecules cost molecule stability while barely touching atom stability. That is exactly
what the noise ladder shows: its σ = 0.05 rung scores atom 0.781 / molecule 0.079, while Fisher
scores atom 0.841 / molecule 0.082 — **better atoms, the same molecules.**

**The mechanism: the path's own identifiability property leaves no room to make the joint
coherent.** With the uniform-orthant prior and an unsmoothed one-hot target, §14.1 proves —
and this run confirms at exactly 1.000000 accuracy above `t = 0.6` — that for `t > 1/2` each
variable's clean class is a *deterministic function of its own state*. Three consequences
compound:

1. **Half the training budget teaches nothing.** 99.99 % of the atom, charge and bond loss falls
   below `t = 1/2`. Above it the floor is exactly zero, so the categorical heads receive
   essentially no gradient from half of a uniform-`t` batch. The coordinate head does not share
   this problem (only 73.8 % of its loss is below `t = 1/2`), which is precisely why the
   coordinate term improved while the categorical ones did not.
2. **The signal that remains is concentrated away from where sampling starts.** Fisher's atom
   cross-entropy by `t` bin runs 0.931 → 0.564 → 0.210 → 0.030 → ~0, with accuracy
   0.602 → 0.777 → 0.918 → 0.988. Gumbel's is nearly flat: 0.257 / 0.261 / 0.250 / 0.249 at
   accuracy ≈ 0.91, because its label-to-noise ratio is fixed at `β` and does not vary with `t`.
   Generation integrates **from `t = 0` upward**, so Fisher's first and most consequential steps
   are taken with a head that is only 16 % better than the marginal.
3. **Above `t = 1/2` the heads cannot fix an early mistake, only read it back.** Once the state
   encodes a class deterministically, a "perfect" head above the threshold is decoding its own
   input, not re-deciding. The late phase of generation therefore exerts no pressure toward
   mutual consistency between neighbouring atoms, charges and bonds. All of the joint reasoning
   has to happen below `t = 1/2` — exactly where the heads are weakest. Under Gumbel every
   variable stays genuinely uncertain at every `t`, so the EGNN keeps re-conditioning each
   variable on its neighbours all the way to `t = 1`.

Item 3 is the part specific to Fisher, and it explains the pattern item-by-item: good marginals
(each head is individually well calibrated), bad joints (nothing coordinates them late), a
coin-flip H parity (a whole-composition property, which is the hardest thing to coordinate),
and over-dispersed compositions — 497 distinct formulas against Gumbel's 338 and QM9's 227 at
matched counts, with a within-count modal share of 0.1175 against QM9's 0.319.

**What is *not* the explanation, having been checked:** the class mixes are not smeared toward
the uniform prior. Of the five elements only H and N move in that direction (H 0.512 → 0.481,
N 0.057 → 0.086, i.e. N over-produced 1.5×) while C, O and F move against it, and the bond
field moves *toward* QM9. The charge field under `eq28` is the one field that does shift
cleanly toward uniform (−1 0.004 → 0.010, +1 0.011 → 0.028, neutral 0.985 → 0.961), and it is
also the field `mixture_logs` gets nearly right (TV 0.0009 against 0.0241), so that shift is
specific to the `eq28` field rather than to the path. Off-support queries are real but too rare
to carry the result: 0.37 % of atom variable-steps, in states where the model has no training
signal at all.

**The falsifiable prediction.** If the above is right, biasing the training `t` distribution
toward `t < 1/2` (§23.2, already a named ablation and a config field) should recover molecule
stability and H parity *without* giving back the coordinate improvement, since the coordinate
gain comes from the state being informative at mid `t` and not from the loss profile. If instead
the stability gap survives a `t`-biased retrain, the cause is the path's geometry rather than
its time profile, and this section is wrong.
