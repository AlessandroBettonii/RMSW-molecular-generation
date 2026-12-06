# Fisher-Flow run 1 against the Phase 5 Gumbel-Softmax baseline, and against the paper

**Date:** 2026-12-05
**Status:** both runs are complete and scored. Every number below was read out of the two
eval JSONs, not retyped from a log. Two things the pre-registration asks for are **not** here
and are owed: the *paired* bootstrap intervals, and an RDKit validity number (Phase 6).

| Arm | Checkpoint | Report |
| --- | --- | --- |
| Gumbel-Softmax (Phase 5) | `checkpoints/joint/full_L9H256_B32_S93750/best.pt` | `outputs/phase5/full_L9H256_B32_S93750_eval.json` |
| Fisher-Flow (run 1) | `checkpoints/joint/fisher_full_L9H256_B32_S93750/best.pt` | `outputs/fisher/fisher_full_L9H256_B32_S93750_eval.json` |

Held identical, and verified from the two manifests: 9 layers / 256 hidden (8,787,935
parameters, both), batch 32, LR 1e-4, 93,750 steps (both stopped at global step 93,713),
seed 0, all loss weights 1.0, no time weighting, the same train/val split with the same
SHA-256 (`cf5706a5…` / `fa5269dd…`, 96,663 / 19,835 molecules), the same atom-count prior,
2,000 samples at 100 steps, and the same evaluation code, reference set and noise ladder.
**The two runs differ only in the categorical path.** OT coupling is off, so this is not the
paper's headline instantiation (`FISHER_FLOW_IMPLEMENTATION.md` §11.3).

The Fisher checkpoint was sampled under both inference fields from identical atom counts and
prior noise. `eq28` is the primary by §22.5.1; `mixture_logs` is reported beside it because
the two disagree materially and the disagreement is itself a result.

---

## 1. Headline

Fisher-Flow **improved the checkpoint and degraded the samples.** Validation coordinate MSE
fell 0.674 → 0.511 (−24 %) and every rare bond class moved toward QM9, but molecule stability
fell 0.3915 → 0.0820, a factor of 4.8.

| | QM9 reference | Phase 5 `gumbel` | Fisher `eq28` | Fisher `mixture_logs` |
| --- | --- | --- | --- | --- |
| **EDM molecule stability** (`neutral`) | 0.9512 | **0.3915** | 0.0820 | 0.1230 |
| **EDM atom stability** (`neutral`) | 0.9935 | **0.9096** | 0.8406 | 0.8643 |
| Validation coordinate MSE, fixed draws | — | 0.6738 | **0.5106** | (same checkpoint) |
| Best validation loss (`total`, not comparable across paths) | — | 0.9329 | 0.7738 | — |

The `total` loss and the per-field cross-entropies are **not** comparable between the two
paths (§3 of the implementation plan, I14): the Fisher floor is exactly zero for `t > 1/2`
while the Gumbel floor is flat in `t`. The coordinate MSE *is* comparable — both arms use the
identical continuous coordinate flow on bitwise identical noise — and so is everything in
sample space.

---

## 2. The checkpoint improved, and the per-`t` table says why

This is the table §1.2 item 1 of the implementation plan named in advance as the place to look.
Both columns are fixed-draw validation losses on the same 19,835 molecules in the same `t` bins.

| `t` bin | coord P5 | coord Fisher | change | atom CE P5 | atom CE Fisher | atom acc P5 | atom acc Fisher | bond CE P5 | bond CE Fisher |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [0.0, 0.1) | 0.715 | 0.719 | +0 % | 0.257 | **0.931** | 0.904 | **0.602** | 0.118 | **0.379** |
| [0.1, 0.2) | 0.835 | 0.861 | +3 % | 0.261 | **0.564** | 0.904 | **0.777** | 0.116 | **0.247** |
| [0.2, 0.3) | 0.919 | 0.908 | −1 % | 0.250 | 0.210 | 0.910 | 0.918 | 0.116 | 0.101 |
| [0.3, 0.4) | 0.952 | 0.722 | **−24 %** | 0.249 | 0.030 | 0.907 | 0.988 | 0.113 | 0.011 |
| [0.4, 0.5) | 0.931 | 0.552 | **−41 %** | 0.235 | 0.001 | 0.915 | 1.000 | 0.102 | 0.000 |
| [0.5, 0.6) | 0.820 | 0.436 | **−47 %** | 0.198 | 0.000 | 0.928 | 1.000 | 0.080 | 0.000 |
| [0.6, 0.7) | 0.642 | 0.328 | **−49 %** | 0.145 | 0.000 | 0.949 | 1.000 | 0.051 | 0.000 |
| [0.7, 0.8) | 0.410 | 0.211 | **−48 %** | 0.076 | 0.000 | 0.973 | 1.000 | 0.020 | 0.000 |
| [0.8, 0.9) | 0.235 | 0.146 | −38 % | 0.024 | 0.000 | 0.992 | 1.000 | 0.003 | 0.000 |
| [0.9, 1.0) | 0.282 | 0.229 | −19 % | 0.008 | 0.000 | 0.998 | 1.000 | 0.001 | 0.000 |

All entries are rounded to three decimals: the Fisher `0.000` and `1.000` cells above
`t = 0.4` are not exactly zero and one, and reading 1 gives them to full precision.

Three readings, in order of confidence.

1. **§14.1 was confirmed on real data.** Above `t = 0.6` atom accuracy is exactly 1.000000 in
   every bin and the atom cross-entropy is at most 3.2e-07 — zero to float precision, not
   literally zero. The two bins around the threshold show the predicted margin collapse rather
   than a clean step: `[0.4, 0.5)` is at CE 1.4e-03 / accuracy 0.99959 (the threshold lies
   inside the bin) and `[0.5, 0.6)` at CE 1.0e-04 / accuracy 0.99990, because the
   identifiability margin of §14.1 vanishes as `t → 1/2⁺` and is numerically marginal just
   above it. The consequence the plan cared about holds regardless: **99.99 % of the atom,
   charge and bond loss falls below `t = 1/2`**
   (`fisher_diagnostics.share_of_term_below_half`: atom 0.99994, charge 0.99996, bond 0.99987),
   so half the training budget is spent on a solved problem. Max `|logit|` reached 49.6 / 30.6 /
   62.0 for atom / charge / bond, i.e. the `logit_clamp = 15` field was not what bounded them —
   the clamp applies to the path, and the unbounded-logit prediction of §14.3 held.
2. **The coordinate gain is where the plan predicted and is almost certainly a path effect.**
   The −41 % to −49 % band sits exactly in `[0.4, 0.8)`, where the Fisher state becomes
   informative about the clean graph and the Gumbel state does not (its own-state posterior is
   flat in `t`). The coordinate stream is bitwise identical between the arms, so the coordinate
   head's input is the only thing that changed. This is the mechanism §1.2 item 1 asked for,
   and it reproduced.
3. **The categorical heads are weakest in exactly the two bins sampling starts from.** At
   `t ∈ [0, 0.1)` the Fisher atom CE is 0.931 against that bin's marginal of 1.107 — only 16 %
   better than knowing nothing — with accuracy 0.602, while Gumbel is at 0.257 and 0.904. Bond
   CE is 0.379 against a 0.441 marginal. (The context-free value from the train class
   statistics is 1.079 for atoms and 0.411 for bonds; the per-bin marginals quoted here are the
   same quantity measured on the bin's own validation draws.) Sampling integrates **from
   `t = 0` upward**, so the Fisher
   sampler's first and least recoverable steps are taken with a near-uninformative categorical
   head, and by the time the head is perfect the composition is already committed. This is the
   candidate mechanism for §4's sample regression. It is a reading, not a proof: it is
   consistent with every composition-level number in §3 but no ablation here isolates it.

The abandon criterion of §22.5.1 C ("the model learned only the `t > 1/2` half") is **not**
met: 0.931 is below the 1.107 context-free value and the model is already at 0.210 by
`[0.2, 0.3)`. It learned the lower half, just poorly at the very bottom.

**Numerics passed.** Decode agreement 1.0000 on all three fields, max norm error 3.0e-07, max
tangency 1.7e-07, zero orthant repairs, zero near-ties. Off-support behaviour matched §14.2
closely. The atom field's infeasible-state rate by `t` decile is 0.0000 for the first three
deciles, then 0.0009 / 0.0064 / 0.0072 / 0.0053 / 0.0046 / 0.0047 / 0.0078 — **it begins
exactly where §14.2 said the caps separate.** Overall rates, per field:

| | atom | charge | bond |
| --- | --- | --- | --- |
| infeasible-state rate | 0.0037 | 0.0048 | 0.0006 |
| feasibility-violation rate | 0.0057 | 0.0061 | 0.0018 |

§14.2 measured 0.0057 infeasible states at 100 steps on the toy with an exact oracle, so the
trained model visits off-support states slightly *less* often than the toy did (0.0037 on
atoms). The distinction matters when quoting these: the infeasible-state rate counts states
with no feasible class at all, the violation rate counts states excluded by the predicted
class's own cap, and they are not the same number.

---

## 3. The samples

2,000 molecules per arm, same counts and prior noise. QM9 column: 5,000 training molecules
through the identical code. Bold marks the arm closest to QM9.

### 3.1 Stability and valence

| Metric | QM9 | P5 `gumbel` | F `eq28` | F `mixture_logs` |
| --- | --- | --- | --- | --- |
| atom stability, `neutral` | 0.9935 | **0.9096** | 0.8406 | 0.8643 |
| molecule stability, `neutral` | 0.9512 | **0.3915** | 0.0820 | 0.1230 |
| atom stability, `charge_aware` | 0.9801 | **0.8979** | 0.8308 | 0.8601 |
| molecule stability, `charge_aware` | 0.7608 | **0.2955** | 0.0640 | 0.1060 |
| atom stability, `permissive` | 0.9917 | **0.9476** | 0.9042 | 0.9219 |
| molecule stability, `permissive` | 0.8980 | **0.5695** | 0.2845 | 0.3600 |
| connected (EDM bond graph) | 0.9996 | **0.8465** | 0.7580 | 0.6965 |
| single fragment at 1.6 Å | 0.9996 | **0.9350** | 0.8330 | 0.7725 |
| H + N + F parity even | 1.0000 | **0.7080** | 0.5195 | 0.5390 |
| over-valent atoms | 0.0030 | **0.0371** | 0.0659 | 0.0510 |
| under-valent atoms | 0.0035 | **0.0533** | 0.0935 | 0.0847 |
| H–H bonds | 0.0000 | **0.0005** | 0.0085 | 0.0030 |

Per-element `neutral` stability, with the atom counts that back the rates:

| Element | QM9 | P5 `gumbel` | F `eq28` | F `mixture_logs` |
| --- | --- | --- | --- | --- |
| H | 1.0000 | **0.9855** (18,628) | 0.9766 (17,299) | 0.9787 (18,096) |
| C | 0.9886 | **0.8424** (12,897) | 0.7423 (12,945) | 0.7752 (12,744) |
| N | 0.9572 | **0.6974** (2,214) | 0.5512 (3,084) | 0.5665 (2,383) |
| O | 0.9987 | **0.8756** (2,235) | 0.7693 (2,610) | 0.7840 (2,704) |
| F | 1.0000 | 1.0000 (**4**) | 0.7750 (40) | 0.7255 (51) |

The F row carries no weight: Phase 5 generated four fluorines in 2,000 molecules, so its 1.000
is 4/4. Fisher generated 40 and 51, which is closer to the training frequency (0.0013) but
still too few to compare rates on.

### 3.2 Bonds — Fisher's clear win

| Metric | QM9 | P5 `gumbel` | F `eq28` | F `mixture_logs` |
| --- | --- | --- | --- | --- |
| bonded-only SINGLE | 0.9048 | 0.9116 | **0.8965** | 0.9015 |
| bonded-only DOUBLE | 0.0329 | 0.0188 | **0.0350** | 0.0352 |
| bonded-only TRIPLE | 0.0153 | 0.0068 | 0.0096 | **0.0136** |
| bonded-only AROMATIC | 0.0470 | 0.0628 | 0.0589 | **0.0496** |
| bonded pairs / molecule | 18.64 | 19.03 | 19.00 | **18.29** |
| molecules with an aromatic bond | 0.1608 | **0.2210** | 0.3000 | 0.2640 |
| molecules with a triple bond | 0.2472 | 0.1220 | 0.1680 | **0.2290** |
| TV of the all-pairs bond mix to QM9 | 0.0004 | 0.0054 | 0.0033 | **0.0022** |
| bond graph identical to the geometry's | 0.9930 | 0.6625 | 0.7930 | **0.8660** |
| edge precision / recall | 1.00 / 1.00 | 0.976 / 0.995 | 0.982 / 0.998 | **0.989 / 0.999** |
| bond-order agreement | 0.9919 | **0.9794** | 0.9505 | 0.9597 |
| atom valence OK from predicted bonds | 0.9764 | **0.9595** | 0.8481 | 0.8690 |
| molecule valence OK from predicted bonds | 0.7510 | **0.5555** | 0.0825 | 0.1115 |

Counts behind the rare classes, which are small: DOUBLE 716 → 1,330 / 1,289 and TRIPLE 260 →
364 / 498 pairs. Phase 5's deficit was the single sharpest categorical flaw in §1.2 item 2
(DOUBLE −43 %, TRIPLE −55 % of bonded pairs against QM9). **Fisher closed the DOUBLE gap
completely** (0.0350 and 0.0352 against QM9's 0.0329) and closed roughly a third to a half of
the TRIPLE gap. The bond head also agrees with its own geometry far more often
(0.79 / 0.87 against 0.66).

The last two rows are the counterweight, and they are the story of this run in miniature: the
bond head emits a more QM9-like *distribution* of bond orders and a graph that matches its own
coordinates better, yet the molecules it assembles are far less valence-coherent
(0.0825 against 0.5555). Better marginals on a worse molecule.

### 3.3 Charges

| Metric | QM9 | P5 `gumbel` | F `eq28` | F `mixture_logs` |
| --- | --- | --- | --- | --- |
| N⁺ per molecule | 0.1564 | 0.2455 | 0.3420 | **0.1445** |
| molecules with a charged atom | 0.2018 | **0.2705** | 0.4925 | 0.2400 |
| net-neutral molecules | 0.8220 | 0.7415 | 0.5530 | **0.7705** |
| charge frequency −1 / +1 | 0.0037 / 0.0104 | 0.0027 / 0.0148 | 0.0104 / 0.0283 | **0.0048 / 0.0106** |
| TV of the charge mix to QM9 | 0.0006 | 0.0041 | 0.0241 | **0.0009** |

The two inference fields split hardest here. `eq28` roughly doubles Phase 5's N⁺ excess and
invents element–charge states QM9 never shows in this reference (`C+` 306, `C-` 120, `O+` 25,
`H+` 4, `H-` 3, against a QM9 by-element profile of `N+` 782, `N-` 283, `C+` 154, `C-` 36,
`O-` 14 in 5,000 molecules). `mixture_logs` is the best charge model in the table, Phase 5
included.

### 3.4 Composition diversity and geometry

| Metric | QM9 (matched counts) | P5 `gumbel` | F `eq28` | F `mixture_logs` |
| --- | --- | --- | --- | --- |
| distinct compositions / 2,000 | 227 | **338** | 497 | 482 |
| within-count modal share | 0.3190 | **0.2445** | 0.1175 | 0.1515 |
| atom-type TV to train | — | **0.0165** | 0.0365 | 0.0115 |
| atom frequencies H/C/N/O | .512/.352/.057/.077 | .518/.358/.062/.062 | .481/.360/.086/.073 | .503/.354/.066/.075 |
| pair-distance W1 to QM9 | — | 0.0920 | **0.0526** | 0.1309 |
| nearest-neighbour TV | — | **0.1021** | 0.1565 | 0.1248 |
| radius of gyration, mean difference | — | −0.0790 Å | **+0.0310 Å** | +0.0956 Å |

Fisher's compositions are **over**-dispersed: 497 distinct formulas where QM9 at matched counts
has 227 and Phase 5 has 338, and a within-count modal share of 0.1175 against QM9's 0.3190 —
Phase 5 sat between QM9 and Fisher. Together with H-parity 0.52 (QM9 1.00) this says the
Fisher atom head is scattering compositions toward its prior rather than concentrating them on
plausible formulas, which is what a near-uninformative head at `t ≈ 0` (§2 reading 3) would do.
Note that `mixture_logs` has the best atom-type TV in the table (0.0115) while having the same
scattered compositions: matching the *marginal* element frequencies and getting *formulas*
right are different things, and only the second predicts stability.

Phase 5's one known geometric flaw — molecules too compact, Rg −0.079 Å — is gone, and `eq28`
overshoots slightly to +0.031 Å, the smallest magnitude of the three.

---

## 4. The pre-registered decision rule

The rule was frozen on 2026-12-01 in `FISHER_FLOW_IMPLEMENTATION.md` §22.5.1 and copied into
`FISHER_RESULTS.md` §3, before any Fisher number existed. It is judged on `eq28`.

**The rule asks for *paired* molecule-level 95 % bootstrap intervals, and those cannot be
computed yet.** They need the per-molecule results of both arms; `outputs/phase5/` holds only
the Phase 5 eval JSON, not its `_samples.pt`. The intervals below are **one-arm** percentile
bootstraps over the 2,000 Fisher molecules (10,000 resamples, seed 0), which is a weaker
statement than the rule requires: it carries the Fisher arm's sampling noise but not the
pairing. Verdicts marked ⚠ are the ones where this matters — the point estimate sits on the
threshold and only a paired interval can settle them.

### A. Improvement — 1 of 4 met on `eq28`

| Metric | P5 | QM9 | Threshold | F `eq28` (95 % CI) | Met? | F `mixture_logs` |
| --- | --- | --- | --- | --- | --- | --- |
| Bonded-only DOUBLE | 0.019 | 0.033 | ≥ 0.022 | **0.0350** [0.0332, 0.0368] | **yes** | 0.0352 [0.0334, 0.0371] yes |
| Bonded-only TRIPLE | 0.007 | 0.015 | ≥ 0.010 | 0.0096 [0.0086, 0.0106] | **no** ⚠ | 0.0136 [0.0125, 0.0148] yes |
| Molecules with a triple bond | 0.122 | 0.247 | ≥ 0.165 | 0.1680 [0.1515, 0.1845] | **no** ⚠ | 0.2290 [0.2110, 0.2480] yes |
| N⁺ per molecule | 0.246 | 0.156 | ≤ 0.234 | 0.3420 [0.3175, 0.3665] | **no** | 0.1445 [0.1285, 0.1615] yes |

TRIPLE and "molecules with a triple bond" both *improved* on Phase 5 and both land with the
threshold inside the interval, so neither is met under the rule's own "interval must exclude
the threshold" wording. N⁺ did not improve — it got worse.

**`mixture_logs` meets all four**, with every interval excluding its threshold. The rule names
`eq28` as the judged field, so this does not change the verdict; it is a finding about the
inference field and is recorded in §6.

### B. No regression — 2 of 7 met on `eq28`

| Metric | P5 | Threshold | F `eq28` | Met? |
| --- | --- | --- | --- | --- |
| Atom-type TV to train | 0.017 | ≤ 0.025 | 0.0365 [0.0331, 0.0399] | **no** |
| EDM molecule stability | 0.3915 | ≥ 0.3715 | **0.0820** | **no**, by 0.31 |
| EDM atom stability | 0.910 | ≥ 0.900 | **0.8406** | **no**, by 0.07 |
| Validation coordinate MSE | 0.6738 | ≤ 0.6788 | **0.5106** | **yes**, better by 0.163 |
| Within-count modal share | 0.2445 | in [0.20, 0.40] | **0.1175** | **no** |
| Molecules with an aromatic bond | 0.221 | \|x − 0.161\| ≤ 0.060 | 0.3000 (\|Δ\| = 0.139) | **no** |
| Radius of gyration, mean difference | −0.079 Å | ≥ −0.079 Å | **+0.031 Å** | **yes** |

The molecule-stability margin was set at 0.02, about 2 SE, deliberately loose. The observed
drop is 0.31, roughly 15× that margin and far outside any interval, paired or not. The same
holds for atom stability (0.07 against a 0.010 margin). These two do not depend on the missing
pairing.

### C. Outcome

The rule's rows read, in order:

- *Becomes the default* — needs all of A and all of B. **No.**
- *Abandoned* — needs any B failure **and** no A threshold holding. **No**: the DOUBLE
  threshold holds with its interval clear of 0.022.
- *A B-failure with an A-success is reported as a trade-off and resolved by the user, not by
  this rule.* **This is the outcome.**

So by its own pre-committed rule the run is a **trade-off for the user to decide**, not an
abandonment. My reading of that trade-off: Fisher-Flow is not the default and should be kept
as the second selectable path. It bought a real, mechanistically explained 24 % coordinate
improvement and the rare-bond-class fidelity Phase 5 lacked, and it lost a factor of 4.8 in
molecule stability — the number the project is ultimately judged on. The §6 items are cheap
relative to a retrain and all three bear directly on whether the loss is intrinsic to the path
or an artefact of a `t`-distribution that spends half its budget on a solved problem.

---

## 5. Is the Fisher stability comparable to the paper's, against QM9?

**No. It is roughly an order of magnitude below, and so is the Gumbel baseline — the gap is
geometric, not categorical.**

### 5.1 The numbers side by side

Paper Table 3 (`PDF papers/3.2.Fisher.pdf`, verified against the PDF text, p. 9 and the v4
appendix table; 1,000 molecules, "Atoms Stable / Mols Valid / Mols Stable"):

| Source | Atom stability | Molecule stability | Molecule validity |
| --- | --- | --- | --- |
| Fisher-Flow, paper | 0.986 | **0.882** | 0.953 |
| JODO (paper's citation) | 0.994 | 0.987 | 0.989 |
| EquiFM (paper's citation) | 0.994 | 0.932 | 0.944 |
| FlowMol, uniform + endpoint (paper's citation) | 0.989 | 0.842 | 0.969 |
| **QM9 itself, this project's metric** | **0.9935** | **0.9512** | — |
| **This run, Fisher `eq28`** | **0.8406** | **0.0820** | not measured |
| **This run, Fisher `mixture_logs`** | **0.8643** | **0.1230** | not measured |
| **This run, Phase 5 Gumbel** | **0.9096** | **0.3915** | not measured |

Three caveats before reading that table, two of which bite hard.

1. **Molecule validity has no counterpart here.** It is an RDKit sanitization rate; this
   project has no RDKit path before Phase 6. The 0.953 column cannot be compared at all.
2. **The conventions are not identical, and one cited number proves it.** JODO is cited at
   0.987 molecule stability, while this project measures **real QM9 itself at 0.9512** through
   the same metric. A generative model cannot be 3.6 points more stable than its own training
   data, so that figure must rest on a different bond-order table, a different charge
   convention, or a different QM9 subset. (The cited 0.994 atom stabilities sit only 0.0005
   above this project's QM9 reference, which is within the rounding of a three-digit published
   number and proves nothing by itself.) Differences of a few points between papers are
   therefore convention as much as quality, and only large gaps carry information.
3. **The paper's own run is not the configuration here.** It uses FlowMol's backbone
   (Dunn & Koes, the paper's ref 29) and minibatch OT coupling, which is off here, on a much
   larger budget. §22.6 of the implementation plan pre-committed that this comparison "is not
   a reproduction of the paper's QM9 numbers". It is not.

Even allowing generously for all three, 0.082 against 0.882 is not a convention gap.

### 5.2 The σ-ladder puts every number on one axis

The eval reports a calibration ladder: real QM9 geometries perturbed by isotropic Gaussian
noise, keeping true atom types and using no bond information, scored by the same metric. It
converts any stability pair into an effective coordinate error, which is the one axis on which
this project's numbers and the paper's can be compared. Interpolating linearly (*computed*;
a ladder equivalent only, since real model errors are not isotropic):

| Run | atom stability → σ | molecule stability → σ |
| --- | --- | --- |
| Fisher `eq28` | 0.042 Å | 0.050 Å |
| Fisher `mixture_logs` | 0.039 Å | 0.048 Å |
| Phase 5 Gumbel | 0.033 Å | 0.035 Å |
| **Fisher-Flow, paper (0.986 / 0.882)** | **0.011 Å** | **0.012 Å** |
| FlowMol, paper (0.989 / 0.842) | 0.008 Å | 0.015 Å |
| EDM, published 0.82 | — | 0.016 Å |

**The paper's run sits at ≈ 0.012 Å of effective coordinate error; this one sits at ≈ 0.042 to
0.050 Å.** To reach 0.882 molecule stability from here the geometry must improve roughly
four-fold. That is a backbone-and-budget gap — an 8.79M-parameter vanilla EGNN at 93,750 steps
against FlowMol's architecture and training — and the project's §3 argument has said from the
start that the categorical path is not what binds this. The Phase 5 Gumbel arm, at ≈ 0.034 Å,
is nowhere near 0.012 Å either. **No categorical path, Fisher or Gumbel, can close that gap.**

One finding specific to Fisher is visible here. For the paper's numbers and for Phase 5 the two
ladder readings agree (0.011 vs 0.012 Å; 0.033 vs 0.035 Å), which is the signature of errors
distributed as the ladder's isotropic noise is. **For Fisher they disagree by about 20 %**
(0.042 vs 0.050 Å), and in the direction that means its unstable atoms are spread over *more*
molecules than noise of that magnitude would put them. The ladder's σ = 0.05 rung makes it
concrete: it scores atom 0.781 / molecule 0.079, while Fisher `eq28` scores atom 0.841 /
molecule 0.082 — **better atoms, the same molecules.** Fisher is not simply a noisier Phase 5;
it spoils more molecules per bad atom, which is what a composition-level defect
(H-parity 0.52, 497 formulas, valence-OK 0.0825) looks like rather than a precision defect.

### 5.3 Answer

Against QM9 as measured by this project's own code, QM9 is 0.9935 / 0.9512 and this Fisher run
is 0.8406 / 0.0820. The paper reports 0.986 / 0.882 for Fisher-Flow on a different backbone
with OT on. **The run is not comparable to the paper's**, it is not evidence against
Fisher-Flow as a method, and the deficit it shares with the Gumbel baseline is geometric. The
deficit it does *not* share with the Gumbel baseline — the 4.8× molecule-stability drop — is
the real result of this run, and §2 reading 3 names the mechanism to test.

---

## 6. What is owed, in the order I would do it

1. **The paired intervals.** Re-run the Phase 5 eval job to regenerate
   `outputs/phase5/full_L9H256_B32_S93750_samples.pt` (one short GPU job; the seeds are in the
   manifest and the arms share counts and prior noise), then bootstrap both arms jointly. This
   closes the two ⚠ rows in §4 A and is the only thing standing between this document and the
   rule as pre-registered.
2. **The `t`-distribution ablation** (§23.2), already a named ablation. The §2 reading 3
   mechanism predicts that biasing `t` toward `t < 1/2` should move composition quality and
   stability without touching the coordinate gain. It is the cheapest test of whether the
   stability loss is intrinsic to the Fisher path or an artefact of spending half the budget
   above `t = 1/2` where the loss floor is exactly zero.
3. **Settle the inference field.** `mixture_logs` meets all four A thresholds and `eq28` meets
   one; `mixture_logs` is better on molecule stability (0.1230 vs 0.0820), charges (TV 0.0009
   vs 0.0241), atom-type TV (0.0115 vs 0.0365) and bond-graph self-agreement, while `eq28` is
   better on geometry (pair W1 0.0526 vs 0.1309, Rg +0.031 vs +0.096 Å) and single-fragment
   rate. They agree on only 80.9 % of atoms and 5.8 % of full sequences from identical noise,
   so this is a real fork, not a tie. `eq28` is Appendix F.6's scheme and was correctly chosen
   as primary in advance; the evidence now points the other way and the choice should be
   re-made explicitly and recorded, not quietly inverted.
   **Done 2026-12-06:** `mixture_logs` is the default and primary sampler
   (`FISHER_FLOW_IMPLEMENTATION.md` §28.10). It runs on the same checkpoint with 100 steps and argmax
   decoding, so the Gumbel comparison stays matched. The §4 verdict on `eq28` stands as recorded.

## 7. What this document does not claim

Per §22.6, and all of these are binding on the numbers above:

- **Not a reproduction of the paper's QM9 numbers** (0.986 / 0.953 / 0.882): different
  backbone, OT off, no RDKit, provisional split provenance, a small fraction of the usual
  budget.
- **Not a comparison against the paper's Gaussian-prior / endpoint / cosine SimplexFlow
  variant**, which the paper itself reports as substantially better than its headline. "Fisher
  was worse here" is a statement about the path this project implements.
- **Not a verdict on Fisher-Flow in general**, and not one on molecule stability as a fixable
  categorical property — §5.2's ladder says the binding constraint is the geometry.
- **No "better path" claim from cross-entropy.** The per-field floors differ by construction.
- **One seed per arm.** The intervals quoted cover sampling noise over 2,000 molecules, never
  training noise. Two runs separated by 0.31 in molecule stability would need replicate
  training runs to be called a path effect with confidence, and there are none.
- **Nothing about chemical validity**, which waits on Phase 6's decoder gates.
