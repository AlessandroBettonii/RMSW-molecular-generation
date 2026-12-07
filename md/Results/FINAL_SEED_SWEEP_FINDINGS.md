# Seed sweep findings: Gumbel-Softmax vs Fisher-Rao

Source material for the results report. Covers the 3 training seeds x 3 eval seeds sweep for both
arms, the six training runs behind it, and the RDKit scoring of the same 18 draws.

Aggregated tables: `outputs/seed_sweep/summary.md` (regenerate with `scripts/aggregate_seeds.py`,
passing `--phase5-dir outputs/fullGumbel-phase5 --fisher-dir outputs/fullFisher-phase5
--phase6-dir outputs/phase6`).

Statistics convention throughout: training seeds are the unit of replication. Each metric is first
averaged over a training seed's three eval seeds, then summarised across the three training seeds as
`mean +- sd`. Paired differences are formed per training seed. `k/n` is the number of training seeds
with a positive difference.

---

## 1. Headline

On three training seeds, this implementation of Fisher-Rao does not beat Gumbel-Softmax at molecular
generation on QM9. Fisher has the lower validation loss and loses on molecule stability, valence
coherence and RDKit validity, with 0/3 training seeds favouring it on any of those.

Three findings carry most of the weight for the report:

1. **The lower validation loss does not carry over to generation.** Fisher's whole advantage in total
   validation loss sits in the coordinate term, and it appears only at `t >= 0.3`, where its
   categorical loss has already collapsed to zero because the clean class is readable from the
   variable's own state (section 3). The coordinate gain is a real property of the model, but it is
   measured under different conditioning and does not buy better molecules.
2. **Fisher's bond-type marginals improve, but placement does not become coherent.** It matches QM9's
   DOUBLE/TRIPLE frequencies better than Gumbel and aligns its bond graph with its geometry better,
   yet emits 545 aromatic bonds outside any ring per 2,000 molecules against QM9's 0 and Gumbel's 104,
   and valence errors dominate its failures (section 6).
3. **Fisher's uniqueness and novelty are not evidence of coverage.** They coincide with radical-laden,
   fragmented, off-distribution output (section 7).

Why this happens (the path's identifiability leaving no pressure toward joint coherence) is the
project's own hypothesis, stated in full with its run-1 evidence in section 6.4. This sweep is
consistent with it and does not test it; the test is the `t`-distribution ablation of
`FISHER_FLOW_IMPLEMENTATION.md` section 23.2 (see section 13).

Scope: one Fisher configuration (the project's first run: uniform `t`, identity schedule, endpoint
parameterisation, no OT coupling), 31 epochs, compared with the Gumbel arm that went through Phases
3-5. This is not a verdict on Fisher-Flow in general, and not a reproduction of the Fisher-Flow
paper's QM9 numbers: the backbone, features, split provenance and training budget all differ, and OT
coupling is off here (claim limits, `FISHER_FLOW_IMPLEMENTATION.md` section 22.6; see section 12).

---

## 2. Setup and sanity checks

Both arms: EGNN, 9 layers, hidden 256, 8.79M parameters, batch 32, 93,750 optimizer steps
(31 epochs), lr 1e-4, QM9 with 96,663 train / 19,835 validation molecules. Sampling: 2,000 molecules
per draw at 100 steps, argmax decoding. Every run stopped at global step 93,713 of the 93,750 budget,
and one training run costs about 1 h 42 min on a single GH200 -- worth stating, because the budget is
the main reason both arms sit far below the QM9 ceiling (section 13 item 5).

Arms compared:

- `gumbel` -- Phase 5 checkpoint, `gumbel` init (the primary Gumbel arm).
- `uniform` -- same checkpoint, uniform init. Reported only as a control; it is broken.
- `fisher_mixture_logs` -- Fisher checkpoint under the primary inference field.
- `fisher_eq28` -- same checkpoint under the paper's Eq. 28.

Checks that passed, worth stating once in the report so the comparison is not questioned later:

- All 18 eval reports and all 18 RDKit reports present; filename seeds match the seeds recorded
  inside each report.
- All six training logs are distinct runs (distinct md5, distinct per-epoch losses).
- The frozen coordinate baseline is bit-identical across arms (coordinate-only pair-distance
  W1 = 0.03753, single-fragment at 1.6 A = 0.5342 in both directories), so the shared coordinate
  checkpoint is genuinely shared.
- Sampler numerics are clean in both arms: zero projection activations, max tangency and simplex-sum
  errors ~1e-7, zero bond asymmetry. The quality gap is not a numerical bug.
- The Fisher path's own float32 checks also passed on run 1, which is where they were measured:
  decode agreement 1.0000 on all three fields, zero orthant repairs, zero near-ties, max norm error
  3.0e-07. Nothing in the geometry of the simplex parameterisation is silently failing.
- RDKit gate G6 (real QM9 through the decoder) identical in all 18 reports: validity 0.997941, PASS.
- `max_abs_logit` reaches 48-63 against `logit_clamp = 15.0`. Not a bug: the diagnostic is recorded
  pre-clamp and the clamp is sampling-only (`src/flows/categorical/fisher_rao_flow.py`). But logit
  gaps far exceed the 2x cap, so the clamp is active at inference and some of the
  `mixture_logs` vs `eq28` difference passes through it.
- Fisher sampling costs ~6% more wall-clock: 47.7 s vs 45.0 s per 2,000 molecules.

---

## 3. Training: the lower validation loss is confined to t >= 0.3

### 3.1 Final-epoch validation loss

| final-epoch validation | Gumbel (3 seeds) | Fisher (3 seeds) |
|---|---|---|
| total | 0.9339 +- 0.0029 | **0.7749 +- 0.0030** |
| coord | 0.6745 +- 0.0019 | **0.5117 +- 0.0012** |
| atom | **0.1702 +- 0.0012** | 0.1725 +- 0.0016 |
| charge | **0.0170 +- 0.0004** | 0.0171 +- 0.0000 |
| bond | **0.0722 +- 0.0003** | 0.0736 +- 0.0006 |

Both arms trained stably: train-minus-validation gap within +-0.004, seed spread ~0.003, no
overfitting, no instability, no seed pathology. Best epoch = last epoch (31) in all six runs, but with
a decaying learning rate that only shows each run reached the end of its schedule. Both are
budget-limited at 31 epochs; neither is shown to be saturated.

The entire 0.159 total-loss gap is the coordinate term. The three categorical terms are all slightly
*worse* for Fisher.

### 3.2 Why the coordinate gap is not real

Time-resolved validation loss, mean over the three training seeds:

| t bucket | Gumbel coord | Fisher coord | F - G | Fisher atom | Fisher bond |
|---|---|---|---|---|---|
| 0.0-0.1 | 0.7168 | 0.7204 | +0.0036 | 0.9319 | 0.3805 |
| 0.1-0.2 | 0.8412 | 0.8660 | +0.0247 | 0.5577 | 0.2459 |
| 0.2-0.3 | 0.9195 | 0.9011 | -0.0184 | 0.2113 | 0.1006 |
| 0.3-0.4 | 0.9564 | 0.7271 | **-0.2294** | 0.0281 | 0.0109 |
| 0.4-0.5 | 0.9279 | 0.5531 | **-0.3748** | 0.0012 | 0.0001 |
| 0.5-0.6 | 0.8230 | 0.4316 | **-0.3914** | 0.0000 | 0.0000 |
| 0.6-0.7 | 0.6464 | 0.3333 | **-0.3131** | 0.0000 | 0.0000 |
| 0.7-0.8 | 0.4008 | 0.2116 | -0.1892 | 0.0000 | 0.0000 |
| 0.8-0.9 | 0.2295 | 0.1480 | -0.0815 | 0.0000 | 0.0000 |
| 0.9-1.0 | 0.2778 | 0.2222 | -0.0556 | 0.0000 | 0.0001 |

Collapsed to two ranges:

| | Gumbel coord | Fisher coord | diff |
|---|---|---|---|
| `t < 0.3` | 0.8258 | 0.8291 | **+0.0033** |
| `t >= 0.3` | 0.6088 | 0.3753 | **-0.2336** |

Fisher's coordinate advantage exists only at `t >= 0.3`, and that is precisely where its categorical
loss has gone to zero. This is the FISHER_FLOW_IMPLEMENTATION.md section 14.1 identifiability
threshold: above `t ~ 0.52` the clean class is readable off the variable's own state, so the model
can read atom types off its own input, which is the likely reason coordinate prediction becomes easier
(an inference; no ablation isolates it). Where the task is genuinely hard (`t < 0.3`), Fisher is
marginally worse.

Corroborating diagnostic, `share_of_term_below_half` (fraction of each term's total coming from
`t < 0.5`), mean over training seeds:

| coord | atom | charge | bond |
|---|---|---|---|
| 0.7381 | 1.0000 | 0.9998 | 0.9998 |

Essentially all categorical gradient signal comes from half the time range.

### 3.3 The categorical heads are weakest where sampling starts

The table above gives Fisher's atom and bond loss by bucket but has no Gumbel column to read it
against, and no accuracies. Run 1 (seed 0, same checkpoint pair) supplies both, and this is the
comparison that matters for generation, because the sampler integrates **from `t = 0` upward**:

| `t` bucket | Gumbel atom CE | Fisher atom CE | Gumbel atom acc | Fisher atom acc |
|---|---|---|---|---|
| 0.0-0.1 | 0.257 | **0.931** | 0.904 | **0.602** |
| 0.1-0.2 | 0.261 | 0.564 | 0.904 | 0.777 |
| 0.2-0.3 | 0.250 | 0.210 | 0.910 | 0.918 |
| 0.3-0.4 | 0.249 | 0.030 | 0.907 | 0.988 |

Gumbel's profile is nearly flat in `t` because its label-to-noise ratio is fixed at `beta` and does
not vary with `t`. Fisher's runs from near-uninformative to perfect. In the first bucket Fisher's
atom head is only 16% better than that bucket's marginal, at accuracy 0.602 against Gumbel's 0.904,
so Fisher's first and least recoverable sampling steps are taken with a head that barely beats
knowing nothing, and by the time the head is exact the composition is already committed.

This is also the reason the cross-arm total loss is not comparable (note I14): the Fisher
categorical floor is exactly zero above `t = 1/2` while the Gumbel floor is flat in `t`, so a lower
Fisher number is not a better fit to the same problem.

One abandon criterion was checked here and is **not** met. `FISHER_FLOW_IMPLEMENTATION.md`
section 22.5.1 C would abandon the path if the per-`t` diagnostics showed the model had learned only
the `t > 1/2` half. Fisher's 0.931 is below the context-free value from the train class statistics
and it is already at 0.210 by `t = 0.2-0.3`: it learned the lower half, just poorly at the very
bottom.

### 3.4 What to say in the report

The project's note I14 already forbids the cross-arm categorical comparison: the `t < 1/2` rows "score
a different prediction problem from the Gumbel rows ... diagnostics, not the cross-path verdict". The
coordinate and total validation losses deserve the same caution, because the coordinate head sees a
state that is more informative under Fisher at mid `t`. Run 1's recorded reading treats the 24%
coordinate gain (0.6738 -> 0.5106 on fixed draws) as a real purchase of the path, whose per-`t`
profile matches the mechanism `FISHER_FLOW_IMPLEMENTATION.md` section 1.2 item 1 named in advance;
that reading and this one are compatible. What the sweep adds is that the gain is confined to
`t >= 0.3` and is absent where the task is hard.

Do not report Fisher's lower validation loss as evidence that the path models molecules better.

Supporting detail: `own_state_posterior` is omitted for Fisher checkpoints by design (section 26
item 10) because the Gumbel Eq. 9 reference has no Fisher analogue.

---

## 4. Generation quality: Gumbel wins, 0/3 seeds for Fisher

QM9 column is 5,000 training molecules through the same code.

| metric | QM9 | Gumbel | `mixture_logs` | `eq28` |
|---|---|---|---|---|
| molecule stability | 0.9507 | **0.4059 +- 0.0020** | 0.1258 +- 0.0027 | 0.0887 +- 0.0063 |
| atom stability | 0.9935 | **0.9162 +- 0.0021** | 0.8652 +- 0.0018 | 0.8408 +- 0.0012 |
| connected (EDM graph) | 0.9998 | **0.8721 +- 0.0102** | 0.7022 +- 0.0101 | 0.7418 +- 0.0051 |
| single fragment at 1.6 A | 0.9993 | **0.9338 +- 0.0047** | 0.7898 +- 0.0181 | 0.8463 +- 0.0177 |
| H + N + F parity even | 1.0000 | **0.7156 +- 0.0094** | 0.5361 +- 0.0060 | 0.5070 +- 0.0057 |
| molecule valence OK | 0.7508 | **0.5578 +- 0.0115** | 0.1186 +- 0.0053 | 0.0831 +- 0.0049 |
| atom valence OK | 0.9765 | **0.9593 +- 0.0024** | 0.8698 +- 0.0016 | 0.8486 +- 0.0015 |
| over-valent atoms | 0.0027 | **0.0365 +- 0.0014** | 0.0494 +- 0.0041 | 0.0640 +- 0.0040 |
| under-valent atoms | 0.0038 | **0.0473 +- 0.0035** | 0.0854 +- 0.0024 | 0.0952 +- 0.0028 |

Paired differences (Fisher - Gumbel), `mixture_logs`:

- molecule stability `-0.2801 +- 0.0046`, 0/3 positive
- molecule valence OK `-0.4392 +- 0.0114`, 0/3
- H/N/F parity `-0.1796 +- 0.0154`, 0/3
- atom stability `-0.0511 +- 0.0028`, 0/3

Between-seed sd is 0.002-0.006 against gaps of 0.05-0.44. This is a path effect, not seed noise.

Per-element stable fraction shows the damage concentrated on the heteroatoms:

| arm | H | C | N | O | F |
|---|---|---|---|---|---|
| QM9 | 1.0000 | 0.9886 | 0.9572 | 0.9987 | 1.0000 |
| gumbel | 0.9896 | 0.8492 | 0.7152 | 0.8897 | 0.9944 |
| mixture_logs | 0.9782 | 0.7774 | 0.5576 | 0.7921 | 0.7393 |
| eq28 | 0.9745 | 0.7447 | 0.5464 | 0.7838 | 0.6613 |

### Caveat to carry into the report

Molecule stability is brittle. The noise-tolerance table in the eval reports shows QM9's own molecule
stability falling from 0.951 to 0.079 under 0.05 A of coordinate jitter (atom stability 0.993 ->
0.781). Small stability differences are not interpretable as modelling quality. The 0.28 gap here is
far outside that regime, so the conclusion stands, but the metric should not be quoted without the
caveat.

---

## 5. Chemical validity (RDKit, Phase 6)

RDKit 2025.09.2, decoder `phase6-v2`, explicit hydrogens with `SetNoImplicit` on every atom, so an
under-valent atom sanitizes as a radical. QM9 column is the whole training split through the same
decoder (the ceiling), which is why `closed-shell` tops out at 0.797 rather than ~1.

| / attempted (2,000) | QM9 | Gumbel | `mixture_logs` | `eq28` |
|---|---|---|---|---|
| valid (sanitizes) | 0.9979 | **0.8058 +- 0.0073** | 0.5447 +- 0.0059 | 0.4238 +- 0.0016 |
| valid + connected | 0.9979 | **0.7641 +- 0.0116** | 0.4134 +- 0.0032 | 0.3557 +- 0.0056 |
| valid + closed-shell | 0.7972 | **0.4771 +- 0.0243** | 0.1191 +- 0.0018 | 0.0836 +- 0.0023 |
| valid + connected + closed-shell | 0.7972 | **0.4602 +- 0.0227** | 0.1066 +- 0.0015 | 0.0769 +- 0.0026 |

Paired, `mixture_logs` - Gumbel: validity `-0.2611 +- 0.0104` (0/3), strict composite
`-0.3536 +- 0.0213` (0/3). For `eq28`: `-0.3819 +- 0.0057` and `-0.3833 +- 0.0206`, both 0/3.

Validity by total atom count, pooled over all 9 cells per arm (18,000 samples):

| atoms | gumbel | mixture_logs | eq28 | n/arm |
|---|---|---|---|---|
| 10 | 0.5897 | 0.1795 | 0.1154 | 78 |
| 13 | 0.5668 | 0.2860 | 0.1810 | 591 |
| 16 | 0.7587 | 0.4706 | 0.3633 | 1902 |
| 19 | 0.8453 | 0.6223 | 0.4848 | 2502 |
| 22 | 0.9185 | 0.6667 | 0.5054 | 552 |
| 25 | 0.9133 | 0.6967 | 0.4933 | 300 |

Gumbel leads at every size, so the gap is not a size-composition artifact. Validity rises with size in
all arms, which is worth a sentence: a single bad bond is a larger relative defect in a small
molecule.

---

## 6. What fails, and what the bond-marginal gain means

### 6.1 The failure mode flips to genuine valence violations

| | QM9 | Gumbel | `mixture_logs` | `eq28` |
|---|---|---|---|---|
| radical electrons / sanitized (mean) | 0.284 | 0.626 | 1.789 | 1.857 |
| valence errors / sanitization failures | 0.000 | 0.350 | **0.655** | **0.752** |
| kekulization errors / failures | 1.000 | 0.650 | 0.345 | 0.248 |
| multi-fragment share of sanitized | 0.000 | 0.052 | 0.241 | 0.161 |

QM9's own 0.2% decoder failures are *purely* kekulization -- aromatic bookkeeping, zero valence
violations. Gumbel is 65% kekulization. Fisher inverts to 65-75% genuine valence violations
(paired `+0.3043 +- 0.0531` and `+0.4019 +- 0.0536`, 3/3 seeds), with roughly three times the radical
count. Fisher is not making the same kind of mistake more often; it is making a worse kind of mistake.

### 6.2 The bond-marginal gain does not translate into coherent chemistry

Fisher matches QM9's bond-type marginals better than Gumbel, and passes pre-registered rule A 9/9
where Gumbel passes 0/9:

| | QM9 | Gumbel | `mixture_logs` | `eq28` |
|---|---|---|---|---|
| bonded-only DOUBLE | 0.0323 | 0.0184 | **0.0341** | 0.0349 |
| bonded-only TRIPLE | 0.0151 | 0.0071 | **0.0129** | 0.0092 |
| molecules with a triple bond | 0.2464 | 0.1270 | **0.2154** | 0.1637 |
| all-pairs bond-mix TV to QM9 | 0.0004 | 0.0050 | **0.0019** | 0.0038 |
| bond graph identical to geometry's | 0.9931 | 0.6978 | **0.8608** | 0.7792 |

All 3/3 seeds. Gumbel genuinely does under-produce multiple bonds, and these gains are real as
measured. The question is whether they reflect coherent chemistry. The aromatic-ring check says not:

| | QM9 | Gumbel | `mixture_logs` | `eq28` |
|---|---|---|---|---|
| aromatic bonds outside any ring (per 2,000) | **0** | 104 | **545** | 415 |
| samples with an aromatic bond | 0.1618 | 0.2420 | 0.2577 | 0.2869 |
| validity given an aromatic bond | 0.9873 | 0.4372 | **0.1254** | 0.1122 |
| validity given no aromatic bond | 1.0000 | 0.9220 | 0.6902 | 0.5493 |

An aromatic bond requires a ring. Fisher emits 545 per 2,000 molecules that are not in one, five
times Gumbel's rate and against QM9's zero. Validity conditional on having an aromatic bond is 0.125.
Part of Fisher's marginal gain is therefore bond labels placed where the geometry cannot support them.

Two qualifications keep this from being a blanket dismissal:

- Fisher's bond graph agrees with its own geometry more often (identical graph 0.861 vs 0.698; edge
  precision 0.988 vs 0.980; edge recall 0.9988 vs 0.9948; `mixture_logs`, 3/3 seeds). Edge *existence*
  is better aligned with the coordinates. Bond *order* agreement is worse (0.961 vs 0.981). Fisher
  places bonds between the right pairs and assigns them worse orders.
- The cause is not established. The pattern -- marginals right, joint coordination wrong -- is what the
  project's hypothesis predicts: above `t = 1/2` the heads read their own state back and exert no
  pressure toward consistency between neighbours (section 6.4). This sweep is compatible with that
  account and does not isolate it.

### 6.3 Other places Fisher is better or mixed

Mean over 9 cells. The coordinate-only baseline has pair-distance W1 0.0375 and nearest-neighbour TV
0.3603.

| | Gumbel | `mixture_logs` | `eq28` |
|---|---|---|---|
| pair-distance W1 to QM9 | 0.0753 | 0.1119 | **0.0456** |
| nearest-neighbour TV | **0.1045** | 0.1287 | 0.1583 |
| radius of gyration, mean diff (A) | -0.0651 | +0.0850 | **+0.0258** |
| single fragment at 1.6 A | **0.9338** | 0.7898 | 0.8463 |

Gumbel's geometry is slightly too compact; `eq28` removes that and has the best pair-distance W1;
`mixture_logs` overshoots the other way. These are real geometry-side gains, but none rescues
molecule-level validity, and nearest-neighbour TV is worse for both Fisher fields.

### 6.4 The mechanism on record, and what it is not

This is the project's hypothesis, written down after run 1 (one seed, `eq28`) as a prediction so that
the `t`-distribution ablation can falsify it. It is a reading of the measurements, not a proven
causal chain, and this sweep is consistent with it without isolating it. It is reproduced here
because sections 1, 3 and 6.2 all lean on it.

**What it is not.** Not the geometry, the numerics or a training failure: the coordinate MSE
improved 24%, the radius-of-gyration flaw was fixed, decode agreement was 1.0000, orthant repairs
and near-ties zero, and validation loss fell monotonically to the last epoch. Nor is it the class
mixes drifting to the uniform prior, which was checked: of the five elements only H and N move that
way (H 0.512 -> 0.481, N 0.057 -> 0.086, i.e. N over-produced 1.5x) while C, O and F move against
it, and the bond field moves *toward* QM9. The charge field is the one field that does shift cleanly
toward uniform under `eq28` (-1 0.004 -> 0.010, +1 0.011 -> 0.028, neutral 0.985 -> 0.961), and it
is also the field `mixture_logs` gets nearly right, so that shift belongs to the `eq28` field and
not to the path (section 9). Off-support queries are real but too rare to carry the result: 0.37% of
atom variable-steps.

**The mechanism.** With the uniform-orthant prior and an unsmoothed one-hot target,
`FISHER_FLOW_IMPLEMENTATION.md` section 14.1 proves -- and run 1 confirmed at 1.000000 accuracy
above `t = 0.6` -- that for `t > 1/2` each variable's clean class is a deterministic function of its
own state. Three consequences compound:

1. **Half the training budget teaches nothing.** 99.99% of the atom, charge and bond loss falls
   below `t = 1/2` (section 3.2), so above it the categorical heads receive essentially no gradient
   from a uniform-`t` batch. The coordinate head does not share this problem -- only 73.8% of its
   loss is below `t = 1/2` -- which is why the coordinate term improved while the categorical ones
   did not.
2. **The signal that remains sits away from where sampling starts** (section 3.3).
3. **Above `t = 1/2` the heads cannot fix an early mistake, only read it back.** Once the state
   encodes a class deterministically, a "perfect" head is decoding its own input rather than
   re-deciding, so the late phase of generation exerts no pressure toward mutual consistency between
   neighbouring atoms, charges and bonds. All of the joint reasoning has to happen below `t = 1/2`,
   exactly where the heads are weakest. Under Gumbel every variable stays genuinely uncertain at
   every `t`, so the EGNN keeps re-conditioning each variable on its neighbours all the way up.

Item 3 is the part specific to Fisher, and it predicts the pattern this sweep measures item by item:
good marginals, incoherent joints (section 6.2), a near-coin-flip H/N/F parity, and over-dispersed
compositions (section 7).

**Why parity is the sharpest number.** H + N + F parity even is a necessary condition for a neutral
closed-shell molecule and depends only on the composition, so it is the hardest thing to coordinate
and the cleanest read on joint coherence. Fisher's 0.536 is close to a coin flip against QM9's
1.000: the hydrogen count is not being coordinated with the rest of the molecule.

**The noise ladder separates a composition defect from a precision defect.** Molecule stability is
conjunctive, so defects spread thinly across many molecules cost molecule stability while barely
touching atom stability. The ladder makes this concrete: its `sigma = 0.05` rung scores atom 0.781 /
molecule 0.079, while run-1 Fisher scored atom 0.841 / molecule 0.082 -- **better atoms, the same
molecules.** Fisher is not simply a noisier Gumbel; it spoils more molecules per bad atom, which is
what a composition-level defect looks like rather than a loss of coordinate precision. This is the
one place the brittleness of molecule stability (section 4 caveat) is informative rather than a
nuisance.

---

## 7. The novelty result is a trap

This is the only place Fisher wins on RDKit, and it should not be reported as a win.

| | QM9 | Gumbel | `mixture_logs` | `eq28` |
|---|---|---|---|---|
| unique / valid | 0.9991 | 0.9964 +- 0.0010 | **1.0000 +- 0.0000** | **1.0000 +- 0.0000** |
| novel / valid | -- | 0.7094 +- 0.0080 | **0.9471 +- 0.0035** | **0.9743 +- 0.0047** |
| duplicate valid molecules | 86 / 96k | 5.8 / 2k | **0.0** | **0.0** |
| VUN / attempted | -- | **0.5704 +- 0.0097** | 0.5158 +- 0.0048 | 0.4130 +- 0.0026 |

Novelty is `+0.2377 +- 0.0060` and `+0.2650 +- 0.0037`, 3/3 seeds. Uniqueness is *exactly* 1.0000
with zero variance: not one duplicate molecule in any of the nine cells per arm. QM9 itself contains
duplicates; a model matching the distribution should re-emit common molecules occasionally.

What those "novel, unique" molecules are:

```
mixture_logs:  C#C.CCC1CC1(C)O        CCC1(O)C#CO[CH]C1       C[N+]1C[CH][CH]C2CC1C2
               CC(C)CC#N.[H]          [CH2]CC(C)(O)C[O].[C]#C

eq28:          OC1[N+][CH+]C2[CH-]CC1C2    NC12C[CH][C+]([O])N3C1=CC32
               [CH].[C]C12CO[C]C1(O)C[N+]2

gumbel:        CC1C2CC2CC12CO2        CCCCC1CC2CC12           CC1(C)C2CC1C2
               OCOC1CC2COC21

QM9 (real):    Cc1cc(=O)cc(N)[nH]1    Cc1cnccn1               Nc1cnccn1
               N#Cc1ccc(N)o1
```

Provenance of these examples: they are the first entries of `most_common_smiles` in the seed 0 / eval
seed 0 reports. For both Fisher arms every entry has count 1 (no duplicates exist), so the list is an
arbitrary order among ties, not a random draw. They illustrate; they are not a sample. For the report,
lean on the radical, fragment and aromatic-ring statistics, or draw a random grid from the
`_samples.pt` files.

Fisher's output is radical-laden (`[CH]`, `[C]`, `[CH+]`, `[CH-]`), over-charged, and fragmented.
`CC(C)CC#N.[H]` is a nitrile plus a free hydrogen atom. Novelty is measured against the training set,
so generating implausible one-offs maximises it. Fisher's novelty advantage is off-distribution drift,
and the VUN composite still favours Gumbel (0.570 vs 0.516) even with that tailwind.

The composition-diversity numbers say the same thing. QM9 has 227 distinct compositions per 2,000
count-matched molecules with within-count modal share 0.319. Gumbel: 341 and 0.2466. Fisher: 489 /
0.1613 and 497 / 0.1224. Both Fisher arms are *over*-dispersed relative to the data, and both fail the
pre-registered modal-share band [0.20, 0.40] in 0/9 cells. Extra diversity here is drift, not
coverage -- read next to molecule stability 0.126.

Worth one sentence for honesty: neither model reproduces QM9's aromatic-heterocycle character. Gumbel
produces strained saturated polycyclics, which are off-distribution too, but closed-shell and valid.

---

## 8. Descriptor metrics are selection-biased -- do not quote them

`outputs/seed_sweep/summary.md` reports `mixture_logs` beating Gumbel on molecular-weight W1
(1.68 vs 2.36 Da) and logP W1 (0.097 vs 0.143). Treat as uninterpretable.

| | QM9 | Gumbel | `mixture_logs` | `eq28` |
|---|---|---|---|---|
| MW mean (valid only) | 122.74 | 120.43 | 124.31 | 128.95 |
| logP mean (valid only) | 0.344 | 0.487 | 0.413 | 0.071 |
| **coverage (valid / attempted)** | 1.0000 | **0.8058** | **0.5447** | **0.4238** |

Descriptors are computed on the valid subset only. The comparison conditions on a far harsher filter
for Fisher: it describes the 54% of samples that happened to sanitize, not the model. `eq28` is worse
on both anyway (6.22 Da, 0.275).

---

## 9. `mixture_logs` vs `eq28`, and the Gumbel init control

`eq28` is worse than `mixture_logs` on nearly everything, and badly miscalibrated on charge:

| | QM9 | `mixture_logs` | `eq28` |
|---|---|---|---|
| N+ per molecule | 0.1608 | 0.1647 | **0.3519** |
| molecules with a charged atom | 0.2091 | 0.2587 | **0.5006** |
| net-neutral molecules | 0.8149 | 0.7566 | **0.5524** |
| charge-mix TV to QM9 | 0.0004 | 0.0026 | **0.0256** |
| atom-type TV to train | -- | 0.0119 | **0.0384** |

The choice of `mixture_logs` as the primary field is confirmed on the fresh seeds and eval draws. The
two fields agree on 81.1% of atoms but only 5.4% of full sequences, so field choice is not a detail.

Control: the Gumbel `uniform` init remains broken -- 3.17 radical electrons per sanitized molecule,
66% of sanitized molecules in two or more fragments, MW mean 94.89 against QM9's 122.74, strict
composite 0.0961. The `gumbel` init is load-bearing. Report this only as a control, not as an arm.

---

## 10. Gates

No arm passes G8 (charge-aware atom stability >= 0.95); all 18 cells are labelled "plumbing run".

| arm | charge-aware atom stability | passing cells |
|---|---|---|
| gumbel | 0.9050 (range 0.898-0.909) | 0/9 |
| mixture_logs | 0.8602 (0.858-0.865) | 0/9 |
| eq28 | 0.8303 (0.826-0.834) | 0/9 |
| uniform (control) | 0.8062 (0.797-0.816) | 0/9 |

G6 passes identically in all 18 reports (QM9 validity 0.997941 against a 0.99 threshold), which is
what licenses reading the generated numbers against the QM9 column at all.

The decision rule was frozen on 2026-12-01 from `FISHER_FLOW_IMPLEMENTATION.md` section 22.5.1,
before any Fisher number existed: four rule-A improvement thresholds that must **all** hold for
Fisher to become the default, and seven rule-B no-regression thresholds that must **all** hold
against Phase 5. The numbers are frozen -- changing one after a Fisher number exists voids the
pre-commitment and has to be recorded as such -- and all of them live in sample space except the
coordinate MSE; per-field cross-entropy is never a threshold.

Cells met out of 9, all eleven rows (point checks per draw, not the paired molecule-level bootstrap
the rule asks for):

| | Gumbel | `mixture_logs` | `eq28` |
|---|---|---|---|
| A. DOUBLE >= 0.022 | 0/9 | 9/9 | 9/9 |
| A. TRIPLE >= 0.010 | 0/9 | 9/9 | 0/9 |
| A. triple-bond molecules >= 0.165 | 0/9 | 9/9 | 5/9 |
| A. N+ per molecule <= 0.234 | 4/9 | 9/9 | 0/9 |
| B. molecule stability >= 0.3715 | 9/9 | **0/9** | **0/9** |
| B. atom stability >= 0.900 | 9/9 | **0/9** | **0/9** |
| B. modal share in [0.20, 0.40] | 9/9 | **0/9** | **0/9** |
| B. atom-type TV <= 0.025 | 9/9 | 9/9 | 0/9 |
| B. validation coord MSE <= 0.6788 | 9/9 | 9/9 | 9/9 |
| B. abs(aromatic-bond molecules - 0.161) <= 0.060 | 3/9 | **0/9** | **0/9** |
| B. radius of gyration diff >= -0.079 A | 7/9 | 9/9 | 9/9 |

Fisher passes the improvement rule and fails the no-regression rule. That is the sweep in one table.
The two rows added here are worth a sentence each: the aromatic-bond-fraction threshold is the only
rule-B row **Gumbel** also fails in most cells (3/9), so it is not a Fisher-specific regression; and
the radius-of-gyration row is a genuine rule-B pass for both Fisher fields, 9/9, because Gumbel's
"too compact" geometry was the flaw the threshold was written against.

The stability margins are deliberately loose -- 0.02 on molecule stability, about 2 standard errors
of the paired estimate, and 0.010 on atom stability. Fisher misses them by 0.28 and 0.05, roughly
14x and 5x the margins.

**The recorded verdict, and what the sweep does to it.** Run 1's pre-registered outcome was row 4 of
the rule's outcome table, "a B threshold fails while an A threshold holds": a trade-off to be
resolved by the user, not by the rule. It was explicitly **not** the "abandoned" row, which needs a
B failure *and* no A threshold holding, and the DOUBLE threshold held. The recommendation recorded
there was to keep Fisher as a second selectable path and not make it the default. This sweep does
not disturb that verdict -- it is the same outcome row on three training seeds instead of one, with
the rule-A side now stronger (`mixture_logs` at 9/9 on all four) and the rule-B side unchanged.

---

## 11. Limits to state explicitly

- Three training seeds per arm. The sd is itself uncertain and a 95% t-interval from three values is
  wide (`+-2.48 sd`). The per-seed tables, not the intervals, are the evidence. The gaps that matter
  here are 10-100x the between-seed sd, so they survive; smaller claims from this sweep would not.
- Eval seeds re-draw molecules from one trained checkpoint. They measure sampling noise and never
  substitute for training seeds.
- `mixture_logs` was chosen as primary after seeing seed 0's results on its own draws. Training seeds
  1 and 2 and eval seeds 1000 and 2000 are fresh data for that choice.
- Cross-arm categorical validation losses are not comparable (note I14), and per section 3 neither is
  the coordinate term or the total.
- Molecule stability is brittle to coordinate noise (section 4 caveat).
- Descriptor W1 values are conditioned on differing validity rates (section 8).
- Sections 3.3 and 6.4 carry run-1 numbers: one training seed, and the per-`t` accuracies and the
  ruled-out alternatives were measured on `eq28`. They are mechanism evidence and setup checks, not
  part of the three-seed comparison, and the sweep did not re-measure them.
- The threshold table is a point check per draw, not the paired molecule-level bootstrap the
  pre-registered rule specifies, and it does not re-judge the recorded verdict.

---

## 12. Suggested claim set for the report

Claims the data supports:

1. Fisher-Rao loses molecule stability 0.126 vs 0.406 and RDKit validity 0.545 vs 0.806, with 0/3
   training seeds favouring Fisher on either.
2. Fisher's lower validation loss is confined to `t >= 0.3`, where its categorical loss has collapsed
   under section 14.1 identifiability, and it does not carry over to molecule quality (`t < 0.3`:
   +0.003; `t >= 0.3`: -0.234 on coordinate MSE).
3. Fisher's failure mode is genuine valence violation (65-75% of failures) and radical formation
   (1.79 vs 0.63 unpaired electrons), where Gumbel's is aromatic bookkeeping.
4. Fisher's better bond-type marginals and graph-geometry alignment are not accompanied by coherent
   chemistry: 545 aromatic bonds outside a ring per 2,000, validity given an aromatic bond 0.125,
   lower bond-order agreement (0.961 vs 0.981).
5. Fisher's near-perfect uniqueness and novelty reflect off-distribution drift, not coverage; the VUN
   composite still favours Gumbel.
6. `mixture_logs` beats `eq28` on essentially everything; the primary-field choice holds up.

Claims to avoid:

- "Fisher trains better" / any use of the total or coordinate validation loss as a cross-arm quality
  signal.
- "Fisher improves bond-type modelling" without the aromatic-outside-ring counter.
- "Fisher is more novel/diverse" as a positive result.
- Any use of the descriptor W1 numbers without the coverage caveat.
- "No metric supports Fisher": the coordinate MSE, bond-type marginals, graph-geometry alignment and
  (for `eq28`) pair-distance W1 and radius of gyration are genuine, measured gains (sections 3, 6).
- The mechanism stated as established (section 6.4). It is a hypothesis until the `t`-distribution
  ablation is run.
- Any claim resting on differences comparable to the between-seed sd (~0.003-0.03 depending on the
  metric).
- Any comparison with the Fisher-Flow paper's QM9 numbers presented as a reproduction. Different
  backbone and features, OT coupling off, provisional split provenance, a small fraction of the
  usual budget (section 1 scope, section 13 item 5).

---

## 13. Open items before the report is final

1. **Paired molecule-level bootstrap.** The pre-registered rule needs both arms' per-molecule
   results, and it has never been satisfied: run 1 could not do it because Phase 5's original
   `_samples.pt` was not kept, so what exists instead is a **one-arm** percentile bootstrap over the
   2,000 run-1 Fisher molecules (10,000 resamples, seed 0), carrying that arm's sampling noise but
   not the pairing. Under it, only the two triple-bond rule-A rows on `eq28` were ever in doubt --
   both improved on Phase 5 but landed with the threshold inside the interval -- while the stability
   failures sit far outside any interval, paired or not. The sweep's 18 `_samples.pt` files exist on
   the cluster (the RDKit job read them) but not locally, so the joint bootstrap is now possible and
   has not been done. This document uses point checks per draw only.
2. **`t`-distribution ablation (`FISHER_FLOW_IMPLEMENTATION.md` section 23.2).** The falsifiable test
   of the section 6.4 mechanism, and cheap: biasing training `t` toward `t < 1/2` should recover
   molecule stability and parity *without* giving back the coordinate gain, since that gain comes
   from the state being informative at mid `t` rather than from the loss profile. If the gap survives
   a `t`-biased retrain, the cause is the path's geometry instead and section 6.4 is wrong. Until
   then every causal statement is a hypothesis.
3. **Inference-field decision.** The frozen verdict is judged on `eq28` (section 10); `mixture_logs`
   has been primary since 2026-12-06 (`FISHER_FLOW_IMPLEMENTATION.md` section 28.10), an
   inference-time switch on the same checkpoint with steps and decoding unchanged. This sweep favours
   `mixture_logs` on all four rule-A thresholds (9/9 cells) and on charge calibration, but both
   fields fail the stability thresholds in 0/9 cells. The report needs one recorded choice.
4. **Paper comparison.** This is the one piece of the earlier write-ups the sweep does not carry.
   The run-1 comparison against Fisher-Flow's published QM9 table, including the observation that one
   cited molecule-stability figure exceeds what real QM9 scores through this project's own metric
   (0.951) and so cannot share its conventions, needs re-checking against the PDF before anything is
   quoted. Section 1's scope note states the claim limit meanwhile.
5. **Absolute-quality context.** Both arms are far below the QM9 ceiling (molecule stability 0.41 and
   0.13 against 0.95) and, from memory, well below published EDM-style numbers (roughly 0.82 molecule
   stability on QM9 -- check against the paper before citing, together with item 4), at 31 epochs of
   training. State the budget, and avoid presenting the Gumbel arm as a strong baseline.
6. **Repository state.** The output/log reorganisation (`outputs/phase5` -> `outputs/fullGumbel-phase5`,
   `outputs/fisher` -> `outputs/fullFisher-phase5`, logs likewise) is uncommitted deletions.
   `scripts/aggregate_seeds.py` still defaults to the old directories, and the RDKit reports' `samples_file`
   and `eval_report` fields point at the old paths. Pass `--phase5-dir` and `--fisher-dir` explicitly
   until that is updated, and commit the reorganisation before citing paths in the report.
