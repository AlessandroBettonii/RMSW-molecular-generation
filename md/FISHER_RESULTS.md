# Fisher-Flow run 1: training and molecule generation

**Status:** not yet run. No Fisher-Flow number from cluster training exists. §3 and §4 were written before the run (gate C-e of [`FISHER_FLOW_IMPLEMENTATION.md`](FISHER_FLOW_IMPLEMENTATION.md) §25) and are frozen. §5 is filled in afterwards.
**Date:** 2026-12-05

## 1. Goal

The same as for the Gumbel-Softmax path: train one EGNN on QM9, then generate molecules from it. The model covers four fields: coordinates, atom types, formal charges and bonds. Fisher-Flow replaces the categorical path on atom types, charges and bonds.

## 2. Runs

| Step | Job | Output |
| --- | --- | --- |
| Training | `jobs/fisher_train_full.slurm` | `checkpoints/joint/fisher_full_L9H256_B32_S93750/{best,last}.pt`, `logs/fisher_full_L9H256_B32_S93750.log` |
| Generation and scoring | `jobs/fisher_eval.slurm` | `outputs/fisher/fisher_full_L9H256_B32_S93750_eval.json`, `..._samples.pt` |

**Recipe:** 9 layers, hidden width 256 (8.79M parameters), batch 32, learning rate 1e-4, 93,750 optimizer steps, seed 0, all loss weights 1.0, no time weighting.

**Generation:** 2,000 molecules, 100 steps, seed 0, from the `uniform_sphere` start. The checkpoint is sampled under two inference fields from identical atom counts and noise: `eq28` (primary) and `mixture_logs` (reported beside it).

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
| Slurm job ids | pending |
| Wall clock | pending |
| Steps reached | pending |
| Best validation loss, epoch | pending |

### 5.2 Generated molecules

| Metric | Phase 5 (`gumbel`) | Fisher `eq28` | Fisher `mixture_logs` |
| --- | --- | --- | --- |
| Bonded-only DOUBLE share | 0.019 | pending | pending |
| Bonded-only TRIPLE share | 0.007 | pending | pending |
| Molecules with a triple bond | 0.122 | pending | pending |
| N+ per molecule | 0.246 | pending | pending |
| Atom-type total variation to train | 0.017 | pending | pending |
| EDM molecule stability | 0.3915 | pending | pending |
| EDM atom stability | 0.910 | pending | pending |
| Within-count modal share | 0.2445 | pending | pending |
| Molecules with an aromatic bond | 0.221 | pending | pending |
| Radius of gyration, mean difference (A) | -0.079 | pending | pending |

Validation coordinate MSE on fixed draws (a property of the checkpoint, not of the inference field): Phase 5 0.6738, Fisher pending.

### 5.3 Verdict

Pending. The paired bootstrap intervals required by §3 are not computed by either job, and the repository has no script for them yet. It needs the per-molecule results of both runs, so keep both `_samples.pt` files.
