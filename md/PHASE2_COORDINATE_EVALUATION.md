# Phase 2 — Coordinate-only sampler evaluation

**Status:** Phase 2 geometry checks pass for the release checkpoint, with one open item: bond lengths are less sharply defined than in QM9 (see §4.3).
**Date:** 2026-11-22
**Scope:** untyped 3D point clouds only. These results say nothing about chemical validity. Atom types, charges and bonds are not generated until Phases 3–5 ([`EGNN_AND_GUMBEL_IMPLEMENTATION.md`](EGNN_AND_GUMBEL_IMPLEMENTATION.md)).

## 1. Question

Phase 2 of the implementation plan asks whether the coordinate flow-matching model, integrated with the Euler sampler, generates point clouds whose geometry matches QM9: finite centred samples, a stable integration, matching radius of gyration, and matching rotation- and permutation-invariant pair-distance distributions. A falling training loss doesn't answer that, because the flow-matching velocity loss has a non-zero floor. This document reports a direct evaluation of generated samples.

## 2. Checkpoints evaluated

| | Release run (main result) | Short run (comparison) |
|---|---|---|
| File | `checkpoints/release/coordinate_baseline_B_batch32_3M_best.pt` | `checkpoints/coordinate-only/best.pt` |
| Training set | full train split, 96,663 molecules | first 4,096 molecules |
| Batch size × optimizer steps | 32 × 93,713 (≈3.0M molecules seen, 30 epochs) | 128 × 66 |
| Learning rate | 1e-4, warmup + cosine to 1e-6 | 3e-4 |
| Best validation coordinate loss | 1.075 (19,835 val molecules) | 1.292 (512 val molecules) |

Both runs use the same architecture: a 4-layer Vanilla EGNN with hidden size 128, count conditioning and about 1.06M parameters. Both use `sigma_coord = 1.0`. The release checkpoint's train/val SHA-256 hashes match the local `.smol` files.

## 3. Evaluation protocol

Script: [`scripts/evaluate_coordinates.py`](../scripts/evaluate_coordinates.py). Metrics: [`src/evaluation/point_cloud_metrics.py`](../src/evaluation/point_cloud_metrics.py).

- **Atom counts** are drawn from the empirical count distribution of the **training split only** ([`src/flows/atom_count_prior.py`](../src/flows/atom_count_prior.py)), as the plan requires.
- **Sampling:** explicit Euler from the centred Gaussian prior on the time grid `t = 0, dt, …, 1−dt`, with coordinates re-centred after every step. Every step count reuses the **same initial noise**, so step-count differences come only from integration.
- **Units:** generated normalised coordinates are multiplied by `COORD_SCALE = 1.7233` to get Å. Reference molecules are centred raw `.smol` coordinates (assumed Å).
- **Reference:** 5,000 random training molecules.
- **Baselines** to put the numbers in scale:
  - *Gaussian prior:* the starting noise with the generated counts. This is what "the model learned nothing" looks like.
  - *Validation split:* real held-out QM9 molecules, compared with the same reference. This is the best any model can score.
- **Geometry checks (fixed before the run):**
  - finite coordinates;
  - centroid within 1e-3 Å of the origin;
  - **overlap:** no pair of atoms closer than 0.7 Å;
  - **isolated atom:** every atom has a neighbour within 2.0 Å.

  A molecule passes only if it passes all four. QM9 itself passes 100%.
- **Distribution distances:**
  - 1-Wasserstein (W1, in Å);
  - total variation (TV) over 0.05 Å histogram bins;
  - mean absolute Rg difference per atom count, weighted by how often each count was generated. Rg grows with size, so pooled Rg alone would mix up a count mismatch with a geometry error.
- **Run:** release checkpoint with 500 samples at 25/50/100 steps, seed 0, local CPU. Short run with 200 samples, same settings.

## 4. Results

### 4.1 Release checkpoint (500 samples)

| | Checks passed | Molecules with overlap | Molecules with isolated atom | Atoms < 0.7 Å | Mean Rg (Å) | Pair-distance W1 (Å) | NN-distance W1 (Å) | NN-distance TV | Rg error per count (Å) |
|---|---|---|---|---|---|---|---|---|---|
| QM9 train reference | 1.000 | 0% | 0% | 0% | 2.392 | — | — | — | — |
| Validation (best possible) | 1.000 | 0% | 0% | 0% | 2.390 | 0.008 | 0.001 | 0.011 | 0.028 |
| Gaussian prior (lower bar) | 0.000 | 61.0% | 99.8% | 10.1% | 2.909 | 0.659 | 0.605 | 0.721 | 0.514 |
| Model, 25 steps | 0.984 | 0.8% | 0.8% | 0.11% | 2.316 | 0.092 | 0.046 | 0.458 | 0.083 |
| Model, 50 steps | 0.988 | 0.4% | 0.8% | 0.07% | 2.347 | 0.056 | 0.035 | 0.393 | 0.058 |
| **Model, 100 steps** | **0.986** | **0.6%** | **0.8%** | **0.09%** | **2.363** | **0.039** | **0.031** | **0.359** | **0.046** |

All samples were finite and centred at every step count. The largest coordinate magnitude was 5.25 Å, the same as for validation molecules.

Nearest-neighbour (NN) distance quantiles in Å (each atom's distance to its closest other atom):

| | 1% | 5% | median | 95% | 99% |
|---|---|---|---|---|---|
| QM9 train reference | 0.963 | 1.006 | 1.094 | 1.394 | 1.484 |
| Model, 100 steps | 0.866 | 0.973 | 1.095 | 1.381 | 1.469 |
| Gaussian prior | 0.328 | 0.555 | 1.428 | 3.026 | 4.084 |

Radius of gyration per atom count stays within ±0.08 Å for every count with at least 20 generated molecules (14–21 atoms; 420 of the 500 samples). The larger per-count gaps (0.12–0.37 Å, at 11, 13, 24 and 26 atoms) all come from counts with 12 or fewer samples; the 0.37 Å gap at 26 atoms is one molecule. The uncertainty in those means is too large to read anything into.

### 4.2 Integration stability (same initial noise)

| Steps | Mean RMSD to 100 steps (Å) | Max RMSD (Å) | Wall time, 500 samples, CPU |
|---|---|---|---|
| 25 | 0.121 | 0.328 | 83 s |
| 50 | 0.047 | 0.304 | 202 s |
| 100 | 0 | 0 | 306 s |

There are no blow-ups or non-finite steps. Trajectories converge as `dt` shrinks, but they haven't fully converged at 100 steps: NN-distance TV is still falling (0.458 → 0.393 → 0.359).

### 4.3 Open item: bond-length sharpness

The only metric far from the validation result is the NN-distance TV (0.359 against 0.011). The histogram shows why: QM9 geometries are DFT-optimised, so their bond lengths are almost exact. 67.3% of all nearest-neighbour distances fall in the single 1.05–1.10 Å bin, the C–H bond length.

| NN distance bin (Å) | 0.90–0.95 | 0.95–1.00 | 1.00–1.05 | 1.05–1.10 | 1.10–1.15 | 1.15–1.20 |
|---|---|---|---|---|---|---|
| QM9 reference | 0.000 | 0.043 | 0.053 | **0.673** | 0.057 | 0.025 |
| Model, 100 steps | 0.017 | 0.052 | 0.124 | **0.325** | 0.207 | 0.072 |

The model puts that peak in the right place but spreads it over roughly ±0.05 Å. Measured with wider bins, the TV drops to 0.286 (0.1 Å bins) and 0.089 (0.2 Å bins). So the gap is **bond-length precision**, not wrong structure: W1 on the same distribution is only 0.031 Å. The same broadening explains the lower tail: 1.7% of generated atoms have a nearest neighbour at 0.90–0.95 Å, where QM9 has none.

### 4.4 Short run (200 samples, 100 steps), for comparison

| | Checks passed | Atoms < 0.7 Å | Isolated atoms | NN-distance W1 (Å) | NN-distance TV | Pair-distance W1 (Å) | Rg error per count (Å) |
|---|---|---|---|---|---|---|---|
| Short run | 0.025 | 13.6% | 9.5% | 0.373 | 0.667 | 0.120 | 0.123 |
| Release run | 0.986 | 0.09% | 0.04% | 0.031 | 0.359 | 0.039 | 0.046 |

The short run had learned overall size and shape but not local structure: its NN distribution was barely better than the Gaussian prior. Full-data training fixes this, which shows that the validation-loss change from 1.29 to 1.08 corresponds to a real change in what the samples look like.

## 5. Conclusions

1. **Phase 2 is met at the level of point clouds.** Samples are finite and centred. 98.6% have no overlapping or isolated atoms. Molecule size and all-pair distances match QM9 to within about 0.04 Å, and nearest-neighbour distances to within 0.03 Å (W1).
2. **The Euler sampler is stable**, and 50–100 steps are enough for structure. Sharper bond lengths may need more steps.
3. **Remaining gap:** bond lengths are blurred by about ±0.05 Å around the sharp QM9 peaks. This doesn't block Phase 3, but it matters for the Phase 6 bond-length metrics and for RDKit bond perception later, since connectivity is partly decided by distance thresholds.

## 6. Recommended follow-ups

- **On the cluster GPU:** run [`jobs/coordinate_eval.slurm`](../jobs/coordinate_eval.slurm) (2,000 samples, 25–500 steps). It checks whether more steps sharpen bond lengths and tightens the per-count Rg estimates. Locally, 500 samples × 175 steps took about 10 minutes on CPU.
- If bond lengths stay blurred at 500 steps, compare an EMA copy of the weights or a higher-order integrator (e.g. midpoint or RK4) before changing the model.
- Record the agreed pass thresholds in the plan. The ones used above, all at 100 steps, are a proposal:
  - checks passed ≥ 0.90;
  - atoms < 0.7 Å and isolated atoms each < 1%;
  - NN W1 < 0.05 Å.

  The release checkpoint meets all three.

## 7. Reproduction

```bash
.venv/bin/python scripts/evaluate_coordinates.py \
    checkpoints/release/coordinate_baseline_B_batch32_3M_best.pt \
    --num-samples 500 --steps 25 50 100 --reference-molecules 5000 \
    --batch-size 100 --device cpu --seed 0 \
    --output outputs/phase2/release_B_batch32_3M_eval.json \
    --save-samples outputs/phase2/release_B_batch32_3M_samples.pt
```

- Full report, including histograms and per-count tables: `outputs/phase2/release_B_batch32_3M_eval.json`.
- Generated clouds in Å: `outputs/phase2/release_B_batch32_3M_samples.pt`.
- `outputs/` is gitignored.
- Supporting tests (61 passing) cover EGNN rotation, reflection, translation and permutation equivariance; padding invariance; the sampler's time grid, reproducibility and input validation; and the metrics on geometries with known answers:

```bash
PYTHONPATH=src:src/data:src/data/batching .venv/bin/python -m unittest discover -s tests
```
