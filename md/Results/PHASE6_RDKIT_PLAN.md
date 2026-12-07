# Phase 6 plan: RDKit reconstruction and generation evaluation

**Status: implemented 2026-12-06** (§12: what was built, where it departs from this plan, and
gate G6 as measured). Original status: plan. ~~**blocked on one decision**: RDKit is not installed in
`.venv` and the spec forbids installing packages without approval.~~ **Resolved
2026-11-25:** `rdkit==2025.9.2` is installed in `.venv` (cp39 wheel, numpy and torch
untouched) and pinned in `requirements.txt` (commit d58ec3d). §2 is kept as the record of that
decision. Gate G6 (real QM9 molecules decode and sanitize near 1.0) still comes before
any generated sample is scored. **Caveat measured 2026-11-26 (`PHASE5_PLAN.md`
§12.4):** in these `.smol` files 21.8 % of molecules carry charge labels, and 89.6 %
of those have a non-zero net charge. Yet 3,295 of 3,348 charged molecules still sanitize
from their true labels, as radical cations such as `C[N+]1CC1`. G6 passing therefore
shows the decoder is faithful to the labels. It does not show that the labels describe
the real QM9 molecules. Report validity alongside a neutral-molecule-only subset, or
re-derive charges, and say which. Everything below is either *specified* (lifted from
[`EGNN_AND_GUMBEL_IMPLEMENTATION.md`](EGNN_AND_GUMBEL_IMPLEMENTATION.md), the
contract), *measured*, *computed* here from measured numbers, or a *proposal*
awaiting the user's choice.
**Date:** 2026-11-25
**Baseline at writing:** 151 tests pass, working tree clean on `main`.
`src/decoding/rdkit_decoder.py` and `src/evaluation/__init__.py` are 1-line
stubs. Dependencies are numpy, scipy, torch — no RDKit, no Open Babel.
**Depends on:** [`PHASE5_PLAN.md`](PHASE5_PLAN.md) for charges and bonds, since
a `GeneratedBatch` with `charges=None` and `bonds=None` cannot be decoded.
**Floor:** [`PHASE4_SAMPLE_QUALITY.md`](PHASE4_SAMPLE_QUALITY.md) open item 5 —
RDKit sanitization will not recover molecules whose nearest-neighbour geometry is
off by 0.08 Å. Phase 6 measures validity; it does not create it.

## 1. Scope

Phase 6 turns a `GeneratedBatch` into molecules and reports the spec's metric
table with the spec's denominators. Two things make it more than plumbing:

1. **The denominator discipline is the deliverable.** The spec is emphatic that
   `attempted` never shrinks, that `converted` ends before sanitization, that a
   sample can be converted and chemically invalid, and that a zero denominator
   reports `n/a` with its numerator and denominator retained. Most of the value
   of Phase 6 is in getting that accounting right and verifiable.
2. **The decoder must not repair anything.** No valence repair, no bond
   deletion, no charge neutralization, no dropped atoms, no `AddHs`, no largest-
   fragment selection. Each of those is a separate named ablation because it
   changes the generated sample.

Out of scope: any repair policy, 3D stereochemistry assignment (a separate
versioned variant), and property guidance.

## 2. Blocking decision: RDKit availability

**Measured:** `import rdkit` in `.venv` raises `ModuleNotFoundError`. Open Babel
is absent too. `requirements.txt` is three lines: `numpy`, `scipy`, `torch`. The
local venv is Python 3.9 with torch 2.3.1. The cluster venv is **separate**, and
cluster jobs do `module load GPU/PyTorch/2.9.1-CUDA-12.9.1-eb` then
`source .venv/bin/activate`, so an install is needed in **two** places.

This is the user's decision, not one this plan resolves. The spec's guardrail is
explicit ("Do not install packages or edit dependency files without approval"),
and `PHASE4_SAMPLE_QUALITY.md` open item 5 records RDKit's absence as the reason
the current stability metric is distance-based.

| Option | What Phase 6 delivers | What is lost | Cost |
| --- | --- | --- | --- |
| **A. Install RDKit** in the local `.venv` and in the cluster venv; add it to `requirements.txt` | All of Phase 6 as specified | nothing | one approval; a version pin to check (below); two installs |
| **B. Stay dependency-free** | schema validation, `DecodeResult`, the full denominator accounting, charge-aware stability, charge/bond distributions, geometry checks | **chemical validity, uniqueness, novelty, connectedness-from-RDKit, molecular descriptors** — i.e. the headline metrics of the spec's table | zero |
| **C. Stage it (recommended)** | build everything in option B now behind an RDKit-optional boundary (§3), then switch the RDKit metrics on without touching the layers above | nothing, eventually | one approval, later |

**Recommendation: C**, for one reason — it decouples the schedule from the
approval without changing the destination. It is worth being blunt that **C
still requires A eventually**: validity, uniqueness and novelty are RDKit
metrics and no dependency-free substitute reports them. C only means the
non-RDKit two-thirds of Phase 6 can be written and unit-tested now, while Phase
5 and the Phase 4 scale runs are in flight, and that the Phase 6 test suite runs
green on a machine without RDKit.

Two practical notes for whenever A happens, both **to verify, not measured**:

- The local venv is **Python 3.9**, and recent `rdkit` wheels have dropped 3.9
  support, so a version pin is likely needed. Check with `pip index versions
  rdkit` at install time and record the resolved version — `EvaluationConfig`
  must carry the RDKit version anyway (spec), so the pin is part of the result.
- RDKit does not depend on torch, so installing it into the cluster venv on top
  of the loaded PyTorch module should not disturb the module's torch. Confirm
  with `python -c "import torch, rdkit; print(torch.__version__, rdkit.__version__)"`
  after installing, inside a job, before relying on it.

Also worth deciding at the same time: **Open Babel is not needed.** SemlaFlow
uses it only to *infer* bonds from coordinates when bonds are absent
(`semla-flow/semlaflow/util/rdkit.py` `_infer_bonds`). This project generates
bonds explicitly in Phase 5, so bond inference is not part of the decoder.

## 3. Module layout: an RDKit-optional boundary

The spec asks for decoding in a standalone module consuming only the public
`GeneratedBatch`, vocabulary/config metadata and the coordinate scale, with no
dependency on EGNN internals or sampler state. One addition to that: split the
module so the RDKit-free parts are importable and testable without RDKit. This
is what makes option C possible and is the single most consequential design
choice in this plan.

| File | Status | Contents | Imports RDKit? |
| --- | --- | --- | --- |
| `src/decoding/schema.py` | **new** | `DecodeStatus` enum, `DecodeResult` dataclass, `DecoderConfig`, vocabulary mapping tables, and decoder **step 1 and step 2** in full: count/mask agreement, class-ID validation, coordinate finiteness and shape, bond-matrix symmetry, inverse coordinate scaling, centering residual | **no** |
| `src/decoding/rdkit_decoder.py` | stub → **new** | decoder **steps 3–6**: `RWMol` construction, formal charges, aromatic flags, conformer attachment, `Mol` conversion, sanitization with captured error text and stage, connected-component counting; plus canonical SMILES. Lazily imported; a clear `RDKitUnavailableError` if missing | yes |
| `src/evaluation/generation_metrics.py` | **new** | the spec's metric table and denominators over a list of `DecodeResult`s; uniqueness/novelty from SMILES strings already carried on the results | **no** |
| `src/evaluation/geometry_checks.py` | **new** | `GeometryCheckConfig` and the named checks of §7 | **no** |
| `src/evaluation/stability_metrics.py` | exists | the three valence variants and the two graph checks of `PHASE5_PLAN.md` §12.2–12.3 | **no** |
| `scripts/evaluate_molecules.py` | **new** | CLI: checkpoint or saved samples → decode → metrics → JSON + optional per-sample JSONL | only via the decoder |

`src/evaluation/__init__.py` stays minimal; the modules are imported by path, as
the existing ones are.

Consequence: §6's denominator accounting — the part of Phase 6 the spec demands
be verified on a hand-constructed set — is unit-tested locally **today**, with
no new dependency.

## 4. Decoder: the specified procedure, as checkable invariants

The spec's 7-step procedure, with each step's failure mode and the invariant a
test pins. Vocabulary comes from `src/data/qm9_preprocessing.py` as the single
source of truth (`ATOM_NUMBERS=(1,6,7,8,9)`, `CHARGE_VALUES=(-1,0,1)`,
`BOND_NAMES`, `COORD_SCALE=1.723299503326416`), and a vocabulary version is
stored in checkpoints and results.

| Step | Action | Failure is | Invariant |
| --- | --- | --- | --- |
| 1 | `atom_counts[b] > 0` and `== atom_mask[b].sum()`; real atom indices in existing order; all atom/charge/bond IDs valid; coordinates finite with shape `[count,3]`; off-diagonal bond matrix symmetric | a **conversion failure with a recorded reason** — never a cue to guess a class or silently pick one triangle | **J1** count is never inferred from padded width; **J2** an asymmetric bond matrix fails explicitly rather than being symmetrized |
| 2 | multiply coordinates by `COORD_SCALE = 1.723299503326416`; **no** translation, **no** recentering; check and report the centering residual against a configurable tolerance; **no** `AddHs` | — | **J3** hydrogens are a generated atom class, so `AddHs` would change the requested count and is never called |
| 3 | `RWMol`; one atom per real position with mapped atomic number and formal charge; for every `i < j` skip class 0 and add the mapped bond type for 1–4; for class 4 set the bond **and both endpoint atoms** aromatic before sanitization | — | **J4** each unordered pair is read exactly once; **J5** aromatic predictions are never silently rewritten as alternating single/double |
| 4 | attach a conformer with the inverse-scaled positions; check coordinate and pairwise-distance finiteness; record geometry diagnostics including minimum pair distance | — | **J6** any overlap threshold is a named configurable check reported **separately** from chemical validity |
| 5 | convert to `Mol`, keep an unsanitized copy for diagnostics, sanitize a **separate** copy with RDKit's normal sanitization; capture the exception text and the failing stage/flags | a **sanitization failure**, recorded | **J7** no repair: no valence fix, no bond deletion, no charge neutralization, no dropped atoms |
| 6 | count connected components; `connected = (component_count == 1)`; keep disconnected molecules as generated | — | **J8** connectedness is reported separately from conversion and sanitization, since a disconnected graph can still sanitize; no fragment is dropped and the largest component is never silently kept |
| 7 | return **one** `DecodeResult` per requested sample with conversion status, sanitization status, component count, geometry checks, mapped representation, RDKit error/stage, and the sanitized molecule when available | — | **J9** failed attempts are never filtered out of denominators; every attempt has a result |

Reference implementations read for guidance (to be **vendored with attribution**,
not copied wholesale, and with no SemlaFlow runtime dependency, per the spec):
`semla-flow/semlaflow/util/rdkit.py:264` `mol_from_atoms` — note its ordering,
which this decoder follows: build an editable mol, `SetFormalCharge` per atom,
attach the conformer, add bonds from `IDX_BOND_MAP = {1:SINGLE, 2:DOUBLE,
3:TRIPLE, 4:AROMATIC}` (identical to this project's class IDs 1–4), then
`atom.UpdatePropertyCache(strict=False)` per atom **before** `Chem.SanitizeMol`.
That `UpdatePropertyCache` call is the detail most likely to be missed and the
one that makes sanitization report a valence error rather than raise from an
uninitialized cache.

**Predicted dominant failure mode, stated as a prediction to measure rather than
a claim:** aromatic bonds. Measured in the training split, aromatic bonds are
0.558% of valid pairs but appear in 16.2% of molecules
(`PHASE5_PLAN.md` §5.1), and an aromatic bond that is not part of a chemically
valid ring fails RDKit kekulization — a failure the spec forbids repairing. So
report, as decoder diagnostics: the number of aromatic bonds per sample, whether
each lies in a ring of the reconstructed graph, and the share of sanitization
failures whose captured RDKit text is a kekulization error. If that share is
large, the finding is about the bond head's aromatic class, not about the
decoder.

## 5. `EvaluationConfig`

Versioned and serializable (spec), written into every results JSON:

| Field | Value / source |
| --- | --- |
| `rdkit_version` | resolved at run time; `null` when running the dependency-free subset |
| `vocabulary_version` | from `src/data/qm9_preprocessing.py`; stored in checkpoints and results |
| `coordinate_scale` | `1.723299503326416` |
| `canonicalization` | `canonical=True`, `isomericSmiles=True`, **no stereochemistry inferred from 3D** in the primary metric |
| `training_reference_split` | `train` only — never validation or test |
| `descriptor_names` | fixed list: molecular weight, logP, TPSA, H-bond donors, H-bond acceptors, rotatable bonds |
| `geometry_checks` | §7's named checks with values and units |
| `sampler_config` | the `JointSamplerConfig` that produced the samples, including `steps` and resolved `init` |
| `stability_variants` | `neutral`, `charge_aware`, `permissive` (`PHASE5_PLAN.md` §12.2) |

## 6. Metrics and denominators

Specified; reproduced here as the implementation checklist for
`src/evaluation/generation_metrics.py`. `attempted` is the number **requested
from the sampler**, including schema, conversion, sanitization and geometry
failures. `converted` ends at successful graph and conformer construction,
before sanitization.

| Metric | Numerator | Reported as |
| --- | --- | --- |
| Conversion success | valid schema + RDKit graph + conformer | `converted / attempted` |
| Chemical validity (conditional) | converted samples that sanitize | `sanitized / converted` |
| **Chemical validity (overall, headline)** | samples that sanitize | `sanitized / attempted`, **alongside** the conditional rate |
| Connectedness (conditional) | sanitized with exactly one component | `connected / sanitized` |
| Connectedness (overall) | sanitized and connected | also `connected / attempted` |
| Uniqueness | distinct canonical isomeric SMILES among sanitized | `unique_valid / sanitized`, plus the duplicate count |
| Novelty (sample-level) | sanitized sample **instances** whose SMILES is absent from the canonicalized training set | `novel_valid_sample_instances / sanitized`; disconnected-but-sanitized molecules stay in the denominator and are separately identified |
| Novelty (unique-level, supplementary) | distinct sanitized SMILES absent from training | `novel_unique_valid / unique_valid` |
| Geometry checks | samples passing every predeclared check | `geometry_pass / attempted` **and** `geometry_pass_converted / converted` |

Rules that the implementation must enforce structurally, not by convention:

- **K1** No headline rate is computed from survivors of an earlier stage without
  the attempt-level rate also being reported. Enforce by having every rate
  function return `(numerator, denominator, value_or_na)` triples, so a bare
  float cannot be emitted.
- **K2** A zero denominator reports `n/a` and retains both numbers. Never
  substitute `0.0` — the difference between "no sample sanitized" and "0% of
  nothing" is exactly what this phase is for.
- **K3** The training reference set is built from the **training split only**,
  with the same RDKit version, settings and sanitization policy as the generated
  molecules, and duplicate training SMILES collapsed for membership.
- **K4** Only sanitized molecules are canonicalized. Descriptors are undefined
  for unsanitized samples: report the count, do not impute.

**Training reference set, computed cost:** canonicalizing 96,663 training
molecules is a one-off of order minutes, so cache it
(`outputs/phase6/train_smiles.json`, built with the same `EvaluationConfig` and
keyed by RDKit version + vocabulary version) and invalidate on either version
changing. Building it requires decoding **real** QM9 molecules through the same
decoder, which is also the decisive decoder test — see gate G6 in §9.

## 7. Geometry and distribution monitoring

**Geometry checks** (`GeometryCheckConfig`, each reported separately as well as
combined, per the spec):

| Check | Initial value | Status |
| --- | --- | --- |
| finite coordinates | — | specified |
| centre-of-geometry residual in source units | `<= 1e-3 Å` | specified as the initial tolerance |
| minimum pair distance / overlap | optional | **not enabled by default.** If enabled, its value, units and the source for choosing it must be recorded, and it is selected from training data only, never tuned against test results |
| bond-length range by decoded bond category | optional | same condition |

A geometry pass is **not** chemical validity and must not be reported as such.

**Distributions** (always reported alongside the rates; the spec forbids
summarizing generation quality with validity alone). Phase 5 already adds the
charge and bond tables (`PHASE5_PLAN.md` §12.1); Phase 6 adds the
sanitized-output variant of each, which is what exposes validity-dependent
selection:

- **Atom count:** probability mass by exact requested count over all attempted
  outputs vs the training count distribution, **and** the count distribution
  among sanitized outputs.
- **Atom types, charges, bond categories:** all-generated-real-atoms (or all
  valid unordered pairs, same upper-triangle denominator as training) vs
  training, **and** the sanitized-output frequencies. Bonds in two tables: all
  pairs including `NO_BOND` (training reference 88.200 / 10.685 / 0.380 / 0.179
  / 0.558) and bonded pairs only, renormalized (90.53 / 3.22 / 1.52 / 4.73).
- **Molecular properties:** the fixed descriptor list, sanitized molecules as the
  primary denominator, with coverage reported as `property_defined / attempted`
  and `/ sanitized`. State the RDKit version and descriptor implementation. If
  QM9 target properties are present in the loaded records, compare only
  explicitly named matching properties with the same calculation and units.
- **Coordinates and geometry:** inverse-scaled; finite-coordinate rate,
  centre-of-geometry residual, radius of gyration, pairwise distance
  distributions, and **bond-length distributions by decoded bond category** in Å
  — the last being new in Phase 6 and the direct chemical successor to Phase 4's
  per-element-pair distance table (`PHASE4_SAMPLE_QUALITY.md` §4.2).
- For every categorical distribution, state whether it is computed from all
  decoder-valid outputs or only sanitized ones, and give both where possible so
  invalid samples stay visible.

**Per-field endpoint margins** (`margin_summary`, distribution and near-ties, not
means) for atom, charge and bond, closing
`GUMBEL_SAMPLER_INITIALIZATION.md` open item 3 for the remaining two fields.

**Both `init` values from one checkpoint**, reported as a pair, per the standing
requirement — `"gumbel"` (default) and `"uniform"` (paper-faithful). Phase 6 is
the first place the pair can be compared on *validity* rather than only on
diversity, and `PHASE4_SAMPLE_QUALITY.md` §7's caveat carries over: `uniform`
generates few heteroatoms, and a set with few heteroatoms has fewer ways to
violate a valence, which can flatter exactly these metrics.

## 8. Tests

### 8.1 New files

| File | Needs RDKit? | Contents |
| --- | --- | --- |
| `tests/test_decode_schema.py` | **no** | `DecodeResultTests`, `SchemaValidationTests`, `CoordinateScaleTests`: count/mask disagreement is a recorded conversion failure (**J1**); an asymmetric bond matrix fails explicitly (**J2**); out-of-range atom/charge/bond IDs fail with a reason; non-finite or wrong-shaped coordinates fail; inverse scaling multiplies by exactly `COORD_SCALE` and applies no translation (**J3**); the centering residual is computed in source units; a one-atom sample is handled |
| `tests/test_generation_metrics.py` | **no** | `DenominatorTests` on the **hand-constructed set the spec requires**: conversion failures, sanitized and unsanitized molecules, disconnected structures, duplicates and training-set matches, with every rate checked by hand (**K1**); zero denominators report `n/a` with numerator and denominator retained (**K2**); `attempted` equals the requested count in every case (**J9**); novelty uses the training split only (**K3**); descriptors are absent, not zero, for unsanitized samples (**K4**) |
| `tests/test_geometry_checks.py` | **no** | each named check independently, the combined pass rate, and that a geometry pass is reported separately from validity (**J6**) |
| `tests/test_rdkit_decoder.py` | **yes**, via `@unittest.skipUnless(HAVE_RDKIT, ...)` | round-trip of the vocabulary mappings (class ID → atomic number / charge / bond type); aromatic bonds get aromatic flags on the bond and both endpoints (**J5**); each unordered pair added exactly once (**J4**); a deliberately over-valent molecule records a sanitization failure **without** repair (**J7**); a two-fragment molecule sanitizes and reports `component_count == 2` (**J8**); `AddHs` is never called (**J3**); **real QM9 molecules round-trip to sanitized molecules** (gate G6) |

The skip decorator is the mechanism that makes option C's test suite green on a
machine without RDKit while keeping the RDKit tests in the repository rather than
in a branch. State the skip count in the run record so a skipped suite is never
mistaken for a passing one.

### 8.2 Must keep passing

All 151 existing tests plus everything `PHASE5_PLAN.md` §10 adds. Phase 6 touches
no model, path, objective, trainer or sampler code — it consumes
`GeneratedBatch` and nothing else — so a Phase 6 change that breaks a Phase 1–5
test indicates the boundary has been violated.

## 9. Sequencing and gates

| Gate | What must be true | What measures it | Blocks |
| --- | --- | --- | --- |
| **G5** | The RDKit decision (§2) is made | the user's choice; if A or C, the resolved version recorded in `EvaluationConfig` | the RDKit half of Phase 6; **not** the schema, denominator, geometry or stability work |
| **G6** | The decoder is correct | **real QM9 molecules decode and sanitize at a rate near 1.0.** This is the decisive test: the inputs are known-valid, so any failure is a decoder, vocabulary or scale bug, not a model result. Run it before scoring a single generated sample | reporting any generated validity number |
| **G7** | The accounting is correct | `tests/test_generation_metrics.py`'s hand-constructed set (§8.1), which is the spec's own acceptance line | publishing the metric table |
| **G8** | The checkpoint is worth measuring | **proposal, not specified:** report *headline* Phase 6 numbers only for a checkpoint whose charge-aware atom stability is ≳ 0.95, equivalently σ ≲ 0.03 Å on `PHASE4_SAMPLE_QUALITY.md` §4.1's noise ladder. Below that, run the pipeline anyway but label it a plumbing run | interpreting validity as a model result rather than a geometry result |

G8 deserves its reasoning stated, since it is a judgement call. At the Phase 4
geometry quality (atom stability 0.593, effective σ ≈ 0.08 Å), the expected RDKit
validity is near zero, and that number would carry no information about the
decoder, the bond head or the charge head — it would restate the geometry
measurement in a noisier way. The pipeline should still be exercised early (that
is what G6 and G7 are for, and they use *real* molecules and *hand-built* cases,
not samples), but a headline validity rate from a geometrically broken
checkpoint invites being quoted out of context.

Implementation order inside the gates: `schema.py` → `generation_metrics.py` →
`geometry_checks.py` (all dependency-free, all unit-tested, no gate but G7) →
`rdkit_decoder.py` → `scripts/evaluate_molecules.py` (both behind G5) → the
training SMILES cache and G6 → scoring.

## 10. Slurm jobs

| Job | Status | What it does | Produces | Expected time |
| --- | --- | --- | --- | --- |
| `jobs/molecule_eval.slurm` | **new** | `scripts/evaluate_molecules.py` on a Phase 5 checkpoint: sample both `init` values, decode, sanitize, score the §6 table and the §7 distributions. Env: `NAME`, `SAMPLES`, `STEPS`, `INITS` | `outputs/phase6/<NAME>_molecules.json`, optional per-sample JSONL with sample index, seed, vocabulary version, coordinate scale and RDKit version | **computed estimate: ≈ 5–20 min.** Sampling is nearly free (2,000 samples at 100 steps took 8 s in Phase 4, so 10,000 ≈ 40 s); RDKit sanitization of 10,000 small molecules is seconds to a minute; the dominant one-off cost is the training SMILES reference set (§6), which is minutes and cached. Request `00:30:00` |
| `jobs/build_train_smiles.slurm` | **optional** | build and cache the training reference set alone, so `molecule_eval` never pays for it | `outputs/phase6/train_smiles.json` | minutes, once |
| `jobs/joint_eval.slurm` | **extend** | keep reporting the dependency-free metrics (stability variants, charge/bond distributions, geometry, margins) so a Phase 5 checkpoint is scored with or without RDKit | `outputs/phase5/<NAME>_eval.json` | ≈ 10 min |

Conventions to reuse from the existing jobs: `-A naiss2026-3-466-gpu`, `-p gpu`,
`--gpus=1`, `--cpus-per-task=8`, `PROJECT_DIR=/nobackup/proj/flash/azizpour-group-alvis/personal/bettoni/RMSW-molecular-generation`,
`module load GPU/PyTorch/2.9.1-CUDA-12.9.1-eb`, `source .venv/bin/activate`,
`set -euo pipefail`, env-var settings, `mkdir -p logs outputs/phase6`.

Note that Phase 6 is CPU-bound once the samples exist (RDKit, SMILES, descriptors),
so an evaluation of **saved** samples (`--samples outputs/phase5/<NAME>_samples.pt`)
needs no GPU at all. Decoding and scoring a saved 2,000-sample file is a minute of
CPU and is therefore laptop-legal under the standing preference — useful for
iterating on the decoder without a queue wait, provided the sampling itself was
done on the cluster. Generating fresh samples is not.

Artifacts: `outputs/` and `*.pt` are gitignored, so Phase 6 results need
`git add -f`, and logs are copied into `logs/phase6/`. The per-sample JSONL can
be large; keep it optional and out of git by default.

## 11. Open items and decisions needed from the user

1. **RDKit (§2) — the chief decision.** Option A (install now, locally and on the
   cluster, and add to `requirements.txt`), B (stay dependency-free and drop
   validity/uniqueness/novelty), or C (**recommended**: build the
   dependency-free layers now behind an optional boundary, install later). C
   still needs A eventually; it only decouples the schedule. A version pin for
   Python 3.9 must be resolved and recorded at install time.
2. **Whether to enable the optional geometry checks** (minimum pair distance /
   overlap, bond-length ranges by category). The spec leaves them optional and
   requires their value, units and selection source to be recorded if enabled,
   chosen from training data only. **Recommendation: leave them disabled for the
   first Phase 6 report** and report the raw minimum-pair-distance and
   bond-length distributions instead, so a threshold can be chosen from the
   observed training distribution rather than guessed and then justified.
3. **Gate G8's stability floor** (§9) is a proposal, not specified. Confirm or
   replace the ≳ 0.95 charge-aware atom stability threshold for reporting
   headline validity.
4. **The aromatic bond-order convention** used by the Phase 5 valence-consistency
   check (1.5 proposed, `PHASE5_PLAN.md` §14 item 5) also appears in Phase 6's
   bond-length-by-category table; keep the two consistent.
5. **Split provenance** remains unresolved in the spec's own unresolved-work
   list: split sizes are train 96,663 / val 19,835 / test 12,930 with unknown
   membership provenance. Novelty is defined against the training split, so a
   novelty number is only as trustworthy as that split. **Resolve provenance
   before making any benchmark-comparison claim** against published QM9 numbers;
   it does not block implementing or running Phase 6 against the fixed
   provisional splits.
6. **`outputs/` is gitignored**, so every JSON this phase produces is untracked
   unless force-added — the same unresolved decision as
   `GUMBEL_SAMPLER_INITIALIZATION.md` open item 4 and
   `PHASE4_SAMPLE_QUALITY.md` open item 6.
7. **Class weighting / a valence-aware objective** is the natural response if
   Phase 6 shows the bond head decoding too few bonds (`PHASE5_PLAN.md` §5.2).
   The spec classes it as a separately reported change because it departs from
   Eq. 11, the paper's exact NLL. It is listed here so Phase 6's findings have a
   designated successor rather than turning into an in-place edit of the Phase 5
   objective.
8. **Phase 6 measures validity; it does not create it.** If the Phase 4 scale
   runs and Phase 5 leave effective coordinate error near 0.08 Å, the expected
   result of this entire phase is a validity rate near zero with a correct
   denominator — which is a useful, publishable stage measurement, and should be
   written up as one rather than read as a Phase 6 failure.

## 12. Implementation record (2026-12-06)

### 12.1 What exists

| File | Contents |
| --- | --- |
| `src/decoding/schema.py` | steps 1–2, `DecoderConfig` (coordinate units **required**: `normalized` ×`COORD_SCALE`, `angstrom` ×1, since the saved samples are already in Å), `DecodeResult`, `VOCABULARY_VERSION`. No RDKit |
| `src/decoding/rdkit_decoder.py` | steps 3–6, canonical SMILES, the six descriptors, `DECODER_VERSION`. RDKit imported lazily (`HAVE_RDKIT`) |
| `src/evaluation/generation_metrics.py` | §6 table as `{numerator, denominator, value}` triples, `"n/a"` on a zero denominator, failure breakdown by RDKit exception type, aromatic diagnostics, by-atom-count validity, descriptor summaries with W1 to the training split. No RDKit |
| `scripts/evaluate_molecules.py` | samples `.pt` → `outputs/phase6/<name>_evalseed<E>_molecules.json` (+ optional JSONL). Builds and caches the training reference (`outputs/phase6/train_reference.json`), which is gate G6, and stops if it fails |
| `jobs/molecule_eval.slurm` | builds the reference once, then runs the script once per samples file given |
| `jobs/submit_seed_sweep.sh` | `eval` / `all` queue one `molecule_eval` job behind the 18 evals (`afterany`); `rdkit` submits it alone |
| `scripts/aggregate_seeds.py` | joins each molecules report to its eval cell; new "Chemical validity (RDKit, Phase 6)" group, `valid` and `valid_strict` in the per-seed tables |
| tests | `test_decode_schema.py`, `test_generation_metrics.py` (G7), `test_rdkit_decoder.py` (incl. G6 on ~1,000 test-split molecules), `test_evaluate_molecules.py`, RDKit join in `test_aggregate_seeds.py`: 376 tests pass |

### 12.2 Departures from the plan

- **No implicit hydrogens.** Every atom is `SetNoImplicit(True)`, which SemlaFlow's `mol_from_atoms`
  does not do. Hydrogens are generated atoms, so an under-valent atom must stay a radical rather
  than gain an invisible H (that would be a repair, J3/J7). RDKit sanitizes radicals, so the
  report adds `valid_closed_shell` (no radical electrons) and `valid_connected_closed_shell`
  beside validity. This is §12.4 of `PHASE5_PLAN.md`'s convention (`C[N+]1CC1`).
- **Charge caveat, chosen option:** validity is reported over all samples *and* split by net
  formal charge (`validity_net_neutral`, `validity_net_charged`); charges are not re-derived.
- **No `geometry_checks.py`.** The specified checks (finite coordinates, centring residual ≤ 1e-3 Å)
  are recorded per sample in `DecodeResult.geometry`; the minimum pair distance is recorded and not
  judged (§11 item 2). Geometry pass is reported apart from validity.
- **No `build_train_smiles.slurm`.** `molecule_eval.slurm` builds the reference in its first step,
  before the loop, so samples files never race to build it.
- **G8** is recorded per variant (`gate_g8`: `headline` / `plumbing`) from the eval report's
  charge-aware atom stability. It changes nothing; it is still a proposal (§11 item 3).
- The script runs `evaluate_joint.py`'s saved samples; it does not sample. Sampling, and so the
  `JointSamplerConfig`, stay in the eval job, whose report is copied into `provenance`.

### 12.3 Gate G6, measured (RDKit 2025.09.2, whole training split, 96,663 molecules)

| | rate |
| --- | --- |
| validity | **0.9979** (96,464) → G6 passes at 0.99 |
| molecules with no charge label: validity | 0.9998 (76,141 / 76,155) |
| molecules with no charge label: closed-shell | 0.9871 (75,176 / 76,155) |
| closed-shell validity, all molecules (the ceiling of `valid_closed_shell`) | 0.7972 |
| uniqueness | 0.9991 |

All 199 failures are kekulization errors. The 965 uncharged molecules that decode as radicals
are in the labels, not the decoder: 959 of them have no aromatic bond, and their radical atoms
come in N(bond-order sum 2) / C(sum 3) pairs, e.g. `O[N][C]1CCC1`. That is an oxime whose C=N is
labelled single. So the closed-shell ceiling is below 1 for a data reason, as the charge ceiling is.

### 12.4 First numbers (pre-sweep Fisher checkpoint, eval seed 0, 2,000 molecules; a plumbing run under G8)

| | `mixture_logs` | `eq28` |
| --- | --- | --- |
| validity | 0.533 | 0.416 |
| valid and connected | 0.399 | 0.343 |
| valid, closed-shell | 0.112 | 0.085 |
| uniqueness / novelty | 1.000 / 0.948 | 1.000 / 0.966 |
| validity with / without an aromatic bond | 0.116 / 0.682 | — |
| sanitization failures: valence / kekulization | 0.66 / 0.34 | 0.74 / 0.26 |

The §4 prediction holds in direction: a sample with an aromatic bond is far less often valid, and
509 of 1,815 aromatic bonds lie outside any ring. But valence errors are still the larger share of
failures. The seed sweep's 18 samples files are scored by `jobs/molecule_eval.slurm` after the evals.
