**# QM9 preprocessing contract (draft)**



**\*\*Status:\*\*** project preprocessing contract updated from the inspected SemlaFlow source and a read-only tiny-sample check. Model-specific loss formulas still require specification. This document does not change \`.smol\` data or the SemlaFlow reference repository.



The labels below distinguish **\*\*verified behavior\*\*** (directly read from the reference code or local report), **\*\*project decision\*\*** (the behavior proposed here), and **\*\*to validate\*\*** (not established by code inspection or the tiny check).



**## Data and split assumptions**



\- The current \`train.smol\`, \`val.smol\`, and \`test.smol\` were downloaded from SemlaFlow's Google Drive, as confirmed by the project owner.

\- Use these files as the provisional experimental splits. The exact source-record membership and correspondence to SemlaFlow's notebook split procedure are not verified; see the provenance notes in \`NEXT_STEPS_FOR_MODEL_IMPLEMENTATION.md\` and the repository's integrity report.

\- Use the stored Cartesian coordinates as provided. The \`.smol\` format contains no unit field. Do not rewrite or normalize coordinates in the source files.

\- **\*\*Verified reference scale provenance:\*\*** the QM9 notebook serializes \`GeometricMol.from_rdkit\` objects before applying coordinate preprocessing (\`semla-flow/notebooks/qm9.ipynb\`, cells 16 and 20). It later calls \`standardise_coords(train_coords, train_mask)\` and records \`1.723299503326416\` (\`cell 28\`); \`semlaflow/scriptutil.py:20-22,74-76\` uses that constant as a divisor at retrieval time. The helper's implementation (\`semlaflow/util/functional.py:497-521\`) computes a biased variance over real coordinates and returns its square root, but **\*\*does not center coordinates\*\***, despite its docstring saying it does. Therefore this measured scale is for the raw training-coordinate population as passed by the notebook, not the centered-coordinate statistic. Per-molecule centering before or after division is algebraically equivalent for the resulting centered coordinates.

\- The local \`1.398554801940918\` is a distinct statistic computed after centering under the local analysis convention. It must not replace the reference constant. The numerical derivation of the reference constant is supported by the notebook code.

\- If a future contract introduces a newly estimated global quantity, fit it on training data only, record its definition and value, and reuse it unchanged for validation, test, sampling, and evaluation.



**## Coordinate preprocessing**



For each molecule, use the coordinates of real atoms only:



1\. Divide stored coordinates by the fixed training-derived scale \`1.723299503326416\`. This is a single fixed divisor, not a per-split or per-molecule normalization.

2\. Subtract the arithmetic mean of the molecule's atom coordinates. Do not use atomic masses.

3\. During **\*\*training only\*\***, apply an independent random 3D rotation after scaling and centering. **\*\*Project decision:\*\*** sample uniformly over SO(3) using SciPy \`Rotation.random\` (or a mathematically equivalent, documented algorithm). Record algorithm/library version, root seed, split/epoch/sample keying, and the point at which each random draw occurs in the run configuration. The tiny check verifies repeatability for an explicitly supplied NumPy generator, not DataLoader worker scheduling; verify that separately before training.

4\. During **\*\*validation and test\*\***, apply scaling and arithmetic centering but no random rotation. This makes evaluation preprocessing deterministic.



For generation, model coordinates use the normalized, centered data convention. Multiply by the same fixed scale before molecule reconstruction or coordinate metrics to return to the stored source-coordinate scale. Generated molecules have no meaningful original translation; retain their centered placement. If a rotation was applied to a known reference molecule and the unrotated frame is needed, apply the recorded inverse rotation and restore its recorded center. For rotationally invariant metrics, no inverse rotation is needed. Internal model layers such as SemlaFlow's \`CoordNorm\` may recenter and rescale hidden coordinate sets for architectural reasons; this is not another dataset transform and must not be folded into the external inverse coordinate transform.



Do not center by a mass-weighted center. Although SemlaFlow's transform comments call this a center of mass, its \`GeometricMol.com\` implementation computes the arithmetic coordinate mean (\`sum(coords) / atom_count\`).



**## Atom, charge, bond, and count representation**



\- **\*\*Atoms:\*\*** represent QM9 atomic numbers \`{1, 6, 7, 8, 9}\` (H, C, N, O, F) as categorical features using one shared, documented vocabulary. Reserve a padding index distinct from every real atom type. Do not infer or add elements from SemlaFlow's broader vocabulary for this QM9 pipeline.

\- **\*\*Formal charges:\*\*** retain integer formal charges in the source representation and map them through one fixed, documented categorical mapping for model inputs and outputs. Padding has a separate sentinel/index and is never interpreted as a real charge.

\- **\*\*Bonds:\*\*** represent pairwise bond categories using a fixed vocabulary for the supported bond types plus a distinct no-bond category. Bond order is categorical; the adjacency diagonal is no-bond. Padding pairs are excluded with the atom mask rather than learned as chemical no-bonds.

\- **\*\*Atom count:\*\*** the number of real atoms is explicit as the sum of the atom mask. For generation, the count must be supplied or sampled by a documented count model/distribution and included in each run's configuration. Do not infer generated atom count from padded tensor width.



**## Padding, masks, and losses**



\- Batch tensors are padded to the largest molecule in a batch or to the selected size bucket. Use \`mask[b, i] = 1\` for a real atom and \`0\` for padding.

\- Padded coordinates and atom/charge features are zero-filled; their categorical values are not targets. Masked coordinates must be multiplied/selected out after geometric operations that could make padded values nonzero.

\- **\*\*Common mask rule:\*\*** atomwise terms include only real atoms; pairwise bond terms include only pairs where both endpoint masks are real, with diagonal handling following the no-self-bond convention. Padding must not contribute as a target.

\- **\*\*Model-specific rule:\*\*** each objective must state its own exact reduction, denominator, and aggregation (for example, per coordinate component, per atom, per molecule, or per valid pair). Flow-matching coordinate loss, atom categorical loss, and bond loss need not share one denominator. Do not finalize these formulas before selecting the architecture/objective, and ensure padding width does not silently change the intended weighting.

\- Confirm masks and padded values at the collate boundary; do not rely on an all-zero feature vector alone to identify padding.



**## Transform behavior by stage**



\| Stage | Coordinate operations | Categorical/padding behavior |

\| --- | --- | --- |

\| Training data | Scale, arithmetic-center, random uniform 3D rotation per retrieval | Fixed vocabularies and mappings; pad and mask per batch |

\| Validation data | Scale and arithmetic-center; no random rotation | Same vocabularies, mappings, padding and masks as training |

\| Test data | Scale and arithmetic-center; no random rotation | Same vocabularies, mappings, padding and masks as training |

\| Sampling | Generate normalized coordinates; apply the shared inverse scale before reconstruction | Use sampled/supplied atom count and decode atom, charge, and bond categories; exclude padding |

\| Evaluation | Convert reference and generated coordinates to the stored source-coordinate scale; use a documented alignment/invariance convention | Decode with the same vocabularies; validate molecules and report invalid cases rather than silently dropping them |



No preprocessing parameter may be estimated separately on validation or test. If a future contract change introduces a train-fitted quantity, record its training-data source and value and apply it unchanged to every other stage.



**## Comparison with SemlaFlow**



**### Verified behavior in the reference repository**



\- \`semlaflow/notebooks/qm9.ipynb\` cells 16, 20, and 28 show raw RDKit molecule serialization followed by measurement of the coordinate scale. \`semlaflow/util/functional.py:497-521\` calculates biased variance over real coordinates and returns its square root, but does not perform the centering claimed in its docstring. \`semlaflow/scriptutil.py:20-22,74-76\` declares and applies the resulting fixed QM9 divisor at dataset retrieval.

\- \`semlaflow/scriptutil.py:74-88\` applies operations in this order: divide coordinates by \`coord_std\`, sample three components with \`np.random.rand(3) \* 2π\`, rotate, then call \`zero_com\`. Scaling alone does not guarantee componentwise standard-normal coordinates. \`semlaflow/util/molrepr.py:560-575\` confirms \`zero_com\` subtracts the arithmetic coordinate mean and \`scale\` multiplies by its scalar argument; \`rotate\` delegates to the functional helper. \`semlaflow/util/functional.py:524-539\` applies the tuple as extrinsic \`xyz\` Euler angles. Independent uniform Euler angles are not the same algorithm as a uniform Haar sample over SO(3).

\- The same QM9 scale constant is selected in training (\`semlaflow/train.py:192-205\`), evaluation (\`semlaflow/evaluate.py:124-135\`), and prediction/generation (\`semlaflow/predict.py:133-144\`). Generation conversion restores source coordinate units by multiplying by \`coord_scale\` (\`semlaflow/models/fm.py:913-914,968-969\`). The shared \`build_dm\` retrieval transform is used for the training and validation datasets; test/evaluation selects the corresponding split and applies the same \`mol_transform\` (\`train.py:204-216\`, \`evaluate.py:134-145\`). These source paths use one QM9 constant, not split-specific estimates.

\- After geometry, \`mol_transform\` converts atomic numbers to element symbols and vocabulary one-hot features, encodes bond IDs with \`one_hot_encode_tensor\`, maps signed formal charges through \`CHARGE_IDX_MAP\`, and returns a copied molecule through \`\_copy_with\` (\`semlaflow/scriptutil.py:79-88\`). Reference atom token IDs and charge IDs are not the project's class IDs; project tensors use explicit project mappings and integer labels at the clean-batch boundary.

\- Reference vocabulary indices can be decoded through \`Vocabulary.idx_token_map\` (\`semlaflow/util/tokeniser.py:54-64\`), and charge indices through \`IDX_CHARGE_MAP\` (\`semlaflow/util/rdkit.py:65-66\`); the project adapter defines its own \`decode_atoms\` and \`decode_charges\` inverse functions. The tiny check verifies project mapping round trips and bond symmetry. It does not exercise full RDKit molecule export.

\- \`semlaflow/util/molrepr.py:378-379,560-562\` computes the per-molecule arithmetic coordinate mean and subtracts it. The \`com\` name and script comment say center of mass, but the implementation does not use atomic masses.

\- \`semlaflow/data/datasets.py:46-50\` applies transforms on each item retrieval. \`semlaflow/train.py:204-216\` passes the same transform to train and validation (then samples validation items); \`semlaflow/evaluate.py:134-145\` applies it to the selected split. Thus the reference path includes fresh random Euler rotations during validation/evaluation retrieval, as well as training.

\- \`semlaflow/models/semla.py:30-85,845\` shows that \`CoordNorm\` recenters hidden coordinate sets and may apply learnable/length/GVP normalization; the model output coordinates are also recentered. These are architectural operations, separate from dataset scaling and its inverse.

\- \`semlaflow/data/datamodules.py:187-206,220-233\` pads with a fake molecule, then returns coordinates/features/bonds/charges/mask. Padding behavior is implementation-specific; this inspection does not establish that the reference losses follow this draft's proposed masks/reductions.

\- Tiny checks confirmed distance preservation and inverse scale/rotation/centering for the project adapter. Reference generation multiplies normalized predicted coordinates by \`coord_scale\` (\`semlaflow/models/fm.py:913-914,968-969\`) before the molecule builder consumes them (\`:971-985\`). The project adapter has not yet exercised RDKit export end to end.

\- \`data/qm9/qm9_integrity_report.json\` reports the three split counts, supported QM9 atomic numbers and bond IDs, no recorded structural issues, and finite coordinates. It explicitly warns that these checks do not establish full chemical validity and cannot prove that constructor-default charges/bonds were explicit source fields.



**### Project decisions and intentional differences**



This project keeps the same fixed scale and arithmetic centering as reference, but deliberately applies random rotation only during training so validation and test preprocessing is repeatable. It proposes a uniform SO(3) sampler and narrow QM9 atom vocabulary. These are project choices, not claims about SemlaFlow. The centered-training-coordinate statistic \`1.398554801940918\` is not substituted for the fixed reference scale. SemlaFlow's internal \`CoordNorm\` is model behavior and is not reproduced by the data adapter.



**## Small-sample check and remaining validation**



\- **\*\*Checked read-only:\*\*** a tiny sample from each split was loaded, transformed, collated, and inverse-transformed. The executable check verifies mappings, finite/centered coordinates, seeded rotation repeatability and distance preservation, inverse coordinate recovery (tolerance \`2e-6\`), padding/masks/pair masks, and the actual SemlaFlow collator's padding behavior. Raw sample means were nonzero, confirming \`.smol\` coordinates are not pre-centered. Source \`.smol\` checksums were unchanged.

\- **\*\*Not checked:\*\*** unit metadata within the binary files; rotation invariance to DataLoader worker count/scheduling and NumPy worker seeding; model forward/loss/sampling or RDKit reconstruction/export; exact full-dataset split provenance. The coordinate unit is not specified in the \`.smol\` files. SemlaFlow's seed initialization and worker-specific NumPy RNG behavior remain to be inspected before claiming reproducible reference rotations.

\- Put the coordinate scale, centering convention, rotation algorithm/seed/keying, vocabularies, charge/bond mappings, and padding convention in the run configuration/checkpoint metadata. Record each model-specific loss formula and reduction there once selected.

\- Specify exact loss formulas and reductions after selecting the model architecture/objectives, before implementing their training path.

\- If the proposed rotation policy, categorical mappings, count handling, or objective changes, update this document before implementing the data/model path.
