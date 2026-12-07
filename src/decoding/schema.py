"""Decoder steps 1 and 2 (``md/PHASE6_PLAN.md`` §4), without RDKit.

Step 1 validates one generated sample against the vocabulary and the
``GeneratedBatch`` layout; step 2 puts its coordinates in angstrom.  A sample
that fails step 1 is a *conversion failure with a recorded reason*: nothing is
guessed, inferred from the padded width or symmetrized.

The result type, :class:`DecodeResult`, is shared with the RDKit half
(``decoding/rdkit_decoder.py``, steps 3-6), so the metric layer
(``evaluation/generation_metrics.py``) and its tests run without RDKit.

Invariants pinned by ``tests/test_decode_schema.py``:

* **J1** the atom count comes from ``atom_counts`` and must equal the mask's
  sum; it is never read from the padded width.
* **J2** an asymmetric off-diagonal bond block fails explicitly; neither
  triangle is picked.
* **J3** coordinates are multiplied by the unit's scale and nothing else: no
  translation, no recentering, no hydrogens added.  The centering residual is
  measured in angstrom and reported, not corrected.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Optional

import torch

from qm9_preprocessing import ATOM_NUMBERS, BOND_NAMES, CHARGE_VALUES, COORD_SCALE

# Coordinate scale per input unit.  A sampler's GeneratedBatch is "normalized";
# the saved evaluation samples (scripts/evaluate_joint.py --save-samples) are
# already "angstrom".  Scaling an angstrom file again would silently shrink
# every bond by 1.72, so the unit is always stated, never defaulted.
COORDINATE_UNITS = {"normalized": COORD_SCALE, "angstrom": 1.0}

# The vocabulary in force, written into every result.  Derived from the
# single source of truth, so a change to the class tables changes it.
VOCABULARY_VERSION = (
    "atoms=" + ",".join(map(str, ATOM_NUMBERS))
    + ";charges=" + ",".join(map(str, CHARGE_VALUES))
    + ";bonds=" + ",".join(BOND_NAMES[k] for k in sorted(BOND_NAMES))
)

# Failure stages, in pipeline order.
SCHEMA = "schema"
CONVERSION = "conversion"
SANITIZATION = "sanitization"


@dataclass(frozen=True)
class DecoderConfig:
    """What the decoder needs besides the tensors.

    ``coordinate_units`` has no default on purpose (see ``COORDINATE_UNITS``).
    ``centering_tolerance`` is the specified initial geometry check, in Å
    (``evaluation/point_cloud_metrics.GeometryCheckConfig`` uses the same value).
    """

    coordinate_units: str
    centering_tolerance: float = 1e-3

    def __post_init__(self) -> None:
        if self.coordinate_units not in COORDINATE_UNITS:
            raise ValueError(f"coordinate_units must be one of {sorted(COORDINATE_UNITS)}, "
                             f"got {self.coordinate_units!r}")
        if not (math.isfinite(self.centering_tolerance) and self.centering_tolerance > 0):
            raise ValueError("centering_tolerance must be finite and positive")

    @property
    def coordinate_scale(self) -> float:
        return COORDINATE_UNITS[self.coordinate_units]


@dataclass(frozen=True)
class ValidatedSample:
    """A sample that passed step 1, with step 2 applied: ready for RDKit."""

    index: int
    atomic_numbers: tuple[int, ...]
    formal_charges: tuple[int, ...]
    # Every bonded unordered pair once, i < j, with its class ID 1..4.
    bonds: tuple[tuple[int, int, int], ...]
    coords_angstrom: torch.Tensor  # [count, 3], float64
    geometry: dict[str, Any]

    @property
    def atom_count(self) -> int:
        return len(self.atomic_numbers)

    @property
    def net_charge(self) -> int:
        return sum(self.formal_charges)


@dataclass
class DecodeResult:
    """One per requested sample, whatever happened to it (J9).

    ``converted`` ends at graph and conformer construction, before
    sanitization.  ``component_count`` is a property of the converted graph,
    so it is known for converted samples that fail sanitization as well.
    Fields after ``failure_message`` are ``None`` when the stage that defines
    them was not reached; descriptors exist only for sanitized molecules (K4).
    """

    index: int
    atom_count: int
    converted: bool = False
    sanitized: bool = False
    failure_stage: Optional[str] = None
    failure_type: Optional[str] = None
    failure_message: Optional[str] = None
    net_charge: Optional[int] = None
    component_count: Optional[int] = None
    radical_electrons: Optional[int] = None
    aromatic_bonds: Optional[int] = None
    aromatic_bonds_outside_ring: Optional[int] = None
    smiles: Optional[str] = None
    geometry: Optional[dict[str, Any]] = None
    descriptors: Optional[dict[str, float]] = None
    # The sanitized RDKit molecule, kept only on request; never serialized.
    molecule: Any = field(default=None, repr=False, compare=False)

    @property
    def connected(self) -> Optional[bool]:
        return None if self.component_count is None else self.component_count == 1

    @property
    def closed_shell(self) -> Optional[bool]:
        return None if self.radical_electrons is None else self.radical_electrons == 0

    @property
    def geometry_pass(self) -> bool:
        return bool(self.geometry and self.geometry.get("all_pass"))

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out.pop("molecule")
        out["connected"] = self.connected
        return out


def schema_failure(index: int, atom_count: int, failure_type: str, message: str) -> DecodeResult:
    return DecodeResult(index=index, atom_count=atom_count, failure_stage=SCHEMA,
                        failure_type=failure_type, failure_message=message)


def geometry_diagnostics(coords_angstrom: torch.Tensor, config: DecoderConfig) -> dict[str, Any]:
    """Step 4's geometry record, in Å.  Only the specified checks are enabled.

    ``min_pair_distance`` is recorded but not judged: an overlap threshold is an
    optional check that stays disabled until it is chosen from training data
    (``md/PHASE6_PLAN.md`` §11 item 2).  A geometry pass is not chemical validity.
    """
    finite = bool(torch.isfinite(coords_angstrom).all())
    residual = float(coords_angstrom.mean(dim=0).norm()) if finite else math.nan
    min_pair = None
    if finite and coords_angstrom.shape[0] >= 2:
        distances = torch.cdist(coords_angstrom, coords_angstrom)
        n = coords_angstrom.shape[0]
        min_pair = float(distances[~torch.eye(n, dtype=torch.bool)].min())
    centered = finite and residual <= config.centering_tolerance
    return {"finite_coordinates": finite, "centering_residual": residual, "centered": centered,
            "min_pair_distance": min_pair, "all_pass": finite and centered}


def validate_sample(index: int, atom_count: int, atom_mask: torch.Tensor, atom_types: torch.Tensor,
                    charges: torch.Tensor, bonds: torch.Tensor, coords: torch.Tensor,
                    config: DecoderConfig) -> ValidatedSample | DecodeResult:
    """Step 1 and step 2 for one sample of a padded batch.

    Args are one row of the batch: ``atom_mask`` [N], ``atom_types`` and
    ``charges`` [N] class IDs, ``bonds`` [N, N] class IDs, ``coords`` [N, 3]
    in ``config.coordinate_units``.  Returns a :class:`ValidatedSample`, or a
    :class:`DecodeResult` recording the schema failure.
    """
    count = int(atom_count)
    if count <= 0:
        return schema_failure(index, count, "empty_sample", f"atom count {count} is not positive")
    mask = atom_mask.to(torch.bool)
    if int(mask.sum()) != count:  # J1
        return schema_failure(index, count, "count_mask_mismatch",
                              f"atom count {count} != mask sum {int(mask.sum())}")
    real = torch.nonzero(mask, as_tuple=False).flatten()  # real atoms in their existing order

    types = atom_types[real].long()
    if bool(((types < 0) | (types >= len(ATOM_NUMBERS))).any()):
        return schema_failure(index, count, "atom_class_out_of_range",
                              f"atom class IDs must be in [0, {len(ATOM_NUMBERS)}): {types.tolist()}")
    charge_ids = charges[real].long()
    if bool(((charge_ids < 0) | (charge_ids >= len(CHARGE_VALUES))).any()):
        return schema_failure(index, count, "charge_class_out_of_range",
                              f"charge class IDs must be in [0, {len(CHARGE_VALUES)}): {charge_ids.tolist()}")

    block = bonds[real][:, real].long()
    if bool(((block < 0) | (block >= len(BOND_NAMES))).any()):
        return schema_failure(index, count, "bond_class_out_of_range",
                              f"bond class IDs must be in [0, {len(BOND_NAMES)})")
    if bool((block.diagonal() != 0).any()):
        return schema_failure(index, count, "self_bond", "the bond matrix has a non-zero diagonal entry")
    if not torch.equal(block, block.T):  # J2
        i, j = torch.nonzero(block != block.T, as_tuple=False)[0].tolist()
        return schema_failure(index, count, "asymmetric_bond_matrix",
                              f"bond[{i},{j}]={int(block[i, j])} != bond[{j},{i}]={int(block[j, i])}")

    xyz = coords[real]
    if tuple(xyz.shape) != (count, 3):
        return schema_failure(index, count, "coordinate_shape", f"coordinates have shape {tuple(xyz.shape)}")
    xyz = xyz.to(torch.float64) * config.coordinate_scale  # step 2: scale only (J3)
    if not bool(torch.isfinite(xyz).all()):
        return schema_failure(index, count, "non_finite_coordinates", "coordinates contain NaN or inf")

    upper = torch.triu(block, diagonal=1)
    pairs = torch.nonzero(upper, as_tuple=False).tolist()  # each unordered pair once (J4)
    return ValidatedSample(
        index=index,
        atomic_numbers=tuple(ATOM_NUMBERS[t] for t in types.tolist()),
        formal_charges=tuple(CHARGE_VALUES[c] for c in charge_ids.tolist()),
        bonds=tuple((i, j, int(upper[i, j])) for i, j in pairs),
        coords_angstrom=xyz,
        geometry=geometry_diagnostics(xyz, config),
    )
