"""Phase 4 joint noisy state: coordinates and atom types at one shared time.

A clean batch ``(coords, atom_types, masks, counts)`` is turned into the
model's noisy input by two independent paths that share one time per
molecule:

* coordinates follow the centered Gaussian linear path of
  :mod:`flows.coordinate_flow` (``x_t = (1-t) z + t x``, target ``x - z``);
* atom types follow the Gumbel-Softmax interpolant of
  :mod:`flows.categorical.gumbel_flow` (Eq. 9), one Gumbel vector per real
  atom.

Randomness comes from two named streams.  The *coordinate* stream draws the
time first and then the coordinate noise, in exactly the order of the
coordinate-only objective, so the same seed gives the same ``(t, z)`` with or
without the atom path.  The *gumbel* stream draws only the Gumbel noise, and
only for real atoms, so padded width never shifts it.

The model never sees clean labels: atom features are the Eq. 9 simplex state,
charges are absent (``None``) and bond features are zero placeholders in
:class:`JointCoordinateAtomPath` (Phase 4).

Phase 5 (:class:`JointMolecularPath`) adds formal charges (one ``K=3``
variable per real atom) and bonds (one ``K=5`` variable per *unordered* pair)
on the same Gumbel-Softmax path, with the same config and the same time.
Each field draws from its own stream -- ``gumbel`` (atoms, unchanged from
Phase 4), ``charge_gumbel`` and ``bond_gumbel`` -- so the atom draws at a
given seed are bitwise identical to Phase 4's.  Bond noise is drawn on the
canonical upper triangle only and copied to the lower triangle, so the two
directed slots of a pair are the same variable, never two draws.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

try:
    from .categorical.base import mirror_upper_triangle, upper_pair_mask
    from .categorical.gumbel_flow import GumbelPathConfig, GumbelSoftmaxPath
    from .coordinate_flow import CoordinateFlow, CoordinatePathConfig
    from ..models.molecular_generator import ModelState
except ImportError:  # Support the project's historical top-level import layout.
    from flows.categorical.base import mirror_upper_triangle, upper_pair_mask
    from flows.categorical.gumbel_flow import GumbelPathConfig, GumbelSoftmaxPath
    from flows.coordinate_flow import CoordinateFlow, CoordinatePathConfig
    from models.molecular_generator import ModelState


ATOM_CLASSES = 5  # H, C, N, O, F
CHARGE_CLASSES = 3  # -1, 0, +1 (class order of qm9_preprocessing.CHARGE_VALUES)
BOND_FEATURE_DIM = 5  # NO_BOND, SINGLE, DOUBLE, TRIPLE, AROMATIC
BOND_CLASSES = BOND_FEATURE_DIM


def default_pair_mask(atom_mask: torch.Tensor) -> torch.Tensor:
    """Distinct pairs of real atoms, ``[B,N,N]``, diagonal excluded."""
    nodes = atom_mask.shape[1]
    pair_mask = atom_mask[:, :, None] & atom_mask[:, None, :]
    return pair_mask & ~torch.eye(nodes, dtype=torch.bool, device=atom_mask.device)[None, :, :]


def joint_model_state(
    coords_t: torch.Tensor,
    atom_features_t: torch.Tensor,
    atom_mask: torch.Tensor,
    atom_counts: torch.Tensor,
    pair_mask: torch.Tensor | None = None,
    *,
    bond_feature_dim: int = BOND_FEATURE_DIM,
    charge_features_t: torch.Tensor | None = None,
    bond_features_t: torch.Tensor | None = None,
) -> ModelState:
    """Build the model input from noisy coordinates and categorical states.

    Shared by training and sampling so that both present the model with the
    same fields.  With the charge and bond states omitted this is exactly the
    Phase 4 input: ``charge_features`` is ``None`` and ``bond_features`` is a
    zero placeholder, neither carrying ground-truth information.

    Phase 5 passes ``charge_features_t [B,N,3]`` and ``bond_features_t
    [B,N,N,K]``.  The bond state must be *bitwise* symmetric and exactly zero
    on the diagonal and on pairs outside ``pair_mask``; charges must be zero on
    padding.  Anything else means a mirroring or masking step was skipped, so
    it is rejected here rather than averaged away by the model.
    """
    if coords_t.ndim != 3 or coords_t.shape[-1] != 3:
        raise ValueError("coords_t must have shape [B,N,3]")
    batch, nodes, _ = coords_t.shape
    if atom_features_t.ndim != 3 or atom_features_t.shape[:2] != (batch, nodes):
        raise ValueError("atom_features_t must have shape [B,N,K]")
    if atom_mask.shape != (batch, nodes) or atom_mask.dtype != torch.bool:
        raise ValueError("atom_mask must be bool with shape [B,N]")
    if atom_counts.shape != (batch,):
        raise ValueError("atom_counts must have shape [B]")
    if pair_mask is None:
        pair_mask = default_pair_mask(atom_mask)
    if charge_features_t is not None:
        if charge_features_t.ndim != 3 or charge_features_t.shape[:2] != (batch, nodes):
            raise ValueError("charge_features_t must have shape [B,N,K]")
        if bool(charge_features_t[~atom_mask].any()):
            raise ValueError("charge_features_t must be zero on padded atoms")
    if bond_features_t is None:
        bond_features_t = coords_t.new_zeros((batch, nodes, nodes, bond_feature_dim))
    else:
        if bond_features_t.shape != (batch, nodes, nodes, bond_feature_dim):
            raise ValueError(f"bond_features_t must have shape [B,N,N,{bond_feature_dim}]")
        if not torch.equal(bond_features_t, bond_features_t.transpose(1, 2)):
            raise ValueError("bond_features_t must be bitwise symmetric: mirror the upper triangle")
        if bool(bond_features_t[~pair_mask].any()):
            raise ValueError("bond_features_t must be exactly zero on the diagonal and on invalid pairs")
    return ModelState(
        coords=coords_t,
        atom_features=atom_features_t,
        charge_features=charge_features_t,
        bond_features=bond_features_t,
        atom_mask=atom_mask,
        atom_counts=atom_counts,
        pair_mask=pair_mask,
    )


@dataclass
class NoisyMolecularBatch:
    """One training draw of the joint path.

    ``state`` is the model input; ``time``, ``coord_target`` and the label
    fields are what the objective scores the prediction against.  The charge
    and bond fields are ``None`` for the Phase 4 path.  ``upper_mask`` is the
    canonical ``i < j`` pair mask the bond term must be reduced over, built
    once here so that the objective cannot disagree with the path about it.
    """

    state: ModelState
    time: torch.Tensor          # [B], shared by every modality of a molecule
    coord_target: torch.Tensor  # [B,N,3], x - z, zero on padding
    atom_labels: torch.Tensor   # [B,N] clean classes, the Eq. 11 targets
    charge_labels: torch.Tensor | None = None  # [B,N] clean charge classes
    bond_labels: torch.Tensor | None = None    # [B,N,N] clean bond classes (symmetric)
    upper_mask: torch.Tensor | None = None     # [B,N,N] canonical valid pairs i < j


class JointCoordinateAtomPath:
    """Coordinate linear path plus atom-type Gumbel-Softmax path, shared time."""

    def __init__(
        self,
        coordinate_config: CoordinatePathConfig | None = None,
        gumbel_config: GumbelPathConfig | None = None,
        *,
        atom_classes: int = ATOM_CLASSES,
    ):
        if not isinstance(atom_classes, int) or atom_classes < 2:
            raise ValueError("atom_classes must be an integer of at least 2")
        self.coordinate = CoordinateFlow(coordinate_config)
        self.atoms = GumbelSoftmaxPath(gumbel_config)
        self.atom_classes = atom_classes

    @property
    def coordinate_config(self) -> CoordinatePathConfig:
        return self.coordinate.config

    @property
    def gumbel_config(self) -> GumbelPathConfig:
        return self.atoms.config

    def sample(
        self,
        coords: torch.Tensor,
        atom_types: torch.Tensor,
        atom_mask: torch.Tensor,
        atom_counts: torch.Tensor,
        pair_mask: torch.Tensor | None = None,
        *,
        coordinate_generator: torch.Generator | None = None,
        gumbel_generator: torch.Generator | None = None,
        time: torch.Tensor | None = None,
        bond_feature_dim: int = BOND_FEATURE_DIM,
    ) -> NoisyMolecularBatch:
        """Draw ``t ~ U[0,1]`` per molecule and build both noisy fields at it.

        ``time`` may be passed to evaluate the path at fixed times; the
        coordinate stream then draws only the coordinate noise.
        """
        if coords.ndim != 3 or coords.shape[-1] != 3:
            raise ValueError("coords must have shape [B,N,3]")
        if atom_types.shape != atom_mask.shape:
            raise ValueError("atom_types must have shape [B,N]")
        batch = coords.shape[0]
        if time is None:
            time = torch.rand((batch,), device=coords.device, dtype=coords.dtype, generator=coordinate_generator)
        elif time.shape != (batch,):
            raise ValueError("time must have shape [B]")

        noise = self.coordinate.sample_noise(atom_mask, dtype=coords.dtype, generator=coordinate_generator)
        coords_t = self.coordinate.interpolate(noise, coords, time, atom_mask)
        coord_target = self.coordinate.target_velocity(noise, coords, atom_mask)

        gumbel = self.atoms.sample_gumbel(atom_mask, self.atom_classes, dtype=coords.dtype, generator=gumbel_generator)
        atom_features_t = self.atoms.interpolate_with_noise(atom_types, gumbel, time, atom_mask)

        state = joint_model_state(
            coords_t, atom_features_t, atom_mask, atom_counts, pair_mask, bond_feature_dim=bond_feature_dim
        )
        return NoisyMolecularBatch(state=state, time=time, coord_target=coord_target, atom_labels=atom_types)


class JointMolecularPath:
    """Phase 5: coordinates, atom types, formal charges and bonds at one shared time.

    One :class:`CoordinateFlow` and one :class:`GumbelSoftmaxPath` -- a single
    :class:`GumbelPathConfig` serves all three categorical fields, so no field
    has its own ``tau_max``, ``lambda_decay``, ``beta`` or ``init``.

    Draw order, fixed and documented because reproducibility depends on it:

    1. time, then coordinate noise, from the coordinate stream (exactly the
       Phase 2/4 order);
    2. atom Gumbel noise from ``gumbel_generator`` (exactly Phase 4's draws);
    3. charge Gumbel noise from ``charge_generator``, one ``K=3`` vector per
       real atom;
    4. bond Gumbel noise from ``bond_generator``, one ``K=5`` vector per
       canonical pair ``i < j`` -- the lower triangle, diagonal and padding
       draw nothing -- then the Eq. 9 state is mirrored to ``(j, i)``.
    """

    def __init__(
        self,
        coordinate_config: CoordinatePathConfig | None = None,
        gumbel_config: GumbelPathConfig | None = None,
        *,
        atom_classes: int = ATOM_CLASSES,
        charge_classes: int = CHARGE_CLASSES,
        bond_classes: int = BOND_CLASSES,
    ):
        for name, value in (("atom_classes", atom_classes), ("charge_classes", charge_classes),
                            ("bond_classes", bond_classes)):
            if not isinstance(value, int) or isinstance(value, bool) or value < 2:
                raise ValueError(f"{name} must be an integer of at least 2")
        self.coordinate = CoordinateFlow(coordinate_config)
        self.categorical = GumbelSoftmaxPath(gumbel_config)
        self.atom_classes = atom_classes
        self.charge_classes = charge_classes
        self.bond_classes = bond_classes

    @property
    def coordinate_config(self) -> CoordinatePathConfig:
        return self.coordinate.config

    @property
    def gumbel_config(self) -> GumbelPathConfig:
        return self.categorical.config

    def sample(
        self,
        coords: torch.Tensor,
        atom_types: torch.Tensor,
        charges: torch.Tensor,
        bonds: torch.Tensor,
        atom_mask: torch.Tensor,
        atom_counts: torch.Tensor,
        pair_mask: torch.Tensor | None = None,
        *,
        coordinate_generator: torch.Generator | None = None,
        gumbel_generator: torch.Generator | None = None,
        charge_generator: torch.Generator | None = None,
        bond_generator: torch.Generator | None = None,
        time: torch.Tensor | None = None,
    ) -> NoisyMolecularBatch:
        """Draw ``t ~ U[0,1]`` per molecule and build all four noisy fields at it.

        ``bonds`` is the dense symmetric clean class matrix; its diagonal and
        padded entries are schema placeholders and never enter the path.
        """
        if coords.ndim != 3 or coords.shape[-1] != 3:
            raise ValueError("coords must have shape [B,N,3]")
        batch, nodes, _ = coords.shape
        if atom_types.shape != atom_mask.shape or charges.shape != atom_mask.shape:
            raise ValueError("atom_types and charges must have shape [B,N]")
        if bonds.shape != (batch, nodes, nodes):
            raise ValueError("bonds must have shape [B,N,N]")
        if pair_mask is None:
            pair_mask = default_pair_mask(atom_mask)
        upper = upper_pair_mask(pair_mask)
        if time is None:
            time = torch.rand((batch,), device=coords.device, dtype=coords.dtype, generator=coordinate_generator)
        elif time.shape != (batch,):
            raise ValueError("time must have shape [B]")

        # 1. coordinates (time was drawn first from the same stream)
        noise = self.coordinate.sample_noise(atom_mask, dtype=coords.dtype, generator=coordinate_generator)
        coords_t = self.coordinate.interpolate(noise, coords, time, atom_mask)
        coord_target = self.coordinate.target_velocity(noise, coords, atom_mask)

        path = self.categorical
        # 2. atom types: identical draws to JointCoordinateAtomPath at the same seed
        atom_gumbel = path.sample_gumbel(atom_mask, self.atom_classes, dtype=coords.dtype, generator=gumbel_generator)
        atom_features_t = path.interpolate_with_noise(atom_types, atom_gumbel, time, atom_mask)
        # 3. formal charges, one variable per real atom
        charge_gumbel = path.sample_gumbel(atom_mask, self.charge_classes, dtype=coords.dtype,
                                           generator=charge_generator)
        charge_features_t = path.interpolate_with_noise(charges, charge_gumbel, time, atom_mask)
        # 4. bonds, one variable per unordered pair, drawn on the upper triangle and copied
        bond_gumbel = path.sample_gumbel(upper, self.bond_classes, dtype=coords.dtype, generator=bond_generator)
        bond_upper = path.interpolate_with_noise(bonds, bond_gumbel, time, upper)
        bond_features_t = mirror_upper_triangle(bond_upper, upper)

        state = joint_model_state(
            coords_t, atom_features_t, atom_mask, atom_counts, pair_mask,
            bond_feature_dim=self.bond_classes,
            charge_features_t=charge_features_t,
            bond_features_t=bond_features_t,
        )
        return NoisyMolecularBatch(
            state=state, time=time, coord_target=coord_target, atom_labels=atom_types,
            charge_labels=charges, bond_labels=bonds, upper_mask=upper,
        )


__all__ = [
    "ATOM_CLASSES",
    "BOND_CLASSES",
    "BOND_FEATURE_DIM",
    "CHARGE_CLASSES",
    "JointCoordinateAtomPath",
    "JointMolecularPath",
    "NoisyMolecularBatch",
    "default_pair_mask",
    "joint_model_state",
]
