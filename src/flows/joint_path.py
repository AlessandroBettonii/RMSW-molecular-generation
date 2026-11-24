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
charges are absent (``None``) and bond features are zero placeholders until
Phase 5 adds those paths.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

try:
    from .categorical.gumbel_flow import GumbelPathConfig, GumbelSoftmaxPath
    from .coordinate_flow import CoordinateFlow, CoordinatePathConfig
    from ..models.molecular_generator import ModelState
except ImportError:  # Support the project's historical top-level import layout.
    from flows.categorical.gumbel_flow import GumbelPathConfig, GumbelSoftmaxPath
    from flows.coordinate_flow import CoordinateFlow, CoordinatePathConfig
    from models.molecular_generator import ModelState


ATOM_CLASSES = 5  # H, C, N, O, F
BOND_FEATURE_DIM = 5  # NO_BOND, SINGLE, DOUBLE, TRIPLE, AROMATIC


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
) -> ModelState:
    """Build the Phase 4 model input from noisy coordinates and atom states.

    Shared by training and sampling so that both present the model with the
    same fields.  ``charge_features`` is ``None`` and ``bond_features`` is a
    zero placeholder; neither carries ground-truth information.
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
    return ModelState(
        coords=coords_t,
        atom_features=atom_features_t,
        charge_features=None,
        bond_features=coords_t.new_zeros((batch, nodes, nodes, bond_feature_dim)),
        atom_mask=atom_mask,
        atom_counts=atom_counts,
        pair_mask=pair_mask,
    )


@dataclass
class NoisyMolecularBatch:
    """One training draw of the joint path.

    ``state`` is the model input; ``time``, ``coord_target`` and
    ``atom_labels`` are what the objective scores the prediction against.
    """

    state: ModelState
    time: torch.Tensor          # [B], shared by every modality of a molecule
    coord_target: torch.Tensor  # [B,N,3], x - z, zero on padding
    atom_labels: torch.Tensor   # [B,N] clean classes, the Eq. 11 targets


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


__all__ = [
    "ATOM_CLASSES",
    "BOND_FEATURE_DIM",
    "JointCoordinateAtomPath",
    "NoisyMolecularBatch",
    "default_pair_mask",
    "joint_model_state",
]
