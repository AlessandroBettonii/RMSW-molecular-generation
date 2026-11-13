"""Public interface for the joint molecular prediction model.

The project keeps the reusable EGNN implementation in :mod:`models.egnn` and
the modality-specific output projections in :mod:`models.heads`.  The EGNN
generator wires those pieces together; this module provides the stable model
entry point used by objectives, samplers, and callers that should not depend
on the architecture's implementation module.

Inputs are noisy/interpolated :class:`ModelState` values (or an equivalent
mapping), and outputs are clean-class logits plus a coordinate velocity.
Clean labels are deliberately not accepted here.  Constructing noisy states,
losses, and sampler updates belongs to their respective objective/sampler
modules.
"""

from __future__ import annotations

from typing import Mapping

import torch

from .egnn import EGNNConfig, ModelPrediction, ModelState, VanillaEgnnGenerator


class MolecularGenerator(VanillaEgnnGenerator):
    """Joint coordinate and categorical predictor behind the common API.

    ``MolecularGenerator`` connects the EGNN backbone to the coordinate,
    atom, charge, and symmetric-bond heads through
    :class:`VanillaEgnnGenerator`.  Its :meth:`forward` and :meth:`predict`
    methods accept a :class:`ModelState` or a mapping with the same fields and
    return :class:`ModelPrediction`.

    The coordinate output is a centered equivariant velocity, not a clean
    coordinate estimate.  Categorical outputs are logits for clean classes.
    The selected objective is responsible for interpreting the velocity and
    training each output.
    """

    def __init__(self, config: EGNNConfig | None = None):
        super().__init__(config=config)

    def predict(
        self,
        state: ModelState | Mapping[str, torch.Tensor | None],
        time: torch.Tensor | None = None,
        *,
        atom_mask: torch.Tensor | None = None,
        pair_mask: torch.Tensor | None = None,
        atom_counts: torch.Tensor | None = None,
    ) -> ModelPrediction:
        """Predict coordinate velocity and clean atom, charge, and bond logits.

        ``time`` has one value in ``[0, 1]`` per molecule.  Masks and counts
        may be supplied explicitly or read from ``state``.  The EGNN validates
        tensor shapes, exact count/mask agreement, pair-mask convention, and
        bond-feature symmetry before running the backbone and heads.
        """
        return super().predict(
            state,
            time,
            atom_mask=atom_mask,
            pair_mask=pair_mask,
            atom_counts=atom_counts,
        )


__all__ = [
    "EGNNConfig",
    "ModelPrediction",
    "ModelState",
    "MolecularGenerator",
]
