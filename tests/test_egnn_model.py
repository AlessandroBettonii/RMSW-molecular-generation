"""Phase 1 checks for the Vanilla EGNN: symmetry, padding, centering, gradients.

Run in float64 so equivariance holds to tight tolerances.  Categorical inputs
are random (with symmetric bonds) so the checks also cover the node/edge
paths that later phases will feed with real simplex states.
"""

from __future__ import annotations

import math
import unittest

import torch

from models.molecular_generator import EGNNConfig, MolecularGenerator, ModelState


def _rotation(generator: torch.Generator) -> torch.Tensor:
    q, r = torch.linalg.qr(torch.randn(3, 3, generator=generator, dtype=torch.float64))
    q = q * torch.sign(torch.diagonal(r))[None, :]
    if torch.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def _state(coords, atom_features, charge_features, bond_features, atom_mask) -> ModelState:
    n = atom_mask.shape[1]
    pair_mask = atom_mask[:, :, None] & atom_mask[:, None, :]
    pair_mask &= ~torch.eye(n, dtype=torch.bool)[None]
    return ModelState(
        coords=coords,
        atom_features=atom_features,
        charge_features=charge_features,
        bond_features=bond_features,
        atom_mask=atom_mask,
        atom_counts=atom_mask.sum(dim=1),
        pair_mask=pair_mask,
    )


class EgnnModelTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.config = EGNNConfig(num_layers=3, hidden_dim=32, time_embedding_dim=16, count_embedding_dim=8)
        self.model = MolecularGenerator(self.config).double().eval()
        self.generator = torch.Generator().manual_seed(1)
        g = self.generator
        self.counts = torch.tensor([5, 7])
        self.n = 7
        self.mask = torch.arange(self.n)[None, :] < self.counts[:, None]
        m = self.mask.unsqueeze(-1).double()
        coords = torch.randn(2, self.n, 3, generator=g, dtype=torch.float64) * m
        self.coords = (coords - coords.sum(1, keepdim=True) / m.sum(1, keepdim=True)) * m
        self.atoms = torch.rand(2, self.n, 5, generator=g, dtype=torch.float64) * m
        self.charges = torch.rand(2, self.n, 3, generator=g, dtype=torch.float64) * m
        bonds = torch.rand(2, self.n, self.n, 5, generator=g, dtype=torch.float64)
        pair = (self.mask[:, :, None] & self.mask[:, None, :] & ~torch.eye(self.n, dtype=torch.bool)[None])
        self.bonds = 0.5 * (bonds + bonds.transpose(1, 2)) * pair.unsqueeze(-1).double()
        self.pair = pair
        self.time = torch.tensor([0.3, 0.8], dtype=torch.float64)

    def _predict(self, coords=None, atoms=None, charges=None, bonds=None, mask=None, time=None):
        state = _state(
            self.coords if coords is None else coords,
            self.atoms if atoms is None else atoms,
            self.charges if charges is None else charges,
            self.bonds if bonds is None else bonds,
            self.mask if mask is None else mask,
        )
        return self.model(state, self.time if time is None else time)

    def assertClose(self, a: torch.Tensor, b: torch.Tensor, atol: float = 1e-9) -> None:
        self.assertTrue(torch.allclose(a, b, atol=atol), f"max abs diff {(a - b).abs().max().item():.3e}")

    def test_rotation_equivariance_and_invariance(self) -> None:
        rotation = _rotation(self.generator)
        base = self._predict()
        rotated = self._predict(coords=self.coords @ rotation.T)
        self.assertClose(rotated.coord_velocity, base.coord_velocity @ rotation.T)
        self.assertClose(rotated.atom_logits, base.atom_logits)
        self.assertClose(rotated.charge_logits, base.charge_logits)
        self.assertClose(rotated.bond_logits, base.bond_logits)

    def test_reflection_equivariance(self) -> None:
        # E(3) EGNN: reflections act like rotations (no chirality awareness).
        reflection = torch.diag(torch.tensor([-1.0, 1.0, 1.0], dtype=torch.float64))
        base = self._predict()
        reflected = self._predict(coords=self.coords @ reflection.T)
        self.assertClose(reflected.coord_velocity, base.coord_velocity @ reflection.T)
        self.assertClose(reflected.atom_logits, base.atom_logits)

    def test_translation_invariance(self) -> None:
        shift = torch.tensor([1.5, -2.0, 0.7], dtype=torch.float64)
        shifted = self._predict(coords=(self.coords + shift) * self.mask.unsqueeze(-1).double())
        base = self._predict()
        self.assertClose(shifted.coord_velocity, base.coord_velocity)
        self.assertClose(shifted.atom_logits, base.atom_logits)
        self.assertClose(shifted.bond_logits, base.bond_logits)

    def test_permutation_equivariance(self) -> None:
        # Permute the real atoms of the fully populated second molecule.
        perm = torch.tensor([3, 0, 6, 1, 5, 2, 4])
        index = 1
        base = self._predict()

        def take(x: torch.Tensor) -> torch.Tensor:
            return x[index:index + 1]

        coords = take(self.coords)[:, perm]
        atoms = take(self.atoms)[:, perm]
        charges = take(self.charges)[:, perm]
        bonds = take(self.bonds)[:, perm][:, :, perm]
        state = _state(coords, atoms, charges, bonds, take(self.mask))
        permuted = self.model(state, self.time[index:index + 1])
        self.assertClose(permuted.coord_velocity, take(base.coord_velocity)[:, perm])
        self.assertClose(permuted.atom_logits, take(base.atom_logits)[:, perm])
        self.assertClose(permuted.charge_logits, take(base.charge_logits)[:, perm])
        self.assertClose(permuted.bond_logits, take(base.bond_logits)[:, perm][:, :, perm])

    def test_padding_does_not_change_real_atom_outputs(self) -> None:
        base = self._predict()
        extra = 4
        n = self.n + extra

        def pad_nodes(x: torch.Tensor, fill: float) -> torch.Tensor:
            pad = torch.full((x.shape[0], extra, *x.shape[2:]), fill, dtype=x.dtype)
            return torch.cat((x, pad), dim=1)

        mask = torch.cat((self.mask, torch.zeros(2, extra, dtype=torch.bool)), dim=1)
        # Garbage in padded slots must be ignored; the model zeroes them itself.
        coords = pad_nodes(self.coords, 7.0)
        bonds = torch.zeros(2, n, n, 5, dtype=torch.float64)
        bonds[:, : self.n, : self.n] = self.bonds
        padded = self._predict(coords=coords, atoms=pad_nodes(self.atoms, 3.0),
                               charges=pad_nodes(self.charges, -2.0), bonds=bonds, mask=mask)
        m = self.mask
        self.assertClose(padded.coord_velocity[:, : self.n][m], base.coord_velocity[m])
        self.assertClose(padded.atom_logits[:, : self.n][m], base.atom_logits[m])
        self.assertClose(padded.bond_logits[:, : self.n, : self.n][self.pair], base.bond_logits[self.pair])
        self.assertFalse(bool(padded.coord_velocity[~mask].any()))

    def test_velocity_is_centered_and_zero_on_padding(self) -> None:
        prediction = self._predict()
        velocity = prediction.coord_velocity
        self.assertFalse(bool(velocity[~self.mask].any()))
        mean = velocity.sum(dim=1) / self.counts[:, None].double()
        self.assertClose(mean, torch.zeros_like(mean), atol=1e-12)
        self.assertTrue(torch.equal(prediction.bond_logits, prediction.bond_logits.transpose(1, 2)))
        self.assertFalse(bool(prediction.bond_logits[~self.pair].any()))

    def test_time_and_count_conditioning_change_output(self) -> None:
        base = self._predict()
        later = self._predict(time=self.time + 0.1)
        self.assertGreater((later.coord_velocity - base.coord_velocity).abs().max().item(), 1e-6)
        state = _state(self.coords, self.atoms, self.charges, self.bonds, self.mask)
        state.atom_counts = state.atom_counts + 1
        with self.assertRaises(ValueError):
            self.model(state, self.time)

    def test_gradients_reach_every_parameter(self) -> None:
        self.model.train()
        prediction = self._predict()
        loss = sum(
            out.square().mean()
            for out in (prediction.coord_velocity, prediction.atom_logits,
                        prediction.charge_logits, prediction.bond_logits)
        )
        loss.backward()
        for name, parameter in self.model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(bool(torch.isfinite(parameter.grad).all()), name)
        coordinate_grads = [p.grad.abs().sum().item() for n, p in self.model.named_parameters()
                            if n.startswith("dynamics") and "coordinate_update" in n]
        self.assertTrue(coordinate_grads and all(math.isfinite(g) and g > 0 for g in coordinate_grads))


if __name__ == "__main__":
    unittest.main()
