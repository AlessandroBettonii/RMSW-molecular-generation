"""Phase 3 checks for Gumbel-Softmax flow matching (Tang et al., 2025).

These follow the "Phase 3 verification" table of
``md/EGNN_AND_GUMBEL_IMPLEMENTATION.md``: they test the implementation
against the paper's own formulas.  The synthetic-distribution recovery runs
live in ``scripts/verify_gumbel_phase3.py`` because they train denoisers.
"""

from __future__ import annotations

import math
import unittest

import torch
from torch.nn import functional as F

from flows.categorical.base import (
    mirror_upper_triangle,
    project_to_simplex,
    sample_gumbel,
    upper_pair_mask,
)
from flows.categorical.gumbel_flow import (
    GumbelPathConfig,
    GumbelSoftmaxPath,
    target_win_probability,
)
from training.losses import categorical_cross_entropy


def _random_simplex(shape, generator, dtype=torch.float64):
    return torch.softmax(torch.randn(shape, generator=generator, dtype=dtype) * 2, dim=-1)


def _one_hot_oracle(target: int):
    def denoiser(x, time):
        logits = torch.full_like(x, float("-inf"))
        logits[..., target] = 0.0
        return logits
    return denoiser


class GumbelConfigTests(unittest.TestCase):
    def test_defaults_are_appendix_g2_and_serialize(self) -> None:
        config = GumbelPathConfig()
        self.assertEqual(
            config.to_dict(),
            {
                "tau_max": 10.0, "lambda_decay": 3.0, "beta": 2.0, "gumbel_eps": 1e-10,
                "steps": 100, "decoder": "argmax", "simplex_proj": True,
                "simplex_proj_tolerance": 1e-6, "init": "gumbel",
            },
        )
        self.assertEqual(GumbelPathConfig(**config.to_dict()), config)
        self.assertAlmostEqual(config.tau_min, 10 * math.exp(-3), places=12)

    def test_init_default_is_the_gumbel_start_and_both_are_available(self) -> None:
        # The project default is the stochastic start; the paper's 1/K stays
        # available as the declared baseline.
        self.assertEqual(GumbelPathConfig().init, "gumbel")
        self.assertTrue(GumbelPathConfig().stochastic_start)
        self.assertFalse(GumbelPathConfig(init="uniform").stochastic_start)
        self.assertEqual(GumbelPathConfig(init="uniform").to_dict()["init"], "uniform")

    def test_rejects_invalid_values(self) -> None:
        for kwargs in ({"tau_max": 0.0}, {"lambda_decay": -1.0}, {"beta": 0.5}, {"gumbel_eps": 0.0},
                       {"steps": 0}, {"decoder": "sample"}, {"simplex_proj_tolerance": 0.0},
                       {"init": "dirichlet"}, {"init": "1/K"}):
            with self.assertRaises(ValueError):
                GumbelPathConfig(**kwargs)


class InterpolantTests(unittest.TestCase):
    def setUp(self) -> None:
        self.path = GumbelSoftmaxPath()

    def test_boundary_is_near_uniform_on_average(self) -> None:
        # Reference (plan): per-draw mean 0.022 (K=5), 0.029 (K=3) over 20k draws.
        generator = torch.Generator().manual_seed(0)
        for num_classes, expected_mean in ((5, 0.022), (3, 0.029)):
            mask = torch.ones(20000, 1, dtype=torch.bool)
            labels = torch.randint(0, num_classes, (20000, 1), generator=generator)
            x0 = self.path.sample_path(labels, 0.0, mask, num_classes, dtype=torch.float64, generator=generator)
            deviation = (x0 - 1.0 / num_classes).abs().amax(dim=-1)
            self.assertAlmostEqual(float(deviation.mean()), expected_mean, delta=0.002)

    def test_states_finite_on_simplex_at_both_endpoints_in_float32(self) -> None:
        generator = torch.Generator().manual_seed(1)
        mask = torch.ones(4096, 3, dtype=torch.bool)
        labels = torch.randint(0, 5, (4096, 3), generator=generator)
        for time in (0.0, 1.0):
            state = self.path.sample_path(labels, time, mask, 5, generator=generator)
            self.assertEqual(state.dtype, torch.float32)
            self.assertTrue(bool(torch.isfinite(state).all()))
            self.assertTrue(bool((state >= 0).all()))
            self.assertTrue(torch.allclose(state.sum(-1), torch.ones(4096, 3), atol=1e-6))

    def test_interpolant_matches_eq9(self) -> None:
        generator = torch.Generator().manual_seed(2)
        mask = torch.ones(8, 4, dtype=torch.bool)
        labels = torch.randint(0, 5, (8, 4), generator=generator)
        gumbel = self.path.sample_gumbel(mask, 5, dtype=torch.float64, generator=generator)
        time = torch.rand(8, generator=generator, dtype=torch.float64)
        tau = 10.0 * torch.exp(-3.0 * time)[:, None, None]
        expected = torch.softmax((F.one_hot(labels, 5).double() + gumbel / 2.0) / tau, dim=-1)
        actual = self.path.interpolate_with_noise(labels, gumbel, time, mask)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-14))

    def test_target_win_rate_is_constant_in_time(self) -> None:
        generator = torch.Generator().manual_seed(3)
        count = 100_000
        for num_classes in (5, 3):
            expected = target_win_probability(num_classes, 2.0)
            tolerance = 4 * math.sqrt(expected * (1 - expected) / count)
            mask = torch.ones(count, 1, dtype=torch.bool)
            for time in (0.0, 0.5, 1.0):
                labels = torch.randint(0, num_classes, (count, 1), generator=generator)
                state = self.path.sample_path(labels, time, mask, num_classes, generator=generator)
                rate = float((state.argmax(-1) == labels).double().mean())
                self.assertAlmostEqual(rate, expected, delta=tolerance)
        self.assertAlmostEqual(target_win_probability(5, 2.0), 0.6488, places=4)
        self.assertAlmostEqual(target_win_probability(3, 2.0), 0.7870, places=4)


class VelocityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.path = GumbelSoftmaxPath()
        self.generator = torch.Generator().manual_seed(4)

    def test_vectorized_marginal_equals_eq12_class_sum(self) -> None:
        g = self.generator
        x = _random_simplex((64, 7, 5), g)
        probabilities = _random_simplex((64, 7, 5), g)
        mask = torch.ones(64, 7, dtype=torch.bool)
        time = torch.rand(64, generator=g, dtype=torch.float64)
        class_sum = torch.zeros_like(x)
        for k in range(5):
            labels = torch.full((64, 7), k, dtype=torch.long)
            class_sum += probabilities[..., k:k + 1] * self.path.conditional_velocity(x, labels, time, mask)
        vectorized = self.path.marginal_velocity(x, probabilities, time, mask)
        self.assertLess(float((vectorized - class_sum).abs().max()), 1e-12)

    def test_tangency(self) -> None:
        g = self.generator
        mask = torch.ones(256, 9, dtype=torch.bool)
        time = torch.rand(256, generator=g, dtype=torch.float64)
        for dtype, tolerance in ((torch.float64, 1e-12), (torch.float32, 1e-6)):
            x = _random_simplex((256, 9, 5), g, dtype)
            probabilities = _random_simplex((256, 9, 5), g, dtype)
            velocity = self.path.marginal_velocity(x, probabilities, time.to(dtype), mask)
            self.assertLess(float(velocity.sum(-1).abs().max()), tolerance)

    def test_eq13_is_derivative_of_noise_free_path(self) -> None:
        mask = torch.ones(1, 1, dtype=torch.bool)
        labels = torch.tensor([[2]])
        zero_noise = torch.zeros(1, 1, 5, dtype=torch.float64)
        step = 1e-5
        for time in (0.0 + step, 0.3, 0.6, 1.0 - step):
            ahead = self.path.interpolate_with_noise(labels, zero_noise, time + step, mask)
            behind = self.path.interpolate_with_noise(labels, zero_noise, time - step, mask)
            finite_difference = (ahead - behind) / (2 * step)
            x_t = self.path.interpolate_with_noise(labels, zero_noise, time, mask)
            eq13 = self.path.conditional_velocity(x_t, labels, time, mask)
            self.assertLess(float((eq13 - finite_difference).abs().max()), 1e-6)

    def test_eq10_is_derivative_of_eq9_at_fixed_noise_and_differs_from_eq13(self) -> None:
        g = self.generator
        mask = torch.ones(512, 1, dtype=torch.bool)
        labels = torch.randint(0, 5, (512, 1), generator=g)
        gumbel = self.path.sample_gumbel(mask, 5, dtype=torch.float64, generator=g)
        step = 1e-5
        time = 0.6
        ahead = self.path.interpolate_with_noise(labels, gumbel, time + step, mask)
        behind = self.path.interpolate_with_noise(labels, gumbel, time - step, mask)
        finite_difference = (ahead - behind) / (2 * step)
        eq10 = self.path.path_velocity(labels, gumbel, time, mask)
        self.assertLess(float((eq10 - finite_difference).abs().max()), 1e-6)
        # Property 3: the inference field is not the derivative of the training path.
        x_t = self.path.interpolate_with_noise(labels, gumbel, time, mask)
        eq13 = self.path.conditional_velocity(x_t, labels, time, mask)
        self.assertGreater(float((eq13 - eq10).abs().amax(-1).mean()), 0.05)


class SamplerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.path = GumbelSoftmaxPath()                                    # default: gumbel start
        self.paper = GumbelSoftmaxPath(GumbelPathConfig(init="uniform"))   # Algorithm 2 as printed

    def test_oracle_endpoint_matches_reference(self) -> None:
        # Reference endpoints are defined from the paper's 1/K start.
        for num_classes, top, rest in ((5, 0.6205, 0.0949), (3, 0.7675, 0.1163)):
            mask = torch.ones(1, 1, dtype=torch.bool)
            samples = self.paper.sample(_one_hot_oracle(1), mask, num_classes)
            self.assertEqual(samples.init, "uniform")
            expected = torch.full((num_classes,), rest)
            expected[1] = top
            self.assertTrue(torch.allclose(samples.state[0, 0], expected, atol=1e-3))
            self.assertEqual(int(samples.classes[0, 0]), 1)
            self.assertAlmostEqual(float(samples.margin[0, 0]), top - rest, delta=2e-3)
            self.assertEqual(samples.projection_activations, 0)
            self.assertLess(samples.max_sum_error, 1e-6)
            self.assertEqual(samples.min_entry, 0.0)

    def test_time_grid_is_left_endpoint_from_zero(self) -> None:
        times = []

        def denoiser(x, time):
            times.append(float(time[0]))
            return torch.zeros_like(x)

        self.path.sample(denoiser, torch.ones(2, 3, dtype=torch.bool), 5, steps=4)
        self.assertEqual(times, [0.0, 0.25, 0.5, 0.75])

    def test_simplex_invariants_and_masks_along_trajectory(self) -> None:
        mask = torch.tensor([[True, True, True, False], [True, False, False, False]])
        weights = torch.randn(5, 5, generator=torch.Generator().manual_seed(5))
        seen = []

        def denoiser(x, time):
            # Context-dependent, deliberately peaked predictions.
            seen.append(x.clone())
            return 4.0 * x @ weights + time[:, None, None]

        samples = self.path.sample(denoiser, mask, 5, steps=50)
        for state in seen + [samples.state]:
            self.assertFalse(bool(state[~mask].any()))
            self.assertTrue(bool((state[mask] >= 0).all()))
            self.assertTrue(torch.allclose(state[mask].sum(-1), torch.ones(int(mask.sum())), atol=1e-6))
        self.assertTrue(torch.equal(samples.classes[~mask], torch.zeros(int((~mask).sum()), dtype=torch.long)))
        self.assertFalse(bool(samples.margin[~mask].any()))
        self.assertLess(samples.max_tangency_error, 1e-6)

    def test_projection_is_counted_when_it_fires(self) -> None:
        # A huge step forces x + dt*u outside the simplex, from the 1/K start
        # so the pre-projection overshoot is the documented one.
        path = GumbelSoftmaxPath(GumbelPathConfig(tau_max=0.05, lambda_decay=3.0, init="uniform"))
        mask = torch.ones(1, 1, dtype=torch.bool)
        samples = path.sample(_one_hot_oracle(0), mask, 5, steps=2)
        self.assertGreater(samples.projection_activations, 0)
        self.assertTrue(bool((samples.state >= 0).all()))
        self.assertAlmostEqual(float(samples.state.sum()), 1.0, places=6)

    def test_integration_is_deterministic_from_the_uniform_start(self) -> None:
        mask = torch.ones(3, 4, dtype=torch.bool)
        weights = torch.randn(5, 5, generator=torch.Generator().manual_seed(6))
        denoiser = lambda x, time: 3.0 * x @ weights  # noqa: E731
        first = self.paper.sample(denoiser, mask, 5, steps=20)
        second = self.paper.sample(denoiser, mask, 5, steps=20)
        self.assertTrue(torch.equal(first.state, second.state))
        # The 1/K start gives every variable of every sample one trajectory.
        self.assertEqual(len({tuple(row) for row in first.classes.tolist()}), 1)
        self.assertEqual(len(set(first.classes.flatten().tolist())), 1)

    def test_gumbel_start_is_reproducible_from_a_seed(self) -> None:
        mask = torch.ones(3, 4, dtype=torch.bool)
        weights = torch.randn(5, 5, generator=torch.Generator().manual_seed(6))
        denoiser = lambda x, time: 3.0 * x @ weights  # noqa: E731
        runs = [
            self.path.sample(denoiser, mask, 5, steps=20, generator=torch.Generator().manual_seed(11))
            for _ in range(2)
        ]
        self.assertTrue(torch.equal(runs[0].state, runs[1].state))
        self.assertEqual(runs[0].init, "gumbel")
        other = self.path.sample(denoiser, mask, 5, steps=20, generator=torch.Generator().manual_seed(12))
        self.assertFalse(torch.equal(runs[0].state, other.state))

    def test_gumbel_start_breaks_the_collapse_for_an_input_sensitive_denoiser(self) -> None:
        # A denoiser that reads its input's own ranking, as the exact posterior
        # does (x_t is invertible in e_k + g/beta at known t).  The stochastic
        # start then reaches every class; the 1/K start cannot.
        mask = torch.ones(4096, 1, dtype=torch.bool)
        denoiser = lambda x, time: 20.0 * x  # noqa: E731
        samples = self.path.sample(denoiser, mask, 5, steps=20, generator=torch.Generator().manual_seed(13))
        self.assertEqual(len(set(samples.classes.flatten().tolist())), 5)
        self.assertEqual(len(set(self.paper.sample(denoiser, mask, 5, steps=20).classes.flatten().tolist())), 1)

    def test_a_near_constant_denoiser_collapses_from_either_start(self) -> None:
        # Necessary but not sufficient: the marginal field is a replicator
        # equation, so a prediction that barely depends on x_t drives every
        # start to argmax p regardless of where it began.  This is the failure
        # mode that would still make joint samples degenerate in Phase 4.
        mask = torch.ones(2048, 1, dtype=torch.bool)
        bias = torch.tensor([0.0, 5.0, 0.0, 0.0, 0.0])
        denoiser = lambda x, time: bias.expand_as(x) + 1e-3 * x  # noqa: E731
        for path in (self.path, self.paper):
            samples = path.sample(denoiser, mask, 5, steps=50, generator=torch.Generator().manual_seed(14))
            self.assertEqual(set(samples.classes.flatten().tolist()), {1})


class StartStateTests(unittest.TestCase):
    """Both retained sampler initializations (GumbelPathConfig.init)."""

    def test_uniform_start_is_exactly_one_over_k(self) -> None:
        path = GumbelSoftmaxPath(GumbelPathConfig(init="uniform"))
        mask = torch.tensor([[True, True, False]])
        state = path.initial_state(mask, 5)
        self.assertTrue(torch.equal(state[mask], torch.full((2, 5), 0.2)))
        self.assertFalse(bool(state[~mask].any()))

    def test_gumbel_start_matches_its_closed_form(self) -> None:
        config = GumbelPathConfig()
        path = GumbelSoftmaxPath(config)
        mask = torch.ones(64, 2, dtype=torch.bool)
        state = path.initial_state(mask, 5, generator=torch.Generator().manual_seed(3))
        gumbel = sample_gumbel(mask, 5, eps=config.gumbel_eps, generator=torch.Generator().manual_seed(3))
        expected = torch.softmax(gumbel / (config.beta * config.tau_max), dim=-1)
        self.assertTrue(torch.allclose(state, expected, atol=1e-7))

    def test_gumbel_start_is_on_the_simplex_and_near_uniform(self) -> None:
        path = GumbelSoftmaxPath()
        mask = torch.ones(20_000, 1, dtype=torch.bool)
        state = path.initial_state(mask, 5, generator=torch.Generator().manual_seed(4))
        self.assertTrue(bool((state >= 0).all()))
        self.assertTrue(torch.allclose(state.sum(-1), torch.ones(20_000, 1), atol=1e-6))
        deviation = (state - 0.2).abs().amax(-1)
        # Near-uniform on average at tau_max = 10, but not uniform per draw:
        # the same statistic the Phase 3 interpolant-boundary row records.
        self.assertLess(float(deviation.mean()), 0.05)
        self.assertGreater(float(deviation.max()), 0.05)
        # Every class is reachable, which 1/K alone cannot be.
        self.assertEqual(len(set(state.argmax(-1).flatten().tolist())), 5)

    def test_gumbel_start_draws_no_noise_on_padding(self) -> None:
        path = GumbelSoftmaxPath()
        mask = torch.tensor([[True, True, False, False]])
        padded = path.initial_state(mask, 5, generator=torch.Generator().manual_seed(8))
        narrow = path.initial_state(mask[:, :2], 5, generator=torch.Generator().manual_seed(8))
        self.assertFalse(bool(padded[~mask].any()))
        # Padded width must not shift the random stream.
        self.assertTrue(torch.equal(padded[:, :2], narrow))

    def test_bond_start_can_be_mirrored_symmetrically(self) -> None:
        path = GumbelSoftmaxPath()
        pair_mask = torch.ones(2, 4, 4, dtype=torch.bool)
        pair_mask[:, range(4), range(4)] = False
        upper = upper_pair_mask(pair_mask)
        state = mirror_upper_triangle(
            path.initial_state(upper, 5, generator=torch.Generator().manual_seed(9)), upper
        )
        self.assertTrue(torch.equal(state, state.transpose(1, 2)))
        self.assertFalse(bool(state[:, range(4), range(4)].any()))


class SimplexProjectionTests(unittest.TestCase):
    def test_known_projections(self) -> None:
        x = torch.tensor([[0.5, 0.5, 0.5], [2.0, 0.0, 0.0], [0.6, 0.6, -0.5], [0.2, 0.3, 0.5]],
                         dtype=torch.float64)
        expected = torch.tensor([[1 / 3, 1 / 3, 1 / 3], [1.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.2, 0.3, 0.5]],
                                dtype=torch.float64)
        self.assertTrue(torch.allclose(project_to_simplex(x), expected, atol=1e-15))

    def test_projection_satisfies_kkt_conditions(self) -> None:
        x = torch.randn(1000, 5, generator=torch.Generator().manual_seed(7), dtype=torch.float64)
        w = project_to_simplex(x)
        self.assertTrue(bool((w >= 0).all()))
        self.assertTrue(torch.allclose(w.sum(-1), torch.ones(1000, dtype=torch.float64), atol=1e-12))
        # Optimality: w = max(x - theta, 0) for one theta per row.
        support = w > 0
        theta = ((x - w) * support).sum(-1) / support.sum(-1)
        self.assertTrue(torch.allclose(w, (x - theta[:, None]).clamp_min(0), atol=1e-12))


class MaskSymmetrySeedTests(unittest.TestCase):
    def setUp(self) -> None:
        self.path = GumbelSoftmaxPath()
        counts = torch.tensor([4, 2, 1])
        self.n = 5
        self.atom_mask = torch.arange(self.n)[None, :] < counts[:, None]
        pair = self.atom_mask[:, :, None] & self.atom_mask[:, None, :]
        self.pair_mask = pair & ~torch.eye(self.n, dtype=torch.bool)[None]
        self.upper = upper_pair_mask(self.pair_mask)

    def test_padding_draws_no_noise_and_stays_zero(self) -> None:
        labels = torch.randint(0, 5, self.atom_mask.shape, generator=torch.Generator().manual_seed(8))
        labels[~self.atom_mask] = -1  # padding placeholders are never read
        state = self.path.sample_path(labels, torch.tensor([0.1, 0.5, 0.9]), self.atom_mask, 5,
                                      generator=torch.Generator().manual_seed(9))
        self.assertFalse(bool(state[~self.atom_mask].any()))
        # The same real atoms with wider padding see the same noise.
        wide_mask = torch.cat((self.atom_mask, torch.zeros(3, 4, dtype=torch.bool)), dim=1)
        wide_labels = torch.cat((labels, torch.zeros(3, 4, dtype=torch.long)), dim=1)
        wide = self.path.sample_path(wide_labels, torch.tensor([0.1, 0.5, 0.9]), wide_mask, 5,
                                     generator=torch.Generator().manual_seed(9))
        self.assertTrue(torch.equal(wide[:, :self.n], state))

    def test_gumbel_draws_once_per_unordered_pair(self) -> None:
        generator = torch.Generator().manual_seed(10)
        sample_gumbel(self.upper, 5, eps=1e-10, generator=generator)
        reference = torch.Generator().manual_seed(10)
        torch.rand((int(self.upper.sum()), 5), generator=reference)
        self.assertTrue(torch.equal(generator.get_state(), reference.get_state()))
        self.assertEqual(int(self.upper.sum()), 6 + 1 + 0)

    def test_bond_path_and_step_are_exactly_symmetric(self) -> None:
        generator = torch.Generator().manual_seed(11)
        raw = torch.randint(0, 5, (3, self.n, self.n), generator=generator)
        labels = torch.triu(raw, diagonal=1)
        labels = labels + labels.transpose(1, 2)
        time = torch.tensor([0.0, 0.4, 1.0])
        upper_state = self.path.sample_path(labels, time, self.upper, 5, generator=generator)
        state = mirror_upper_triangle(upper_state, self.upper)
        self.assertTrue(torch.equal(state, state.transpose(1, 2)))
        self.assertFalse(bool(state[~self.pair_mask].any()))
        self.assertTrue(torch.allclose(state[self.pair_mask].sum(-1), torch.ones(int(self.pair_mask.sum()))))

        logits = torch.randn(3, self.n, self.n, 5, generator=generator)
        probabilities = torch.softmax(0.5 * (logits + logits.transpose(1, 2)), dim=-1)
        step = self.path.euler_step(state, probabilities, time.clamp_max(0.99), 0.01, self.upper)
        next_state = mirror_upper_triangle(step.state, self.upper)
        velocity = mirror_upper_triangle(step.velocity, self.upper)
        self.assertTrue(torch.equal(next_state, next_state.transpose(1, 2)))
        self.assertTrue(torch.equal(velocity, velocity.transpose(1, 2)))
        self.assertFalse(bool(next_state[~self.pair_mask].any()))
        self.assertFalse(bool(velocity[~self.pair_mask].any()))

    def test_mirror_rejects_non_canonical_mask(self) -> None:
        with self.assertRaises(ValueError):
            mirror_upper_triangle(torch.zeros(3, self.n, self.n, 5), self.pair_mask)

    def test_seeded_path_reproducibility(self) -> None:
        labels = torch.randint(0, 5, self.atom_mask.shape, generator=torch.Generator().manual_seed(12))
        sample = lambda seed: self.path.sample_path(  # noqa: E731
            labels, 0.5, self.atom_mask, 5, generator=torch.Generator().manual_seed(seed))
        self.assertTrue(torch.equal(sample(1), sample(1)))
        self.assertFalse(torch.equal(sample(1), sample(2)))


class ExactPosteriorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.path = GumbelSoftmaxPath()

    def test_two_class_likelihood_matches_logistic_closed_form(self) -> None:
        # K=2: y_1 - y_2 = (delta_1k - delta_2k) + Logistic(0, 1/beta).
        generator = torch.Generator().manual_seed(13)
        mask = torch.ones(200, 1, dtype=torch.bool)
        labels = torch.randint(0, 2, (200, 1), generator=generator)
        time = torch.rand(200, generator=generator, dtype=torch.float64)
        x_t = self.path.sample_path(labels, time, mask, 2, dtype=torch.float64, generator=generator)
        log_likelihood = self.path.class_log_likelihood(x_t, time, mask)
        tau = 10.0 * torch.exp(-3.0 * time)[:, None]
        difference = tau * (torch.log(x_t[..., 0]) - torch.log(x_t[..., 1]))
        beta = 2.0

        def logistic_log_density(z):
            return math.log(beta) - beta * z - 2 * F.softplus(-beta * z)

        expected = logistic_log_density(difference - 1) - logistic_log_density(difference + 1)
        actual = log_likelihood[..., 0] - log_likelihood[..., 1]
        self.assertTrue(torch.allclose(actual, expected, atol=1e-9))

    def test_posterior_is_independent_of_time(self) -> None:
        generator = torch.Generator().manual_seed(14)
        mask = torch.ones(100, 1, dtype=torch.bool)
        labels = torch.randint(0, 5, (100, 1), generator=generator)
        gumbel = self.path.sample_gumbel(mask, 5, dtype=torch.float64, generator=generator)
        posteriors = []
        for time in (0.0, 0.37, 1.0):
            x_t = self.path.interpolate_with_noise(labels, gumbel, time, mask)
            posteriors.append(torch.softmax(self.path.class_log_likelihood(x_t, time, mask), dim=-1))
        self.assertTrue(torch.allclose(posteriors[0], posteriors[1], atol=1e-9))
        self.assertTrue(torch.allclose(posteriors[0], posteriors[2], atol=1e-9))


def _simplex_projection_by_bisection(vector: list[float]) -> list[float]:
    """Independent SIMPLEXPROJ: find theta with sum(max(v - theta, 0)) = 1."""
    low, high = min(vector) - 1.0, max(vector)
    for _ in range(200):
        middle = 0.5 * (low + high)
        if sum(max(v - middle, 0.0) for v in vector) > 1.0:
            low = middle
        else:
            high = middle
    theta = 0.5 * (low + high)
    return [max(v - theta, 0.0) for v in vector]


class PaperAlgorithmTranscriptionTests(unittest.TestCase):
    """Literal, loop-based transcriptions of the paper's Algorithms 1 and 2 (p. 32).

    Each line of the pseudocode is written out with scalar loops and the
    explicit ``exp / sum exp`` and ``sum_k`` forms, then compared with the
    vectorized implementation on identical inputs and random numbers.
    """

    def test_algorithm1_interpolant_denoising_loss_and_velocity_target(self) -> None:
        config = GumbelPathConfig()
        path = GumbelSoftmaxPath(config)
        V, tokens = 5, 64
        tau_max, lam, beta, eps = config.tau_max, config.lambda_decay, config.beta, config.gumbel_eps
        generator = torch.Generator().manual_seed(21)
        labels = torch.randint(0, V, (tokens, 1), generator=generator)
        t = torch.rand(tokens, generator=generator, dtype=torch.float64)          # t ~ Uniform(0,1)
        noise_state = generator.get_state()

        U = torch.rand((tokens, V), generator=generator, dtype=torch.float64)      # U ~ Uniform(0,1)^V
        literal = torch.empty(tokens, V, dtype=torch.float64)
        for n in range(tokens):
            tau = tau_max * math.exp(-lam * float(t[n]))                           # tau(t)
            g = [-math.log(-math.log(float(U[n, i]) + eps) + eps) for i in range(V)]
            k = int(labels[n, 0])
            numerators = [math.exp(((1.0 if i == k else 0.0) + g[i] / beta) / tau) for i in range(V)]
            denominator = sum(numerators)
            for i in range(V):
                literal[n, i] = numerators[i] / denominator                        # x_{t,i}

        generator.set_state(noise_state)  # same uniforms for the implementation
        mask = torch.ones(tokens, 1, dtype=torch.bool)
        x_t = path.sample_path(labels, t, mask, V, dtype=torch.float64, generator=generator)
        self.assertLess(float((x_t[:, 0] - literal).abs().max()), 1e-12)

        # if denoise: L = E[-log x_theta^(k)(x_t, t)]
        logits = torch.randn(tokens, 1, V, generator=generator, dtype=torch.float64)
        x_theta = torch.softmax(logits, dim=-1)
        literal_loss = sum(-math.log(float(x_theta[n, 0, int(labels[n, 0])])) for n in range(tokens)) / tokens
        loss = categorical_cross_entropy(logits, labels, mask=mask)
        self.assertAlmostEqual(float(loss), literal_loss, places=12)

        # else-branch target: lambda e^{lambda t}/tau_max [(x_t o x1)(1 - x_{t,k}) - (x_t o (1 - x1)) x_{t,k}]
        x1 = F.one_hot(labels[:, 0], V).double()
        x_k = (x_t[:, 0] * x1).sum(-1, keepdim=True)
        rate = (lam * torch.exp(lam * t) / tau_max)[:, None]
        literal_target = rate * ((x_t[:, 0] * x1) * (1 - x_k) - (x_t[:, 0] * (1 - x1)) * x_k)
        target = path.conditional_velocity(x_t, labels, t, mask)[:, 0]
        self.assertLess(float((target - literal_target).abs().max()), 1e-12)

    def test_algorithm2_sampling_loop(self) -> None:
        weights = torch.randn(5, 5, generator=torch.Generator().manual_seed(22), dtype=torch.float64)

        def network(x, time):
            # Deterministic stand-in for NN_theta: depends on the whole sequence and on t.
            context = x.mean(dim=1, keepdim=True)
            return 4.0 * (x + context) @ weights + time[:, None, None]

        # Paper defaults (projection inactive; agreement ~3e-16) and a large-step stress config
        # (projection moves entries by ~1.4; pre-projection values reach ~1e2, so rounding is ~1e-12).
        # init="uniform" is Algorithm 2's own x_0 <- 1/V, which this loop mirrors.
        for config, steps, tolerance in ((GumbelPathConfig(init="uniform"), 100, 1e-12),
                                         (GumbelPathConfig(tau_max=0.05, init="uniform"), 4, 1e-10)):
            path = GumbelSoftmaxPath(config)
            B, L, V = 3, 2, 5
            dt = 1.0 / steps                                                       # step size
            x = torch.full((B, L, V), 1.0 / V, dtype=torch.float64)                # x_0 <- 1/V
            for n in range(steps):                                                 # for t = 0 -> 1
                t = n * dt
                tau = config.tau_max * math.exp(-config.lambda_decay * t)          # tau(t)
                x_theta = torch.softmax(network(x, torch.full((B,), t, dtype=torch.float64)), dim=-1)
                u = torch.zeros_like(x)
                for k in range(V):                                                 # for k in [1, V]
                    e_k = F.one_hot(torch.tensor(k), V).double()
                    u_k = config.lambda_decay / tau * x[..., k:k + 1] * (e_k - x)  # u_t(x_t | x1 = e_k)
                    u = u + u_k * x_theta[..., k:k + 1]                            # sum_k <x_theta, e_k> u_k
                x = x + dt * u                                                     # Euler step
                x = torch.tensor(                                                  # SIMPLEXPROJ
                    [[_simplex_projection_by_bisection(x[b, l].tolist()) for l in range(L)] for b in range(B)],
                    dtype=torch.float64,
                )
            literal_classes = x.argmax(dim=-1)                                     # argmax(x_t)

            samples = path.sample(network, torch.ones(B, L, dtype=torch.bool), V, steps=steps, dtype=torch.float64)
            self.assertLess(float((samples.state - x).abs().max()), tolerance)
            self.assertTrue(torch.equal(samples.classes, literal_classes))


class CategoricalLossTests(unittest.TestCase):
    def test_matches_eq11_and_cross_entropy(self) -> None:
        generator = torch.Generator().manual_seed(15)
        logits = torch.randn(1, 6, 5, generator=generator, dtype=torch.float64)
        labels = torch.randint(0, 5, (1, 6), generator=generator)
        mask = torch.ones(1, 6, dtype=torch.bool)
        loss = categorical_cross_entropy(logits, labels, mask=mask)
        eq11 = -torch.log((torch.softmax(logits, -1) * F.one_hot(labels, 5)).sum(-1)).mean()
        self.assertAlmostEqual(float(loss), float(eq11), places=12)
        self.assertAlmostEqual(float(loss), float(F.cross_entropy(logits[0], labels[0])), places=12)

    def test_per_molecule_reduction_ignores_padding(self) -> None:
        generator = torch.Generator().manual_seed(16)
        logits = torch.randn(2, 4, 5, generator=generator, dtype=torch.float64)
        labels = torch.randint(0, 5, (2, 4), generator=generator)
        mask = torch.tensor([[True, True, True, True], [True, False, False, False]])
        labels[1, 1:] = 99  # padding placeholders are never read
        loss = categorical_cross_entropy(logits, labels, mask=mask)
        first = F.cross_entropy(logits[0], labels[0])
        second = F.cross_entropy(logits[1, :1], labels[1, :1])
        self.assertAlmostEqual(float(loss), float((first + second) / 2), places=12)

    def test_no_entries_and_gradients(self) -> None:
        logits = torch.randn(2, 3, 3, 5, generator=torch.Generator().manual_seed(17), requires_grad=True)
        labels = torch.zeros(2, 3, 3, dtype=torch.long)
        empty = categorical_cross_entropy(logits, labels, mask=torch.zeros(2, 3, 3, dtype=torch.bool))
        self.assertEqual(float(empty), 0.0)
        mask = torch.zeros(2, 3, 3, dtype=torch.bool)
        mask[0, 0, 1] = True
        categorical_cross_entropy(logits, labels, mask=mask).backward()
        self.assertTrue(bool(logits.grad[mask].abs().sum() > 0))
        self.assertFalse(bool(logits.grad[~mask].any()))

    def test_rejects_out_of_range_labels(self) -> None:
        with self.assertRaises(ValueError):
            categorical_cross_entropy(torch.zeros(1, 2, 5), torch.tensor([[0, 5]]),
                                      mask=torch.ones(1, 2, dtype=torch.bool))



def _bayes_oracle(path: GumbelSoftmaxPath, law: torch.Tensor, mask: torch.Tensor):
    """Exact posterior ``p(k | x_t) ∝ law_k p(x_t | k)`` for independent variables (no context)."""
    log_law = law.log().to(torch.float32)

    def denoiser(x, time):
        return path.class_log_likelihood(x.clamp_min(1e-30), time, mask) + log_law

    return denoiser


def _frequencies(classes: torch.Tensor, num_classes: int) -> torch.Tensor:
    counts = torch.bincount(classes.flatten(), minlength=num_classes).double()
    return counts / counts.sum()


class ChargeAndBondRecoveryTests(unittest.TestCase):
    """Phase 5 closes open item 5 of md/GUMBEL_SAMPLER_INITIALIZATION.md: charge-shaped (K=3)
    and bond-shaped ([B,N,N,K] on the upper triangle) recovery of a known law with the exact
    posterior, for both starts.  Measured 2026-11-26; recorded in md/PHASE5_PLAN.md §12.4."""

    def setUp(self) -> None:
        self.path = GumbelSoftmaxPath()

    def test_charge_shaped_law_is_approached_from_the_gumbel_start_and_collapses_from_uniform(self) -> None:
        law = torch.tensor([0.2, 0.5, 0.3])
        mask = torch.ones(8000, 1, dtype=torch.bool)
        oracle = _bayes_oracle(self.path, law, mask)
        gumbel = self.path.sample(oracle, mask, 3, steps=100, generator=torch.Generator().manual_seed(0))
        generated = _frequencies(gumbel.classes, 3)
        self.assertEqual(int((generated > 0).sum()), 3)
        self.assertLess(0.5 * float((generated - law.double()).abs().sum()), 0.1)  # measured 0.056
        self.assertLess(gumbel.max_tangency_error, 1e-6)
        uniform = self.path.sample(oracle, mask, 3, steps=100, init="uniform")
        self.assertEqual(set(uniform.classes.flatten().tolist()), {1})  # one trajectory: argmax of the law

    def test_bond_shaped_law_is_approached_on_the_upper_triangle(self) -> None:
        law = torch.tensor([0.4, 0.3, 0.15, 0.1, 0.05])
        atom_mask = torch.ones(160, 12, dtype=torch.bool)
        pair_mask = atom_mask[:, :, None] & atom_mask[:, None, :] & ~torch.eye(12, dtype=torch.bool)[None]
        upper = upper_pair_mask(pair_mask)
        oracle = _bayes_oracle(self.path, law, upper)
        for init in ("gumbel", "uniform"):
            # The sampler's bond loop: start on the upper triangle, step there, copy to (j, i).
            state = mirror_upper_triangle(self.path.initial_state(
                upper, 5, generator=torch.Generator().manual_seed(1), init=init), upper)
            for index in range(100):
                time = torch.full((160,), index / 100)
                probabilities = torch.softmax(oracle(state, time), dim=-1)
                state = mirror_upper_triangle(self.path.euler_step(state, probabilities, time, 0.01, upper).state,
                                              upper)
                self.assertTrue(torch.equal(state, state.transpose(1, 2)))
            generated = _frequencies(state[upper].argmax(-1), 5)
            tv = 0.5 * float((generated - law.double()).abs().sum())
            if init == "gumbel":
                self.assertEqual(int((generated > 0).sum()), 5)
                self.assertLess(tv, 0.12)  # measured 0.084-0.090
            else:
                self.assertEqual(int((generated > 0).sum()), 1)

    def test_rare_classes_are_suppressed_even_by_the_exact_posterior(self) -> None:
        # A measured property of the sampler, not a defect of Phase 5 code: with a
        # context-free posterior, the replicator field amplifies the majority class,
        # and classes near QM9's charge rarity (0.4 %, 1.1 %) do not survive.  A
        # trained head can only beat this through molecular context, so generated
        # charge and rare bond frequencies must be read against it.
        law = torch.tensor([0.00388, 0.98539, 0.01073])
        mask = torch.ones(20000, 1, dtype=torch.bool)
        samples = self.path.sample(_bayes_oracle(self.path, law, mask), mask, 3, steps=100,
                                   generator=torch.Generator().manual_seed(0))
        generated = _frequencies(samples.classes, 3)
        self.assertLess(float(generated[0]), 0.1 * float(law[0]))
        self.assertLess(float(generated[2]), 0.1 * float(law[2]))


if __name__ == "__main__":
    unittest.main()
