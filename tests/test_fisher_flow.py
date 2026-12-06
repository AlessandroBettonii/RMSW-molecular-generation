"""Fisher-Flow path checks (Davis et al., 2024), endpoint parameterization.

These follow §20.1 of ``md/FISHER_FLOW_IMPLEMENTATION.md`` and assert the §15
reference values (the "M" numbers).  The exact oracle posterior used here and
in ``scripts/verify_fisher_flow.py`` exists **only for one-hot targets**: its
polar factorization needs a vertex pole, so a smoothed target (not
implemented, §8) would have no exact oracle (R22).  The trained-denoiser
recovery runs live in ``scripts/verify_fisher_flow.py``.
"""

from __future__ import annotations

import math
import unittest

import torch
from torch.nn import functional as F

from flows.categorical.base import (
    mirror_upper_triangle,
    sample_uniform_sphere,
    sphere_violation,
    upper_pair_mask,
)
from flows.categorical.fisher_rao_flow import (
    FisherOTConfig,
    FisherPathConfig,
    FisherRaoPath,
    _coincidence,
    _simplex_exp_map,
    _simplex_log_map,
    exp_map,
    geodesic,
    geodesic_angle,
    geodesic_velocity,
    identifiability_bound,
    log_map,
    project_tangent,
    project_to_orthant,
    to_simplex,
    to_sphere,
)
from training.losses import categorical_cross_entropy

SINGLE_LAW = (0.50, 0.35, 0.08, 0.05, 0.02)
# §22.4, Fisher endpoint (b) with the exact oracle, 20,000 samples: the prototype values.
PROTOTYPE_T1_ENDPOINT = {25: 0.0785, 50: 0.0751, 100: 0.0735, 200: 0.0734}

EXPECTED_CONFIG = {
    "time_convention": "data_at_one",
    "representation": "sphere_unit",
    "network_input": "simplex",
    "prior": "uniform_orthant",
    "parameterization": "endpoint",
    "endpoint_loss": "cross_entropy",
    "training_target": "xdot_explicit",
    "schedule": "identity",
    "coefficient_clamp": 1.0,
    "inference_field": "mixture_logs",
    "steps": 100,
    "decoder": "argmax",
    "renormalize": True,
    "orthant_policy": "project",
    "sphere_proj_tolerance": 1e-6,
    "tangency_rtol": 1e-5,
    "angle_eps": 1e-7,
    "coincidence_tol": 1e-12,
    "t_max_for_log_field": 0.999,
    "off_support_policy": "project",
    "logit_clamp": 15.0,
    "t_distribution": "uniform",
    "ot": {
        "enabled": False,
        "scope": "molecule",
        "solver": "scipy_lsa",
        "cost": "squared_fisher_rao",
        "normalize_by_variable_count": True,
    },
    "path_name": "fisher_rao_v1",
}


def _ones(*shape) -> torch.Tensor:
    return torch.ones(shape, dtype=torch.bool)


def _pair(n, k, seed, dtype=torch.float64):
    """``n`` prior draws and one-hot vertex targets of random classes (flat)."""
    generator = torch.Generator().manual_seed(seed)
    x0 = sample_uniform_sphere(_ones(n), k, dtype=dtype, generator=generator)
    labels = torch.randint(0, k, (n,), generator=generator)
    return x0, F.one_hot(labels, k).to(dtype), labels


def _oracle(path: FisherRaoPath, law: torch.Tensor, fallback: str = "nearest"):
    """Exact context-free posterior ``p(k | x_t)`` for independent variables (§22.4)."""
    log_law = law.double().log()

    def denoiser(state, time):
        x = torch.sqrt(state.double().clamp_min(0.0))
        mask = torch.ones(x.shape[:-1], dtype=torch.bool)
        log_likelihood, _ = path.class_log_likelihood(x, time.double(), mask, off_support=fallback)
        log_post = log_likelihood + log_law
        return (log_post - torch.logsumexp(log_post, dim=-1, keepdim=True)).to(state.dtype)

    return denoiser


def _frequencies(classes: torch.Tensor, num_classes: int) -> torch.Tensor:
    counts = torch.bincount(classes.flatten(), minlength=num_classes).double()
    return counts / counts.sum()


def _variant_a_log(x: torch.Tensor, y: torch.Tensor, clamp: float = 1e-7) -> torch.Tensor:
    """§7.3 Trap 1, variant A: arccos of a clamped inner product, reused in the projection."""
    c = (x * y).sum(-1, keepdim=True).clamp(-1 + clamp, 1 - clamp)
    perp = y - c * x
    return torch.arccos(c) / perp.norm(dim=-1, keepdim=True) * perp


# --------------------------------------------
# Config
# --------------------------------------------

class FisherConfigTests(unittest.TestCase):
    def test_defaults_serialize_to_the_specified_dict_and_round_trip(self) -> None:
        config = FisherPathConfig()
        self.assertEqual(config.to_dict(), EXPECTED_CONFIG)
        self.assertEqual(FisherPathConfig(**config.to_dict()), config)
        self.assertFalse(any("smooth" in key for key in config.to_dict()))  # §8: no smoothing field

    def test_velocity_parameterization_is_refused_until_a_new_decision(self) -> None:
        with self.assertRaisesRegex(ValueError, "deferred"):
            FisherPathConfig(parameterization="velocity")

    def test_every_rejection_fires(self) -> None:
        bad = [
            {"steps": 0}, {"steps": True}, {"steps": 1.5},
            {"time_convention": "data_at_zero"}, {"representation": "sphere_radius2"},
            {"network_input": "logits"}, {"prior": "gaussian"}, {"parameterization": "flow"},
            {"endpoint_loss": "geodesic"}, {"training_target": "naive"}, {"schedule": "linear"},
            {"coefficient_clamp": 0.0}, {"coefficient_clamp": 1.5}, {"inference_field": "eq7"},
            {"decoder": "categorical"}, {"renormalize": 1}, {"orthant_policy": "clip"},
            {"sphere_proj_tolerance": 0.0}, {"tangency_rtol": -1.0}, {"angle_eps": float("nan")},
            {"coincidence_tol": 0.0}, {"t_max_for_log_field": 1.0}, {"off_support_policy": "ignore"},
            {"logit_clamp": 0.0}, {"logit_clamp": float("inf")}, {"t_distribution": "biased"},
            {"path_name": ""},
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                FisherPathConfig(**kwargs)

    def test_per_variable_ot_is_refused_with_the_measurement(self) -> None:
        with self.assertRaisesRegex(ValueError, "78%"):
            FisherOTConfig(scope="variable")
        with self.assertRaisesRegex(ValueError, "78%"):
            FisherPathConfig(ot={"scope": "variable"})
        with self.assertRaises(NotImplementedError):
            FisherOTConfig(enabled=True)


# --------------------------------------------
# Maps and geometry
# --------------------------------------------

class MapTests(unittest.TestCase):
    def test_sphere_map_round_trips_and_is_zero_outside_the_mask(self) -> None:
        generator = torch.Generator().manual_seed(0)
        p = torch.softmax(torch.randn(4, 6, 5, generator=generator) * 3, dim=-1)
        mask = torch.rand(4, 6, generator=generator) > 0.3
        s = to_sphere(p, mask)
        back = to_simplex(s, mask)
        self.assertLess(float((back - p)[mask].abs().max()), 1e-6)
        self.assertTrue(bool((s[~mask] == 0).all()) and bool((back[~mask] == 0).all()))
        self.assertLess(float((s[mask].norm(dim=-1) - 1).abs().max()), 1e-6)

    def test_to_sphere_rejects_negative_probabilities(self) -> None:
        p = torch.tensor([[[0.6, 0.5, -0.1]]])
        with self.assertRaises(ValueError):
            to_sphere(p, _ones(1, 1))

    def test_atan2_angle_matches_arccos_away_from_the_ends_and_never_exceeds_half_pi(self) -> None:
        x, y, _ = _pair(50_000, 5, 1)
        alpha = geodesic_angle(x, y)
        self.assertLessEqual(float(alpha.max()), math.pi / 2 + 1e-6)  # M22: structural
        r = sample_uniform_sphere(_ones(50_000), 5, dtype=torch.float64, generator=torch.Generator().manual_seed(2))
        inner = (x * r).sum(-1)
        middle = (inner > 0.01) & (inner < 0.99)
        self.assertLess(float((geodesic_angle(x, r) - torch.arccos(inner))[middle].abs().max()), 1e-10)

    def test_distinct_vertices_are_a_diameter_apart(self) -> None:
        eye = torch.eye(5, dtype=torch.float64)
        self.assertAlmostEqual(2 * float(geodesic_angle(eye[0], eye[3])), math.pi, places=12)  # M8

    def test_log_exp_round_trips(self) -> None:  # M1, M2
        for dtype, tol1, tol2 in ((torch.float64, 1e-12, 1e-11), (torch.float32, 1e-5, 1e-4)):
            for k in (5, 3):
                generator = torch.Generator().manual_seed(k)
                s = sample_uniform_sphere(_ones(4096), k, dtype=dtype, generator=generator)
                r = sample_uniform_sphere(_ones(4096), k, dtype=dtype, generator=generator)
                with self.subTest(dtype=dtype, k=k):
                    self.assertLess(float((exp_map(s, log_map(s, r)) - r).abs().max()), tol1)
                    w = project_tangent(torch.randn(4096, k, generator=generator, dtype=dtype), s, _ones(4096))
                    w = w / w.norm(dim=-1, keepdim=True) * torch.rand(4096, 1, generator=generator, dtype=dtype) * 1.5
                    self.assertLess(float((log_map(s, exp_map(s, w)) - w).abs().max()), tol2)

    def test_extrinsic_projection_is_tangent(self) -> None:  # M20
        for dtype, tol in ((torch.float64, 1e-12), (torch.float32, 1e-6)):
            generator = torch.Generator().manual_seed(3)
            x = sample_uniform_sphere(_ones(4096), 5, dtype=dtype, generator=generator)
            v = project_tangent(torch.randn(4096, 5, generator=generator, dtype=dtype), x, _ones(4096))
            self.assertLess(float((x * v).sum(-1).abs().max()), tol)


class AppendixBCrossCheckTests(unittest.TestCase):
    """Appendix B's simplex-side forms agree with the sphere route (M-B) and are used nowhere else."""

    def test_simplex_side_log_and_exp_agree_with_the_sphere_route(self) -> None:
        for k in (5, 3):
            generator = torch.Generator().manual_seed(10 + k)
            s = sample_uniform_sphere(_ones(20_000), k, dtype=torch.float64, generator=generator)
            r = sample_uniform_sphere(_ones(20_000), k, dtype=torch.float64, generator=generator)
            keep = ((s * s).min(-1).values > 1e-3) & ((r * r).min(-1).values > 1e-3)
            s, r = s[keep], r[keep]
            p, q = s * s, r * r
            log_p = _simplex_log_map(p, q)
            with self.subTest(k=k):
                self.assertLess(float((log_p - 2 * s * log_map(s, r)).abs().max()), 1e-12)
                self.assertLess(float(log_p.sum(-1).abs().max()), 1e-12)
                fisher_norm = (log_p / torch.sqrt(p)).norm(dim=-1)
                self.assertLess(float((fisher_norm - 2 * geodesic_angle(s, r)).abs().max()), 1e-12)
                self.assertLess(float((_simplex_exp_map(p, log_p) - q).abs().max()), 1e-12)

    def test_jeffreys_density_is_the_fisher_rao_volume(self) -> None:  # M7b
        generator = torch.Generator().manual_seed(4)
        for k in (5, 3):
            for _ in range(4):
                p = torch.distributions.Dirichlet(torch.ones(k, dtype=torch.float64)).sample()
                p_rest, p_zero = p[1:], p[0]
                metric = torch.diag(1 / p_rest) + 1 / p_zero
                ratio = torch.sqrt(torch.det(metric)) / torch.prod(p ** -0.5)
                self.assertAlmostEqual(float(ratio), 1.0, places=10)
        del generator


# --------------------------------------------
# The training path
# --------------------------------------------

class InterpolantTests(unittest.TestCase):
    def setUp(self) -> None:
        self.path = FisherRaoPath()

    def test_endpoints_are_hit(self) -> None:  # M3
        for dtype, tol in ((torch.float64, 1e-12), (torch.float32, 1e-6)):
            for k in (5, 3):
                x0, x1, _ = _pair(5000, k, 20 + k, dtype)
                with self.subTest(dtype=dtype, k=k):
                    self.assertLess(float((geodesic(x0, x1, torch.zeros(5000, 1, dtype=dtype)) - x0).abs().max()), tol)
                    self.assertLess(float((geodesic(x0, x1, torch.ones(5000, 1, dtype=dtype)) - x1).abs().max()), tol)

    def test_unit_norm_orthant_and_never_one_hot_before_one(self) -> None:  # M12, M20
        mask = torch.rand(64, 9, generator=torch.Generator().manual_seed(5)) > 0.2
        labels = torch.randint(0, 5, (64, 9), generator=torch.Generator().manual_seed(6))
        for t in (0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 0.999):
            x_t, source = self.path.sample_path(labels, t, mask, 5, generator=torch.Generator().manual_seed(7))
            _, norm_error = sphere_violation(x_t, mask)
            self.assertLess(norm_error, 1e-6)
            self.assertGreaterEqual(float(x_t.min()), 0.0)
            self.assertTrue(bool((x_t[~mask] == 0).all()) and bool((source[~mask] == 0).all()))
            x64, _ = self.path.sample_path(labels, t, mask, 5, dtype=torch.float64,
                                           generator=torch.Generator().manual_seed(7))
            self.assertTrue(bool((x64[mask].max(-1).values < 1).all()))

    def test_orthant_geodesics_stay_in_the_orthant(self) -> None:  # M12
        generator = torch.Generator().manual_seed(8)
        x0 = sample_uniform_sphere(_ones(5000), 5, dtype=torch.float64, generator=generator)
        x1 = sample_uniform_sphere(_ones(5000), 5, dtype=torch.float64, generator=generator)
        worst = min(float(geodesic(x0, x1, torch.full((5000, 1), t, dtype=torch.float64)).min())
                    for t in torch.linspace(0, 1, 101).tolist())
        self.assertGreaterEqual(worst, -1e-12)
        eye = torch.eye(5, dtype=torch.float64)
        arc = torch.stack([geodesic(eye[0], eye[1], torch.tensor([t], dtype=torch.float64))
                           for t in torch.linspace(0, 1, 101).tolist()])
        self.assertEqual(float(arc.min()), 0.0)

    def test_a_source_outside_the_orthant_is_rejected(self) -> None:
        source = torch.tensor([[[-0.8, 0.6, 0.0]]])
        with self.assertRaises(ValueError):
            self.path.interpolate(source, torch.tensor([[0]]), 0.5, _ones(1, 1))


class ConditionalFieldTests(unittest.TestCase):
    def setUp(self) -> None:
        self.path = FisherRaoPath()

    def _field_case(self, k, dtype, t):
        x0, x1, labels = _pair(4096, k, 30 + k, dtype)
        mask = _ones(4096, 1)
        source = x0[:, None]
        x_t = self.path.interpolate(source, labels[:, None], t, mask)
        field = self.path.conditional_field(x_t, source, labels[:, None], t, mask)
        return x0, x1, x_t[:, 0], field[:, 0]

    def test_constant_speed_alpha_up_to_one_minus_1e6(self) -> None:  # M5
        for dtype, tol in ((torch.float64, 1e-12), (torch.float32, 1e-5)):
            for k in (5, 3):
                for t in (0.0, 0.3, 0.9, 0.999, 1 - 1e-6, 1.0):
                    x0, x1, _, field = self._field_case(k, dtype, t)
                    with self.subTest(dtype=dtype, k=k, t=t):
                        speed = field.norm(dim=-1) - geodesic_angle(x0, x1)
                        self.assertLess(float(speed.abs().max()), tol)

    def test_the_naive_quotient_fails_where_the_explicit_field_does_not(self) -> None:  # M6b
        x0, x1, x_t, field = self._field_case(5, torch.float32, 1 - 1e-6)
        naive = log_map(x_t, x1) / 1e-6
        self.assertGreater(float((naive - field).abs().max()), 1e-2)

    def test_relative_tangency_including_t_0_99(self) -> None:  # M4, M29
        for dtype in (torch.float32, torch.float64):
            rtol = 1e-5 if dtype == torch.float32 else 1e-12
            for t in (0.0, 0.5, 0.99, 1.0):
                _, _, x_t, field = self._field_case(5, dtype, t)
                with self.subTest(dtype=dtype, t=t):
                    rel = self.path.tangency_error(field, x_t, _ones(4096))
                    self.assertLess(float(rel.max()), rtol)

    def test_central_difference_agrees_in_float64(self) -> None:
        x0, x1, _ = _pair(2048, 5, 40)
        h = 1e-6
        for t in (0.1, 0.5, 0.9):
            fd = (geodesic(x0, x1, torch.full((2048, 1), t + h, dtype=torch.float64))
                  - geodesic(x0, x1, torch.full((2048, 1), t - h, dtype=torch.float64))) / (2 * h)
            exact = geodesic_velocity(x0, x1, torch.full((2048, 1), t, dtype=torch.float64))
            self.assertLess(float((fd - exact).abs().max()), 1e-6)

    def test_both_printed_forms_agree_away_from_one(self) -> None:
        x0, _, labels = _pair(2048, 5, 41)
        mask, source = _ones(2048, 1), x0[:, None]
        for t in (0.2, 0.6, 0.99):
            x_t = self.path.interpolate(source, labels[:, None], t, mask)
            explicit = self.path.conditional_field(x_t, source, labels[:, None], t, mask, target="xdot_explicit")
            quotient = self.path.conditional_field(x_t, source, labels[:, None], t, mask,
                                                   target="log_over_one_minus_t")
            self.assertLess(float((explicit - quotient).abs().max()), 1e-9)

    def test_clamped_projection_variant_destroys_tangency(self) -> None:  # M4b, regression guard
        x0, x1, _ = _pair(4096, 5, 42)
        remaining = 1e-7
        x_t = geodesic(x0, x1, torch.full((4096, 1), 1 - remaining, dtype=torch.float64))
        bad = _variant_a_log(x_t, x1) / remaining
        good = log_map(x_t, x1) / remaining
        self.assertGreater(float((x_t * bad).sum(-1).abs().max()), 0.5)
        self.assertLess(float((x_t * good).sum(-1).abs().max()), 1e-8)  # M4c


class MarginalFieldTests(unittest.TestCase):
    def test_one_hot_posterior_gives_the_conditional_field_under_both_inference_fields(self) -> None:
        x, _, labels = _pair(2048, 5, 50)
        mask = _ones(2048)
        one_hot = F.one_hot(labels, 5).double()
        for field in ("eq28", "mixture_logs"):
            path = FisherRaoPath(FisherPathConfig(inference_field=field))
            for t in (0.0, 0.4, 0.8):
                got = path.marginal_field(x, one_hot, torch.full((2048,), t, dtype=torch.float64), mask)
                expected = log_map(x, one_hot) / (1 - t)
                with self.subTest(field=field, t=t):
                    self.assertLess(float((got - expected).abs().max()), 1e-12)

    def test_mixture_field_is_linear_in_the_posterior_and_tangent(self) -> None:
        generator = torch.Generator().manual_seed(51)
        path = FisherRaoPath(FisherPathConfig(inference_field="mixture_logs"))
        mask = torch.rand(32, 7, generator=generator) > 0.3
        x = sample_uniform_sphere(mask, 5, dtype=torch.float64, generator=generator)
        p = torch.softmax(torch.randn(32, 7, 5, generator=generator, dtype=torch.float64), -1)
        q = torch.softmax(torch.randn(32, 7, 5, generator=generator, dtype=torch.float64), -1)
        t = torch.rand(32, generator=generator, dtype=torch.float64) * 0.9
        mixed = path.marginal_field(x, 0.3 * p + 0.7 * q, t, mask)
        parts = 0.3 * path.marginal_field(x, p, t, mask) + 0.7 * path.marginal_field(x, q, t, mask)
        self.assertLess(float((mixed - parts).abs().max()), 1e-12)
        self.assertLess(float(path.tangency_error(mixed, x, mask).max()), 1e-12)
        self.assertTrue(bool((mixed[~mask] == 0).all()))

    def test_mixture_field_stays_tangent_in_float32_with_a_diffuse_posterior(self) -> None:
        # The weighted sum of vertex logs nearly cancels for a diffuse posterior; without the final
        # projection its relative tangency reached 1.7e-05 in float32 and tripped the sampler.
        path = FisherRaoPath(FisherPathConfig(inference_field="mixture_logs"))
        generator = torch.Generator().manual_seed(53)
        mask = _ones(20_000)
        x = sample_uniform_sphere(mask, 3, generator=generator)
        p = torch.softmax(torch.randn(20_000, 3, generator=generator) * 0.05, -1)
        for index in (0, 50, 99):
            step = path.euler_step(x, p, index / 100, 0.01, mask, coefficient=path.step_coefficient(index, 100))
            self.assertLess(step.max_tangency_error, 1e-5)

    def test_eq28_and_the_mixture_field_differ(self) -> None:  # M11, recorded rather than asserted exactly
        x, _, _ = _pair(20_000, 5, 52)
        p = torch.distributions.Dirichlet(torch.full((5,), 0.7, dtype=torch.float64)).sample((20_000,))
        mask = _ones(20_000)
        a = FisherRaoPath(FisherPathConfig(inference_field="mixture_logs")).marginal_field(x, p, 0.0, mask)
        b = FisherRaoPath(FisherPathConfig(inference_field="eq28")).marginal_field(x, p, 0.0, mask)
        cosine = (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1))
        mean_angle = float(torch.rad2deg(torch.arccos(cosine.clamp(-1, 1))).mean())
        self.assertGreater(mean_angle, 5.0)
        self.assertLess(mean_angle, 25.0)


# --------------------------------------------
# Prior
# --------------------------------------------

class PriorTests(unittest.TestCase):
    def test_draw_count_is_mask_sum_times_k(self) -> None:  # C2
        mask = torch.rand(5, 11, generator=torch.Generator().manual_seed(60)) > 0.4
        drawn, flat = torch.Generator().manual_seed(61), torch.Generator().manual_seed(61)
        sample_uniform_sphere(mask, 5, generator=drawn)
        torch.rand((int(mask.sum()), 5), generator=flat)
        self.assertTrue(torch.equal(drawn.get_state(), flat.get_state()))

    def test_padded_width_does_not_shift_the_stream(self) -> None:
        narrow = torch.tensor([[True, True, False], [True, False, False]])
        wide = torch.zeros(2, 7, dtype=torch.bool)
        wide[:, :3] = narrow
        a = sample_uniform_sphere(narrow, 5, generator=torch.Generator().manual_seed(62))
        b = sample_uniform_sphere(wide, 5, generator=torch.Generator().manual_seed(62))
        self.assertTrue(torch.equal(a[narrow], b[wide]))
        self.assertTrue(bool((b[~wide] == 0).all()))

    def test_reproducible_and_zero_outside_the_mask(self) -> None:
        mask = torch.rand(4, 6, generator=torch.Generator().manual_seed(63)) > 0.5
        a = sample_uniform_sphere(mask, 3, generator=torch.Generator().manual_seed(64))
        b = sample_uniform_sphere(mask, 3, generator=torch.Generator().manual_seed(64))
        self.assertTrue(torch.equal(a, b))
        self.assertTrue(bool((a[~mask] == 0).all()))

    def test_moments_match_dirichlet_one_half(self) -> None:  # M7, M26
        for k, theory in ((5, 0.045714), (3, 0.088889)):
            s = sample_uniform_sphere(_ones(200_000), k, dtype=torch.float64, generator=torch.Generator().manual_seed(k))
            p = s * s
            with self.subTest(k=k):
                self.assertLess(abs(float(p.mean()) - 1 / k), 1e-3)
                self.assertLess(abs(float(p.var()) - theory), 1e-3)
                self.assertLess(float((p.sum(-1) - 1).abs().max()), 1e-12)

    def test_distribution_matches_direct_dirichlet_draws(self) -> None:  # M7 CDF
        torch.manual_seed(65)
        direct = torch.distributions.Dirichlet(torch.full((5,), 0.5, dtype=torch.float64)).sample((200_000,))[:, 0]
        s = sample_uniform_sphere(_ones(200_000), 5, dtype=torch.float64, generator=torch.Generator().manual_seed(66))
        ours = (s * s)[:, 0]
        grid = torch.linspace(0, 1, 201, dtype=torch.float64)
        cdf_a = (direct[:, None] <= grid).double().mean(0)
        cdf_b = (ours[:, None] <= grid).double().mean(0)
        self.assertLess(float((cdf_a - cdf_b).abs().max()), 6e-3)

    def test_float32_draws_are_on_the_sphere(self) -> None:  # M27
        s = sample_uniform_sphere(_ones(200_000), 5, generator=torch.Generator().manual_seed(67))
        self.assertLess(float((s.norm(dim=-1) - 1).abs().max()), 1e-6)
        self.assertGreaterEqual(float(s.min()), 0.0)

    def test_dirichlet_one_ablation_prior(self) -> None:
        path = FisherRaoPath(FisherPathConfig(prior="uniform_simplex"))
        mask = _ones(200_000)
        drawn, flat = torch.Generator().manual_seed(68), torch.Generator().manual_seed(68)
        s = path.initial_state(mask, 5, torch.float64, generator=drawn)
        torch.rand((200_000, 5), generator=flat, dtype=torch.float64)
        self.assertTrue(torch.equal(drawn.get_state(), flat.get_state()))
        p = s * s
        self.assertLess(abs(float(p.var()) - 4 / (25 * 6)), 1e-3)
        with self.assertRaises(ValueError):
            path.class_log_likelihood(s[:, None], 0.5, _ones(200_000, 1))

    def test_bond_mask_draws_once_per_unordered_pair(self) -> None:
        atom_mask = torch.tensor([[True] * 5 + [False] * 2, [True] * 3 + [False] * 4])
        pair_mask = atom_mask[:, :, None] & atom_mask[:, None, :] & ~torch.eye(7, dtype=torch.bool)
        upper = upper_pair_mask(pair_mask)
        drawn, flat = torch.Generator().manual_seed(69), torch.Generator().manual_seed(69)
        state = mirror_upper_triangle(sample_uniform_sphere(upper, 5, generator=drawn), upper)
        torch.rand((int(upper.sum()), 5), generator=flat)
        self.assertTrue(torch.equal(drawn.get_state(), flat.get_state()))
        self.assertTrue(torch.equal(state, state.transpose(1, 2)))
        self.assertTrue(bool((state[~pair_mask] == 0).all()))


# --------------------------------------------
# Padding, float32, guards
# --------------------------------------------

class PaddingExclusionTests(unittest.TestCase):
    def test_the_primitives_return_finite_garbage_on_the_zero_vector(self) -> None:
        # Why the geometry runs on mask-selected flat tensors (C3, R4).
        zero, vertex = torch.zeros(5, dtype=torch.float64), torch.eye(5, dtype=torch.float64)[2]
        self.assertAlmostEqual(float(geodesic_angle(zero, vertex)), math.pi / 2, places=12)
        garbage = log_map(zero, vertex)
        self.assertTrue(bool(torch.isfinite(garbage).all()))
        self.assertGreater(float(garbage.norm()), 1.0)

    def test_states_and_velocities_are_exactly_zero_on_padding(self) -> None:
        path = FisherRaoPath()
        generator = torch.Generator().manual_seed(70)
        mask = torch.rand(8, 6, generator=generator) > 0.4
        state = path.initial_state(mask, 5, generator=generator)
        self.assertTrue(bool((state[~mask] == 0).all()))
        for index in range(10):
            probabilities = torch.softmax(torch.randn(8, 6, 5, generator=generator), -1)
            step = path.euler_step(state, probabilities, index / 10, 0.1, mask,
                                   coefficient=path.step_coefficient(index, 10))
            state = step.state
            self.assertTrue(bool((state[~mask] == 0).all()))
            self.assertTrue(bool((step.velocity[~mask] == 0).all()))
        self.assertTrue(bool((path.decode(state, mask)[~mask] == 0).all()))

    def test_bond_shaped_tensors_keep_symmetry_and_zero_invalid_pairs(self) -> None:  # §17.4.7 item 3
        path = FisherRaoPath()
        counts = torch.tensor([7, 5, 3, 6, 2, 4])
        atom_mask = torch.arange(7)[None, :] < counts[:, None]
        pair_mask = atom_mask[:, :, None] & atom_mask[:, None, :] & ~torch.eye(7, dtype=torch.bool)
        upper = upper_pair_mask(pair_mask)
        drawn, flat = torch.Generator().manual_seed(71), torch.Generator().manual_seed(71)
        state = mirror_upper_triangle(path.initial_state(upper, 5, generator=drawn), upper)
        torch.rand((int(upper.sum()), 5), generator=flat)
        self.assertTrue(torch.equal(drawn.get_state(), flat.get_state()))
        generator = torch.Generator().manual_seed(72)
        labels = torch.randint(0, 5, (6, 7, 7), generator=generator)
        x_t = mirror_upper_triangle(path.interpolate(state, labels, 0.4, upper), upper)
        self.assertTrue(torch.equal(x_t, x_t.transpose(1, 2)))
        self.assertTrue(bool((x_t[~pair_mask] == 0).all()))
        for index in range(20):
            probabilities = torch.softmax(torch.randn(6, 7, 7, 5, generator=generator), -1)
            step = path.euler_step(state, probabilities, index / 20, 0.05, upper,
                                   coefficient=path.step_coefficient(index, 20))
            self.assertTrue(bool((step.velocity[~upper] == 0).all()))
            state = mirror_upper_triangle(step.state, upper)
            self.assertTrue(torch.equal(state, state.transpose(1, 2)))
            self.assertTrue(bool((state[~pair_mask] == 0).all()))
            self.assertTrue(bool((torch.diagonal(state, dim1=1, dim2=2) == 0).all()))
        classes = path.decode(state, upper)
        mirrored = classes + classes.transpose(1, 2)
        self.assertTrue(torch.equal(mirrored, path.decode(state, pair_mask)))


class Float32PathTests(unittest.TestCase):
    def test_prior_to_decode_in_float32_is_finite(self) -> None:  # C4
        path = FisherRaoPath()
        generator = torch.Generator().manual_seed(80)
        mask = torch.rand(64, 9, generator=generator) > 0.2
        labels = torch.randint(0, 5, (64, 9), generator=generator)
        time = torch.rand(64, generator=generator)
        time[:4] = torch.tensor([0.0, 1.0, 0.99, 1 - 1e-7])
        x_t, source = path.sample_path(labels, time, mask, 5, generator=generator)
        field = path.conditional_field(x_t, source, labels, time, mask)
        self.assertTrue(bool(torch.isfinite(x_t).all()) and bool(torch.isfinite(field).all()))

        def wild(state, t):  # saturated, infinite and huge logits all exercise the sampling clamp
            logits = torch.randn(state.shape, generator=generator) * 80
            logits[..., 0] = -math.inf
            return logits

        samples = path.sample(wild, mask, 5, steps=50, generator=generator)
        self.assertTrue(bool(torch.isfinite(samples.state).all()))
        self.assertTrue(bool(torch.isfinite(samples.sphere_state).all()))
        self.assertLess(samples.max_norm_error, 1e-5)
        self.assertGreater(samples.max_abs_logit, 15.0)

    def test_guards_derive_from_the_dtype(self) -> None:
        for dtype in (torch.float32, torch.float64):
            self.assertGreaterEqual(_coincidence(dtype, 1e-300), torch.finfo(dtype).tiny)
            x = torch.tensor([[0.6, 0.8, 0.0]], dtype=dtype)
            self.assertTrue(bool((log_map(x, x) == 0).all()))
            self.assertTrue(torch.equal(exp_map(x, torch.zeros_like(x)), x))
            same = geodesic(x, x, torch.tensor([[0.3]], dtype=dtype))
            self.assertTrue(bool(torch.isfinite(same).all()))
            self.assertLess(float((same - x).abs().max()), 1e-6)
            self.assertTrue(bool(torch.isfinite(geodesic_velocity(x, x, torch.tensor([[0.3]], dtype=dtype))).all()))


# --------------------------------------------
# Identifiability and the support of the path
# --------------------------------------------

class IdentifiabilityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.path = FisherRaoPath()

    def test_the_cos_squared_bound_holds_and_the_class_is_determined_above_one_half(self) -> None:  # M30
        for k in (5, 3):
            for t in (0.0, 0.2, 0.4, 0.5, 0.6, 0.9):
                labels = torch.randint(0, k, (50_000, 1), generator=torch.Generator().manual_seed(90))
                mask = _ones(50_000, 1)
                x_t, _ = self.path.sample_path(labels, t, mask, k, dtype=torch.float64,
                                               generator=torch.Generator().manual_seed(91))
                p = x_t * x_t
                target = p.gather(-1, labels[..., None])
                with self.subTest(k=k, t=t):
                    self.assertGreaterEqual(float(target.min()), identifiability_bound(t) - 1e-12)
                    if t >= 0.5:
                        self.assertEqual(float((p.argmax(-1) == labels).double().mean()), 1.0)
                    if t > 0.5:
                        feasible = self.path.feasible_classes(x_t, t, mask)
                        self.assertTrue(bool((feasible.sum(-1) == 1).all()))
        self.assertAlmostEqual(identifiability_bound(0.5), 0.5, places=12)

    def test_loss_floors_by_time_reach_exactly_zero_above_one_half(self) -> None:  # M32
        law = torch.tensor(SINGLE_LAW, dtype=torch.float64)
        oracle = _oracle(self.path, law)
        expected = {0.0: 1.1449, 0.25: 0.5375}
        generator = torch.Generator().manual_seed(92)
        for t in (0.0, 0.25, 0.5, 0.75, 0.95):
            labels = torch.multinomial(law, 50_000, replacement=True, generator=generator)[:, None]
            mask = _ones(50_000, 1)
            x_t, _ = self.path.sample_path(labels, t, mask, 5, dtype=torch.float64, generator=generator)
            time = torch.full((50_000,), t, dtype=torch.float64)
            loss = float(categorical_cross_entropy(oracle(to_simplex(x_t, mask), time), labels, mask=mask))
            with self.subTest(t=t):
                if t in expected:
                    self.assertAlmostEqual(loss, expected[t], delta=0.02)
                else:
                    self.assertLessEqual(loss, 1e-3)

    def test_oracle_posterior_is_consistent_with_the_law(self) -> None:  # M35
        law = torch.tensor(SINGLE_LAW, dtype=torch.float64)
        generator = torch.Generator().manual_seed(93)
        labels = torch.multinomial(law, 100_000, replacement=True, generator=generator)[:, None]
        time = torch.rand(100_000, generator=generator, dtype=torch.float64)
        mask = _ones(100_000, 1)
        x_t, _ = self.path.sample_path(labels, time, mask, 5, dtype=torch.float64, generator=generator)
        posterior = torch.softmax(_oracle(self.path, law)(to_simplex(x_t, mask), time), -1)
        self.assertLess(float((posterior[:, 0].mean(0) - law).abs().max()), 0.005)


class FeasibilityDiagnosticTests(unittest.TestCase):
    def setUp(self) -> None:
        self.path = FisherRaoPath()

    def test_training_states_are_always_feasible_for_their_label(self) -> None:
        labels = torch.randint(0, 5, (20_000, 1), generator=torch.Generator().manual_seed(100))
        mask = _ones(20_000, 1)
        for dtype in (torch.float32, torch.float64):
            for t in (0.0, 0.3, 0.5, 0.7, 0.99):
                x_t, _ = self.path.sample_path(labels, t, mask, 5, dtype=dtype,
                                               generator=torch.Generator().manual_seed(101))
                feasible = self.path.feasible_classes(x_t, t, mask)
                with self.subTest(dtype=dtype, t=t):
                    self.assertTrue(bool(feasible.gather(-1, labels[..., None]).all()))

    def test_an_off_support_state_is_detected_projected_and_given_a_declared_fallback(self) -> None:
        centre = torch.full((1, 1, 5), 1 / math.sqrt(5), dtype=torch.float64)
        centre[0, 0, 1] += 0.05
        centre = centre / centre.norm(dim=-1, keepdim=True)
        mask, t = _ones(1, 1), 0.9
        self.assertFalse(bool(self.path.feasible_classes(centre, t, mask).any()))
        moved, infeasible = self.path.project_to_support(centre, t, mask)
        self.assertTrue(bool(infeasible.all()))
        self.assertTrue(bool(self.path.feasible_classes(moved, t, mask)[0, 0, 1]))
        angle = FisherRaoPath.vertex_angles(moved[0, 0])[1]
        self.assertAlmostEqual(float(angle), 0.1 * math.pi / 2, places=10)

        nearest, flags = self.path.class_log_likelihood(centre, t, mask, off_support="nearest")
        self.assertTrue(bool(flags.all()))
        self.assertEqual(float(nearest[0, 0, 1]), 0.0)
        self.assertTrue(bool(torch.isinf(nearest[0, 0, [0, 2, 3, 4]]).all()))
        prior, _ = self.path.class_log_likelihood(centre, t, mask, off_support="prior")
        self.assertTrue(bool((prior == 0).all()))
        undeclared, _ = self.path.class_log_likelihood(centre, t, mask)
        self.assertTrue(bool(torch.isinf(undeclared).all()))

    def test_sampler_counts_off_support_states_under_both_policies(self) -> None:
        law = torch.tensor(SINGLE_LAW, dtype=torch.float64)
        mask = _ones(4000, 1)
        allow = FisherRaoPath(FisherPathConfig(off_support_policy="allow"))
        counted = allow.sample(_oracle(allow, law), mask, 5, steps=25, dtype=torch.float64,
                               generator=torch.Generator().manual_seed(102))
        self.assertGreater(counted.infeasible_state_rate, 0.0)
        self.assertEqual(counted.off_support_projections, 0)
        self.assertEqual(sum(counted.infeasible_by_decile[:3]), 0.0)  # §14.2: none before the caps separate
        projected = self.path.sample(_oracle(self.path, law), mask, 5, steps=25, dtype=torch.float64,
                                     generator=torch.Generator().manual_seed(102))
        self.assertGreater(projected.off_support_projections, 0)
        self.assertEqual(projected.feasibility_violation_rate, 0.0)


# --------------------------------------------
# Steps and the sampler
# --------------------------------------------

class StepTests(unittest.TestCase):
    def test_unit_norm_after_every_step(self) -> None:  # M20
        path = FisherRaoPath()
        generator = torch.Generator().manual_seed(110)
        mask = _ones(4096)
        state = path.initial_state(mask, 5, generator=generator)
        for index in range(100):
            probabilities = torch.softmax(torch.randn(4096, 5, generator=generator) * 2, -1)
            step = path.euler_step(state, probabilities, index / 100, 0.01, mask,
                                   coefficient=path.step_coefficient(index, 100))
            state = step.state
            self.assertLess(float((state.norm(dim=-1) - 1).abs().max()), 1e-6)
            self.assertEqual(step.orthant_activations, 0)  # Eq. 28 is a geodesic between orthant points

    def test_orthant_policies_on_a_state_that_starts_outside(self) -> None:  # §12.4
        x = torch.tensor([[-0.02, 0.6, 0.5, 0.4, 0.3]], dtype=torch.float64)
        x = x / x.norm(dim=-1, keepdim=True)
        probabilities = torch.tensor([[0.05, 0.05, 0.1, 0.4, 0.4]], dtype=torch.float64)
        mask = _ones(1)
        repaired = FisherRaoPath().euler_step(x, probabilities, 0.0, 0.01, mask, coefficient=0.01)
        self.assertEqual(repaired.orthant_activations, 1)
        self.assertGreaterEqual(float(repaired.state.min()), 0.0)
        self.assertLess(repaired.min_entry, 0.0)
        kept = FisherRaoPath(FisherPathConfig(orthant_policy="none")).euler_step(
            x, probabilities, 0.0, 0.01, mask, coefficient=0.01)
        self.assertLess(float(kept.state.min()), 0.0)
        with self.assertRaises(FloatingPointError):
            FisherRaoPath(FisherPathConfig(orthant_policy="raise")).euler_step(
                x, probabilities, 0.0, 0.01, mask, coefficient=0.01)
        state, shift = project_to_orthant(x, mask)
        self.assertGreater(float(shift[0]), 1e-6)
        self.assertGreaterEqual(float(state.min()), 0.0)

    def test_a_non_tangent_direction_is_rejected(self) -> None:
        path = FisherRaoPath()
        x = sample_uniform_sphere(_ones(4), 5, generator=torch.Generator().manual_seed(111))
        with self.assertRaises(FloatingPointError):
            path.retract(x, torch.eye(5)[:4], _ones(4))
        tangent = project_tangent(torch.eye(5)[:4], x, _ones(4))
        state, rel = path.retract(x, tangent, _ones(4))
        self.assertLess(rel, 1e-5)
        self.assertLess(float((state.norm(dim=-1) - 1).abs().max()), 1e-6)

    def test_step_coefficients_never_exceed_one(self) -> None:  # M10
        identity = FisherRaoPath()
        cosine = FisherRaoPath(FisherPathConfig(schedule="cosine"))
        for steps in (10, 100, 1000):
            for path in (identity, cosine):
                coefficients = [path.step_coefficient(i, steps) for i in range(steps)]
                self.assertLessEqual(max(coefficients), 1.0)
            self.assertEqual(identity.step_coefficient(steps - 1, steps), 1.0)
        raw = [cosine.raw_step_coefficient(i, 100) for i in (97, 98, 99)]
        self.assertAlmostEqual(raw[2], 1.9998, places=3)
        self.assertEqual([round(c, 4) for c in raw], [0.6662, 0.9997, 1.9998])
        self.assertEqual([identity.step_coefficient(i, 100) for i in (97, 98, 99)], [1 / 3, 0.5, 1.0])

    def test_a_fixed_target_is_reached_exactly_under_both_schedules(self) -> None:  # M10, the eq28 step
        for schedule in ("identity", "cosine"):
            for k in (5, 3):
                path = FisherRaoPath(FisherPathConfig(schedule=schedule, inference_field="eq28"))
                generator = torch.Generator().manual_seed(112)
                mask = _ones(256)
                state = path.initial_state(mask, k, torch.float64, generator=generator)
                start = state.clone()
                target = torch.softmax(torch.randn(256, k, generator=generator, dtype=torch.float64), -1)
                for index in range(100):
                    if schedule == "identity" and index == 50:
                        half = geodesic_angle(state, torch.sqrt(target))
                        whole = geodesic_angle(start, torch.sqrt(target))
                        self.assertLess(float((half - whole / 2).abs().max()), 1e-12)
                    state = path.euler_step(state, target, index / 100, 0.01, mask,
                                            coefficient=path.step_coefficient(index, 100)).state
                with self.subTest(schedule=schedule, k=k):
                    self.assertLess(float(geodesic_angle(state, torch.sqrt(target)).max()), 1e-12)


class SamplerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.path = FisherRaoPath()
        self.law = torch.tensor(SINGLE_LAW, dtype=torch.float64)

    def test_grid_and_network_input(self) -> None:
        seen = []

        def recorder(state, time):
            seen.append(float(time[0]))
            self.assertLess(float((state.sum(-1) - 1).abs().max()), 1e-6)  # the simplex image p = x**2
            return torch.zeros_like(state)

        self.path.sample(recorder, _ones(3, 2), 5, steps=8, generator=torch.Generator().manual_seed(0))
        self.assertEqual(seen, [n / 8 for n in range(8)])

    def test_reproducible_and_diagnostics_populated(self) -> None:
        mask = _ones(500, 1)
        oracle = _oracle(self.path, self.law)
        a = self.path.sample(oracle, mask, 5, steps=20, generator=torch.Generator().manual_seed(1))
        b = self.path.sample(oracle, mask, 5, steps=20, generator=torch.Generator().manual_seed(1))
        self.assertTrue(torch.equal(a.classes, b.classes) and torch.equal(a.sphere_state, b.sphere_state))
        self.assertEqual(a.decode_agreement, 1.0)
        self.assertEqual(a.max_step_coefficient, 1.0)
        self.assertEqual(a.orthant_activations, 0)
        self.assertLess(a.max_norm_error, 1e-5)
        self.assertLess(a.max_tangency_error, 1e-5)
        self.assertEqual(len(a.infeasible_by_decile), 10)
        self.assertEqual(a.init, "uniform_orthant")
        self.assertTrue(torch.equal(self.path.decode(a.sphere_state, mask), self.path.decode(a.state, mask)))

    def test_decoded_class_is_the_last_prediction(self) -> None:  # §14.3, eq28 only: its last step lands on x_hat_1
        path = FisherRaoPath(FisherPathConfig(inference_field="eq28"))
        mask = _ones(2000, 1)
        last = {}

        def noisy(state, time):
            logits = torch.randn(state.shape, generator=torch.Generator().manual_seed(int(time[0] * 1000)))
            last["logits"] = logits
            return logits

        samples = path.sample(noisy, mask, 5, steps=10, generator=torch.Generator().manual_seed(2))
        self.assertTrue(torch.equal(samples.classes, last["logits"].argmax(-1)))
        self.assertEqual(samples.decode_agreement, 1.0)

    def test_logit_clamp_is_invariant_to_a_logit_shift(self) -> None:
        # Regression guard: an elementwise clamp to [-15, 15] turns [164, 100, -50] into a 50/50
        # posterior and wrecked the trained-MLP toy (TV 0.18-0.23 against 0.074).
        logits = torch.tensor([[164.0, 100.0, -50.0, 3.0, -math.inf]])
        probabilities = self.path.sampling_probabilities(logits)
        self.assertGreater(float(probabilities[0, 0]), 1 - 1e-6)
        self.assertTrue(torch.allclose(probabilities, self.path.sampling_probabilities(logits - 500.0)))
        self.assertGreater(float(probabilities.min()), 0.0)  # e^-30 floor: never an exact vertex
        mask = _ones(500, 1)
        oracle = _oracle(self.path, self.law)
        plain = self.path.sample(oracle, mask, 5, steps=20, generator=torch.Generator().manual_seed(5))
        shifted = self.path.sample(lambda s, t: oracle(s, t) + 150.0, mask, 5, steps=20,
                                   generator=torch.Generator().manual_seed(5))
        self.assertTrue(torch.equal(plain.classes, shifted.classes))

    def test_constant_denoiser_collapses_and_an_input_sensitive_one_does_not(self) -> None:
        mask = _ones(2000, 1)

        def constant(state, time):
            return torch.tensor([0.0, 0.0, 3.0, 0.0, 0.0]).expand(state.shape)

        collapsed = self.path.sample(constant, mask, 5, steps=25, generator=torch.Generator().manual_seed(3))
        self.assertEqual(set(collapsed.classes.flatten().tolist()), {2})
        spread = self.path.sample(_oracle(self.path, self.law), mask, 5, steps=25,
                                  generator=torch.Generator().manual_seed(3))
        self.assertEqual(len(set(spread.classes.flatten().tolist())), 5)

    def test_mirrored_pair_sampling_is_bitwise_symmetric(self) -> None:
        atom_mask = torch.arange(6)[None, :] < torch.tensor([6, 4, 3])[:, None]
        pair_mask = atom_mask[:, :, None] & atom_mask[:, None, :] & ~torch.eye(6, dtype=torch.bool)
        upper = upper_pair_mask(pair_mask)
        law = torch.tensor([0.6, 0.25, 0.05, 0.05, 0.05], dtype=torch.float64)
        samples = self.path.sample(_oracle(self.path, law), upper, 5, steps=30, dtype=torch.float64,
                                   generator=torch.Generator().manual_seed(4), mirror_pairs=True)
        self.assertTrue(torch.equal(samples.sphere_state, samples.sphere_state.transpose(1, 2)))
        self.assertTrue(torch.equal(samples.classes, samples.classes.transpose(1, 2)))
        self.assertTrue(bool((samples.sphere_state[~pair_mask] == 0).all()))
        with self.assertRaises(ValueError):
            self.path.sample(_oracle(self.path, law), upper, 5, steps=2, mirror_pairs=True, fill_value=-1)


class SyntheticRecoveryTests(unittest.TestCase):
    """The exact oracle on SINGLE_LAW reproduces the §22.4 endpoint prototype within Monte-Carlo noise.

    10,000 samples (TV floor ~0.0064) to keep the suite fast; the 20,000-sample
    record is ``scripts/verify_fisher_flow.py``.  The plateau is the expected
    endpoint-parameterization bias (§10.3, R1), not a defect.
    """

    def test_single_law_endpoint_plateau(self) -> None:  # R1 belongs to the eq28 field (§28.5)
        path = FisherRaoPath(FisherPathConfig(inference_field="eq28"))
        law = torch.tensor(SINGLE_LAW, dtype=torch.float64)
        mask = _ones(10_000, 1)
        for steps, prototype in PROTOTYPE_T1_ENDPOINT.items():
            samples = path.sample(_oracle(path, law), mask, 5, steps=steps, dtype=torch.float64,
                                  generator=torch.Generator().manual_seed(0))
            generated = _frequencies(samples.classes, 5)
            tv = 0.5 * float((generated - law).abs().sum())
            with self.subTest(steps=steps):
                self.assertEqual(int((generated > 0).sum()), 5)
                self.assertLess(abs(tv - prototype), 0.012)
                self.assertEqual(samples.decode_agreement, 1.0)


if __name__ == "__main__":
    unittest.main()
