"""Geometry statistics for untyped 3D point clouds (Phase 2 evaluation).

All functions take padded coordinates ``[B,N,3]`` and a boolean ``atom_mask``
``[B,N]``.  Callers pass coordinates in the source units (assumed Å, i.e.
normalized model output multiplied by ``COORD_SCALE``); nothing here rescales.

These are point-cloud checks only.  Passing them says the generated geometry
resembles QM9 geometry; it says nothing about chemical validity.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import numpy as np
import torch
from scipy.stats import wasserstein_distance


@dataclass(frozen=True)
class GeometryCheckConfig:
    """Named, predeclared geometry checks.  Distances in Å."""

    centering_tolerance: float = 1e-3
    # Closest QM9 pair is an O-H / N-H bond (~0.96-1.01 Å); anything well below
    # that is two atoms collapsing onto each other.
    min_pair_distance: float = 0.7
    # Every QM9 atom has a bonded neighbour within ~1.6 Å; an atom with no other
    # atom within this radius is isolated.
    max_nearest_neighbour_distance: float = 2.0
    # Histogram support for the pair/nearest-neighbour distributions.
    histogram_max_distance: float = 12.0
    histogram_bin_width: float = 0.05

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.min_pair_distance >= self.max_nearest_neighbour_distance:
            raise ValueError("min_pair_distance must be below max_nearest_neighbour_distance")


def _validate(coords: torch.Tensor, atom_mask: torch.Tensor) -> None:
    if coords.ndim != 3 or coords.shape[-1] != 3:
        raise ValueError("coords must have shape [B,N,3]")
    if atom_mask.shape != coords.shape[:2] or atom_mask.dtype != torch.bool:
        raise ValueError("atom_mask must be bool with shape [B,N]")
    if bool((atom_mask.sum(dim=1) < 1).any()):
        raise ValueError("every molecule needs at least one real atom")


def _pair_distances(coords: torch.Tensor, atom_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return dense distances ``[B,N,N]`` and the mask of distinct real pairs."""
    coords = coords.double()
    distances = torch.cdist(coords, coords)
    n = coords.shape[1]
    pair_mask = atom_mask[:, :, None] & atom_mask[:, None, :]
    pair_mask &= ~torch.eye(n, dtype=torch.bool, device=coords.device)[None]
    return distances, pair_mask


def finite_molecule_mask(coords: torch.Tensor, atom_mask: torch.Tensor) -> torch.Tensor:
    """``[B]`` bool: every real-atom coordinate of the molecule is finite."""
    _validate(coords, atom_mask)
    finite = torch.isfinite(coords).all(dim=-1) | ~atom_mask
    return finite.all(dim=1)


def center_residual(coords: torch.Tensor, atom_mask: torch.Tensor) -> torch.Tensor:
    """``[B]`` norm of the real-atom centroid (0 for a centered cloud)."""
    _validate(coords, atom_mask)
    mask = atom_mask.unsqueeze(-1).to(torch.float64)
    centroid = (coords.double() * mask).sum(dim=1) / mask.sum(dim=1)
    return centroid.norm(dim=-1)


def radius_of_gyration(coords: torch.Tensor, atom_mask: torch.Tensor) -> torch.Tensor:
    """``[B]`` unweighted radius of gyration about the real-atom centroid."""
    _validate(coords, atom_mask)
    mask = atom_mask.unsqueeze(-1).to(torch.float64)
    coords = coords.double() * mask
    count = mask.sum(dim=1)
    centroid = coords.sum(dim=1) / count
    squared = ((coords - centroid[:, None, :]) * mask).square().sum(dim=(1, 2))
    return torch.sqrt(squared / count.squeeze(-1))


def pair_distance_values(coords: torch.Tensor, atom_mask: torch.Tensor) -> torch.Tensor:
    """Flat distances over unordered real pairs ``i < j`` (each pair once)."""
    _validate(coords, atom_mask)
    distances, pair_mask = _pair_distances(coords, atom_mask)
    upper = torch.triu(torch.ones_like(pair_mask[0]), diagonal=1)[None]
    return distances[pair_mask & upper]


def nearest_neighbour_distances(coords: torch.Tensor, atom_mask: torch.Tensor) -> torch.Tensor:
    """Flat distance from each real atom to its closest other real atom.

    Molecules with a single atom have no neighbour and contribute nothing.
    """
    _validate(coords, atom_mask)
    distances, pair_mask = _pair_distances(coords, atom_mask)
    distances = distances.masked_fill(~pair_mask, math.inf)
    nearest = distances.min(dim=2).values
    has_neighbour = atom_mask & (atom_mask.sum(dim=1, keepdim=True) > 1)
    return nearest[has_neighbour]


def molecule_min_pair_distance(coords: torch.Tensor, atom_mask: torch.Tensor) -> torch.Tensor:
    """``[B]`` smallest real-pair distance (``inf`` for one-atom molecules)."""
    _validate(coords, atom_mask)
    distances, pair_mask = _pair_distances(coords, atom_mask)
    return distances.masked_fill(~pair_mask, math.inf).flatten(1).min(dim=1).values


def molecule_max_nearest_neighbour(coords: torch.Tensor, atom_mask: torch.Tensor) -> torch.Tensor:
    """``[B]`` largest nearest-neighbour distance (0 for one-atom molecules)."""
    _validate(coords, atom_mask)
    distances, pair_mask = _pair_distances(coords, atom_mask)
    nearest = distances.masked_fill(~pair_mask, math.inf).min(dim=2).values
    nearest = nearest.masked_fill(~atom_mask | torch.isinf(nearest), 0.0)
    return nearest.max(dim=1).values


def _summary(values: np.ndarray) -> dict[str, float | int]:
    if values.size == 0:
        return {"n": 0}
    q = np.quantile(values, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    return {
        "n": int(values.size),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "min": float(values.min()),
        "q01": float(q[0]), "q05": float(q[1]), "q25": float(q[2]), "median": float(q[3]),
        "q75": float(q[4]), "q95": float(q[5]), "q99": float(q[6]),
        "max": float(values.max()),
    }


def _histogram(values: np.ndarray, config: GeometryCheckConfig) -> dict[str, Any]:
    edges = np.arange(0.0, config.histogram_max_distance + config.histogram_bin_width / 2,
                      config.histogram_bin_width)
    counts, _ = np.histogram(values, bins=edges)
    return {
        "bin_edges": edges.round(6).tolist(),
        "counts": counts.tolist(),
        "overflow": int((values >= edges[-1]).sum()),
    }


def point_cloud_statistics(
    coords: torch.Tensor,
    atom_mask: torch.Tensor,
    config: GeometryCheckConfig | None = None,
    *,
    keep_raw: bool = True,
) -> dict[str, Any]:
    """Summaries, histograms and check pass rates for one set of point clouds.

    Statistics other than the finite rate are computed on finite molecules
    only; the number excluded is reported, never silently dropped.  With
    ``keep_raw`` the flat value arrays are returned under ``"_raw"`` for
    distribution comparisons (strip them before serializing).
    """
    config = config or GeometryCheckConfig()
    _validate(coords, atom_mask)
    coords = coords.detach().cpu()
    atom_mask = atom_mask.detach().cpu()
    attempted = int(coords.shape[0])

    finite = finite_molecule_mask(coords, atom_mask)
    coords_f, mask_f = coords[finite], atom_mask[finite]
    counts = mask_f.sum(dim=1)
    report: dict[str, Any] = {
        "attempted": attempted,
        "finite": int(finite.sum()),
        "finite_rate": float(finite.float().mean()),
    }
    if coords_f.shape[0] == 0:
        report["checks"] = {"all_pass_rate": 0.0}
        return report

    residual = center_residual(coords_f, mask_f).numpy()
    rg = radius_of_gyration(coords_f, mask_f).numpy()
    pairs = pair_distance_values(coords_f, mask_f).numpy()
    nn_values = nearest_neighbour_distances(coords_f, mask_f).numpy()
    min_pair = molecule_min_pair_distance(coords_f, mask_f).numpy()
    max_nn = molecule_max_nearest_neighbour(coords_f, mask_f).numpy()
    max_abs = coords_f.abs().masked_fill(~mask_f.unsqueeze(-1), 0).amax(dim=(1, 2)).numpy()

    centered_ok = residual <= config.centering_tolerance
    no_overlap = min_pair >= config.min_pair_distance
    no_isolated = max_nn <= config.max_nearest_neighbour_distance
    # Pass rates use `attempted` so non-finite molecules count as failures.
    checks = {
        "finite_rate": report["finite_rate"],
        "centered_rate": float(centered_ok.sum() / attempted),
        "no_overlap_rate": float(no_overlap.sum() / attempted),
        "no_isolated_atom_rate": float(no_isolated.sum() / attempted),
        "all_pass_rate": float((centered_ok & no_overlap & no_isolated).sum() / attempted),
        "atoms_below_min_distance_fraction": float((nn_values < config.min_pair_distance).mean())
        if nn_values.size else 0.0,
        "atoms_isolated_fraction": float((nn_values > config.max_nearest_neighbour_distance).mean())
        if nn_values.size else 0.0,
    }

    rg_by_count = {}
    for count in sorted(set(counts.tolist())):
        values = rg[(counts == count).numpy()]
        rg_by_count[str(count)] = {"n": int(values.size), "mean": float(values.mean()),
                                   "std": float(values.std())}

    report.update({
        "config": asdict(config),
        "checks": checks,
        "center_residual": _summary(residual),
        "max_abs_coordinate": _summary(max_abs),
        "radius_of_gyration": _summary(rg),
        "radius_of_gyration_by_count": rg_by_count,
        "pair_distance": _summary(pairs),
        "nearest_neighbour_distance": _summary(nn_values),
        "pair_distance_histogram": _histogram(pairs, config),
        "nearest_neighbour_histogram": _histogram(nn_values, config),
    })
    if keep_raw:
        report["_raw"] = {"rg": rg, "pairs": pairs, "nearest": nn_values, "counts": counts.numpy()}
    return report


def compare_to_reference(generated: dict[str, Any], reference: dict[str, Any]) -> dict[str, Any]:
    """Distribution distances between two ``point_cloud_statistics`` results.

    Both must have been computed with ``keep_raw=True``.  Uses 1-Wasserstein
    distance (Å) and total-variation distance between normalized histograms.
    Radius of gyration is also compared per atom count, because Rg grows with
    size and a count mismatch alone would otherwise shift the pooled value.
    """
    if "_raw" not in generated or "_raw" not in reference:
        raise ValueError("both reports need keep_raw=True")
    gen, ref = generated["_raw"], reference["_raw"]
    result: dict[str, Any] = {}
    for key, hist_key in (("pairs", "pair_distance_histogram"), ("nearest", "nearest_neighbour_histogram")):
        name = "pair_distance" if key == "pairs" else "nearest_neighbour_distance"
        if gen[key].size == 0 or ref[key].size == 0:
            result[name] = {"wasserstein_1": None, "total_variation": None}
            continue
        g = np.asarray(generated[hist_key]["counts"], dtype=np.float64)
        r = np.asarray(reference[hist_key]["counts"], dtype=np.float64)
        g = np.append(g, generated[hist_key]["overflow"])
        r = np.append(r, reference[hist_key]["overflow"])
        result[name] = {
            "wasserstein_1": float(wasserstein_distance(gen[key], ref[key])),
            "total_variation": float(0.5 * np.abs(g / g.sum() - r / r.sum()).sum()),
            "mean_difference": float(gen[key].mean() - ref[key].mean()),
        }
    result["radius_of_gyration"] = {
        "wasserstein_1": float(wasserstein_distance(gen["rg"], ref["rg"])),
        "mean_difference": float(gen["rg"].mean() - ref["rg"].mean()),
    }
    # Per-count Rg: mean difference weighted by the generated count frequency.
    per_count, weighted, total = {}, 0.0, 0
    for count in sorted(set(gen["counts"].tolist()) & set(ref["counts"].tolist())):
        g = gen["rg"][gen["counts"] == count]
        r = ref["rg"][ref["counts"] == count]
        diff = float(g.mean() - r.mean())
        per_count[str(count)] = {"generated_mean": float(g.mean()), "reference_mean": float(r.mean()),
                                 "difference": diff, "n_generated": int(g.size), "n_reference": int(r.size)}
        weighted += abs(diff) * g.size
        total += g.size
    result["radius_of_gyration_by_count"] = per_count
    result["radius_of_gyration_count_weighted_abs_difference"] = weighted / total if total else None
    return result


def strip_raw(report: dict[str, Any]) -> dict[str, Any]:
    """Copy of a report without the non-serializable ``_raw`` arrays."""
    return {key: value for key, value in report.items() if key != "_raw"}


__all__ = [
    "GeometryCheckConfig",
    "center_residual",
    "compare_to_reference",
    "finite_molecule_mask",
    "molecule_max_nearest_neighbour",
    "molecule_min_pair_distance",
    "nearest_neighbour_distances",
    "pair_distance_values",
    "point_cloud_statistics",
    "radius_of_gyration",
    "strip_raw",
]
