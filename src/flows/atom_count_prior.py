"""Empirical atom-count prior for unconditional sampling.

Per the implementation plan, generated atom counts are drawn from the
empirical count distribution of the **training split only**.  The prior is a
separate object so a learned count model can later replace it behind the same
``sample(num, generator)`` call.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class EmpiricalCountPrior:
    """Categorical distribution over atom counts ``0..max_count``.

    ``frequencies[k]`` is the number of training molecules with ``k`` atoms.
    """

    frequencies: torch.Tensor
    source: str = "train"

    def __post_init__(self) -> None:
        freq = self.frequencies
        if freq.ndim != 1 or freq.numel() < 2 or freq.dtype not in (torch.int32, torch.int64):
            raise ValueError("frequencies must be a 1-D integer tensor covering counts 0..max")
        if bool((freq < 0).any()) or int(freq[1:].sum()) == 0 or int(freq[0]) != 0:
            raise ValueError("frequencies must be non-negative, with no zero-atom molecules")

    @classmethod
    def from_counts(cls, counts: Iterable[int], source: str = "train") -> "EmpiricalCountPrior":
        values = torch.as_tensor(list(counts), dtype=torch.long)
        if values.numel() == 0 or bool((values < 1).any()):
            raise ValueError("counts must be non-empty and positive")
        return cls(torch.bincount(values), source=source)

    @property
    def max_count(self) -> int:
        return int(self.frequencies.numel() - 1)

    @property
    def probabilities(self) -> torch.Tensor:
        freq = self.frequencies.to(torch.float64)
        return freq / freq.sum()

    def sample(self, num_samples: int, generator: torch.Generator | None = None) -> torch.Tensor:
        """Draw ``num_samples`` counts on CPU as ``int64``."""
        if num_samples < 1:
            raise ValueError("num_samples must be positive")
        return torch.multinomial(self.probabilities, num_samples, replacement=True, generator=generator)

    def to_dict(self) -> dict[str, object]:
        return {"source": self.source, "frequencies": self.frequencies.tolist()}

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "EmpiricalCountPrior":
        return cls(torch.tensor(data["frequencies"], dtype=torch.long), source=str(data["source"]))


__all__ = ["EmpiricalCountPrior"]
