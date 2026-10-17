"""Group QM9 molecule indices into batches with similar atom counts."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Iterator, Optional, TYPE_CHECKING

import torch
from torch.utils.data import Sampler

from qm9_preprocessing import PreparedMolecule


DEFAULT_BUCKET_SIZES = (8, 16, 24, 29)


# --------------------------------------------
# Classe 3.2 (after Preprocessing)
# --------------------------------------------

class BucketBatchSampler(Sampler[list[int]]):
    """Yield batches of indices grouped by configured atom-count buckets."""

    def __init__(
        self,
        molecules: list[PreparedMolecule],
        batch_size: int, 
        bucket_sizes: list[int] = DEFAULT_BUCKET_SIZES,
        *,
        shuffle: bool = True,
        drop_last: bool = False, # Whether to discard incomplete batches
        seed: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
    ):
        if not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
        if not isinstance(shuffle, bool):
            raise ValueError(f"shuffle must be a bool, got {type(shuffle).__name__}")
        if not isinstance(drop_last, bool):
            raise ValueError(f"drop_last must be a bool, got {type(drop_last).__name__}")
        if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool)):
            raise ValueError(f"seed must be an integer, got {seed!r}")
        if generator is not None and not isinstance(generator, torch.Generator):
            raise ValueError("generator must be a torch.Generator")
        if seed is not None and generator is not None:
            raise ValueError("provide either seed or generator, not both")


        self.batch_size = batch_size
        self.bucket_sizes = tuple(bucket_sizes)
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed
        self.generator = generator
        # if seed is provided
        self.epoch = 0

        buckets: list[list[int]] = [[] for _ in self.bucket_sizes]
        for index, molecule in enumerate(molecules):
            atom_count = getattr(molecule, "atom_count", None)
            bucket_index = next(
                bucket_index
                for bucket_index, limit in enumerate(self.bucket_sizes)
                if atom_count <= limit
            )
            buckets[bucket_index].append(index)
        self._buckets = tuple(tuple(indices) for indices in buckets)


    def set_epoch(self, epoch: int) -> None:
        """Set the epoch used to derive a deterministic shuffle from ``seed``."""
        if not isinstance(epoch, int) or isinstance(epoch, bool) or epoch < 0:
            raise ValueError(f"epoch must be a non-negative integer, got {epoch!r}")
        self.epoch = epoch
        

    # generate the batches 
    def __iter__(self) -> Iterator[list[int]]:
        generator = self.generator
        if self.seed is not None:
            generator = torch.Generator()
            generator.manual_seed(self.seed + self.epoch)

        # process each bucket independently, shuffling the indices within each bucket
        batches: list[list[int]] = []
        for bucket in self._buckets:
            indices = list(bucket)
            if self.shuffle and indices:
                order = torch.randperm(len(indices), generator=generator).tolist()
                indices = [indices[position] for position in order]

            for start in range(0, len(indices), self.batch_size):
                batch = indices[start : start + self.batch_size]
                if len(batch) < self.batch_size and self.drop_last:
                    continue
                batches.append(batch)

        if self.shuffle and batches:
            order = torch.randperm(len(batches), generator=generator).tolist()
            batches = [batches[position] for position in order]
        yield from batches


    def __len__(self) -> int:
        counts = (len(bucket) for bucket in self._buckets)
        if self.drop_last:
            return sum(count // self.batch_size for count in counts)
        return sum(
            (count + self.batch_size - 1) // self.batch_size
            for count in counts
        )
