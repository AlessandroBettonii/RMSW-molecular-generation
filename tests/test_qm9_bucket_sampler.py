"""Tests for size-based QM9 index batching."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader

from data.batching.batcher import collate_molecules
from qm9_bucket_sampler import BucketBatchSampler, DEFAULT_BUCKET_SIZES


def molecule(atom_count: int) -> SimpleNamespace:
    return SimpleNamespace(atom_count=atom_count)


class Qm9BucketBatchSamplerTests(unittest.TestCase):
    def test_default_bucket_boundaries(self):
        self.assertEqual(DEFAULT_BUCKET_SIZES, (8, 16, 24, 29))

    def test_groups_indices_by_bucket_and_covers_each_index_once(self):
        molecules = [molecule(count) for count in (3, 8, 9, 16, 17, 24, 25, 29)]
        sampler = BucketBatchSampler(
            molecules,
            batch_size=3,
            bucket_sizes=(8, 16, 24, 29),
            shuffle=False,
        )

        batches = list(sampler)

        self.assertEqual(batches, [[0, 1], [2, 3], [4, 5], [6, 7]])
        self.assertEqual(sorted(index for batch in batches for index in batch), list(range(8)))
        self.assertEqual(len(sampler), len(batches))
        for batch in batches:
            self.assertLessEqual(len(batch), 3)
            bucket_ids = {self._bucket_for(molecules[index].atom_count, sampler.bucket_sizes) for index in batch}
            self.assertEqual(len(bucket_ids), 1)

    def test_batches_respect_batch_size_and_keep_bucket_remainders(self):
        molecules = [molecule(count) for count in (2, 3, 4, 10, 11, 12, 20)]
        sampler = BucketBatchSampler(
            molecules,
            batch_size=2,
            bucket_sizes=(8, 16, 24),
            shuffle=False,
        )

        batches = list(sampler)

        self.assertEqual([len(batch) for batch in batches], [2, 1, 2, 1, 1])
        self.assertEqual(len(sampler), 5)
        self.assertEqual(sorted(i for batch in batches for i in batch), list(range(7)))

    def test_drop_last_discards_each_bucket_remainder(self):
        molecules = [molecule(count) for count in (2, 3, 9, 10, 11, 20)]
        sampler = BucketBatchSampler(
            molecules,
            batch_size=2,
            bucket_sizes=(8, 16, 24),
            shuffle=False,
            drop_last=True,
        )

        batches = list(sampler)

        self.assertEqual(batches, [[0, 1], [2, 3]])
        self.assertEqual(len(sampler), 2)

    def test_shuffle_is_seeded_and_epoch_specific(self):
        molecules = [molecule(5) for _ in range(24)]
        first = BucketBatchSampler(molecules, 4, (8, 16), seed=91)
        second = BucketBatchSampler(molecules, 4, (8, 16), seed=91)

        first_epoch = list(first)
        self.assertEqual(first_epoch, list(second))
        first.set_epoch(1)
        second.set_epoch(1)
        next_epoch = list(first)
        self.assertEqual(next_epoch, list(second))
        self.assertNotEqual(first_epoch, next_epoch)

    def test_generator_can_be_used_for_shuffle(self):
        molecules = [molecule(5) for _ in range(20)]
        sampler = BucketBatchSampler(
            molecules,
            4,
            (8,),
            generator=torch.Generator().manual_seed(17),
        )

        self.assertEqual(len(list(sampler)), len(sampler))

    def test_empty_input_yields_no_batches(self):
        sampler = BucketBatchSampler([], batch_size=4)

        self.assertEqual(list(sampler), [])
        self.assertEqual(len(sampler), 0)

    def test_rejects_invalid_configuration(self):
        molecules = [molecule(3)]
        invalid_args = (
            {"batch_size": 0},
            {"batch_size": True},
            {"bucket_sizes": ()},
            {"bucket_sizes": None},
            {"bucket_sizes": 8},
            {"bucket_sizes": (8, 8)},
            {"bucket_sizes": (8, 4)},
            {"bucket_sizes": (8, 0)},
            {"bucket_sizes": (8, True)},
            {"shuffle": 1},
            {"drop_last": 0},
            {"seed": True},
            {"seed": 3, "generator": torch.Generator()},
        )
        for overrides in invalid_args:
            arguments = {"batch_size": 4}
            arguments.update(overrides)
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                BucketBatchSampler(molecules, **arguments)

    def test_rejects_invalid_atom_counts_and_counts_over_largest_bucket(self):
        for count in (0, -1, True, 1.5, None):
            with self.subTest(atom_count=count), self.assertRaisesRegex(ValueError, "atom_count"):
                BucketBatchSampler([molecule(count)], batch_size=2)

        with self.assertRaisesRegex(ValueError, "exceeding the largest bucket"):
            BucketBatchSampler([molecule(30)], batch_size=2)

    def test_epoch_validation(self):
        sampler = BucketBatchSampler([], batch_size=2, seed=1)
        for epoch in (-1, True, 1.5):
            with self.subTest(epoch=epoch), self.assertRaisesRegex(ValueError, "epoch"):
                sampler.set_epoch(epoch)

    def test_dataloader_integration_with_existing_collator(self):
        data = [self._prepared_molecule(size) for size in (2, 3, 9, 10)]
        sampler = BucketBatchSampler(
            data,
            batch_size=2,
            bucket_sizes=(8, 16),
            shuffle=False,
        )
        loader = DataLoader(data, batch_sampler=sampler, collate_fn=collate_molecules)

        batches = list(loader)

        self.assertEqual(len(batches), 2)
        self.assertEqual([batch["atom_counts"].tolist() for batch in batches], [[2, 3], [9, 10]])
        self.assertEqual([batch["coords"].shape[1] for batch in batches], [3, 10])

    @staticmethod
    def _bucket_for(atom_count: int, bucket_sizes: tuple[int, ...]) -> int:
        return next(size for size in bucket_sizes if atom_count <= size)

    @staticmethod
    def _prepared_molecule(atom_count: int) -> SimpleNamespace:
        return SimpleNamespace(
            coords=torch.zeros((atom_count, 3)),
            atom_types=torch.zeros(atom_count, dtype=torch.long),
            charges=torch.zeros(atom_count, dtype=torch.long),
            bonds=torch.zeros((atom_count, atom_count), dtype=torch.long),
            atom_mask=torch.ones(atom_count, dtype=torch.bool),
            atom_count=atom_count,
            molecule_id=None,
        )


if __name__ == "__main__":
    unittest.main()
