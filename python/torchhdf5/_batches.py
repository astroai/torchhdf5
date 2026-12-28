"""One epoch of training, quick also with files whose rows are packed together."""

import random
import sys
from array import array
from concurrent.futures import ThreadPoolExecutor
from itertools import islice

from ._native import _shuffle

Base, get_worker_info = object, lambda: None
if "torch" in sys.modules:
    # The `DataLoader` of PyTorch goes through objects of this class one after the other.
    from torch.utils.data import IterableDataset as Base
    from torch.utils.data import get_worker_info

# Datasets without chunks are read in pieces of about this many bytes, so that a slow disk has less to look for.
PIECE = 256 << 10


class Batches(Base):
    """All samples once, in batches: each is what `samples[numbers]` gives.

    A file is packed in chunks of many rows. To read 64 random rows, 64 chunks have to be unpacked, and nearly all of that
    is thrown away. So this takes random chunks, as many as fit into half of the `buffer`, reads all of their rows at once
    and in random order, and hands them out in batches. Meanwhile it reads the next ones. So rows that are close to each
    other in the file come closer to each other than by pure chance. If that matters, such as with a file that is sorted by
    its labels, take a larger `buffer`, which is in bytes.

    `seed` is a number that says in which order they come, so take another one for each epoch. Without `shuffle`, they
    come in the order of the file. With `drop_last`, the last batch is left out if it is not full. `start` leaves out so
    many batches at the beginning, to go on after a break with the same seed.

    `share` is for several processes that train one model: `(rank, world_size)`. All of them get the same number of
    batches, and no sample comes twice.

    If the `transform` of the samples takes long, a loader can do this in several processes. Then each of them reads chunks
    of its own:

    >>> loader = torch.utils.data.DataLoader(samples.batches(64), batch_size=None, num_workers=4)
    """

    def __init__(
        self, samples, size, *, shuffle=True, seed=0, drop_last=False, start=0, share=(0, 1), buffer=256 << 20
    ):
        rank, world = share
        if size < 1 or start < 0 or not 0 <= rank < world:
            raise ValueError("a batch has at least one sample, start is not negative, and share is (rank, world_size)")
        self.samples, self.size, self.start = samples, size, start
        self.drop_last = drop_last or world > 1
        self.random = random.Random(seed) if shuffle else None
        spans = samples._spans(PIECE)
        if self.random:
            self.random.shuffle(spans)
        own = sum(end - start for start, end in spans) // world
        self.count = own // size if self.drop_last else -(-own // size)
        self.spans = cut(spans, rank * own, min(own, self.count * size))
        self.most = max(size, buffer // 2 // max(1, samples._bytes()))
        self.seed = seed

    def __len__(self):
        return max(0, self.count - self.start)

    def _pools(self, spans, seed):
        """Numbers of samples that are read at once. Each has whole batches, apart from the last one."""
        mix = random.Random(seed) if self.random else None
        numbers = array("q")
        for start, end in spans:
            numbers.extend(range(start, end))
            while len(numbers) >= self.most + self.size:
                # What is over comes from the end of the last chunk, which is likely to be kept until the next pool.
                now = self.most // self.size * self.size
                pool, numbers = numbers[:now], numbers[now:]
                if mix:
                    _shuffle(pool, mix.getrandbits(64))
                yield pool
        if numbers:
            if mix:
                _shuffle(numbers, mix.getrandbits(64))
            yield numbers

    def __iter__(self):
        spans, seed, start = self.spans, f"{self.seed} pools", self.start
        if worker := get_worker_info():
            # The loader takes one batch of each worker in turn. So worker `i` of `n` has every nth batch, and after a break
            # the first worker is the one whose turn it is.
            number = (worker.id + start) % worker.num_workers
            each, more = divmod(self.count, worker.num_workers)
            before, count = number * each + min(number, more), each + (number < more)
            spans, seed = cut(spans, before * self.size, count * self.size), f"{seed} {number}"
            start = -((number - start) // worker.num_workers)
        return self._read(self._pools(spans, seed), start)

    def _read(self, pools, skip):
        def pieces():
            nonlocal skip
            for pool in pools:
                here = min(skip, -(-len(pool) // self.size))
                skip -= here
                if pool := pool[here * self.size :]:
                    yield pool

        read = self.samples._read
        transform = self.samples.transform
        with ThreadPoolExecutor(1) as thread:
            wanted = pieces()
            later = [(thread.submit(read, pool), len(pool)) for pool in islice(wanted, 1)]
            try:
                while later:
                    values, length = later.pop()
                    values = values.result()
                    later = [(thread.submit(read, pool), len(pool)) for pool in islice(wanted, 1)]
                    for start in range(0, length, self.size):
                        batch = {name: part(value, start, start + self.size) for name, value in values.items()}
                        yield batch if transform is None else transform(batch)
            finally:
                for value, _ in later:
                    value.cancel()


def cut(spans, first, count):
    """So many numbers of these spans, from the one at `first` on."""
    kept = []
    for start, end in spans:
        length = end - start
        start, end = start + max(0, first), min(end, start + first + count)
        first -= length
        if start < end:
            kept.append((start, end))
    return kept


def part(value, start, end):
    """Some rows, mostly without a copy."""
    if isinstance(value, dict):
        return {name: part(one, start, end) for name, one in value.items()}
    return value[start:end]
