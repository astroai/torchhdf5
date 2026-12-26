"""Times torchhdf5 against h5py on the real files: python bench/run.py FOLDER [WORD]...

Each question is asked in turns, so that a slow moment of the machine hits both. The files are in the page cache.
The shared harness of the project compares more libraries, and also files that are not in the cache.
"""

import argparse
import statistics
import time
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import torch

import torchhdf5 as h5

QUESTIONS = {}


def question(function):
    QUESTIONS[function.__name__] = function
    return function


def rows(length, count, seed=0):
    return np.random.default_rng(seed).integers(0, length, count)


def whole(name, path):
    def ask(folder):
        ours, theirs = h5.File(folder / name, cache=False), h5py.File(folder / name, rdcc_nbytes=0)
        a, b = ours[path], theirs[path]
        return {
            "torchhdf5": lambda: a[...],
            "torchhdf5, 1 thread": lambda: a.read(threads=1),
            "h5py": lambda: torch.from_numpy(b[...]),
        }

    return ask


for title, name, path in [
    ("whole gzip shuffle int16 image", "goes16.nc", "CMI"),
    ("whole gzip float64 series", "ligo.hdf5", "strain/Strain"),
    ("whole gzip shuffle int32", "pbmc_10k_raw.h5", "matrix/data"),
    ("whole gzip shuffle int64", "pbmc_10k_raw.h5", "matrix/indices"),
    ("whole contiguous float32", "fashion-mnist.hdf5", "train"),
    ("whole gzip shuffle float32 grid", "oisst.nc", "sst"),
]:
    QUESTIONS[title] = whole(name, path)


@question
def whole_table_blosc(folder):
    a, b = h5.File(folder / "toptag.h5", cache=False)["table/table"], h5py.File(folder / "toptag.h5")["table/table"]
    return {
        "torchhdf5": lambda: a["values_block_0"],
        "torchhdf5, 1 thread": lambda: a.read("values_block_0", threads=1),
        "h5py": lambda: torch.from_numpy(b["values_block_0"]),
    }


def boxes(name, path, size, count=100):
    def ask(folder):
        a, b = h5.File(folder / name)[path], h5py.File(folder / name)[path]
        starts = np.stack(
            [rows(max(1, length - side), count, i) for i, (length, side) in enumerate(zip(b.shape, size))], 1
        )
        keys = [tuple(slice(s, s + n) for s, n in zip(start, size)) for start in starts.tolist()]

        def fresh():
            return h5.File(folder / name, cache=False)[path]

        c = fresh()
        return {
            "torchhdf5, one by one": lambda: [c[key] for key in keys],
            "torchhdf5, crops": lambda: c.crops(starts, size),
            "torchhdf5, crops, 1 thread": lambda: c.crops(starts, size, threads=1),
            "torchhdf5, cache": lambda: [a[key] for key in keys],
            "h5py": lambda: torch.from_numpy(np.stack([b[key] for key in keys])),
        }

    return ask


QUESTIONS["100 boxes of 64 x 64, gzip"] = boxes("goes16.nc", "CMI", (64, 64))
QUESTIONS["100 pieces of 4096, gzip"] = boxes("ligo.hdf5", "strain/Strain", (4096,))
QUESTIONS["100 rows, contiguous"] = boxes("fashion-mnist.hdf5", "train", (1, 784))


@question
def batch_of_256_rows_contiguous(folder):
    a, b = h5.File(folder / "fashion-mnist.hdf5")["train"], h5py.File(folder / "fashion-mnist.hdf5")["train"]
    some = rows(len(b), 256)
    order = np.unique(some)
    return {
        "torchhdf5": lambda: a[some],
        "torchhdf5, 1 thread": lambda: a.read(some, threads=1),
        "h5py, sorted list": lambda: torch.from_numpy(b[order]),
        "h5py, one by one": lambda: torch.from_numpy(np.stack([b[i] for i in some])),
    }


@question
def batch_of_256_rows_table_blosc(folder):
    a, b = h5.File(folder / "toptag.h5")["table/table"], h5py.File(folder / "toptag.h5")["table/table"]
    some = rows(len(b), 256)
    order = np.unique(some)
    return {
        "torchhdf5": lambda: a["values_block_0", some],
        "h5py, sorted list": lambda: torch.from_numpy(b[order]["values_block_0"]),
    }


@question
def open_and_read_one_number(folder):
    path = folder / "goes16.nc"
    return {
        "torchhdf5": lambda: h5.File(path)["CMI"][5000, 5000],
        "h5py": lambda: h5py.File(path)["CMI"][5000, 5000],
    }


def everything(name):
    def ask(folder):
        path = folder / name

        def theirs():
            found = []

            def visit(_, thing):
                if isinstance(thing, h5py.Dataset):
                    value = thing[...]
                    found.append(torch.from_numpy(value) if value.dtype.kind in "iuf" else value)

            with h5py.File(path) as file:
                file.visititems(visit)
            return found

        def ours():
            return [thing[...] for _, thing in h5.File(path).walk() if isinstance(thing, h5.Dataset)]

        return {"torchhdf5": ours, "h5py": theirs}

    return ask


QUESTIONS["all weights of a network"] = everything("mobilenet.h5")
QUESTIONS["all episodes of a robot"] = everything("robomimic.hdf5")
QUESTIONS["all signals of a nerve cell"] = everything("patchclamp.nwb")


@question
def names_and_attributes(folder):
    path = folder / "neuropixels.nwb"

    def theirs():
        found = []
        with h5py.File(path) as file:
            file.visititems(lambda name, o: found.append((name, dict(o.attrs))))
        return found

    return {"torchhdf5": lambda: [(name, o.attrs.items()) for name, o in h5.File(path).walk()], "h5py": theirs}


@question
def a_million_names(folder):
    a, b = (kind.File(folder / "pbmc_10k_raw.h5")["matrix/barcodes"] for kind in (h5, h5py))
    return {"torchhdf5": lambda: a[:1_000_000], "h5py": lambda: b.asstr()[:1_000_000].tolist()}


def measure(answers, seconds):
    times = {name: [] for name in answers}
    end = time.perf_counter() + seconds
    while time.perf_counter() < end or min(map(len, times.values())) < 2:
        for name, answer in answers.items():
            start = time.perf_counter()
            answer()
            times[name].append(time.perf_counter() - start)
    return {name: statistics.median(some[1:]) for name, some in times.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("words", nargs="*", help="only questions with one of these words")
    parser.add_argument("--seconds", type=float, default=2.0, help="for each question")
    options = parser.parse_args()
    for title, ask in QUESTIONS.items():
        title = title.replace("_", " ")
        if options.words and not any(word in title for word in options.words):
            continue
        times = measure(ask(options.folder), options.seconds)
        theirs = min(value for name, value in times.items() if name.startswith("h5py"))
        print(title)
        for name, value in times.items():
            print(f"    {name:28} {value * 1e3:10.3f} ms   {theirs / value:7.2f} x", flush=True)


if __name__ == "__main__":
    main()
