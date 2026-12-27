"""Long arrays without filters. Whoever reads one again gets it from pages of the file that the system shows, once the
tensor has memory that was used before. So everything here is read more than once.
"""

import os
import subprocess
import sys
import textwrap
import threading

import h5py
import numpy as np
import pytest

import torchhdf5 as h5

MEGABYTES = 80  # enough for four threads


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("dtype", ["<f4", ">f8", ">i2", "<c8", "?", "u1"])
def test_long_arrays(tmp_path, dtype, threads):
    count = (MEGABYTES << 20) // np.dtype(dtype).itemsize
    values = np.arange(count, dtype="u4") * 2_654_435_761
    values = (values % 251 > 100 if dtype == "?" else values % 30_011).astype(dtype)
    with h5py.File(tmp_path / "file.h5", "w") as file:
        file.attrs["odd"] = np.bytes_(b"x" * 13)
        file["short"] = values[:7]
        file["x"] = values
    data = h5.File(tmp_path / "file.h5")["x"]
    for where in (slice(None), slice(0, count - 1), slice(12_345, None)):
        for _ in range(3):
            found = data.read(where, threads=threads).numpy()
            assert np.array_equal(found, values[where])
            del found


@pytest.mark.parametrize("threads", [1, 2])
@pytest.mark.parametrize("side", [700, 1200, 1800])
def test_elements_as_large_as_a_piece(tmp_path, side, threads):
    """Elements of an array type with 2, 5 and 12 MB."""
    values = np.arange(9 * side * side, dtype="<f4").reshape(9, side, side)
    with h5py.File(tmp_path / "file.h5", "w") as file:
        file.create_dataset("x", (9,), np.dtype(("<f4", (side, side))))[...] = values
    data = h5.File(tmp_path / "file.h5")["x"]
    for _ in range(3):
        found = data.read(threads=threads).numpy()
        assert np.array_equal(found, values)
        del found


def test_a_file_that_ends_meanwhile(tmp_path):
    """Another program cuts the file off again and again. Each answer is right or an error, and the process goes on. The
    system gives zeros to some reads, and says nothing.
    """
    path = tmp_path / "file.h5"
    values = np.arange(4 << 20, dtype="<i8") + 1
    with h5py.File(path, "w") as file:
        file["x"] = values
    program = f"""
        import sys, numpy, torchhdf5 as h5
        data, right, wrong = h5.File({str(path)!r})["x"], 0, 0
        values = numpy.arange(4 << 20) + 1
        print("ready", flush=True)
        for _ in sys.stdin:
            try:
                found = data.read(threads=1).numpy()
            except OSError:
                wrong += 1
            else:
                assert numpy.array_equal(found, values)
                right += 1
                del found
            print("next", flush=True)
        print(right, wrong)
    """
    reader = [sys.executable, "-c", textwrap.dedent(program)]
    dice, whole = np.random.default_rng(0), os.path.getsize(path)
    with subprocess.Popen(reader, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as process:
        assert process.stdout.readline() == "ready\n"
        for number in range(60):
            cut = threading.Timer(dice.uniform(0, 0.008), os.truncate, (path, int(dice.integers(4096, whole))))
            if number % 4:
                cut.start()
            process.stdin.write("\n")
            process.stdin.flush()
            assert process.stdout.readline() == "next\n"
            if number % 4:
                cut.join()
            with h5py.File(tmp_path / "again.h5", "w") as file:
                file["x"] = values
            with open(tmp_path / "again.h5", "rb") as source, open(path, "r+b") as target:
                target.write(source.read())
        rest, _ = process.communicate()
    right, wrong = map(int, rest.split())
    assert process.returncode == 0
    assert right >= 15 and wrong > 0, (right, wrong)
