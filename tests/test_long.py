"""Long arrays without filters. Whoever reads one again gets it from pages of the file that the system shows, once the
tensor has memory that was used before. So everything here is read more than once.
"""

import os
import subprocess
import sys
import textwrap
import threading
import time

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


@pytest.mark.parametrize("dtype", ["<f4", ">i2"])
def test_many_rows(tmp_path, dtype):
    """Rows of 5 kB in any order, as one thread reads them for an epoch."""
    width = 5000 // np.dtype(dtype).itemsize
    values = (np.arange(5000 * width, dtype="u4") * 2_654_435_761 % 30_011).astype(dtype).reshape(-1, width)
    with h5py.File(tmp_path / "file.h5", "w") as file:
        file.attrs["odd"] = np.bytes_(b"x" * 13)
        file["short"] = values[0, :7]
        file["flat"] = values
        file.create_dataset("chunks", data=values, chunks=(1000, values.shape[1]))
        file.create_dataset("wide", data=values, chunks=(1500, values.shape[1] - 5))
    file = h5.File(tmp_path / "file.h5")
    dice, count = np.random.default_rng(0), len(values)
    most, half = dice.permutation(count)[: count // 4 * 3], dice.permutation(count)[: count // 2]
    twice = dice.integers(0, count, count)
    columns = dice.permutation(width)
    some = [most, half, twice, (slice(None), slice(None, -1)), (most, slice(3, None)), (slice(None), slice(1, None, 2))]
    some += [(slice(count // 2), columns), (slice(count // 2), dice.integers(0, width, 2 * width))]
    for name in "flat", "chunks", "wide":
        for where in some:
            assert np.array_equal(file[name].read(where, threads=1).numpy(), values[where]), (name, where)


@pytest.mark.parametrize("rows", [False, True])
def test_a_file_that_ends_meanwhile(tmp_path, rows):
    """Another program cuts the file off again and again. Each answer is right or an error, and the process goes on. The
    system gives zeros to some reads, and says nothing.
    """
    path = tmp_path / "file.h5"
    values = np.arange(4 << 20, dtype="<i8") + 1
    if rows:
        values = values.reshape(-1, 512)
    with h5py.File(path, "w") as file:
        file["x"] = values
    program = f"""
        import sys, numpy, torchhdf5 as h5
        data, right, wrong = h5.File({str(path)!r})["x"], 0, 0
        values, where = numpy.arange(4 << 20) + 1, ...
        if {rows}:
            where = numpy.random.default_rng(0).permutation(8192)[:7000]
            values = values.reshape(-1, 512)[where]
        print("ready", flush=True)
        for _ in sys.stdin:
            try:
                found = data.read(where, threads=1).numpy()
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


def test_a_file_that_is_cut_off_and_whole_again_at_once(tmp_path):
    """The same program puts the end of the file back right after it has cut it off, so its length is what it was."""
    path, size, small = tmp_path / "file.h5", 1 << 20, 20_000
    values, names = np.arange(size, dtype="<i4") + 1, [f"name {i} {'x' * 200}" for i in range(2000)]
    with h5py.File(path, "w", libver="latest") as file:
        file.create_dataset("chunks", data=values, chunks=(size // 16,), compression="lzf")
        file.create_group("group", track_order=True).attrs["values"] = values[:small]
        file["names"] = names
        file["plain"] = values
    program = f"""
        import random, sys, time
        whole, dice, begin = open({str(path)!r}, "rb").read(), random.Random(0), time.monotonic()
        with open({str(path)!r}, "r+b", buffering=0) as file:
            print("ready", flush=True)
            while True:
                place = dice.randrange(len(whole) - (5 << 20), len(whole))
                file.truncate(place)
                file.seek(place)
                file.write(whole[place:])
                # Few reads get through without a longer rest now and then, which gets longer and longer for a busy computer.
                rest = 0.03 * max(1, 10 * (time.monotonic() - begin - 5))
                time.sleep(dice.choice([3e-5] * 20 + [rest]))
    """
    whole, right = path.read_bytes(), {"plain": 0, "chunks": 0, "again": 0, "names": 0, "values": 0}
    kept = h5.File(path)
    ways = {
        "plain": lambda: np.array_equal(kept["plain"].read(threads=1).numpy(), values),
        "chunks": lambda: np.array_equal(kept["chunks"].read(threads=2).numpy(), values),
        "again": lambda: np.array_equal(h5.File(path)["plain"].read(threads=1).numpy(), values),
        "names": lambda: h5.File(path)["names"][...] == names,
        "values": lambda: np.array_equal(h5.File(path)["group"].attrs["values"], values[:small]),
    }
    with subprocess.Popen([sys.executable, "-c", textwrap.dedent(program)], stdout=subprocess.PIPE) as process:
        try:
            assert process.stdout.readline().strip() == b"ready"
            begin = time.monotonic()
            while (spent := time.monotonic() - begin) < 3 or (min(right.values()) == 0 and spent < 60):
                for name, is_right in ways.items():
                    try:
                        assert is_right(), name
                    except OSError:
                        continue
                    right[name] += 1
        finally:
            process.kill()
    assert min(right.values()) > 0, right
    path.write_bytes(whole)
    assert all(is_right() for is_right in ways.values())
