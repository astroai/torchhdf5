"""Files that another program overwrites while somebody reads them. What comes out is one of the versions."""

import subprocess
import sys
import time

import pytest
import torch

import torchhdf5 as h5

# Writes one file after the other over the first one, each with a single call, and sometimes takes a break.
WRITER = """
import os, random, sys, time
versions = [open(path, "rb").read() for path in sys.argv[2:]]
file = os.open(sys.argv[1], os.O_WRONLY)
print("go", flush=True)
while True:
    for version in versions:
        assert os.pwrite(file, version, 0) == len(version)
        time.sleep(random.choice([0, 0, 0.001, 0.003, 0.03]))
"""
SHAPE = (6000, 1000)


@pytest.fixture(scope="module")
def versions(tmp_path_factory):
    folder = tmp_path_factory.mktemp("versions")
    for number in (1, 2):
        numbers = torch.full(SHAPE, number, dtype=torch.float32)
        with h5.Writer(folder / f"{number}.h5") as file:
            file.write("flat", numbers)
            file.write("chunks", numbers, chunks=(100, 1000))
            for i in range(20):
                file.write(f"weights/{i}", numbers[:300])
    return [folder / "1.h5", folder / "2.h5"]


READS = {
    "the ends": lambda file, name: [file[name][[0, 5, 2000, 5998]]],
    "a part": lambda file, name: [file[name][100:5900]],
    "one row": lambda file, name: [file[name][3000]],
    "weights": lambda file, name: list(file["weights"].load().values()),
}


@pytest.mark.parametrize("stays_open", [False, True])
@pytest.mark.parametrize(("what", "name"), [(what, name) for what in READS for name in ("flat", "chunks")][:-1])
def test_long_writes(versions, tmp_path, what, name, stays_open):
    path = tmp_path / "file.h5"
    path.write_bytes(versions[0].read_bytes())
    open_one = h5.File(path) if stays_open else None
    answers, count = set(), 0
    with subprocess.Popen(
        [sys.executable, "-I", "-c", WRITER, str(path), *map(str, versions)], stdout=subprocess.PIPE
    ) as writer:
        try:
            assert writer.stdout.readline() == b"go\n"
            begin = time.monotonic()
            while (spent := time.monotonic() - begin) < 1 or (len(answers) < 2 and spent < 20):
                found = READS[what](open_one or h5.File(path), name)
                answers.add(tuple(torch.cat([one.flatten() for one in found]).unique().tolist()))
                count += 1
        finally:
            writer.kill()
    print(what, name, stays_open, count, answers)
    assert answers == {(1.0,), (2.0,)}
