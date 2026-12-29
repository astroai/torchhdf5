"""Learns from an instrument that is still measuring: one program writes a file, and another one reads what is there.

python examples/follow.py [SECONDS]
"""

import multiprocessing
import sys
import tempfile
import time
from pathlib import Path

import torch

import torchhdf5 as h5

SENSORS = 8


def measure(path, seconds):
    """The instrument: 100 rows at a time. Programs with the HDF5 library can read along as well (SWMR)."""
    truth = torch.linspace(-1, 1, SENSORS)
    with h5.File(path, "w", libver="latest") as file:
        rows = {"maxshape": (None, SENSORS), "chunks": (1000, SENSORS), "dtype": "float32", "compression": "lz4"}
        sensors = file.create_dataset("sensors", shape=(0, SENSORS), **rows)
        result = file.create_dataset("result", shape=(0,), maxshape=(None,), chunks=(1000,), dtype="float32")
        file.share()
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            seen = torch.randn(100, SENSORS)
            # Whoever reads the results finds the rows of the sensors that belong to them.
            sensors.append(seen)
            result.append(seen @ truth + 0.1 * torch.randn(100))
            file.flush()
            time.sleep(0.01)


def main(path, seconds=3.0):
    # A new process, and not a copy of this one: PyTorch has threads, which a copy would not have.
    writer = multiprocessing.get_context("spawn").Process(target=measure, args=(path, seconds))
    writer.start()
    while not Path(path).exists() or not h5.is_hdf5(path):
        time.sleep(0.01)
    model = torch.nn.Linear(SENSORS, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    known, error = 0, None
    with h5.File(path, while_written=True) as file:
        while True:
            is_last = not writer.is_alive()
            count = len(file["result"]) if "result" in file else 0
            if count == known:
                if is_last:
                    break
                time.sleep(0.01)
                continue
            # Only the new rows are read. Each step learns from 100 of them, however many have come.
            seen, result = file["sensors"][known:count], file["result"][known:count]
            for some, wanted in zip(seen.split(100), result.split(100), strict=True):
                loss = torch.nn.functional.mse_loss(model(some).squeeze(1), wanted)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            if count // 5000 > known // 5000 or error is None:
                print(f"{count} rows: the error is {loss.item() ** 0.5:.3f}")
            known, error = count, loss.item() ** 0.5
    writer.join()
    print(f"the end after {known} rows: the error is {error:.3f}, and the noise is 0.1")
    return known, error


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        main(Path(folder) / "log.h5", *map(float, sys.argv[1:2]))
