"""Files to begin with: python fuzz/seeds.py [FOLDER]... Small HDF5 files in these folders are added."""

import random
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "tests"))

import h5py  # noqa: E402
import numpy as np  # noqa: E402

from files import filters  # noqa: E402

LARGEST = 32 << 10


def main(folders):
    files = HERE / "corpus/file"
    files.mkdir(parents=True, exist_ok=True)
    for folder in folders:
        for path in Path(folder).rglob("*.h5"):
            if path.stat().st_size <= LARGEST:
                shutil.copy(path, files / path.name)
    data = np.cumsum(np.random.default_rng(0).integers(-3, 4, 1500)).astype("<i4").reshape(50, 30)
    for version in ("earliest", "latest"):
        for name, options in filters():
            path = files / f"{name}_{version}.h5"
            with h5py.File(path, "w", libver=version) as file:
                file.create_dataset("x", data=data, chunks=(20, 20), **dict(options))
    # The same ones with random steps at the end, for the target that changes them.
    dice, changed = random.Random(0), HERE / "corpus/changes"
    changed.mkdir(parents=True, exist_ok=True)
    for path in sorted(files.glob("*.h5")):
        (changed / path.name).write_bytes(path.read_bytes() + dice.randbytes(32))


if __name__ == "__main__":
    main(sys.argv[1:])
