"""Files to begin with: python fuzz/seeds.py [FOLDER]... Small HDF5 files in these folders are added."""

import shutil
import struct
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "tests"))

import h5py  # noqa: E402
import numpy as np  # noqa: E402

from files import filters  # noqa: E402

LARGEST = 32 << 10
CODECS = {1: 0, 32000: 9, 32001: 4, 32004: 8, 32015: 2, 32026: 6, 307: 3}


def main(folders):
    files, codecs = HERE / "corpus/file", HERE / "corpus/codecs"
    files.mkdir(parents=True, exist_ok=True)
    codecs.mkdir(parents=True, exist_ok=True)
    for folder in folders:
        for path in Path(folder).rglob("*.h5"):
            if path.stat().st_size <= LARGEST:
                shutil.copy(path, files / path.name)
    data = np.cumsum(np.random.default_rng(0).integers(-3, 4, 1500)).astype("<i4").reshape(50, 30)
    for version in ("earliest", "latest"):
        for name, options in filters():
            path = files / f"{name}_{version}.h5"
            with h5py.File(path, "w", libver=version) as file:
                dataset = file.create_dataset("x", data=data, chunks=(20, 20), **dict(options))
                plan = dataset.id.get_create_plist()
                kinds = [plan.get_filter(i)[0] for i in range(plan.get_nfilters())]
                if len(kinds) == 1 and kinds[0] in CODECS:
                    packed = dataset.id.read_direct_chunk((0, 0))[1]
                    # In front of the bytes of lz4 are three lengths.
                    packed = packed[16:] if kinds[0] == 32004 else packed
                    (codecs / name).write_bytes(struct.pack("<BHB", CODECS[kinds[0]], 1600, 4) + packed)


if __name__ == "__main__":
    main(sys.argv[1:])
