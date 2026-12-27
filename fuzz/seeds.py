"""Files to begin with: python fuzz/seeds.py [FOLDER]... Small HDF5 files in these folders are added."""

import shutil
import struct
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "tests"))

import h5py  # noqa: E402
import numpy as np  # noqa: E402

from files import filters, write_jpegls, write_zfp  # noqa: E402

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
    for write in (write_zfp, write_jpegls):
        with h5py.File("seeds", "w", driver="core", backing_store=False) as file:
            write(file, np.random.default_rng(0))

            def seed(name, dataset, kind=write.__name__[6:]):
                if not isinstance(dataset, h5py.Dataset):
                    return
                mask, packed = dataset.id.read_direct_chunk((0,) * dataset.ndim)
                if kind == "zfp":
                    # The head of zfp is in the parameters.
                    head = dataset.id.get_create_plist().get_filter(0)[2][1:]
                    packed = struct.pack("<6I", *[*head, *[0] * 6][:6]) + packed
                if mask == 0:
                    head = struct.pack("<BHB", 12 if kind == "zfp" else 13, min(dataset.nbytes, 65535), 0)
                    (codecs / f"{kind}_{name.replace('/', '_')}").write_bytes(head + packed)

            file.visititems(seed)


if __name__ == "__main__":
    main(sys.argv[1:])
