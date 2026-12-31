"""Real files from several fields. All are public and need no login.

python tests/real.py FOLDER downloads them. The tests and the timings use them if TORCHHDF5_DATA names that folder.
"""

import hashlib
import os
import sys
import urllib.request
from pathlib import Path

# Name, address, size, SHA-256, and what is in it.
FILES = [
    (
        "ligo.hdf5",
        "https://gwosc.org/eventapi/json/GWTC-1-confident/GW150914/v3/H-H1_GWOSC_4KHZ_R1-1126257415-4096.hdf5",
        130158262,
        "8ef8b762cff53b422429c474b1e35a6d9bfa86f3ed0c0d3e855f599781390a27",
        "gravitational waves: one long series, checksums and gzip",
    ),
    (
        "goes16.nc",
        "https://noaa-goes16.s3.amazonaws.com/ABI-L2-CMIPF/2024/180/18/OR_ABI-L2-CMIPF-M6C01_G16_s20241801800209_e20241801809517_c20241801809586.nc",
        89558228,
        "5d031a0c57f1d8697462dedce254157bfff9f1cc410de8d8e6b138282683829d",
        "weather satellite: a large image in small chunks, shuffle and gzip",
    ),
    (
        "oisst.nc",
        "https://www.ncei.noaa.gov/data/sea-surface-temperature-optimum-interpolation/v2.1/access/avhrr/202401/oisst-avhrr-v02r01.20240101.nc",
        1528923,
        "fd2f772cbe1633b20ab0c53ed76b874406f933bbd97062d611827c5d8a73bc4c",
        "sea temperature: netCDF-4 with dimensions",
    ),
    (
        "pbmc_1k.h5",
        "https://cf.10xgenomics.com/samples/cell-exp/3.0.0/pbmc_1k_v3/pbmc_1k_v3_filtered_feature_bc_matrix.h5",
        5360171,
        "8191f576550c1b449d03441b9eb098ee9f73fa82513d171ba87d31d551e3ffda",
        "genes in single cells: a sparse matrix, shuffle and gzip",
    ),
    (
        "pbmc_10k_raw.h5",
        "https://cf.10xgenomics.com/samples/cell-exp/3.0.0/pbmc_10k_v3/pbmc_10k_v3_raw_feature_bc_matrix.h5",
        176440812,
        "aa61d225aa24c0ea1c7c36658cd0a51c9ffc49e94d71ac4d1a1985c27129d2bc",
        "the same, larger, with millions of names",
    ),
    (
        "mobilenet.h5",
        "https://storage.googleapis.com/tensorflow/keras-applications/mobilenet_v2/mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_224.h5",
        14536120,
        "3e195a2857356cfc092cbbb460beb2a5bce279015d7792598b8d3d9e451902e3",
        "weights of a neural network: many small datasets",
    ),
    (
        "fashion-mnist.hdf5",
        "http://ann-benchmarks.com/fashion-mnist-784-euclidean.hdf5",
        227528288,
        "7f24e5122b71346346686a6ea80e08d9145b9c020f9f2db4c4c799dfcfc96a07",
        "vectors for searches: rows without chunks",
    ),
    (
        "toptag.h5",
        "https://zenodo.org/records/2603256/files/val.h5",
        347378076,
        "3abe6b0b7d98392695d1fcdd5486a6d4d886c285c4a05d547ac8525b60aaccd6",
        "particle physics: a table of pandas, blosc",
    ),
    (
        "neuropixels.nwb",
        "https://api.dandiarchive.org/api/assets/b717bbb9-0b0f-4e73-b3e0-8a8314cb2b87/download/",
        204150135,
        "219e156f2dd658d586f3714b3b0b8ad81662ba0df00c17e8561de9015b258acf",
        "signals of the brain: texts, references and lists of different lengths",
    ),
    (
        "patchclamp.nwb",
        "https://api.dandiarchive.org/api/assets/f4e85950-cc74-4e6c-9cd5-63e63fe2d33a/download/",
        20010888,
        "70d7771b38bdf581c09d4bb87743240a5f208e4864b7b9fa69a6f180a75e8ffd",
        "currents of single nerve cells: hundreds of groups",
    ),
    (
        "robomimic.hdf5",
        "https://huggingface.co/datasets/robomimic/robomimic_datasets/resolve/main/test/test_v15.hdf5",
        106494592,
        "fc880f4ff23c1c4d08d3fde0b4bf2b36c9bd3cacec179e58ca23e50865dde452",
        "robots: many episodes with pictures",
    ),
    (
        "voyager.h5",
        "http://blpd0.ssl.berkeley.edu/Voyager_data/Voyager1.single_coarse.fine_res.h5",
        50549227,
        "c9a9a54f4140e3754ffb2455fae4eeb2eb70c8207123116ee953e4fce15c36ac",
        "radio waves of Voyager 1, from Breakthrough Listen: bitshuffle with lz4",
    ),
]
# Packed ones, which only some tests know.
PACKED = [
    (
        "mat_io-1.0.2.tar.gz",
        "https://files.pythonhosted.org/packages/fb/01/f4f90001f6bdd2b92d5bbbd4b451e3125ef6a3a6bcd94f180463595c344d/mat_io-1.0.2.tar.gz",
        671266,
        "915f542b40c10aa6bac59e5cfefe86b3d5d7244dcc34728008e7a8fa5839928d",
        "files that MATLAB has written, with all of its classes",
    ),
]


def paths(files=FILES):
    """The files that are there."""
    folder = os.environ.get("TORCHHDF5_DATA")
    return [path for file in files if (path := Path(folder, file[0])).is_file()] if folder else []


def fetch(folder):
    """Downloads what is not there yet. The answer is how many files it could not get."""
    folder, failed = Path(folder), 0
    folder.mkdir(parents=True, exist_ok=True)
    for name, address, size, checksum, _ in FILES + PACKED:
        path = folder / name
        if path.is_file() and path.stat().st_size == size:
            continue
        print(f"{name}: {size / 1e6:.0f} MB", flush=True)
        try:
            fetch_one(path, address, checksum)
        except OSError as error:
            print(f"{name}: not there, {error}", file=sys.stderr, flush=True)
            failed += 1
    return failed


def fetch_one(path, address, checksum):
    # Some servers turn away the name that Python gives itself.
    request = urllib.request.Request(address, headers={"User-Agent": "tests/1.0"})
    part, seen = path.with_suffix(".part"), hashlib.sha256()
    try:
        with urllib.request.urlopen(request, timeout=60) as source, part.open("wb") as out:
            while block := source.read(1 << 20):
                seen.update(block)
                out.write(block)
        if seen.hexdigest() != checksum:
            raise OSError(f"the file at {address} is not the one that was tested")
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1].startswith("-"):
        sys.exit(__doc__)
    sys.exit(min(fetch(sys.argv[1]), 1))
