"""Everything that h5py reads, and the same values."""

import os
import shutil
from pathlib import Path

import h5py
import numpy as np
import pytest

import torchhdf5 as h5
from compare import compare
from files import VERSIONS, WRITERS, write
from real import packed, paths, unpacked


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("what", [*WRITERS, "tree"])
def test_generated_files(tmp_path, what, version):
    assert compare(write(tmp_path / "file.h5", what, version)) == []


@pytest.mark.parametrize("path", paths(), ids=lambda path: path.name)
def test_real_files(path):
    assert compare(path) == []


# What h5py reads and we do not, or the other way round, in the files with which the HDF Group tests its library.
KNOWN = {
    "h5ex_d_bitgroom.h5": "h5py has no such filter",
    "h5ex_d_granularbr.h5": "h5py has no such filter",
    "tcomplex_be.h5": "h5py does not turn around the bytes of numbers in lists",
    "tbfloat16.h5": "NumPy has no bfloat16",
    "tbfloat16_be.h5": "NumPy has no bfloat16",
    "tvms.h5": "a type that h5py does not know",
    "h5clear_fsm_persist_less.h5": "bytes behind the end of the file, as it is written in it",
    "h5clear_fsm_persist_noclose.h5": "a file that nobody has closed",
    "h5stat_err_refcount.h5": "a message that does not belong there, and that says nothing",
    "tmisc38b.h5": "a type with a thousand bytes for 32 bits",
    **dict.fromkeys(["tlayouto.h5", "h5repack_layouto.h5"], "a dataset of 2^63 bytes, of which none is there"),
    **dict.fromkeys(["tcomplex.h5", "tfloatsattrs.h5", "tldouble.h5", "tldouble_scalar.h5"], "floats of 128 bits"),
    "h5diff_basic1.h5": "floats of 80 bits",
    **dict.fromkeys(["family_file00000.h5", "tsplit_file-m.h5"], "h5py does not find the other parts without a driver"),
    **dict.fromkeys(["multi_file_v16-s.h5", "tmulti-s.h5"], "h5py has no driver for more than two parts"),
}
# These are damaged, and h5py crashes on some of them, and on a good one with references. test_damage.py has them all.
LEFT_OUT = (
    "h5repack_attr_refs",
    "bad_",
    "cve",
    "corrupt",
    "tCVE",
    "memleak",
    "_corrupt",
    "err_",
    "infinite_loop",
    "tbogus",
    "tbad_",
)


def hdf_group():
    """The files in the source code of the HDF5 library, if TORCHHDF5_HDF_GROUP names a folder that has it."""
    folder = os.environ.get("TORCHHDF5_HDF_GROUP")
    files = sorted(Path(folder).rglob("*.h5")) if folder else []
    return [path for path in files if not any(word in path.name for word in LEFT_OUT)]


@pytest.mark.parametrize("path", hdf_group(), ids=lambda path: path.name)
def test_files_of_the_hdf_group(path, monkeypatch):
    monkeypatch.chdir(path.parent)
    assert bool(compare(path.name)) == (path.name in KNOWN)


# The same for the files with which other programs are tested.
KNOWN_ARCHIVES = {
    "gdalautotest": {},
    "tables": {
        "external_storage.h5": "a virtual dataset of a file that is not there, for which h5py gives zeros",
        "float.h5": "floats of 128 bits",
        "oddsize_int_table.h5": "h5py has no whole numbers of five bytes",
        "smpl_f64vax.h5": "h5py has no floats of a VAX",
        **dict.fromkeys(["time-table-vlarray-1_x.h5", "times-nested-be.h5"], "h5py does not know the type of times"),
        **dict.fromkeys(["vlen_layouts.h5", "vlunicode_endian.h5"], "h5py does not turn around numbers in lists"),
        "wide_enum_leaf.h5": "names of whole numbers of 16 bytes",
    },
    "pyfive": {"attr_datatypes.hdf5": "h5py does not turn around the bytes of numbers in lists"},
    **dict.fromkeys(["yt-EAGLE", "yt-athenapk", "yt-c5", "yt-cm1", "yt-GDF"], {}),
    "yt-ActiveParticle": {"DD0046.hierarchy.hdf5": "h5py looks for linked files in another folder"},
}


@pytest.mark.filterwarnings("ignore:invalid value encountered")
@pytest.mark.parametrize("name", KNOWN_ARCHIVES)
def test_files_with_which_others_test(tmp_path, name):
    if packed(name) is None:
        pytest.skip("needs the archive, see tests/real.py")
    files = list(unpacked(name, tmp_path))
    assert files
    assert {path.name for path in files if compare(path)} == set(KNOWN_ARCHIVES[name])


def test_the_comparison_finds_differences(tmp_path):
    path = write(tmp_path / "file.h5", "types", "latest")
    other = shutil.copy(path, tmp_path / "other.h5")
    with h5py.File(other, "r+") as file:
        file["plain/little_f4"][36, 10] = 77
        file["plain"].attrs["u1_one"] = np.uint8(0)
        del file["chunked/bool"]
    found = compare(path, against=other)
    assert len(found) == 3, found


@pytest.mark.parametrize("what", [*WRITERS, "tree"])
@pytest.mark.parametrize("options", [{"userblock_size": 2048}, {"fs_strategy": "page", "fs_page_size": 8192}])
def test_files_with_other_layouts(tmp_path, what, options):
    assert compare(write(tmp_path / "file.h5", what, "v114", **options)) == []


@pytest.mark.parametrize("sizes", [(4, 4), (2, 8), (8, 2)])
def test_addresses_of_other_sizes(tmp_path, sizes):
    path = tmp_path / "file.h5"
    plist = h5py.h5p.create(h5py.h5p.FILE_CREATE)
    plist.set_sizes(*sizes)
    with h5py.File(h5py.h5f.create(bytes(path), h5py.h5f.ACC_TRUNC, plist)) as file:
        file["a/b"] = np.arange(100).reshape(20, 5)
        file.create_dataset("chunked", data=np.arange(3000), chunks=(70,), compression="gzip")
        file["texts"] = ["a", "bcd"]
        file["a"].attrs["texts"] = ["e", "f"]
    assert compare(path) == []


def parts(folder, shape=(4, 6)):
    for i in range(7):
        with h5py.File(folder / f"part_{i}.h5", "w") as file:
            file.create_dataset("data", data=np.arange(24).reshape(shape) + 100 * i, chunks=(2, 5), maxshape=(None, 6))
    return [folder / f"part_{i}.h5" for i in range(7)]


def test_virtual_datasets(tmp_path):
    files = parts(tmp_path)
    with h5py.File(tmp_path / "whole.h5", "w", libver="latest") as file:
        stacked = h5py.VirtualLayout((5, 4, 6), "i8")
        joined = h5py.VirtualLayout((22, 13), "f4")
        steps = h5py.VirtualLayout((8, 24), ">i4")
        endless = h5py.VirtualLayout((2, 4, 6), "i8", maxshape=(2, None, 6))
        for i, path in enumerate(files):
            source = h5py.VirtualSource(path.name, "data", (4, 6), maxshape=(None, 6))
            if i >= 5:
                endless[i - 5, 0 : h5py.h5s.UNLIMITED, :] = source[0 : h5py.h5s.UNLIMITED, :]
                continue
            stacked[i] = source
            joined[4 * i : 4 * i + 4, 1:7] = source
            joined[4 * i : 4 * i + 2, 7:13] = source[2:, :]
            if i < 4:
                steps[::2, i::4] = source
                steps[1::4, 6 * i : 6 * i + 6] = source[1:3]
        file.create_virtual_dataset("stacked", stacked)
        file.create_virtual_dataset("joined", joined, fillvalue=-1.5)
        file.create_virtual_dataset("steps", steps, fillvalue=7)
        file.create_virtual_dataset("endless", endless, fillvalue=7)
        file["own"] = np.arange(10)
        own = h5py.VirtualLayout((3, 5), "i8")
        for i in range(3):
            own[i] = h5py.VirtualSource(file["own"])[i : i + 5]
        file.create_virtual_dataset("from_own", own)
    for grown in (files[6], files[0]):
        for seed in range(8):
            assert compare(tmp_path / "whole.h5", seed=seed) == []
        with h5py.File(grown, "r+") as file:
            file["data"].resize((9, 6))
    for seed in range(8):
        assert compare(tmp_path / "whole.h5", seed=seed) == []
    files[3].unlink()
    assert compare(tmp_path / "whole.h5", fill_missing=True) == []
    with pytest.raises(FileNotFoundError, match="part_3.h5"):
        h5.File(tmp_path / "whole.h5")["stacked"][...]


def test_data_in_other_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = np.arange(60, dtype=">i4")
    (tmp_path / "a.bin").write_bytes(b"xxx" + data[:25].tobytes())
    (tmp_path / "b.bin").write_bytes(data[25:].tobytes())
    parts(tmp_path)
    with h5py.File("whole.h5", "w") as file:
        external = [("a.bin", 3, 100), ("b.bin", 0, h5py.h5f.UNLIMITED)]
        file.create_dataset("raw", (12, 5), ">i4", external=external)
        file["linked"] = h5py.ExternalLink("part_2.h5", "/data")
        file["root"] = h5py.ExternalLink("part_0.h5", "/")
        file["gone"] = h5py.ExternalLink("part_9.h5", "/")
        file["nothing"] = h5py.ExternalLink("part_1.h5", "/nothing")
    assert compare("whole.h5") == []
