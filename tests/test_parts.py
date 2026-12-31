"""Files whose bytes are in several files of the system: families, and those with their numbers in a file of their own."""

import ctypes
import os
import pickle
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

import edits
import files
import torchhdf5 as h5
import torchhdf5.h5py as ours_h5py

VERSIONS = ["earliest", "v110", "latest"]


def fill(file):
    dice = np.random.default_rng(3)
    file["plain"] = files.numbers(dice, (300, 41), "f4")
    file["bytes"] = files.numbers(dice, 9001, "i1")
    options = {"chunks": (50, 10), "compression": "gzip", "shuffle": True}
    file.create_dataset("packed", data=files.numbers(dice, (301, 45), "i2"), **options)
    file.create_dataset("longer", data=np.arange(777.0), chunks=(100,), maxshape=(None,))
    file.create_dataset("words", data=["", "one", "two" * 900], dtype=h5py.string_dtype())
    file.create_group("a/b").attrs["about"] = np.arange(700)
    for i in range(60):
        file["a"].create_dataset(f"number {i}", data=i)


def same(ours, theirs):
    """`ours` is a file of torchhdf5, and `theirs` one of h5py."""
    names = []
    theirs.visit(names.append)
    seen = []
    ours.visit(seen.append)
    assert sorted(names) == sorted(seen) and names
    for name in names:
        if isinstance(theirs[name], h5py.Dataset):
            is_text = theirs[name].dtype.kind == "O"
            right = theirs[name].asstr()[()] if is_text else theirs[name][()]
            np.testing.assert_array_equal(np.asarray(ours[name][()]), right)
        for key, value in theirs[name].attrs.items():
            np.testing.assert_array_equal(np.asarray(ours[name].attrs[key]), value)


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("size", [512, 1000, 10_007, 65536, 1 << 30])
@pytest.mark.parametrize("block", [0, 512])
def test_a_family_of_h5py(tmp_path, version, size, block):
    if block == size:
        pytest.skip("the first part has nothing of the file itself")
    name = str(tmp_path / "x-%03d.h5")
    options = {"libver": version, "userblock_size": block}
    with h5py.File(name, "w", driver="family", memb_size=size, **options) as file:
        fill(file)
    ways = [{}, {"driver": "family"}, {"memb_size": size}, {"driver": "family", "memb_size": size}]
    with h5py.File(name, driver="family", memb_size=size) as theirs:
        for way in ways:
            with h5.File(name, library="numpy", **way) as ours:
                same(ours, theirs)
        # Nothing but the file itself says that there are more of them.
        with h5.File(tmp_path / "x-000.h5", library="numpy") as ours:
            same(ours, theirs)
        with h5.File(name) as ours:
            copy = pickle.loads(pickle.dumps(ours["packed"]))
            assert torch.equal(copy[7:200:3], torch.from_numpy(theirs["packed"][7:200:3]))
        assert torch.equal(h5.load(name)["bytes"], torch.from_numpy(theirs["bytes"][()]))


@pytest.mark.parametrize("size", [8192, 10_007, 65536, 1 << 30])
def test_a_family_that_h5py_reads(tmp_path, size):
    name = str(tmp_path / "x%d.h5")
    with h5.File(name, "w", driver="family", memb_size=size) as file:
        fill(file)
    lengths = [os.path.getsize(name % i) for i in range(len(os.listdir(tmp_path)))]
    assert all(length == size for length in lengths[:-1]) and 0 < lengths[-1] <= size
    with h5py.File(name, driver="family", memb_size=size) as theirs:
        with h5.File(name, library="numpy") as ours:
            same(ours, theirs)
        assert theirs["packed"].compression == "gzip"
    # Both go on with it.
    with h5py.File(name, "r+", driver="family", memb_size=size) as file:
        file["more"] = np.arange(30_000)
        file["longer"].resize((5000,))
    with h5.File(name, "r+") as file:
        file["even more"] = torch.arange(20_000)
        file["longer"][4000:] = 3
        del file["plain"]
    with h5py.File(name, driver="family", memb_size=size) as theirs, h5.File(name, library="numpy") as ours:
        assert "plain" not in theirs
        assert theirs["longer"][3999] == 0 and theirs["longer"][4999] == 3
        same(ours, theirs)


@pytest.mark.parametrize("size", [1000, 10_007])
def test_an_old_family_does_not_say_so(tmp_path, size):
    """HDF5 1.6 wrote nothing about its parts. The name alone has to be enough."""
    name = str(tmp_path / "x%d.h5")
    with h5py.File(name, "w", driver="family", memb_size=size, libver="earliest") as file:
        fill(file)
    first = bytearray(Path(name % 0).read_bytes())
    assert first[8] == 0 and first[48:56] != b"\xff" * 8
    first[48:56] = b"\xff" * 8  # where the superblock has the address of what says so
    Path(name % 0).write_bytes(first)
    with h5py.File(name, driver="family", memb_size=size) as theirs, h5.File(name, library="numpy") as ours:
        same(ours, theirs)
    with pytest.raises(OSError, match="a part of it is missing"):
        h5.File(name % 0)
    if size > 8192:
        with h5.File(name, "r+") as file:
            file["more"] = torch.arange(10_000)
        with h5py.File(name, driver="family", memb_size=size) as file:
            assert file["more"][9999] == 9999


@pytest.mark.skipif("TORCHHDF5_HDF_GROUP" not in os.environ, reason="needs the source code of the HDF5 library")
def test_families_of_the_hdf_group():
    """The first two are of HDF5 1.6."""
    for name in "family_v16-%06d.h5", "tfamily%05d.h5", "family_file%05d.h5":
        path = next(Path(os.environ["TORCHHDF5_HDF_GROUP"]).rglob(name % 0))
        whole = path.with_name(name)
        with h5py.File(whole, driver="family", memb_size=path.stat().st_size) as theirs:
            with h5.File(whole, library="numpy") as ours:
                same(ours, theirs)


def test_a_family_gets_shorter(tmp_path):
    name = str(tmp_path / "x%d.h5")
    with h5.File(name, "w", memb_size=10_000) as file:
        file["first"] = torch.arange(100)
        file["last"] = torch.arange(100_000)
    assert len(os.listdir(tmp_path)) > 70
    with h5.File(name, "r+") as file:
        del file["last"]
    assert len(os.listdir(tmp_path)) < 3
    with h5py.File(name, driver="family", memb_size=10_000) as file:
        assert list(file) == ["first"] and list(file["first"]) == list(range(100))


def test_a_new_family_in_the_place_of_an_old_one(tmp_path):
    name = str(tmp_path / "x%d.h5")
    with h5.File(name, "w", memb_size=10_000) as file:
        file["x"] = torch.arange(10_000)
    with pytest.raises(FileExistsError):
        h5.File(name, "x", memb_size=10_000)
    with h5.File(name, "a") as file:
        assert list(file) == ["x"]
        file["y"] = 1
    with h5.File(name, "w", memb_size=20_000) as file:
        file["z"] = 1
    assert os.listdir(tmp_path) == ["x0.h5"]
    os.unlink(name % 0)
    with pytest.raises(FileNotFoundError):
        h5.File(name)
    with h5.File(name, "a", memb_size=9000) as file:
        file["x"] = torch.arange(10_000)
    with h5py.File(name, driver="family", memb_size=9000) as file:
        assert file["x"][9999] == 9999


def test_what_a_family_cannot_do(tmp_path):
    name = str(tmp_path / "x%d.h5")
    with h5py.File(name, "w", driver="family", memb_size=9000) as file:
        fill(file)
    with pytest.raises(OSError, match="9000 bytes"):
        h5.File(name, memb_size=9001)
    with pytest.raises(OSError):
        h5py.File(name, driver="family", memb_size=9001)
    os.rename(name % 0, tmp_path / "first.h5")
    with pytest.raises(NotImplementedError, match="%05d"):
        h5.File(tmp_path / "first.h5")
    os.rename(tmp_path / "first.h5", name % 0)
    with pytest.raises(OSError, match="without access to any other"):
        h5.File(name % 0, other_files="never")
    with h5.File(name, other_files="never") as file:
        assert len(file["a"]) == 61
    # The file ends too early if a part is not there.
    os.unlink(name % 3)
    with pytest.raises(OSError):
        h5.File(name)
    small = str(tmp_path / "small%d.h5")
    with h5py.File(small, "w", driver="family", memb_size=700) as file:
        fill(file)
    with pytest.raises(NotImplementedError, match="700 bytes"):
        h5.File(small, "r+")
    with pytest.raises((ValueError, NotImplementedError)):
        h5.File(tmp_path / "new%d.h5", "w", memb_size=700)
    with pytest.raises((ValueError, OSError)):
        h5.File(tmp_path / "new.h5", "w", memb_size=10_000)


def test_names_that_only_look_like_a_family(tmp_path):
    """There is a file with this very name."""
    path = tmp_path / "50%d.h5"
    with h5py.File(path, "w") as file:
        file["x"] = 1
    with h5.File(path) as file:
        assert int(file["x"][()]) == 1
    with h5.File(tmp_path / "100%.h5", "w") as file:
        file["x"] = 2
    with h5py.File(tmp_path / "100%.h5") as file:
        assert file["x"][()] == 2


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("ends", [{}, {"meta_ext": b".meta", "raw_ext": b".raw"}])
def test_the_numbers_are_in_another_file(tmp_path, version, ends):
    name = str(tmp_path / "x")
    with h5py.File(name, "w", driver="split", libver=version, **ends) as file:
        fill(file)
    paths = [f"{name}{end}" for end in ([".meta", ".raw"] if ends else ["-m.h5", "-r.h5"])]
    own = {key: end.decode() for key, end in ends.items()}
    before = [Path(path).read_bytes() for path in paths]
    with h5py.File(name, driver="split", **ends) as theirs:
        with h5.File(name, driver="split", library="numpy", **own) as ours:
            same(ours, theirs)
        with h5.File(paths[0], library="numpy") as ours:
            same(ours, theirs)
        with h5.File(paths[0]) as ours:
            copy = pickle.loads(pickle.dumps(ours["bytes"]))
            assert torch.equal(copy[7:200:3], torch.from_numpy(theirs["bytes"][7:200:3]))
        assert torch.equal(h5.load(paths[0])["packed"], torch.from_numpy(theirs["packed"][()]))
    h5.File(paths[0], "r+").close()
    assert before == [Path(path).read_bytes() for path in paths]
    # All of it goes into a new file.
    with h5.File(paths[0]) as file, h5.File(tmp_path / "whole.h5", "w") as whole:
        for key in file:
            file.copy(key, whole)
    with h5py.File(name, driver="split", **ends) as theirs, h5.File(tmp_path / "whole.h5", library="numpy") as ours:
        same(ours, theirs)


@pytest.mark.parametrize("block", [0, 512, 8192])
@pytest.mark.parametrize("order", [(h5, h5py), (h5py, h5), (h5, h5), (h5py, h5, h5)], ids=len)
def test_split_files_in_turns(tmp_path, order, block):
    """Both libraries make them and change them."""
    name, before = str(tmp_path / "x"), 0
    paths = [Path(f"{name}-m.h5"), Path(f"{name}-r.h5")]
    for turn, library in enumerate(order * 3):
        more = {} if turn else {"userblock_size": block}
        with library.File(name, "r+" if turn else "w", driver="split", **more) as file:
            fill(file) if not turn else file["log"].resize((turn * 1000,))
            if not turn:
                file.create_dataset("log", (0,), maxshape=(None,), chunks=(300,), dtype="i4", compression="gzip")
            else:
                file["log"][1000 * (turn - 1) :] = np.full(1000, turn)
                file[f"turn {turn}"] = np.arange(5000)
                file[f"turn {turn}"].attrs["who"] = library.__name__
            if turn > 2:
                del file[f"turn {turn - 2}"]
        sizes = [path.stat().st_size for path in paths]
        assert sizes[0] < 60_000 + block and sizes[1] > before
        before = 0 if turn else sizes[1]
        with h5py.File(name, driver="split") as theirs, h5.File(paths[0], library="numpy") as ours:
            assert theirs.userblock_size == ours.userblock_size == block
            same(ours, theirs)
            assert np.array_equal(theirs["log"][...], np.repeat(np.arange(turn) + 1, 1000))
    # Nothing is lost if somebody else has it open, and nothing is left of it if nobody has.
    with h5py.File(name, driver="split"), pytest.raises(OSError, match="has this file open"):
        h5.File(name, "w", driver="split")
    assert sizes == [path.stat().st_size for path in paths]
    h5.File(name, "w", driver="split").close()
    with h5py.File(name, driver="split") as file:
        assert not list(file) and paths[1].stat().st_size == 0


def test_what_a_split_file_cannot_do(tmp_path):
    name = tmp_path / "x"
    for options in ({"fs_strategy": "page"}, {"fs_persist": True}, {"raw_ext": "-m.h5"}):
        with pytest.raises(ValueError):
            h5.File(name, "w", driver="split", **options)
    for end in ("/../x", "%d"):
        with pytest.raises(NotImplementedError, match="one of them has the name"):
            h5.File(name, "w", driver="split", raw_ext=end)
    assert not list(tmp_path.iterdir())
    with h5.File(name, "w", driver="split", libver="latest", meta_ext=".meta", raw_ext=".raw") as file:
        file["x"] = np.arange(1000)
        with pytest.raises(ValueError):
            file.share()
    with h5py.File(name, driver="split", meta_ext=b".meta", raw_ext=b".raw") as file:
        assert file["x"][999] == 999
    (tmp_path / "x.meta").unlink()
    with pytest.raises(FileExistsError):
        h5.File(name, "x", driver="split", meta_ext=".meta", raw_ext=".raw")
    with h5py.File(name, "w", driver="split") as file:
        file["x"] = np.arange(1000)
    raw = tmp_path / "x-r.h5"
    raw.write_bytes(raw.read_bytes()[:-1])
    with pytest.raises(OSError, match="numbers is missing"):
        h5.File(name, "r+", driver="split")


def test_where_the_other_part_may_be(tmp_path):
    name = str(tmp_path / "x")
    with h5py.File(name, "w", driver="split") as file:
        file["x"] = np.arange(1000)
    path = Path(f"{name}-m.h5")
    with pytest.raises(OSError, match="without access to any other"):
        h5.File(path, other_files="never")
    with pytest.raises(OSError, match="-r.h5"):
        h5.File(name, driver="split", raw_ext=".raw")
    path.rename(tmp_path / "structures.h5")
    with pytest.raises(NotImplementedError, match="has to end in -m.h5"):
        h5.File(tmp_path / "structures.h5")
    # The file itself says how the names end, and these must not lead anywhere.
    whole = (tmp_path / "structures.h5").read_bytes()
    assert whole.count(b"%s-r.h5\0") == 1
    path.write_bytes(whole.replace(b"%s-r.h5\0", b"%s/../x\0"))
    with pytest.raises((NotImplementedError, OSError)):
        h5.File(path)
    path.write_bytes(whole)
    with h5.File(path) as file:
        assert torch.equal(file["x"][...], torch.arange(1000))
    os.unlink(f"{name}-r.h5")
    with pytest.raises(FileNotFoundError):
        h5.File(path)


def test_another_program_changes_only_the_numbers(tmp_path):
    name = str(tmp_path / "x")
    with h5py.File(name, "w", driver="split") as file:
        file["x"] = np.zeros(1000)
    with h5.File(f"{name}-m.h5") as ours:
        x = ours["x"]
        assert not x[...].any()
        with h5py.File(name, "r+", driver="split", locking=False) as file:
            file["x"][...] = 1
        assert x[...].all()


@pytest.mark.skipif(edits.h5py_library() is None, reason="needs the HDF5 library of h5py's wheel")
def test_each_kind_of_structure_in_a_file_of_its_own(tmp_path):
    """The driver of split files can have up to six parts. A file of today's versions of the library has the names of them in a
    part whose name nobody knows, but one of the oldest version has them next to the superblock."""
    library, name = edits.h5py_library(), str(tmp_path / "x")
    access = h5py.h5p.create(h5py.h5p.FILE_ACCESS)
    access.set_libver_bounds(h5py.h5f.LIBVER_EARLIEST, h5py.h5f.LIBVER_LATEST)
    letters = "sbrglh"  # the superblock, B-trees, raw data, global heaps, local heaps, object headers
    kinds = range(1, 7)
    of_kinds = (ctypes.c_int * 7)(0, *kinds)
    lists = (ctypes.c_int64 * 7)(*[0] * 7)
    names = (ctypes.c_char_p * 7)(b"%s-X.h5", *[f"%s-{letter}.h5".encode() for letter in letters])
    starts = (ctypes.c_uint64 * 7)(0, *[(kind - 1) << 60 for kind in kinds])
    number = ctypes.c_int64(access.id)
    assert library.H5Pset_fapl_multi(number, of_kinds, lists, names, starts, ctypes.c_bool(True)) >= 0
    made = h5py.File(h5py.h5f.create(name.encode(), h5py.h5f.ACC_TRUNC, fapl=access))
    fill(made)
    made.close()
    assert sorted(os.listdir(tmp_path)) == sorted(f"x-{letter}.h5" for letter in letters)
    with h5.File(f"{name}-s.h5", library="numpy") as ours, h5py.File(tmp_path / "whole.h5", "w") as theirs:
        fill(theirs)
        same(ours, theirs)


@pytest.mark.parametrize("how", [{"driver": "family"}, {"driver": "family", "memb_size": 9999}, {"driver": "split"}])
def test_like_h5py(tmp_path, how):
    name = str(tmp_path / ("x-%d.h5" if how["driver"] == "family" else "x"))
    with h5py.File(name, "w", **how) as file:
        fill(file)

    def about(library):
        with library.File(name, **how) as file:
            yield file.filename, file.driver, file.mode, file.userblock_size, file.id.get_filesize(), file.id.name
            access = file.id.get_access_plist()
            yield access.get_driver()
            if how["driver"] == "family":
                yield access.get_fapl_family()[0]
            for work in (file.id.get_file_image, file.id.get_vfd_handle):
                try:
                    work()
                    yield "works"
                except (OSError, RuntimeError) as error:
                    yield type(error)
            yield sorted(file), file["plain"][7, 5], file["packed"][3:9, 4].tolist(), file["words"][1]

    assert list(about(ours_h5py)) == list(about(h5py))


def test_lists_of_properties(tmp_path):
    name = str(tmp_path / "x%d.h5").encode()
    for ours, theirs in [(h5py, ours_h5py), (ours_h5py, h5py)]:
        access = ours.h5p.create(ours.h5p.FILE_ACCESS)
        access.set_fapl_family(10_000)
        assert access.get_fapl_family()[0] == 10_000 and access.get_driver() == ours.h5fd.FAMILY
        with ours.File(ours.h5f.create(name, ours.h5f.ACC_TRUNC, fapl=access)) as file:
            file["x"] = np.arange(5000)
        access = theirs.h5p.create(theirs.h5p.FILE_ACCESS)
        access.set_fapl_family(10_000)
        with theirs.File(theirs.h5f.open(name, theirs.h5f.ACC_RDONLY, fapl=access)) as file:
            assert file["x"][4999] == 4999


def test_how_h5py_fails(tmp_path):
    with h5py.File(tmp_path / "x%d.h5", "w", driver="family", memb_size=10_000) as file:
        file["x"] = 1
    for library in (h5py, ours_h5py):
        with pytest.raises(OSError):
            library.File(tmp_path / "x%d.h5", driver="family", memb_size=5000)
        with pytest.raises(OSError):
            library.File(tmp_path / "name.h5", "w", driver="family")
        with pytest.raises(FileNotFoundError):
            library.File(tmp_path / "other%d.h5", driver="family")
        with pytest.raises(OSError):
            library.File(tmp_path / "other", driver="split")
        with pytest.raises(FileExistsError):
            library.File(tmp_path / "x%d.h5", "x", driver="family")
        with pytest.raises(TypeError):
            library.File(tmp_path / "x%d.h5", driver="family", meta_ext=b"a")
