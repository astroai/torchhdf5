"""Virtual datasets that torchhdf5 writes, compared with those of h5py."""

import os
import random
import shutil

import h5py
import numpy as np
import pytest
import torch

import torchhdf5 as h5
import torchhdf5.h5py as mine
from compare import compare

LIBRARIES = {"ours": h5, "theirs": h5py}


@pytest.fixture
def folder(tmp_path):
    for i in range(4):
        with h5py.File(tmp_path / f"part_{i}.h5", "w") as file:
            file.create_dataset("data", data=np.arange(24.0).reshape(4, 6) + 100 * i, maxshape=(None, 6))
            file.create_dataset("deep/row", data=np.arange(6) * 10 + i)
            file["text"] = [f"{i}{letter}" for letter in "abcd"]
            file["one"] = i
    return tmp_path


def read(path, name="v"):
    """What h5py finds, which has to be what torchhdf5 finds."""
    with h5py.File(path) as file, h5.File(path, other_files="anywhere") as ours:
        value = file[name][()]
        assert np.array_equal(np.asarray(ours[name][()]), value)
        return value


def whole(library, folder, file):
    """Many kinds of parts, with the same calls for both libraries."""
    unlimited = h5py.h5s.UNLIMITED
    source = lambda i, **more: library.VirtualSource(f"part_{i}.h5", "data", shape=(4, 6), **more)  # noqa: E731
    stacked = library.VirtualLayout(shape=(5, 4, 6), dtype="f8")
    joined = library.VirtualLayout(shape=(16, 13), dtype="f4")
    steps = library.VirtualLayout((8, 24), ">f4")
    endless = library.VirtualLayout((3, 4, 6), "f8", maxshape=(3, None, 6))
    lists = library.VirtualLayout((9, 6), "f8")
    rows = library.VirtualLayout((4, 6), "i8")
    numbers = library.VirtualLayout((6,), "i8")
    for i in range(4):
        stacked[i] = source(i)
        joined[4 * i : 4 * i + 4, 1:7] = source(i)
        joined[4 * i : 4 * i + 2, 7:13] = source(i)[2:, :]
        steps[::2, i::4] = source(i)
        steps[1::4, 6 * i : 6 * i + 6] = source(i)[1:3]
        if i < 3:
            endless[i, 0:unlimited, :] = source(i, maxshape=(None, 6))[0:unlimited, :]
        rows[i, ...] = library.VirtualSource(f"part_{i}.h5", "deep/row", shape=(6,))
        numbers[i] = library.VirtualSource(f"part_{i}.h5", "one", shape=())
    lists[[0, 2, 3, 7], :] = source(1)[[0, 1, 2, 3], ...]
    lists[4:7, 1:3] = source(2)[[0, 1, 3], 2:4]
    file.create_virtual_dataset("stacked", stacked)
    file.create_virtual_dataset("joined", joined, fillvalue=-1.5)
    file.create_virtual_dataset("some/steps", steps, fillvalue=7)
    file.create_virtual_dataset("endless", endless, fillvalue=7)
    file.create_virtual_dataset("lists", lists, fillvalue=-1)
    file.create_virtual_dataset("rows", rows)
    file.create_virtual_dataset("numbers", numbers, fillvalue=3)
    file.create_dataset("own", data=np.arange(10))
    with file.build_virtual_dataset("from_own", (3, 5), "i8", fillvalue=2) as layout:
        for i in range(3):
            layout[i] = library.VirtualSource(file["own"])[i : i + 5]
    with file.build_virtual_dataset("texts", (8,), h5py.string_dtype()) as layout:
        for i in range(2):
            layout[4 * i : 4 * i + 4] = library.VirtualSource(f"part_{i}.h5", "text", shape=4)


@pytest.mark.parametrize("version", ["earliest", "latest"])
def test_many_parts(folder, version):
    for name, library in LIBRARIES.items():
        with h5py.File(folder / f"{name}.h5", "w", libver=version):
            pass
        with library.File(folder / f"{name}.h5", "r+") as file:
            whole(library, folder, file)
    for _ in range(2):
        assert compare(folder / "ours.h5") == []
        assert compare(folder / "ours.h5", against=folder / "theirs.h5") == []
        with h5py.File(folder / "part_1.h5", "r+") as file:
            file["data"].resize((7, 6))
            file["data"][4:] = 5
    # Both libraries write the same parts.
    with (
        h5py.File(folder / "ours.h5") as ours,
        h5py.File(folder / "theirs.h5") as theirs,
        h5.File(folder / "ours.h5") as again,
    ):
        for name in ("stacked", "joined", "some/steps", "endless", "rows", "numbers", "from_own"):
            one, other = ours[name].virtual_sources(), theirs[name].virtual_sources()
            assert len(one) == len(other), name
            for ours_, theirs_, native in zip(one, other, again[name].virtual_sources(), strict=True):
                assert ours_[1:3] == theirs_[1:3] == native[1:3]
                assert elements(ours_.vspace) == elements(theirs_.vspace)
                if theirs_.src_space.get_select_type() != h5py.h5s.SEL_ALL:
                    assert elements(ours_.src_space) == elements(theirs_.src_space)


def elements(space):
    """What is selected on each axis, as one of several ways to say it."""
    sides = zip(*space.get_regular_hyperslab(), strict=True)
    return [(start, count * block, stride if count > 1 else 1) for start, stride, count, block in sides]


def test_a_new_file(folder):
    with h5.Writer(folder / "new.h5") as file:
        layout = h5.VirtualLayout((4, 6))
        for i in range(4):
            layout[i] = h5.VirtualSource(f"part_{i}.h5", "data", (4, 6), "f4")[i]
        file.create_virtual_dataset("v", layout)
    assert np.array_equal(read(folder / "new.h5"), [np.arange(6) + 106 * i for i in range(4)])
    assert h5.File(folder / "new.h5")["v"].dtype == torch.float32


def test_joined_datasets(folder):
    paths = [folder / f"part_{i}.h5" for i in range(4)]
    joined = h5.join(paths, "data")
    pieces = h5.join([h5.File(path)["text"] for path in paths])
    (folder / "below").mkdir()
    for path in (folder / "all.h5", folder / "below" / "all.h5"):
        with h5.Writer(path) as file:
            file.create_virtual_dataset("v", joined)
            file.create_virtual_dataset("text", pieces)
        assert np.array_equal(read(path), torch.stack([*joined[:]]).numpy())
        with h5.File(path, other_files="anywhere") as file:
            assert file["text"][...] == pieces[:] == [f"{i}{letter}" for i in range(4) for letter in "abcd"]
            assert file["v"][5, 3] == joined[5, 3]
    # They can move together.
    names = [part.file_name for part in h5.File(folder / "all.h5")["v"].virtual_sources()]
    assert names == [f"part_{i}.h5" for i in range(4)]
    shutil.copytree(folder, folder.parent / "moved")
    # An open file does not go away everywhere.
    del joined, pieces
    for path in paths:
        path.unlink()
    assert read(folder.parent / "moved" / "all.h5").shape == (16, 6)
    with pytest.raises(FileNotFoundError):
        h5.File(folder / "all.h5")["v"][:]


def test_numbers_in_names(folder):
    with h5.File(folder / "all.h5", "w") as file:
        layout = h5.VirtualLayout((0, 6), "f8", maxshape=(None, 6))
        layout[0 : h5.UNLIMITED] = h5.VirtualSource("part_%b.h5", "deep/row", shape=6)
        file.create_virtual_dataset("v", layout, fillvalue=-1)
    assert np.array_equal(read(folder / "all.h5"), np.arange(6) * 10 + np.arange(4)[:, None])
    shutil.copy(folder / "part_0.h5", folder / "part_4.h5")
    assert read(folder / "all.h5").shape == (5, 6)
    shutil.copy(folder / "part_0.h5", folder / "50%b%.h5")
    with h5.File(folder / "all.h5", "r+") as file, h5.File(folder / "50%b%.h5") as source:
        layout = h5.VirtualLayout((4, 6), "f8")
        layout[:] = source["data"]
        file["percent"] = [1]
        file.create_virtual_dataset("v2", layout)
        layout = h5.VirtualLayout(4, "f8")
        layout[:] = h5.VirtualSource("50%%b%.h5", "data", (4, 6))[:, 1]
        file.create_virtual_dataset("v3", layout)
    assert np.array_equal(read(folder / "all.h5", "v2"), np.arange(24).reshape(4, 6))
    assert np.array_equal(read(folder / "all.h5", "v3"), [1, 7, 13, 19])


@pytest.mark.parametrize("seed", range(30))
def test_random_parts(folder, seed):
    dice = random.Random(seed)

    def some(length, count):
        """So many elements of an axis, in one of many ways."""
        step = dice.randint(1, max(1, (length - 1) // max(1, count - 1)))
        start = dice.randint(0, length - (count - 1) * step - 1)
        if dice.random() < 0.4:
            return sorted(dice.sample(range(length), count))
        return slice(start, start + (count - 1) * step + 1, step)

    source = np.arange(9 * 11).reshape(9, 11)
    shape = (dice.randint(6, 14), dice.randint(6, 14), 2)
    expected = np.full(shape, -1)
    with h5py.File(folder / "source.h5", "w") as file:
        file["x"] = source
    layout = h5.VirtualLayout(shape, "i4")
    for _ in range(dice.randint(1, 3)):
        rows, columns = dice.randint(1, 6), dice.randint(1, 6)
        ours, theirs = [some(shape[0], rows), some(shape[1], columns)], [some(9, rows), some(11, columns)]
        # An index can have one list.
        for sides in (ours, theirs):
            if isinstance(sides[0], list) and isinstance(sides[1], list):
                sides[1] = slice(0, columns)
        last = dice.randrange(2)
        layout[(*ours, last)] = h5.VirtualSource("source.h5", "x", (9, 11))[tuple(theirs)]
        expected[(*ours, last)] = source[tuple(theirs)]
    with h5.File(folder / "v.h5", dice.choice("wa")) as file:
        file.create_virtual_dataset("v", layout, fillvalue=-1)
    # Where parts lie on top of each other, the last one counts.
    assert np.array_equal(read(folder / "v.h5"), expected)


def test_a_whole_dataset_for_some_places(folder):
    """These were wrong numbers once: each of the places had all of the source for itself."""
    with h5py.File(folder / "source.h5", "w") as file:
        file["x"], file["wide"] = np.arange(5), np.arange(20).reshape(5, 4)
    layout, wide = h5.VirtualLayout(12, "i8"), h5.VirtualLayout((9, 4), "i8")
    layout[[1, 4, 5, 8, 11]] = h5.VirtualSource("source.h5", "x", 5)
    wide[[0, 1, 4, 6, 7]] = h5.VirtualSource("source.h5", "wide", (5, 4))
    with h5.File(folder / "v.h5", "w") as file:
        file.create_virtual_dataset("v", layout, fillvalue=-1)
        file.create_virtual_dataset("wide", wide, fillvalue=-1)
    assert read(folder / "v.h5").tolist() == [-1, 0, -1, -1, 1, 2, -1, -1, 3, -1, -1, 4]
    expected = np.full((9, 4), -1)
    expected[[0, 1, 4, 6, 7]] = np.arange(20).reshape(5, 4)
    assert np.array_equal(read(folder / "v.h5", "wide"), expected)


def test_texts_and_lists_of_other_files(folder):
    floats, numbers = h5py.vlen_dtype("f4"), h5py.vlen_dtype("i8")
    table = [("name", h5py.string_dtype()), ("number", "i4"), ("list", numbers)]
    for i in range(3):
        with h5py.File(folder / f"kinds_{i}.h5", "w") as file:
            file.create_dataset("lists", (5,), floats)[:] = [np.arange(n * i, dtype="f4") for n in range(5)]
            rows = np.empty(5, table)
            rows["name"], rows["number"] = [f"{i}, {n}" * n for n in range(5)], np.arange(5) + i
            rows["list"][:] = [np.arange(n + i) for n in range(5)]
            file["table"] = rows
            file.create_dataset("short", data=[f"{i}{n}".encode() for n in range(5)], dtype="S5")
    kinds = {"lists": floats, "table": table, "short": "S5"}
    for name, library in LIBRARIES.items():
        with library.File(folder / f"{name}.h5", "w") as file:
            for kind, dtype in kinds.items():
                layout = library.VirtualLayout((4, 5), np.dtype(dtype))
                for i in range(3):
                    layout[i] = library.VirtualSource(f"kinds_{i}.h5", kind, shape=(5,))
                file.create_virtual_dataset(kind, layout)
    assert compare(folder / "ours.h5") == []
    assert compare(folder / "ours.h5", against=folder / "theirs.h5") == []
    file = h5.File(folder / "ours.h5")
    assert file["short"][[2, 0], 3:] == [["23", "24"], ["03", "04"]]
    assert [row[1:3] for row in file["table"].read("name")[2:]] == [["2, 1", "2, 22, 2"], ["", ""]]
    os.rename(folder / "kinds_1.h5", folder / "gone.h5")
    with pytest.raises(FileNotFoundError):
        file["lists"][1]
    assert h5.File(folder / "ours.h5", fill_missing=True)["short"][1] == [""] * 5


def test_copies(folder):
    (folder / "below").mkdir()
    with h5.File(folder / "a.h5", "w") as file:
        file["x"] = torch.arange(6)
        with file.build_virtual_dataset("v", (2, 6)) as layout:
            layout[0] = file["x"]
            layout[1] = h5.VirtualSource("part_1.h5", "deep/row", 6)
        with h5.File(folder / "b.h5", "w") as other:
            file.copy("v", other)
        file.copy("v", "w")
    expected = [np.arange(6), np.arange(6) * 10 + 1]
    for path, name in (("a.h5", "v"), ("a.h5", "w"), ("b.h5", "v")):
        assert np.array_equal(read(folder / path, name), expected)
    assert [part.file_name for part in h5.File(folder / "b.h5")["v"].virtual_sources()] == ["a.h5", "part_1.h5"]


def test_errors(folder):
    source = h5.VirtualSource("part_0.h5", "data", (4, 6), maxshape=(None, 6))
    layout = h5.VirtualLayout((4, 6), "f8")
    for key, part in [
        (0, source),
        (slice(0, 3), source),
        (slice(0, h5.UNLIMITED), source),
        ((slice(None), 0), source[0]),
    ]:
        with pytest.raises(ValueError, match="do not fit"):
            layout[key] = part
    with pytest.raises(IndexError):
        layout[4] = source[0]
    with pytest.raises(IndexError):
        source[:, :, 0]
    with pytest.raises(ValueError, match="selected already"):
        source[0][0]
    with pytest.raises(TypeError):
        layout[:] = torch.zeros(4, 6)
    with pytest.raises(TypeError):
        h5.VirtualSource("part_0.h5", "data")
    with pytest.raises(TypeError):
        h5.VirtualSource("part_0.h5")
    with h5.File(folder / "new.h5", "w") as file:
        with pytest.raises(TypeError, match="dtype"):
            file.create_virtual_dataset("v", h5.VirtualLayout((4, 6)))
        layout[0 : h5.UNLIMITED] = source[0 : h5.UNLIMITED]
        with pytest.raises(ValueError, match="maxshape"):
            file.create_virtual_dataset("v", layout)
        with pytest.raises(TypeError):
            file.create_virtual_dataset("v", torch.zeros(3))
        file["plain"] = [1, 2]
        with pytest.raises(TypeError, match="VirtualLayout"):
            file.create_virtual_dataset("v", file["plain"])
        with pytest.raises(ValueError, match="no virtual dataset"):
            file["plain"].virtual_sources()
        file.create_virtual_dataset("empty", h5.VirtualLayout((2, 2), "i4"), fillvalue=8)
        assert file["empty"][:].tolist() == [[8, 8], [8, 8]] and file["empty"].virtual_sources() == []
        with pytest.raises(NotImplementedError):
            file["empty"][0] = 1
        with pytest.raises(RuntimeError, match="stop"), file.build_virtual_dataset("never", (2, 2), "i4"):
            raise RuntimeError("stop")
        assert list(file) == ["empty", "plain"]
    assert read(folder / "new.h5", "empty").tolist() == [[8, 8], [8, 8]]
    assert os.path.getsize(folder / "new.h5") < 20_000


def selections(dice, shape, count=None):
    """Some elements of a dataset, as several hyperslabs that can be anywhere, or as a single box of so many elements."""
    space = h5py.h5s.create_simple(shape)
    if count is not None:
        sides = [(rows, count // rows) for rows in range(1, count + 1) if count % rows == 0]
        sides = [(rows, columns) for rows, columns in sides if rows <= shape[0] and columns <= shape[1]]
        if not sides:
            return None
        rows, columns = dice.choice(sides)
        space.select_hyperslab((dice.randint(0, shape[0] - rows), dice.randint(0, shape[1] - columns)), (rows, columns))
        return space
    for i in range(dice.randint(1, 4)):
        size = [dice.randint(1, length) for length in shape]
        start = [dice.randint(0, length - many) for length, many in zip(shape, size, strict=True)]
        how = dice.choice([h5py.h5s.SELECT_OR, h5py.h5s.SELECT_XOR]) if i else h5py.h5s.SELECT_SET
        space.select_hyperslab(tuple(start), tuple(size), op=how)
    return space


@pytest.mark.parametrize("seed", range(20))
def test_parts_of_any_form(folder, seed):
    """Those that only the HDF5 library writes: elements that are no regular blocks, and in another shape than here."""
    dice = random.Random(seed)
    with h5py.File(folder / "source.h5", "w") as file:
        file["image"], file["row"] = np.arange(7 * 9).reshape(7, 9), np.arange(63) + 100
        file["room"] = np.arange(3 * 4 * 5).reshape(3, 4, 5) + 200
    made = 0
    for library in (h5py, mine):
        dice.seed(seed)
        with library.File(folder / f"{library.__name__}.h5", "w", libver="latest") as file:
            for i in range(12):
                there_name = dice.choice(["image", "row", "room"])
                there = selections(dice, {"image": (7, 9), "row": (63,), "room": (3, 4, 5)}[there_name])
                count = there.get_select_npoints()
                here = selections(dice, (8, 10), count) if dice.random() < 0.5 else there.copy()
                if not count or here is None:
                    continue
                shape = here.shape
                made += 1
                spaces = here, there
                if library is not h5py:
                    spaces = [library.h5s.create_simple(space.shape) for space in spaces]
                    for space, known in zip(spaces, (here, there), strict=True):
                        space.select_none()
                        for first, last in known.get_select_hyper_blocklist():
                            size = tuple((last - first + 1).tolist())
                            space.select_hyperslab(tuple(first.tolist()), size, op=library.h5s.SELECT_OR)
                about = library.h5p.create(library.h5p.DATASET_CREATE)
                about.set_fill_value(np.array(-1))
                about.set_virtual(spaces[0], b"source.h5", there_name.encode(), spaces[1])
                kind = library.h5t.py_create(np.dtype("i8"))
                library.h5d.create(file.id, f"v{i}".encode(), kind, library.h5s.create_simple(shape), about)
    assert made > 8
    assert compare(folder / "h5py.h5") == []
    assert compare(folder / "torchhdf5.h5py.h5") == []
    assert compare(folder / "torchhdf5.h5py.h5", against=folder / "h5py.h5") == []
    with h5.File(folder / "h5py.h5") as file, h5py.File(folder / "h5py.h5") as theirs:
        for name, data in file.items():
            whole = theirs[name][()]
            for _ in range(5):
                index = tuple(slice(dice.randrange(length), None, dice.randint(1, 3)) for length in whole.shape)
                assert np.array_equal(data[index], whole[index])
            rows = [dice.randrange(len(whole)) for _ in range(4)]
            assert np.array_equal(data[rows], whole[rows])
        first = next(iter(file))
        with h5.File(folder / "copy.h5", "w") as copy:
            file.copy(first, copy, "v")
        assert np.array_equal(read(folder / "copy.h5"), theirs[first][()])
        with mine.File(folder / "h5py.h5") as ours:
            for name in ours:
                (one,), (other,) = ours[name].virtual_sources(), theirs[name].virtual_sources()
                assert one[1:3] == other[1:3]
                assert one.vspace._mask().tolist() == chosen(other.vspace, one.vspace.shape).tolist()
                assert one.src_space._mask().tolist() == chosen(other.src_space, one.src_space.shape).tolist()


def chosen(space, shape):
    """Which elements of a dataset a space of h5py selects."""
    mask = np.zeros(shape, bool)
    for first, last in space.get_select_hyper_blocklist():
        mask[tuple(slice(a, b + 1) for a, b in zip(first, last, strict=True))] = True
    return mask


def test_a_place_of_another_shape(folder):
    with h5py.File(folder / "source.h5", "w") as file:
        file["row"], file["image"] = np.arange(24), np.arange(24).reshape(2, 12)
    for library in (h5py, mine):
        with library.File(folder / f"{library.__name__}.h5", "w") as file:
            layout = library.VirtualLayout((9, 6), "i4")
            layout[1:5] = library.VirtualSource("source.h5", "row", (24,))
            layout[5:7, ::2] = library.VirtualSource("source.h5", "row", (24,))[3:9]
            layout[[0, 7, 8], 1:3] = library.VirtualSource("source.h5", "image", (2, 12))[:, 2:5]
            with pytest.raises(ValueError, match="numbers? of elements"):
                layout[1:5] = library.VirtualSource("source.h5", "row", (24,))[1:]
            file.create_virtual_dataset("v", layout, fillvalue=-1)
        assert np.array_equal(read(folder / "h5py.h5"), read(folder / f"{library.__name__}.h5"))
    layout = h5.VirtualLayout((9, 6), "i4")
    with pytest.raises(ValueError, match="do not fit"):
        layout[1:5] = h5.VirtualSource("source.h5", "row", (24,))
