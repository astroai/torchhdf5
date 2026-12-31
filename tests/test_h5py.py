"""`torchhdf5.h5py` gives exactly what h5py gives."""

import os
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

import torchhdf5.h5py as ours_h5py
from alike import compare
from files import VERSIONS, WRITERS, write
from real import packed, paths, unpacked
from test_parity import hdf_group


def test_tests_of_h5py():
    program = [sys.executable, str(Path(__file__).with_name("h5py_own.py")), "-rf", "--tb=short"]
    outside = {name: value for name, value in os.environ.items() if not name.startswith("PYTEST")}
    done = subprocess.run(program, capture_output=True, text=True, env=outside)
    assert done.returncode == 0, done.stdout


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("what", [*WRITERS, "tree"])
def test_generated_files(tmp_path, what, version):
    assert compare(write(tmp_path / "file.h5", what, version)) == []


@pytest.mark.parametrize("path", paths(), ids=lambda path: path.name)
def test_real_files(path):
    assert compare(path) == []


# What is different in the files with which the HDF Group tests its library.
KNOWN = {
    "tcomplex.h5": "h5py takes floats of 128 bits for some of 80 bits",
    "tcomplex_be.h5": "h5py does not turn around the bytes of numbers in lists",
    "tmisc38b.h5": "a type with a thousand bytes for 32 bits",
    **dict.fromkeys(["tlayouto.h5", "h5repack_layouto.h5"], "a dataset of 2^63 bytes, of which none is there"),
}


@pytest.mark.filterwarnings("ignore:invalid value encountered")
@pytest.mark.parametrize("path", hdf_group(), ids=lambda path: path.name)
def test_files_of_the_hdf_group(path):
    assert bool(compare(path)) == (path.name in KNOWN)


# The same for the files with which other programs are tested.
KNOWN_ARCHIVES = {
    "gdalautotest": {},
    "tables": {
        "nested_vlen_leaf.h5": "h5py takes numbers of the fill value for a list",
        **dict.fromkeys(["vlen_layouts.h5", "vlunicode_endian.h5"], "h5py does not turn around numbers in lists"),
        "wide_enum_leaf.h5": "another error for whole numbers of 16 bytes",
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
    assert {path.name for path in unpacked(name, tmp_path) if compare(path)} == set(KNOWN_ARCHIVES[name])


TABLE = np.dtype([("name", "S7"), ("place", "f8", (2,)), ("count", "<i2"), ("big", ">u4"), ("is_good", "?")])


def values(dtype, shape, dice):
    """Something of any type."""
    dtype = np.dtype(dtype)
    if dtype.names:
        array = np.zeros(shape, dtype)
        for name in dtype.names:
            array[name] = values(dtype[name].base, (*np.shape(array), *dtype[name].shape), dice)
        return array
    numbers = dice.integers(0, 100, shape)
    if dtype.kind in "SU":
        return np.array(numbers).astype(dtype)
    return np.array(numbers).astype(dtype)


def types(h5):
    """For each type, how h5py writes some data of it."""
    plain = [
        "i1",
        "u1",
        "<i2",
        ">i2",
        "<u4",
        ">i8",
        "u8",
        "f2",
        "<f4",
        ">f4",
        "<f8",
        ">f8",
        "c8",
        ">c16",
        "?",
        "g",
        "G",
    ]
    return [*plain, "S5", "S300", "V6", TABLE, np.dtype([("a", TABLE), ("b", "i4", (2, 3))], align=True)]


def write_datasets(h5, file):
    dice = np.random.default_rng(0)
    for i, dtype in enumerate(types(h5)):
        data = values(dtype, (13, 7), dice)
        file[f"plain/{i}"] = data
        file.create_dataset(f"one/{i}", data=data[2, 3])
        file.create_dataset(f"some/{i}", (13, 7), dtype, chunks=(5, 3), compression="gzip", shuffle=True)
        file[f"some/{i}"][2:9, ::2] = data[2:9, ::2]
        file.create_dataset(f"grows/{i}", data=data, maxshape=(None, 7), fletcher32=True, compression="lzf")
        file[f"grows/{i}"].resize(20, axis=0)
        file[f"grows/{i}"][-1] = data[0]
        file.attrs[f"many {i}"], file.attrs[f"one {i}"] = data[0], data[0, 0]
        file[f"plain/{i}"].attrs.create("this", data[:2, :2], dtype=np.dtype(dtype))
        file.create_dataset(f"filled/{i}", (4,), dtype, fillvalue=data[1, 1])
        file.create_dataset(f"empty/{i}", data=h5.Empty(dtype))


def write_special_types(h5, file):
    words = ["", "one", "zwölf", "日本"]
    text, short = h5.string_dtype(), h5.string_dtype("utf-8", 9)
    file["texts"] = words
    file["bytes"] = [b"a", b"bc"]
    file["text"] = "just one"
    file.create_dataset("short", data=[word.encode() for word in words], dtype=short)
    file.create_dataset("ascii", data=["a", "b"], dtype=h5.string_dtype("ascii"))
    file.create_dataset("later", (3, 2), text)[1] = ["x", "yz"]
    file.create_dataset("with default", (3,), text, fillvalue="nothing")
    lists = file.create_dataset("lists", (3,), h5.vlen_dtype("i4"))
    lists[0], lists[2] = [1, 2, 3], np.arange(5.0)
    file.create_dataset("lists of texts", (2,), h5.vlen_dtype(text))[1] = np.array(["a", "bc"], text)
    colour = h5.enum_dtype({"RED": 0, "GREEN": 1, "BLUE": 42}, basetype="u1")
    file.create_dataset("colours", data=[0, 42, 1], dtype=colour)
    file["times"] = np.array(["2020-01-01", "NaT"], "M8[D]").astype(h5.opaque_dtype("M8[D]"))
    row = np.dtype([("name", text), ("colour", colour), ("many", h5.vlen_dtype("f4")), ("where", h5.ref_dtype)])
    rows = np.empty(2, row)
    rows["name"], rows["colour"] = ["x", "y"], [1, 0]
    rows["many"][0], rows["many"][1] = np.arange(2, dtype="f4"), np.arange(0, dtype="f4")
    rows["where"][0], rows["where"][1] = file["texts"].ref, file.ref
    file["rows"] = rows
    file["rows"].attrs["same"] = rows
    file["places"] = np.array([file["texts"].ref, h5.Reference()], h5.ref_dtype)
    file["parts"] = np.array([file["lists"].regionref[1:], file["later"].regionref[:2, 1]], h5.regionref_dtype)
    file["named"] = row
    file.create_dataset("of a named type", (2,), file["named"])
    for name, value in {"text": "ü", "texts": words, "bytes": b"ab", "none": h5.Empty("f4"), "bool": True}.items():
        file.attrs[name] = value
    file.attrs["place"], file.attrs["part"] = file["texts"].ref, file["lists"].regionref[:1]
    file.attrs["list"] = np.array([[1, 2], [3, 4]])
    file.attrs.modify("list", [[5, 6], [7, 8]])


def write_tree(h5, file):
    for name in ("b", "a", "ä/ö", "c/d/e"):
        file.create_group(name).attrs["name"] = name
    ordered = file.create_group("ordered", track_order=True)
    ordered.update({"z": 1, "y": 2, "x": 3})
    for place in ordered.attrs, file.create_group("updated"):
        place.update()
        place.update({"a": 1, "b": 2}, bb=3)
        place.update([("c", 4.5)])
        place.update(d=5)
    file["updated"].attrs.update(ordered.attrs)
    file["a/x"], file["a/y"] = np.arange(4), np.arange(3)
    file["again"], file["soft"] = file["a/x"], h5.SoftLink("/a/x")
    file["nowhere"], file["elsewhere"] = h5.SoftLink("/no"), h5.ExternalLink("other.h5", "/x")
    file["a/x"].make_scale("the x")
    file["grid"] = np.ones((4, 3))
    file["grid"].dims[0].label = "first"
    file["grid"].dims[0].attach_scale(file["a/x"])
    file.copy("a", "copy")
    file.move("b", "c/b")
    del file["ä/ö"]
    layout = h5.VirtualLayout((2, 4), "i8", maxshape=(None, 4))
    layout[0], layout[1, 1:3] = h5.VirtualSource(file["a/x"]), h5.VirtualSource(file["a/x"])[:2]
    file.create_virtual_dataset("virtual", layout, fillvalue=-7)


@pytest.mark.parametrize("version", ["earliest", "latest"])
@pytest.mark.parametrize("program", [write_datasets, write_special_types, write_tree])
def test_programs_write_the_same(tmp_path, program, version):
    paths = []
    for module in (h5py, ours_h5py):
        paths.append(tmp_path / module.__name__ / "file.h5")
        paths[-1].parent.mkdir()
        with module.File(paths[-1], "w", libver=version) as file:
            program(module, file)
    right, ours = paths
    assert compare(ours, right, h5py) == []
    assert compare(ours) == []


LARGE = {
    "fixed": None,
    "with room": (1 << 18, 1 << 18),
    "first axis": (None, 1 << 17),
    "last axis": (1 << 17, None),
    "both axes": (None, None),
}


@pytest.mark.parametrize("version", ["earliest", "v110", "latest"])
@pytest.mark.parametrize("compression", [None, "gzip"])
@pytest.mark.parametrize("kind", LARGE)
def test_chunks_of_a_large_dataset_with_few_of_them(tmp_path, kind, compression, version):
    shape = (1 << 14, 1 << 14)
    places = [(0, 0), (0, 5000), (17, 3), (5000, 7000), (9000, 0), (9000, 1), (shape[0] - 1, shape[1] - 1)]
    corners = sorted({(row // 16 * 16, column // 512 * 512) for row, column in places})
    with h5py.File(tmp_path / "file.h5", "w", libver=version) as file:
        options = {"chunks": (16, 512), "maxshape": LARGE[kind], "compression": compression}
        data = file.create_dataset("large", shape, "f4", **options)
        for i, place in enumerate(places):
            data[place] = i + 1
        chunks = [data.id.get_chunk_info(i) for i in range(data.id.get_num_chunks())]
        size = data.id.get_storage_size()
    with ours_h5py.File(tmp_path / "file.h5", "r+") as file:
        data = file["large"]
        ours = [data.id.get_chunk_info(i) for i in range(data.id.get_num_chunks())]
        assert [chunk.chunk_offset for chunk in ours] == corners
        # The HDF5 library has wrong places in its list if only the last axis has no end.
        if kind != "last axis" or version == "earliest":
            assert ours == sorted(chunks, key=lambda chunk: chunk.chunk_offset)
        assert data.id.get_storage_size() == size
        assert [data[place] for place in places] == [1, 2, 3, 4, 5, 6, 7]
        file.copy("large", "copy")
        file["copy"].resize((16, 512))
        file["copy"][0, 1] = 8
    with h5py.File(tmp_path / "file.h5") as file:
        assert file["large"][9000, 1] == 6
        assert file["copy"][:].sum() == 9


def test_a_shape_that_nobody_can_read(tmp_path):
    with ours_h5py.File(tmp_path / "file.h5", "w") as file:
        with pytest.raises(ValueError, match="more than 4 EB"):
            file.create_dataset("data", (1 << 60,), "f8", chunks=(1024,))
        assert list(file) == []
        data = file.create_dataset("data", (3,), "f8", chunks=(1024,), maxshape=(None,))
        with pytest.raises(ValueError, match="more than 4 EB"):
            data.resize((1 << 60,))
        assert data.shape == (3,)
        # So much is fine. For these questions, the HDF5 library asks for each of 2^48 chunks.
        data.resize((1 << 58,))
        assert (data[1 << 57], data.id.get_storage_size(), data.id.get_num_chunks()) == (0, 0, 0)


@pytest.mark.parametrize("mode", ["r", "r+", "a", "w", "x"])
def test_errors_of_the_system_have_its_numbers(tmp_path, mode):
    for path in tmp_path, tmp_path / "none" / "file.h5":
        errors = []
        for module in (h5py, ours_h5py):
            with pytest.raises(OSError) as error:
                module.File(path, mode)
            errors.append((type(error.value), error.value.errno))
        assert errors[0] == errors[1]
        assert error.value.filename == str(path)


def test_numbers_that_numpy_does_not_know(tmp_path):
    types = pytest.importorskip("ml_dtypes")
    numbers = np.arange(12).reshape(3, 4).astype(types.bfloat16)
    small = np.arange(5).astype(types.float8_e4m3fn)

    def program(file):
        file["numbers"] = numbers
        file["numbers"][0] = numbers[2]
        file.create_dataset("packed", data=small, chunks=(2,), compression="gzip")
        file.attrs["numbers"] = numbers
        data = file["numbers"]
        out = np.zeros((3, 4), numbers.dtype)
        data.read_direct(out)
        with pytest.raises(OSError, match="no appropriate function"):
            data.astype("f4")[:]
        return [
            *(data[()], data[1], data[1, 1], file.attrs["numbers"], file["packed"][1:]),
            *(out, np.asarray(data, dtype=numbers.dtype), data.astype(numbers.dtype)[1:], np.array(data)),
        ]

    answers = []
    for module in (h5py, ours_h5py):
        with module.File(tmp_path / f"{module.__name__}.h5", "w") as file:
            answers.append(program(file))
    for right, ours in zip(*answers, strict=True):
        assert (right.dtype, right.shape, right.tobytes()) == (ours.dtype, ours.shape, ours.tobytes())


@pytest.mark.parametrize("names", [("r", "i"), ("re", "im"), ("real", "imag"), ("x", "y")])
@pytest.mark.parametrize("number", ["f2", "<f4", ">f8", "i2"])
def test_one_half_of_complex_numbers(tmp_path, names, number):
    """MATLAB and others have pairs with these names, which h5py shows as compounds, and `torchhdf5` as complex numbers."""
    one, other = names
    dtype = np.dtype([(one, number), (other, number)])
    data = np.zeros((4, 5), dtype)
    data[one], data[other] = np.arange(20).reshape(4, 5), -np.arange(20).reshape(4, 5)
    mask = data[one] % 3 == 1
    keys = [..., 1, (slice(1, 3), 2), [0, 3], (0, 0), mask, mask[:, 0]]
    files = []
    for module, name in ((h5py, "theirs.h5"), (ours_h5py, "ours.h5")):
        with h5py.File(tmp_path / name, "w") as file:
            file["pairs"], file["packed"] = data, 0
            del file["packed"]
            file.create_dataset("packed", data=data, chunks=(3, 2), compression="gzip")
        with module.File(tmp_path / name, "r+") as file:
            seen = []
            for dataset in file.values():
                if dataset.dtype.names is None:  # h5py has complex numbers itself for this pair
                    continue
                read = [dataset[(*(key if isinstance(key, tuple) else (key,)), part)] for key in keys for part in names]
                read += [dataset.fields(one)[1:3], dataset.fields([other])[2], dataset[one, other]]
                dataset[one, 1] = 7
                dataset[2, other] = np.arange(5)
                dataset[mask, one] = 3
                dataset[mask, other] = np.arange(mask.sum())
                dataset[3, 4, one] = 9
                seen += [*read, dataset[...]]
            files.append(seen)
    theirs, ours = files
    assert len(theirs) == len(ours)
    for wanted, found in zip(theirs, ours):
        assert found.dtype == wanted.dtype and np.array_equal(found, wanted)
    assert compare(tmp_path / "ours.h5") == []


def test_notes_about_what_is_in_lists(tmp_path):
    """h5py keeps some notes about the types of what it takes out of lists, and leaves others out."""
    named = h5py.enum_dtype({"A": 1, "B": 2}, "i4")
    row = np.dtype([("text", "S3"), ("named", named), ("number", "f4")])
    types = [np.dtype("S5"), h5py.string_dtype("utf-8", 7), row, named, np.dtype("V3"), np.dtype("f8")]
    with h5py.File(tmp_path / "lists.h5", "w") as file:
        for i, dtype in enumerate(types):
            file.create_dataset(str(i), (2,), h5py.vlen_dtype(dtype))[0] = np.zeros(2, dtype)
    assert compare(tmp_path / "lists.h5") == []


def rare_type(h5, dice):
    """A type that no computer has, and the data for it."""
    is_float = bool(dice.random() < 0.5)
    # h5py cannot read whole numbers of three bytes, and of single bytes from the other side.
    size = int(dice.choice([1, 2, 3, 4, 8] if is_float else [2, 4, 8]))
    order = dice.choice(["LE", "BE"])
    bits = 8 * size
    start = getattr(h5.h5t, f"{'IEEE_F64' if is_float else 'STD_I64'}{order}")
    if is_float:
        # The library wants numbers in at least half of the bits.
        exponent = int(dice.integers(2, min(12, bits - 1)))
        mantissa = int(dice.integers(max(1, bits // 2 - exponent + 1), min(53, bits - exponent)))
        at, bias = int(dice.integers(bits - exponent - mantissa)), int(dice.integers(1, 1 << exponent))
        made = start.copy()
        made.set_fields(at + mantissa + exponent, at + mantissa, exponent, at, mantissa)
        made.set_size(size)
        made.set_ebias(bias)
        # Without the numbers that are too small or too large, which the library cuts off.
        powers = dice.integers(max(1 - bias, -1000), min((1 << exponent) - 2 - bias, 1000), 30, endpoint=True)
        data = np.ldexp(1 + np.floor(dice.random(30) * 2.0**mantissa) / 2.0**mantissa, powers) * dice.choice(
            [-1, 1], 30
        )
        data = np.append(data, [0, np.inf, -np.inf])
    else:
        count, is_signed = int(dice.integers(bits // 2 + 1, bits + 1)), bool(dice.random() < 0.5)
        at = int(dice.integers(bits - count + 1))
        made = start.copy()
        made.set_offset(0)
        made.set_precision(count)
        made.set_size(size)
        made.set_offset(at)
        made.set_sign(h5.h5t.SGN_2 if is_signed else h5.h5t.SGN_NONE)
        room = np.iinfo(f"{'i' if is_signed else 'u'}{size}")
        data = dice.integers(room.min, room.max, 30, room.dtype, endpoint=True)
    return made, data


@pytest.mark.parametrize("seed", range(40))
def test_numbers_of_rare_forms(tmp_path, seed):
    """Numbers with 12 bits or an exponent of 3: numbers that do not fit become the nearest that do."""
    for module, name in ((h5py, "theirs.h5"), (ours_h5py, "ours.h5")):
        with module.File(tmp_path / name, "w") as file:
            made, data = rare_type(module, np.random.default_rng(seed))
            file.create_dataset("x", data=data.astype(made.dtype), dtype=made)
            file.create_dataset(
                "packed", data=data.astype(made.dtype), dtype=file["x"].id.get_type(), chunks=(7,), compression="gzip"
            )
            file["packed"][3:5] = data[8:10].astype(made.dtype)
            file.attrs.create("x", data[:3].astype(made.dtype), dtype=module.Datatype(made))
            file.attrs.create("usual", data[:3].astype(made.dtype), dtype=made)
    with h5py.File(tmp_path / "theirs.h5") as theirs, h5py.File(tmp_path / "ours.h5") as ours:
        for name in ("x", "packed"):
            assert ours[name].id.get_type().encode() == theirs[name].id.get_type().encode()
            assert np.array_equal(ours[name][()], theirs[name][()])
        for name in theirs.attrs:
            assert ours.attrs.get_id(name).get_type().encode() == theirs.attrs.get_id(name).get_type().encode()
            assert np.array_equal(ours.attrs[name], theirs.attrs[name])
    assert compare(tmp_path / "ours.h5") == []


def test_new_bit_fields(tmp_path):
    for module, name in ((h5py, "theirs.h5"), (ours_h5py, "ours.h5")):
        with module.File(tmp_path / name, "w") as file:
            for kind in ("STD_B8LE", "STD_B16BE", "STD_B32LE", "STD_B64BE"):
                made = getattr(module.h5t, kind)
                file.create_dataset(kind, data=np.arange(5, dtype=made.dtype), dtype=module.Datatype(made))
                file.attrs.create(kind, np.arange(3, dtype=made.dtype), dtype=module.Datatype(made))
    with h5py.File(tmp_path / "theirs.h5") as theirs, h5py.File(tmp_path / "ours.h5") as ours:
        for name, dataset in theirs.items():
            assert ours[name].id.get_type().encode() == dataset.id.get_type().encode()
            assert ours[name].id.get_type().get_class() == h5py.h5t.BITFIELD
            assert np.array_equal(ours[name][()], dataset[()])
            assert ours.attrs.get_id(name).get_type().encode() == theirs.attrs.get_id(name).get_type().encode()
    assert compare(tmp_path / "ours.h5") == []


def test_filters_that_nobody_has(tmp_path):
    """Their chunks are written without them."""
    data, answers = np.arange(60, dtype="u2").reshape(6, 10), []
    for module, name in ((h5py, "theirs.h5"), (ours_h5py, "ours.h5")):
        with module.File(tmp_path / name, "w") as file:
            options = {"chunks": (3, 5), "compression": 300, "compression_opts": (1, 2)}
            with pytest.raises(ValueError, match="Unknown compression filter number: 300"):
                file.create_dataset("x", data=data, **options)
            made = file.create_dataset("x", data=data, shuffle=True, allow_unknown_filter=True, **options)
            assert np.array_equal(made[()], data)
            answers.append((made._filters, made.compression, made.compression_opts, made.shuffle))
            answers[-1] += tuple(
                (made.id.get_chunk_info(i).filter_mask, made.id.get_chunk_info(i).size) for i in range(4)
            )
    assert answers[0] == answers[1]
    assert compare(tmp_path / "ours.h5") == []


def write_references(path):
    """Objects that lead to each other."""
    with h5py.File(path, "w") as file:
        for letter in "abcde":
            file[letter] = np.arange(4) + ord(letter)
        file["g/in/x"] = [1.0, 2.0]
        file["g/in/loop"] = file["g"]
        for one, other in ("ab", "bc", "ca", "dg"):
            file[one].attrs["to"] = file[other].ref
        file["d"].attrs["nowhere"] = h5py.Reference()
        file["d"].attrs["part"] = file["e"].regionref[1:3]
        file["g"].attrs["several"] = np.array([file["g/in/x"].ref, file["a"].ref], h5py.ref_dtype)
        file.create_dataset("flat", (2,), h5py.ref_dtype)[0] = file["a"].ref
        packed = file.create_dataset("packed", (3,), h5py.ref_dtype, chunks=(2,), compression="gzip")
        packed[0], packed[2] = file["packed"].ref, file["d"].ref


def with_references(file):
    """What is there, with everything to which references lead."""

    def follow(value, depth):
        if isinstance(value, np.ndarray):
            return [follow(one, depth) for one in value]
        if not value or depth > 3:
            return bool(value)
        if isinstance(value, h5py.RegionReference):
            return file[value][value].tolist()
        return describe(file[value], depth + 1)

    def describe(thing, depth=0):
        attributes = {name: follow(value, depth) for name, value in thing.attrs.items()}
        if isinstance(thing, h5py.Group):
            return "group", attributes, sorted(thing)
        return "dataset", attributes, follow(thing[()], depth) if thing.dtype.kind == "O" else thing[()].tolist()

    found = []
    for name, thing in file.items():
        # The number behind it is the place of the copy.
        found.append((name.rstrip("0123456789"), describe(thing)))
        if isinstance(thing, h5py.Group):
            thing.visititems(lambda name, thing: found.append((name, describe(thing))))
    return sorted(found, key=repr)


@pytest.mark.parametrize("name", ["a", "d", "g", "flat", "packed", "/"])
@pytest.mark.parametrize("is_same", [True, False])
@pytest.mark.parametrize("more", [{}, {"shallow": True}, {"without_attrs": True}])
def test_copies_with_all_that_references_lead_to(tmp_path, name, is_same, more):
    if is_same and name == "/":
        pytest.skip("a file does not fit into itself")
    answers = []
    for module in (h5py, ours_h5py):
        source, other = tmp_path / f"{module.__name__}.h5", tmp_path / f"{module.__name__} copy.h5"
        write_references(source)
        if module is h5py and (name in ("packed", "/") or is_same and name == "flat"):
            continue  # The library ends the program for chunks with references, and leaves some as they are.
        with module.File(source, "r+") as file:
            if is_same:
                file.copy(name, "new", expand_refs=True, **more)
            else:
                with module.File(other, "w") as goal:
                    file.copy(name, goal, "new", expand_refs=True, **more)
        path = source if is_same else other
        assert compare(path) == []
        with h5py.File(path) as file:
            answers.append(with_references(file))
    assert len(answers) == 1 or answers[0] == answers[1]
    if name == "packed" and not is_same:
        new, there = dict(answers[-1])["new"], [follow for follow, _ in answers[-1]]
        assert new[2][1] is False and new[2][2][2] == [100, 101, 102, 103]
        assert len(there) == (2 if more.get("without_attrs") else 9)
