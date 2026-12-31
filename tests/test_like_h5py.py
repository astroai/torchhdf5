"""What programs do with h5py works here in the same way."""

import pickle

import h5py
import numpy as np
import pytest
import torch

import torchhdf5 as h5


@pytest.fixture(scope="module")
def path(tmp_path_factory):
    path = tmp_path_factory.mktemp("like") / "file.h5"
    with h5py.File(path, "w") as file:
        file["plain"] = np.arange(60, dtype="f4").reshape(12, 5)
        file["days"] = np.arange(12) % 7
        file.create_dataset(
            "packed",
            data=np.arange(84).reshape(12, 7),
            chunks=(5, 3),
            maxshape=(None, 7),
            compression="gzip",
            compression_opts=7,
            shuffle=True,
            fletcher32=True,
            fillvalue=3,
        )
        file.create_dataset("quick", data=np.arange(9.0), compression="lzf")
        file["group/deep/numbers"] = np.ones((3, 3))
        file["group/again"] = file["plain"]
        file["text"] = np.array(["one", "zwei"], dtype=h5py.string_dtype())
        file.create_dataset("no text", (2,), dtype=h5py.string_dtype(), fillvalue="nothing")
        file["table"] = np.zeros(4, [("a", "i4"), ("place", "f8", (3,))])
        file["words"] = np.array([["a", "b"], ["c", "d"]], dtype=h5py.string_dtype())
        file.create_dataset("empty", shape=(0, 4), dtype="f4")
        file.create_group("nothing")
        file["short"] = h5py.SoftLink("/group/deep")
        file["far"] = h5py.ExternalLink("other.h5", "/there")
        file["type"] = np.dtype("f4")
        file["times"] = np.arange(12.0)
        file["times"].make_scale("time")
        file["plain"].dims[0].attach_scale(file["times"])
        file["plain"].dims[0].label = "t"
        file["plain"].dims[1].label = "channel"
    return path


@pytest.fixture
def files(path):
    with h5py.File(path) as theirs, h5.File(path) as ours:
        yield theirs, ours


@pytest.mark.parametrize("arguments", [("r",), (), ("r", "numpy")])
def test_a_file_opens_with_a_mode(path, arguments):
    file = h5.File(path, *arguments)
    assert (file.mode, file.filename) == ("r", str(path))
    file.flush()
    file.close()


def test_choices_of_h5py(path):
    options = {"swmr": False, "libver": "latest", "rdcc_nbytes": 1 << 20, "rdcc_nslots": 521, "locking": False}
    assert len(h5.File(path, mode="r", **options)["plain"]) == 12
    with pytest.raises(TypeError, match='no argument "cash"'):
        h5.File(path, cash=True)


def test_a_library_is_no_mode(path):
    with pytest.raises(ValueError, match='library="numpy"'):
        h5.File(path, "numpy")


def test_which_files_are_hdf5(path, tmp_path):
    other = tmp_path / "other"
    other.write_bytes(b"no" * 1000)
    with h5py.File(tmp_path / "behind.h5", "w", userblock_size=1024):
        pass
    for one in (path, str(path), other, tmp_path / "behind.h5", tmp_path / "missing", tmp_path):
        assert h5.is_hdf5(one) == h5py.is_hdf5(one)


def test_visit(files):
    def names(file):
        all, items = [], []
        file.visit(all.append)
        file.visititems(lambda name, thing: items.append((name, thing.name, getattr(thing, "shape", None))))
        return all, items

    theirs, ours = files
    assert names(ours) == names(theirs)
    assert names(ours["group"]) == names(theirs["group"])


def test_names_of_things_with_several_names(tmp_path):
    """Datasets and groups that are in several groups, in themselves and in the root have the names of h5py."""
    path = tmp_path / "names.h5"
    with h5py.File(path, "w") as file:
        for name in ("p/system/position/step", "p/b", "z/last", "m"):
            file[name] = 1
        for edges in ("p/box/edges", "a/first", "z/again"):
            file[edges] = file["p/system/position"]
        file["p/box/step"], file["a/z"], file["z/root"], file["p/up"] = file["m"], file["z"], file["/"], file["p"]
        file["type"], file["p/a type"] = np.dtype("f4"), h5py.SoftLink("/type")
        file["a/type"] = file["type"]
    with h5py.File(path) as theirs, h5.File(path) as ours:
        for start in ("/", "p", "a", "z", "z/again"):
            group, wanted, found, links = theirs[start], [], [], []
            group.visititems(lambda *item, wanted=wanted: wanted.append((item[0], item[1].name)))
            assert [(name, thing.name) for name, thing in ours[start].walk()] == wanted
            ours[start].visititems(lambda *item, found=found: found.append((item[0], item[1].name)))
            assert found == wanted
            group.visititems_links(lambda *item, links=links: links.append(item))
            datasets = [name for name, link in links if type(link) is h5py.HardLink]
            datasets = [name for name in datasets if isinstance(group[name], h5py.Dataset)]
            every = [name for name, thing in ours[start].walk(all_names=True) if isinstance(thing, h5.Dataset)]
            assert every == datasets


def test_visit_ends_with_an_answer(files):
    for file in files:
        assert file.visit(lambda name: name.upper() if "deep" in name else None) == "GROUP/DEEP"
        assert file.visititems(lambda name, thing: thing if name == "group" else None).name == "/group"
        assert file.visit(lambda name: None) is None


def test_visit_passes_errors_on(files):
    with pytest.raises(ZeroDivisionError):
        files[1].visit(lambda name: 1 / 0)


@pytest.mark.parametrize("name", ["plain", "group", "group/deep/numbers", "group/deep"])
def test_where_something_is(files, name):
    theirs, ours = (file[name] for file in files)
    assert ours.parent.name == theirs.parent.name
    assert ours.file.name == theirs.file.name == "/"
    assert ours.file.filename == theirs.file.filename


def test_the_first_group_is_its_own_parent(files):
    assert files[1].parent.name == files[0].parent.name == "/"


@pytest.mark.parametrize("name", ["plain", "packed", "quick"])
def test_how_it_is_packed(files, name):
    theirs, ours = (file[name] for file in files)
    for about in ("compression", "compression_opts", "shuffle", "fletcher32", "chunks", "maxshape", "fillvalue"):
        assert getattr(ours, about) == getattr(theirs, about), about


def test_fill_values_of_all_types(files):
    ours = files[1]
    assert ours["table"].fillvalue == {"a": 0, "place": [0.0, 0.0, 0.0]}
    assert ours["no text"].fillvalue == "nothing"


@pytest.mark.parametrize("name", ["empty", "nothing", "plain"])
def test_what_is_there_is_true(files, name):
    assert bool(files[0][name]) and bool(files[1][name])


def test_other_types(files):
    theirs, ours = (file["plain"] for file in files)
    for dtype in ("f8", "float16", np.float64, torch.float64, "<f2", np.dtype("f4")):
        found = ours.astype(dtype)
        assert found.dtype == found[...].dtype == found[3, 1:].dtype
        assert np.array_equal(found[3:9], theirs[3:9])
    # NumPy would cut off what is behind the point.
    with pytest.raises(ValueError, match="without losing"):
        ours.astype("i4")[...]
    assert ours.dtype == torch.float32
    assert ours.astype("f8").read(3, dtype="float16").dtype == torch.float16
    again = pickle.loads(pickle.dumps(ours.astype("f8")))
    assert (again.dtype, again.name, again.shape) == (torch.float64, "/plain", (12, 5))


def test_text(files):
    theirs, ours = (file["text"] for file in files)
    assert ours.asstr()[...] == list(theirs.asstr()[...])
    assert ours.asstr("utf-8", "ignore")[1] == "zwei"
    with pytest.raises(TypeError, match="no text"):
        files[1]["plain"].asstr()
    with pytest.raises(ValueError, match="latin-1"):
        ours.asstr("latin-1")


@pytest.mark.parametrize("make", [np.array, torch.tensor])
@pytest.mark.parametrize("name", ["plain", "packed"])
def test_a_mask_for_all_axes(files, name, make):
    theirs, ours = (file[name] for file in files)
    for wanted in (theirs[...] % 7 == 3, theirs[...] > 1000, theirs[...] >= 0):
        found = ours[make(wanted)]
        assert found.dtype == ours.dtype
        assert np.array_equal(found, theirs[wanted])


def test_a_mask_for_some_axes(files):
    theirs, ours = files
    whole = theirs["packed"][...].reshape(2, 6, 7)
    mask = torch.tensor([[True, False, True], [False, False, False]])
    assert whole.shape
    words = ours["words"][mask[:, :2]]
    assert words == ["a"]
    assert ours["empty"][np.zeros((0, 4), bool)].shape == (0,)
    with pytest.raises(IndexError, match="mask"):
        ours["plain"][mask]


@pytest.mark.parametrize("library", ["jax", "numpy"])
def test_masks_for_other_libraries(path, library):
    pytest.importorskip(library)
    dataset = h5.File(path, library=library)["plain"]
    whole = dataset[...]
    assert np.array_equal(dataset[whole > 30], whole[whole > 30])


@pytest.mark.parametrize("make", [np.zeros, torch.zeros])
def test_into_other_memory(files, make):
    theirs, ours = (file["plain"] for file in files)
    truth, found = np.zeros((20, 5), "f4"), make((20, 5), dtype={np.zeros: np.float32}.get(make, torch.float32))
    theirs.read_direct(truth, np.s_[2:6], np.s_[10:14])
    ours.read_direct(found, np.s_[2:6], np.s_[10:14])
    assert np.array_equal(found, truth)


def test_all_chunks(files):
    theirs, ours = (file["packed"] for file in files)
    assert list(ours.iter_chunks()) == list(theirs.iter_chunks())
    for part in (np.s_[3:11, :], np.s_[3:4, 2:7], np.s_[:, 1:2]):
        assert list(ours.iter_chunks(part)) == list(theirs.iter_chunks(part))
    assert list(ours.iter_chunks(np.s_[3:11])) == list(ours.iter_chunks(np.s_[3:11, :]))
    with pytest.raises(TypeError, match="no chunks"):
        files[1]["plain"].iter_chunks()


def test_axes(files):
    theirs, ours = (file["plain"].dims for file in files)
    assert [axis.label for axis in ours] == [axis.label for axis in theirs] == ["t", "channel"]
    assert ours[0].keys() == list(theirs[0].keys()) == ["time"]
    assert len(ours[0]) == 1 and len(ours[1]) == 0
    assert np.array_equal(ours[0][0][...], theirs[0][0][...])
    assert np.array_equal(ours[0]["time"][...], theirs[0]["time"][...])
    assert ours[0][0].name == theirs[0][0].name
    with pytest.raises(KeyError):
        ours[1]["time"]
    with pytest.raises(IndexError):
        ours[2]
    assert files[1]["days"].dims[0].label == "" and files[1]["days"].dims[0].keys() == []


def test_links(files):
    theirs, ours = files
    for name in ("plain", "group", "short", "far", "group/deep/numbers", "short/numbers", "missing", "group/missing"):
        truth, found = theirs.get(name, getlink=True), ours.get(name, getlink=True)
        assert type(found).__name__ == type(truth).__name__
    assert ours.get("short", getlink=True) == h5.SoftLink("/group/deep")
    assert ours.get("far", getlink=True) == h5.ExternalLink("other.h5", "/there")
    assert ours.get("plain", getclass=True) is h5.Dataset
    assert ours.get("group", getclass=True) is h5.Group
    assert ours.get("missing", 5, getclass=True) == 5
    assert ours.get("short", getclass=True, getlink=True) is h5.SoftLink


def test_as_a_tensor(files):
    theirs, ours = (file["plain"] for file in files)
    for tensor in (torch.as_tensor(ours), torch.from_dlpack(ours), torch.tensor(np.asarray(ours))):
        assert np.array_equal(tensor, theirs[...])


def test_rows_that_another_program_adds(tmp_path):
    path = tmp_path / "log.h5"
    with h5py.File(path, "w", libver="latest") as writer:
        rows = writer.create_dataset("rows", (0, 2), maxshape=(None, 2), chunks=(4, 2), dtype="f4")
        writer.swmr_mode = True
        file = h5.File(path, "r", swmr=True)
        ours = file["rows"]
        for count in (3, 10):
            rows.resize(count, axis=0)
            rows[...] = np.arange(2 * count).reshape(count, 2)
            rows.flush()
            ours.refresh()
            assert ours.shape == (count, 2) and len(ours) == count
            assert np.array_equal(ours[...], rows[...])


def test_a_list_with_one_name_gives_a_table(files):
    theirs, ours = (file["table"] for file in files)
    for names in (["a"], ["place"], ["a", "place"]):
        wanted, found = theirs.fields(names)[...], ours.read(names)
        assert list(found) == list(wanted.dtype.names) == names
        assert all(np.array_equal(found[name], wanted[name]) for name in names)
        assert list(ours[names]) == names
    assert torch.equal(ours.read("a"), ours.read(["a"])["a"])
    assert torch.equal(ours["a", :2], ours["a"][:2])
