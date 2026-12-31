"""How a file uses its room: in pages or not, with lists of what is free, and where new things go."""

import os

import h5py
import numpy as np
import pytest

import torchhdf5 as h5
import torchhdf5.h5py as ours_h5py

BOTH = h5py, ours_h5py
STRATEGIES = {"fsm": 0, "page": 1, "aggregate": 2, "none": 3}


def new_things(dice, file, known, step, is_packed):
    """Puts some datasets into a file, and removes others."""
    for i in range(dice.integers(0, 6)):
        if known and dice.random() < 0.5:
            old = list(known)[dice.integers(len(known))]
            del file[old], known[old]
        array = dice.integers(0, 255, dice.integers(1, dice.choice([100, 9000, 100_000])), "u1")
        name, kind = f"{step}_{i}", dice.random()
        if kind < 0.4:
            file[name] = array
        elif kind < 0.8:
            how = {"compression": "gzip" if dice.random() < 0.5 and is_packed else None}
            how["maxshape"] = (None,) if dice.random() < 0.5 else None
            file.create_dataset(name, data=array, chunks=(min(len(array), int(dice.integers(100, 3000))),), **how)
        else:
            file[name] = array
            file[name].attrs["text"] = "x" * int(dice.integers(1, 3000))
            file[name].attrs["list"] = ["ab", "c" * 50]
        known[name] = array
        if dice.random() < 0.1:
            file.flush()


@pytest.mark.parametrize("seed", range(40))
def test_both_libraries_in_turns(tmp_path, seed):
    """Everything is right after each turn, and both find the same free room. A program that keeps whole pages in memory reads
    the file too. The HDF5 library is strict about all of this.

    It also hangs with some files that have pages and lists, whoever has made them. None of these is one of them. Packed
    chunks are not equally long on all systems, so files with both have none."""
    dice, path, known = np.random.default_rng(seed), tmp_path / "a.h5", {}
    strategy = ["fsm", "page", "page", "aggregate", "none"][seed % 5]
    page = int(dice.choice([1024, 4096, 5000, 1 << 16]))
    block = int(dice.choice([0, 512, 8192]))
    options = {"fs_strategy": strategy, "fs_page_size": page, "fs_persist": bool(dice.random() < 0.8)}
    options |= {"fs_threshold": int(dice.choice([1, 1, 64])), "libver": str(dice.choice(["earliest", "latest"]))}
    options["userblock_size"] = 0 if strategy == "page" and block % page else block
    with BOTH[dice.integers(2)].File(path, "w", **options) as file:
        file.attrs["seed"] = seed
    for step in range(12):
        with BOTH[dice.integers(2)].File(path, "r+", libver=options["libver"]) as file:
            new_things(dice, file, known, step, not options["fs_persist"] or strategy != "page")
        free, habits = [], []
        for library in BOTH:
            with library.File(path) as file:
                assert set(file) == set(known)
                assert all(np.array_equal(file[name][...], array) for name, array in known.items())
                free.append(file.id.get_freespace())
                made = file.id.get_create_plist()
                habits.append((made.get_file_space_strategy(), made.get_file_space_page_size()))
        assert free[0] == free[1] and habits[0] == habits[1]
        assert habits[0][0][0] == STRATEGIES[strategy]
        if strategy == "page":
            assert habits[0][1] == page and (os.path.getsize(path) - options["userblock_size"]) % page == 0
            with h5py.File(path, page_buf_size=4 * page) as file:
                assert all(np.array_equal(file[name][...], array) for name, array in known.items())


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_free_room_is_used_by_the_next_program(tmp_path, strategy):
    """Without a list, nobody knows after a while what was free."""
    sizes = {}
    for keep in (False, True):
        path = tmp_path / f"{keep}.h5"
        with h5.File(path, "w", fs_strategy=strategy, fs_persist=keep) as file:
            file["a"], file["b"] = np.arange(100_000), np.arange(10_000)
        for i in range(5):
            with h5.File(path, "r+", "numpy") as file:
                del file["a"]
            with h5.File(path, "r+", "numpy") as file:
                file["a"], file[f"b{i}"] = np.arange(100_000) + i, np.arange(10_000)
        with h5py.File(path, "r+") as file:
            assert (file["a"][...] == np.arange(100_000) + 4).all()
            file["c"] = np.arange(5)
        with h5.File(path, library="numpy") as file:
            assert file["c"][...].tolist() == [0, 1, 2, 3, 4] and (file["b4"][...] == np.arange(10_000)).all()
        sizes[keep] = path.stat().st_size
    assert sizes[True] < 2_000_000
    assert sizes[False] > 3_000_000


def test_what_is_wrong_with_a_choice(tmp_path):
    path = tmp_path / "a.h5"
    for wrong, error in [
        ({"fs_strategy": "pages"}, ValueError),
        ({"fs_strategy": "page", "fs_page_size": 100}, ValueError),
        ({"fs_strategy": "page", "fs_page_size": 1 << 40}, ValueError),
        ({"fs_strategy": "page", "userblock_size": 512}, ValueError),
        ({"alignment_interval": 0}, ValueError),
        ({"meta_block_size": -1}, ValueError),
        ({"meta_block_size": 1 << 60}, ValueError),
    ]:
        with pytest.raises(error):
            h5.File(path, "w", **wrong)
        assert not path.exists()


@pytest.mark.parametrize("block", [0, 512])
def test_long_parts_begin_at_a_multiple(tmp_path, block):
    """Whoever writes to a parallel file system wants its stripes, and direct reads want whole pages of memory."""
    path = tmp_path / "a.h5"
    rule = {"alignment_threshold": 1000, "alignment_interval": 6000}
    for mode in ("w", "r+"):
        with ours_h5py.File(path, mode, **rule, userblock_size=block if mode == "w" else None) as file:
            for i in range(20):
                file[f"{mode}/long{i}"] = np.full(1000 + i, i, "u1")
                file[f"{mode}/short{i}"] = np.full(999 - i, i, "u1")
            file.create_dataset(f"{mode}/chunks", data=np.arange(10_000), chunks=(500,))
    with h5py.File(path) as file:
        for group in file.values():
            chunks = [group["chunks"].id.get_chunk_info(i).byte_offset for i in range(20)]
            assert all(place % 6000 == 0 for place in chunks)
            assert all(group[f"long{i}"].id.get_offset() % 6000 == 0 for i in range(20))
            assert any(group[f"short{i}"].id.get_offset() % 6000 for i in range(20))
            assert all((group[f"{name}{i}"][...] == i).all() for i in range(20) for name in ("long", "short"))
            assert (group["chunks"][...] == np.arange(10_000)).all()


def test_structures_are_together(tmp_path):
    """With a large block for them, a program on another computer finds all structures with one request."""
    path = tmp_path / "a.h5"
    with ours_h5py.File(path, "w", meta_block_size=1 << 17) as file:
        for i in range(200):
            file[f"some/of/them/{i}"] = np.arange(1000) + i
    whole = path.read_bytes()
    with h5py.File(path) as file:
        places = [thing.id.get_offset() for thing in file["some/of/them"].values()]
        assert min(places) >= 1 << 17
        assert len(whole) < (1 << 17) + 200 * 8192 + 5000
    # Without the numbers, the file still says all about them.
    path.write_bytes(whole[: 1 << 17] + bytes(len(whole) - (1 << 17)))
    with h5py.File(path) as file:
        assert len(file["some/of/them"]) == 200 and all(
            thing.shape == (1000,) for thing in file["some/of/them"].values()
        )


def test_damaged_lists(tmp_path):
    """What cannot be true about free room is no reason to write over something that is there."""
    path = tmp_path / "a.h5"
    with h5py.File(path, "w", fs_strategy="fsm", fs_persist=True) as file:
        for i in range(30):
            file[str(i)] = np.full(1000, i)
        for i in range(0, 30, 3):
            del file[str(i)]
    healthy = path.read_bytes()
    assert b"FSSE" in healthy and b"FSHD" in healthy
    for name in (b"FSSE", b"FSHD"):
        at = healthy.index(name)
        for i in range(4, 80, 3):
            path.write_bytes(healthy[: at + i] + bytes([healthy[at + i] ^ 0x55]) + healthy[at + i + 1 :])
            with h5.File(path, "r+", "numpy") as file:
                for new in range(5):
                    file[f"new{new}"] = np.full(1000, -1)
            with h5py.File(path) as file:
                assert all((file[str(old)][...] == old).all() for old in range(30) if old % 3)
                assert all((file[f"new{new}"][...] == -1).all() for new in range(5))
