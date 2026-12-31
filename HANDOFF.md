# Handoff: torchhdf5

State on 31 December 2026. For whoever goes on with it, a person or an agent. The [README](README.md) says what it does and
how to work on it, and [docs/safety.md](docs/safety.md) what it promises.

- **What it is.** HDF5 into tensors of PyTorch and JAX, and back, in Rust from the specification, without the HDF5 library
  and NumPy. It knows nothing about astronomy. It stands on [bolide](https://github.com/astroai/bolide) at `952abc6b`,
  which is in its `main`.
- **State.** 2,276 tests for Python pass on Linux with the two sets of files below, and 52 for Rust. h5py's own tests and
  those of eleven packages that use h5py run on it. GitHub runs all tests that need no other files on Linux with x86 and
  ARM, on macOS and on Windows. It answers 6 times as fast as h5py. It is not on PyPI.
- **What is new.** Files with a list of their free parts can be made and changed, and so can files in pages, also in turns
  with the HDF5 library (`tests/test_room.py`). `alignment_threshold`, `alignment_interval` and `meta_block_size` say where
  new things go. Files in several parts, as the drivers `family` and `split` of h5py write them, can be read, written and
  changed. So can virtual datasets of any form that the HDF5 library allows. It writes szip. It reads files with an image
  of the metadata cache, some of which HDF5 2.0 itself refuses. `device=` also takes the devices and shardings of JAX.
  `walk()` has the names and the order of h5py's `visititems`, and `read(["x"])` gives a dict also for one name.
  `copy(expand_refs=True)` brings all that references lead to, also where h5py ends the program. `torchhdf5.h5py` writes
  numbers of any form, bit fields, and datasets with filters that it does not know.
- **What the HDF5 library wants of files in pages**, although the specification does not say it: the file ends where a page
  ends, no structure shorter than a page crosses a border, nothing else shares the last page of a longer one, and a list of
  free parts has no spare room. This is so for the lists themselves too. With pages and lists at once, HDF5 2.0 alone hangs
  in `close()`: in one of nine random files with pages of 512 bytes, one of 15 with 1,024, and seldom with 4,096.

## Build and test

    pip install maturin && maturin develop --release && pytest -n 4
    cargo clippy --all-targets --all-features -- -D warnings && cargo fmt --check
    sh module/wheels.sh FOLDER                  # wheels for Linux, macOS and Windows

Without `--release`, room of a file that becomes free is overwritten at once. Then `python tests/edits.py compare 0 1000 25`
finds what is given back too early, which otherwise takes some luck.

Two sets of files are not in the repository. `python tests/real.py FOLDER` fetches real ones, for `TORCHHDF5_DATA=FOLDER`.
`TORCHHDF5_HDF_GROUP=FOLDER` names the unpacked source code of the HDF5 library, with the 458 files of its own tests.

## Open

1. The wheels for musl have not run anywhere, and nothing has run on a GPU since the last change of bolide.
2. torchvisibility names a commit of this repository, and so does torchpulsar. Merge pull requests with a merge commit, so
   that the commits they name stay in `main`.
3. Files with a table of shared messages can be read, but not changed. Files whose metadata is in several parts (the driver
   `multi`) can only be read if they are of the old kind, which says so in its first part.
4. bolide 952abc6b hears of every write on Windows (`steady::watch`, `File`), also while the other program has the file
   open. Here, only the looks that happen again make use of that. The first one compares the times of the file, so
   [docs/safety.md](docs/safety.md#windows) is still right, and the tests that `told` leaves out on Windows are too.

5. A new file of h5py's driver `split` gets only its first part (`-m.h5`), with everything in it. h5py cannot open that
   with the driver, but as a usual file.

A new commit of bolide has to be taken by all libraries that stand on it at the same time, because a module can only have
one. bolide's own `HANDOFF.md` has the list.
