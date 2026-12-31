# Handoff: torchhdf5

State on 31 December 2026. For whoever goes on with it, a person or an agent. The [README](README.md) says what it does and
how to work on it, and [docs/safety.md](docs/safety.md) what it promises.

- **What it is.** HDF5 into tensors of PyTorch and JAX, and back, in Rust from the specification, without the HDF5 library
  and NumPy. It knows nothing about astronomy. It stands on [bolide](https://github.com/astroai/bolide) at `8ca5861c`,
  which is in its `main`.
- **State.** 2,276 tests for Python pass on Linux with the two sets of files below, and 52 for Rust. h5py's own tests and
  those of eleven packages that use h5py run on it. GitHub runs all tests that need no other files on Linux with x86 and
  ARM, on macOS and on Windows. It answers 6 times as fast as h5py. It is not on PyPI.
- **What is new.** Files in several parts, as the drivers `family` and `split` of h5py write them, can be read, written and
  changed. So can virtual datasets of any form that the HDF5 library allows. It writes szip. It reads files with an image of
  the metadata cache, some of which HDF5 2.0 itself refuses. `device=` also takes the devices and shardings of JAX.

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
3. Files with a list of free parts or a table of shared messages can be read, but not changed. Files whose metadata is in
   several parts (the driver `multi`) can only be read if they are of the old kind, which says so in its first part.
4. Free room is not remembered from one session to the next, as in the HDF5 library: a file that is opened and changed many
   times grows.

A new commit of bolide has to be taken by all libraries that stand on it at the same time, because a module can only have
one. bolide's own `HANDOFF.md` has the list.
