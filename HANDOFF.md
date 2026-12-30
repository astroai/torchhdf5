# Handoff: torchhdf5

State on 29 December 2026. For whoever goes on with it, a person or an agent. The [README](README.md) says what it does and
how to work on it, and [docs/safety.md](docs/safety.md) what it promises.

- **What it is.** HDF5 into tensors of PyTorch and JAX, and back, in Rust from the specification, without the HDF5 library
  and NumPy. It knows nothing about astronomy. It stands on [bolide](https://github.com/astroai/bolide) at `8983c4bd`.
- **State.** 2,191 tests for Python and 47 for Rust pass on Linux, 159 on Windows in an emulator, and 355 on a cluster's
  shared disk. h5py's own tests and those of eleven packages that use h5py run on it. It answers 6 times as fast as h5py.
  It is private, and not on PyPI.
- **What is new.** Files that another program is still writing can be followed on network disks and on Linux before 6.13.
  h5py is still about 1.4 times as fast at that on such a disk.

## Build and test

    export CARGO_NET_GIT_FETCH_WITH_CLI=true    # bolide is private
    pip install maturin && maturin develop --release && pytest -n 4
    cargo clippy --all-targets --all-features -- -D warnings && cargo fmt --check
    sh module/wheels.sh FOLDER                  # wheels for Linux, macOS and Windows

## Open

1. The wheels for the Mac, for ARM and for musl are built, and have not run anywhere. Windows has only run in Wine.
2. torchvisibility names commit `bd695b2f` of this repository, which is older than `main`. It can move to `main`, together
   with its other dependencies.
3. It does not read selections of single points in virtual datasets, nor files with an image of the metadata cache.

A new commit of bolide has to be taken by all libraries that stand on it at the same time, because a module can only have
one. bolide's own `HANDOFF.md` has the list.
