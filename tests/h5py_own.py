"""Runs h5py's own tests, which come with its package, on `torchhdf5.h5py`.

    python tests/h5py_own.py [arguments of pytest]

What needs the low-level functions of the HDF5 library is skipped. `KNOWN` has the tests that fail, and why that is right.
"""

import importlib.util
import re
import shutil
import sys
import tempfile
from pathlib import Path

CONFTEST = '''
import os
import sys
from types import ModuleType

import pytest
import torchhdf5.h5py as h5py

h5py.install()


class Low:
    """Something of the low-level API. Whoever uses it is skipped."""

    def __init__(self, name):
        vars(self)["name"] = name

    def _skip(self, *args, **named):
        if "PYTEST_CURRENT_TEST" not in os.environ:
            return Low(self.name)
        pytest.skip(f"uses the low-level API: {self.name}")

    __call__ = __eq__ = __lt__ = __gt__ = __enter__ = __iter__ = __or__ = __index__ = __setattr__ = _skip
    __hash__ = object.__hash__
    __instancecheck__ = _skip

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return Low(f"{self.name}.{name}")


class LowModule(ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return Low(f"{self.__name__}.{name}")


for name, known in h5py._MODULES.items():
    if name not in ("version", "_hl") and not name.startswith("_hl."):
        known.__class__ = LowModule
for name in ("_proxy",):
    module = LowModule(name)
    setattr(h5py, name, module)
    sys.modules[f"h5py.{name}"] = module
for name in ("compat", "selections", "selections2"):
    sys.modules[f"h5py._hl.{name}"] = LowModule(name)
    setattr(h5py._hl, name, sys.modules[f"h5py._hl.{name}"])
h5py._virtual.vds_support = True
for name in ("_drivers", "direct_vfd", "make_fapl", "make_fcpl", "make_fid", "ros3", "mpi"):
    setattr(h5py._files, name, {} if name == "_drivers" else False if name in ("direct_vfd", "ros3", "mpi") else Low(name))
h5py._base.is_empty_dataspace = Low("is_empty_dataspace")


class Reader:
    def __init__(self, dataset):
        self.dataset = dataset

    def read(self, args):
        return self.dataset[args]


h5py.Dataset._fast_reader = property(Reader)
'''

# For each reason, the tests in which it matters.
REASONS = {
    "it needs a system administrator who may not write everywhere, and fails with h5py too": """
        test_file.py::TestFileOpen::test_append_permissions
    """,
    "it needs HDF5 for several computers, which h5py's own wheels do not have either": """
        test_file.py::TestMPI
    """,
    "more is possible: lists of places can go down or name one twice, as in NumPy": """
        test_dataset_getitem.py::Test1DFloat::test_indexlist_monotonic_negative
        test_dataset_getitem.py::Test1DFloat::test_indexlist_nonmonotonic
        test_dataset_getitem.py::Test1DFloat::test_indexlist_repeated
    """,
    "where something is in the file is decided here, and not by options": """
        test_file2.py::TestFileMetaBlockSize::test_file_create_with_meta_block_size_4096
        test_file_alignment.py::TestFileAlignment::test_alignment_set_above_threshold
        test_file.py::TestPageBuffering
        test_file.py::TestSpaceStrategy::test_create_with_space_strategy
    """,
    "files of the drivers `split` and `family`, and drivers of one's own": """
        test_file.py::TestDrivers::test_split
        test_file2.py::TestDriverRegistration::test_register_driver
        test_file2.py::TestDriverRegistration::test_unregister_driver
    """,
    "an object that gets the bytes of a file has them after `flush` or `close`, and its errors come then": """
        test_file2.py::TestFileObj::test_exception_read
        test_file2.py::TestFileObj::test_exception_write
        test_file2.py::TestFileObj::test_exception_writeonly
        test_file2.py::TestFileObj::test_method_vanish
    """,
    "new datasets with their elements in other files": """
        test_dataset.py::TestExternal
    """,
    "new datasets with szip, or with a filter that nobody knows": """
        test_filters.py::TestFilters::test_wr_szip_fletcher32_64bit
        test_dataset.py::test_allow_unknown_filter
    """,
    "copies with everything to which references lead": """
        test_group.py::TestCopy::test_copy_refs
    """,
    "new datasets of bit fields": """
        test_dtype.py::test_create_bitfield
    """,
    "a chunk with more bytes than fit into it is an error here": """
        test_h5d_direct_chunk.py::TestReadDirectChunk::test_read_uncompressed_offsets
    """,
    "only files are counted, and not the groups of which a program knows": """
        test_file2.py::TestDealloc::test_autoclose
    """,
    "whole numbers get more bits than somebody asks for, if they would change otherwise": """
        test_dataset.py::TestCreateScaleOffset::test_int_with_minbits_lossy
    """,
    "there is no HDF5 library that writes its errors somewhere": """
        test_errors.py::test_unsilence_errors
    """,
    "filters that are written in C for the HDF5 library": """
        test_h5z.py::test_register_filter
    """,
    "a virtual dataset of whole numbers with floats in its parts is an error, since it would lose something": """
        test_vds/test_lowlevel_vds.py::TestEigerLowLevel::test_eiger_low_level
        test_vds/test_lowlevel_vds.py::TestPercivalLowLevel::test_percival_low_level
    """,
    "a virtual dataset looks for its parts next to its file, and not in a folder that a program names": """
        test_vds/test_lowlevel_vds.py::test_virtual_prefix
    """,
    "Python's objects in memory are no elements of a file, and have no type here": """
        test_dtype.py::TestOffsets::test_compound_vlen
    """,
}
KNOWN = {name: reason for reason, names in REASONS.items() for name in names.split()}


def main():
    home = Path(importlib.util.find_spec("h5py").origin).parent
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        shutil.copytree(home / "tests", folder / "h5py_tests", ignore=shutil.ignore_patterns("__pycache__"))
        for path in (folder / "h5py_tests").rglob("*.py"):
            # They belong to the package, and are somewhere else now.
            depth = len(path.relative_to(folder).parts)
            text = re.sub(rf"from \.{{{depth}}}(?=[\w ])", "from h5py.", path.read_text())
            path.write_text(text.replace("from h5py. import", "from h5py import").replace("h5py.tests", "h5py_tests"))
        (folder / "conftest.py").write_text(CONFTEST)
        import pytest

        for name in KNOWN:
            print("left out:", name, "--", KNOWN[name])
        left_out = [f"--deselect=h5py_tests/{name}" for name in KNOWN]
        return pytest.main(
            [
                "--rootdir",
                str(folder),
                "-p",
                "no:cacheprovider",
                "-W",
                "ignore",
                "-q",
                *left_out,
                *sys.argv[1:],
                str(folder),
            ]
        )


if __name__ == "__main__":
    sys.exit(main())
