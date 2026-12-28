"""Runs the tests of other packages that use h5py: once with h5py, and once with `torchhdf5.h5py` in its place.

    python tests/packages.py [NAME ...]

The packages have to be installed, and pytest-xdist. Their tests come from the archive on PyPI, or from the repository if they
are not in there. `DIFFERENT` has the tests that only fail with torchhdf5, and why that is right. Any other one is an error.
"""

import argparse
import fnmatch
import glob
import importlib.metadata
import json
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Where the tests are, which are wanted, and variables for them. Some write files with the same names, so they run one by one.
PACKAGES = {
    "anndata": (
        "archive",
        "tests/test_*io*.py tests/test_read*.py tests/test_backed*.py tests/test_*disk.py tests/lazy",
        {},
    ),
    "h5io": ("archive", "h5io -o addopts=", {}),
    "h5netcdf": ("installed", "h5netcdf.tests", {}),
    "hdf5plugin": ("installed", "hdf5plugin.test", {}),
    "hdmf": ("archive", "tests -n0", {}),
    "keras": (
        "https://github.com/keras-team/keras.git",
        "keras/src/saving keras/src/legacy/saving keras/src/callbacks -o addopts=",
        {"KERAS_BACKEND": "torch"},
    ),
    # The names of some tests are drawn at random.
    "minari": ("https://github.com/Farama-Foundation/Minari.git", "tests -k 'not test_minari_show'", {}),
    "nexusformat": ("archive", "tests", {}),
    "pynwb": ("archive", "tests -n0", {}),
    "silx": ("installed", "silx.io silx.opencl", {}),
    "xarray": ("installed", "xarray.tests.backends -k h5netcdf", {}),
}
DIFFERENT = {
    "silx": {
        "A file that is open for writing has no mark, which a program that is killed could not take back": (
            "TestH5pyUtils::test_modes_multi_process"
        ),
        "Its second process sometimes does not start on a busy computer, with h5py too": (
            "TestH5pyUtils::test_modes_multi_process_swmr"
        ),
        "silx tells errors of h5py from others by the name of the module in the traceback": "test_retry_timeout",
    },
    "hdf5plugin": {
        "SPERR is for floats: with h5py it destroys whole numbers, apart from those that are all the same": (
            "TestRegisterFilter::test_register_*"
        ),
    },
    "hdmf": {
        "A file has whole blocks of 4096 bytes, so two small ones can have the same size": "TestExport::test_pop_data",
        "They need the network. Those of h5py do not run, because its wheels cannot read from S3": "TestRos3::test_*_s3",
    },
    "h5netcdf": {
        "They count the calls of a function inside h5py": "test_reading_an_attribute_opens_it_only_when_needed*",
        "torchhdf5 packs a piece of 8 bytes that h5py leaves as it is, and pyfive cannot unpack it here": (
            "test_invalid_netcdf_okay[[]w:h5py-r:pyfive]"
        ),
    },
}

PLUGIN = '''
"""What pytest needs here: a list of all tests that fail."""
import json
import os

counts = {"passed": 0, "failed": set()}


def pytest_runtest_logreport(report):
    if report.failed:
        counts["failed"].add(report.nodeid)
    elif report.when == "call" and report.passed:
        counts["passed"] += 1


def pytest_collectreport(report):
    if report.failed:
        counts["failed"].add(report.nodeid)


def pytest_unconfigure(config):
    if not hasattr(config, "workerinput"):
        with open(os.environ["HDF5_RESULTS"], "w") as file:
            json.dump({"passed": counts["passed"], "failed": sorted(counts["failed"])}, file)
'''


# Python runs this before anything else, since plugins of pytest can import h5py.
FIRST = """
import torchhdf5.h5py

torchhdf5.h5py.install()
"""


def fetch(name, source, cache):
    """A folder with the tests of the version that is installed."""
    version = importlib.metadata.version(name)
    folder = cache / f"{name}-{version}"
    if folder.exists():
        return folder
    cache.mkdir(parents=True, exist_ok=True)
    if source != "archive":
        clone = ["git", "-c", "advice.detachedHead=false", "clone", "-q", "--depth=1"]
        subprocess.run([*clone, f"--branch=v{version}", source, folder], check=True)
        return folder
    with urllib.request.urlopen(f"https://pypi.org/pypi/{name}/{version}/json") as page:
        files = json.load(page)["urls"]
    address = next(file["url"] for file in files if file["packagetype"] == "sdist")
    with tempfile.TemporaryDirectory(dir=cache) as new:
        path, _ = urllib.request.urlretrieve(address, Path(new) / "archive")
        with tarfile.open(path) as archive:
            archive.extractall(Path(new) / "all", filter="data")
        (inner,) = (Path(new) / "all").iterdir()
        inner.rename(folder)
    return folder


def run(library, folder, words, variables, work, processes):
    """What fails with one of the two."""
    work.mkdir(parents=True)
    if folder:
        shutil.copytree(folder, work / "source")
        words = [path for word in words for path in sorted(glob.glob(word, root_dir=folder)) or [word]]
    else:
        (work / "source").mkdir()
        words = ["--pyargs", *words]
    (work / "hdf5_results.py").write_text(PLUGIN)
    if library == "torchhdf5":
        (work / "sitecustomize.py").write_text(FIRST)
    paths = [str(work), str(Path(__file__).parent.parent / "python"), os.environ.get("PYTHONPATH", "")]
    results = work / "results.json"
    environment = {
        **os.environ,
        **variables,
        # All processes have to list the tests in the same order.
        "PYTHONHASHSEED": "0",
        "PYTHONPATH": os.pathsep.join(filter(None, paths)),
        "HDF5_RESULTS": str(results),
    }
    options = ["-q", "-p", "hdf5_results", "-p", "no:cacheprovider", "--tb=short", f"--basetemp={work / 'files'}"]
    if processes > 1 and "-n0" not in words:
        options.append(f"-n{processes}")
    command = [sys.executable, "-m", "pytest", *options, *words]
    with open(work / "output.txt", "w") as output:
        subprocess.run(command, cwd=work / "source", env=environment, stdout=output, stderr=subprocess.STDOUT)
    if not results.exists():
        return {"passed": 0, "failed": [f"no results, see {work / 'output.txt'}"]}
    return json.loads(results.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", help=", ".join(PACKAGES))
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "torchhdf5-packages")
    parser.add_argument("--work", type=Path, help="a new folder for what the tests print and write")
    parser.add_argument("-n", type=int, default=os.cpu_count() // 2, help="processes for each of the two")
    options = parser.parse_args()
    work = options.work or Path(tempfile.mkdtemp(prefix="torchhdf5-packages-"))
    is_fine = True
    for name in options.names or PACKAGES:
        source, words, variables = PACKAGES[name]
        folder = None if source == "installed" else fetch(name, source, options.cache)
        with ThreadPoolExecutor() as pool:
            runs = [
                pool.submit(run, library, folder, shlex.split(words), variables, work / name / library, options.n)
                for library in ("h5py", "torchhdf5")
            ]
            theirs, ours = (done.result() for done in runs)
        known = [pattern for patterns in DIFFERENT.get(name, {}).values() for pattern in patterns.split()]
        only = [test for test in ours["failed"] if test not in theirs["failed"]]
        wrong = [test for test in only if not any(fnmatch.fnmatch(test, f"*{pattern}") for pattern in known)]
        if not theirs["passed"]:
            wrong.append(f"no test has run, see {work / name}")
        print(
            f"{name} {importlib.metadata.version(name)}: {ours['passed']} tests pass, and {theirs['passed']} with h5py. "
            f"{len(only) - len(wrong)} fail for a known reason",
            flush=True,
        )
        for test in wrong:
            print(f"    fails: {test}")
        is_fine = is_fine and not wrong
    print(f"What they have printed is in {work}")
    return 0 if is_fine else 1


if __name__ == "__main__":
    sys.exit(main())
