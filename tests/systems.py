"""What the tests need to know about the system on which they run."""

import multiprocessing
import os
import sys

import pytest

# How a new process can start. Windows cannot copy one.
STARTS = [way for way in ("fork", "spawn") if way in multiprocessing.get_all_start_methods()]

# While a program writes over old bytes, macOS gives others some of the old and some of the new ones, and it gives the file its
# new times only at the end. Nobody can know then, see docs/safety.md. So there, tests put a new file in the place of the old
# one, and what is open stays what it was.
IS_REPLACED = sys.platform == "darwin"


def not_on_windows(why):
    """Leaves a test out on Windows, where something is different or not there."""
    return pytest.mark.skipif(os.name == "nt", reason=why)


def has_links(folder):
    """Whether links to files can be made. Not everybody may do that on Windows."""
    path = folder / "a link"
    try:
        path.symlink_to("nothing")
    except OSError:
        return False
    if made := path.is_symlink():
        path.unlink()
    return made


def most_memory():
    """The most bytes that this process has had in memory at once."""
    if os.name != "nt":
        import resource
        import sys

        most = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return most if sys.platform == "darwin" else most << 10
    import ctypes

    class Counters(ctypes.Structure):
        _fields_ = [("size", ctypes.c_uint32), ("faults", ctypes.c_uint32), ("most", ctypes.c_size_t)]
        _fields_ += [(f"other_{i}", ctypes.c_size_t) for i in range(7)]

    counters = Counters(size=ctypes.sizeof(Counters))
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    this = ctypes.c_void_p(kernel.GetCurrentProcess())
    assert kernel.K32GetProcessMemoryInfo(this, ctypes.byref(counters), counters.size)
    return counters.most
