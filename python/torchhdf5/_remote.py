"""Files that are not on this machine, or that only Python can read."""

import threading


def far(source):
    """An object that knows its `size` and reads many parts at once, for an address or for an open file."""
    if isinstance(source, str):
        try:
            import fsspec
        except ImportError:
            raise ImportError(f"to read {source}, install fsspec and what it needs for this kind of address") from None
        system, path = fsspec.core.url_to_fs(source)
        return Remote(system, path)
    system, path = getattr(source, "fs", None), getattr(source, "path", None)
    if hasattr(system, "cat_ranges") and isinstance(path, str):
        return Remote(system, path)
    return Opened(source)


class Remote:
    """A file on a file system of fsspec."""

    def __init__(self, system, path):
        self.system, self.path = system, path
        self.size = system.size(path)
        if self.size is None:
            raise OSError(f"{path}: the server does not say how long this file is")

    def read_many(self, ranges):
        starts, ends = zip(*ranges)
        return self.system.cat_ranges([self.path] * len(starts), list(starts), list(ends), on_error="raise")


class Opened:
    """A file that is open in Python, of which one thread reads at a time."""

    def __init__(self, file):
        self.file, self.lock = file, threading.Lock()
        self.size = file.seek(0, 2)

    def read_many(self, ranges):
        parts = []
        with self.lock:
            for start, end in ranges:
                self.file.seek(start)
                part = self.file.read(end - start)
                # A file without a buffer may give less than it was asked for.
                while len(part) < end - start and (more := self.file.read(end - start - len(part))):
                    part += more
                parts.append(part)
        return parts

    def __reduce__(self):
        return Opened, (self.file,)
