"""Whole files with one call."""

from ._native import File, Writer


def load(path, library="torch", *, threads=None, **options):
    """Everything in a file, in memory: dicts for its groups, and in them tensors, texts and so on.

    `library` and `options` are those of `File`. `file.load()` and `file["group"].load()` do the same for open files.
    """
    with File(path, library, **options) as file:
        return file.load(threads=threads)


def save(path, data, *, attrs=None, replace=False, threads=None, **how):
    """Writes a dict of tensors, texts, numbers and other dicts, which become groups.

    `how` is what `Writer.write` takes, and goes for all of them: `compression`, `level`, `chunks`, `shuffle` and
    `checksum`.
    Unless `replace` is true, there must be no file with this name. The file is there when it is complete.
    """
    with Writer(path, replace=replace, threads=threads) as file:
        for name, one in data.items():
            file.write(name, one, **how)
        if attrs:
            file.set_attrs("/", attrs)
