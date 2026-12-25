"""A new file with one call."""

from ._native import Writer


def save(path, data, *, attrs=None, replace=False, threads=None, **how):
    """Writes a dict of tensors, texts, numbers and other dicts, which become groups.

    `how` is what `Writer.write` takes, and goes for all of them: `compression`, `level`, `chunks` and `shuffle`.
    Unless `replace` is true, there must be no file with this name. The file is there when it is complete.
    """
    with Writer(path, replace=replace, threads=threads) as file:
        for name, one in data.items():
            file.write(name, one, **how)
        if attrs:
            file.set_attrs("/", attrs)
