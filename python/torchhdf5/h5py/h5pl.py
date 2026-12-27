"""The folders in which the HDF5 library looks for filters. They can be changed as there. Nothing looks for them here."""

import os

_folders = [
    os.fsencode(one) for one in os.environ.get("HDF5_PLUGIN_PATH", "/usr/local/hdf5/lib/plugin").split(os.pathsep)
]


def append(search_path):
    _folders.append(search_path)


def prepend(search_path):
    _folders.insert(0, search_path)


def replace(search_path, index):
    _folders[index] = search_path


def insert(search_path, index):
    _folders.insert(index, search_path)


def remove(index):
    del _folders[index]


def get(index):
    return _folders[index]


def size():
    return len(_folders)
