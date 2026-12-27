"""The folders in which the HDF5 library looks for filters, and torchhdf5 too."""

import os

from .._filters import folders


def append(search_path):
    folders.append(os.fsdecode(search_path))


def prepend(search_path):
    folders.insert(0, os.fsdecode(search_path))


def replace(search_path, index):
    folders[index] = os.fsdecode(search_path)


def insert(search_path, index):
    folders.insert(index, os.fsdecode(search_path))


def remove(index):
    del folders[index]


def get(index):
    return os.fsencode(folders[index])


def size():
    return len(folders)
