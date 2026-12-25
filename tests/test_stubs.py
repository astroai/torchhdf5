"""The types that editors show are those that are there."""

import ast
from pathlib import Path

import pytest

import torchhdf5 as h5
import torchhdf5._native as native

STUBS = {
    node.name: node
    for node in ast.parse((Path(h5.__file__).parent / "_native.pyi").read_text()).body
    if isinstance(node, ast.ClassDef)
}


def test_all_classes_have_one():
    assert set(STUBS) == {name for name, thing in vars(native).items() if isinstance(thing, type)}


@pytest.mark.parametrize("name", STUBS)
def test_everything_is_there(name):
    written = {node.name for node in STUBS[name].body if isinstance(node, ast.FunctionDef)}
    kind = getattr(native, name)
    there = {member for member in vars(kind) if not member.startswith("_")}
    assert {member for member in written if not member.startswith("_")} == there
    assert all(hasattr(kind, member) for member in written)
