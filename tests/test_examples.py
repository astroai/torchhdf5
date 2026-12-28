"""The programs in examples/ run, and learn what is in the files that they make."""

import runpy
from pathlib import Path

import pytest
import torch

EXAMPLES = Path(__file__).parent.parent / "examples"


def program(name):
    """What a program has, without running it."""
    return runpy.run_path(str(EXAMPLES / f"{name}.py"), run_name=name)


def test_pictures(tmp_path):
    it = program("tissue")
    assert it["main"](*it["make_files"](tmp_path), epochs=2) > 0.9


def test_pictures_with_jax(tmp_path):
    pytest.importorskip("jax")
    it = program("tissue_jax")
    assert it["main"](*it["make_files"](tmp_path)) > 0.9


def test_a_robot(tmp_path):
    torch.manual_seed(0)
    it = program("robot")
    path = it["make_file"](tmp_path / "robot.hdf5")
    assert it["main"](path, epochs=6) < 0.8 * it["main"](path, epochs=1)


def test_cells(tmp_path):
    torch.manual_seed(0)
    it = program("cells")
    path = it["make_file"](tmp_path / "cells.h5", cells=1000)
    loss, places = it["main"](path, least=1, epochs=6)
    assert places.shape == (1000, 8) and loss < it["main"](path, least=1, epochs=1)[0] - 0.1


def test_waves(tmp_path):
    it = program("waves")
    assert it["main"](it["make_file"](tmp_path / "waves.h5"), epochs=2) > 0.9


def test_weather(tmp_path):
    it = program("weather")
    assert it["main"](it["make_file"](tmp_path / "pres.nc"), epochs=1) < 0.3


def test_proteins(tmp_path):
    it = program("proteins")
    path = it["make_file"](tmp_path / "proteins.h5", families=20)
    assert it["main"](path, tmp_path / "alike.h5") == 20 * 8 * 5
    table = it["h5"].load(tmp_path / "alike.h5")["alike"]
    # Those of the same family have the same number.
    assert all(one[:-1] == other[:-1] and one != other for one, other in zip(table["protein"], table["other"]))


def test_a_scanner(tmp_path):
    it = program("scanner")
    seen = it["main"](it["make_file"](tmp_path / "scan.h5"), tmp_path / "picture.pgm")
    y, x = torch.meshgrid(torch.linspace(-1, 1, 64), torch.linspace(-1, 1, 64), indexing="ij")
    away = x**2 + y**2
    assert seen[away < 0.4].min() > 100 * seen[away > 0.6].max()
    assert (tmp_path / "picture.pgm").read_bytes().startswith(b"P5 64 64 255\n")


def test_training_goes_on(tmp_path):
    it = program("go_on")
    for name in "all", "stopped":
        (tmp_path / name).mkdir()
    expected = it["main"](tmp_path / "all", steps=300)
    for step in 30, 130, 200, 260:
        with pytest.raises(KeyboardInterrupt):
            it["main"](tmp_path / "stopped", steps=300, stop_at=step)
    found = it["main"](tmp_path / "stopped", steps=300)
    assert len(found) == 300 and torch.equal(found, expected)


def test_an_instrument(tmp_path, monkeypatch):
    # The other process imports the program by its name.
    monkeypatch.syspath_prepend(EXAMPLES)
    import follow

    rows, error = follow.main(tmp_path / "log.h5", seconds=2)
    assert rows % 100 == 0 and rows > 1000 and error < 0.2


def test_all_programs_are_listed_and_tested():
    page, tests = (EXAMPLES / "README.md").read_text(), Path(__file__).read_text()
    for path in EXAMPLES.glob("*.py"):
        assert f"]({path.name})" in page and (f'"{path.stem}"' in tests or f"import {path.stem}" in tests)
