"""The examples in the documentation work, and give what they say."""

import ast
import re
import runpy
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).parent.parent
PAGES = sorted((ROOT / "docs").glob("*.md"))


def blocks(page):
    """The examples of a page, as one program with the same line numbers."""
    lines = page.read_text().splitlines()
    program, is_inside = [], False
    for line in lines:
        if line.startswith("```"):
            is_inside = line == "```python" and not is_inside
            line = ""
        program.append(line if is_inside else "")
    return program


def said(lines, node):
    """What a comment after a value, or in the line below it, says about it, or None if it is only words."""
    comment = re.search(r"  # (.+)$", lines[node.end_lineno - 1])
    below = lines[node.end_lineno] if node.end_lineno < len(lines) else ""
    text = comment[1] if comment else below.removeprefix("# ") if below.startswith("# ") else ""
    is_value = re.match(r"[\[({'\d]|(True|False|None|tensor|torch\.|<)", text)
    return text if is_value else None


class Checked(ast.NodeTransformer):
    """Values with a comment that says what they are go to a function that looks at both."""

    def __init__(self, lines):
        self.lines = lines

    def visit_Expr(self, node):
        text = said(self.lines, node)
        if text is None:
            return node
        call = ast.Call(ast.Name("_check", ast.Load()), [node.value, ast.Constant(text), ast.Constant(node.lineno)], [])
        return ast.copy_location(ast.Expr(call), node)


@pytest.mark.parametrize("page", [page for page in PAGES if page.name != "api.md"], ids=lambda page: page.stem)
def test_examples(page, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def check(value, text, line):
        assert same(value, text), f"{page.name}:{line}: {value!r}"

    lines = blocks(page)
    program = ast.fix_missing_locations(Checked(lines).visit(ast.parse("\n".join(lines))))
    exec(compile(program, page.name, "exec"), {"__name__": "docs", "_check": check})


def same(value, text):
    if text.startswith("torch.device"):
        return repr(value) == text.replace("torch.", "").replace("'cpu'", "type='cpu'")
    shown = repr(tuple(value) if isinstance(value, torch.Size) else value)
    if text.startswith(("(", "[", "{")) and "tensor" not in text and "torch" not in text:
        return ast.literal_eval(text) == (tuple(value) if isinstance(value, torch.Size) else value)
    return " ".join(shown.split()) == " ".join(text.split())


def test_reference_is_current():
    page = runpy.run_path(str(ROOT / "docs" / "reference.py"))["page"]()
    assert (ROOT / "docs" / "api.md").read_text() == page, "run python docs/reference.py"


def test_all_pages_are_listed():
    index = (ROOT / "README.md").read_text()
    assert all(f"docs/{page.name}" in index for page in PAGES), [page.name for page in PAGES]


def test_links():
    """Links to other pages, and to their headlines, lead somewhere."""
    for page in [ROOT / "README.md", *PAGES]:
        for target in re.findall(r"\]\((?!https?:)([^)]+)\)", page.read_text()):
            path, _, headline = target.partition("#")
            other = page.parent / path if path else page
            assert other.exists(), f"{page.name}: {target}"
            titles = (
                [
                    re.sub(r"[^\w\- ]", "", line.lstrip("# ").lower()).replace(" ", "-")
                    for line in other.read_text().splitlines()
                    if line.startswith("#")
                ]
                if other.suffix == ".md"
                else []
            )
            assert not headline or headline in titles, f"{page.name}: {target}"
