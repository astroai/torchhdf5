"""Writes docs/api.md from the types and the texts of the package. `python docs/reference.py --check` says if it is old."""

import ast
import inspect
import sys
from importlib import import_module
from pathlib import Path

import torchhdf5 as h5

PAGE = Path(__file__).with_name("api.md")
STUBS = Path(h5.__file__).with_name("_native.pyi")
KINDS = [
    ("Files", ["File", "Group", "Dataset", "Attributes", "Writer", "is_hdf5"]),
    ("Whole files, models and checkpoints", ["load", "save", "load_model", "save_model", "load_keras", "keras_layers"]),
    ("Many files, and training", ["join", "Samples", "Batches", "Each"]),
    ("Files of other programs", ["load_matlab", "load_frame", "load_anndata", "SparseRows", "Decoded"]),
    ("Kinds of values", ["Ragged", "Table", "Categories", "Times", "MatlabObject", "Reference", "Array"]),
    (
        "Links, axes and virtual datasets",
        ["SoftLink", "ExternalLink", "HardLink", "Axes", "Axis", "VirtualLayout", "VirtualSource"],
    ),
    ("Filters", ["register_filter", "forget_filter", "load_filters"]),
    ("Settings", ["keep_unpacked", "UNLIMITED"]),
]
# What Python calls by itself, and says nothing new.
QUIET = {"__enter__", "__exit__", "__new__", "__init__", "__repr__", "__reduce__", "__getstate__", "__setstate__"}

# In place of what Python says about them, such as "Return self[key]."
PYTHONS = {
    "__iter__": "",
    "__len__": "",
    "__getitem__": "",
    "__setitem__": "",
    "__delitem__": "",
    "__contains__": "",
    "__eq__": "",
    "__hash__": "",
}


def signatures(tree):
    """The first line of each function in the stubs, by class and name."""
    found = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            for part in node.body:
                if isinstance(part, ast.FunctionDef):
                    found[node.name, part.name] = part
        elif isinstance(node, ast.FunctionDef):
            found[None, node.name] = node
    return found


def heading(name, node):
    """How somebody calls it."""
    if any(isinstance(mark, ast.Name) and mark.id == "property" for mark in node.decorator_list):
        return f"{name}: {ast.unparse(node.returns)}"
    node.args.args = [one for one in node.args.args if one.arg not in ("self", "cls")]
    answer = f" -> {ast.unparse(node.returns)}" if node.returns else ""
    return f"{name}({ast.unparse(node.args)}){answer}"


def framed(call):
    """A call as a block of code, with a line for each argument if it is long."""
    name, _, rest = call.partition("(")
    if len(call) > 100:
        arguments = ast.parse(f"def {name}({rest}: ...").body[0].args
        parts, marks = ast.unparse(arguments), []
        depth, start = 0, 0
        for at, letter in enumerate(parts):
            depth += (letter in "([{") - (letter in ")]}")
            if letter == "," and depth == 0:
                marks.append(parts[start:at].strip())
                start = at + 1
        lines = "".join(f"    {part},\n" for part in [*marks, parts[start:].strip()])
        call = f"{name}(\n{lines}{call[len(name) + 1 + len(parts) :]}"
    return f"```python\n{call}\n```"


def text_of(thing):
    return inspect.cleandoc(getattr(thing, "__doc__", None) or "")


def markdown(text):
    """Examples get a frame."""
    lines, is_inside = [], False
    for line in text.splitlines():
        is_code = line.startswith((">>>", "...")) or (is_inside and line and "```" not in text)
        if is_code != is_inside and "```" not in text:
            lines.append("```python" if is_code else "```")
        is_inside = is_code
        lines.append(line)
    return "\n".join([*lines, "```"] if is_inside else lines)


def page():
    known = signatures(ast.parse(STUBS.read_text()))
    parts = [
        "# All classes and functions",
        "This page is made from the package by `python docs/reference.py`. `help(h5.File)` shows the same.",
    ]
    for title, names in KINDS:
        parts.append(f"## {title}")
        for name in names:
            thing = getattr(h5, name, None) or getattr(import_module("torchhdf5._batches"), name)
            if inspect.isclass(thing):
                parts.append(class_text(name, thing, known))
            elif callable(thing):
                node = known.get((None, name))
                call = heading(name, node) if node else f"{name}{inspect.signature(thing)}"
                parts.append(f"### `h5.{name}`\n\n{framed(call)}\n\n{markdown(text_of(thing))}")
            else:
                parts.append(f"### `h5.{name}`\n\nThe end of a slice of an axis without end, for virtual datasets.")
    return "\n\n".join(parts) + "\n"


def class_text(name, thing, known):
    made = known.get((name, "__new__"))
    if made:
        made.returns = None
        call = heading(name, made)
    else:
        try:
            call = f"{name}{inspect.signature(thing)}"
        except (TypeError, ValueError):
            call = None
    parts = [f"### `h5.{name}`"]
    parts += [framed(call)] if call and name not in ("Group", "Dataset", "Attributes", "Reference", "Array") else []
    parts.append(markdown(text_of(thing)))
    rows = []
    order = [member for owner, member in known if owner == name]
    members = vars(thing)
    # What Rust makes comes in no order.
    for member in [one for one in order if one in members] + [one for one in members if one not in order]:
        value = members[member]
        node = known.get((name, member))
        about = " ".join(text_of(value).split("\n\n")[0].split())
        about = PYTHONS.get(member, about)
        if member in QUIET or (member.startswith("_") and not (member.startswith("__") and about and node)):
            continue
        if node:
            call = heading(member, node)
        elif isinstance(value, property):
            call = member
        elif inspect.isfunction(value):
            call = f"{member}{inspect.signature(value)}".replace("(self, ", "(").replace("(self)", "()")
        else:
            continue
        rows.append(f"- **`{call}`**" + (f"  \n  {about}" if about else ""))
    parts += ["\n".join(rows)] if rows else []
    return "\n\n".join(parts)


if __name__ == "__main__":
    if "--check" in sys.argv:
        sys.exit(None if PAGE.read_text() == page() else "docs/api.md is old: run python docs/reference.py")
    PAGE.write_text(page())
