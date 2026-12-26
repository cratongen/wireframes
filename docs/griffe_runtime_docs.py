"""Griffe extension: combine signatures from `_wireframes.pyi` with runtime NumPy docstrings.

`_wireframes.pyi` provides full type annotations and short summaries, while the compiled
extension and `_containers.py` / `_protocol.py` carry detailed NumPy-style docstrings.
This extension promotes `@overload`-only stub functions into members so aliases resolve,
overlays richer runtime docstrings onto stub objects, splits grouped parameter lines
(``a, b : float``), and fences doctest blocks under ``Examples`` so Markdown autorefs
do not misread list outputs such as ``[8.0, 1.0]`` as cross-references.
"""

from __future__ import annotations

import importlib
import inspect
import re

import griffe

GROUPED = re.compile(r"^(\w+(?:, \w+)+)( : .*)?$")


def _runtime(path: str):
    parts = path.split(".")
    for cut in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:cut]))
        except ImportError:
            continue
        for name in parts[cut:]:
            obj = getattr(obj, name, None)
            if obj is None:
                return None
        return obj
    return None


def _fence_doctests(lines: list[str]) -> list[str]:
    out: list[str] = []
    in_examples = False
    i = 0
    while i < len(lines):
        line = lines[i]
        if i + 1 < len(lines) and line == "Examples" and set(lines[i + 1]) == {"-"}:
            in_examples = True
            out.extend([line, lines[i + 1]])
            i += 2
            continue
        if in_examples and line.startswith(">>> "):
            out.append("```pycon")
            while i < len(lines) and lines[i].strip() != "":
                out.append(lines[i])
                i += 1
            out.append("```")
            continue
        out.append(line)
        i += 1
    return out


def _split_groups(doc: str) -> str:
    lines, out, i = inspect.cleandoc(doc).splitlines(), [], 0
    while i < len(lines):
        m = GROUPED.match(lines[i])
        if not m:
            out.append(lines[i])
            i += 1
            continue
        j = i + 1
        while j < len(lines) and lines[j].startswith(" "):
            j += 1
        for name in m.group(1).split(", "):
            out += [name + (m.group(2) or ""), *lines[i + 1 : j]]
        i = j
    return "\n".join(_fence_doctests(out))


def _promote_overloads(obj: griffe.Object) -> None:
    overloads = getattr(obj, "overloads", None)
    if not isinstance(overloads, dict):
        return
    for name, variants in list(overloads.items()):
        if not variants or name in obj.members:
            continue
        first = variants[0]
        fn = griffe.Function(
            name,
            parameters=first.parameters,
            returns=first.returns,
            parent=obj,
        )
        fn.overloads = list(variants)
        obj.set_member(name, fn)


class RuntimeDocstrings(griffe.Extension):
    def on_package(self, *, pkg: griffe.Module, **kwargs) -> None:
        stack: list[griffe.Object] = [pkg]
        while stack:
            obj = stack.pop()
            if obj.is_alias:
                continue
            _promote_overloads(obj)
            stack.extend(obj.members.values())
            rt = _runtime(obj.path)
            doc = getattr(rt, "__doc__", None)
            if not isinstance(doc, str) or not doc.strip():
                continue
            if obj.is_attribute and doc.startswith(("str(object", "int(", "float(", "bool(", "dict(")):
                continue
            cleaned = _split_groups(doc)
            if obj.docstring is None or len(cleaned) > len(obj.docstring.value):
                obj.docstring = griffe.Docstring(cleaned, parent=obj)
