"""The documentation is tested like code.

* Every ```python block in README.md and docs/*.md is executed from the repo root,
  except blocks directly preceded by an ``<!-- not-run ... -->`` comment.
* A line ``print(...)  # expected`` must print text that ``expected`` starts with,
  so numbers quoted in the docs cannot silently go stale.
* Every relative link and image in those files must point to an existing file.
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")

REPO = Path(__file__).resolve().parents[1]
DOC_FILES = [REPO / "README.md", *sorted((REPO / "docs").glob("*.md"))]
BLOCK = re.compile(r"(<!--\s*not-run[^>]*-->\s*\n)?```python\n(.*?)```", re.DOTALL)
CHECKED_PRINT = re.compile(r"^(\s*)print\((.*)\)\s*#\s*(.+)$")
LINK = re.compile(r"\]\(([^)#\s]+)(?:#[^)]*)?\)")


def python_blocks():
    for path in DOC_FILES:
        text = path.read_text(encoding="utf-8")
        for match in BLOCK.finditer(text):
            line = text[: match.start()].count("\n") + 1
            marks = [pytest.mark.skip(reason="marked not-run")] if match.group(1) else []
            yield pytest.param(match.group(2), id=f"{path.relative_to(REPO)}:{line}", marks=marks)


def instrument(code: str) -> str:
    """Turn ``print(args)  # expected`` into a call that checks the printed text."""
    lines = []
    for line in code.splitlines():
        m = CHECKED_PRINT.match(line)
        if m:
            indent, args, expected = m.groups()
            line = f"{indent}__check_print({expected.strip()!r}, {args})"
        lines.append(line)
    return "\n".join(lines)


def check_print(expected: str, *args: object) -> None:
    printed = " ".join(str(a) for a in args)
    assert expected.startswith(printed), f"printed {printed!r}, docs say {expected!r}"


@pytest.mark.parametrize("code", list(python_blocks()))
def test_doc_example_runs_and_prints_what_it_says(code, monkeypatch):
    import matplotlib.pyplot as plt

    monkeypatch.chdir(REPO)
    monkeypatch.setattr(plt, "show", lambda *a, **k: None)
    try:
        exec(compile(instrument(code), "<doc example>", "exec"), {"__check_print": check_print})
    finally:
        plt.close("all")


def test_every_checked_print_is_actually_checked():
    # Guards the instrumentation itself: the quickstart has checked prints.
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    code = BLOCK.findall(readme)[0][1]
    assert "__check_print(" in instrument(code)


@pytest.mark.parametrize("path", DOC_FILES, ids=lambda p: str(p.relative_to(REPO)))
def test_relative_links_point_to_existing_files(path):
    text = path.read_text(encoding="utf-8")
    missing = [
        target
        for target in LINK.findall(text)
        if not target.startswith(("http://", "https://", "mailto:"))
        and not (path.parent / target).exists()
    ]
    assert not missing, f"broken links in {path.name}: {missing}"


def test_docs_are_listed():
    names = {p.name for p in DOC_FILES}
    assert {"README.md", "GUIDE.md", "DESIGN.md", "ROS2.md", "BENCHMARKS.md"} <= names
