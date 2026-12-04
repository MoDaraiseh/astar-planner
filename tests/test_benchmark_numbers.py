"""The benchmark numbers quoted in the docs are recomputed and must match.

Node counts, costs, ratios, clearances, distances and replan counts are
deterministic, so docs/BENCHMARKS.md, the README excerpt and the README's D* Lite
claim are checked against a fresh in-process run. Runtimes (the last column) are
machine-dependent and are not checked; refresh them with the refresh-benchmarks
skill.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import pytest

from gridplan.grid import Connectivity

pytestmark = pytest.mark.slow  # runs the benchmark computations (several seconds)

REPO = Path(__file__).resolve().parents[1]
EIGHT = Connectivity.EIGHT


@pytest.fixture(scope="module")
def bench():
    spec = importlib.util.spec_from_file_location("benchmark", REPO / "scripts" / "benchmark.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["benchmark"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def doc_tables() -> dict[str, list[str]]:
    """Section title -> data rows (header removed) from the BENCHMARKS.md results block."""
    text = (REPO / "docs" / "BENCHMARKS.md").read_text(encoding="utf-8")
    block = text[
        text.index("```\n== warehouse") + 4 : text.index("```", text.index("== warehouse"))
    ]
    tables = {}
    for section in block.strip().split("\n\n"):
        lines = section.splitlines()
        if not lines[0].startswith("== "):
            continue
        rows = [line for line in lines[1:] if not line.startswith(("config", "map/", "   ("))]
        tables[lines[0].split(" (")[0].split(",")[0]] = rows
    return tables


def deterministic(cells: list[str]) -> str:
    """A row without its runtime (last) column, whitespace-normalized."""
    return " ".join(cells[:-1])


def doc_row(line: str) -> str:
    return " ".join(line.split()[:-1])


@pytest.fixture(scope="module")
def warehouse_rows(bench):
    problem = next(p for p in bench.sample_problems() if p.name == "warehouse")
    return bench.benchmark_problem(problem, bench.configurations(EIGHT), EIGHT, 1)


def test_warehouse_table(doc_tables, warehouse_rows):
    assert [doc_row(r) for r in doc_tables["== warehouse"]] == [
        deterministic(r) for r in warehouse_rows
    ]


def test_random_maps_table(bench, doc_tables):
    problems = bench.random_problems(20, (40, 60), 0.25)
    rows = bench.benchmark_random(problems, bench.configurations(EIGHT), EIGHT, 1)
    assert [doc_row(r) for r in doc_tables["== random 40x60"]] == [deterministic(r) for r in rows]


def test_cost_aware_table(bench, doc_tables):
    rows = bench.benchmark_costs([0, 1, 3, 10])
    assert [doc_row(r) for r in doc_tables["== cost-aware planning: warehouse"]] == [
        deterministic(r) for r in rows
    ]


@pytest.fixture(scope="module")
def replanning_rows(bench):
    return bench.benchmark_replanning(bench.sample_problems(), EIGHT, 3.0)


def test_replanning_table(doc_tables, replanning_rows):
    assert [doc_row(r) for r in doc_tables["== replanning in an unknown map"]] == [
        deterministic(r) for r in replanning_rows
    ]


def test_readme_excerpt_matches(warehouse_rows):
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    by_label = {r[0]: r for r in warehouse_rows}
    expected = {
        "Dijkstra": "dijkstra",
        "A* (octile)": "astar/octile",
        "A* + smoothing": "astar/octile+smooth",
        "Theta\\*": "theta/euclidean",
    }
    for name, label in expected.items():
        match = re.search(rf"^\| {re.escape(name)} \| (\d+) \| ([\d.]+)", readme, re.MULTILINE)
        assert match, name
        assert (match.group(1), match.group(2)) == (by_label[label][1], by_label[label][2]), name


def test_readme_dstar_claim(replanning_rows):
    expanded = {r[0]: int(r[4]) for r in replanning_rows}
    ratios = [
        expanded[f"{name}/astar"] / expanded[f"{name}/dstar"]
        for name in ("maze", "trap", "warehouse")
    ]
    claim = f"{min(ratios):.1f}–{max(ratios):.1f}×"
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    benchmarks = (REPO / "docs" / "BENCHMARKS.md").read_text(encoding="utf-8")
    assert claim in readme and claim in benchmarks, claim
