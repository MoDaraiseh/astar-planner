import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

# Runs the benchmark script in a subprocess: excluded by `pytest -m "not slow"`.
pytestmark = pytest.mark.slow


def run_benchmark(*args: str) -> str:
    completed = subprocess.run(
        [sys.executable, "scripts/benchmark.py", "--repeats", "1", "--random-count", "3", *args],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert completed.returncode == 0, completed.stderr
    return completed.stdout


@pytest.mark.parametrize(("conn", "starred"), [("8", True), ("4", False)])
def test_benchmark_runs_and_reports_every_map(conn, starred):
    out = run_benchmark("--conn", conn)
    for name in ("open_field", "maze", "trap", "warehouse", "random"):
        assert f"== {name}" in out
    for config in ("dijkstra", "astar/octile", "astar/euclidean", "greedy/", "theta/euclidean"):
        assert config in out
    assert "+smooth" in out
    assert "== replanning in an unknown map" in out
    for planner in ("maze/dstar", "maze/astar"):
        assert planner in out
    # Manhattan is inadmissible only with 8-connectivity.
    assert ("astar/manhattan *" in out) is starred
    assert ("not admissible" in out) is starred


def test_admissible_astar_is_always_optimal_in_benchmark():
    out = run_benchmark("--conn", "8")
    for line in out.splitlines():
        if line.startswith(("astar/euclidean", "astar/octile", "astar/chebyshev", "dijkstra")):
            assert " NO " not in line, line


def test_any_angle_rows_beat_grid_optimum_and_skip_optimal_column():
    out = run_benchmark("--conn", "8", "--skip-replanning")
    assert "== replanning" not in out
    for line in out.splitlines():
        if line.startswith(("theta/", "astar/octile+smooth")):
            cells = line.split()
            ratio, optimal = cells[-3], cells[-2]
            assert optimal == "-"
            assert float(ratio) <= 1.0


def test_cost_section_trades_length_for_clearance():
    out = run_benchmark("--conn", "8", "--skip-replanning")
    assert "== cost-aware planning" in out
    rows = {
        line.split()[1]: line.split() for line in out.splitlines() if line.startswith("weight ")
    }
    # columns: weight W expanded length min_clr mean_clr ms
    length = {w: float(r[3]) for w, r in rows.items()}
    mean_clearance = {w: float(r[5]) for w, r in rows.items()}
    assert mean_clearance["3"] > mean_clearance["0"]
    assert length["3"] > length["0"]
