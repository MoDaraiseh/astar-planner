import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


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
    for config in ("dijkstra", "astar/octile", "astar/euclidean", "greedy/"):
        assert config in out
    # Manhattan is inadmissible only with 8-connectivity.
    assert ("astar/manhattan *" in out) is starred
    assert ("not admissible" in out) is starred


def test_admissible_astar_is_always_optimal_in_benchmark():
    out = run_benchmark("--conn", "8")
    for line in out.splitlines():
        if line.startswith(("astar/euclidean", "astar/octile", "astar/chebyshev", "dijkstra")):
            assert " NO " not in line, line
