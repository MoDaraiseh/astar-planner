"""Compare planners and heuristics on the same maps.

For each map, every configuration (A* with each heuristic, Dijkstra, Greedy) is
run on the same start/goal. Reported per configuration:

* expanded  - nodes expanded (the hardware-independent measure of effort)
* cost      - path cost
* vs opt    - cost / Dijkstra's cost (1.000 = optimal)
* ms        - median runtime over --repeats runs

Random maps are aggregated over --random-count seeds (means; "optimal" counts
how many seeds reached the optimal cost).

Examples:
    python scripts/benchmark.py
    python scripts/benchmark.py --conn 4 --random-count 50 --repeats 5
"""

from __future__ import annotations

import argparse
import statistics
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from gridplan.grid import Cell, Connectivity, OccupancyGrid
from gridplan.heuristics import HEURISTICS, default_heuristic, is_admissible
from gridplan.maps import corner_endpoints, load_ascii, load_png, random_grid
from gridplan.search import SearchResult, plan

MAPS_DIR = Path(__file__).resolve().parents[1] / "maps"
EPS = 1e-9


@dataclass(frozen=True)
class Config:
    """One planner configuration to benchmark."""

    algorithm: str
    heuristic: str | None = None

    @property
    def label(self) -> str:
        """Display name, e.g. ``astar/octile``."""
        return self.algorithm if self.heuristic is None else f"{self.algorithm}/{self.heuristic}"


@dataclass(frozen=True)
class Problem:
    """A map with its start and goal."""

    name: str
    grid: OccupancyGrid
    start: Cell
    goal: Cell


def configurations(connectivity: Connectivity) -> list[Config]:
    """Dijkstra, A* with every heuristic, and Greedy with the default heuristic."""
    greedy_h = next(n for n, h in HEURISTICS.items() if h is default_heuristic(connectivity))
    astar_hs = [n for n in HEURISTICS if n != "zero"]  # astar/zero is just Dijkstra again
    return [
        Config("dijkstra"),
        *(Config("astar", name) for name in astar_hs),
        Config("greedy", greedy_h),
    ]


def sample_problems() -> list[Problem]:
    """The checked-in sample maps."""
    problems = []
    for name in ("open_field", "maze", "trap"):
        grid_map = load_ascii(MAPS_DIR / f"{name}.txt")
        assert grid_map.start is not None and grid_map.goal is not None
        problems.append(Problem(name, grid_map.grid, grid_map.start, grid_map.goal))
    warehouse = load_png(MAPS_DIR / "warehouse.png")
    problems.append(Problem("warehouse", warehouse, *corner_endpoints(warehouse)))
    return problems


def random_problems(count: int, shape: tuple[int, int], density: float) -> list[Problem]:
    """Seeded random maps with the corners kept free."""
    problems = []
    for seed in range(count):
        probe = random_grid(shape, density, seed)
        corners = corner_endpoints(probe)
        grid = random_grid(shape, density, seed, keep_free=corners)
        problems.append(Problem(f"random-{seed}", grid, *corners))
    return problems


def run(problem: Problem, config: Config, connectivity: Connectivity, repeats: int):
    """Run ``config`` ``repeats`` times; return the last result and the median runtime (ms)."""
    heuristic = HEURISTICS[config.heuristic] if config.heuristic else None
    results: list[SearchResult] = [
        plan(
            config.algorithm,
            problem.grid,
            problem.start,
            problem.goal,
            heuristic=heuristic,
            connectivity=connectivity,
        )
        for _ in range(repeats)
    ]
    return results[-1], statistics.median(r.runtime_s for r in results) * 1e3


def benchmark_problem(problem, configs, connectivity, repeats) -> list[list[str]]:
    """Table rows for one map."""
    measured = {c: run(problem, c, connectivity, repeats) for c in configs}
    optimal = measured[Config("dijkstra")][0].cost
    rows = []
    for config, (result, ms) in measured.items():
        if not result.success:
            rows.append(
                [
                    label(config, connectivity),
                    str(result.nodes_expanded),
                    "no path",
                    "-",
                    "-",
                    f"{ms:.2f}",
                ]
            )
            continue
        is_optimal = result.cost <= optimal + EPS
        rows.append(
            [
                label(config, connectivity),
                str(result.nodes_expanded),
                f"{result.cost:.2f}",
                f"{result.cost / optimal:.3f}",
                "yes" if is_optimal else "NO",
                f"{ms:.2f}",
            ]
        )
    return rows


def benchmark_random(problems, configs, connectivity, repeats) -> list[list[str]]:
    """Table rows aggregated over many random maps (solvable ones only)."""
    stats: dict[Config, dict[str, list[float]]] = {
        c: {"expanded": [], "ratio": [], "ms": [], "optimal": []} for c in configs
    }
    solved = 0
    for problem in problems:
        measured = {c: run(problem, c, connectivity, repeats) for c in configs}
        optimal = measured[Config("dijkstra")][0].cost
        if optimal == float("inf"):
            continue
        solved += 1
        for config, (result, ms) in measured.items():
            s = stats[config]
            s["expanded"].append(result.nodes_expanded)
            s["ratio"].append(result.cost / optimal)
            s["ms"].append(ms)
            s["optimal"].append(result.cost <= optimal + EPS)
    rows = []
    for config, s in stats.items():
        if not solved:
            break
        rows.append(
            [
                label(config, connectivity),
                f"{statistics.mean(s['expanded']):.0f}",
                "-",
                f"{statistics.mean(s['ratio']):.3f}",
                f"{int(sum(s['optimal']))}/{solved}",
                f"{statistics.mean(s['ms']):.2f}",
            ]
        )
    return rows


def label(config: Config, connectivity: Connectivity) -> str:
    """Config label, starred if its heuristic is inadmissible for A*."""
    inadmissible = (
        config.algorithm == "astar"
        and config.heuristic is not None
        and not is_admissible(config.heuristic, connectivity)
    )
    return config.label + (" *" if inadmissible else "")


def format_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """Render a plain-text table: first column left-aligned, the rest right-aligned."""
    widths = [max(len(str(x)) for x in col) for col in zip(headers, *rows, strict=False)]

    def line(cells: Sequence[str]) -> str:
        first = f"{cells[0]:<{widths[0]}}"
        rest = (f"{c:>{w}}" for c, w in zip(cells[1:], widths[1:], strict=True))
        return "  ".join([first, *rest])

    rule = "  ".join("-" * w for w in widths)
    return "\n".join([line(headers), rule, *(line(r) for r in rows)])


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--conn", type=int, choices=(4, 8), default=8, help="connectivity")
    parser.add_argument("--repeats", type=int, default=3, help="runs per config (median time)")
    parser.add_argument("--random-count", type=int, default=20, help="number of random maps")
    parser.add_argument("--random-size", default="40x60", help="random map size ROWSxCOLS")
    parser.add_argument("--density", type=float, default=0.25, help="random map obstacle density")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    connectivity = Connectivity(args.conn)
    configs = configurations(connectivity)
    headers = ["config", "expanded", "cost", "vs opt", "optimal", "ms"]
    print(f"gridplan benchmark - {args.conn}-connected, median of {args.repeats} runs\n")

    for problem in sample_problems():
        rows, cols = problem.grid.shape
        print(f"== {problem.name} ({rows}x{cols}, {problem.start} -> {problem.goal})")
        print(
            format_table(headers, benchmark_problem(problem, configs, connectivity, args.repeats))
        )
        print()

    shape = tuple(int(x) for x in args.random_size.lower().split("x"))
    problems = random_problems(args.random_count, shape, args.density)
    print(
        f"== random {shape[0]}x{shape[1]}, density {args.density}, "
        f"{args.random_count} seeds (means over solvable maps)"
    )
    print(format_table(headers, benchmark_random(problems, configs, connectivity, args.repeats)))
    if any(label(c, connectivity).endswith("*") for c in configs):
        print("\n* heuristic is not admissible here: A* may return a longer path.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
