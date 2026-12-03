"""Compare planners and heuristics on the same maps.

For each map, every configuration (Dijkstra, A* with each heuristic, Greedy,
A* + smoothing, Theta*) is run on the same start/goal. Reported per configuration:

* expanded  - nodes expanded (the hardware-independent measure of effort)
* cost      - path cost
* vs opt    - cost / Dijkstra's cost, the optimal *grid* path (1.000 = optimal).
              Any-angle paths (A* + smoothing, Theta*) can go below 1.
* optimal   - whether the grid path is optimal; "-" for any-angle rows
* ms        - median runtime over --repeats runs (includes smoothing)

Random maps are aggregated over --random-count seeds (means; "optimal" counts
how many seeds reached the optimal cost).

A cost-aware section plans on the warehouse (0.1 m cells) with increasing
weight on proximity costs, showing the clearance-versus-length trade-off.

A final section compares replanning in an unknown map: a robot with a short
sensor range drives to the goal using D* Lite or A* from scratch.

Examples:
    python scripts/benchmark.py
    python scripts/benchmark.py --conn 4 --random-count 50 --repeats 5
"""

from __future__ import annotations

import argparse
import math
import statistics
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from gridplan.dstar_lite import navigate
from gridplan.grid import Cell, Connectivity, OccupancyGrid
from gridplan.heuristics import HEURISTICS, default_heuristic, is_admissible
from gridplan.inflation import obstacle_distance, proximity_costs
from gridplan.maps import corner_endpoints, load_ascii, load_png, random_grid
from gridplan.search import SearchResult, path_cost, plan
from gridplan.smoothing import path_cells, smooth_path

MAPS_DIR = Path(__file__).resolve().parents[1] / "maps"
EPS = 1e-9


@dataclass(frozen=True)
class Config:
    """One planner configuration to benchmark."""

    algorithm: str
    heuristic: str | None = None
    smooth: bool = False

    @property
    def label(self) -> str:
        """Display name, e.g. ``astar/octile`` or ``astar/octile+smooth``."""
        name = self.algorithm if self.heuristic is None else f"{self.algorithm}/{self.heuristic}"
        return name + ("+smooth" if self.smooth else "")

    @property
    def any_angle(self) -> bool:
        """Whether the path is any-angle, so grid optimality does not apply."""
        return self.smooth or self.algorithm == "theta"


@dataclass(frozen=True)
class Problem:
    """A map with its start and goal."""

    name: str
    grid: OccupancyGrid
    start: Cell
    goal: Cell


def configurations(connectivity: Connectivity) -> list[Config]:
    """Dijkstra, A* with every heuristic, Greedy, A* + smoothing and Theta*."""
    default_h = next(n for n, h in HEURISTICS.items() if h is default_heuristic(connectivity))
    astar_hs = [n for n in HEURISTICS if n != "zero"]  # astar/zero is just Dijkstra again
    return [
        Config("dijkstra"),
        *(Config("astar", name) for name in astar_hs),
        Config("greedy", default_h),
        Config("astar", default_h, smooth=True),
        Config("theta", "euclidean"),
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
        if probe.occupied.all():
            continue  # nothing left to plan on (density 1.0)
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
    if config.smooth:
        results = [_smoothed(problem, r) for r in results]
    return results[-1], statistics.median(r.runtime_s for r in results) * 1e3


def _smoothed(problem: Problem, result: SearchResult) -> SearchResult:
    """The result with its path smoothed; runtime includes the smoothing."""
    if not result.success:
        return result
    t0 = time.perf_counter()
    path = smooth_path(problem.grid, result.path)
    extra = time.perf_counter() - t0
    return replace(result, path=path, cost=path_cost(path), runtime_s=result.runtime_s + extra)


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
                "-" if config.any_angle else ("yes" if is_optimal else "NO"),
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
        if not math.isfinite(optimal) or optimal <= 0:
            continue  # no path, or start == goal: a ratio would divide by zero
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
                "-" if config.any_angle else f"{int(sum(s['optimal']))}/{solved}",
                f"{statistics.mean(s['ms']):.2f}",
            ]
        )
    return rows


def benchmark_costs(
    weights: Sequence[float],
    connectivity: Connectivity,
    cost_radius: float = 0.6,
) -> list[list[str]]:
    """Rows for A* (+ cost-aware smoothing) on the warehouse at several cost weights."""
    grid = load_png(MAPS_DIR / "warehouse.png", resolution=0.1)
    start, goal = (5, 5), (54, 84)
    costs = proximity_costs(grid, cost_radius)
    distance = obstacle_distance(grid, 2.0)
    rows = []
    for weight in weights:
        costed = grid.with_costs(costs, weight)
        t0 = time.perf_counter()
        result = plan("astar", costed, start, goal, connectivity=connectivity)
        path = smooth_path(costed, result.path)
        ms = (time.perf_counter() - t0) * 1e3
        clearance = [min(float(distance[c]), 2.0) for c in path_cells(path)]
        rows.append(
            [
                f"weight {weight:g}",
                str(result.nodes_expanded),
                f"{path_cost(path) * grid.resolution:.2f}",
                f"{min(clearance):.2f}",
                f"{statistics.mean(clearance):.2f}",
                f"{ms:.0f}",
            ]
        )
    return rows


def benchmark_replanning(problems, connectivity, sensor_range) -> list[list[str]]:
    """Rows comparing D* Lite with A*-from-scratch while exploring an unknown map."""
    rows = []
    for problem in problems:
        for planner in ("dstar", "astar"):
            t0 = time.perf_counter()
            nav = navigate(
                problem.grid,
                problem.start,
                problem.goal,
                sensor_range=sensor_range,
                planner=planner,
                connectivity=connectivity,
            )
            ms = (time.perf_counter() - t0) * 1e3
            rows.append(
                [
                    f"{problem.name}/{planner}",
                    "yes" if nav.reached_goal else "NO",
                    f"{nav.distance:.2f}",
                    str(nav.replans),
                    str(nav.total_expanded),
                    f"{ms:.0f}",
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
    parser.add_argument("--sensor-range", type=float, default=3.0, help="replanning sensor range")
    parser.add_argument(
        "--skip-replanning", action="store_true", help="skip the D* Lite replanning section"
    )
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error(f"--repeats must be >= 1, got {args.repeats}")
    if args.random_count < 1:
        parser.error(f"--random-count must be >= 1, got {args.random_count}")
    if not 0.0 <= args.density <= 1.0:
        parser.error(f"--density must be in [0, 1], got {args.density}")
    if not (math.isfinite(args.sensor_range) and args.sensor_range >= 0):
        parser.error(f"--sensor-range must be finite and non-negative, got {args.sensor_range}")
    try:
        shape = tuple(int(x) for x in args.random_size.lower().split("x"))
    except ValueError:
        shape = ()
    if len(shape) != 2 or min(shape) < 1:
        parser.error(f"--random-size must be ROWSxCOLS with both >= 1, got {args.random_size!r}")
    args.shape = shape
    return args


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

    shape = args.shape
    problems = random_problems(args.random_count, shape, args.density)
    print(
        f"== random {shape[0]}x{shape[1]}, density {args.density}, "
        f"{args.random_count} seeds (means over solvable maps)"
    )
    print(format_table(headers, benchmark_random(problems, configs, connectivity, args.repeats)))
    print("\n== cost-aware planning: warehouse, 0.1 m cells, costs within 0.6 m of obstacles")
    print("   (A* + cost-aware smoothing; length and clearance in metres)")
    headers = ["config", "expanded", "length", "min clr", "mean clr", "ms"]
    print(format_table(headers, benchmark_costs([0, 1, 3, 10], connectivity)))
    if not args.skip_replanning:
        print(f"\n== replanning in an unknown map (sensor range {args.sensor_range} cells)")
        headers = ["map/planner", "reached", "driven", "replans", "expanded", "ms"]
        rows = benchmark_replanning(sample_problems(), connectivity, args.sensor_range)
        print(format_table(headers, rows))
    if any(label(c, connectivity).endswith("*") for c in configs):
        print("\n* heuristic is not admissible here: A* may return a longer path.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
