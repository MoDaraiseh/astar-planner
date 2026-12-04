# gridplan

[![CI](https://github.com/MoDaraiseh/astar-planner/actions/workflows/ci.yml/badge.svg)](https://github.com/MoDaraiseh/astar-planner/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![Typed](https://img.shields.io/badge/types-mypy-blue.svg)

Path planning on occupancy grids, the kind a mobile robot or rover builds from its
sensors: A* with pluggable heuristics, any-angle and incremental planners, robot
radius and clearance costs, 3D grids, and a ROS 2 / Nav2 integration. Pure Python
on numpy and matplotlib, built as a learning project with every claim tested.

| A* explores a narrow band | Greedy walks into a trap | D\* Lite replans as it discovers |
|---|---|---|
| ![A* on open field](docs/images/open_field_astar.png) | ![Greedy in a trap](docs/images/trap_greedy.png) | ![D* Lite](docs/images/trap_dstar.png) |

## What's inside

| Area | Features | Docs |
|---|---|---|
| Search | A*, Weighted A*, Dijkstra, Greedy Best-First on one engine; 4/8-connectivity, √2 diagonals, no corner-cutting; Manhattan, Euclidean, Octile, Chebyshev, zero heuristics | [Guide](docs/GUIDE.md#planning-on-a-grid), [Design](docs/DESIGN.md) |
| Any-angle | Line-of-sight path smoothing; Theta\* | [Guide](docs/GUIDE.md#theta-any-angle-planning) |
| Robot size and safety | Obstacle inflation by robot radius; cost-aware search that keeps clearance from obstacles | [Guide](docs/GUIDE.md#robot-radius-obstacle-inflation) |
| Unknown maps | D\* Lite incremental replanning and a sensor-range navigation simulator | [Guide](docs/GUIDE.md#d-lite-replanning-in-an-unknown-map) |
| 3D | Voxel grids with 6/18/26-connectivity; every planner, inflation and smoothing work in 3D | [Guide](docs/GUIDE.md#3d-voxel-grids) |
| ROS 2 / Nav2 | `OccupancyGrid` → `Path` conversions, a planner node, and a C++ Nav2 global-planner plugin | [ROS2](docs/ROS2.md) |
| Tools | ASCII/PNG/random maps, plots and GIF animation, a benchmark | [Guide](docs/GUIDE.md#command-line-demos), [Benchmarks](docs/BENCHMARKS.md) |

## Quickstart

Requires Python 3.10+.

```powershell
git clone https://github.com/MoDaraiseh/astar-planner.git
cd astar-planner
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python scripts/demo.py --map maps/trap.txt --algo greedy --animate
```

On Linux or macOS, use `.venv/bin/python` instead of `.venv\Scripts\python`.

The package **installs as `astar-planner`** (the repository's name; `gridplan` was
already taken on PyPI) and **imports as `gridplan`**. Released versions are on the
[Releases page](https://github.com/MoDaraiseh/astar-planner/releases), with a wheel
you can `pip install` directly.

```python
from gridplan import astar, path_cost, smooth_path
from gridplan.maps import load_ascii

m = load_ascii("maps/open_field.txt")  # grid + start (S) + goal (G)
result = astar(m.grid, m.start, m.goal)  # 8-connected, octile heuristic
print(result.status.value, round(result.cost, 2), result.nodes_expanded)  # success 59.94 260
waypoints = smooth_path(m.grid, result.path)  # 51 cells -> 11 straight segments' ends
print(round(path_cost(waypoints), 2))  # 57.4
```

## Status

| Piece | State | How it is verified |
|---|---|---|
| Planners, heuristics, inflation, costs, smoothing, 3D | Working | Property tests against independent references on seeded random maps, brute-force checks, mutation checks |
| ROS 2 conversions and node | Working in CI | Real messages, TF and the node end to end, on ROS 2 Humble and Jazzy |
| Nav2 plugin | Working in CI | Built for Humble and Jazzy; a real Nav2 `planner_server` plans through it on its live costmap |
| Full navigation in simulation | Working in CI | Nav2's loopback simulator drives a TurtleBot3 to a goal on gridplan's paths (Jazzy) |
| Gazebo / real robot | Not yet tried | — |

Known gaps are listed in [CHANGELOG.md](CHANGELOG.md#known-limitations).

## Benchmarks (excerpt)

Warehouse map, 8-connected; full tables and analysis in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

| Planner | Nodes expanded | Path cost |
|---|---|---|
| Dijkstra | 3904 | 116.47 |
| A* (octile) | 1283 | 116.47 (optimal) |
| A* + smoothing | 1283 | 108.30 (any-angle) |
| Theta\* | 991 | 108.25 (any-angle) |

When replanning in an unknown map, D\* Lite expands 1.6–3.7× fewer nodes than
re-running A* from scratch.

## Development

```powershell
.venv\Scripts\python -m pytest -m "not slow"   # quick: ~45 s
.venv\Scripts\python -m pytest                 # everything, incl. script tests: ~2 min
.venv\Scripts\python -m ruff check . ; .venv\Scripts\python -m ruff format --check .
.venv\Scripts\python -m mypy
```

CI runs all of this on Python 3.10–3.14 (Ubuntu) and 3.14 (Windows), plus the ROS 2,
Nav2 and simulation jobs. Every Python example in this README and in `docs/` is executed by
the test suite, and every deterministic benchmark number (node counts, costs,
clearances) is recomputed, so the numbers above stay true.

```
src/gridplan/       the library: grid, heuristics, search, theta_star, dstar_lite,
                    grid3d, inflation, smoothing, maps, viz, ros, ros_node
scripts/            demo.py, demo3d.py, replan_demo.py, benchmark.py, generate_maps.py
ros2/               gridplan_msgs (PlanOnMap service) and the C++ Nav2 plugin, with its tests
maps/               sample maps;  docs/  guides and images;  tests/  the test suite
```

## License

[MIT](LICENSE) © 2026 Mohammad Daraiseh
