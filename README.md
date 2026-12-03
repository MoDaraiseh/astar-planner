# gridplan

[![CI](https://github.com/MoDaraiseh/astar-planner/actions/workflows/ci.yml/badge.svg)](https://github.com/MoDaraiseh/astar-planner/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A* path planning on 2D occupancy grids, the kind a mobile robot or rover builds from
its sensors. It includes:

- **A\*** with 4- or 8-connectivity (diagonals cost √2, no corner-cutting past obstacles)
- **Pluggable heuristics**: Manhattan, Euclidean, Octile, Chebyshev and zero
- **Baselines**: Dijkstra and Greedy Best-First, with the same interface
- **Obstacle inflation** by robot radius, so a round robot can be planned as a point
- **Path smoothing**: line-of-sight shortcutting into straight, any-angle segments
- **Maps** from ASCII text, PNG images, or seeded random generators (obstacle fields, mazes)
- **Visualizer**: obstacles, explored cells, open set and path, with a step-by-step animation
- **Benchmark** comparing every algorithm and heuristic on the same maps

| A* (octile) on a random field | Greedy Best-First walking into a U-trap |
|---|---|
| ![A* on open field](docs/open_field_astar.png) | ![Greedy in a trap](docs/trap_greedy.png) |

Light blue cells were explored, yellow cells are the open set (frontier), and the
dark blue line is the path.

## Setup

Requires Python 3.11+.

```powershell
git clone https://github.com/MoDaraiseh/astar-planner.git
cd astar-planner
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
```

On Linux or macOS, use `.venv/bin/python` wherever this README says
`.venv\Scripts\python`.

## Usage

### As a library

```python
import matplotlib.pyplot as plt

from gridplan import Connectivity, astar
from gridplan.heuristics import euclidean
from gridplan.maps import load_ascii, random_grid
from gridplan.viz import plot_result

m = load_ascii("maps/maze.txt")  # grid + start (S) + goal (G)
result = astar(m.grid, m.start, m.goal)  # 8-connected, octile heuristic
print(result.status, result.cost, result.nodes_expanded, result.runtime_s)
# SearchStatus.SUCCESS 188.0 265 0.0035

start, goal = (0, 0), (39, 59)
grid = random_grid((40, 60), density=0.25, seed=1, keep_free=[start, goal])
result = astar(
    grid, start, goal, heuristic=euclidean, connectivity=Connectivity.FOUR, record_trace=True
)
plot_result(grid, result, start, goal)
plt.show()
```

Cells are `(row, col)` tuples, matching numpy indexing. Every planner returns a
`SearchResult` with these fields:

| field | meaning |
|---|---|
| `status` | `SUCCESS`, `NO_PATH`, `START_INVALID` or `GOAL_INVALID` (start or goal inside an obstacle) |
| `path` | list of cells from start to goal, or `[]` |
| `cost` | path cost, or `inf` if there is no path |
| `nodes_expanded` | cells popped from the open set and closed |
| `runtime_s` | wall-clock search time |
| `trace` | expansion order, only recorded when `record_trace=True` (used by the visualizer) |

A start or goal outside the grid raises `ValueError`.

### Demo

```powershell
.venv\Scripts\python scripts/demo.py --map maps/maze.txt
.venv\Scripts\python scripts/demo.py --map maps/trap.txt --algo greedy --animate
.venv\Scripts\python scripts/demo.py --map maps/warehouse.png --conn 4 --save out/warehouse.png
.venv\Scripts\python scripts/demo.py --random 40x60 --density 0.25 --seed 3 --animate --save out/r.gif
```

Options: `--algo {astar,dijkstra,greedy}`, `--heuristic {manhattan,euclidean,octile,chebyshev,zero}`,
`--conn {4,8}`, `--weight W` (Weighted A*), `--start ROW,COL`, `--goal ROW,COL`, `--no-show`.

### Robot radius (obstacle inflation)

The planners treat the robot as a point. To plan for a round robot, first grow every
obstacle by the robot's radius, then plan on the result:

```python
from gridplan import astar, inflate
from gridplan.maps import load_png

grid = load_png("maps/warehouse.png", resolution=0.1)  # 0.1 m per cell
safe = inflate(grid, robot_radius=0.25)  # metres -> 2.5 cells
result = astar(safe, (5, 5), (54, 84))
```

A cell is blocked if a robot centred on it would overlap an obstacle cell. Just
touching an obstacle is allowed. If the start or goal is too close to a wall, the
result is `START_INVALID` or `GOAL_INVALID`. Pass `border_is_obstacle=True` to keep
the robot away from the edge of the map too.

On the command line, add `--resolution` and `--robot-radius`:

```powershell
.venv\Scripts\python scripts/demo.py --map maps/warehouse.png --resolution 0.1 --robot-radius 0.25
```

![Inflated warehouse](docs/warehouse_inflated.png)

The gray inflation zone closes the 0.4 m gaps between shelf units, so a robot with
a 0.25 m radius has to go around the outer aisle. Its path costs 133.7 instead of
116.5 for a point robot.

### Path smoothing

Grid paths zig-zag because they can only move in 4 or 8 directions. `smooth_path`
shortcuts them into straight, any-angle segments wherever there is a clear line of
sight:

```python
from gridplan import astar, path_cost, smooth_path
from gridplan.maps import load_ascii

m = load_ascii("maps/open_field.txt")
result = astar(m.grid, m.start, m.goal)
waypoints = smooth_path(m.grid, result.path)  # 51 cells -> 11 waypoints
print(result.cost, path_cost(waypoints))  # 59.94 -> 57.40
```

The waypoints are a subset of the grid path, with the same start and goal. The
smoothed path is never longer than the original, and every segment crosses only
free cells. When a segment passes exactly through a cell corner, both cells beside
the corner must be free, which matches the planners' no-corner-cutting rule.

For a robot with a radius, smooth against the **inflated** grid so the segments
respect the clearance. Inflation checks clearance at cell centres, but a straight
segment can pass up to about 0.71 cells from one. If you need strict clearance
everywhere along the segment, add that much to the radius.

On the command line, add `--smooth`. The plot then shows the smoothed path as a
solid line and the original grid path dashed underneath:

```powershell
.venv\Scripts\python scripts/demo.py --map maps/open_field.txt --smooth
```

![Smoothed path](docs/open_field_smoothed.png)

### Benchmark

```powershell
.venv\Scripts\python scripts/benchmark.py              # 8-connected
.venv\Scripts\python scripts/benchmark.py --conn 4 --random-count 50 --repeats 5
```

### Maps

ASCII maps use one character per cell: `#` for an obstacle, `.` for free space, and
`S` and `G` for an optional start and goal. In PNG maps, dark pixels are obstacles,
and transparent pixels count as free. To regenerate the sample maps in `maps/`, run
`scripts/generate_maps.py`; the output is deterministic because it uses fixed seeds.

## Heuristics and admissibility

A* returns an optimal path when the heuristic is **admissible**, meaning it never
overestimates the remaining cost. With orthogonal steps costing 1 and diagonal steps
costing √2:

| Heuristic | Formula (dr, dc = row and column offsets) | 4-connected | 8-connected |
|---|---|---|---|
| Manhattan | dr + dc | ✅ exact on empty grid | ❌ overestimates diagonals |
| Euclidean | √(dr² + dc²) | ✅ | ✅ |
| Octile | max − min + √2·min | ✅ | ✅ exact on empty grid |
| Chebyshev | max(dr, dc) | ✅ | ✅ (loose) |
| Zero | 0 | ✅ (gives Dijkstra) | ✅ |

The default heuristic is the tightest admissible one: Manhattan for 4-connectivity
and Octile for 8-connectivity. All of these heuristics are also **consistent**, which
is why the search never needs to reopen a closed node. The tests check both
properties against true shortest-path costs.

## Benchmark results

These results are 8-connected, each runtime is the median of 3 runs, and they come
from a Windows laptop with Python 3.14. Node counts are deterministic, but runtimes
will vary by machine.

```
== warehouse (60x90, (1, 1) -> (58, 88))
config             expanded    cost  vs opt  optimal     ms
dijkstra               3904  116.47   1.000      yes  89.51
astar/manhattan *       101  118.23   1.015       NO   3.12
astar/euclidean        1880  116.47   1.000      yes  48.59
astar/octile           1283  116.47   1.000      yes  36.18
astar/chebyshev        2370  116.47   1.000      yes  79.08
greedy/octile            98  116.47   1.000      yes   2.43

== random 40x60, density 0.25, 20 seeds (means over solvable maps)
config             expanded  cost  vs opt  optimal     ms
dijkstra               1768     -   1.000    16/16  45.83
astar/manhattan *       230     -   1.046     1/16   7.16
astar/euclidean        1010     -   1.000    16/16  29.66
astar/octile            806     -   1.000    16/16  23.80
astar/chebyshev        1174     -   1.000    16/16  35.78
greedy/octile            98     -   1.106     1/16   3.40
```

What the results show:

- **Every admissible heuristic finds the optimal path.** The tighter the heuristic,
  the fewer nodes A* expands. The order from fewest to most expansions is Octile,
  Euclidean, Chebyshev, then Dijkstra.
- **Inadmissible Manhattan with 8-connectivity** expands far fewer nodes but returns
  paths about 5% longer. It behaves like Weighted A*: faster, but not optimal.
- **Greedy** is fastest but about 10% off optimal on random maps. On `trap`, it has
  to fill the whole U before it can escape, so it loses its speed advantage.

## Design notes

- **One engine, three algorithms.** `best_first_search` takes a priority function
  `f(g, h)`. A* uses `g + w·h`, Dijkstra uses `g`, and Greedy uses `h`. Weighted A*
  is the `weight` parameter.
- **Heap entries are `(f, h, counter, cell)`.**
  - On ties in `f`, the cell with lower `h` (nearer the goal) goes first. On an
    empty grid this makes A* expand only the cells on the path.
  - The `counter` gives deterministic first-in, first-out order and means cells are
    never compared directly.
  - `f` is rounded on the heap only. Otherwise √2 floating-point noise would make
    "equal" `f` values differ and break the tie-breaking.
- **Lazy deletion instead of decrease-key.** `heapq` cannot change an entry's
  priority, so a better route pushes a new entry, and stale entries are skipped
  when popped.
- **No corner-cutting.** A diagonal move needs both cells beside it to be free, so a
  robot with real width never clips an obstacle's corner.
- **The grid is immutable** and stores `resolution` and `origin` for the
  world-coordinate conversion that ROS 2 needs.

## Testing

```powershell
.venv\Scripts\python -m pytest
.venv\Scripts\python -m ruff check .
.venv\Scripts\python -m ruff format --check .
```

The suite has about 670 tests and covers:

- **Required cases:** a simple path, no path, start equal to goal, and start or
  goal inside an obstacle.
- **Optimality property test:** A* cost equals Dijkstra cost on 50 seeded random
  maps, for both connectivities and every admissible heuristic.
- **Heuristic checks:** admissibility and consistency.
- **Map I/O round trips.**
- **Headless visualizer tests.**
- **End-to-end runs** of the demo and benchmark scripts.

## Project layout

```
src/gridplan/
  grid.py         OccupancyGrid, Connectivity, neighbor generation
  heuristics.py   heuristics + admissibility table
  search.py       best-first engine, astar / dijkstra / greedy_best_first, plan()
  maps.py         ASCII / PNG I/O, random_grid, random_maze
  inflation.py    inflate (robot radius -> configuration space)
  smoothing.py    smooth_path, line_of_sight, supercover_cells
  viz.py          plot_result, animate_search
scripts/          demo.py, benchmark.py, generate_maps.py
maps/             sample maps
tests/            pytest suite
```

## Roadmap

Obstacle inflation and path smoothing are done (see above). The current design leaves room for these extensions:

- Weighted A\* (the `weight` parameter already exists)
- Theta\* (any-angle paths)
- D\* Lite (replanning)
- 3D grids
- ROS 2 integration: `nav_msgs/OccupancyGrid` in, `nav_msgs/Path` out

## License

[MIT](LICENSE) © 2026 Mohammad Daraiseh
