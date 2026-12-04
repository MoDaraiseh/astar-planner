# Usage guide

Every Python example on this page is run by the test suite
(`tests/test_docs.py`), so the code and the numbers in the comments stay accurate.
On Linux or macOS, use `.venv/bin/python` wherever this guide says
`.venv\Scripts\python`.

- [Planning on a grid](#planning-on-a-grid)
- [Command-line demos](#command-line-demos)
- [Maps](#maps)
- [Robot radius (obstacle inflation)](#robot-radius-obstacle-inflation)
- [Cost-aware planning](#cost-aware-planning)
- [Path smoothing](#path-smoothing)
- [Theta* (any-angle planning)](#theta-any-angle-planning)
- [D* Lite (replanning in an unknown map)](#d-lite-replanning-in-an-unknown-map)
- [3D voxel grids](#3d-voxel-grids)

## Planning on a grid

```python
import matplotlib.pyplot as plt

from gridplan import Connectivity, astar
from gridplan.heuristics import euclidean
from gridplan.maps import load_ascii, random_grid
from gridplan.viz import plot_result

m = load_ascii("maps/maze.txt")  # grid + start (S) + goal (G)
result = astar(m.grid, m.start, m.goal)  # 8-connected, octile heuristic
print(result.status, result.cost, result.nodes_expanded)
# SearchStatus.SUCCESS 188.0 265

start, goal = (0, 0), (39, 59)
grid = random_grid((40, 60), density=0.25, seed=1, keep_free=[start, goal])
result = astar(
    grid, start, goal, heuristic=euclidean, connectivity=Connectivity.FOUR, record_trace=True
)
plot_result(grid, result, start, goal)
plt.show()
```

Cells are `(row, col)` tuples that index the numpy array directly. `astar`,
`dijkstra`, `greedy_best_first` and `theta_star` share one interface, and
`plan("astar" | "dijkstra" | "greedy" | "theta", ...)` picks one by name. Each
returns a `SearchResult`:

| field | meaning |
|---|---|
| `status` | `SUCCESS`, `NO_PATH`, `START_INVALID` or `GOAL_INVALID` (start or goal inside an obstacle) |
| `path` | cells from start to goal, or `[]` |
| `cost` | path cost (including any cost penalty), or `inf` if there is no path |
| `nodes_expanded` | cells popped from the open set and closed |
| `runtime_s` | wall-clock search time |
| `trace` | expansion order, only recorded with `record_trace=True` (used by the visualizer) |

A start or goal outside the grid raises `ValueError`. `path_cost(path)` gives the
geometric length of any path.

## Command-line demos

```powershell
.venv\Scripts\python scripts/demo.py --map maps/maze.txt
.venv\Scripts\python scripts/demo.py --map maps/trap.txt --algo greedy --animate
.venv\Scripts\python scripts/demo.py --map maps/warehouse.png --conn 4 --save out/warehouse.png
.venv\Scripts\python scripts/demo.py --random 40x60 --density 0.25 --seed 3 --animate --save out/r.gif
```

`scripts/demo.py --help` lists every option. The main ones:

| option | effect |
|---|---|
| `--algo {astar,dijkstra,greedy,theta}` | planner |
| `--heuristic {manhattan,euclidean,octile,chebyshev,zero}` | heuristic (warns if not admissible) |
| `--conn {4,8}`, `--weight W` | connectivity, Weighted A* |
| `--start ROW,COL`, `--goal ROW,COL` | override the map's endpoints |
| `--resolution M`, `--robot-radius M`, `--inflate-border`, `--strict-clearance` | obstacle inflation |
| `--cost-weight W`, `--cost-radius M` | cost-aware planning |
| `--smooth` | smooth the path |
| `--animate`, `--max-frames N`, `--save FILE` | animation; save as `.png` or `.gif` |

Other scripts: `scripts/replan_demo.py` (D* Lite), `scripts/demo3d.py` (3D),
`scripts/benchmark.py` (see [BENCHMARKS.md](BENCHMARKS.md)) and
`scripts/generate_maps.py` (rebuilds `maps/` deterministically).

## Maps

ASCII maps use one character per cell: `#` for an obstacle, `.` for free space, and
`S` and `G` for an optional start and goal. In PNG maps, dark pixels are obstacles
and transparent pixels count as free. `random_grid` and `random_maze` generate maps
from a seed, so the same seed always gives the same map.

## Robot radius (obstacle inflation)

The planners treat the robot as a point. To plan for a round robot, first grow every
obstacle by the robot's radius, then plan on the result:

```python
from gridplan import astar, inflate
from gridplan.maps import load_png

grid = load_png("maps/warehouse.png", resolution=0.1)  # 0.1 m per cell
safe = inflate(grid, robot_radius=0.25)  # metres -> 2.5 cells
result = astar(safe, (5, 5), (54, 84))
print(result.success)  # True
```

A cell is blocked if a robot centred on it would overlap an obstacle cell; just
touching is allowed. If the start or goal is too close to a wall, the result is
`START_INVALID` or `GOAL_INVALID`. `border_is_obstacle=True` also keeps the robot
away from the edge of the map.

```powershell
.venv\Scripts\python scripts/demo.py --map maps/warehouse.png --resolution 0.1 --robot-radius 0.25
```

![Inflated warehouse](images/warehouse_inflated.png)

The gray inflation zone closes the 0.4 m gaps between shelf units, so a robot with
a 0.25 m radius has to go around the outer aisle. Its path costs 133.7 instead of
116.5 for a point robot.

## Cost-aware planning

Inflation is a hard limit: the robot either fits through a gap or it doesn't. Often
you also want a *soft* preference, such as "stay away from walls when there is
room". A grid can carry a per-cell cost in [0, 1], and entering a cell then costs
`step length × (1 + weight × cost)`:

```python
from gridplan import astar, path_cost, smooth_path
from gridplan.inflation import proximity_costs
from gridplan.maps import load_png

grid = load_png("maps/warehouse.png", resolution=0.1)
costs = proximity_costs(grid, radius=0.6)  # 1 next to obstacles, decaying to 0 at 0.6 m
safe = grid.with_costs(costs, weight=3.0)
result = astar(safe, (5, 5), (54, 84))  # result.cost includes the penalty
path = smooth_path(safe, result.path)  # cost-aware: won't cut back towards the walls
print(round(path_cost(path) * 0.1, 2), "m")  # 12.88 m (9.97 m without costs)
```

Every move still costs at least its length, so all admissible heuristics stay
admissible and A* still finds the optimal path for the *weighted* cost. The
heuristic only estimates distance, though, so it underestimates more than before
and A* expands about 3× more nodes. Smoothing accepts a shortcut only if it costs
no more than the stretch of path it replaces.

```powershell
.venv\Scripts\python scripts/demo.py --map maps/warehouse.png --resolution 0.1 --cost-weight 3 --smooth
```

![Cost-aware path](images/warehouse_costs.png)

The gray halos show the costs; the path takes the outer aisle and the middle of each
corridor. With ROS 2 or Nav2, set `cost_weight` on the gridplan node instead (see
[ROS2.md](ROS2.md)). Every planner supports costs: Theta\* costs each straight
segment by the cells it crosses, and D\* Lite repairs plans on cost-aware grids
too.

## Path smoothing

Grid paths zig-zag because they can only move in 4 or 8 directions. `smooth_path`
shortcuts them into straight, any-angle segments wherever there is a clear line of
sight:

```python
from gridplan import astar, path_cost, smooth_path
from gridplan.maps import load_ascii

m = load_ascii("maps/open_field.txt")
result = astar(m.grid, m.start, m.goal)
waypoints = smooth_path(m.grid, result.path)
print(len(result.path), "->", len(waypoints))  # 51 -> 11
print(round(result.cost, 2), "->", round(path_cost(waypoints), 2))  # 59.94 -> 57.4
```

The waypoints are a subset of the grid path with the same start and goal, the
smoothed path is never longer, and every segment crosses only free cells. When a
segment passes exactly through a cell corner, both cells beside the corner must be
free, matching the planners' no-corner-cutting rule.

For a robot with a radius, smooth against the **inflated** grid. Plain inflation
guarantees clearance at cell centres, but a straight segment can pass up to about
0.71 cells from one. Inflate with `along_segments=True` (`--strict-clearance` in
the demo, `strict_clearance` on the ROS node) to guarantee the radius at every
point of the path. On the test maps, plain inflation let 13 of 19 smoothed paths
come closer than the radius somewhere; with the option, none did.

![Smoothed path](images/open_field_smoothed.png)

## Theta* (any-angle planning)

Smoothing can only straighten the path A* already chose. Theta* builds the shortcut
into the search: when it relaxes a neighbor, it first tries to connect that neighbor
straight to the current cell's *parent*, if the parent can see it.

```python
from gridplan import theta_star
from gridplan.maps import load_ascii

m = load_ascii("maps/open_field.txt")
result = theta_star(m.grid, m.start, m.goal)  # same interface as astar
print(round(result.cost, 2))  # 56.61 (grid A*: 59.94); path = waypoints with line of sight
```

Theta\*'s default heuristic is **Euclidean**. Octile is admissible for grid moves
but can overestimate a straight line at a shallow angle, so it is not admissible
here. Theta\* paths are usually close to the shortest any-angle path, but that is not
guaranteed: on random maps it beats A* + smoothing most of the time, not always.

![Theta* on the warehouse](images/warehouse_theta.png)

## D* Lite (replanning in an unknown map)

A real robot often starts with an incomplete map and finds obstacles as it drives.
D\* Lite keeps its search between map updates and repairs only what a change
affects:

```python
from gridplan import DStarLite, OccupancyGrid

known_map = OccupancyGrid.empty(30, 50)  # what the robot knows so far: nothing
planner = DStarLite(known_map, start=(1, 1), goal=(28, 48))
result = planner.plan()
planner.move_start(result.path[1])  # the robot took a step
planner.update_cells({(4, 7): True})  # the sensor saw an obstacle
result = planner.plan()  # repairs only what changed
print(result.success, result.path[0])  # True (2, 2)
```

`navigate()` simulates the whole loop: the robot assumes unknown cells are free,
senses obstacles within `sensor_range` cells, and replans when it sees something
new, using D\* Lite or A* from scratch.

```powershell
.venv\Scripts\python scripts/replan_demo.py --map maps/trap.txt
```

```
planner  reached   driven replans  expanded      ms
dstar       True    76.56      27       727      50
astar       True    76.56      27      2714      46

D* Lite expanded 73% fewer nodes than replanning with A* from scratch.
```

![D* Lite in the trap](images/trap_dstar.png)

The robot drives straight at the goal and finds the U only once inside it. It sees
part of the top arm (the light gray part stayed out of sensor range), replans and
goes around. Dark cells are obstacles it saw.

## 3D voxel grids

`VoxelGrid` holds a 3D occupancy array indexed `(layer, row, col)`, with layer 0 at
the bottom. Every planner works on it: A*, Dijkstra, Greedy, Theta\* and D\* Lite.

```python
from gridplan import astar, random_voxel_grid

start, goal = (0, 0, 0), (7, 19, 19)
grid = random_voxel_grid((8, 20, 20), density=0.12, seed=0, keep_free=[start, goal])
result = astar(grid, start, goal)  # defaults to 26-connectivity on a 3D grid
print(round(result.cost, 2), result.nodes_expanded)  # 30.95 257
```

A move along k axes costs √k; connectivity `SIX` (faces), `EIGHTEEN` (plus edge
diagonals) or `TWENTY_SIX` (plus corner diagonals). The no-corner-cutting rule
generalizes: a multi-axis move needs every partial step to be free. Octile becomes
`d1 + (√2−1)·d2 + (√3−√2)·d3` with offsets sorted `d1 ≥ d2 ≥ d3`, exact on an empty
26-connected grid and admissible for 6 and 18.

```powershell
.venv\Scripts\python scripts/demo3d.py --shape 8x20x20 --density 0.12 --conn 26
```

![3D A*](images/voxels_astar.png)

Inflation (`inflate`, `obstacle_distance`), line of sight and smoothing work in 3D
too: the line traversal includes every voxel a segment touches, including the
edge and corner cases, and `inflate(..., along_segments=True)` adds half a cube
diagonal (√3/2 voxels). Only the `navigate()` simulator is 2D-only.
