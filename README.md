# gridplan

[![CI](https://github.com/MoDaraiseh/astar-planner/actions/workflows/ci.yml/badge.svg)](https://github.com/MoDaraiseh/astar-planner/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A* path planning on 2D occupancy grids, the kind a mobile robot or rover builds from
its sensors. It includes:

- **A\*** with 4- or 8-connectivity in 2D (diagonals cost √2, no corner-cutting past obstacles)
- **Pluggable heuristics**: Manhattan, Euclidean, Octile, Chebyshev and zero
- **Baselines**: Dijkstra and Greedy Best-First, with the same interface
- **Obstacle inflation** by robot radius, so a round robot can be planned as a point
- **Cost-aware search**: paths that keep their distance from obstacles, using proximity costs or a Nav2 costmap's gradient
- **Path smoothing**: line-of-sight shortcutting into straight, any-angle segments
- **Theta\***: any-angle planning, with the line-of-sight shortcut built into the search
- **D\* Lite**: incremental replanning for a robot that discovers obstacles as it drives
- **3D voxel grids** with 6-, 18- or 26-connectivity for A*, Dijkstra and Greedy
- **ROS 2 adapter**: `nav_msgs/OccupancyGrid` in, `nav_msgs/Path` out, plus a ready-made planner node
- **Nav2 global-planner plugin** (C++), so Nav2's planner_server can plan with gridplan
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

### Cost-aware planning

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
print(path_cost(path) * 0.1, "m")  # 12.88 m (9.97 m without costs)
```

Every move still costs at least its length, so all the admissible heuristics stay
admissible, and A* still finds the optimal path for the *weighted* cost. The
heuristic only estimates distance, though, so it underestimates more than before
and A* expands about 3× more nodes. Smoothing accepts a shortcut only if it costs
no more than the stretch of path it replaces, so smoothing never increases the
weighted cost.

```powershell
.venv\Scripts\python scripts/demo.py --map maps/warehouse.png --resolution 0.1 --cost-weight 3 --smooth
```

![Cost-aware path](docs/warehouse_costs.png)

The gray halos show the costs. The path takes the outer aisle and the middle of
each corridor. With ROS 2 or Nav2, set `cost_weight` on the gridplan node: it then
uses the costmap's values below `occupied_threshold` as costs (`value / 100`).
That is Nav2's inflation gradient, so you get the same behavior without computing
`proximity_costs` yourself. Theta\* and D\* Lite do not support costs yet and
raise an error if given a cost-aware grid.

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

### Theta* (any-angle planning)

Smoothing can only straighten the path A* already chose. Theta* builds the shortcut
into the search instead. When it relaxes a neighbor, it first tries to connect that
neighbor straight to the current cell's *parent*, if the parent can see it:

```python
from gridplan import theta_star
from gridplan.maps import load_ascii

m = load_ascii("maps/open_field.txt")
result = theta_star(m.grid, m.start, m.goal)  # same interface as astar
result.path  # waypoints; consecutive ones have line of sight
result.cost  # Euclidean length: 56.61 on open_field (grid A*: 59.94)
```

Theta*'s default heuristic is **Euclidean**. Octile is admissible for grid moves
but can overestimate a straight line at a shallow angle, so it is not admissible
here. Theta* paths are usually close to the shortest any-angle path, but that is not
guaranteed. On random maps it beats A* + smoothing most of the time, but not always.
On the command line, use `--algo theta`.

![Theta* on the warehouse](docs/warehouse_theta.png)

### D* Lite (replanning in an unknown map)

A real robot often starts with an incomplete map and finds obstacles as it drives.
D* Lite keeps its search between map updates and repairs only the part that a change
affects:

```python
from gridplan import DStarLite, OccupancyGrid

known_map = OccupancyGrid.empty(30, 50)  # what the robot knows so far: nothing
start, goal = (1, 1), (28, 48)
planner = DStarLite(known_map, start, goal)
result = planner.plan()
planner.move_start(result.path[1])  # the robot took a step
planner.update_cells({(4, 7): True})  # the sensor saw an obstacle
result = planner.plan()  # repairs only what changed
```

`navigate()` simulates the whole loop. The robot assumes unknown cells are free,
senses obstacles within `sensor_range` cells, and replans when it sees something
new. It can run with D* Lite or with A* from scratch, so you can compare them:

```powershell
.venv\Scripts\python scripts/replan_demo.py --map maps/trap.txt
```

```
planner  reached   driven replans  expanded      ms
dstar       True    76.56      27       727      50
astar       True    76.56      27      2714      46

D* Lite expanded 73% fewer nodes than replanning with A* from scratch.
```

![D* Lite in the trap](docs/trap_dstar.png)

The robot drives straight at the goal and finds the U only once it is inside. It
then sees part of the top arm (the light gray part stayed out of sensor range),
replans, and goes around. Dark cells are obstacles the robot saw.

### 3D voxel grids

`VoxelGrid` holds a 3D occupancy array indexed `(layer, row, col)`, where layer 0
is the bottom. A*, Dijkstra and Greedy work on it unchanged, because the search
engine only needs `neighbors`, `in_bounds` and `is_free`:

```python
from gridplan import VoxelGrid, astar, random_voxel_grid

start, goal = (0, 0, 0), (7, 19, 19)
grid = random_voxel_grid((8, 20, 20), density=0.12, seed=0, keep_free=[start, goal])
result = astar(grid, start, goal)  # defaults to 26-connectivity on a 3D grid
print(result.cost, result.nodes_expanded)  # 30.95, 257 (Dijkstra: 2818)
```

A move along k axes costs √k. The connectivity can be:

- `SIX`: the six faces
- `EIGHTEEN`: faces plus edge diagonals
- `TWENTY_SIX`: faces plus edge and corner diagonals

The no-corner-cutting rule generalizes to 3D: a move along several axes is allowed
only if every partial step is free too. Octile generalizes as well, to
`d1 + (√2−1)·d2 + (√3−√2)·d3` with the offsets sorted `d1 ≥ d2 ≥ d3`. That is
exact on an empty 26-connected grid and admissible for 6 and 18.

```powershell
.venv\Scripts\python scripts/demo3d.py --shape 8x20x20 --density 0.12 --conn 26
```

![3D A*](docs/voxels_astar.png)

Theta\*, D\* Lite, inflation and smoothing are 2D only for now. They raise a clear
error if you give them a `VoxelGrid`.

### ROS 2

`gridplan.ros` converts between ROS messages and gridplan, and `gridplan.ros_node`
is a global-planner node built on it:

| Topic | Type | Direction |
|---|---|---|
| `/map` | `nav_msgs/OccupancyGrid` (transient local, like map_server) | in |
| `/initialpose` | `geometry_msgs/PoseWithCovarianceStamped` (RViz "2D Pose Estimate") | in |
| `/goal_pose` | `geometry_msgs/PoseStamped` (RViz "2D Goal Pose") | in |
| `/plan` | `nav_msgs/Path` | out |

The node takes these parameters:

- `algorithm`: `astar`, `dijkstra`, `greedy` or `theta`
- `connectivity`: 4 or 8
- `robot_radius` (m): obstacles are inflated by this much
- `smooth`: whether to smooth the path
- `occupied_threshold`: occupancy value (0–100) at or above which a cell is an obstacle
- `unknown_is_occupied`: whether unknown cells count as obstacles (default true, so the robot never plans through space nobody has seen)

ROS 2 is installed with your ROS distribution, not with pip. Install gridplan into
a Python environment that can see ROS's packages, then run the node:

```bash
source /opt/ros/jazzy/setup.bash
python3 -m venv --system-site-packages .venv && .venv/bin/pip install -e .
.venv/bin/gridplan-ros-planner --ros-args -p robot_radius:=0.2 -p algorithm:=theta
```

The conversion functions also work without ROS, on any object shaped like the
message:

```python
from gridplan import astar
from gridplan.ros import grid_from_msg, path_to_msg, world_to_cell

# In your own node: map_msg is a received nav_msgs/OccupancyGrid,
# (x, y) and (goal_x, goal_y) are positions in metres in the map frame.
grid = grid_from_msg(map_msg)  # unknown (-1) counts as occupied by default
start = world_to_cell(grid, x, y)  # metres -> (row, col)
result = astar(grid, start, world_to_cell(grid, goal_x, goal_y))
path_msg = path_to_msg(grid, result.path, frame_id="map")
```

ROS conventions to know: `data` is row-major from the map origin, and y points up.
So a grid row is a y index and a column is an x index, and `origin` is the outer
corner of cell (0, 0). gridplan's own plots draw row 0 at the top, so maps look
vertically flipped compared with RViz. Planning is not affected.

### Nav2 global-planner plugin

Nav2 loads global planners as C++ plugins, so `ros2/gridplan_nav2_plugin` is a small
C++ bridge:

```
Nav2 planner_server --createPlan()--> GridplanPlanner (C++ plugin)
                                          | nav_msgs/srv/GetPlan
                                          v
                      gridplan node (Python) <-- /global_costmap/costmap
```

The plugin forwards each request to the gridplan node's `GetPlan` service and
returns the path. The gridplan node plans on **Nav2's own costmap**, so Nav2's
inflation is reused. Set `occupied_threshold:=99`, because Nav2 publishes cells
where the robot would touch an obstacle ("inscribed") as 99 and lethal cells as 100.
If gridplan finds no path, the plugin throws Nav2's `NoValidPathCouldBeFound`. A
timeout or cancellation throws `PlannerTimedOut` or `PlannerCancelled`.

Build the plugin in a ROS 2 Jazzy workspace with Nav2 installed:

```bash
source /opt/ros/jazzy/setup.bash
colcon build --base-paths ros2 && source install/setup.bash
```

Then add it to your Nav2 parameters, and start the gridplan node next to Nav2:

```yaml
planner_server:
  ros__parameters:
    planner_plugins: ["GridPlan"]
    GridPlan:
      plugin: "gridplan_nav2_plugin::GridplanPlanner"
      service_name: "/gridplan/get_plan"  # default: gridplan/get_plan
      timeout: 5.0                         # seconds to wait for gridplan
```

```bash
gridplan-ros-planner --ros-args -p map_topic:=/global_costmap/costmap \
  -p occupied_threshold:=99 -p algorithm:=theta
```

The gridplan node plans on the costmap as Nav2 last published it, which happens
`publish_frequency` times per second. So a plan can be up to one publish period
behind the live costmap. CI builds the plugin and runs a real Nav2
`planner_server` with it: the test publishes a map and checks, through Nav2's
`ComputePathToPose` action, that the path goes through a door and that a goal
inside a wall is rejected (`ros2/gridplan_nav2_plugin/test/`).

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
will vary by machine. "vs opt" is the cost divided by the optimal *grid* path, so
any-angle methods can come in below 1.

```
== warehouse (60x90, (1, 1) -> (58, 88))
config               expanded    cost  vs opt  optimal     ms
dijkstra                 3904  116.47   1.000      yes  45.96
astar/manhattan *         101  118.23   1.015       NO   1.47
astar/euclidean          1880  116.47   1.000      yes  28.32
astar/octile             1283  116.47   1.000      yes  19.56
astar/chebyshev          2370  116.47   1.000      yes  36.33
greedy/octile              98  116.47   1.000      yes   1.57
astar/octile+smooth      1283  108.30   0.930        -  20.23
theta/euclidean           991  108.25   0.929        -  41.86

== random 40x60, density 0.25, 20 seeds (means over solvable maps)
config               expanded  cost  vs opt  optimal     ms
dijkstra                 1768     -   1.000    16/16  17.38
astar/manhattan *         230     -   1.046     1/16   2.81
astar/euclidean          1010     -   1.000    16/16  11.60
astar/octile              806     -   1.000    16/16   9.75
astar/chebyshev          1174     -   1.000    16/16  13.89
greedy/octile              98     -   1.106     1/16   1.31
astar/octile+smooth       806     -   0.960        -   9.93
theta/euclidean           856     -   0.955        -  19.97

== replanning in an unknown map (sensor range 3.0 cells)
map/planner       reached  driven  replans  expanded   ms
open_field/dstar      yes   63.36       31       766   50
open_field/astar      yes   62.77       30       814   19
maze/dstar            yes  188.00      162      2152  202
maze/astar            yes  188.00      162      5333   88
trap/dstar            yes   76.56       27       727   59
trap/astar            yes   76.56       27      2714   41
warehouse/dstar       yes  116.47       70      2109  147
warehouse/astar       yes  116.47       72      3291   67
```

What the results show:

- **Every admissible heuristic finds the optimal path.** The tighter the heuristic,
  the fewer nodes A* expands. The order from fewest to most expansions is Octile,
  Euclidean, Chebyshev, then Dijkstra.
- **Inadmissible Manhattan with 8-connectivity** expands far fewer nodes but returns
  paths about 5% longer. It behaves like Weighted A*: faster, but not optimal.
- **Greedy** is fastest but about 10% off optimal on random maps. On `trap`, it has
  to fill the whole U before it can escape, so it loses its speed advantage.
- **Cost-aware planning trades length for clearance.** On the warehouse, weight 3
  more than doubles the mean clearance (0.14 → 0.34 m) for a 29% longer path.
  Weight 10 adds almost nothing on top, because the path is already in the middle
  of the aisles:

  ```
  config     expanded  length  min clr  mean clr   ms
  weight 0       1240    9.97     0.05      0.14   33
  weight 1       3685   10.28     0.05      0.18  101
  weight 3       3572   12.88     0.21      0.34   96
  weight 10      3498   12.93     0.25      0.35  194
  ```
- **Any-angle paths are 4–7% shorter than the best grid path.** Theta* is slightly
  shorter than A* + smoothing but takes about twice as long, because it checks line
  of sight every time it relaxes a neighbor.
- **D\* Lite expands 1.6–3.7× fewer nodes** than A* from scratch when replanning in
  the maze, trap and warehouse, and about the same on the open field. In pure Python
  its extra bookkeeping per node makes it **slower in wall-clock time** at these map
  sizes. Node expansions are the measure that carries over to a compiled
  implementation, where the bookkeeping is cheap.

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
  world-coordinate conversion that ROS 2 needs. D* Lite keeps its own mutable copy
  of the map, and it shares the neighbor rule (`free_neighbors`) with everything
  else, so the corner-cutting logic exists in exactly one place.
- **D\* Lite searches backward from the goal.** The goal never moves, so the search
  tree stays valid as the robot drives. A key modifier `km` absorbs the robot's
  movement, so the priority queue never has to be re-sorted. When a cell gets
  cheaper, its neighbors are updated in O(1). Only cells whose cost depended on a
  cell that got *more expensive* are recomputed from scratch.

## Testing

```powershell
.venv\Scripts\python -m pytest
.venv\Scripts\python -m ruff check .
.venv\Scripts\python -m ruff format --check .
```

The suite has about 1,500 tests and covers:

- **Required cases:** a simple path, no path, start equal to goal, and start or
  goal inside an obstacle.
- **Optimality property test:** A* cost equals Dijkstra cost on 50 seeded random
  maps, for both connectivities and every admissible heuristic.
- **Heuristic checks:** admissibility and consistency.
- **Inflation and smoothing:** each is checked against a slow, brute-force version
  written directly from its definition.
- **Theta\*:** finds a path exactly when one exists, every segment has line of
  sight, and the path is never longer than the optimal grid path on the fixed test
  maps.
- **D\* Lite:** after robot moves and random obstacles appearing and disappearing,
  every repaired plan equals a fresh optimal search on the updated map.
  This includes a stress test on large, open maps, which caught a floating-point bug
  in the priority keys (see `DStarLite._key`).
- **Costs:** A* still equals Dijkstra and an independent search on random cost
  grids, the heuristics stay admissible and consistent, costs pull paths to the
  middle of a corridor, and cost-aware smoothing never raises the weighted cost.
- **3D:** A* equals Dijkstra on random voxel grids for 6, 18 and 26-connectivity;
  the 3D heuristics are checked for admissibility and consistency; and a stack of
  identical layers must give exactly the 2D optimal cost.
- **ROS 2:** map layout (y points up), thresholds, coordinate round trips, and the
  `nav_msgs/Path` contents. These run locally with stand-in messages. In CI, a job
  in the official `ros:jazzy` container runs them against the real message types
  and runs the node end to end (map, start and goal in, `/plan` out).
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
  theta_star.py   theta_star (any-angle A*)
  dstar_lite.py   DStarLite (incremental replanning), navigate (simulation)
  grid3d.py       VoxelGrid, random_voxel_grid (6/18/26-connectivity)
  ros.py          nav_msgs/OccupancyGrid <-> grid, world <-> cell, nav_msgs/Path
  ros_node.py     ROS 2 planner node (PlannerCore + rclpy wiring)
  viz.py          plot_result, animate_search, plot_navigation, plot_result_3d
scripts/          demo.py, demo3d.py, replan_demo.py, benchmark.py, generate_maps.py
ros2/gridplan_nav2_plugin/   C++ Nav2 global-planner plugin (bridge to the gridplan node)
maps/             sample maps
tests/            pytest suite
```

## Roadmap

Done: Weighted A\* (the `weight` parameter), obstacle inflation, path smoothing,
Theta\*, D\* Lite, 3D voxel grids, the ROS 2 adapter, the Nav2 plugin and cost-aware search.
Possible next steps:

- Extend Theta\*, D\* Lite, inflation and smoothing to 3D
- Cost-aware Theta\* and D\* Lite

## License

[MIT](LICENSE) © 2026 Mohammad Daraiseh
