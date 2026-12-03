# CLAUDE.md — gridplan

A* path-planning library for 2D occupancy grids (robotics), plus baselines, map loaders,
visualizer and benchmark. Owner is a Robotics & AI student: favour clarity and explain
design decisions over cleverness.

## Commands (run from repo root; Windows paths)

```powershell
python -m venv .venv                                         # once
.venv\Scripts\python -m pip install -e ".[dev]"              # once / after dep changes
.venv\Scripts\python -m pytest                               # all tests (~45 s; scripts run as subprocesses)
.venv\Scripts\python -m pytest tests/test_search.py -q       # one file
.venv\Scripts\python -m ruff check .                         # lint
.venv\Scripts\python -m ruff format .                        # format (--check to verify only)
.venv\Scripts\python scripts/demo.py --map maps/maze.txt     # plot a plan
.venv\Scripts\python scripts/demo.py --map maps/trap.txt --algo greedy --animate
.venv\Scripts\python scripts/benchmark.py                    # comparison table
.venv\Scripts\python scripts/replan_demo.py --map maps/trap.txt  # D* Lite vs A* replanning
.venv\Scripts\python scripts/demo3d.py                             # 3D voxel planning
.venv\Scripts\python scripts/generate_maps.py                # regenerate maps/
```

## Layout

- `src/gridplan/grid.py`: `OccupancyGrid`, `Connectivity`, `neighbors()` (no corner-cutting);
  `free_neighbors()` is the single source of the move rule, also used on D* Lite's mutable map.
- `src/gridplan/heuristics.py`: heuristics, `HEURISTICS` registry, `ADMISSIBLE` table.
- `src/gridplan/search.py`: `best_first_search` engine, the `astar`, `dijkstra` and
  `greedy_best_first` planners, the `plan()` dispatcher, and `SearchResult`.
- `src/gridplan/maps.py`: ASCII and PNG I/O, `random_grid`, `random_maze`, `corner_endpoints`.
- `src/gridplan/inflation.py`: `inflate(grid, robot_radius_m)`; obstacle cells are squares,
  blocked if a disk of that radius would overlap one (touching allowed). numpy only, no scipy.
- Costs: `OccupancyGrid.with_costs(costs in [0,1], weight)`; entering a cell costs
  `length * (1 + weight * cost)`, applied in `OccupancyGrid.neighbors` so the engine is unchanged.
  `result.cost` is then the weighted cost; use `path_cost(path)` for geometric length.
  `inflation.proximity_costs` / `obstacle_distance` make costs; `inflate` keeps them.
  Theta* and D* Lite raise on cost-aware grids.
- `src/gridplan/smoothing.py`: `smooth_path` (greedy line-of-sight shortcutting),
  `line_of_sight`, `supercover_cells`, `segment_cost` / `weighted_path_cost` (cost-aware
  shortcut test) (exact integer traversal; corner crossings check both
  side cells, matching no-corner-cutting). Smooth against the grid that was searched.
- `src/gridplan/theta_star.py`: `theta_star` (any-angle A*; default heuristic Euclidean,
  because Octile is inadmissible for any-angle paths). Reuses search.py internals.
- `src/gridplan/dstar_lite.py`: `DStarLite` (optimized D* Lite with a lazy-deletion heap and its
  own mutable map) and `navigate()` (sensor-range exploration with D* Lite or A*).
- `src/gridplan/grid3d.py`: `VoxelGrid` (cells `(layer, row, col)`, connectivity SIX/EIGHTEEN/
  TWENTY_SIX, generalized no-corner-cutting), `random_voxel_grid`. The engine is typed against
  the `SearchSpace` protocol in grid.py; planners default connectivity by grid dimension.
  Theta*, D* Lite, inflation, smoothing are 2D-only and raise on 3D grids.
- `src/gridplan/ros.py`: ROS conversions (data row-major, y up: row = y, col = x; origin = outer
  corner of cell (0,0)). Message types imported lazily, never at module import.
- `src/gridplan/ros_node.py`: `PlannerCore` (all logic, no rclpy, unit-tested) + thin rclpy node;
  console script `gridplan-ros-planner`. ROS tests use stand-in messages locally; the CI `ros2`
  job runs them against real ROS 2 Jazzy and fails if the end-to-end test is skipped.
- `ros2/gridplan_nav2_plugin/`: C++ Nav2 GlobalPlanner plugin (ament_cmake, built with -Werror)
  that forwards createPlan() to the node's `nav_msgs/srv/GetPlan` service. It cannot be built
  on this Windows machine; the CI `nav2` job builds it with colcon and runs
  `test/nav2_end_to_end.py` against a real planner_server. Change it only with that job green.
- `src/gridplan/viz.py`: `plot_result`, `animate_search`, `plot_navigation`, `plot_result_3d`, `trace_frames`, `COLORS`.
- `tests/conftest.py`: holds `reference_costs`, an independent Dijkstra used as ground
  truth. Do not replace it with `gridplan.search`.

## Conventions

- `src/` layout; package is `gridplan`. Python >=3.11, deps limited to numpy + matplotlib.
- Coordinates are `(row, col)` tuples (`Cell`), or `(layer, row, col)` in 3D, matching numpy
  indexing. Never `(x, y)`; world x/y only appear in the ROS adapter.
  When plotting, x = col and y = row.
- `OccupancyGrid.occupied` is a read-only bool array, `True` = obstacle.
- Type hints on every function; Google-style docstrings (ruff `D` rules enforce this in `src/`).
- Small, focused functions. One generic search engine; algorithms differ only by priority.
  New planners should return `SearchResult` and match the `Planner` protocol.
- Planners return a status for a start/goal inside an obstacle; out of bounds raises `ValueError`.
- Randomness always takes an explicit `seed` (`np.random.default_rng(seed)`).
- `viz.py` imports `pyplot` lazily; tests use the Agg backend. Colors in `COLORS` were
  CVD-validated. Re-validate if changed, and never rely on color alone (legend + marker shape).
- Tests: pytest only (no hypothesis); property tests parametrize over seeds; no skips
  as a way to dodge bad random inputs (pick valid inputs instead).
- Every milestone: tests + ruff clean, then a commit with a conventional message
  (`feat:`, `fix:`, `chore:`, `docs:`, `test:`).
- Generated outputs go in `out/` (git-ignored). `docs/` holds the README images.
