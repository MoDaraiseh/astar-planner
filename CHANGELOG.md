# Changelog

Notable changes, newest first. There are no tagged releases yet; the package
version is in `pyproject.toml`.

## Unreleased: 0.2.0 (cleanup)

- **New: map preprocessing.** `gridplan.preprocess.downsample` coarsens a map
  conservatively (any covered obstacle blocks the coarse cell, costs take the
  maximum, `origin` kept and `resolution` scaled) and
  `gridplan.preprocess.nearest_free` snaps a blocked start or goal to the closest
  free cell, in metres, with an optional `max_distance`.
- **New: pose spacing.** `path_to_poses` and `path_to_msg` take `spacing=` so a
  path can be densified for controllers that follow it at a fixed lookahead.
- **Fix: input validation.** Non-finite `weight`, `resolution`, `robot_radius`,
  `max_distance`, `radius` and `decay` are rejected; `smooth_path` refuses a path
  that crosses obstacles on the grid it is given; `START_INVALID`/`GOAL_INVALID`
  now carry an empty trace; `update_cells` and `move_start` validate cells
  (a negative index used to wrap to another cell); `navigate` validates
  `sensor_range` and the shape of a supplied known map; `image_to_gray` scales
  16-bit images by 65535, not 255; `parse_ascii` accepts CRLF blank lines and
  `load_ascii` accepts a UTF-8 BOM; `to_ascii` refuses markers that would erase an
  obstacle; `VoxelGrid.from_layers` keeps the origin and rejects mixed
  resolutions; `inflate` clamps the radius to the grid diagonal.
- **Type checking.** mypy runs clean on `src/` and in CI. The search engine is now
  generic over the cell type, so `astar` on a 2D grid returns a `SearchResult` of 2D
  cells and on a 3D grid one of 3D cells. The package ships a `py.typed` marker.
- **Fix: ROS parameters.** `-p cost_weight:=3` (an integer for a float parameter)
  used to be rejected by ROS; parameters are now converted leniently and checked by
  `settings_from_parameters`.
- **Fix: `package.xml`** maintainer address now uses the correct GitHub no-reply
  form.
- **Docs.** The README is a short overview; the detail moved to `docs/GUIDE.md`,
  `docs/DESIGN.md`, `docs/ROS2.md` and `docs/BENCHMARKS.md`. Every Python example in
  them is executed by `tests/test_docs.py`, which also checks that printed numbers
  match the docs and that relative links resolve.
- **Tests.** New edge-case tests (planner dispatch, input validation, the 3D plot,
  `scripts/demo3d.py`). Script tests are marked `slow`: `pytest -m "not slow"` runs
  in about 45 s. Coverage is about 95% (the rest is the rclpy node, run in CI).
- **Repository.** `.gitattributes`, `.mailmap`, Dependabot for GitHub Actions, CI
  actions pinned to commit SHAs, `workflow_dispatch`, job timeouts, ruff bounded to
  `<0.18`, version read from package metadata, project URLs and classifiers.
- **Claude Code skills** in `.claude/skills/` for the common workflows: verifying a
  change, refreshing benchmark numbers, adding a planner, and changing the ROS/Nav2
  code.

## 2026-12-04

- Cost-aware search: per-cell costs with a weight, proximity costs, cost-aware
  smoothing, `cost_weight` for the ROS node (uses Nav2's inflation gradient).
- Nav2 global-planner plugin (C++) bridging to the gridplan node over
  `nav_msgs/srv/GetPlan`; CI builds it and plans through a real `planner_server`.
- 3D voxel grids (6/18/26-connectivity) and a ROS 2 adapter with a planner node;
  CI runs the ROS tests in the `ros:jazzy` container.
- Theta\* any-angle planning and D\* Lite incremental replanning, with a navigation
  simulator. A stress test found and fixed a floating-point key bug in D\* Lite.
- Path smoothing by line-of-sight shortcutting; obstacle inflation by robot radius.
- MIT license and GitHub Actions CI.
- The original v1: grid and heuristics, the generic best-first engine with A*,
  Dijkstra and Greedy, ASCII/PNG/random maps, the visualizer and animation, and the
  benchmark.

## Known limitations

- **Cost-aware Theta\* and D\* Lite** are not implemented; both raise a clear error on
  a cost-aware grid. Use A* with cost-aware smoothing instead.
- **3D** supports A*, Dijkstra and Greedy only; Theta\*, D\* Lite, inflation and
  smoothing are 2D-only.
- **Performance.** Pure Python: D\* Lite expands fewer nodes than A*-from-scratch
  but is slower in wall-clock time at these map sizes, and cost-aware A* expands
  about 3× more nodes than plain A*.
- **ROS / Nav2** are verified in CI containers only, not yet on a robot or in a
  simulator. Paths start and end at cell centres, rotated map origins are rejected,
  and the node plans on the last *published* costmap.
- **Clearance along straight segments.** Inflation guarantees clearance at cell
  centres; a straight segment can pass up to about 0.71 cells closer.
