# Changelog

Notable changes, newest first. Releases are tagged `vX.Y.Z` and published as
GitHub Releases; the package installs as `astar-planner` and imports as `gridplan`.

## Unreleased

- Project skills for changing the sample maps and cutting a release.

## 0.2.0 (2026-12-04)

### Packaging

- **Installs as `astar-planner`** (the repository's name; `gridplan` was taken on
  PyPI by an unrelated project). The import name stays `gridplan`.
- Python 3.10+ (for ROS 2 Humble).
- Release workflow: a version tag builds the wheel and sdist, attaches them to the
  GitHub Release, and publishes to PyPI via Trusted Publishing once enabled.
- About 2–2.5× faster grid search (A* 19.6 → 9.0 ms, Dijkstra 46 → 19 ms on the
  warehouse map), with identical paths and node counts.
- Every deterministic benchmark number in the docs is recomputed by the tests.

### Every planner everywhere

- **Cost-aware Theta\* and D\* Lite.** Theta\* costs each straight segment by the
  cells it crosses; D\* Lite handles the directed costs (a move pays for the cell it
  enters) and still matches a fresh optimal search after map changes.
- **3D everywhere.** Theta\*, D\* Lite, inflation, obstacle distances, line of sight
  and smoothing all work on `VoxelGrid`. The line traversal is dimension-generic and
  includes every cell a segment touches, edge and corner cases included.
- **Clearance along segments.** `inflate(..., along_segments=True)` (demo
  `--strict-clearance`, node `strict_clearance`) guarantees the robot radius at every
  point of a smoothed or Theta\* path, not only at cell centres.
- **Live parameters.** `ros2 param set` on the node applies at once; invalid values are
  rejected with the reason.
- **Navigation sensing** also notices believed obstacles that are gone.
- Planner helpers moved to `gridplan/_common.py` (no private cross-module imports).

### Robot readiness

- **Exact endpoints.** Paths start and end at exactly the requested poses, and end
  with the goal's heading, instead of at the nearest cell centres. The extra hop to
  a cell centre stays inside that free cell.
- **Live costmap.** The Nav2 plugin now sends Nav2's current costmap with every
  request through a new `gridplan_msgs/srv/PlanOnMap` service (new package
  `ros2/gridplan_msgs`), so gridplan never plans on a stale published copy. CI
  proves it: after a door is closed in the live costmap, planning fails.
- **TF start pose.** For `/goal_pose`, the node takes the robot's start from TF
  (`map` to `robot_base_frame`), falling back to `/initialpose`.
- **Humble.** The plugin compiles against Nav2 Humble and Jazzy (different
  `createPlan()` signature and exception types), and the package supports Python
  3.10. CI runs the ROS and Nav2 jobs on both distributions.
- **Simulation test.** CI runs Nav2's full navigation stack on the loopback
  simulator with a TurtleBot3, gridplan as the only global planner, and checks the
  robot reaches the goal.

### Cleanup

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

## 0.1.0 (2026-12-04)

The first version, built milestone by milestone.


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

- **3D**: the `navigate()` simulator is 2D-only (every planner, inflation and
  smoothing work in 3D).
- **Performance.** Pure Python: D\* Lite expands fewer nodes than A*-from-scratch
  but is slower in wall-clock time at these map sizes, and cost-aware A* expands
  about 3× more nodes than plain A*.
- **ROS / Nav2** are verified in CI containers, including a full Nav2 run on the
  loopback simulator (Jazzy); not yet in Gazebo or on a real robot. The loopback
  simulator has no physics or sensor noise. Rotated map origins are rejected.
- **PyPI.** The release workflow can publish `astar-planner` to PyPI, but that needs a
  one-time Trusted Publisher setup on PyPI by the project owner (see
  `.github/workflows/release.yml`); until then releases are on GitHub only.
