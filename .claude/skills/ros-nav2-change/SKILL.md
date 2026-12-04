---
name: ros-nav2-change
description: How to change and verify the ROS 2 adapter, the planner node, gridplan_msgs or the C++ Nav2 plugin in gridplan, which cannot be built or run on the development machine. Use when editing src/gridplan/ros.py, src/gridplan/ros_node.py, anything under ros2/, or the ros2/nav2/nav2-sim CI jobs.
---

# Change the ROS 2 / Nav2 code

ROS 2 and Nav2 are not installed locally (Windows, no ROS). The only real
verification is CI, in the official `ros:jazzy` container.

## Before pushing

1. Keep logic out of rclpy: put it in `PlannerCore` / `settings_from_parameters`
   (`ros_node.py`) or pure functions in `ros.py`, and unit-test it in
   `tests/test_ros.py`. Those tests run locally with stand-in message classes that
   mirror the real field layout.
2. Message types are imported lazily, inside functions, never at module import, so
   `import gridplan` works without ROS.
3. For the C++ plugin there is no local compiler check: reread the code against the
   `nav2_core::GlobalPlanner` API of **both** Humble and Jazzy (read the sources with
   `gh api "repos/ros-navigation/navigation2/contents/<path>?ref=humble"`). Humble's
   `createPlan()` has no cancel checker and no specific planner exceptions. CMake
   builds with `-Werror`. Keep the Python package compatible with Python 3.10.
4. For risky changes, work on a branch and run CI there:
   `gh workflow run ci.yml --ref <branch>`; merge to main only when it is green.
5. Run the `verify` skill.

## After pushing

Watch the run and confirm the real tests ran, not just that the jobs are green:

```bash
id=$(gh run list --workflow ci.yml --limit 1 --json databaseId -q '.[0].databaseId')
gh run watch "$id" --exit-status
job=$(gh run view "$id" --json jobs -q '.jobs[] | select(.name | startswith("ROS 2")) | .databaseId')
gh run view --job "$job" --log | grep -E "test_node_end_to_end|passed"
job=$(gh run view "$id" --json jobs -q '.jobs[] | select(.name | startswith("Nav2")) | .databaseId')
gh run view --job "$job" --log | grep -E "Created global planner plugin|GetPlan:|end-to-end test passed"
```

- `ros2` job: fails if the end-to-end node test was skipped.
- `nav2` jobs (Humble, Jazzy): build gridplan_msgs and the plugin with colcon and
  run `ros2/gridplan_nav2_plugin/test/nav2_end_to_end.py` against a real
  `planner_server` (path through a door with exact endpoints; goal in a wall
  rejected; a door closed in the live costmap rejected).
- `nav2-sim` job (Jazzy): `nav2_sim_navigation.py` runs Nav2's full stack on the
  loopback simulator; a TurtleBot3 must reach a goal on gridplan's paths. Its step
  "gridplan node log" prints every plan the node served.

## Conventions to keep

ROS map data is row-major with y up (grid row = y, column = x); `origin` is the
outer corner of cell (0, 0); unknown counts as occupied by default; with Nav2 use
`occupied_threshold:=99` (inscribed) and optionally `cost_weight`. Update
`docs/ROS2.md` with any change in topics, parameters or behavior.
