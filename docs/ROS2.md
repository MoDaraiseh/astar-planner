# ROS 2 and Nav2

gridplan integrates with ROS 2 at three levels:

| Piece | What it is | Verified by (CI, ROS 2 Humble and Jazzy) |
|---|---|---|
| `gridplan.ros` | Conversions: `nav_msgs/OccupancyGrid` → grid, world ↔ cell, path → `nav_msgs/Path` | Unit tests locally (stand-in messages) and against real messages |
| `gridplan.ros_node` | A planner node: topics in, `/plan` out, `GetPlan` and `PlanOnMap` services | The real node in the official `ros:<distro>` container: map, TF, start and goal in, `/plan` and services out |
| `ros2/gridplan_msgs` | The `PlanOnMap` service definition | Built with colcon |
| `ros2/gridplan_nav2_plugin` | A C++ Nav2 global-planner plugin that delegates to the node | Built with colcon (warnings are errors); a real Nav2 `planner_server` plans through it |
| Whole navigation stack | Nav2 driving a robot with gridplan as its global planner | Jazzy: Nav2's loopback simulator drives a TurtleBot3 to a goal; the run must succeed and end within 0.35 m |

Not yet tried: Gazebo or another physics simulator, and a real robot.

## Installing

ROS 2 is installed with your ROS distribution, not with pip. gridplan supports
Python 3.10+, so it works with Humble (Ubuntu 22.04) and Jazzy (Ubuntu 24.04).
Install it into a Python environment that can see ROS's packages:

```bash
source /opt/ros/jazzy/setup.bash
python3 -m venv --system-site-packages .venv && .venv/bin/pip install -e .
```

## The planner node

```bash
.venv/bin/gridplan-ros-planner --ros-args -p robot_radius:=0.2 -p algorithm:=theta
```

| Topic / service | Type | Direction |
|---|---|---|
| `map_topic` (default `/map`) | `nav_msgs/OccupancyGrid`, transient local | in |
| `/initialpose` | `geometry_msgs/PoseWithCovarianceStamped` (RViz "2D Pose Estimate") | in |
| `/goal_pose` | `geometry_msgs/PoseStamped` (RViz "2D Goal Pose") | in |
| `/plan` | `nav_msgs/Path` | out |
| `service_name` (default `gridplan/get_plan`) | `nav_msgs/srv/GetPlan` on the subscribed map; an empty plan means no path | service |
| `plan_on_map_service` (default `gridplan/plan_on_map`) | `gridplan_msgs/srv/PlanOnMap`: plans on the map sent with the request (needs `ros2/gridplan_msgs` built and sourced) | service |

| Parameter | Default | Meaning |
|---|---|---|
| `algorithm` | `astar` | `astar`, `dijkstra`, `greedy` or `theta` |
| `connectivity` | `8` | 4 or 8 |
| `robot_radius` | `0.0` | metres; obstacles are inflated by this much |
| `strict_clearance` | `false` | keep `robot_radius` along straight segments too, not only at cell centres |
| `smooth` | `true` | smooth the path (cost-aware when costs are on) |
| `occupied_threshold` | `50` | map value (0–100) at or above which a cell is an obstacle |
| `unknown_is_occupied` | `true` | treat unknown (-1) cells as obstacles |
| `cost_weight` | `0.0` | > 0: also avoid high-value cells below the threshold (see below) |
| `map_topic`, `service_name`, `plan_on_map_service` | see above | where to read the map and serve the services |
| `robot_base_frame` | `base_link` | robot frame for the TF start pose |

Numeric parameters accept integers and floats alike (`-p cost_weight:=3` works).

- **Start pose.** For `/goal_pose`, the start is the robot's pose from TF (the map
  frame to `robot_base_frame`) when available, otherwise the last `/initialpose`.
  The services take the start from the request.
- **Exact endpoints.** Planning happens on cell centres, but every path begins at
  exactly the requested start and ends at exactly the goal, with the goal's heading.
  The extra hop from an exact point to its cell's centre stays inside that one free
  cell, so it cannot cross an obstacle.

## Conversions without a node

The conversion functions work on any object shaped like the message, so they can
be used in your own node:

<!-- not-run: needs a received map message -->
```python
from gridplan import astar
from gridplan.ros import grid_from_msg, path_to_msg, world_to_cell

# map_msg is a received nav_msgs/OccupancyGrid; positions are metres in the map frame.
grid = grid_from_msg(map_msg)  # unknown (-1) counts as occupied by default
start = world_to_cell(grid, x, y)  # metres -> (row, col)
result = astar(grid, start, world_to_cell(grid, goal_x, goal_y))
path_msg = path_to_msg(grid, result.path, frame_id="map")
```

ROS conventions to know: `data` is row-major from the map origin and y points up,
so a grid row is a y index and a column is an x index; `origin` is the outer
corner of cell (0, 0). gridplan's own plots draw row 0 at the top, so maps look
vertically flipped compared with RViz. Planning is not affected.

## The Nav2 global-planner plugin

Nav2 loads global planners as C++ plugins, so `ros2/gridplan_nav2_plugin` is a small
C++ bridge:

```
Nav2 planner_server --createPlan()--> GridplanPlanner (C++ plugin)
                                          | gridplan_msgs/srv/PlanOnMap
                                          | (current costmap + start + goal)
                                          v
                                 gridplan node (Python)
```

On every `createPlan()` the plugin copies Nav2's **current** global costmap into
the request, under the costmap's lock, converting cost values exactly as Nav2's own
costmap publisher does. So gridplan never plans on a stale copy of the map. The
plugin waits for the answer on its own client node and executor, so it cannot
deadlock the planner server. If gridplan finds no path the plugin throws Nav2's
`NoValidPathCouldBeFound`; a timeout or cancellation throws `PlannerTimedOut` or
`PlannerCancelled`.

Nav2's inflation is reused. Set `occupied_threshold:=99`: in the costmap, cells
where the robot would touch an obstacle ("inscribed") are 99 and lethal cells 100.
Add `cost_weight:=3` to also follow Nav2's inflation gradient and keep away from
walls where there is room.

The plugin builds against Nav2 **Humble** and **Jazzy** (and later): Jazzy's
`createPlan()` takes a cancel checker and Jazzy has specific planner exceptions,
Humble has neither, and the plugin compiles the right variant. Build both
packages in a ROS 2 workspace with Nav2 installed:

```bash
source /opt/ros/jazzy/setup.bash   # or humble
colcon build --base-paths ros2 && source install/setup.bash
```

Add it to your Nav2 parameters and start the node next to Nav2:

```yaml
planner_server:
  ros__parameters:
    planner_plugins: ["GridPlan"]
    GridPlan:
      plugin: "gridplan_nav2_plugin::GridplanPlanner"
      service_name: "/gridplan/plan_on_map"  # the default
      timeout: 5.0                         # seconds to wait for gridplan
```

```bash
source install/setup.bash   # so the node can import gridplan_msgs
gridplan-ros-planner --ros-args -p occupied_threshold:=99 -p cost_weight:=3
```

CI covers this setup at two levels: `ros2/gridplan_nav2_plugin/test/nav2_end_to_end.py`
runs a real `planner_server` with the plugin (a path through a door, a goal in a
wall rejected, and a door closed in the *live* costmap rejected too), and
`nav2_sim_navigation.py` runs Nav2's full stack on the loopback simulator, where a
TurtleBot3 must drive to a goal on gridplan's paths.

In a typical simulation run, Nav2 asked gridplan for a new global path about once
a second while the robot drove (11 plans, each computed in 0.1–3 ms on the live
costmap), and the robot stopped 0.18 m from the goal, inside Nav2's goal tolerance.

Known limits:

- Rotated map origins are rejected.
- The loopback simulator has no physics or sensor noise; Gazebo and real robots
  are untested.
