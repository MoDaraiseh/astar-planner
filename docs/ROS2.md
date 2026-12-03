# ROS 2 and Nav2

gridplan integrates with ROS 2 at three levels:

| Piece | What it is | Verified by |
|---|---|---|
| `gridplan.ros` | Conversions: `nav_msgs/OccupancyGrid` → grid, world ↔ cell, path → `nav_msgs/Path` | Unit tests locally (stand-in messages) and in CI against real ROS 2 Jazzy messages |
| `gridplan.ros_node` | A planner node: topics in, `/plan` out, plus a `GetPlan` service | CI starts the real node in the `ros:jazzy` container, publishes a map, start and goal, and checks `/plan` and the service |
| `ros2/gridplan_nav2_plugin` | A C++ Nav2 global-planner plugin that delegates to the node | CI builds it with colcon (warnings are errors) and plans through a real Nav2 `planner_server` |

Nothing here has been run against a live robot or a simulator yet.

## Installing

ROS 2 is installed with your ROS distribution, not with pip. Install gridplan into a
Python environment that can see ROS's packages:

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
| `service_name` (default `gridplan/get_plan`) | `nav_msgs/srv/GetPlan`; an empty plan means no path | service |

| Parameter | Default | Meaning |
|---|---|---|
| `algorithm` | `astar` | `astar`, `dijkstra`, `greedy` or `theta` |
| `connectivity` | `8` | 4 or 8 |
| `robot_radius` | `0.0` | metres; obstacles are inflated by this much |
| `smooth` | `true` | smooth the path (cost-aware when costs are on) |
| `occupied_threshold` | `50` | map value (0–100) at or above which a cell is an obstacle |
| `unknown_is_occupied` | `true` | treat unknown (-1) cells as obstacles |
| `cost_weight` | `0.0` | > 0: also avoid high-value cells below the threshold (see below) |
| `map_topic`, `service_name` | see above | where to read the map and serve `GetPlan` |

Numeric parameters accept integers and floats alike (`-p cost_weight:=3` works).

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
path_msg = path_to_msg(grid, result.path, frame_id="map", spacing=0.1)  # poses every 0.1 m
```

`spacing` is optional (on `path_to_poses` too). Without it a path has one pose per
cell, or per smoothed waypoint, which is fine for RViz but sparse for a controller
that follows the path at a fixed lookahead.

ROS conventions to know: `data` is row-major from the map origin and y points up,
so a grid row is a y index and a column is an x index; `origin` is the outer
corner of cell (0, 0). gridplan's own plots draw row 0 at the top, so maps look
vertically flipped compared with RViz. Planning is not affected.

## The Nav2 global-planner plugin

Nav2 loads global planners as C++ plugins, so `ros2/gridplan_nav2_plugin` is a small
C++ bridge:

```
Nav2 planner_server --createPlan()--> GridplanPlanner (C++ plugin)
                                          | nav_msgs/srv/GetPlan
                                          v
                      gridplan node (Python) <-- /global_costmap/costmap
```

The plugin forwards each request to the node's `GetPlan` service and returns the
path. It waits on its own client node and executor, so it cannot deadlock the
planner server. If gridplan finds no path the plugin throws Nav2's
`NoValidPathCouldBeFound`; a timeout or cancellation throws `PlannerTimedOut` or
`PlannerCancelled`.

The node plans on **Nav2's own costmap**, so Nav2's inflation is reused. Set
`occupied_threshold:=99`: Nav2 publishes cells where the robot would touch an
obstacle ("inscribed") as 99 and lethal cells as 100. Add `cost_weight:=3` to also
follow Nav2's inflation gradient and keep away from walls where there is room.

Build the plugin in a ROS 2 Jazzy workspace with Nav2 installed:

```bash
source /opt/ros/jazzy/setup.bash
colcon build --base-paths ros2 && source install/setup.bash
```

Add it to your Nav2 parameters and start the node next to Nav2:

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
  -p occupied_threshold:=99 -p cost_weight:=3
```

Known limits:

- The node plans on the costmap as Nav2 last published it (`publish_frequency`
  times per second), so a plan can be up to one publish period behind.
- Paths start and end at cell centres, up to half a cell from the requested poses.
- Rotated map origins are rejected.
