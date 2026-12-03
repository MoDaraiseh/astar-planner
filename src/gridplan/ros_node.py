"""A ROS 2 global-planner node built on gridplan.

Topics:

* subscribes ``map_topic`` (default ``/map``; ``nav_msgs/OccupancyGrid``,
  transient-local like map_server and the Nav2 costmap publisher)
* subscribes ``/initialpose`` (``geometry_msgs/PoseWithCovarianceStamped``, RViz "2D Pose Estimate")
* subscribes ``/goal_pose`` (``geometry_msgs/PoseStamped``, RViz "2D Goal Pose")
* publishes ``/plan`` (``nav_msgs/Path``)
* serves ``service_name`` (default ``gridplan/get_plan``; ``nav_msgs/srv/GetPlan``),
  which the Nav2 plugin in ``ros2/gridplan_nav2_plugin`` calls

Parameters: ``algorithm`` (astar | dijkstra | greedy | theta), ``connectivity``
(4 | 8), ``robot_radius`` (m), ``smooth`` (bool), ``occupied_threshold`` (0..100),
``unknown_is_occupied`` (bool), ``cost_weight`` (>= 0; 0 = plain distance, > 0 =
also avoid high-cost cells such as Nav2's inflation gradient), ``map_topic``,
``service_name``.

With Nav2, point ``map_topic`` at ``/global_costmap/costmap`` and set
``occupied_threshold:=99``: Nav2 publishes its costmap with "inscribed" cells
(where the robot would touch an obstacle) as 99 and lethal ones as 100, so its
own inflation is reused and ``robot_radius`` should stay 0.

Run (inside a sourced ROS 2 environment, with gridplan installed)::

    gridplan-ros-planner --ros-args -p robot_radius:=0.2 -p algorithm:=theta

All logic lives in :class:`PlannerCore`, which has no rclpy dependency and is
unit-tested on its own; :class:`PlannerNode` only wires topics to it.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any

from gridplan.grid import Cell, Connectivity, OccupancyGrid
from gridplan.inflation import inflate
from gridplan.ros import grid_from_msg, path_to_msg, world_to_cell
from gridplan.search import ALGORITHMS, SearchResult, path_cost, plan
from gridplan.smoothing import smooth_path


@dataclass
class PlannerSettings:
    """Node parameters, with their defaults."""

    algorithm: str = "astar"
    connectivity: int = 8
    robot_radius: float = 0.0
    smooth: bool = True
    occupied_threshold: int = 50
    unknown_is_occupied: bool = True
    cost_weight: float = 0.0

    def __post_init__(self) -> None:
        if self.algorithm not in ALGORITHMS:
            raise ValueError(f"algorithm must be one of {ALGORITHMS}, got {self.algorithm!r}")
        if self.connectivity not in (4, 8):
            raise ValueError(f"connectivity must be 4 or 8, got {self.connectivity}")
        if self.robot_radius < 0:
            raise ValueError(f"robot_radius must be non-negative, got {self.robot_radius}")
        if self.cost_weight < 0:
            raise ValueError(f"cost_weight must be non-negative, got {self.cost_weight}")
        if self.cost_weight > 0 and self.algorithm == "theta":
            raise ValueError("cost_weight > 0 needs a grid planner; Theta* is not cost-aware")


_PARAMETER_TYPES: dict[str, type] = {"str": str, "int": int, "float": float, "bool": bool}


def settings_from_parameters(values: dict[str, Any]) -> PlannerSettings:
    """Build settings from ROS parameter values, converting their types leniently.

    On the command line, ``-p cost_weight:=3`` arrives as an *integer*; ROS would
    reject it for a parameter declared as a double. Parameters are therefore
    declared with dynamic typing and converted here: integers are accepted for
    float settings, and a float with no fractional part for int settings.

    Raises:
        ValueError: On an unknown setting or a value of the wrong kind.
    """
    known = {f.name: _PARAMETER_TYPES[str(f.type)] for f in fields(PlannerSettings)}
    converted: dict[str, Any] = {}
    for name, value in values.items():
        if name not in known:
            raise ValueError(f"unknown setting {name!r}")
        converted[name] = _convert(name, value, known[name])
    return PlannerSettings(**converted)


def _convert(name: str, value: Any, wanted: type) -> Any:
    if wanted is float and isinstance(value, int | float) and not isinstance(value, bool):
        return float(value)
    if wanted is int and isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, wanted) and not (wanted is int and isinstance(value, bool)):
        return value
    raise ValueError(f"parameter {name!r} must be a {wanted.__name__}, got {value!r}")


@dataclass
class PlanOutcome:
    """Result of a planning request: the message to publish (if any) and a log line."""

    message: Any | None
    log: str
    result: SearchResult | None = None


@dataclass
class PlannerCore:
    """ROS-independent planning logic: map in, start/goal in, path message out."""

    settings: PlannerSettings = field(default_factory=PlannerSettings)
    grid: OccupancyGrid | None = None
    planning_grid: OccupancyGrid | None = None
    frame_id: str = "map"
    start: tuple[float, float] | None = None

    def set_map(self, msg: Any) -> str:
        """Store a new map (inflated by the robot radius); return a log line."""
        self.grid = grid_from_msg(
            msg,
            occupied_threshold=self.settings.occupied_threshold,
            unknown_is_occupied=self.settings.unknown_is_occupied,
            cost_weight=self.settings.cost_weight,
        )
        self.frame_id = msg.header.frame_id or "map"
        if self.settings.robot_radius > 0:
            self.planning_grid = inflate(self.grid, self.settings.robot_radius)
        else:
            self.planning_grid = self.grid
        rows, cols = self.grid.shape
        return f"map {cols}x{rows} @ {self.grid.resolution} m/cell in frame '{self.frame_id}'"

    def set_start(self, x: float, y: float) -> None:
        """Remember the robot's position (world coordinates)."""
        self.start = (x, y)

    def plan_to(self, x: float, y: float, stamp: Any = None) -> PlanOutcome:
        """Plan from the stored start (``/initialpose``) to world point ``(x, y)``."""
        if self.planning_grid is None:
            return PlanOutcome(None, "no map received yet")
        if self.start is None:
            return PlanOutcome(None, "no start pose received yet (publish /initialpose)")
        return self.plan_between(self.start, (x, y), stamp)

    def plan_between(
        self, start_xy: tuple[float, float], goal_xy: tuple[float, float], stamp: Any = None
    ) -> PlanOutcome:
        """Plan between two world points; used by ``/goal_pose`` and the GetPlan service."""
        if self.planning_grid is None:
            return PlanOutcome(None, "no map received yet")
        try:
            start = world_to_cell(self.planning_grid, *start_xy)
            goal = world_to_cell(self.planning_grid, *goal_xy)
        except ValueError as error:
            return PlanOutcome(None, f"cannot plan: {error}")
        result = plan(
            self.settings.algorithm,
            self.planning_grid,
            start,
            goal,
            connectivity=Connectivity(self.settings.connectivity),
        )
        if not result.success:
            return PlanOutcome(None, f"planning failed: {result.status.value}", result)
        path: list[Cell] = result.path
        if self.settings.smooth and self.settings.algorithm != "theta":
            path = smooth_path(self.planning_grid, path)
        msg = path_to_msg(self.planning_grid, path, frame_id=self.frame_id, stamp=stamp)
        length = path_cost(path) * self.planning_grid.resolution
        log = (
            f"{self.settings.algorithm}: {len(path)} poses, ~{length:.2f} m, "
            f"{result.nodes_expanded} expanded in {result.runtime_s * 1e3:.1f} ms"
        )
        return PlanOutcome(msg, log, result)


def _make_node_class() -> type:
    """Build the rclpy node class (deferred so importing this module needs no ROS)."""
    from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
    from nav_msgs.msg import OccupancyGrid as OccupancyGridMsg
    from nav_msgs.msg import Path
    from nav_msgs.srv import GetPlan
    from rcl_interfaces.msg import ParameterDescriptor
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

    class PlannerNode(Node):
        """Wires ROS topics and parameters to a :class:`PlannerCore`."""

        def __init__(self, **node_options: Any) -> None:
            super().__init__("gridplan_planner", **node_options)
            defaults = PlannerSettings()
            lenient = ParameterDescriptor(dynamic_typing=True)  # see settings_from_parameters
            params = {
                f.name: self.declare_parameter(f.name, getattr(defaults, f.name), lenient).value
                for f in fields(PlannerSettings)
            }
            self.core = PlannerCore(settings_from_parameters(params))
            map_topic = self.declare_parameter("map_topic", "map").value
            service_name = self.declare_parameter("service_name", "gridplan/get_plan").value
            map_qos = QoSProfile(
                depth=1,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
                reliability=ReliabilityPolicy.RELIABLE,
            )
            self.create_subscription(OccupancyGridMsg, map_topic, self._on_map, map_qos)
            self.create_subscription(PoseWithCovarianceStamped, "initialpose", self._on_start, 10)
            self.create_subscription(PoseStamped, "goal_pose", self._on_goal, 10)
            self.plan_pub = self.create_publisher(Path, "plan", 10)
            self.create_service(GetPlan, service_name, self._on_get_plan)
            self.get_logger().info(
                f"gridplan planner ready on map '{map_topic}', service '{service_name}': "
                f"{self.core.settings}"
            )

        def _on_map(self, msg: Any) -> None:
            self.get_logger().info(self.core.set_map(msg))

        def _on_start(self, msg: Any) -> None:
            position = msg.pose.pose.position
            self.core.set_start(position.x, position.y)

        def _on_goal(self, msg: Any) -> None:
            position = msg.pose.position
            stamp = self.get_clock().now().to_msg()
            outcome = self.core.plan_to(position.x, position.y, stamp=stamp)
            if outcome.message is None:
                self.get_logger().warning(outcome.log)
                return
            self.plan_pub.publish(outcome.message)
            self.get_logger().info(outcome.log)

        def _on_get_plan(self, request: Any, response: Any) -> Any:
            """GetPlan service: an empty ``plan.poses`` means no path was found."""
            start, goal = request.start.pose.position, request.goal.pose.position
            stamp = self.get_clock().now().to_msg()
            outcome = self.core.plan_between((start.x, start.y), (goal.x, goal.y), stamp=stamp)
            if outcome.message is None:
                self.get_logger().warning(f"GetPlan: {outcome.log}")
                response.plan.header.frame_id = self.core.frame_id
                response.plan.header.stamp = stamp
                return response
            response.plan = outcome.message
            self.get_logger().info(f"GetPlan: {outcome.log}")
            return response

    return PlannerNode


def main(args: list[str] | None = None) -> None:
    """Entry point for ``gridplan-ros-planner``."""
    import rclpy

    rclpy.init(args=args)
    node = _make_node_class()()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
