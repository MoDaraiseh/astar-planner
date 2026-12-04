"""A ROS 2 global-planner node built on gridplan.

Topics:

* subscribes ``map_topic`` (default ``/map``; ``nav_msgs/OccupancyGrid``,
  transient-local like map_server and the Nav2 costmap publisher)
* subscribes ``/initialpose`` (``geometry_msgs/PoseWithCovarianceStamped``, RViz "2D Pose Estimate")
* subscribes ``/goal_pose`` (``geometry_msgs/PoseStamped``, RViz "2D Goal Pose")
* publishes ``/plan`` (``nav_msgs/Path``)
* serves ``service_name`` (default ``gridplan/get_plan``; ``nav_msgs/srv/GetPlan``),
  planning on the subscribed map
* serves ``plan_on_map_service`` (default ``gridplan/plan_on_map``;
  ``gridplan_msgs/srv/PlanOnMap``) if ``ros2/gridplan_msgs`` is built: plans on the
  map sent with the request. The Nav2 plugin uses this, sending its current costmap.

Planner parameters can be changed while running (``ros2 param set``); the stored
map is re-processed at once, and invalid values are rejected with the reason.

For ``/goal_pose`` the start is the robot's TF pose (``map`` frame to
``robot_base_frame``) when available, otherwise the last ``/initialpose``. Paths
begin and end at the exact requested positions, and end with the goal's heading.

Parameters: ``algorithm`` (astar | dijkstra | greedy | theta), ``connectivity``
(4 | 8), ``robot_radius`` (m), ``strict_clearance`` (bool: keep the radius along
straight segments too, see :func:`gridplan.inflation.inflate`), ``smooth`` (bool),
``occupied_threshold`` (0..100), ``unknown_is_occupied`` (bool), ``cost_weight``
(>= 0; 0 = plain distance, > 0 = also avoid high-cost cells such as Nav2's
inflation gradient), ``map_topic``, ``service_name``, ``plan_on_map_service``,
``robot_base_frame``.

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
from gridplan.ros import Point, grid_from_msg, path_to_msg, quaternion_to_yaw, world_to_cell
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
    strict_clearance: bool = False

    def __post_init__(self) -> None:
        if self.algorithm not in ALGORITHMS:
            raise ValueError(f"algorithm must be one of {ALGORITHMS}, got {self.algorithm!r}")
        if self.connectivity not in (4, 8):
            raise ValueError(f"connectivity must be 4 or 8, got {self.connectivity}")
        if self.robot_radius < 0:
            raise ValueError(f"robot_radius must be non-negative, got {self.robot_radius}")
        if self.cost_weight < 0:
            raise ValueError(f"cost_weight must be non-negative, got {self.cost_weight}")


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
    map_msg: Any = None  # the last map, kept so new settings can be re-applied to it
    planning_grid: OccupancyGrid | None = None
    frame_id: str = "map"
    start: Point | None = None

    def set_map(self, msg: Any) -> str:
        """Store a new map (inflated by the robot radius); return a log line."""
        self.map_msg = msg
        self.grid = grid_from_msg(
            msg,
            occupied_threshold=self.settings.occupied_threshold,
            unknown_is_occupied=self.settings.unknown_is_occupied,
            cost_weight=self.settings.cost_weight,
        )
        self.frame_id = msg.header.frame_id or "map"
        if self.settings.robot_radius > 0:
            self.planning_grid = inflate(
                self.grid,
                self.settings.robot_radius,
                along_segments=self.settings.strict_clearance,
            )
        else:
            self.planning_grid = self.grid
        rows, cols = self.grid.shape
        return f"map {cols}x{rows} @ {self.grid.resolution} m/cell in frame '{self.frame_id}'"

    def update_settings(self, settings: PlannerSettings) -> str:
        """Switch to new settings, re-processing the stored map (threshold, radius, costs)."""
        self.settings = settings
        if self.map_msg is None:
            return f"settings updated: {settings}"
        return f"settings updated, {self.set_map(self.map_msg)}: {settings}"

    def set_start(self, x: float, y: float) -> None:
        """Remember the robot's position (world coordinates)."""
        self.start = (x, y)

    def plan_to(
        self,
        x: float,
        y: float,
        stamp: Any = None,
        *,
        goal_yaw: float | None = None,
        start_xy: Point | None = None,
    ) -> PlanOutcome:
        """Plan to world point ``(x, y)`` from ``start_xy``, or else the stored start."""
        if self.planning_grid is None:
            return PlanOutcome(None, "no map received yet")
        start = start_xy if start_xy is not None else self.start
        if start is None:
            return PlanOutcome(
                None, "no start pose: no TF to the robot and nothing on /initialpose"
            )
        return self.plan_between(start, (x, y), stamp, goal_yaw=goal_yaw)

    def plan_on_map(
        self,
        map_msg: Any,
        start_xy: Point,
        goal_xy: Point,
        stamp: Any = None,
        *,
        goal_yaw: float | None = None,
    ) -> PlanOutcome:
        """Plan on a map that came with the request (the Nav2 plugin sends its costmap)."""
        self.set_map(map_msg)
        return self.plan_between(start_xy, goal_xy, stamp, goal_yaw=goal_yaw)

    def plan_between(
        self,
        start_xy: Point,
        goal_xy: Point,
        stamp: Any = None,
        *,
        goal_yaw: float | None = None,
    ) -> PlanOutcome:
        """Plan between two world points.

        The returned path begins at exactly ``start_xy`` and ends at exactly
        ``goal_xy`` (facing ``goal_yaw`` if given), not at the nearest cell centres.
        """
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
        msg = path_to_msg(
            self.planning_grid,
            path,
            frame_id=self.frame_id,
            stamp=stamp,
            start=start_xy,
            goal=goal_xy,
            goal_yaw=goal_yaw,
        )
        length = path_cost(path) * self.planning_grid.resolution
        log = (
            f"{self.settings.algorithm}: {len(msg.poses)} poses, ~{length:.2f} m, "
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
    from rclpy.time import Time

    class PlannerNode(Node):
        """Wires ROS topics, services and parameters to a :class:`PlannerCore`."""

        def __init__(self, **node_options: Any) -> None:
            super().__init__("gridplan_planner", **node_options)
            defaults = PlannerSettings()
            lenient = ParameterDescriptor(dynamic_typing=True)  # see settings_from_parameters
            params = {
                f.name: self.declare_parameter(f.name, getattr(defaults, f.name), lenient).value
                for f in fields(PlannerSettings)
            }
            self.core = PlannerCore(settings_from_parameters(params))
            self.add_on_set_parameters_callback(self._on_set_parameters)
            map_topic = self.declare_parameter("map_topic", "map").value
            service_name = self.declare_parameter("service_name", "gridplan/get_plan").value
            map_service = self.declare_parameter(
                "plan_on_map_service", "gridplan/plan_on_map"
            ).value
            self.robot_frame = self.declare_parameter("robot_base_frame", "base_link").value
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
            services = [service_name]
            plan_on_map = _optional_plan_on_map_type()
            if plan_on_map is not None:  # needs the gridplan_msgs package (ros2/gridplan_msgs)
                self.create_service(plan_on_map, map_service, self._on_plan_on_map)
                services.append(map_service)
            self.tf_buffer = _optional_tf_buffer(self)
            self.get_logger().info(
                f"gridplan planner ready on map '{map_topic}', services {services}, "
                f"TF start {'on' if self.tf_buffer else 'off (tf2_ros missing)'}: "
                f"{self.core.settings}"
            )

        def _on_set_parameters(self, parameters: list[Any]) -> Any:
            """Apply ``ros2 param set`` changes at once; reject invalid ones with the reason."""
            from rcl_interfaces.msg import SetParametersResult

            names = {f.name for f in fields(PlannerSettings)}
            changed = {p.name: p.value for p in parameters if p.name in names}
            if not changed:
                return SetParametersResult(successful=True)
            values = {name: getattr(self.core.settings, name) for name in names} | changed
            try:
                settings = settings_from_parameters(values)
            except ValueError as error:
                return SetParametersResult(successful=False, reason=str(error))
            self.get_logger().info(self.core.update_settings(settings))
            return SetParametersResult(successful=True)

        def _on_map(self, msg: Any) -> None:
            self.get_logger().info(self.core.set_map(msg))

        def _on_start(self, msg: Any) -> None:
            position = msg.pose.pose.position
            self.core.set_start(position.x, position.y)

        def _robot_position(self) -> Point | None:
            """The robot's position in the map frame from TF, if available."""
            if self.tf_buffer is None:
                return None
            try:
                transform = self.tf_buffer.lookup_transform(
                    self.core.frame_id, self.robot_frame, Time()
                )
            except Exception:  # noqa: BLE001 - any TF failure means "no TF pose"
                return None
            t = transform.transform.translation
            return (t.x, t.y)

        def _on_goal(self, msg: Any) -> None:
            position = msg.pose.position
            outcome = self.core.plan_to(
                position.x,
                position.y,
                stamp=self.get_clock().now().to_msg(),
                goal_yaw=quaternion_to_yaw(msg.pose.orientation),
                start_xy=self._robot_position(),  # TF first, then /initialpose
            )
            if outcome.message is None:
                self.get_logger().warning(outcome.log)
                return
            self.plan_pub.publish(outcome.message)
            self.get_logger().info(outcome.log)

        def _on_get_plan(self, request: Any, response: Any) -> Any:
            """GetPlan service, on the subscribed map. Empty ``plan.poses`` = no path."""
            start, goal = request.start.pose.position, request.goal.pose.position
            stamp = self.get_clock().now().to_msg()
            outcome = self.core.plan_between(
                (start.x, start.y),
                (goal.x, goal.y),
                stamp,
                goal_yaw=quaternion_to_yaw(request.goal.pose.orientation),
            )
            return self._respond(response, outcome, stamp, "GetPlan")

        def _on_plan_on_map(self, request: Any, response: Any) -> Any:
            """PlanOnMap service: plans on the map sent with the request."""
            start, goal = request.start.pose.position, request.goal.pose.position
            stamp = self.get_clock().now().to_msg()
            outcome = self.core.plan_on_map(
                request.map,
                (start.x, start.y),
                (goal.x, goal.y),
                stamp,
                goal_yaw=quaternion_to_yaw(request.goal.pose.orientation),
            )
            response.message = outcome.log
            return self._respond(response, outcome, stamp, "PlanOnMap")

        def _respond(self, response: Any, outcome: PlanOutcome, stamp: Any, name: str) -> Any:
            if outcome.message is None:
                self.get_logger().warning(f"{name}: {outcome.log}")
                response.plan.header.frame_id = self.core.frame_id
                response.plan.header.stamp = stamp
                return response
            response.plan = outcome.message
            self.get_logger().info(f"{name}: {outcome.log}")
            return response

    return PlannerNode


def _optional_plan_on_map_type() -> Any:
    """The PlanOnMap service type, or None if gridplan_msgs is not built/sourced."""
    try:
        from gridplan_msgs.srv import PlanOnMap
    except ImportError:
        return None
    return PlanOnMap


def _optional_tf_buffer(node: Any) -> Any:
    """A TF buffer with a listener, or None if tf2_ros is not installed."""
    try:
        from tf2_ros import Buffer, TransformListener
    except ImportError:
        return None
    buffer = Buffer()
    node.tf_listener = TransformListener(buffer, node)
    return buffer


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
