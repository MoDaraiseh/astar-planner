"""Tests for the ROS 2 adapter.

With ROS 2 sourced (the CI ``ros2`` job), these use the real message classes and
also run the node end-to-end. Without ROS, minimal stand-ins with the same field
layout are installed instead, and the end-to-end test is skipped.
"""

from __future__ import annotations

import importlib.util
import math
import sys
import types
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pytest

from gridplan.grid import OccupancyGrid
from gridplan.ros import (
    cell_to_world,
    grid_from_msg,
    path_to_msg,
    path_to_poses,
    world_to_cell,
    yaw_to_quaternion,
)
from gridplan.ros_node import PlannerCore, PlannerSettings, settings_from_parameters

HAVE_ROS = importlib.util.find_spec("rclpy") is not None


# --- message classes: real if available, otherwise stand-ins ----------------------


def _fake_modules() -> dict[str, types.ModuleType]:
    @dataclass
    class Header:
        frame_id: str = ""
        stamp: Any = None

    @dataclass
    class Point:
        x: float = 0.0
        y: float = 0.0
        z: float = 0.0

    @dataclass
    class Quaternion:
        x: float = 0.0
        y: float = 0.0
        z: float = 0.0
        w: float = 1.0

    @dataclass
    class Pose:
        position: Point = field(default_factory=Point)
        orientation: Quaternion = field(default_factory=Quaternion)

    @dataclass
    class PoseStamped:
        header: Header = field(default_factory=Header)
        pose: Pose = field(default_factory=Pose)

    @dataclass
    class PoseWithCovariance:
        pose: Pose = field(default_factory=Pose)

    @dataclass
    class PoseWithCovarianceStamped:
        header: Header = field(default_factory=Header)
        pose: PoseWithCovariance = field(default_factory=PoseWithCovariance)

    @dataclass
    class MapMetaData:
        resolution: float = 0.0
        width: int = 0
        height: int = 0
        origin: Pose = field(default_factory=Pose)

    @dataclass
    class OccupancyGridMsg:
        header: Header = field(default_factory=Header)
        info: MapMetaData = field(default_factory=MapMetaData)
        data: list = field(default_factory=list)

    @dataclass
    class Path:
        header: Header = field(default_factory=Header)
        poses: list = field(default_factory=list)

    def module(name: str, **members: Any) -> types.ModuleType:
        mod = types.ModuleType(name)
        mod.__dict__.update(members)
        return mod

    return {
        "std_msgs": module("std_msgs"),
        "std_msgs.msg": module("std_msgs.msg", Header=Header),
        "geometry_msgs": module("geometry_msgs"),
        "geometry_msgs.msg": module(
            "geometry_msgs.msg",
            Point=Point,
            Quaternion=Quaternion,
            Pose=Pose,
            PoseStamped=PoseStamped,
            PoseWithCovarianceStamped=PoseWithCovarianceStamped,
        ),
        "nav_msgs": module("nav_msgs"),
        "nav_msgs.msg": module(
            "nav_msgs.msg", MapMetaData=MapMetaData, OccupancyGrid=OccupancyGridMsg, Path=Path
        ),
    }


@pytest.fixture
def msgs(monkeypatch):
    """Namespace with OccupancyGrid, Path, PoseStamped, ... message classes."""
    if not HAVE_ROS:
        for name, mod in _fake_modules().items():
            monkeypatch.setitem(sys.modules, name, mod)
    from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
    from nav_msgs.msg import OccupancyGrid as OccupancyGridMsg
    from nav_msgs.msg import Path

    return types.SimpleNamespace(
        OccupancyGrid=OccupancyGridMsg,
        Path=Path,
        PoseStamped=PoseStamped,
        PoseWithCovarianceStamped=PoseWithCovarianceStamped,
    )


def map_msg(msgs, values, resolution=0.5, origin=(0.0, 0.0), frame_id="map"):
    """Build an OccupancyGrid message from ``values[y][x]`` (row 0 = lowest y)."""
    values = np.asarray(values, dtype=np.int8)
    msg = msgs.OccupancyGrid()
    msg.header.frame_id = frame_id
    msg.info.resolution = resolution
    msg.info.height, msg.info.width = values.shape
    msg.info.origin.position.x, msg.info.origin.position.y = origin
    msg.data = [int(v) for v in values.ravel()]  # row-major: index = x + y * width
    return msg


# --- map conversion -------------------------------------------------------------


def test_layout_is_row_y_col_x(msgs):
    values = np.zeros((2, 3), dtype=np.int8)
    values[1, 2] = 100  # y = 1, x = 2
    grid = grid_from_msg(map_msg(msgs, values))
    assert grid.shape == (2, 3)
    assert grid.occupied[1, 2]
    assert grid.occupied.sum() == 1


def test_threshold_and_unknown(msgs):
    msg = map_msg(msgs, [[0, 49, 50, 100, -1]])
    assert grid_from_msg(msg).occupied.tolist() == [[False, False, True, True, True]]
    assert grid_from_msg(msg, unknown_is_occupied=False).occupied.tolist() == [
        [False, False, True, True, False]
    ]
    assert grid_from_msg(msg, occupied_threshold=101).occupied.tolist() == [
        [False, False, False, False, True]
    ]


def test_resolution_and_origin_kept(msgs):
    grid = grid_from_msg(map_msg(msgs, [[0, 0]], resolution=0.05, origin=(-1.5, 2.0)))
    assert grid.resolution == pytest.approx(0.05)
    assert grid.origin == pytest.approx((-1.5, 2.0))


def test_bad_maps_rejected(msgs):
    msg = map_msg(msgs, [[0, 0], [0, 0]])
    msg.data = msg.data[:3]
    with pytest.raises(ValueError, match="expected"):
        grid_from_msg(msg)
    rotated = map_msg(msgs, [[0]])
    rotated.info.origin.orientation.z = math.sin(math.pi / 8)
    rotated.info.origin.orientation.w = math.cos(math.pi / 8)
    with pytest.raises(ValueError, match="rotated"):
        grid_from_msg(rotated)


# --- coordinates ----------------------------------------------------------------

GRID = OccupancyGrid(np.zeros((4, 6), dtype=bool), resolution=0.5, origin=(-1.0, 2.0))


def test_world_cell_round_trip():
    for cell in [(0, 0), (3, 5), (2, 1)]:
        assert world_to_cell(GRID, *cell_to_world(GRID, cell)) == cell
    assert cell_to_world(GRID, (0, 0)) == pytest.approx((-0.75, 2.25))  # centre of the cell


def test_world_to_cell_uses_cell_corners():
    assert world_to_cell(GRID, -1.0, 2.0) == (0, 0)  # exactly the map corner
    assert world_to_cell(GRID, -0.51, 2.49) == (0, 0)
    assert world_to_cell(GRID, -0.5, 2.5) == (1, 1)
    with pytest.raises(ValueError, match="outside"):
        world_to_cell(GRID, -1.01, 2.0)
    with pytest.raises(ValueError, match="outside"):
        world_to_cell(GRID, 0.0, 4.0)  # y = 4.0 is one past the top edge


def test_poses_face_the_next_waypoint():
    poses = path_to_poses(GRID, [(0, 0), (0, 1), (1, 1)])
    assert [p[2] for p in poses] == pytest.approx([0.0, math.pi / 2, math.pi / 2])
    assert path_to_poses(GRID, [(2, 2)])[0][2] == 0.0


def test_yaw_to_quaternion():
    assert yaw_to_quaternion(0.0) == pytest.approx((0, 0, 0, 1))
    assert yaw_to_quaternion(math.pi) == pytest.approx((0, 0, 1, 0), abs=1e-12)


def test_path_to_msg(msgs):
    stamp = object() if not HAVE_ROS else None
    msg = path_to_msg(GRID, [(0, 0), (0, 1)], frame_id="odom", stamp=stamp)
    assert isinstance(msg, msgs.Path)
    assert msg.header.frame_id == "odom"
    assert len(msg.poses) == 2
    first = msg.poses[0]
    assert first.header.frame_id == "odom"
    assert (first.pose.position.x, first.pose.position.y) == pytest.approx((-0.75, 2.25))
    assert first.pose.orientation.w == pytest.approx(1.0)  # facing +x towards (0, 1)


# --- the planner core (everything the node does, minus rclpy) ----------------------

DOOR_MAP = [  # values[y][x]; a wall at y = 2 with a 2-cell door at x = 4..5
    [0] * 10,
    [0] * 10,
    [100, 100, 100, 100, 0, 0, 100, 100, 100, 100],
    [0] * 10,
    [0] * 10,
]


def test_core_requires_map_and_start(msgs):
    core = PlannerCore()
    assert "no map" in core.plan_to(1.0, 1.0).log
    core.set_map(map_msg(msgs, DOOR_MAP, resolution=0.1))
    assert "no start" in core.plan_to(0.95, 0.45).log
    core.set_start(-5.0, -5.0)
    assert "outside" in core.plan_to(0.95, 0.45).log


@pytest.mark.parametrize("smooth", [True, False])
def test_core_plans_through_door(msgs, smooth):
    core = PlannerCore(PlannerSettings(smooth=smooth))
    log = core.set_map(map_msg(msgs, DOOR_MAP, resolution=0.1, frame_id="world"))
    assert "10x5" in log and "'world'" in log
    core.set_start(0.05, 0.05)  # cell (0, 0)
    outcome = core.plan_to(0.95, 0.45)  # cell (4, 9)
    assert outcome.message is not None, outcome.log
    poses = outcome.message.poses
    assert outcome.message.header.frame_id == "world"
    first, last = poses[0].pose.position, poses[-1].pose.position
    assert (first.x, first.y) == pytest.approx((0.05, 0.05))
    assert (last.x, last.y) == pytest.approx((0.95, 0.45))
    # Where the path crosses the wall's centre line (y = 0.25), it must be inside the
    # door (x between 0.4 and 0.6). Checked on segments, so smoothing can't hide it.
    crossings = []
    for a, b in zip(poses, poses[1:], strict=False):
        (xa, ya), (xb, yb) = (
            (a.pose.position.x, a.pose.position.y),
            (b.pose.position.x, b.pose.position.y),
        )
        if min(ya, yb) <= 0.25 <= max(ya, yb) and ya != yb:
            crossings.append(xa + (0.25 - ya) * (xb - xa) / (yb - ya))
    assert crossings
    assert all(0.4 <= x <= 0.6 for x in crossings), crossings
    if smooth:
        assert len(poses) < len(outcome.result.path)


def test_core_robot_radius_seals_the_door(msgs):
    # The door is 0.2 m wide; a robot of radius 0.12 m cannot pass.
    for radius, passes in ((0.0, True), (0.12, False)):
        core = PlannerCore(PlannerSettings(robot_radius=radius))
        core.set_map(map_msg(msgs, DOOR_MAP, resolution=0.1))
        core.set_start(0.45, 0.05)
        outcome = core.plan_to(0.45, 0.45)
        assert (outcome.message is not None) is passes, outcome.log
    assert "planning failed" in outcome.log


def test_core_with_theta_star(msgs):
    core = PlannerCore(PlannerSettings(algorithm="theta"))
    core.set_map(map_msg(msgs, np.zeros((10, 10)), resolution=1.0))
    core.set_start(0.5, 0.5)
    outcome = core.plan_to(9.5, 6.5)
    assert len(outcome.message.poses) == 2  # one straight segment


def test_settings_validation():
    with pytest.raises(ValueError, match="algorithm"):
        PlannerSettings(algorithm="rrt")
    with pytest.raises(ValueError, match="connectivity"):
        PlannerSettings(connectivity=6)
    with pytest.raises(ValueError, match="robot_radius"):
        PlannerSettings(robot_radius=-1)


# --- end to end with real ROS 2 --------------------------------------------------


@pytest.mark.skipif(not HAVE_ROS, reason="needs a sourced ROS 2 installation")
def test_node_end_to_end(msgs):  # pragma: no cover - runs in the ROS CI job
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

    from gridplan.ros_node import _make_node_class

    rclpy.init()
    try:
        from rclpy.parameter import Parameter

        # Integer values for float parameters, as `-p cost_weight:=0` would give.
        planner = _make_node_class()(
            parameter_overrides=[
                Parameter("cost_weight", value=0),
                Parameter("robot_radius", value=0),
            ]
        )
        assert planner.core.settings.cost_weight == 0.0
        helper = rclpy.create_node("gridplan_test_helper")
        map_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        map_pub = helper.create_publisher(msgs.OccupancyGrid, "map", map_qos)
        start_pub = helper.create_publisher(msgs.PoseWithCovarianceStamped, "initialpose", 10)
        goal_pub = helper.create_publisher(msgs.PoseStamped, "goal_pose", 10)
        received = []
        helper.create_subscription(msgs.Path, "plan", received.append, 10)
        executor = SingleThreadedExecutor()
        executor.add_node(planner)
        executor.add_node(helper)

        def spin_until(condition, timeout=10.0):
            deadline = helper.get_clock().now().nanoseconds + timeout * 1e9
            while not condition() and helper.get_clock().now().nanoseconds < deadline:
                executor.spin_once(timeout_sec=0.1)
            return condition()

        map_pub.publish(map_msg(msgs, DOOR_MAP, resolution=0.1))
        assert spin_until(lambda: planner.core.planning_grid is not None)
        start = msgs.PoseWithCovarianceStamped()
        start.pose.pose.position.x, start.pose.pose.position.y = 0.05, 0.05
        start_pub.publish(start)
        assert spin_until(lambda: planner.core.start is not None)
        goal = msgs.PoseStamped()
        goal.pose.position.x, goal.pose.position.y = 0.95, 0.45
        goal_pub.publish(goal)
        assert spin_until(lambda: bool(received)), "no /plan message received"
        path = received[0]
        assert path.header.frame_id == "map"
        last = path.poses[-1].pose.position
        assert (last.x, last.y) == pytest.approx((0.95, 0.45))

        # The GetPlan service (what the Nav2 plugin calls) gives the same answer.
        from nav_msgs.srv import GetPlan

        client = helper.create_client(GetPlan, "gridplan/get_plan")
        assert spin_until(client.service_is_ready)
        request = GetPlan.Request()
        request.start.pose.position.x, request.start.pose.position.y = 0.05, 0.05
        request.goal.pose.position.x, request.goal.pose.position.y = 0.95, 0.45
        future = client.call_async(request)
        assert spin_until(future.done)
        service_path = future.result().plan
        assert len(service_path.poses) == len(path.poses)
        # Unreachable goal (inside the wall): an empty plan, not an exception.
        request.goal.pose.position.x, request.goal.pose.position.y = 0.05, 0.25
        future = client.call_async(request)
        assert spin_until(future.done)
        assert len(future.result().plan.poses) == 0

        # With TF available, /goal_pose plans start at the robot's TF pose, exactly,
        # instead of the earlier /initialpose (0.05, 0.05).
        from geometry_msgs.msg import TransformStamped
        from tf2_ros import StaticTransformBroadcaster

        broadcaster = StaticTransformBroadcaster(helper)
        robot = TransformStamped()
        robot.header.frame_id, robot.child_frame_id = "map", "base_link"
        robot.transform.translation.x, robot.transform.translation.y = 0.12, 0.03
        robot.transform.rotation.w = 1.0
        broadcaster.sendTransform(robot)
        assert spin_until(lambda: planner._robot_position() is not None)
        received.clear()
        goal.pose.position.x, goal.pose.position.y = 0.93, 0.47
        goal.pose.orientation.z, goal.pose.orientation.w = 1.0, 0.0  # facing -x
        goal_pub.publish(goal)
        assert spin_until(lambda: bool(received)), "no /plan after TF start"
        first = received[0].poses[0].pose.position
        last = received[0].poses[-1].pose
        assert (first.x, first.y) == pytest.approx((0.12, 0.03))
        assert (last.position.x, last.position.y) == pytest.approx((0.93, 0.47))
        assert abs(last.orientation.z) == pytest.approx(1.0)  # requested heading kept

        # Runtime parameter changes apply immediately; invalid ones are rejected.
        from rclpy.parameter import Parameter as RosParameter

        ok = planner.set_parameters([RosParameter("robot_radius", value=0.12)])[0]
        assert ok.successful and planner.core.settings.robot_radius == 0.12
        bad = planner.set_parameters([RosParameter("connectivity", value=6)])[0]
        assert not bad.successful and "connectivity" in bad.reason
        assert planner.core.settings.connectivity == 8  # unchanged
    finally:
        rclpy.try_shutdown()


def test_core_plan_between_needs_no_stored_start(msgs):
    core = PlannerCore()
    assert "no map" in core.plan_between((0.05, 0.05), (0.95, 0.45)).log
    core.set_map(map_msg(msgs, DOOR_MAP, resolution=0.1))
    outcome = core.plan_between((0.05, 0.05), (0.95, 0.45))
    assert core.start is None  # the service path never touches /initialpose
    assert outcome.message is not None, outcome.log


def test_core_on_nav2_style_costmap(msgs):
    """Nav2 publishes inscribed cells as 99 and lethal as 100: threshold 99 blocks both."""
    costmap = np.zeros((5, 10), dtype=np.int8)
    costmap[2, :] = 99  # an inscribed band the robot centre must not enter...
    costmap[2, 4:6] = 50  # ...except a door that is merely "close to something"
    core = PlannerCore(PlannerSettings(occupied_threshold=99))
    core.set_map(map_msg(msgs, costmap, resolution=0.1))
    outcome = core.plan_between((0.05, 0.05), (0.95, 0.45))
    assert outcome.message is not None, outcome.log
    core = PlannerCore(PlannerSettings(occupied_threshold=50))  # stricter: door closed
    core.set_map(map_msg(msgs, costmap, resolution=0.1))
    assert core.plan_between((0.05, 0.05), (0.95, 0.45)).message is None


def test_costs_from_map_values(msgs):
    msg = map_msg(msgs, [[0, 25, 98, 99, 100, -1]])
    plain = grid_from_msg(msg, occupied_threshold=99, unknown_is_occupied=False)
    assert not plain.is_cost_aware
    costed = grid_from_msg(msg, occupied_threshold=99, unknown_is_occupied=False, cost_weight=2.0)
    assert costed.is_cost_aware and costed.cost_weight == 2.0
    np.testing.assert_allclose(costed.costs, [[0.0, 0.25, 0.98, 0.99, 1.0, 1.0]])
    assert costed.occupied.tolist() == [[False, False, False, True, True, False]]


def nav2_corridor() -> np.ndarray:
    """A 12x40 Nav2-style costmap: lethal walls (100), an inflation gradient falling
    off from the walls, and free space (0) in the middle."""
    rows, cols = 12, 40
    values = np.zeros((rows, cols), dtype=np.int8)
    values[0, :] = values[-1, :] = 100
    for y in range(1, rows - 1):
        wall_distance = min(y, rows - 1 - y)  # cells to the nearest wall
        values[y, :] = max(0, 98 - 30 * (wall_distance - 1))
    return values


@pytest.mark.parametrize("cost_weight", [0.0, 3.0])
def test_core_cost_weight_keeps_away_from_walls(msgs, cost_weight):
    core = PlannerCore(PlannerSettings(occupied_threshold=99, cost_weight=cost_weight))
    core.set_map(map_msg(msgs, nav2_corridor(), resolution=0.1))
    outcome = core.plan_between((0.05, 0.15), (3.95, 0.15))  # both next to the bottom wall
    assert outcome.message is not None, outcome.log
    ys = [p.pose.position.y for p in outcome.message.poses]
    if cost_weight == 0:
        assert max(ys) == pytest.approx(0.15)  # hugs the wall: shortest is straight
    else:
        assert max(ys) >= 0.45  # moves out to the low-cost middle of the corridor


def test_settings_cost_weight(msgs):
    # Every planner, Theta* included, supports costs.
    core = PlannerCore(PlannerSettings(algorithm="theta", cost_weight=3.0, occupied_threshold=99))
    core.set_map(map_msg(msgs, nav2_corridor(), resolution=0.1))
    outcome = core.plan_between((0.05, 0.15), (3.95, 0.15))
    assert max(p.pose.position.y for p in outcome.message.poses) >= 0.45
    with pytest.raises(ValueError, match="cost_weight"):
        PlannerSettings(cost_weight=-1.0)


def test_parameters_convert_leniently():
    # `-p cost_weight:=3` and `-p robot_radius:=0` arrive as integers.
    settings = settings_from_parameters({"cost_weight": 3, "robot_radius": 0, "connectivity": 4.0})
    assert settings.cost_weight == 3.0 and isinstance(settings.cost_weight, float)
    assert settings.robot_radius == 0.0
    assert settings.connectivity == 4 and isinstance(settings.connectivity, int)
    with pytest.raises(ValueError, match="connectivity"):
        settings_from_parameters({"connectivity": 4.5})
    with pytest.raises(ValueError, match="smooth"):
        settings_from_parameters({"smooth": "yes"})
    with pytest.raises(ValueError, match="cost_weight"):
        settings_from_parameters({"cost_weight": True})
    with pytest.raises(ValueError, match="unknown"):
        settings_from_parameters({"speed": 1.0})


# --- exact endpoints, request maps, start selection ------------------------------------


def test_poses_use_exact_endpoints_and_goal_heading():
    path = [(0, 0), (0, 1), (1, 1)]  # cell centres (-0.75, 2.25) ... (-0.25, 2.75)
    poses = path_to_poses(GRID, path, start=(-0.9, 2.1), goal=(-0.3, 2.9), goal_yaw=1.0)
    assert poses[0][:2] == pytest.approx((-0.9, 2.1))  # exact start first...
    assert poses[1][:2] == pytest.approx(cell_to_world(GRID, (0, 0)))  # ...then its cell centre
    assert poses[-1] == pytest.approx((-0.3, 2.9, 1.0))  # exact goal, requested heading
    assert len(poses) == len(path) + 2
    # The extra hops stay inside the endpoint cells, which the planner checked are free.
    assert world_to_cell(GRID, *poses[0][:2]) == world_to_cell(GRID, *poses[1][:2]) == (0, 0)
    assert world_to_cell(GRID, *poses[-1][:2]) == world_to_cell(GRID, *poses[-2][:2]) == (1, 1)


def test_no_duplicate_pose_when_endpoint_is_the_cell_centre():
    path = [(0, 0), (0, 1)]
    centre = cell_to_world(GRID, (0, 0))
    assert len(path_to_poses(GRID, path, start=centre)) == 2


def test_core_paths_start_and_end_exactly_where_asked(msgs):
    core = PlannerCore()
    core.set_map(map_msg(msgs, DOOR_MAP, resolution=0.1))
    outcome = core.plan_between((0.02, 0.07), (0.97, 0.43), goal_yaw=-1.5)
    poses = outcome.message.poses
    first, last = poses[0].pose, poses[-1].pose
    assert (first.position.x, first.position.y) == pytest.approx((0.02, 0.07))
    assert (last.position.x, last.position.y) == pytest.approx((0.97, 0.43))
    q = last.orientation
    assert 2 * math.atan2(q.z, q.w) == pytest.approx(-1.5)


def test_plan_on_map_uses_the_map_in_the_request(msgs):
    core = PlannerCore(PlannerSettings(occupied_threshold=99))
    assert core.planning_grid is None  # nothing subscribed
    outcome = core.plan_on_map(map_msg(msgs, DOOR_MAP, resolution=0.1), (0.05, 0.05), (0.95, 0.45))
    assert outcome.message is not None, outcome.log
    # A newer map in the next request replaces it: here the door is closed.
    closed = [row[:] for row in DOOR_MAP]
    closed[2] = [100] * 10
    outcome = core.plan_on_map(map_msg(msgs, closed, resolution=0.1), (0.05, 0.05), (0.95, 0.45))
    assert outcome.message is None and "planning failed" in outcome.log


def test_plan_to_prefers_a_given_start_over_initialpose(msgs):
    core = PlannerCore()
    core.set_map(map_msg(msgs, DOOR_MAP, resolution=0.1))
    assert "no start pose" in core.plan_to(0.95, 0.45).log
    core.set_start(0.05, 0.05)  # /initialpose
    via_tf = core.plan_to(0.95, 0.45, start_xy=(0.85, 0.05))  # e.g. the robot's TF pose
    first = via_tf.message.poses[0].pose.position
    assert (first.x, first.y) == pytest.approx((0.85, 0.05))


def test_update_settings_reprocesses_the_stored_map(msgs):
    core = PlannerCore()
    assert "settings updated" in core.update_settings(PlannerSettings(robot_radius=0.0))
    core.set_map(map_msg(msgs, DOOR_MAP, resolution=0.1))
    assert core.plan_between((0.45, 0.05), (0.45, 0.45)).message is not None
    log = core.update_settings(PlannerSettings(robot_radius=0.12))  # wider than the door allows
    assert "map 10x5" in log
    assert core.plan_between((0.45, 0.05), (0.45, 0.45)).message is None
    core.update_settings(PlannerSettings(robot_radius=0.0))
    assert core.plan_between((0.45, 0.05), (0.45, 0.45)).message is not None
