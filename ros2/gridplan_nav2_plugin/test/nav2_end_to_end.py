"""End-to-end test: Nav2's planner_server plans through the gridplan plugin.

Starts, as separate processes:

* the gridplan node, with its map subscription pointed at a topic nobody
  publishes: the only map it gets is the costmap the plugin sends with each
  PlanOnMap request (occupied_threshold 99 = Nav2's "inscribed" cost),
* a static map -> base_link transform,
* Nav2's planner_server with only the gridplan plugin (see nav2_params.yaml),
* a lifecycle manager that configures and activates the planner_server.

Then publishes a 3 m x 2 m map with a wall and a 0.6 m door, and sends
ComputePathToPose actions:

1. through the door: must succeed, pass through the door, and start and end at
   exactly the requested poses;
2. into the wall: must fail;
3. after a new map closes the door: must fail too, which proves gridplan plans on
   Nav2's *current* costmap rather than a stale copy.

Run inside a sourced ROS 2 Jazzy environment with the plugin built:
    source install/setup.bash
    python ros2/gridplan_nav2_plugin/test/nav2_end_to_end.py
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import rclpy
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import ComputePathToPose
from nav_msgs.msg import OccupancyGrid
from rclpy.action import ActionClient
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

HERE = Path(__file__).resolve().parent
RESOLUTION = 0.05
WIDTH, HEIGHT = 60, 40  # cells: 3.0 m x 2.0 m
WALL_ROW = 20  # wall at y = 1.0 m ...
DOOR = range(24, 36)  # ... with a door from x = 1.2 m to 1.8 m


def make_map(door_open: bool = True) -> OccupancyGrid:
    msg = OccupancyGrid()
    msg.header.frame_id = "map"
    msg.info.resolution = RESOLUTION
    msg.info.width, msg.info.height = WIDTH, HEIGHT
    msg.info.origin.orientation.w = 1.0
    data = [0] * (WIDTH * HEIGHT)
    for x in range(WIDTH):
        if x not in DOOR or not door_open:
            data[x + WALL_ROW * WIDTH] = 100  # row-major, y up
    msg.data = data
    return msg


def pose(x: float, y: float) -> PoseStamped:
    p = PoseStamped()
    p.header.frame_id = "map"
    p.pose.position.x, p.pose.position.y = x, y
    p.pose.orientation.w = 1.0
    return p


def start_processes() -> list[subprocess.Popen]:
    gridplan = shutil.which("gridplan-ros-planner") or str(
        Path(sys.executable).parent / "gridplan-ros-planner"
    )
    params = str(HERE / "nav2_params.yaml")
    commands = [
        [
            gridplan,
            "--ros-args",
            "-p",
            "map_topic:=/nobody_publishes_this",
            "-p",
            "occupied_threshold:=99",
        ],
        [
            "ros2",
            "run",
            "tf2_ros",
            "static_transform_publisher",
            "--frame-id",
            "map",
            "--child-frame-id",
            "base_link",
        ],
        ["ros2", "run", "nav2_planner", "planner_server", "--ros-args", "--params-file", params],
        [
            "ros2",
            "run",
            "nav2_lifecycle_manager",
            "lifecycle_manager",
            "--ros-args",
            "--params-file",
            params,
        ],
    ]
    return [subprocess.Popen(cmd, env=os.environ.copy()) for cmd in commands]


def error_code(result) -> object:
    """The result's error code; Humble's ComputePathToPose result may not have one."""
    return getattr(result, "error_code", "n/a (Humble)")


def plan(node, client: ActionClient, start: PoseStamped, goal: PoseStamped):
    request = ComputePathToPose.Goal()
    request.start, request.goal = start, goal
    request.use_start = True
    request.planner_id = "GridPlan"
    send = client.send_goal_async(request)
    rclpy.spin_until_future_complete(node, send, timeout_sec=20.0)
    handle = send.result()
    assert handle is not None and handle.accepted, "goal was not accepted"
    result_future = handle.get_result_async()
    rclpy.spin_until_future_complete(node, result_future, timeout_sec=20.0)
    assert result_future.done(), "no result from planner_server"
    return result_future.result().result


def main() -> int:
    processes = start_processes()
    rclpy.init()
    node = rclpy.create_node("gridplan_nav2_e2e")
    try:
        map_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        map_pub = node.create_publisher(OccupancyGrid, "map", map_qos)
        map_pub.publish(make_map())

        client = ActionClient(node, ComputePathToPose, "compute_path_to_pose")
        assert client.wait_for_server(timeout_sec=60.0), "planner_server never became active"

        start, goal = pose(0.5, 0.3), pose(2.5, 1.7)
        result = None
        deadline = time.monotonic() + 60.0
        while time.monotonic() < deadline:  # the costmap reaches gridplan within a second or two
            result = plan(node, client, start, goal)
            if result.path.poses:
                break
            time.sleep(1.0)
        assert result is not None and result.path.poses, f"no path: {error_code(result)}"

        poses = [(p.pose.position.x, p.pose.position.y) for p in result.path.poses]
        print(f"path with {len(poses)} poses: {poses[0]} -> {poses[-1]}")
        assert result.path.header.frame_id == "map"
        # Exact endpoints, not the nearest cell centres (which are 0.025 m away).
        assert abs(poses[0][0] - 0.5) < 1e-6 and abs(poses[0][1] - 0.3) < 1e-6, poses[0]
        assert abs(poses[-1][0] - 2.5) < 1e-6 and abs(poses[-1][1] - 1.7) < 1e-6, poses[-1]
        wall_y = (WALL_ROW + 0.5) * RESOLUTION
        crossings = [
            xa + (wall_y - ya) * (xb - xa) / (yb - ya)
            for (xa, ya), (xb, yb) in zip(poses, poses[1:], strict=False)
            if min(ya, yb) <= wall_y <= max(ya, yb) and ya != yb
        ]
        door_lo, door_hi = DOOR.start * RESOLUTION, DOOR.stop * RESOLUTION
        assert crossings and all(door_lo <= x <= door_hi for x in crossings), crossings
        print(f"crosses the wall at x = {crossings} (door {door_lo:.2f}..{door_hi:.2f} m)")

        blocked = plan(node, client, start, pose(0.5, wall_y))  # goal inside the wall
        assert not blocked.path.poses, "expected no path to a goal inside the wall"
        assert error_code(blocked) != 0
        print(f"goal in wall rejected ({error_code(blocked)})")

        # Close the door. Once Nav2's costmap has the new map, planning must fail.
        map_pub.publish(make_map(door_open=False))
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            result = plan(node, client, start, goal)
            if not result.path.poses:
                break
            time.sleep(0.5)
        assert not result.path.poses, "still planning through a closed door: stale map"
        print("door closed in the live costmap -> no path: gridplan used the current costmap")
        print("Nav2 end-to-end test passed")
        return 0
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
        for process in processes:
            process.terminate()
        for process in processes:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()


if __name__ == "__main__":
    sys.exit(main())
