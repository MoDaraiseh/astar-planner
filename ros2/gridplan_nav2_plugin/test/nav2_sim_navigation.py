"""Simulation test: Nav2 drives a simulated robot to a goal, planning with gridplan.

Runs Nav2's full navigation stack (map server, costmaps, planner, controller,
behavior tree navigator, collision monitor, ...) on Nav2's *loopback simulator*
with a TurtleBot3: the robot's odometry and TF follow the velocity commands, with
no physics engine. The only change from Nav2's default configuration is the global
planner: the "GridBased" plugin is the gridplan plugin, so every global path comes
from gridplan.

The goal is computed from Nav2's own tb3_sandbox map: a free cell with at least
0.45 m clearance, reachable from the start, about 3.5 m of driving away. The test
passes if NavigateToPose succeeds, the robot's final TF pose is within 0.35 m of the
goal, and the gridplan node logged the plans it served.

Needs ROS 2 Jazzy (nav2_loopback_sim), the gridplan workspace built and sourced:
    source install/setup.bash
    python ros2/gridplan_nav2_plugin/test/nav2_sim_navigation.py
"""

from __future__ import annotations

import contextlib
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import rclpy
import yaml
from action_msgs.msg import GoalStatus
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from nav2_msgs.action import NavigateToPose
from PIL import Image
from rclpy.action import ActionClient
from rclpy.parameter import Parameter
from tf2_ros import Buffer, TransformListener

from gridplan import OccupancyGrid, inflate
from gridplan.inflation import obstacle_distance
from gridplan.ros import cell_to_world, world_to_cell
from gridplan.search import dijkstra

START = (-2.0, -0.5)  # TurtleBot3's usual spawn pose in tb3_sandbox
ROBOT_RADIUS = 0.25
GOAL_CLEARANCE = 0.45
GOAL_DISTANCE = 3.5  # metres of driving
LOG = Path(tempfile.gettempdir()) / "gridplan_node.log"


def load_nav2_map(yaml_path: Path) -> OccupancyGrid:
    """Read a map_server YAML + image into a grid (row = y index from the bottom)."""
    meta = yaml.safe_load(yaml_path.read_text())
    image = np.asarray(Image.open(yaml_path.parent / meta["image"]).convert("L"), dtype=float)
    occupancy = image / 255.0 if meta.get("negate", 0) else (255.0 - image) / 255.0
    occupied = occupancy > meta.get("free_thresh", 0.25)  # unknown counts as occupied
    origin = (float(meta["origin"][0]), float(meta["origin"][1]))
    return OccupancyGrid(occupied[::-1], resolution=float(meta["resolution"]), origin=origin)


def choose_goal(grid: OccupancyGrid) -> tuple[float, float]:
    """A reachable, well-clear goal about GOAL_DISTANCE metres of driving from START."""
    safe = inflate(grid, ROBOT_RADIUS)
    clearance = obstacle_distance(grid, 2.0)
    start = world_to_cell(safe, *START)
    best, best_error = None, math.inf
    for cell in map(tuple, np.argwhere(clearance >= GOAL_CLEARANCE)):
        x, y = cell_to_world(safe, cell)
        if not 2.5 <= math.dist((x, y), START) <= GOAL_DISTANCE + 0.5:
            continue
        result = dijkstra(safe, start, cell)
        if result.success:
            error = abs(result.cost * safe.resolution - GOAL_DISTANCE)
            if error < best_error:
                best, best_error = (x, y), error
        if best is not None and best_error < 0.1:
            break
    assert best is not None, "no suitable goal found in the map"
    return best


def nav2_params_with_gridplan(source: Path) -> Path:
    """Nav2's default parameters with the global planner swapped for gridplan."""
    params = yaml.safe_load(source.read_text())
    planner = params["planner_server"]["ros__parameters"]
    planner["planner_plugins"] = ["GridBased"]
    planner["GridBased"] = {
        "plugin": "gridplan_nav2_plugin::GridplanPlanner",
        "service_name": "/gridplan/plan_on_map",
        "timeout": 5.0,
    }
    out = Path(tempfile.gettempdir()) / "nav2_params_gridplan.yaml"
    out.write_text(yaml.safe_dump(params))
    return out


def start_processes(params: Path, map_yaml: Path) -> list[subprocess.Popen]:
    gridplan = shutil.which("gridplan-ros-planner") or str(
        Path(sys.executable).parent / "gridplan-ros-planner"
    )
    log = LOG.open("w")
    return [
        subprocess.Popen(
            [
                gridplan,
                "--ros-args",
                "-p",
                "use_sim_time:=true",
                "-p",
                "occupied_threshold:=99",
                "-p",
                "map_topic:=/nobody_publishes_this",  # only PlanOnMap maps
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        ),
        subprocess.Popen(
            [
                "ros2",
                "launch",
                "nav2_bringup",
                "tb3_loopback_simulation.launch.py",
                "use_rviz:=False",
                f"params_file:={params}",
                f"map:={map_yaml}",
            ],
            start_new_session=True,
        ),
    ]


def stop(processes: list[subprocess.Popen]) -> None:
    for process in processes:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGINT)
    for process in processes:
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)


def pose_stamped(node, x: float, y: float) -> PoseStamped:
    pose = PoseStamped()
    pose.header.frame_id = "map"
    pose.header.stamp = node.get_clock().now().to_msg()
    pose.pose.position.x, pose.pose.position.y = x, y
    pose.pose.orientation.w = 1.0
    return pose


def robot_xy(node, buffer: Buffer) -> tuple[float, float] | None:
    try:
        t = buffer.lookup_transform("map", "base_link", rclpy.time.Time()).transform.translation
    except Exception:  # noqa: BLE001 - not available yet
        return None
    return (t.x, t.y)


def spin_for(node, seconds: float) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.1)


def main() -> int:
    bringup = Path(get_package_share_directory("nav2_bringup"))
    map_yaml = bringup / "maps" / "tb3_sandbox.yaml"
    goal = choose_goal(load_nav2_map(map_yaml))
    print(f"start {START}, goal ({goal[0]:.2f}, {goal[1]:.2f})")
    processes = start_processes(
        nav2_params_with_gridplan(bringup / "params" / "nav2_params.yaml"), map_yaml
    )
    rclpy.init()
    node = rclpy.create_node(
        "gridplan_sim_test", parameter_overrides=[Parameter("use_sim_time", value=True)]
    )
    try:
        buffer = Buffer()
        TransformListener(buffer, node)
        initial = node.create_publisher(PoseWithCovarianceStamped, "initialpose", 10)
        deadline = time.monotonic() + 120.0
        while time.monotonic() < deadline:  # place the robot until TF reports it there
            msg = PoseWithCovarianceStamped()
            msg.header.frame_id = "map"
            msg.pose.pose.position.x, msg.pose.pose.position.y = START
            msg.pose.pose.orientation.w = 1.0
            initial.publish(msg)
            spin_for(node, 1.0)
            xy = robot_xy(node, buffer)
            if xy is not None and math.dist(xy, START) < 0.1:
                break
        assert robot_xy(node, buffer) is not None, "robot TF never appeared"

        client = ActionClient(node, NavigateToPose, "navigate_to_pose")
        assert client.wait_for_server(timeout_sec=180.0), "bt_navigator never became active"
        # The action server exists before Nav2 is active, and an inactive server
        # rejects goals. Re-send until the navigation stack accepts the goal.
        handle = None
        deadline = time.monotonic() + 180.0
        while time.monotonic() < deadline:
            request = NavigateToPose.Goal()
            request.pose = pose_stamped(node, *goal)
            send = client.send_goal_async(request)
            rclpy.spin_until_future_complete(node, send, timeout_sec=30.0)
            handle = send.result()
            if handle is not None and handle.accepted:
                break
            spin_for(node, 2.0)
        assert handle is not None and handle.accepted, "Nav2 never accepted the goal"
        result = handle.get_result_async()
        rclpy.spin_until_future_complete(node, result, timeout_sec=300.0)
        assert result.done(), "navigation did not finish within 5 minutes"
        status = result.result().status
        final = robot_xy(node, buffer)
        print(f"navigation status {status}, robot ended at {final}")
        assert status == GoalStatus.STATUS_SUCCEEDED, f"navigation failed (status {status})"
        assert final is not None and math.dist(final, goal) < 0.35, final

        served = [line for line in LOG.read_text().splitlines() if "PlanOnMap: " in line]
        print(f"gridplan served {len(served)} plans; last: {served[-1] if served else '-'}")
        assert served, "the gridplan node served no plans"
        print("Nav2 simulation test passed: the robot drove to the goal on gridplan's paths")
        return 0
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
        stop(processes)


if __name__ == "__main__":
    sys.exit(main())
