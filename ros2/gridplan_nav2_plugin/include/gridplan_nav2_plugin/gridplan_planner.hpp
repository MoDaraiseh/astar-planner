// Copyright (c) 2026 Mohammad Daraiseh. MIT License.
//
// Nav2 global planner that delegates to the gridplan Python node.
//
// Nav2 loads global planners as C++ pluginlib plugins, so gridplan (Python) cannot be
// loaded directly. This plugin is a thin bridge: createPlan() copies Nav2's current
// global costmap into a gridplan_msgs/srv/PlanOnMap request together with the start
// and goal, and returns the path the gridplan node sends back. Because the costmap
// travels with every request, gridplan never plans on a stale copy of the map.
//
// Builds against Nav2 Humble and Jazzy (and later): GRIDPLAN_NAV2_CANCEL_CHECKER is
// defined by CMakeLists.txt for distributions whose createPlan() takes a cancel checker.

#ifndef GRIDPLAN_NAV2_PLUGIN__GRIDPLAN_PLANNER_HPP_
#define GRIDPLAN_NAV2_PLUGIN__GRIDPLAN_PLANNER_HPP_

#include <functional>
#include <memory>
#include <string>

#include "geometry_msgs/msg/pose_stamped.hpp"
#include "gridplan_msgs/srv/plan_on_map.hpp"
#include "nav2_core/global_planner.hpp"
#include "nav2_costmap_2d/costmap_2d_ros.hpp"
#include "nav_msgs/msg/occupancy_grid.hpp"
#include "nav_msgs/msg/path.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_lifecycle/lifecycle_node.hpp"

namespace gridplan_nav2_plugin
{

class GridplanPlanner : public nav2_core::GlobalPlanner
{
public:
  GridplanPlanner() = default;
  ~GridplanPlanner() override = default;

  void configure(
    const rclcpp_lifecycle::LifecycleNode::WeakPtr & parent, std::string name,
    std::shared_ptr<tf2_ros::Buffer> tf,
    std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros) override;
  void cleanup() override;
  void activate() override;
  void deactivate() override;

#ifdef GRIDPLAN_NAV2_CANCEL_CHECKER
  nav_msgs::msg::Path createPlan(
    const geometry_msgs::msg::PoseStamped & start,
    const geometry_msgs::msg::PoseStamped & goal,
    std::function<bool()> cancel_checker) override;
#else
  nav_msgs::msg::Path createPlan(
    const geometry_msgs::msg::PoseStamped & start,
    const geometry_msgs::msg::PoseStamped & goal) override;
#endif

  // Nav2's costmap as a nav_msgs/OccupancyGrid, translated exactly like Nav2's own
  // costmap publisher: free 0, inscribed 99, lethal 100, unknown -1, others 1..98.
  static nav_msgs::msg::OccupancyGrid toOccupancyGrid(
    nav2_costmap_2d::Costmap2D & costmap, const std::string & frame_id);

private:
  // Sends the request and waits for the answer. Throws Nav2 planner exceptions
  // (or nav2_core::PlannerException on distributions without the specific ones).
  nav_msgs::msg::Path plan(
    const geometry_msgs::msg::PoseStamped & start,
    const geometry_msgs::msg::PoseStamped & goal,
    const std::function<bool()> & cancel_checker);

  std::string name_;
  std::string service_name_;
  std::string global_frame_;
  double timeout_s_{5.0};
  rclcpp::Logger logger_{rclcpp::get_logger("GridplanPlanner")};
  rclcpp::Clock::SharedPtr clock_;
  std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros_;

  // The planner server's executor is busy running createPlan(), so the service
  // response is received on a dedicated node with its own executor.
  rclcpp::Node::SharedPtr client_node_;
  rclcpp::executors::SingleThreadedExecutor::SharedPtr executor_;
  rclcpp::Client<gridplan_msgs::srv::PlanOnMap>::SharedPtr client_;
};

}  // namespace gridplan_nav2_plugin

#endif  // GRIDPLAN_NAV2_PLUGIN__GRIDPLAN_PLANNER_HPP_
