// Copyright (c) 2026 Mohammad Daraiseh. MIT License.
//
// Nav2 global planner that delegates to the gridplan Python node.
//
// Nav2 loads global planners as C++ pluginlib plugins, so gridplan (Python) cannot be
// loaded directly. This plugin is a thin bridge: createPlan() forwards start and goal
// to the gridplan node's nav_msgs/srv/GetPlan service and returns its path. The
// gridplan node plans on Nav2's own costmap (/global_costmap/costmap), so Nav2's
// inflation is reused.

#ifndef GRIDPLAN_NAV2_PLUGIN__GRIDPLAN_PLANNER_HPP_
#define GRIDPLAN_NAV2_PLUGIN__GRIDPLAN_PLANNER_HPP_

#include <functional>
#include <memory>
#include <string>

#include "geometry_msgs/msg/pose_stamped.hpp"
#include "nav2_core/global_planner.hpp"
#include "nav2_costmap_2d/costmap_2d_ros.hpp"
#include "nav_msgs/msg/path.hpp"
#include "nav_msgs/srv/get_plan.hpp"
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

  // Throws nav2_core::PlannerTimedOut if the service is missing or too slow,
  // nav2_core::PlannerCancelled if the goal is cancelled while waiting, and
  // nav2_core::NoValidPathCouldBeFound if gridplan returns an empty path.
  nav_msgs::msg::Path createPlan(
    const geometry_msgs::msg::PoseStamped & start,
    const geometry_msgs::msg::PoseStamped & goal,
    std::function<bool()> cancel_checker) override;

private:
  std::string name_;
  std::string service_name_;
  std::string global_frame_;
  double timeout_s_{5.0};
  rclcpp::Logger logger_{rclcpp::get_logger("GridplanPlanner")};
  rclcpp::Clock::SharedPtr clock_;

  // The planner server's executor is busy running createPlan(), so the service
  // response is received on a dedicated node with its own executor.
  rclcpp::Node::SharedPtr client_node_;
  rclcpp::executors::SingleThreadedExecutor::SharedPtr executor_;
  rclcpp::Client<nav_msgs::srv::GetPlan>::SharedPtr client_;
};

}  // namespace gridplan_nav2_plugin

#endif  // GRIDPLAN_NAV2_PLUGIN__GRIDPLAN_PLANNER_HPP_
