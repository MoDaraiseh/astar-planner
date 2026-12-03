// Copyright (c) 2026 Mohammad Daraiseh. MIT License.

#include "gridplan_nav2_plugin/gridplan_planner.hpp"

#include <chrono>
#include <memory>
#include <stdexcept>
#include <string>

#include "nav2_core/planner_exceptions.hpp"
#include "nav2_util/node_utils.hpp"
#include "pluginlib/class_list_macros.hpp"

namespace gridplan_nav2_plugin
{

void GridplanPlanner::configure(
  const rclcpp_lifecycle::LifecycleNode::WeakPtr & parent, std::string name,
  std::shared_ptr<tf2_ros::Buffer> /*tf*/,
  std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros)
{
  auto node = parent.lock();
  if (!node) {
    throw std::runtime_error("GridplanPlanner: unable to lock the parent node");
  }
  name_ = name;
  logger_ = node->get_logger();
  clock_ = node->get_clock();
  global_frame_ = costmap_ros->getGlobalFrameID();

  nav2_util::declare_parameter_if_not_declared(
    node, name + ".service_name", rclcpp::ParameterValue(std::string("gridplan/get_plan")));
  nav2_util::declare_parameter_if_not_declared(
    node, name + ".timeout", rclcpp::ParameterValue(5.0));
  node->get_parameter(name + ".service_name", service_name_);
  node->get_parameter(name + ".timeout", timeout_s_);

  // Own node and executor for the service client (see the header). Global
  // arguments are ignored so a remapped node name cannot clash with the server.
  rclcpp::NodeOptions options;
  options.use_global_arguments(false)
  .start_parameter_services(false)
  .start_parameter_event_publisher(false);
  client_node_ = std::make_shared<rclcpp::Node>(
    std::string(node->get_name()) + "_" + name + "_gridplan_client", node->get_namespace(),
    options);
  client_ = client_node_->create_client<nav_msgs::srv::GetPlan>(service_name_);
  executor_ = std::make_shared<rclcpp::executors::SingleThreadedExecutor>();
  executor_->add_node(client_node_);

  RCLCPP_INFO(
    logger_, "Configured %s: forwarding to service '%s' (timeout %.1f s), frame '%s'",
    name_.c_str(), service_name_.c_str(), timeout_s_, global_frame_.c_str());
}

void GridplanPlanner::cleanup()
{
  if (executor_ && client_node_) {
    executor_->remove_node(client_node_);
  }
  client_.reset();
  executor_.reset();
  client_node_.reset();
  RCLCPP_INFO(logger_, "Cleaned up %s", name_.c_str());
}

void GridplanPlanner::activate()
{
  RCLCPP_INFO(logger_, "Activated %s", name_.c_str());
}

void GridplanPlanner::deactivate()
{
  RCLCPP_INFO(logger_, "Deactivated %s", name_.c_str());
}

nav_msgs::msg::Path GridplanPlanner::createPlan(
  const geometry_msgs::msg::PoseStamped & start,
  const geometry_msgs::msg::PoseStamped & goal,
  std::function<bool()> cancel_checker)
{
  using std::chrono::duration;
  using std::chrono::steady_clock;
  const auto timeout = duration<double>(timeout_s_);

  if (!client_->wait_for_service(std::chrono::duration_cast<std::chrono::nanoseconds>(timeout))) {
    throw nav2_core::PlannerTimedOut(
            "gridplan service '" + service_name_ + "' is not available; is the gridplan node "
            "running?");
  }

  auto request = std::make_shared<nav_msgs::srv::GetPlan::Request>();
  request->start = start;
  request->goal = goal;
  request->tolerance = 0.0f;
  auto future = client_->async_send_request(request);

  // Wait in short slices so a cancelled navigation goal is noticed promptly.
  const auto deadline = steady_clock::now() + timeout;
  while (executor_->spin_until_future_complete(future, std::chrono::milliseconds(50)) !=
    rclcpp::FutureReturnCode::SUCCESS)
  {
    if (cancel_checker && cancel_checker()) {
      client_->remove_pending_request(future);
      throw nav2_core::PlannerCancelled("gridplan planning was cancelled");
    }
    if (steady_clock::now() > deadline) {
      client_->remove_pending_request(future);
      throw nav2_core::PlannerTimedOut("gridplan did not answer within the timeout");
    }
  }

  nav_msgs::msg::Path path = future.get()->plan;
  if (path.poses.empty()) {
    throw nav2_core::NoValidPathCouldBeFound("gridplan found no path to the goal");
  }
  path.header.frame_id = global_frame_;
  path.header.stamp = clock_->now();
  return path;
}

}  // namespace gridplan_nav2_plugin

PLUGINLIB_EXPORT_CLASS(gridplan_nav2_plugin::GridplanPlanner, nav2_core::GlobalPlanner)
