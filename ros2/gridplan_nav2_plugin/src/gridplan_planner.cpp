// Copyright (c) 2026 Mohammad Daraiseh. MIT License.

#include "gridplan_nav2_plugin/gridplan_planner.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>

#include "nav2_costmap_2d/cost_values.hpp"
#include "nav2_util/node_utils.hpp"
#include "pluginlib/class_list_macros.hpp"

// Jazzy has specific planner exceptions; Humble only the base PlannerException.
#if __has_include("nav2_core/planner_exceptions.hpp")
#include "nav2_core/planner_exceptions.hpp"
#define GRIDPLAN_NAV2_SPECIFIC_EXCEPTIONS 1
#else
#include "nav2_core/exceptions.hpp"
#endif

namespace gridplan_nav2_plugin
{

namespace
{

[[noreturn]] void throwNoPath(const std::string & why)
{
#ifdef GRIDPLAN_NAV2_SPECIFIC_EXCEPTIONS
  throw nav2_core::NoValidPathCouldBeFound(why);
#else
  throw nav2_core::PlannerException(why);
#endif
}

[[noreturn]] void throwTimedOut(const std::string & why)
{
#ifdef GRIDPLAN_NAV2_SPECIFIC_EXCEPTIONS
  throw nav2_core::PlannerTimedOut(why);
#else
  throw nav2_core::PlannerException(why);
#endif
}

[[noreturn]] void throwCancelled(const std::string & why)
{
#ifdef GRIDPLAN_NAV2_CANCEL_CHECKER
  throw nav2_core::PlannerCancelled(why);
#else
  throw nav2_core::PlannerException(why);
#endif
}

// Same translation as nav2_costmap_2d's Costmap2DPublisher.
std::array<int8_t, 256> makeCostTranslation()
{
  std::array<int8_t, 256> table{};
  table[nav2_costmap_2d::FREE_SPACE] = 0;
  for (int cost = 1; cost < 253; ++cost) {
    table[cost] = static_cast<int8_t>(1 + (97 * (cost - 1)) / 251);
  }
  table[nav2_costmap_2d::INSCRIBED_INFLATED_OBSTACLE] = 99;
  table[nav2_costmap_2d::LETHAL_OBSTACLE] = 100;
  table[nav2_costmap_2d::NO_INFORMATION] = -1;
  return table;
}

}  // namespace

nav_msgs::msg::OccupancyGrid GridplanPlanner::toOccupancyGrid(
  nav2_costmap_2d::Costmap2D & costmap, const std::string & frame_id)
{
  static const std::array<int8_t, 256> translation = makeCostTranslation();
  // Copy under the costmap's lock: the costmap updates on another thread.
  std::unique_lock<nav2_costmap_2d::Costmap2D::mutex_t> lock(*(costmap.getMutex()));
  nav_msgs::msg::OccupancyGrid grid;
  grid.header.frame_id = frame_id;
  grid.info.resolution = static_cast<float>(costmap.getResolution());
  grid.info.width = costmap.getSizeInCellsX();
  grid.info.height = costmap.getSizeInCellsY();
  grid.info.origin.position.x = costmap.getOriginX();
  grid.info.origin.position.y = costmap.getOriginY();
  grid.info.origin.orientation.w = 1.0;
  const unsigned char * data = costmap.getCharMap();  // row-major, index x + y * width
  const std::size_t size = static_cast<std::size_t>(grid.info.width) * grid.info.height;
  grid.data.resize(size);
  for (std::size_t i = 0; i < size; ++i) {
    grid.data[i] = translation[data[i]];
  }
  return grid;
}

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
  costmap_ros_ = costmap_ros;
  global_frame_ = costmap_ros->getGlobalFrameID();

  nav2_util::declare_parameter_if_not_declared(
    node, name + ".service_name", rclcpp::ParameterValue(std::string("gridplan/plan_on_map")));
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
  client_ = client_node_->create_client<gridplan_msgs::srv::PlanOnMap>(service_name_);
  executor_ = std::make_shared<rclcpp::executors::SingleThreadedExecutor>();
  executor_->add_node(client_node_);

  RCLCPP_INFO(
    logger_, "Configured %s: sending the costmap to '%s' (timeout %.1f s), frame '%s'",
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
  costmap_ros_.reset();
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

#ifdef GRIDPLAN_NAV2_CANCEL_CHECKER
nav_msgs::msg::Path GridplanPlanner::createPlan(
  const geometry_msgs::msg::PoseStamped & start,
  const geometry_msgs::msg::PoseStamped & goal,
  std::function<bool()> cancel_checker)
{
  return plan(start, goal, cancel_checker);
}
#else
nav_msgs::msg::Path GridplanPlanner::createPlan(
  const geometry_msgs::msg::PoseStamped & start,
  const geometry_msgs::msg::PoseStamped & goal)
{
  return plan(start, goal, nullptr);
}
#endif

nav_msgs::msg::Path GridplanPlanner::plan(
  const geometry_msgs::msg::PoseStamped & start,
  const geometry_msgs::msg::PoseStamped & goal,
  const std::function<bool()> & cancel_checker)
{
  using std::chrono::duration;
  using std::chrono::steady_clock;
  const auto timeout = duration<double>(timeout_s_);

  if (!client_->wait_for_service(std::chrono::duration_cast<std::chrono::nanoseconds>(timeout))) {
    throwTimedOut(
      "gridplan service '" + service_name_ + "' is not available; is the gridplan node "
      "running with gridplan_msgs sourced?");
  }

  auto request = std::make_shared<gridplan_msgs::srv::PlanOnMap::Request>();
  request->map = toOccupancyGrid(*costmap_ros_->getCostmap(), global_frame_);
  request->map.header.stamp = clock_->now();
  request->start = start;
  request->goal = goal;
  auto future = client_->async_send_request(request);

  // Wait in short slices so a cancelled navigation goal is noticed promptly.
  const auto deadline = steady_clock::now() + timeout;
  while (executor_->spin_until_future_complete(future, std::chrono::milliseconds(50)) !=
    rclcpp::FutureReturnCode::SUCCESS)
  {
    if (cancel_checker && cancel_checker()) {
      client_->remove_pending_request(future);
      throwCancelled("gridplan planning was cancelled");
    }
    if (steady_clock::now() > deadline) {
      client_->remove_pending_request(future);
      throwTimedOut("gridplan did not answer within the timeout");
    }
  }

  auto response = future.get();
  if (response->plan.poses.empty()) {
    throwNoPath("gridplan found no path: " + response->message);
  }
  nav_msgs::msg::Path path = response->plan;
  path.header.frame_id = global_frame_;
  path.header.stamp = clock_->now();
  return path;
}

}  // namespace gridplan_nav2_plugin

PLUGINLIB_EXPORT_CLASS(gridplan_nav2_plugin::GridplanPlanner, nav2_core::GlobalPlanner)
