cmake_minimum_required(VERSION 3.8)
project(gridplan_nav2_plugin)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic -Werror)
endif()

set(dependencies
  geometry_msgs
  gridplan_msgs
  nav2_core
  nav2_costmap_2d
  nav2_util
  nav_msgs
  pluginlib
  rclcpp
  rclcpp_lifecycle
)

find_package(ament_cmake REQUIRED)
foreach(dep IN LISTS dependencies)
  find_package(${dep} REQUIRED)
endforeach()

add_library(${PROJECT_NAME} SHARED src/gridplan_planner.cpp)
target_include_directories(${PROJECT_NAME} PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include/${PROJECT_NAME}>
)
ament_target_dependencies(${PROJECT_NAME} ${dependencies})

# Humble and Iron: GlobalPlanner::createPlan() has no cancel_checker argument.
if(NOT "$ENV{ROS_DISTRO}" STREQUAL "humble" AND NOT "$ENV{ROS_DISTRO}" STREQUAL "iron")
  target_compile_definitions(${PROJECT_NAME} PUBLIC GRIDPLAN_NAV2_CANCEL_CHECKER)
endif()
message(STATUS "gridplan_nav2_plugin: building for ROS_DISTRO=$ENV{ROS_DISTRO}")

pluginlib_export_plugin_description_file(nav2_core gridplan_planner_plugin.xml)

install(TARGETS ${PROJECT_NAME}
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)
install(DIRECTORY include/ DESTINATION include/${PROJECT_NAME})
install(FILES gridplan_planner_plugin.xml DESTINATION share/${PROJECT_NAME})
install(DIRECTORY test/ DESTINATION share/${PROJECT_NAME}/test)

ament_export_include_directories(include/${PROJECT_NAME})
ament_export_libraries(${PROJECT_NAME})
ament_export_dependencies(${dependencies})
ament_package()
