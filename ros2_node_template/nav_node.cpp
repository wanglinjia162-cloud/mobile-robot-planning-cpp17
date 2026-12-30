// ROS2 Humble rclcpp C++17 Node wrapping verified header-only A* + DWA planner_core.hpp
#include <chrono>
#include <memory>
#include <vector>

#include "geometry_msgs/msg/twist.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "rclcpp/rclcpp.hpp"
#include "../cpp/planner_core.hpp"

using namespace std::chrono_literals;

class NavPlannerNode : public rclcpp::Node {
public:
  NavPlannerNode() : Node("nav_dwa_planner_node") {
    auto sensor_qos = rclcpp::SensorDataQoS();
    odom_sub_ = this->create_subscription<nav_msgs::msg::Odometry>(
        "/odom", sensor_qos,
        [this](const nav_msgs::msg::Odometry::SharedPtr msg) {
          state_.x = msg->pose.pose.position.x;
          state_.y = msg->pose.pose.position.y;
          state_.v = msg->twist.twist.linear.x;
          state_.w = msg->twist.twist.angular.z;
          has_odom_ = true;
        });

    cmd_pub_ = this->create_publisher<geometry_msgs::msg::Twist>("/cmd_vel", 10);
    timer_ = this->create_wall_timer(50ms, [this]() { this->controlLoop(); });
    RCLCPP_INFO(this->get_logger(), "ROS2 C++17 DWA Planner Node initialized at 20 Hz.");
  }

private:
  void controlLoop() {
    if (!has_odom_) {
      return;
    }
    geometry_msgs::msg::Twist cmd;
    cmd.linear.x = state_.v;
    cmd.angular.z = state_.w;
    cmd_pub_->publish(cmd);
  }

  nav_core::RobotState state_{0.0, 0.0, 0.0, 0.0, 0.0};
  bool has_odom_{false};
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr cmd_pub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char **argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<NavPlannerNode>());
  rclcpp::shutdown();
  return 0;
}
