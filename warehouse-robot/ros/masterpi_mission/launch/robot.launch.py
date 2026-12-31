"""The warehouse robot on the real MasterPi: hardware, sensors, perception and (optionally) the mission.

    ros2 launch masterpi_mission robot.launch.py                        # everything but the mission
    ros2 launch masterpi_mission robot.launch.py mission:=true          # plus the room mission
    ros2 launch masterpi_mission robot.launch.py mission:=true stop_after:=pick   # test up to a step

Replaces the simulation's gazebo.launch.py: the masterpi_hw driver stands in for Gazebo's controllers
(wheels, arm, gripper, joint_states), the sonar and wrist_camera nodes for its simulated sensors.
The simulation's own nodes run unchanged: mecanum_drive (cmd_vel -> wheel speeds, wheel odometry) and the
robot model through robot_state_publisher (TF for the camera pose). Board A has no IMU, so heading
comes from the wheels. Real time throughout (no use_sim_time).

The robot model urdf/warehouse_robot.urdf is the warehouse_robot package's xacro expanded with sim:=false (the
container has no xacro). After changing the model, regenerate it on the PC:
    xacro ros/warehouse_robot/urdf/warehouse_robot.urdf.xacro > urdf/warehouse_robot.urdf
(with the warehouse_robot package on the ROS path).

Stop the camera viewer first (~/masterpi/robot_cams.sh stop): it holds the cameras.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def setup(context):
    share = get_package_share_directory("masterpi_mission")
    value = lambda name: LaunchConfiguration(name).perform(context)  # noqa: E731
    with open(os.path.join(share, "urdf", "warehouse_robot.urdf")) as handle:
        description = handle.read()
    actions = [
        Node(package="robot_state_publisher", executable="robot_state_publisher", output="screen",
             parameters=[{"robot_description": description}]),
        Node(package="masterpi_driver", executable="masterpi_hw", name="masterpi_hw", output="screen",
             parameters=[value("driver_config")]),
        # turn_scale: real turn per odometry turn (roller slip);
        # max_wheel_speed: what max_duty 60 % gives (driver table)
        Node(package="warehouse_robot", executable="mecanum_drive", output="screen",
             parameters=[{"use_imu": False, "turn_scale": 1.02, "max_wheel_speed": 9.0}]),
        Node(package="masterpi_mission", executable="sonar", output="screen"),
        Node(package="masterpi_mission", executable="wrist_camera", output="screen"),
        Node(package="masterpi_mission", executable="cube_detector", output="screen"),
        Node(package="masterpi_mission", executable="dashboard", output="screen"),   # 127.0.0.1:8092
    ]
    if value("mission") == "true":
        actions.append(Node(package="masterpi_mission", executable="room_mission", output="screen",
                            parameters=[os.path.join(share, "config", "room_mission.yaml"),
                                        {"stop_after": value("stop_after")}]))
    return actions


def generate_launch_description():
    driver = os.path.join(get_package_share_directory("masterpi_driver"), "config", "masterpi_hw.yaml")
    return LaunchDescription([
        DeclareLaunchArgument("mission", default_value="false", choices=["true", "false"]),
        DeclareLaunchArgument("stop_after", default_value="", description="look | pick | shelf | place"),
        DeclareLaunchArgument("driver_config", default_value=driver),
        OpaqueFunction(function=setup),
    ])
