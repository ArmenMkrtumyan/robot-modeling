"""Show the robot in RViz at a named pose (no Gazebo).

  ros2 launch warehouse_robot display.launch.py pose:=fk_pick
  ros2 param set /pose_publisher pose fk_turned      # move while running
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent
from launch.conditions import IfCondition
from launch.events import Shutdown
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    share = get_package_share_directory('warehouse_robot')
    description = ParameterValue(
        Command(['xacro ', os.path.join(share, 'urdf', 'warehouse_robot.urdf.xacro')]), value_type=str)
    return LaunchDescription([
        DeclareLaunchArgument('pose', default_value='home',
                              description='Named pose from config/poses.yaml'),
        DeclareLaunchArgument('rviz', default_value='true', choices=['true', 'false']),
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[{'robot_description': description}], output='screen'),
        Node(package='warehouse_robot', executable='pose_publisher', name='pose_publisher',
             parameters=[{'pose': LaunchConfiguration('pose')}], output='screen'),
        Node(package='rviz2', executable='rviz2', name='rviz2', output='screen',
             arguments=['-d', os.path.join(share, 'rviz', 'display.rviz')],
             condition=IfCondition(LaunchConfiguration('rviz')),
             on_exit=[EmitEvent(event=Shutdown(reason='RViz closed'))]),
    ])
