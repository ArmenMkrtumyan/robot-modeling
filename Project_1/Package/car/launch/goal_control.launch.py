"""Attach proportional goal control and a trajectory view to an existing simulation."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent
from launch.conditions import IfCondition
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    package = get_package_share_directory('car')
    defaults = {'goal_x': '20.0', 'goal_y': '20.0', 'kp_distance': '1.0',
                'kp_heading': '0.75', 'max_wheel_speed': '3.0', 'min_turn_radius': '3.0',
                'tolerance': '0.25', 'odom_timeout': '5.0', 'imu_timeout': '5.0',
                'max_duration': '600.0',
                'startup_timeout': '300.0',
                'output_dir': os.path.expanduser('~/.ros/car_goal_runs')}
    arguments = []
    for name in defaults:
        arguments.extend(['--' + name.replace('_', '-'), LaunchConfiguration(name)])
    return LaunchDescription([
        *[DeclareLaunchArgument(name, default_value=value) for name, value in defaults.items()],
        DeclareLaunchArgument('rviz', default_value='true', choices=['true', 'false']),
        Node(package='car', executable='go_to_goal', name='car_goal_control',
             arguments=arguments, output='screen'),
        Node(package='rviz2', executable='rviz2', name='car_goal_rviz',
             parameters=[{'use_sim_time': True}],
             arguments=['-d', os.path.join(package, 'rviz', 'goal_control.rviz'), '-f', 'odom'],
             condition=IfCondition(LaunchConfiguration('rviz')),
             on_exit=[EmitEvent(event=Shutdown(reason='Goal RViz closed.'))]),
    ])
