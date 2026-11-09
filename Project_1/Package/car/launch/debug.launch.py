"""Run the existing Gazebo/controller launch and attach RViz in the tutorial frame."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    package_path = get_package_share_directory('car')
    gazebo_arguments = ['gui', 'paused', 'world', 'x', 'y', 'z', 'controller_start_timeout']
    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='true', choices=['true', 'false'],
                              description='Show the Gazebo GUI alongside RViz.'),
        DeclareLaunchArgument('paused', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('world', default_value=os.path.join(
            package_path, 'worlds', 'compact', 'container_terminal.world')),
        DeclareLaunchArgument('x', default_value='0.0'),
        DeclareLaunchArgument('y', default_value='0.0'),
        DeclareLaunchArgument('z', default_value='0.30'),
        DeclareLaunchArgument('controller_start_timeout', default_value='300.0',
                              description='Seconds allowed for activation; press Play if paused.'),
        DeclareLaunchArgument('rvizconfig', default_value=os.path.join(
            package_path, 'rviz', 'car_sim.rviz')),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(
                package_path, 'launch', 'gazebo.launch.py')),
            launch_arguments={
                name: LaunchConfiguration(name) for name in gazebo_arguments
            }.items(),
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(
                package_path, 'launch', 'display.launch.py')),
            launch_arguments={
                'mode': 'attach', 'fixed_frame': 'dummy_link',
                'rvizconfig': LaunchConfiguration('rvizconfig'),
            }.items(),
        ),
    ])
