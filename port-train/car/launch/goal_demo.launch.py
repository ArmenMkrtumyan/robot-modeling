"""Start the retained lightweight goal yard, controllers and trajectory view."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    package = get_package_share_directory('car')
    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('rviz', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('map_version', default_value='1', choices=['1'],
                              description='Lightweight goal map matching the retained run.'),
        DeclareLaunchArgument('output_dir',
                              default_value=os.path.expanduser('~/.ros/car_goal_runs')),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(package, 'launch', 'gazebo.launch.py')),
            launch_arguments={
                'gui': LaunchConfiguration('gui'), 'paused': 'false',
                'world': os.path.join(package, 'worlds', 'goal', 'container_terminal_goal.world'),
                'x': '0.0', 'y': '0.0', 'z': '0.30',
            }.items()),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(
                package, 'launch', 'goal_control.launch.py')),
            launch_arguments={
                'rviz': LaunchConfiguration('rviz'), 'goal_x': '20.0', 'goal_y': '20.0',
                'output_dir': LaunchConfiguration('output_dir'),
            }.items()),
    ])
