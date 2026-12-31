"""Start Gazebo Harmonic and spawn the car exported from SolidWorks."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def start_gazebo(context):
    world = LaunchConfiguration('world').perform(context)
    if not os.path.isfile(world):
        raise ValueError(f'Gazebo world not found: {world}')
    gui = LaunchConfiguration('gui').perform(context).lower() == 'true'
    paused = LaunchConfiguration('paused').perform(context).lower() == 'true'
    gz_args = '-v 3 '
    if not gui:
        gz_args += '-s '
    if not paused:
        gz_args += '-r '
    gz_args += '"' + world + '"'
    return [IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('ros_gz_sim'), 'launch', 'gz_sim.launch.py')),
        launch_arguments={
            'gz_args': gz_args,
            'on_exit_shutdown': 'true',
        }.items(),
    )]


def generate_launch_description():
    package_path = get_package_share_directory('car')
    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('paused', default_value='true', choices=['true', 'false'],
                              description='Inspect the CAD model before enabling physics.'),
        DeclareLaunchArgument('world', default_value=os.path.join(
            package_path, 'worlds', 'compact', 'container_terminal.world'),
            description='SDF world file containing a world named empty.'),
        DeclareLaunchArgument('x', default_value='0.0'),
        DeclareLaunchArgument('y', default_value='0.0'),
        DeclareLaunchArgument('z', default_value='0.30'),
        DeclareLaunchArgument('controller_start_timeout', default_value='300.0',
                              description='Seconds allowed for activation; press Play if paused.'),
        OpaqueFunction(function=start_gazebo),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(
                package_path, 'launch', 'spawn_robot_ros2.launch.py')),
            launch_arguments={name: LaunchConfiguration(name) for name in
                              ['x', 'y', 'z', 'controller_start_timeout']}.items(),
        ),
    ])
