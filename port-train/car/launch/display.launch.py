"""Preview the car in RViz, or attach RViz to an existing Gazebo simulation."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, OpaqueFunction
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import xacro


def start_display(context):
    mode = LaunchConfiguration('mode').perform(context)
    if mode not in ('preview', 'attach'):
        raise ValueError('mode must be preview or attach.')
    package_path = get_package_share_directory('car')
    config = LaunchConfiguration('rvizconfig').perform(context)
    if not os.path.isfile(config):
        raise ValueError(f'RViz configuration not found: {config}')
    actions = []
    if mode == 'preview':
        description = xacro.process_file(
            os.path.join(package_path, 'urdf', 'car.urdf.xacro'),
            mappings={'controllers_file': os.path.join(package_path, 'config', 'control.yaml')},
        ).toxml()
        actions.extend([
            Node(
                package='robot_state_publisher', executable='robot_state_publisher',
                name='car_preview_state_publisher', output='screen',
                parameters=[{'robot_description': description, 'use_sim_time': False}],
            ),
            Node(
                package='joint_state_publisher', executable='joint_state_publisher',
                name='car_preview_joint_states', output='screen',
                parameters=[{'use_sim_time': False, 'rate': 30}],
            ),
        ])
    actions.append(Node(
        package='rviz2', executable='rviz2', name='car_rviz', output='screen',
        parameters=[{'use_sim_time': mode == 'attach'}],
        arguments=['-d', config, '-f', LaunchConfiguration('fixed_frame')],
        on_exit=[EmitEvent(event=Shutdown(reason='RViz closed.'))],
    ))
    return actions


def generate_launch_description():
    package_path = get_package_share_directory('car')
    return LaunchDescription([
        DeclareLaunchArgument('mode', default_value='preview', choices=['preview', 'attach'],
                              description='Preview alone, or attach to a running simulation.'),
        DeclareLaunchArgument('rvizconfig', default_value=os.path.join(
            package_path, 'rviz', 'car.rviz')),
        DeclareLaunchArgument('fixed_frame', default_value='dummy_link',
                              description='Reference frame; use base_link with older imports.'),
        OpaqueFunction(function=start_display),
    ])
