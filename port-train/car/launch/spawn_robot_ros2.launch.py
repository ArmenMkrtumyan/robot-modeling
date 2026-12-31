"""Spawn the car and activate its controllers after successful entity creation."""

import math
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, LogInfo, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.logging import get_logger
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
import xacro


def on_controllers_started(event, context):
    if context.is_shutdown:
        return []
    if event.returncode != 0:
        message = f'Car controller startup failed (exit {event.returncode}); see spawner output.'
        get_logger('car_controllers').error(message)
        return [EmitEvent(event=Shutdown(reason=message))]
    return [LogInfo(msg='Car joint-state broadcaster, wheel and steering controllers are active.')]


def on_robot_spawned(event, context):
    if context.is_shutdown:
        return []
    if event.returncode != 0:
        message = f'Car entity creation failed (exit {event.returncode}); controllers not started.'
        get_logger('car_controllers').error(message)
        return [EmitEvent(event=Shutdown(reason=message))]
    timeout = float(LaunchConfiguration('controller_start_timeout').perform(context))
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('controller_start_timeout must be a positive, finite number of seconds.')
    config = os.path.join(get_package_share_directory('car'), 'config', 'control.yaml')
    spawner = Node(
        package='controller_manager', executable='spawner', output='screen',
        arguments=[
            'joint_state_broadcaster', 'velocity_controller', 'position_controller',
            '--controller-manager', '/controller_manager',
            '--param-file', config,
            '--controller-manager-timeout', '60.0',
            # Switching needs simulation updates, so allow time to inspect and press Play.
            '--switch-timeout', str(timeout),
            '--service-call-timeout', str(timeout + 10.0),
            '--activate-as-group', '--switch-asap',
        ],
    )
    return [
        RegisterEventHandler(OnProcessExit(
            target_action=spawner, on_exit=on_controllers_started)),
        LogInfo(msg=f'Starting car controllers. If Gazebo is paused, press Play within '
                    f'{timeout:g} seconds to finish activation.'),
        spawner,
    ]


def generate_launch_description():
    package_path = get_package_share_directory('car')
    xacro_file = os.path.join(package_path, 'urdf', 'car.urdf.xacro')
    robot_description = xacro.process_file(xacro_file, mappings={
        'controllers_file': os.path.join(package_path, 'config', 'control.yaml'),
    }).toxml()
    spawn_robot = Node(
        package='ros_gz_sim', executable='create', output='screen',
        parameters=[{
            'world': 'empty', 'topic': '/robot_description',
            'name': 'car', 'allow_renaming': False,
            **{axis: ParameterValue(LaunchConfiguration(axis), value_type=float)
               for axis in ['x', 'y', 'z']},
        }],
    )

    return LaunchDescription([
        DeclareLaunchArgument('x', default_value='0.0'),
        DeclareLaunchArgument('y', default_value='0.0'),
        DeclareLaunchArgument('z', default_value='0.30'),
        DeclareLaunchArgument('controller_start_timeout', default_value='300.0',
                              description='Seconds allowed for activation; press Play if paused.'),
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            output='screen',
            parameters=[{'robot_description': robot_description, 'use_sim_time': True}],
        ),
        Node(
            package='ros_gz_bridge', executable='parameter_bridge',
            name='car_gazebo_bridge', output='screen',
            arguments=[
                '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
                '/car/pose_tf@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V',
                '/car/odometry@nav_msgs/msg/Odometry[gz.msgs.Odometry',
            ],
            remappings=[('/car/pose_tf', '/tf'), ('/car/odometry', '/odom')],
        ),
        # This bridge loads YAML only when no command-line topic bridges exist.
        Node(
            package='ros_gz_bridge', executable='parameter_bridge',
            name='car_sensor_bridge', output='screen',
            parameters=[{'config_file': os.path.join(
                package_path, 'config', 'sensors_bridge.yaml')}],
        ),
        Node(
            package='ros_gz_bridge', executable='parameter_bridge',
            name='car_camera_bridge', output='screen',
            parameters=[{'config_file': os.path.join(
                package_path, 'config', 'cameras_bridge.yaml')}],
        ),
        RegisterEventHandler(OnProcessExit(
            target_action=spawn_robot, on_exit=on_robot_spawned)),
        spawn_robot,
    ])
