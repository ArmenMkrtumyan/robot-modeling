"""Start Gazebo with the warehouse robot, its controllers, sensor bridges and base driver.

  ros2 launch warehouse_robot gazebo.launch.py                 # with the Gazebo window
  ros2 launch warehouse_robot gazebo.launch.py gui:=false      # headless
  ros2 launch warehouse_robot gazebo.launch.py rviz:=true      # plus RViz
Drive with /cmd_vel (Twist), move the arm with /arm_controller, the claws with
/gripper_controller/commands.
"""

import os
import re
import shutil
import subprocess

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (AppendEnvironmentVariable, DeclareLaunchArgument, EmitEvent,
                            ExecuteProcess, LogInfo, OpaqueFunction, RegisterEventHandler)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit, OnProcessStart, OnShutdown
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import xacro

CONTROLLERS = ['joint_state_broadcaster', 'arm_controller', 'gripper_controller', 'wheel_controller']


def launch_setup(context):
    share = get_package_share_directory('warehouse_robot')
    value = lambda name: LaunchConfiguration(name).perform(context)  # noqa: E731
    controllers_file = os.path.join(share, 'config', 'controllers.yaml')
    description = xacro.process_file(
        os.path.join(share, 'urdf', 'warehouse_robot.urdf.xacro'),
        mappings={'sim': 'true',
                  'controllers_file': controllers_file, 'packages': value('packages')}).toxml()
    world = value('world')
    if not os.path.isfile(world):
        raise ValueError(f'world not found: {world}')
    with open(world, encoding='utf-8') as handle:
        world_name = re.search(r'<world\s+name="([^"]+)"', handle.read()).group(1)
    # gui:=false runs the server only. Sensors still render through the desktop's display:
    # (EGL headless rendering is not available on every graphics driver, e.g. in virtual machines.)
    gz_args = f'-r -v 2 {world}' if value('gui') == 'true' else f'-r -s -v 2 {world}'
    # Gazebo is started directly, not through ros_gz_sim's gz_sim.launch.py, which wraps it in
    # /bin/sh: ros2 launch's stop sequence (SIGINT, then SIGTERM, then SIGKILL) then reached only the
    # shell, and a Gazebo that hung on Ctrl-C kept running in the background and disturbed the next
    # run. Same command and plugin path as that file; closing Gazebo still stops everything.
    plugin_path = os.pathsep.join(p for p in (os.environ.get('GZ_SIM_SYSTEM_PLUGIN_PATH', ''),
                                              os.environ.get('LD_LIBRARY_PATH', '')) if p)
    gazebo = ExecuteProcess(
        cmd=['ruby', shutil.which('gz'), 'sim', *gz_args.split(), '--force-version', '8'],
        name='gazebo', output='screen', additional_env={'GZ_SIM_SYSTEM_PLUGIN_PATH': plugin_path},
        on_exit=[EmitEvent(event=Shutdown(reason='Gazebo was closed'))])
    gazebo_pid = {}

    def stop_leftovers(_event, _context):
        # With its window, Gazebo runs as a launcher plus server and GUI child processes; if one of
        # them hangs on Ctrl-C, force-stop this launch's Gazebo processes after an 8 s grace period.
        pid = gazebo_pid.get('pid')
        if pid:
            subprocess.Popen(['bash', '-c', f'sleep 8; pkill -KILL -P {pid}; kill -KILL {pid}'],
                             start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    spawn = Node(
        package='ros_gz_sim', executable='create', output='screen',
        arguments=['-world', world_name, '-topic', 'robot_description', '-name', 'warehouse_robot',
                   '-x', value('x'), '-y', value('y'), '-z', '0.003', '-Y', value('yaw')])
    spawner = Node(
        package='controller_manager', executable='spawner', output='screen',
        # generous timeouts: on a loaded machine (screen recording, a second simulation) the controller
        # manager can take longer than the default 10 s to answer, and the controllers then never start
        arguments=[*CONTROLLERS, '--param-file', controllers_file, '--controller-manager-timeout', '120',
                   '--service-call-timeout', '60', '--switch-timeout', '60', '--activate-as-group'])

    def after_spawn(event, _context):
        if event.returncode != 0:
            return [EmitEvent(event=Shutdown(reason='spawning the robot in Gazebo failed'))]
        return [LogInfo(msg='Robot spawned; starting controllers.'), spawner]

    return [
        gazebo,
        RegisterEventHandler(OnProcessStart(target_action=gazebo,
                                            on_start=lambda event, _context: gazebo_pid.update(pid=event.pid))),
        RegisterEventHandler(OnShutdown(on_shutdown=stop_leftovers)),
        Node(package='robot_state_publisher', executable='robot_state_publisher', output='screen',
             parameters=[{'robot_description': description, 'use_sim_time': True}]),
        Node(package='ros_gz_bridge', executable='parameter_bridge', name='gz_bridge', output='screen',
             parameters=[{'config_file': os.path.join(share, 'config', 'gz_bridge.yaml'),
                          'use_sim_time': True}]),
        spawn,
        RegisterEventHandler(OnProcessExit(target_action=spawn, on_exit=after_spawn)),
        Node(package='warehouse_robot', executable='mecanum_drive', output='screen',
             parameters=[{'use_sim_time': True}]),
        Node(package='warehouse_robot', executable='ultrasonic_range', output='screen',
             parameters=[{'use_sim_time': True}]),
        Node(package='rviz2', executable='rviz2', name='rviz2', output='screen',
             arguments=['-d', os.path.join(share, 'rviz', 'sim.rviz')],
             parameters=[{'use_sim_time': True}],
             condition=IfCondition(LaunchConfiguration('rviz'))),
    ]


def generate_launch_description():
    share = get_package_share_directory('warehouse_robot')
    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('rviz', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('world', default_value=os.path.join(share, 'worlds', 'warehouse.sdf'),
                              description='Gazebo world file (default: the warehouse cell)'),
        # Default start (config/warehouse.yaml): in front of shelf A, facing the boxes.
        DeclareLaunchArgument('x', default_value='1.00'),
        DeclareLaunchArgument('y', default_value='1.20'),
        DeclareLaunchArgument('yaw', default_value='3.14159'),
        DeclareLaunchArgument('packages', default_value='red blue',
                              description="Packages the gripper can hold ('' for worlds without them)"),
        # Lets Gazebo resolve package://warehouse_robot/... mesh paths.
        AppendEnvironmentVariable('GZ_SIM_RESOURCE_PATH', os.path.dirname(share)),
        OpaqueFunction(function=launch_setup),
    ])
