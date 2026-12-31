"""The full demo: Gazebo, perception and the autonomous warehouse mission.

  ros2 launch warehouse_robot mission.launch.py                     # Gazebo + RViz + mission
  ros2 launch warehouse_robot mission.launch.py gui:=false          # without the Gazebo window
  ros2 launch warehouse_robot mission.launch.py run:=false          # everything except the mission
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import yaml

LAYOUT = 'warehouse.yaml'       # cell, shelves, slots, pick list and start pose


def setup(context):
    share = get_package_share_directory('warehouse_robot')
    # Read our switches first: the included gazebo.launch.py sets its own 'rviz' argument to false,
    # and launch arguments are shared, so reading LaunchConfiguration('rviz') later would see 'false'.
    start_rviz = LaunchConfiguration('rviz').perform(context) == 'true'
    start_mission = LaunchConfiguration('run').perform(context) == 'true'
    with open(os.path.join(share, 'config', LAYOUT)) as handle:
        layout = yaml.safe_load(handle)
    x, y, heading = layout['start']
    sim_time = {'use_sim_time': True}
    actions = [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(share, 'launch', 'gazebo.launch.py')),
            launch_arguments={'gui': LaunchConfiguration('gui'), 'rviz': 'false',
                              'world': os.path.join(share, 'worlds', 'warehouse.sdf'),
                              'x': str(x), 'y': str(y), 'yaw': str(heading * 3.141592653589793 / 180.0),
                              'packages': ' '.join(layout['packages'])}.items()),
        # The wrist camera places what it sees on the plane through the packages' visible faces.
        Node(package='warehouse_robot', executable='package_detector', output='screen',
             parameters=[sim_time, {'plane_height': layout['shelf_height'] + 0.022}]),
        Node(package='warehouse_robot', executable='camera_view', output='screen', parameters=[sim_time]),
        # the warehouse map in RViz and the map -> odom transform
        Node(package='warehouse_robot', executable='map_markers', output='screen',
             parameters=[sim_time, {'layout': LAYOUT}]),
    ]
    if start_mission:
        actions.append(Node(package='warehouse_robot', executable='warehouse_mission', output='screen',
                            parameters=[sim_time]))
    if start_rviz:
        actions.append(Node(package='rviz2', executable='rviz2', name='rviz2', output='screen',
                            arguments=['-d', os.path.join(share, 'rviz', 'mission.rviz')], parameters=[sim_time]))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='true', choices=['true', 'false'],
                              description='Show the Gazebo window'),
        DeclareLaunchArgument('rviz', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('run', default_value='true', choices=['true', 'false'],
                              description='Start the mission automatically'),
        OpaqueFunction(function=setup),
    ])
