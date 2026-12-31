"""Open RViz on a simulation that is already running (robot, map, detections, camera view).

  ros2 launch warehouse_robot rviz.launch.py
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory('warehouse_robot')
    return LaunchDescription([
        Node(package='warehouse_robot', executable='camera_view', output='screen',
             parameters=[{'use_sim_time': True}]),
        Node(package='rviz2', executable='rviz2', name='rviz2', output='screen',
             arguments=['-d', os.path.join(share, 'rviz', 'mission.rviz')], parameters=[{'use_sim_time': True}]),
    ])
