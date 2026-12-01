#!/usr/bin/env python3
"""Measure the tool point in Gazebo at the FK-validation poses (report: FK validation).

Moves the simulated arm to home, fk_reach, fk_pick and fk_turned (config/poses.yaml), waits
for it to settle and reads base_footprint -> gripper_tcp from TF, which robot_state_publisher
computes from the joint angles Gazebo reports. Writes a CSV that Scripts/fk_validation.py
adds as its "Gazebo" column.

  ros2 run warehouse_robot fk_check --ros-args -p use_sim_time:=true -p output:=<csv path>
"""

import csv
import math
import os
import threading
import time

import rclpy
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener
from trajectory_msgs.msg import JointTrajectoryPoint

from warehouse_robot.geometry import ARM_JOINTS, load_poses

POSES = ('home', 'fk_reach', 'fk_pick', 'fk_turned')


class FkCheck(Node):

    def __init__(self):
        super().__init__('fk_check')
        self.declare_parameter('output', os.path.expanduser('~/fk_gazebo_measurements.csv'))
        self.client = ActionClient(self, FollowJointTrajectory, 'arm_controller/follow_joint_trajectory')
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

    def move(self, q, seconds=3.0):
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = list(ARM_JOINTS)
        point = JointTrajectoryPoint(positions=[float(v) for v in q], time_from_start=Duration(seconds=seconds).to_msg())
        goal.trajectory.points.append(point)
        self.client.wait_for_server()
        future = self.client.send_goal_async(goal)
        while not future.done():
            time.sleep(0.02)
        result = future.result().get_result_async()
        while not result.done():
            time.sleep(0.02)

    def run(self):
        poses = load_poses()
        rows = []
        for name in POSES:
            q = poses[name][0]
            # go through the upright pose so the arm never sweeps through the robot
            self.move([0.0, 0.0, 0.0, 0.0], 2.0)
            self.move(q, 3.0)
            time.sleep(1.5)
            t = self.tf_buffer.lookup_transform('base_footprint', 'gripper_tcp', Time(), Duration(seconds=2.0))
            p = t.transform.translation
            rows.append([name, p.x, p.y, p.z])
            self.get_logger().info(f'{name}: q = {[round(math.degrees(v), 1) for v in q]} deg -> tool '
                                   f'({p.x * 1000:.1f}, {p.y * 1000:.1f}, {p.z * 1000:.1f}) mm')
        with open(self.get_parameter('output').value, 'w', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(['pose', 'x', 'y', 'z'])
            writer.writerows(rows)
        self.get_logger().info(f'saved {self.get_parameter("output").value}')


def main():
    rclpy.init()
    node = FkCheck()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    worker = threading.Thread(target=node.run, daemon=True)
    worker.start()
    while rclpy.ok() and worker.is_alive():
        executor.spin_once(timeout_sec=0.1)
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
