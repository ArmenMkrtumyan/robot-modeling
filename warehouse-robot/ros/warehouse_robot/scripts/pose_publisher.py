#!/usr/bin/env python3
"""Publish an arm pose on /joint_states so RViz shows the robot in it (no Gazebo needed).

Named poses come from config/poses.yaml. Change the pose while running and the
arm moves there smoothly:
  ros2 param set /pose_publisher pose fk_pick
  ros2 param set /pose_publisher arm_deg "0, 45, 90, 45"
"""

import math

import rclpy
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from sensor_msgs.msg import JointState

from warehouse_robot.geometry import ARM_JOINTS, CLAW_JOINTS, WHEEL_JOINTS, load_poses
from warehouse_robot.node_runner import spin_until_stopped


class PosePublisher(Node):

    def __init__(self):
        super().__init__('pose_publisher')
        self.poses = load_poses()
        self.declare_parameter('pose', 'home')
        self.declare_parameter('arm_deg', '')
        self.declare_parameter('gripper', 0.0)
        self.declare_parameter('transition_time', 2.0)
        self.publisher = self.create_publisher(JointState, 'joint_states', 10)
        start, gripper = self.poses['home']
        self.current = list(start) + [gripper]
        self.start = list(self.current)
        self.target = list(self.current)
        self.elapsed = 0.0
        self.set_target(self.get_parameter('pose').value, self.get_parameter('arm_deg').value,
                        self.get_parameter('gripper').value, immediate=True)
        self.add_on_set_parameters_callback(self.on_parameters)
        self.timer = self.create_timer(1.0 / 30.0, self.publish)

    def set_target(self, pose, arm_deg, gripper, immediate=False):
        if arm_deg.strip():
            values = [float(v) for v in arm_deg.replace(',', ' ').split()]
            if len(values) != 4:
                raise ValueError('arm_deg needs four angles in degrees')
            target = [math.radians(v) for v in values] + [gripper]
        elif pose in self.poses:
            arm, claw = self.poses[pose]
            target = list(arm) + [claw]
        else:
            raise ValueError(f'unknown pose {pose!r}; known: {", ".join(self.poses)}')
        self.start, self.target, self.elapsed = list(self.current), target, 0.0
        if immediate:
            self.current = list(target)
        self.get_logger().info('target (deg): ' + ', '.join(
            f'{name} {math.degrees(v):.1f}' for name, v in zip(ARM_JOINTS, target[:4]))
            + f', claws {target[4]:.3f} rad')

    def on_parameters(self, parameters):
        values = {p.name: p.value for p in parameters}
        pose = values.get('pose', self.get_parameter('pose').value)
        arm_deg = values.get('arm_deg', '' if 'pose' in values else self.get_parameter('arm_deg').value)
        gripper = values.get('gripper', self.get_parameter('gripper').value)
        if 'pose' in values and 'gripper' not in values and pose in self.poses:
            gripper = self.poses[pose][1]
        try:
            self.set_target(pose, arm_deg, gripper)
        except ValueError as error:
            return SetParametersResult(successful=False, reason=str(error))
        return SetParametersResult(successful=True)

    def publish(self):
        duration = max(self.get_parameter('transition_time').value, 1e-3)
        self.elapsed = min(self.elapsed + 1.0 / 30.0, duration)
        s = self.elapsed / duration
        blend = s * s * (3 - 2 * s)  # smooth start and stop
        self.current = [a + (b - a) * blend for a, b in zip(self.start, self.target)]
        message = JointState()
        message.header.stamp = self.get_clock().now().to_msg()
        message.name = list(ARM_JOINTS) + list(CLAW_JOINTS) + list(WHEEL_JOINTS)
        message.position = self.current[:4] + [self.current[4]] * 2 + [0.0] * 4
        self.publisher.publish(message)


def main():
    rclpy.init()
    node = PosePublisher()
    spin_until_stopped(node)


if __name__ == '__main__':
    main()
