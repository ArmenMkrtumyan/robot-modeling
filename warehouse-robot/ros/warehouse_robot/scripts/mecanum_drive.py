#!/usr/bin/env python3
"""Drive the mecanum base from /cmd_vel and publish wheel odometry.

/cmd_vel (Twist: linear.x forward, linear.y left, angular.z turn) goes through the
mecanum inverse kinematics to /wheel_controller/commands. Measured wheel speeds from
/joint_states go through the forward kinematics and are integrated into /odom and
the odom -> base_footprint transform. The turn rate comes from the IMU gyro when one is
publishing (mecanum wheels slip when turning), otherwise from the wheels.

Gyro bias: a gyro reads a small non-zero rate even when still, and integrating it makes the
heading drift. Whenever all four wheels have stopped for 0.5 s the robot cannot be turning,
so the gyro reading is pure bias: those readings refine the bias estimate and the heading is
held still (a zero-velocity update, as used on real robots). The start-up wait is the first one.
"""

import math

import rclpy
from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Float64MultiArray
from tf2_ros import TransformBroadcaster

from warehouse_robot.geometry import WHEEL_JOINTS, load_geometry
from warehouse_robot.mecanum import MecanumKinematics
from warehouse_robot.node_runner import spin_until_stopped


class MecanumDrive(Node):

    def __init__(self):
        super().__init__('mecanum_drive')
        self.declare_parameter('max_wheel_speed', 15.0)   # rad/s, TT gear motor at no load
        self.declare_parameter('command_timeout', 0.5)    # s without /cmd_vel -> stop
        self.declare_parameter('publish_tf', True)
        self.declare_parameter('odom_frame', 'odom')
        self.declare_parameter('base_frame', 'base_footprint')
        self.declare_parameter('use_imu', True)
        # > 1 when the real robot turns less than its wheel geometry predicts (rollers slip when
        # turning): scales lx + ly in both directions, so commands and odometry stay consistent
        self.declare_parameter('turn_scale', 1.0)
        base, scale = load_geometry()['base'], self.get_parameter('turn_scale').value
        self.kinematics = MecanumKinematics(base['wheel_radius'], base['half_wheelbase_lx'] * scale,
                                            base['half_track_ly'] * scale)
        self.command = (0.0, 0.0, 0.0)
        self.command_time = None
        self.pose = [0.0, 0.0, 0.0]
        self.last_state_time = None
        self.gyro_z, self.gyro_time = 0.0, None
        self.bias_sum, self.bias_count, self.gyro_bias = 0.0, 0, None   # from readings while standing still
        self.still_since, self.stationary, self.pushed = None, False, False
        self.wheel_publisher = self.create_publisher(Float64MultiArray, 'wheel_controller/commands', 10)
        self.odom_publisher = self.create_publisher(Odometry, 'odom', 10)
        self.tf_broadcaster = TransformBroadcaster(self)
        self.create_subscription(Twist, 'cmd_vel', self.on_command, 10)
        self.create_subscription(JointState, 'joint_states', self.on_joint_states, 20)
        self.create_subscription(Imu, 'imu', self.on_imu, qos_profile_sensor_data)
        self.create_timer(0.02, self.send_wheel_speeds)
        self.get_logger().info(
            f'mecanum base: r={self.kinematics.r:.4f} m, L=lx+ly={self.kinematics.L:.4f} m')

    def on_imu(self, message):
        raw = message.angular_velocity.z
        self.pushed = False
        if self.gyro_bias is not None and self.stationary and abs(raw - self.gyro_bias) > 0.01:
            # wheels stopped but the gyro sees a real turn (5x its noise): something pushed the
            # robot (it can roll along its rollers); keep integrating it, it is not bias
            self.pushed = True
        elif self.gyro_bias is None or self.stationary:
            # standing still (start-up, or wheels stopped): the reading is bias + noise
            self.bias_sum += raw
            self.bias_count += 1
            if self.gyro_bias is None and self.bias_count < 200:
                return                      # first 2 s at start-up: just collect
            self.gyro_bias = self.bias_sum / self.bias_count
            if self.bias_count == 200:
                self.get_logger().info(f'gyro bias {self.gyro_bias:+.5f} rad/s (refined whenever the robot stops)')
        self.gyro_z = raw - self.gyro_bias
        self.gyro_time = rclpy.time.Time.from_msg(message.header.stamp)

    def on_command(self, message):
        self.command = (message.linear.x, message.linear.y, message.angular.z)
        self.command_time = self.get_clock().now()

    def send_wheel_speeds(self):
        command = self.command
        timeout = self.get_parameter('command_timeout').value
        if self.command_time is None or \
                (self.get_clock().now() - self.command_time).nanoseconds * 1e-9 > timeout:
            command = (0.0, 0.0, 0.0)
        speeds = self.kinematics.wheel_speeds(
            *command, max_speed=self.get_parameter('max_wheel_speed').value)
        self.wheel_publisher.publish(Float64MultiArray(data=[float(s) for s in speeds]))

    def on_joint_states(self, message):
        index = {name: i for i, name in enumerate(message.name)}
        if not all(name in index for name in WHEEL_JOINTS) or not message.velocity:
            return
        stamp = rclpy.time.Time.from_msg(message.header.stamp)
        if self.last_state_time is None:
            self.last_state_time = stamp
            return
        dt = (stamp - self.last_state_time).nanoseconds * 1e-9
        self.last_state_time = stamp
        if dt <= 0.0 or dt > 0.5:
            return
        wheels = [message.velocity[index[n]] for n in WHEEL_JOINTS]
        if max(abs(w) for w in wheels) < 0.05:          # rad/s: all four wheels stopped
            self.still_since = self.still_since or stamp
            self.stationary = (stamp - self.still_since).nanoseconds * 1e-9 > 0.5
        else:
            self.still_since, self.stationary = None, False
        vx, vy, wz = self.kinematics.body_twist(wheels)
        if self.get_parameter('use_imu').value and self.gyro_time is not None \
                and abs((stamp - self.gyro_time).nanoseconds) < 1e8:
            wz = self.gyro_z  # the gyro measures the turn rate directly
        if self.stationary and not self.pushed:
            wz = 0.0          # wheels stopped and the gyro reads only noise: not turning
        x, y, theta = self.pose
        heading = theta + 0.5 * wz * dt  # midpoint heading for the step
        x += (vx * math.cos(heading) - vy * math.sin(heading)) * dt
        y += (vx * math.sin(heading) + vy * math.cos(heading)) * dt
        theta = math.atan2(math.sin(theta + wz * dt), math.cos(theta + wz * dt))
        self.pose = [x, y, theta]
        self.publish_odometry(message.header.stamp, vx, vy, wz)

    def publish_odometry(self, stamp, vx, vy, wz):
        x, y, theta = self.pose
        odom_frame = self.get_parameter('odom_frame').value
        base_frame = self.get_parameter('base_frame').value
        qz, qw = math.sin(theta / 2), math.cos(theta / 2)
        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = odom_frame
        odom.child_frame_id = base_frame
        odom.pose.pose.position.x, odom.pose.pose.position.y = x, y
        odom.pose.pose.orientation.z, odom.pose.pose.orientation.w = qz, qw
        odom.twist.twist.linear.x, odom.twist.twist.linear.y = vx, vy
        odom.twist.twist.angular.z = wz
        self.odom_publisher.publish(odom)
        if self.get_parameter('publish_tf').value:
            transform = TransformStamped()
            transform.header = odom.header
            transform.child_frame_id = base_frame
            transform.transform.translation.x, transform.transform.translation.y = x, y
            transform.transform.rotation.z, transform.transform.rotation.w = qz, qw
            self.tf_broadcaster.sendTransform(transform)


def main():
    rclpy.init()
    node = MecanumDrive()
    spin_until_stopped(node)


if __name__ == '__main__':
    main()
