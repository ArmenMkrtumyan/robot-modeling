#!/usr/bin/env python3
"""Turn the simulated ultrasonic fan (/ultrasonic/scan) into one /ultrasonic/range reading.

A real ultrasonic sensor reports the nearest echo inside its cone, so the range is the
smallest valid reading of the fan.
"""

import math

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan, Range
from warehouse_robot.node_runner import spin_until_stopped


class UltrasonicRange(Node):

    def __init__(self):
        super().__init__('ultrasonic_range')
        self.publisher = self.create_publisher(Range, 'ultrasonic/range', 10)
        self.create_subscription(LaserScan, 'ultrasonic/scan', self.on_scan, qos_profile_sensor_data)

    def on_scan(self, scan):
        valid = [r for r in scan.ranges if math.isfinite(r) and scan.range_min <= r <= scan.range_max]
        message = Range()
        message.header.stamp = scan.header.stamp
        message.header.frame_id = 'ultrasonic_link'
        message.radiation_type = Range.ULTRASOUND
        message.field_of_view = math.radians(15.0)
        message.min_range, message.max_range = scan.range_min, scan.range_max
        message.range = min(valid) if valid else math.inf
        self.publisher.publish(message)


def main():
    rclpy.init()
    node = UltrasonicRange()
    spin_until_stopped(node)


if __name__ == '__main__':
    main()
