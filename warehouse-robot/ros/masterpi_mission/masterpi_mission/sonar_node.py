#!/usr/bin/env python3
"""Hiwonder glowing ultrasonic sensor -> sensor_msgs/Range on ultrasonic/range (same topic as in simulation).
"""
import fcntl
import math
import os

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Range

I2C_SLAVE = 0x0703


class Sonar:
    def __init__(self, bus=1, address=0x77):
        self.fd = os.open("/dev/i2c-%d" % bus, os.O_RDWR)
        fcntl.ioctl(self.fd, I2C_SLAVE, address)

    def distance_mm(self):
        os.write(self.fd, bytes([0]))
        data = os.read(self.fd, 2)
        return data[0] | (data[1] << 8)

    def eyes(self, red, green, blue):
        os.write(self.fd, bytes([2, 0]))
        for register in (3, 6):
            for offset, value in enumerate((red, green, blue)):
                os.write(self.fd, bytes([register + offset, int(value) & 0xFF]))

    def close(self):
        os.close(self.fd)


class SonarNode(Node):

    def __init__(self):
        super().__init__("sonar")
        self.declare_parameter("bus", 1)
        self.declare_parameter("address", 0x77)
        self.declare_parameter("rate", 10.0)            # Hz
        self.declare_parameter("min_range", 0.02)       # m
        self.declare_parameter("max_range", 4.0)        # m: Hiwonder caps the reading at 5 m
        self.declare_parameter("eye_colour", [0, 0, 0])   # off: lit eyes tint the cubes in front
        p = lambda name: self.get_parameter(name).value  # noqa: E731
        self.sonar = Sonar(p("bus"), p("address"))
        self.sonar.eyes(*p("eye_colour"))
        self.recent = []
        self.publisher = self.create_publisher(Range, "ultrasonic/range", 10)
        self.create_timer(1.0 / p("rate"), self.tick)
        self.get_logger().info("sonar on /dev/i2c-%d at 0x%02x" % (p("bus"), p("address")))

    def tick(self):
        lo, hi = self.get_parameter("min_range").value, self.get_parameter("max_range").value
        try:
            metres = self.sonar.distance_mm() / 1000.0
            if not lo <= metres <= hi:
                metres = math.inf
        except OSError as error:
            self.get_logger().warn("sonar read failed: %s" % error, throttle_duration_sec=5.0)
            metres = math.inf
        self.recent = (self.recent + [metres])[-3:]
        message = Range()
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = "ultrasonic_link"
        message.radiation_type = Range.ULTRASOUND
        message.field_of_view = math.radians(15.0)
        message.min_range, message.max_range = float(lo), float(hi)
        message.range = float(sorted(self.recent)[len(self.recent) // 2])
        self.publisher.publish(message)

    def destroy_node(self):
        self.sonar.close()
        super().destroy_node()


def main():
    rclpy.init()
    node = SonarNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
