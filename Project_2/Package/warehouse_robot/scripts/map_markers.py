#!/usr/bin/env python3
"""The warehouse map for RViz: walls, both shelves and the storage slots, plus the map -> odom transform.

RViz only shows what the robot publishes, so without this the detected boxes would float in
empty space. The map is the preprogrammed layout (config/warehouse.yaml) in the map frame
(world coordinates). map -> odom places the odometry frame on the map: the start pose, composed
with the drift correction the mission measures with the ultrasonic (localization/correction).
Without it RViz would draw the robot and its detections at raw, drifting odometry.
"""

import math

import numpy as np
import rclpy
from geometry_msgs.msg import Point, Pose2D, TransformStamped
from rclpy.node import Node
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

from warehouse_robot.geometry import load_config
from warehouse_robot.node_runner import spin_until_stopped

WALL = 0.04


class MapMarkers(Node):

    def __init__(self):
        super().__init__('map_markers')
        self.declare_parameter('layout', 'warehouse.yaml')
        self.declare_parameter('frame', 'map')
        self.layout = load_config(self.get_parameter('layout').value)
        sx, sy, heading = self.layout['start']
        self.start = np.array([[math.cos(math.radians(heading)), -math.sin(math.radians(heading)), sx],
                               [math.sin(math.radians(heading)), math.cos(math.radians(heading)), sy], [0, 0, 1]])
        self.correction = np.eye(3)
        self.create_subscription(Pose2D, 'localization/correction', self.on_correction, 10)
        self.tf = TransformBroadcaster(self)
        self.publisher = self.create_publisher(MarkerArray, 'warehouse/map', 2)
        self.markers = self.build()
        self.create_timer(2.0, lambda: self.publisher.publish(self.markers))   # RViz may start later
        self.create_timer(0.1, self.broadcast)

    def on_correction(self, msg):
        c, s = math.cos(msg.theta), math.sin(msg.theta)
        self.correction = np.array([[c, -s, msg.x], [s, c, msg.y], [0, 0, 1]])

    def broadcast(self):
        m = self.correction @ self.start          # pose of the odom frame on the map
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id, t.child_frame_id = self.get_parameter('frame').value, 'odom'
        t.transform.translation.x, t.transform.translation.y = float(m[0, 2]), float(m[1, 2])
        yaw = math.atan2(m[1, 0], m[0, 0])
        t.transform.rotation.z, t.transform.rotation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        self.tf.sendTransform(t)

    def marker(self, kind, rgb, alpha=1.0):
        m = Marker()
        m.header.frame_id = self.get_parameter('frame').value
        m.ns, m.id, m.type = 'warehouse_map', len(self.items), kind
        m.pose.orientation.w = 1.0
        m.color.r, m.color.g, m.color.b, m.color.a = (*rgb, alpha)
        self.items.append(m)
        return m

    def box(self, x_range, y_range, z_range, rgb, alpha=1.0):
        m = self.marker(Marker.CUBE, rgb, alpha)
        m.pose.position.x, m.pose.position.y = sum(x_range) / 2, sum(y_range) / 2
        m.pose.position.z = sum(z_range) / 2
        m.scale.x, m.scale.y, m.scale.z = x_range[1] - x_range[0], y_range[1] - y_range[0], z_range[1] - z_range[0]

    def build(self):
        self.items = []
        w, l = self.layout['cell']['size']
        h = self.layout['cell']['wall_height']
        grey = (0.75, 0.75, 0.75)
        self.box((-WALL, w + WALL), (-WALL, 0.0), (0.0, h), grey, 0.35)        # walls, see-through
        self.box((-WALL, w + WALL), (l, l + WALL), (0.0, h), grey, 0.35)
        self.box((-WALL, 0.0), (0.0, l), (0.0, h), grey, 0.35)
        self.box((w, w + WALL), (0.0, l), (0.0, h), grey, 0.35)
        deck = self.layout['shelf_height']
        for shelf in self.layout['shelves'].values():
            self.box(shelf['x'], shelf['y'], (0.0, deck), (0.86, 0.47, 0.12))
        for sx, sy in self.layout.get('slots', []):     # taped squares on shelf B, 6 cm
            m = self.marker(Marker.LINE_STRIP, (1.0, 1.0, 1.0))
            m.scale.x = 0.006
            for cx, cy in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)):
                m.points.append(Point(x=sx + 0.03 * cx, y=sy + 0.03 * cy, z=deck + 0.002))
        return MarkerArray(markers=self.items)


def main():
    rclpy.init()
    node = MapMarkers()
    spin_until_stopped(node)


if __name__ == '__main__':
    main()
