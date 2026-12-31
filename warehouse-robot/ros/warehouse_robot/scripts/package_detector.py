#!/usr/bin/env python3
"""Find coloured packages in the wrist camera and place them on the floor.

Each blob centre is projected onto the plane through the packages' upper half, using the
camera intrinsics (camera_info) and the camera pose from TF, i.e. the arm's forward
kinematics. Publishes /packages/wrist (JSON: colour, position in base_footprint and odom),
/packages/markers for RViz and /wrist_camera/detections (annotated image).
"""

import json

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from warehouse_robot.geometry import CLAW_JOINTS
from warehouse_robot.vision import find_blobs, locate_on_floor, quaternion_matrix
from warehouse_robot.node_runner import spin_until_stopped

DRAW = {'red': (40, 40, 230), 'green': (40, 200, 40), 'blue': (230, 90, 30)}
RGB = {'red': (0.9, 0.1, 0.1), 'green': (0.1, 0.8, 0.2), 'blue': (0.1, 0.3, 0.95)}
CLAWS_CLOSED = 0.06   # rad: claw angle above which the gripper is closed on a box (hold = 0.10)


def to_matrix(transform):
    t, q = transform.translation, transform.rotation
    matrix = np.eye(4)
    matrix[:3, :3] = quaternion_matrix(q.x, q.y, q.z, q.w)
    matrix[:3, 3] = [t.x, t.y, t.z]
    return matrix


class PackageDetector(Node):

    def __init__(self):
        super().__init__('package_detector')
        self.declare_parameter('rate', 5.0)
        self.declare_parameter('plane_height', 0.022)   # m: centre of the visible faces of a 30 mm cube
        self.declare_parameter('base_frame', 'base_footprint')
        self.declare_parameter('world_frame', 'odom')
        self.bridge = CvBridge()
        self.camera_matrix = None
        self.last_time = None
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_subscription(CameraInfo, 'wrist_camera/camera_info', self.on_info, qos_profile_sensor_data)
        self.create_subscription(Image, 'wrist_camera/image_raw', self.on_image, qos_profile_sensor_data)
        self.claw_angle = 0.0
        self.create_subscription(JointState, 'joint_states', self.on_joints, 10)
        self.result_pub = self.create_publisher(String, 'packages/wrist', 10)
        self.marker_pub = self.create_publisher(MarkerArray, 'packages/markers', 10)
        self.image_pub = self.create_publisher(Image, 'wrist_camera/detections', 5)

    def on_joints(self, message):
        if CLAW_JOINTS[0] in message.name:
            self.claw_angle = message.position[message.name.index(CLAW_JOINTS[0])]

    def in_gripper(self, blob, frame):
        """A box between the closed claws (bottom centre of the wrist image) is the one being carried."""
        h, w = frame.shape[:2]
        return self.claw_angle > CLAWS_CLOSED and blob['v'] > 0.55 * h and 0.25 * w < blob['u'] < 0.75 * w

    def on_info(self, message):
        self.camera_matrix = np.array(message.k).reshape(3, 3)

    def lookup(self, target, source, stamp):
        try:
            return to_matrix(self.tf_buffer.lookup_transform(target, source, stamp, Duration(seconds=0.2)).transform)
        except Exception:  # fall back to the latest transform
            return to_matrix(self.tf_buffer.lookup_transform(target, source, Time()).transform)

    def on_image(self, message):
        stamp = Time.from_msg(message.header.stamp)
        period = 1.0 / self.get_parameter('rate').value
        if self.camera_matrix is None or (self.last_time and (stamp - self.last_time).nanoseconds * 1e-9 < period):
            return
        self.last_time = stamp
        base, world = self.get_parameter('base_frame').value, self.get_parameter('world_frame').value
        try:
            camera_in_base = self.lookup(base, message.header.frame_id, message.header.stamp)
            base_in_world = self.lookup(world, base, message.header.stamp)
        except Exception as error:
            self.get_logger().warn(f'no transform yet: {error}', throttle_duration_sec=5.0)
            return
        frame = self.bridge.imgmsg_to_cv2(message, 'bgr8')
        height = self.get_parameter('plane_height').value
        packages, markers = [], MarkerArray()
        for blob in find_blobs(frame):
            if self.in_gripper(blob, frame):   # the carried box: labelled, but not a detection
                x, y, w, h = blob['box']
                cv2.rectangle(frame, (x, y), (x + w, y + h), (170, 170, 170), 2)
                width = cv2.getTextSize(blob['colour'], cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)[0][0]
                cv2.putText(frame, blob['colour'], (max(2, min(x, frame.shape[1] - width - 4)), max(28, y - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (230, 230, 230), 2, cv2.LINE_AA)
                continue
            point = locate_on_floor(self.camera_matrix, camera_in_base, blob['u'], blob['v'], height)
            if point is None or not (0.03 < point[0] < 1.5 and abs(point[1]) < 1.0):
                continue
            in_world = base_in_world @ np.append(point, 1.0)
            packages.append({'colour': blob['colour'], 'x': float(point[0]), 'y': float(point[1]),
                             'world_x': float(in_world[0]), 'world_y': float(in_world[1]),
                             'u': blob['u'], 'v': blob['v'], 'area': blob['area']})
            x, y, w, h = blob['box']
            cv2.rectangle(frame, (x, y), (x + w, y + h), DRAW[blob['colour']], 2)
            # just the colour name, kept inside the image
            width = cv2.getTextSize(blob['colour'], cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0][0]
            tx = max(2, min(x, frame.shape[1] - width - 4))
            cv2.putText(frame, blob['colour'], (tx, max(30, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        DRAW[blob['colour']], 2, cv2.LINE_AA)
            marker = Marker()
            marker.header.frame_id, marker.header.stamp = world, message.header.stamp
            marker.ns, marker.id, marker.type = 'wrist_packages', len(markers.markers), Marker.CUBE
            # cube centre: 7 mm below the plane through its visible faces (on the floor or a shelf deck)
            marker.pose.position.x, marker.pose.position.y = in_world[0], in_world[1]
            marker.pose.position.z = height - 0.007
            marker.pose.orientation.w = 1.0
            marker.scale.x = marker.scale.y = marker.scale.z = 0.03
            marker.color.r, marker.color.g, marker.color.b = RGB[blob['colour']]
            marker.color.a = 0.8
            marker.lifetime = Duration(seconds=1.0).to_msg()
            markers.markers.append(marker)
        self.result_pub.publish(String(data=json.dumps({'stamp': stamp.nanoseconds * 1e-9, 'frame': base,
                                                         'packages': packages})))
        self.marker_pub.publish(markers)
        annotated = self.bridge.cv2_to_imgmsg(frame, 'bgr8')
        annotated.header = message.header
        self.image_pub.publish(annotated)


def main():
    rclpy.init()
    node = PackageDetector()
    spin_until_stopped(node)


if __name__ == '__main__':
    main()
