#!/usr/bin/env python3
"""Find the coloured cubes in the wrist camera and place them on a horizontal plane.

"""
import json
import math

import cv2
import numpy as np
import rclpy
import yaml
from cv_bridge import CvBridge
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import Float64, String
from tf2_ros import Buffer, TransformListener

from masterpi_mission.camera_geometry import CUBE, ROBOT_FRONT_X, locate_by_size, tilted
from masterpi_mission.colour_model import ColourModel
from warehouse_robot.geometry import CLAW_JOINTS
from warehouse_robot.vision import locate_on_floor, quaternion_matrix

DRAW = {"red": (40, 40, 230), "green": (40, 200, 40), "blue": (230, 90, 30)}
FACE_ABOVE_BASE = 0.024   # m: centre of a 33 mm cube's visible faces above what it stands on


def to_matrix(transform):
    t, q = transform.translation, transform.rotation
    matrix = np.eye(4)
    matrix[:3, :3] = quaternion_matrix(q.x, q.y, q.z, q.w)
    matrix[:3, 3] = [t.x, t.y, t.z]
    return matrix


class CubeDetector(Node):

    def __init__(self):
        super().__init__("cube_detector")
        self.declare_parameter("rate", 5.0)
        self.declare_parameter("surface_height", 0.0)        # m: the floor; the mission changes it
        self.declare_parameter("colour_file", "/config/colour_modes.yaml")
        self.declare_parameter("threshold", 3.0)             # colour match, standard deviations
        self.declare_parameter("min_area", 150)              # px
        self.declare_parameter("base_frame", "base_footprint")
        self.declare_parameter("world_frame", "odom")
        self.declare_parameter("gripper_closed_angle", 0.06)  # rad: claws closed on a cube above this
        self.declare_parameter("held_region", [0.25, 0.75, 0.55])  # u from, u to, v from (image fractions)
        p = lambda name: self.get_parameter(name).value  # noqa: E731
        with open(p("colour_file")) as handle:
            modes = (yaml.safe_load(handle) or {}).get("modes", {})
        if not modes:
            raise RuntimeError("no colour samples in %s: calibrate in the camera viewer (Shift+A)" % p("colour_file"))
        self.model = ColourModel(modes, p("threshold"))
        self.get_logger().info("colours: %s (%s)" % (", ".join(self.model.names), p("colour_file")))
        self.surface = float(p("surface_height"))
        self.tilt = 0.0     # rad: the mission's correction of the modelled camera tilt (servos report no angles)
        self.bridge = CvBridge()
        self.camera_matrix = None
        self.last_time = None
        self.claw_angle = 0.0
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_subscription(CameraInfo, "wrist_camera/camera_info", self.on_info, qos_profile_sensor_data)
        self.create_subscription(Image, "wrist_camera/image_raw", self.on_image, qos_profile_sensor_data)
        self.create_subscription(JointState, "joint_states", self.on_joints, 10)
        self.create_subscription(Float64, "wrist_camera/plane_height", self.on_surface, 10)
        self.create_subscription(Float64, "wrist_camera/tilt", self.on_tilt, 10)
        self.result_pub = self.create_publisher(String, "packages/wrist", 10)
        self.image_pub = self.create_publisher(Image, "wrist_camera/detections", 5)

    def on_surface(self, message):
        self.surface = float(message.data)

    def on_tilt(self, message):
        self.tilt = float(message.data)

    def on_joints(self, message):
        if CLAW_JOINTS[0] in message.name:
            self.claw_angle = message.position[message.name.index(CLAW_JOINTS[0])]

    def on_info(self, message):
        self.camera_matrix = np.array(message.k).reshape(3, 3)

    def in_gripper(self, blob, frame):
        """A cube between the closed claws is the one being carried, not a detection."""
        h, w = frame.shape[:2]
        u0, u1, v0 = self.get_parameter("held_region").value
        return (self.claw_angle > self.get_parameter("gripper_closed_angle").value
                and blob["v"] > v0 * h and u0 * w < blob["u"] < u1 * w)

    def lookup(self, target, source, stamp):
        try:
            return to_matrix(self.tf_buffer.lookup_transform(target, source, stamp, Duration(seconds=0.2)).transform)
        except Exception:  # fall back to the latest transform
            return to_matrix(self.tf_buffer.lookup_transform(target, source, Time()).transform)

    def on_image(self, message):
        stamp = Time.from_msg(message.header.stamp)
        period = 1.0 / self.get_parameter("rate").value
        if self.camera_matrix is None or (self.last_time and (stamp - self.last_time).nanoseconds * 1e-9 < period):
            return
        self.last_time = stamp
        base, world = self.get_parameter("base_frame").value, self.get_parameter("world_frame").value
        try:
            camera_in_base = self.lookup(base, message.header.frame_id, message.header.stamp)
            base_in_world = self.lookup(world, base, message.header.stamp)
        except Exception as error:
            self.get_logger().warn("no transform yet: %s" % error, throttle_duration_sec=5.0)
            return
        frame = self.bridge.imgmsg_to_cv2(message, "bgr8")
        surface, tilt = self.surface, self.tilt
        camera_in_base = tilted(camera_in_base, tilt)
        plane = surface + FACE_ABOVE_BASE
        packages, held = [], []
        for blob in self.model.find_blobs(frame, min_area=self.get_parameter("min_area").value):
            x, y, w, h = blob["box"]
            if self.in_gripper(blob, frame):   # the carried cube: grey box, reported as held, not a detection
                cv2.rectangle(frame, (x, y), (x + w, y + h), (170, 170, 170), 2)
                held.append(blob["colour"])
                continue
            # two estimates: on the plane `surface` up (best with a steep view), and from the cube's size in the
            # image (needs no surface). A cube seen almost level whose ray never meets the plane nearby is still
            # reported, from its size.
            point = locate_on_floor(self.camera_matrix, camera_in_base, blob["u"], blob["v"], plane)
            on_plane = point is not None and 0.03 < point[0] < 2.0 and abs(point[1]) < 1.5
            sized = locate_by_size(self.camera_matrix, camera_in_base, blob["box"], frame.shape[1])
            if not on_plane and sized is None:
                continue
            xy = point[:2] if on_plane else sized[:2]
            in_world = base_in_world @ np.array([xy[0], xy[1], 0.0, 1.0])
            packages.append({"colour": blob["colour"], "x": float(xy[0]), "y": float(xy[1]), "on_plane": bool(on_plane),
                             "size": [float(v) for v in sized] if sized is not None else None,
                             "world_x": float(in_world[0]), "world_y": float(in_world[1]),
                             "u": blob["u"], "v": blob["v"], "box": [int(v) for v in blob["box"]], "area": blob["area"]})
            colour = DRAW.get(blob["colour"], (255, 255, 255))
            cv2.rectangle(frame, (x, y), (x + w, y + h), colour, 2)
            label = ("%s %.0f cm from the front, %.0f up" % (blob["colour"], (sized[0] - CUBE / 2 - ROBOT_FRONT_X) * 100,
                                                             (sized[2] - CUBE / 2) * 100) if sized is not None
                     else "%s %.0f,%.0f cm" % (blob["colour"], xy[0] * 100, xy[1] * 100))
            width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0][0]
            cv2.putText(frame, label, (max(2, min(x, frame.shape[1] - width - 4)), max(24, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2, cv2.LINE_AA)
        cv2.putText(frame, "labels: from the cube's size (robot front to its near face) | surface %.1f cm, tilt %+.1f deg" % (surface * 100, math.degrees(tilt)), (8, frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        self.result_pub.publish(String(data=json.dumps({
            "stamp": stamp.nanoseconds * 1e-9, "frame": base, "surface": surface, "tilt": tilt, "packages": packages, "held": held})))
        annotated = self.bridge.cv2_to_imgmsg(frame, "bgr8")
        annotated.header = message.header
        self.image_pub.publish(annotated)


def main():
    rclpy.init()
    node = CubeDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
