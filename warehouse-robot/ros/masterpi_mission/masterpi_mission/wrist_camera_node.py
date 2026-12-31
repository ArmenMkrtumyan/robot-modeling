#!/usr/bin/env python3
"""The arm's USB camera -> wrist_camera/image_raw and wrist_camera/camera_info (same topics as in simulation).

The camera is found by name ('icspring') in /sys/class/video4linux, because /dev/videoN numbers
change between boots. Its lens bends straight lines, so each frame is undistorted with the
calibration in calibration_file (written on the Jetson by tools/calibrate_wrist_camera.py); the
published camera_info then describes the straightened image (no distortion), which is what Project
2's pixel-to-ray code assumes. Without a calibration file it publishes the raw image with a pinhole
model from guess_hfov_deg and warns.

Frames are read in a background thread and only the newest is published, so the image is never
several frames old. The camera viewer (robot_cams.py) must be stopped first: it holds the camera.
"""
import glob
import os
import threading
import time

import cv2
import numpy as np
import rclpy
import yaml
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image


def find_camera(name):
    for path in sorted(glob.glob("/sys/class/video4linux/video*")):
        try:
            with open(os.path.join(path, "name")) as handle:
                if name.lower() in handle.read().lower():
                    index = int(path.rsplit("video", 1)[1])
                    if os.path.exists("/dev/video%d" % index):
                        return index
        except (OSError, ValueError):
            continue
    return None


def load_calibration(path):
    """(K, D, width, height) from the calibration tool's file, or None."""
    if not path or not os.path.isfile(path):
        return None
    with open(path) as handle:
        data = yaml.safe_load(handle)
    return (np.array(data["camera_matrix"], float).reshape(3, 3), np.array(data["dist_coeffs"], float),
            int(data["image_width"]), int(data["image_height"]))


class WristCamera(Node):

    def __init__(self):
        super().__init__("wrist_camera")
        self.declare_parameter("device_name", "icspring")
        self.declare_parameter("width", 640)
        self.declare_parameter("height", 480)
        self.declare_parameter("rate", 15.0)
        self.declare_parameter("frame_id", "wrist_camera_optical_frame")
        self.declare_parameter("calibration_file", "/config/wrist_camera.yaml")
        self.declare_parameter("guess_hfov_deg", 70.0)
        p = lambda name: self.get_parameter(name).value  # noqa: E731
        index = find_camera(p("device_name"))
        if index is None:
            raise RuntimeError("no camera named '%s' in /sys/class/video4linux" % p("device_name"))
        self.capture = cv2.VideoCapture(index, cv2.CAP_V4L2)
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, p("width"))
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, p("height"))
        ok, frame = self.capture.read()
        if not ok:
            raise RuntimeError("/dev/video%d does not deliver frames: is the camera viewer (robot_cams) "
                               "still running? stop it with ~/masterpi/robot_cams.sh stop" % index)
        h, w = frame.shape[:2]
        calibration = load_calibration(p("calibration_file"))
        if calibration is not None and calibration[2:] == (w, h):
            K, D = calibration[:2]
            self.K, _ = cv2.getOptimalNewCameraMatrix(K, D, (w, h), 0.0)
            self.maps = cv2.initUndistortRectifyMap(K, D, None, self.K, (w, h), cv2.CV_16SC2)
            self.get_logger().info("wrist camera /dev/video%d %dx%d, calibrated (undistorting)" % (index, w, h))
        else:
            f = (w / 2.0) / np.tan(np.radians(p("guess_hfov_deg")) / 2.0)
            self.K = np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1.0]])
            self.maps = None
            self.get_logger().warn("wrist camera /dev/video%d %dx%d NOT calibrated (%s missing or another "
                                   "size): positions are rough; run tools/calibrate_wrist_camera.py on the Jetson"
                                   % (index, w, h, p("calibration_file")))
        self.size = (w, h)
        self.bridge = CvBridge()
        self.latest, self.sent = None, None
        self.lock = threading.Lock()
        self.running = True
        threading.Thread(target=self.grab, daemon=True).start()
        self.image_pub = self.create_publisher(Image, "wrist_camera/image_raw", 5)
        self.info_pub = self.create_publisher(CameraInfo, "wrist_camera/camera_info", 5)
        self.create_timer(1.0 / p("rate"), self.publish)

    def grab(self):
        failures = 0
        while self.running:
            ok, frame = self.capture.read()
            if not ok:
                failures += 1
                if failures in (20, 200):
                    self.get_logger().error("wrist camera stopped delivering frames")
                time.sleep(0.05)
                continue
            failures = 0
            with self.lock:
                self.latest = (frame, self.get_clock().now())

    def publish(self):
        with self.lock:
            latest = self.latest
        if latest is None or latest is self.sent:
            return
        self.sent = latest
        frame, stamp = latest
        if self.maps is not None:
            frame = cv2.remap(frame, self.maps[0], self.maps[1], cv2.INTER_LINEAR)
        image = self.bridge.cv2_to_imgmsg(frame, "bgr8")
        image.header.stamp = stamp.to_msg()
        image.header.frame_id = self.get_parameter("frame_id").value
        info = CameraInfo()
        info.header = image.header
        info.width, info.height = self.size
        info.distortion_model = "plumb_bob"
        info.d = [0.0] * 5
        info.k = [float(v) for v in self.K.flatten()]
        info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        info.p = [float(self.K[0, 0]), 0.0, float(self.K[0, 2]), 0.0,
                  0.0, float(self.K[1, 1]), float(self.K[1, 2]), 0.0, 0.0, 0.0, 1.0, 0.0]
        self.image_pub.publish(image)
        self.info_pub.publish(info)

    def destroy_node(self):
        self.running = False
        time.sleep(0.1)
        self.capture.release()
        super().destroy_node()


def main():
    rclpy.init()
    node = WristCamera()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
