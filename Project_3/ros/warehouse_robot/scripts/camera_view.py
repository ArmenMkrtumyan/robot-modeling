#!/usr/bin/env python3
"""The wrist camera image for RViz and the video (/camera_views): the colour detections, with the
mission's current step written underneath, so it stays readable whatever the 3D view shows."""

import textwrap

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
from warehouse_robot.node_runner import spin_until_stopped

HEIGHT = 480


class CameraView(Node):

    def __init__(self):
        super().__init__('camera_view')
        self.bridge = CvBridge()
        self.latest = None
        self.status = 'waiting for the mission'
        self.create_subscription(Image, 'wrist_camera/detections', lambda m: setattr(self, 'latest', m), 5)
        self.create_subscription(String, 'mission/status', lambda m: setattr(self, 'status', m.data), 10)
        self.publisher = self.create_publisher(Image, 'camera_views', 2)
        self.create_timer(0.2, self.publish)

    def image(self):
        if self.latest is None:
            image = np.full((HEIGHT, int(HEIGHT * 4 / 3), 3), 40, np.uint8)
            cv2.putText(image, 'waiting...', (20, HEIGHT // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
        else:
            image = self.bridge.imgmsg_to_cv2(self.latest, 'bgr8')
            image = cv2.resize(image, (int(image.shape[1] * HEIGHT / image.shape[0]), HEIGHT))
        cv2.rectangle(image, (0, 0), (image.shape[1], 26), (0, 0, 0), -1)
        cv2.putText(image, 'wrist camera (colour detection)', (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 1)
        return image

    def publish(self):
        image = self.image()
        width = max(20, image.shape[1] // 16)                 # characters per line at font size 0.8
        lines = textwrap.wrap(self.status, width)
        if len(lines) > 3:
            lines = lines[:3]
            lines[-1] = lines[-1][:width - 3] + '...'
        banner = np.full((16 + 32 * len(lines), image.shape[1], 3), 25, np.uint8)
        for i, line in enumerate(lines):
            cv2.putText(banner, line, (10, 34 + 32 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        message = self.bridge.cv2_to_imgmsg(np.vstack([image, banner]), 'bgr8')
        message.header.stamp = self.get_clock().now().to_msg()
        self.publisher.publish(message)


def main():
    rclpy.init()
    spin_until_stopped(CameraView())


if __name__ == '__main__':
    main()
