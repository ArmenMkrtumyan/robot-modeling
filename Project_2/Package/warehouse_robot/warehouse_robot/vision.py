"""Package perception: colour detection with the wrist camera.

Plain OpenCV/NumPy, no ROS: the same code can run on the robot's own computer.

Threshold each colour in the Lab colour space (as in the MasterPi guide), keep compact blobs
(long thin tape lines are rejected), and project each blob's centre onto the plane of the box
faces through the camera pose: the camera pose comes from the arm's forward kinematics, so
this is where FK meets perception.
"""

import math

import cv2
import numpy as np

# OpenCV 8-bit Lab: L 0..255; a and b are offset by 128 (a > 128 red, < 128 green; b < 128 blue).
# Calibrated on simulated frames. Packages: red a 170-190 b 152-167 (lit faces), green a 69-91,
# blue b 67-90. Backgrounds to reject: orange shelf deck a 155-165 b 179-197 (red is told apart
# by a > 165 AND b < 172), blue pegboard b >= 101, floors a 127-131, yellow tape a 116-126.
LAB_RANGES = {
    'red': ((30, 166, 135), (255, 255, 172)),
    'green': ((30, 0, 130), (255, 100, 255)),
    'blue': ((20, 120, 0), (255, 175, 95)),
}


def find_blobs(bgr, ranges=None, min_area=25, max_aspect=2.2, min_fill=0.45):
    """Compact coloured blobs: list of dicts with colour, centre (u, v), area and box."""
    ranges = ranges or LAB_RANGES
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    height, width = bgr.shape[:2]
    kernel = np.ones((3, 3), np.uint8)
    blobs = []
    for colour, (low, high) in ranges.items():
        mask = cv2.inRange(lab, np.array(low, np.uint8), np.array(high, np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        count, _, stats, centres = cv2.connectedComponentsWithStats(mask)
        for i in range(1, count):
            x, y, w, h, area = (int(v) for v in stats[i])
            if area < min_area:
                continue
            if x <= 0 or y <= 0 or x + w >= width or y + h >= height:
                continue  # cut off by the image edge: its centre would be wrong
            if max(w, h) / float(max(1, min(w, h))) > max_aspect or area / float(w * h) < min_fill:
                continue  # long thin tape or a scattered patch, not a package
            blobs.append({'colour': colour, 'u': float(centres[i][0]), 'v': float(centres[i][1]),
                          'area': area, 'box': (x, y, w, h)})
    return blobs


def pixel_ray(camera_matrix, u, v):
    """Unit ray through pixel (u, v) in the optical frame (z forward, x right, y down)."""
    direction = np.linalg.solve(np.asarray(camera_matrix, float).reshape(3, 3), [u, v, 1.0])
    return direction / np.linalg.norm(direction)


def ray_to_plane(origin, direction, height):
    """Where a ray from `origin` meets the horizontal plane z = height (None if it does not)."""
    if abs(direction[2]) < 1e-6:
        return None
    s = (height - origin[2]) / direction[2]
    return origin + s * np.asarray(direction) if s > 0 else None


def locate_on_floor(camera_matrix, camera_pose, u, v, height):
    """Pixel -> 3D point on the plane z = height, in the frame of `camera_pose` (4x4 optical->frame)."""
    ray = camera_pose[:3, :3] @ pixel_ray(camera_matrix, u, v)
    return ray_to_plane(camera_pose[:3, 3], ray, height)


def quaternion_matrix(x, y, z, w):
    """3x3 rotation from a unit quaternion."""
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def yaw_from_quaternion(x, y, z, w):
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
