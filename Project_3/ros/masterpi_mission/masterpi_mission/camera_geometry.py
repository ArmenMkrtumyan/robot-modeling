"""Arm-camera geometry shared by the cube detector and the mission.

Poses are 4x4 camera-optical -> base_footprint transforms; K is the 3x3 camera matrix of the undistorted
image. The arm's servos report no angles, so `tilted` applies a tilt correction to the modelled camera
pose.
"""

import math

import numpy as np

CUBE = 0.033          # m, cube size (our cubes: 1.3 in)
ROBOT_FRONT_X = 0.1034  # m: the robot's front (the sonar's face) ahead of base_footprint
# A cube's colour blob comes out wider than the cube (blur and shading at its sides)
BLOB_WIDTH = 0.038    # m


def tilted(pose, angle):
    """The camera pose turned by `angle` (rad) about its own x axis (optical frame: x right): a tilt."""
    c, s = math.cos(angle), math.sin(angle)
    out = pose.copy()
    out[:3, :3] = pose[:3, :3] @ np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    return out


def row_of(K, pose, x, z, y=0.0):
    """Image row of the point (x, y, z) in base_footprint, or None if behind the camera."""
    pc = np.linalg.inv(pose) @ np.array([x, y, z, 1.0])
    return float(K[1, 1] * pc[1] / pc[2] + K[1, 2]) if pc[2] > 0 else None


def height_at_row(K, pose, v, x):
    """Height where the ray through the image centre column at row v meets the vertical plane at x."""
    r = pose[:3, :3] @ np.linalg.inv(K) @ np.array([K[0, 2], v, 1.0])
    c = pose[:3, 3]
    return float(c[2] + (x - c[0]) / r[0] * r[2]) if abs(r[0]) > 1e-9 else math.inf


def locate_by_size(K, pose, box, image_width, blob_width=BLOB_WIDTH):
    """A cube's centre (x, y, z) in base_footprint from its box (x, y, w, h) in the image and its known
    size: the box's width is its near face's, so the face's depth is f * width / pixels. Does not depend
    on what the cube stands on. None when the box touches a side of the image (part of the cube out of
    view)."""
    x, y, w, h = box
    if w < 8 or x <= 2 or x + w >= image_width - 2:
        return None
    depth = K[0, 0] * blob_width / w
    u = x + w / 2.0
    v = y + h - K[1, 1] * CUBE / depth / 2.0      # the near face's centre: half a face above the box's bottom
    near = pose @ np.array([(u - K[0, 2]) / K[0, 0] * depth, (v - K[1, 2]) / K[1, 1] * depth, depth, 1.0])
    centre = near[:3].copy()
    ahead = near[:2] - pose[:2, 3]
    if np.linalg.norm(ahead) > 1e-6:
        centre[:2] += ahead / np.linalg.norm(ahead) * CUBE / 2   # half a cube farther in
    return centre

