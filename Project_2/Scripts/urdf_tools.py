"""Small numeric helpers shared by the model and kinematics scripts.

Rotations follow the URDF convention R = Rz(yaw) @ Ry(pitch) @ Rx(roll).
"""

import math
import struct
import xml.etree.ElementTree as ET

import numpy as np


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def rot_axis(axis, a):
    """Rotation by angle a about a unit axis (Rodrigues)."""
    x, y, z = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(a) * k + (1 - math.cos(a)) * k @ k


def rpy_to_matrix(roll, pitch, yaw):
    return rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)


def matrix_to_rpy(r):
    """Inverse of rpy_to_matrix, including the pitch = +-90 deg case."""
    if abs(r[2, 0]) < 1 - 1e-12:
        pitch = -math.asin(r[2, 0])
        return math.atan2(r[2, 1], r[2, 2]), pitch, math.atan2(r[1, 0], r[0, 0])
    if r[2, 0] < 0:
        return math.atan2(r[0, 1], r[0, 2]), math.pi / 2, 0.0
    return math.atan2(-r[0, 1], -r[0, 2]), -math.pi / 2, 0.0


def transform(rotation=None, translation=None):
    t = np.eye(4)
    if rotation is not None:
        t[:3, :3] = rotation
    if translation is not None:
        t[:3, 3] = translation
    return t


def invert(t):
    out = np.eye(4)
    out[:3, :3] = t[:3, :3].T
    out[:3, 3] = -t[:3, :3].T @ t[:3, 3]
    return out


def apply(t, points):
    """Transform an (N, 3) array of points."""
    return points @ t[:3, :3].T + t[:3, 3]


def read_stl(path):
    """Vertices of a binary or ASCII STL as an (N, 3) array, three rows per triangle."""
    with open(path, 'rb') as handle:
        data = handle.read()
    count = struct.unpack('<I', data[80:84])[0] if len(data) >= 84 else 0
    if 84 + 50 * count == len(data):
        record = np.dtype([('normal', '<3f4'), ('vertices', '<9f4'), ('attr', '<u2')])
        triangles = np.frombuffer(data, dtype=record, count=count, offset=84)
        return triangles['vertices'].reshape(-1, 3).astype(float)
    rows = [line.split()[1:4] for line in data.decode(errors='ignore').splitlines()
            if line.strip().startswith('vertex')]
    return np.array(rows, dtype=float)


def _vector(text, default='0 0 0'):
    return np.array([float(v) for v in (text or default).split()])


def _origin(element):
    origin = element.find('origin') if element is not None else None
    if origin is None:
        return np.eye(4)
    return transform(rpy_to_matrix(*_vector(origin.get('rpy'))), _vector(origin.get('xyz')))


class UrdfModel:
    """Links, joints and forward kinematics of a plain (already expanded) URDF."""

    def __init__(self, xml_text):
        root = ET.fromstring(xml_text)
        self.name = root.get('name')
        self.links = {}
        for link in root.findall('link'):
            visuals = []
            for visual in link.findall('visual'):
                mesh = visual.find('geometry/mesh')
                color = visual.find('material/color')
                visuals.append({
                    'origin': _origin(visual),
                    'mesh': mesh.get('filename') if mesh is not None else None,
                    'rgba': _vector(color.get('rgba')) if color is not None else None,
                })
            inertial = link.find('inertial')
            self.links[link.get('name')] = {'visuals': visuals, 'inertial': inertial}
        self.joints = {}
        for joint in root.findall('joint'):
            limit = joint.find('limit')
            self.joints[joint.get('name')] = {
                'type': joint.get('type'),
                'parent': joint.find('parent').get('link'),
                'child': joint.find('child').get('link'),
                'origin': _origin(joint),
                'axis': _vector(joint.find('axis').get('xyz') if joint.find('axis') is not None
                                else None, '1 0 0'),
                'lower': float(limit.get('lower')) if limit is not None and limit.get('lower') else None,
                'upper': float(limit.get('upper')) if limit is not None and limit.get('upper') else None,
            }
        self.child_joint = {j['child']: name for name, j in self.joints.items()}
        roots = [name for name in self.links if name not in self.child_joint]
        if len(roots) != 1:
            raise ValueError(f'expected one root link, found {roots}')
        self.root = roots[0]

    @classmethod
    def from_file(cls, path):
        with open(path, encoding='utf-8') as handle:
            return cls(handle.read())

    def link_transforms(self, positions=None):
        """Pose of every link frame in the root frame for {joint name: value}."""
        positions = positions or {}
        poses = {self.root: np.eye(4)}

        def pose(link):
            if link not in poses:
                joint = self.joints[self.child_joint[link]]
                motion = np.eye(4)
                value = positions.get(self.child_joint[link], 0.0)
                if joint['type'] in ('revolute', 'continuous'):
                    motion[:3, :3] = rot_axis(joint['axis'], value)
                elif joint['type'] == 'prismatic':
                    motion[:3, 3] = np.asarray(joint['axis']) * value
                poses[link] = pose(joint['parent']) @ joint['origin'] @ motion
            return poses[link]

        for link in self.links:
            pose(link)
        return poses
