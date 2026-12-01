#!/usr/bin/env python3
"""Turn the SolidWorks URDF export into a clean, DH-ready ROS 2 robot model.

The raw export (CAD/FinalAssembly_export) has -Y up, sits 1.4 m from the origin,
was exported with the arm bent, puts the chassis centre of mass 1.6 m outside
the robot and mixes joint axis signs. The SolidWorks geometry itself is fine,
so this script measures it from the meshes and rewrites only the frames. Every
mesh stays exactly where SolidWorks placed it at the export pose:

* base_footprint lies on the floor under the chassis centre: x forward, y left, z up;
* arm zero pose is the arm straight up; arm_joint_1 turns about +z and
  arm_joint_2..4 about +y (positive tilts forward), so URDF joint values are
  the DH joint variables;
* every wheel spins about +y, so positive rolls forward;
* the claws turn about the wrist x axis, mirrored so positive closes both;
* collisions are boxes and spheres, and the chassis centre of mass lies inside
  the chassis, with its mass set so the robot weighs the 1.1 kg of the spec.

Writes urdf/warehouse_robot_core.urdf.xacro, config/robot_geometry.yaml and the
meshes into the ROS package, then checks that the meshes did not move.

Usage: python3 -I Scripts/rectify_urdf.py CAD/FinalAssembly_export Package/warehouse_robot
"""

import argparse
import math
import os
import shutil
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from urdf_tools import (UrdfModel, apply, invert, matrix_to_rpy,  # noqa: E402
                        read_stl, rot_axis, rot_x, rot_y, rot_z, rpy_to_matrix, transform)

PACKAGE = 'warehouse_robot'
ROBOT_MASS = 1.10  # kg, MasterPi specification
WHEELS = {'wheel_FL': 'fl', 'wheel_FR': 'fr', 'wheel_BL': 'rl', 'wheel_BR': 'rr'}
ARM = ['1stArmjoint', '2ndArmjoint', '3rdArmjoint', '4thArmjoint']
CLEAN = {
    'base_link': 'base_link',
    **{name: f'wheel_{tag}_link' for name, tag in WHEELS.items()},
    **{name: f'arm_link_{i + 1}' for i, name in enumerate(ARM)},
    'leftclaw': 'left_claw_link', 'rightclaw': 'right_claw_link',
    'camera': 'wrist_camera_link', 'ultrasonic': 'ultrasonic_link',
}
OPTICAL = rpy_to_matrix(-math.pi / 2, 0.0, -math.pi / 2)  # x forward, z up -> z forward, y down
ARM_LIMITS = {  # rad; the MasterPi bus servos turn +-120 deg about the upright pose
    'arm_joint_1': (-math.pi / 2, math.pi / 2),
    'arm_joint_2': (-2.094, 2.094), 'arm_joint_3': (-2.094, 2.094), 'arm_joint_4': (-2.094, 2.094),
}
CLAW_OPEN_LIMIT = -0.3  # rad: opens the fingers 17 deg further than in the CAD


def unit(v):
    return np.asarray(v, float) / np.linalg.norm(v)


def fmt(values):
    return ' '.join(f'{0.0 if abs(v) < 5e-10 else v:.9g}' for v in values)


def origin_xml(t):
    return f'<origin xyz="{fmt(t[:3, 3])}" rpy="{fmt(matrix_to_rpy(t[:3, :3]))}"/>'


def box_inertia(mass, size):
    x, y, z = size
    return np.diag([mass * (y * y + z * z), mass * (x * x + z * z), mass * (x * x + y * y)]) / 12


def robot_axes(sw_poses):
    """Rotation from the SolidWorks assembly frame to x forward, y left, z up.

    Up runs from the arm's base joint to its shoulder joint (directly above it), and
    forward from the rear wheels to the front wheels, so the result does not depend on
    how the assembly is oriented (this export has -Y up).
    """
    point = {name: pose[:3, 3] for name, pose in sw_poses.items()}
    up = unit(point[ARM[1]] - point[ARM[0]])
    front = (point['wheel_FL'] + point['wheel_FR'] - point['wheel_BL'] - point['wheel_BR']) / 2
    forward = unit(front - (front @ up) * up)
    rows = np.vstack([forward, np.cross(up, forward), up])
    snapped = np.round(rows)  # the assembly axes are usually aligned with the robot
    return snapped if np.abs(rows - snapped).max() < 1e-3 else rows


class Export:
    """The raw SolidWorks export, posed at zero and expressed in ROS axes."""

    def __init__(self, folder):
        self.folder = folder
        self.model = UrdfModel.from_file(os.path.join(folder, 'urdf', 'FinalAssembly.urdf'))
        sw_poses = self.model.link_transforms()
        self.rotate = transform(robot_axes(sw_poses))
        self.poses = {name: self.rotate @ pose for name, pose in sw_poses.items()}
        self.mesh_files, self.mesh_frames, self.vertices = {}, {}, {}
        for name, link in self.model.links.items():
            visual = link['visuals'][0]
            self.mesh_files[name] = os.path.basename(visual['mesh'])
            self.mesh_frames[name] = self.poses[name] @ visual['origin']
            local = read_stl(os.path.join(folder, 'meshes', self.mesh_files[name]))
            self.vertices[name] = (local, apply(self.mesh_frames[name], local))

    def recentre(self, offset):
        shift = transform(translation=-np.asarray(offset))
        self.poses = {name: shift @ pose for name, pose in self.poses.items()}
        self.mesh_frames = {name: shift @ pose for name, pose in self.mesh_frames.items()}
        self.vertices = {name: (local, world - offset) for name, (local, world) in self.vertices.items()}

    def axis(self, link):
        joint = self.model.joints[self.model.child_joint[link]]
        return unit(self.poses[link][:3, :3] @ joint['axis'])

    def origin(self, link):
        return self.poses[link][:3, 3].copy()

    def inertial(self, link):
        element = self.model.links[link]['inertial']
        origin = element.find('origin')
        com = np.array([float(v) for v in origin.get('xyz').split()])
        values = {k: float(v) for k, v in element.find('inertia').attrib.items()}
        tensor = np.array([[values['ixx'], values['ixy'], values['ixz']],
                           [values['ixy'], values['iyy'], values['iyz']],
                           [values['ixz'], values['iyz'], values['izz']]])
        r = rpy_to_matrix(*[float(v) for v in origin.get('rpy').split()])
        return float(element.find('mass').get('value')), com, r @ tensor @ r.T


def measure(export, grasp_inset):
    """Find the floor, wheel geometry and arm plane, then re-centre the export."""
    wheels = {}
    for name in WHEELS:
        world = export.vertices[name][1]
        axis = export.axis(name)
        centre = (world.min(0) + world.max(0)) / 2
        radial = world - centre
        along = radial @ axis
        radial -= np.outer(along, axis)
        wheels[name] = {'centre': centre, 'radius': np.linalg.norm(radial, axis=1).max(),
                        'width': along.max() - along.min()}
    radius = float(np.mean([w['radius'] for w in wheels.values()]))
    centres = np.array([w['centre'] for w in wheels.values()])
    floor_origin = np.array([centres[:, 0].mean(), centres[:, 1].mean(), centres[:, 2].mean() - radius])
    export.recentre(floor_origin)
    for w in wheels.values():
        w['centre'] = w['centre'] - floor_origin

    joint = {name: export.origin(name) for name in ARM}
    yaw_axis = export.axis(ARM[0])
    pitch_axes = [export.axis(name) for name in ARM[1:]]
    pitch_axes = [a if a[1] > 0 else -a for a in pitch_axes]
    normal = np.mean(pitch_axes, axis=0)
    normal[2] = 0.0
    normal = unit(normal)
    yaw = math.atan2(-normal[0], normal[1])
    forward = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    up = np.array([0.0, 0.0, 1.0])

    def plane_angle(v):  # angle from vertical in the arm plane, positive leaning forward
        return math.atan2(v @ forward, v @ up), math.hypot(v @ forward, v @ up)

    p1, p2, p3, p4 = (joint[name] for name in ARM)
    d1 = float((p2 - p1) @ up)
    phi2, a2 = plane_angle(p3 - p2)
    phi3, a3 = plane_angle(p4 - p3)
    pivot = {name: export.origin(name) for name in ('leftclaw', 'rightclaw')}
    phi4, _ = plane_angle((pivot['leftclaw'] + pivot['rightclaw']) / 2 - p4)
    gripper = math.cos(phi4) * up + math.sin(phi4) * forward
    tips = [export.vertices[name][1][np.argmax((export.vertices[name][1] - p4) @ gripper)]
            for name in ('leftclaw', 'rightclaw')]
    fingertip_reach = float((np.mean(tips, axis=0) - p4) @ gripper)
    return {
        'wheels': wheels, 'radius': radius, 'floor_origin_export': floor_origin,
        'yaw_axis': yaw_axis, 'pitch_axes': pitch_axes, 'yaw': yaw,
        'joint_points': joint, 'd1': d1, 'a2': a2, 'a3': a3,
        'q2': phi2, 'q3': phi3 - phi2, 'q4': phi4 - phi3,
        'fingertip_reach': fingertip_reach, 'tcp': fingertip_reach - grasp_inset,
        'arm_plane_offsets': [float((p - p1) @ normal) for p in (p2, p3, p4)],
        'j2_off_axis': float(np.linalg.norm((p2 - p1) - d1 * up)),
    }


def measure_jetson(export):
    """Top face of the Jetson Nano placeholder (JetsonRep): the highest upward face behind the arm."""
    tri = export.vertices['base_link'][1].reshape(-1, 3, 3)
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-12
    centre = tri.mean(axis=1)
    rear_up = (normal[:, 2] > 0.99) & (centre[:, 0] < 0.0)
    top = centre[rear_up, 2].max()
    points = tri[rear_up & (centre[:, 2] > top - 1e-4)].reshape(-1, 3)
    low, high = points.min(0), points.max(0)
    return {'top_centre': [round(float(v), 5) for v in ((low + high) / 2)],
            'top_size_xy': [round(float(v), 5) for v in (high - low)[:2]]}


def clean_frames(export, m):
    """New link frames, in base_footprint coordinates, at the export pose."""
    frames = {'base_footprint': np.eye(4), 'base_link': transform(translation=[0, 0, m['radius']])}
    for name, tag in WHEELS.items():
        frames[CLEAN[name]] = transform(translation=m['wheels'][name]['centre'])
    p1 = m['joint_points'][ARM[0]]
    yaw = rot_z(m['yaw'])
    frames['arm_link_1'] = transform(yaw, p1)
    frames['arm_link_2'] = transform(yaw @ rot_y(m['q2']), p1 + [0, 0, m['d1']])
    frames['arm_link_3'] = frames['arm_link_2'] @ transform(rot_y(m['q3']), [0, 0, m['a2']])
    frames['arm_link_4'] = frames['arm_link_3'] @ transform(rot_y(m['q4']), [0, 0, m['a3']])
    frames['gripper_tcp'] = frames['arm_link_4'] @ transform(translation=[0, 0, m['tcp']])
    wrist = frames['arm_link_4']
    for name in ('leftclaw', 'rightclaw'):
        local = apply(invert(wrist), export.origin(name)[None])[0]
        frames[CLEAN[name]] = wrist @ transform(translation=local)
    # Wrist camera: x along the lens axis, z pointing away from the gripper (image up).
    lens = unit(wrist[:3, :3].T @ export.poses['camera'][:3, 0])
    image_up = np.array([-1.0, 0.0, 0.0])
    image_up = unit(image_up - (image_up @ lens) * lens)
    camera_rotation = np.column_stack([lens, np.cross(image_up, lens), image_up])
    camera_point = apply(invert(wrist), export.origin('camera')[None])[0]
    frames['wrist_camera_link'] = wrist @ transform(camera_rotation, camera_point)
    # Ultrasonic: x forward, origin on the centre of its front face.
    sonar = export.vertices['ultrasonic'][1]
    centre = (sonar.min(0) + sonar.max(0)) / 2
    frames['ultrasonic_link'] = transform(translation=[sonar[:, 0].max(), centre[1], centre[2]])
    return frames


def claw_closing(export, frames, side):
    """Angle that brings a claw's innermost point to the gripper centre line."""
    export_name = 'leftclaw' if side == 'left' else 'rightclaw'
    wrist = frames['arm_link_4']
    claw = frames[CLEAN[export_name]]
    local = apply(invert(wrist), export.vertices[export_name][1])
    pivot = claw[:3, 3] - wrist[:3, 3]
    pivot = wrist[:3, :3].T @ pivot
    axis = np.array([1.0, 0.0, 0.0]) if side == 'left' else np.array([-1.0, 0.0, 0.0])
    # Only the finger's outer 40 %: the gear teeth by the pivot sit near the centre line.
    tip_z = local[:, 2].max()
    local = local[local[:, 2] > pivot[2] + 0.6 * (tip_z - pivot[2])]
    sign = 1.0 if side == 'left' else -1.0  # left claw lies at +y

    def inner_y(q):
        moved = (local - pivot) @ rot_axis(axis, q).T + pivot
        return sign * moved[:, 1].min() if side == 'left' else sign * moved[:, 1].max()

    angles = np.linspace(-0.5, 1.2, 1701)
    gaps = np.array([inner_y(q) for q in angles])
    closed = (gaps <= 0.0) & (angles >= 0.0)
    touching = float(angles[np.argmax(closed)] if closed.any() else angles[-1])
    return touching, float(inner_y(0.0)), angles, gaps


def link_xml(name, export_name, export, frames, m, mass_override=None):
    frame = frames[name]
    lines = [f'  <link name="{name}">']
    if export_name is None:
        lines.append('  </link>')
        return '\n'.join(lines), None
    old_pose = export.poses[export_name]
    relative = invert(frame) @ old_pose
    mass, com, tensor = export.inertial(export_name)
    local_vertices = apply(invert(frame), export.vertices[export_name][1])
    if mass_override is not None:
        # The exporter wrote the chassis inertial rotated -90 deg about X, which put the
        # centre of mass 1.6 m outside the robot. Rotated back it lies on the chassis
        # symmetry plane, 4 cm above the floor. Keep SolidWorks' values, scaled to the mass.
        fixed = relative[:3, :3] @ rot_x(math.pi / 2)
        com = relative[:3, :3] @ rot_x(math.pi / 2) @ com + relative[:3, 3]
        tensor = fixed @ tensor @ fixed.T * (mass_override / mass)
        mass = mass_override
    else:
        com = apply(relative, com[None])[0]
        tensor = relative[:3, :3] @ tensor @ relative[:3, :3].T
    lines.append('    <inertial>')
    lines.append(f'      <origin xyz="{fmt(com)}" rpy="0 0 0"/>')
    lines.append(f'      <mass value="{mass:.6g}"/>')
    lines.append(f'      <inertia ixx="{tensor[0, 0]:.6g}" ixy="{tensor[0, 1]:.6g}" ixz="{tensor[0, 2]:.6g}"'
                 f' iyy="{tensor[1, 1]:.6g}" iyz="{tensor[1, 2]:.6g}" izz="{tensor[2, 2]:.6g}"/>')
    lines.append('    </inertial>')
    visual = invert(frame) @ export.mesh_frames[export_name]
    rgba = export.model.links[export_name]['visuals'][0]['rgba']
    lines.append('    <visual>')
    lines.append(f'      {origin_xml(visual)}')
    lines.append(f'      <geometry><mesh filename="package://{PACKAGE}/meshes/'
                 f'{export.mesh_files[export_name]}"/></geometry>')
    lines.append(f'      <material name="{name}_color"><color rgba="{fmt(rgba)}"/></material>')
    lines.append('    </visual>')
    lines.append('    <collision>')
    if name.startswith('wheel_'):
        lines.append('      <origin xyz="0 0 0" rpy="0 0 0"/>')
        lines.append(f'      <geometry><sphere radius="{m["radius"]:.6g}"/></geometry>')
    else:
        low, high = local_vertices.min(0), local_vertices.max(0)
        if name == 'base_link':
            inner = min(w['centre'][1] for w in m['wheels'].values() if w['centre'][1] > 0)
            inner -= max(w['width'] for w in m['wheels'].values()) / 2 + 0.004
            low[1], high[1] = -inner, inner
            low[2] = max(low[2], 0.03 - m['radius'])  # keep the floor clearance free
        centre, size = (low + high) / 2, high - low
        lines.append(f'      <origin xyz="{fmt(centre)}" rpy="0 0 0"/>')
        lines.append(f'      <geometry><box size="{fmt(size)}"/></geometry>')
    lines.append('    </collision>')
    lines.append('  </link>')
    return '\n'.join(lines), mass


def joint_xml(name, kind, parent, child, origin, axis=None, limits=None, effort=1.5, velocity=2.0):
    lines = [f'  <joint name="{name}" type="{kind}">', f'    {origin_xml(origin)}',
             f'    <parent link="{parent}"/>', f'    <child link="{child}"/>']
    if axis is not None:
        lines.append(f'    <axis xyz="{fmt(axis)}"/>')
    if limits is not None:
        lines.append(f'    <limit lower="{limits[0]:.6g}" upper="{limits[1]:.6g}" '
                     f'effort="{effort}" velocity="{velocity}"/>')
    if kind in ('revolute', 'continuous'):
        lines.append('    <dynamics damping="0.01" friction="0.0"/>')
    lines.append('  </joint>')
    return '\n'.join(lines)


def build(export, m):
    frames = clean_frames(export, m)
    claw_close = {side: claw_closing(export, frames, side) for side in ('left', 'right')}
    # SolidWorks has the left finger open and the right one already closed; the real
    # fingers are geared together. Offset the right joint so both touch at one angle.
    upper = claw_close['left'][0]
    right_offset = upper - claw_close['right'][0]
    m['claw_export'] = {'left_claw_joint': 0.0, 'right_claw_joint': right_offset}
    m['claw_touch'] = upper
    others = sum(export.inertial(name)[0] for name in export.model.links if name != 'base_link')
    parts, masses = [], {}
    for link in ['base_footprint', 'base_link', *[CLEAN[w] for w in WHEELS], 'arm_link_1', 'arm_link_2',
                 'arm_link_3', 'arm_link_4', 'gripper_tcp', 'left_claw_link', 'right_claw_link',
                 'wrist_camera_link', 'wrist_camera_optical_frame', 'ultrasonic_link']:
        export_name = next((k for k, v in CLEAN.items() if v == link), None)
        if link == 'wrist_camera_optical_frame':
            parts.append(f'  <link name="{link}"/>')
            continue
        override = ROBOT_MASS - others if link == 'base_link' else None
        text, mass = link_xml(link, export_name, export, frames, m, override)
        parts.append(text)
        if mass is not None:
            masses[link] = mass

    def rel(parent, child):
        return invert(frames[parent]) @ frames[child]

    joints = [joint_xml('base_footprint_joint', 'fixed', 'base_footprint', 'base_link',
                        rel('base_footprint', 'base_link'))]
    for name, tag in WHEELS.items():
        joints.append(joint_xml(f'wheel_{tag}_joint', 'continuous', 'base_link', CLEAN[name],
                                rel('base_link', CLEAN[name]), axis=[0, 1, 0]))
    arm_base = invert(frames['base_link']) @ transform(translation=frames['arm_link_1'][:3, 3])
    joints.append(joint_xml('arm_joint_1', 'revolute', 'base_link', 'arm_link_1', arm_base,
                            [0, 0, 1], ARM_LIMITS['arm_joint_1']))
    for i, length in ((2, m['d1']), (3, m['a2']), (4, m['a3'])):
        joints.append(joint_xml(f'arm_joint_{i}', 'revolute', f'arm_link_{i - 1}', f'arm_link_{i}',
                                transform(translation=[0, 0, length]), [0, 1, 0],
                                ARM_LIMITS[f'arm_joint_{i}']))
    joints.append(joint_xml('gripper_tcp_joint', 'fixed', 'arm_link_4', 'gripper_tcp',
                            transform(translation=[0, 0, m['tcp']])))
    for side, axis in (('left', [1, 0, 0]), ('right', [-1, 0, 0])):
        offset = transform(rot_axis(axis, -m['claw_export'][f'{side}_claw_joint']))
        joints.append(joint_xml(f'{side}_claw_joint', 'revolute', 'arm_link_4', f'{side}_claw_link',
                                rel('arm_link_4', f'{side}_claw_link') @ offset, axis,
                                (CLAW_OPEN_LIMIT, upper), effort=1.0))
    joints.append(joint_xml('wrist_camera_joint', 'fixed', 'arm_link_4', 'wrist_camera_link',
                            rel('arm_link_4', 'wrist_camera_link')))
    joints.append(joint_xml('wrist_camera_optical_joint', 'fixed', 'wrist_camera_link',
                            'wrist_camera_optical_frame',
                            transform(OPTICAL)))
    joints.append(joint_xml('ultrasonic_joint', 'fixed', 'base_link', 'ultrasonic_link',
                            rel('base_link', 'ultrasonic_link')))
    header = ('<?xml version="1.0"?>\n'
              '<!-- GENERATED by Scripts/rectify_urdf.py from CAD/FinalAssembly_export. Do not edit by hand:\n'
              '     change the script and run it again. Frames: x forward, y left, z up; arm zero pose\n'
              '     is straight up; positive arm_joint_2..4 tilt forward; positive claw angles close. -->\n'
              f'<robot name="{PACKAGE}" xmlns:xacro="http://ros.org/wiki/xacro">\n')
    xml = header + '\n'.join(parts) + '\n' + '\n'.join(joints) + '\n</robot>\n'
    return xml, frames, claw_close, masses


def optical_check(frames):
    """The optical frame must have z along the lens and y pointing down the image."""
    camera = frames['wrist_camera_link'][:3, :3]
    optical = camera @ OPTICAL
    return np.allclose(optical[:, 2], camera[:, 0]) and np.allclose(optical[:, 1], -camera[:, 2])


def verify(xml, export, m, mesh_dir):
    """Meshes posed by the new model at the export pose must match the export exactly."""
    model = UrdfModel(xml)
    pose = {'arm_joint_1': m['yaw'], 'arm_joint_2': m['q2'], 'arm_joint_3': m['q3'], 'arm_joint_4': m['q4'],
            **m['claw_export']}
    poses = model.link_transforms(pose)
    worst = 0.0
    for link, data in model.links.items():
        for visual in data['visuals']:
            local = read_stl(os.path.join(mesh_dir, os.path.basename(visual['mesh'])))
            export_name = next(k for k, v in CLEAN.items() if v == link)
            moved = apply(poses[link] @ visual['origin'], local)
            worst = max(worst, float(np.abs(moved - export.vertices[export_name][1]).max()))
    return worst, pose


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('export', help='folder of the SolidWorks URDF export')
    parser.add_argument('package', help=f'folder of the {PACKAGE} ROS package')
    parser.add_argument('--grasp-inset', type=float, default=0.015,
                        help='tool point distance back from the fingertips, m')
    args = parser.parse_args()

    export = Export(args.export)
    m = measure(export, args.grasp_inset)
    xml, frames, claw_close, masses = build(export, m)

    mesh_dir = os.path.join(args.package, 'meshes')
    os.makedirs(mesh_dir, exist_ok=True)
    for name in sorted(set(export.mesh_files.values())):
        shutil.copy2(os.path.join(args.export, 'meshes', name), mesh_dir)
    with open(os.path.join(args.package, 'urdf', 'warehouse_robot_core.urdf.xacro'), 'w') as handle:
        handle.write(xml)

    worst, export_pose = verify(xml, export, m, mesh_dir)
    wheel = m['wheels']
    lx = float(np.mean([abs(w['centre'][0]) for w in wheel.values()]))
    ly = float(np.mean([abs(w['centre'][1]) for w in wheel.values()]))
    arm_base = frames['arm_link_1'][:3, 3]
    camera_in_wrist = invert(frames['arm_link_4']) @ frames['wrist_camera_link']
    geometry = {
        'note': 'Generated by Scripts/rectify_urdf.py. Units: m, rad, kg. Frames: x forward, y left, z up.',
        'base': {'wheel_radius': round(m['radius'], 5), 'half_wheelbase_lx': round(lx, 5),
                 'half_track_ly': round(ly, 5), 'wheel_width': round(float(np.mean(
                     [w['width'] for w in wheel.values()])), 5)},
        'arm': {'base_offset_xyz': [round(float(v), 5) for v in arm_base],
                'd1': round(m['d1'], 5), 'a2': round(m['a2'], 5), 'a3': round(m['a3'], 5),
                'a4_tcp': round(m['tcp'], 5), 'fingertip_reach': round(m['fingertip_reach'], 5),
                'joint_limits': {k: [round(v[0], 4), round(v[1], 4)] for k, v in ARM_LIMITS.items()},
                'export_pose': {k: round(float(v), 5) for k, v in export_pose.items()}},
        'gripper': {'claw_open_limit': CLAW_OPEN_LIMIT, 'claw_touch_angle': round(m['claw_touch'], 4),
                    'note': 'gap = distance between the fingertips; both claws take the same angle',
                    'angle_to_gap': [[round(float(q), 3), round(float(2 * g), 4)] for q, g in
                                     zip(claw_close['left'][2], claw_close['left'][3])
                                     if CLAW_OPEN_LIMIT - 1e-9 <= q <= m['claw_touch'] + 1e-9 and abs(q / 0.05 - round(q / 0.05)) < 1e-6]},
        'wrist_camera_in_link_4': {'xyz': [round(float(v), 5) for v in camera_in_wrist[:3, 3]],
                                   'rpy': [round(float(v), 5) for v in matrix_to_rpy(camera_in_wrist[:3, :3])]},
        'jetson_in_base_footprint': measure_jetson(export),
        'ultrasonic_in_base_footprint': [round(float(v), 5) for v in frames['ultrasonic_link'][:3, 3]],
        'masses': {k: round(float(v), 5) for k, v in masses.items()},
    }
    with open(os.path.join(args.package, 'config', 'robot_geometry.yaml'), 'w') as handle:
        yaml.safe_dump(geometry, handle, sort_keys=False)

    deg = math.degrees
    print(f'wheel radius {m["radius"]:.4f}  lx {lx:.4f}  ly {ly:.4f}  '
          f'radii {[round(w["radius"], 4) for w in wheel.values()]}')
    print(f'yaw axis {np.round(m["yaw_axis"], 4)}  pitch axes {[np.round(a, 4).tolist() for a in m["pitch_axes"]]}')
    print(f'arm base {np.round(arm_base, 4)}  d1 {m["d1"]:.4f}  a2 {m["a2"]:.4f}  a3 {m["a3"]:.4f}  '
          f'fingertips {m["fingertip_reach"]:.4f}  tcp {m["tcp"]:.4f}')
    print(f'J2 off J1 axis {m["j2_off_axis"] * 1000:.2f} mm, out-of-plane offsets (mm) '
          f'{[round(v * 1000, 2) for v in m["arm_plane_offsets"]]}')
    print('export pose (deg): ' + ', '.join(f'{k} {deg(v):.1f}' for k, v in export_pose.items()))
    print(f'claws touch at {m["claw_touch"]:.3f} rad; right claw offset '
          f'{m["claw_export"]["right_claw_joint"]:.3f} rad; '
          f'fingertip gap at 0 rad {2 * claw_close["left"][1] * 1000:.1f} mm')
    print(f'masses {geometry["masses"]}  total {sum(masses.values()):.3f} kg')
    print(f'optical frame ok: {optical_check(frames)}')
    print(f'max mesh displacement vs export: {worst:.2e} m')
    if worst > 1e-6:
        sys.exit('rectified model moved a mesh: check the frames')


if __name__ == '__main__':
    main()
