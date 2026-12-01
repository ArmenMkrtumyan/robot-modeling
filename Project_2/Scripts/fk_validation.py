#!/usr/bin/env python3
"""Forward-kinematics validation at known joint angles (report section "FK Validation").

For each configuration in config/poses.yaml (home, fk_reach, fk_pick, fk_turned):
  1. T_0^4 from the DH model;
  2. the tool point by plane geometry ("by hand": link lengths and angles);
  3. the tool point from the robot's URDF (the model Gazebo and RViz use);
  4. the tool point measured in Gazebo, if Figures/fk_gazebo_measurements.csv exists
     (written by `ros2 run warehouse_robot fk_check` while the simulation runs).
Saves one figure per configuration and Figures/fk_validation.txt.

Usage: python3 -I Scripts/fk_validation.py      (source ROS 2 first)
"""

import csv
import math
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(PROJECT, 'Package', 'warehouse_robot'))
from render_robot import draw_frame, draw_robot, load_full_model, set_view  # noqa: E402
from warehouse_robot.arm_kinematics import ArmKinematics  # noqa: E402
from warehouse_robot.geometry import ARM_JOINTS, load_geometry, load_poses  # noqa: E402

CONFIGS = [('home', 'Configuration 1: home, arm straight up'),
           ('fk_reach', 'Configuration 2: arm straight out forward'),
           ('fk_pick', 'Configuration 3: picking, gripper pointing down'),
           ('fk_turned', 'Configuration 4: base joint turned 90 deg left')]
OUT = os.path.join(PROJECT, 'Figures')


def gazebo_measurements():
    path = os.path.join(OUT, 'fk_gazebo_measurements.csv')
    if not os.path.isfile(path):
        return {}
    with open(path) as handle:
        return {row['pose']: np.array([float(row[k]) for k in ('x', 'y', 'z')]) for row in csv.DictReader(handle)}


def side_diagram(ax, k, q, title):
    """Arm drawn in its own vertical plane, with the hand calculation of the tool point."""
    q1, q2, q3, q4 = q
    points = [(0.0, 0.0), (0.0, k.d1)]
    angle = 0.0
    for length, joint in ((k.a2, q2), (k.a3, q3), (k.a4, q4)):
        angle += joint
        r, z = points[-1]
        points.append((r + length * math.sin(angle), z + length * math.cos(angle)))
    floor = -k.base[2, 3]
    ax.axhline(floor, color='#8c6d46', lw=2)
    ax.text(-0.14, floor + 0.004, 'floor', color='#8c6d46', fontsize=8)
    if abs(q1) < 1e-9:  # the chassis is only in this plane when the arm faces forward
        front = 0.1055 - k.base[0, 3]
        ax.add_patch(plt.Rectangle((-0.15, floor + 0.019), 0.15 + front, -floor - 0.019,
                                   color='0.85', zorder=0))
        ax.text(-0.13, floor + 0.04, 'chassis', fontsize=8, color='0.4')
    xs, zs = zip(*points)
    ax.plot(xs, zs, '-', color='#1f4e79', lw=3, zorder=2)
    ax.plot(xs[:-1], zs[:-1], 'o', color='white', mec='#1f4e79', mew=2, ms=8, zorder=3)
    ax.plot(xs[-1], zs[-1], '*', color='#d62728', ms=14, zorder=4)
    labels = ['J1 (frame 0)', 'J2', 'J3', 'J4', 'tool']
    for (r, z), label in zip(points, labels):
        ax.annotate(label, (r, z), textcoords='offset points', xytext=(7, 4), fontsize=8)
    for (start, end), name in zip(zip(points[1:-1], points[2:]), ('a2', 'a3', 'a4')):
        mid = ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2)
        ax.annotate(name, mid, textcoords='offset points', xytext=(-14, -10), fontsize=8, color='#1f4e79')
    ax.annotate('d1', (0, k.d1 / 2), textcoords='offset points', xytext=(-16, 0), fontsize=8, color='#1f4e79')
    r_tool, z_tool = points[-1]
    ax.plot([0, r_tool], [z_tool, z_tool], ':', color='0.5')
    ax.plot([r_tool, r_tool], [0, z_tool], ':', color='0.5')
    deg = [math.degrees(v) for v in q]
    text = ('r = a2 sin t2 + a3 sin(t2+t3) + a4 sin(t2+t3+t4)\n'
            'z = d1 + a2 cos t2 + a3 cos(t2+t3) + a4 cos(t2+t3+t4)\n'
            f't = ({deg[0]:.0f}, {deg[1]:.0f}, {deg[2]:.0f}, {deg[3]:.0f}) deg\n'
            f'r = {r_tool * 1000:.1f} mm, z = {z_tool * 1000:.1f} mm\n'
            f'x = r cos t1 = {r_tool * math.cos(q1) * 1000:.1f} mm, y = r sin t1 = {r_tool * math.sin(q1) * 1000:.1f} mm')
    ax.text(0.02, 0.02, text, transform=ax.transAxes, fontsize=8, family='monospace',
            bbox=dict(boxstyle='round', fc='white', ec='0.7'))
    ax.set_xlim(-0.15, 0.25)
    ax.set_ylim(floor - 0.02, 0.26)
    ax.set_aspect('equal')
    ax.grid(alpha=0.3)
    ax.set_xlabel('horizontal reach r in the arm plane [m]')
    ax.set_ylabel('height z above frame 0 [m]')
    ax.set_title(title, fontsize=10)


def main():
    geometry = load_geometry()
    k = ArmKinematics.from_geometry(geometry)
    poses = load_poses()
    model = load_full_model()
    measured = gazebo_measurements()
    lines = ['FK validation: tool point (between the fingertips) at known joint angles',
             'Frame 0 = arm base; robot frame = base_footprint (floor under the chassis centre).',
             f'Frame 0 in the robot frame: {np.round(k.base[:3, 3] * 1000, 2).tolist()} mm', '']
    table = []
    for name, title in CONFIGS:
        q, _ = poses[name]
        t04 = k.forward(q)
        p_dh = t04[:3, 3]
        p_hand = k.planar_forward(q)
        p_robot = (k.base @ t04)[:3, 3]
        links = model.link_transforms(dict(zip(ARM_JOINTS, q)))
        p_urdf = links['gripper_tcp'][:3, 3]
        lines.append(f'{title}: q = {np.round(np.degrees(q), 1).tolist()} deg')
        lines.append('T_0^4 =')
        lines += ['  [' + '  '.join(f'{v:9.5f}' for v in row) + ']' for row in t04]
        lines.append(f'  tool in frame 0, DH:      {np.round(p_dh * 1000, 2).tolist()} mm')
        lines.append(f'  tool in frame 0, by hand: {np.round(p_hand * 1000, 2).tolist()} mm')
        lines.append(f'  tool in robot frame, DH:   {np.round(p_robot * 1000, 2).tolist()} mm')
        lines.append(f'  tool in robot frame, URDF: {np.round(p_urdf * 1000, 2).tolist()} mm')
        row = [name, np.linalg.norm(p_dh - p_hand), np.linalg.norm(p_robot - p_urdf)]
        if name in measured:
            lines.append(f'  tool in robot frame, Gazebo: {np.round(measured[name] * 1000, 2).tolist()} mm')
            row.append(np.linalg.norm(p_robot - measured[name]))
        table.append(row)
        lines.append('')

        fig = plt.figure(figsize=(13, 5.6), dpi=110)
        ax3 = fig.add_subplot(1, 2, 1, projection='3d')
        draw_robot(ax3, model, dict(zip(ARM_JOINTS, q)), max_triangles=5000, alpha=0.55)
        for i, frame in enumerate(k.frames(q)):
            draw_frame(ax3, k.base @ frame, 0.035, f'{i}')
        ax3.scatter(*p_robot, color='#d62728', s=50, depthshade=False)
        set_view(ax3, (0.05, 0.0, 0.13), 0.17, 18, -60)
        ax3.set_title(f'{title}\nDH frames 0-4 (x red, y green, z blue)', fontsize=10)
        side_diagram(fig.add_subplot(1, 2, 2), k, q,
                     f'Hand check: tool at {np.round(p_robot * 1000, 1).tolist()} mm in the robot frame')
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, f'fk_{name}.png'))
        plt.close(fig)

    header = 'pose        | |DH - by hand| | |DH - URDF| ' + ('| |DH - Gazebo|' if measured else '')
    lines += ['Summary (position differences)', header, '-' * len(header)]
    for row in table:
        lines.append(f'{row[0]:11s} | {row[1] * 1000:11.4f} mm | {row[2] * 1000:8.4f} mm'
                     + (f' | {row[3] * 1000:9.3f} mm' if len(row) > 3 else ''))
    text = '\n'.join(lines)
    with open(os.path.join(OUT, 'fk_validation.txt'), 'w') as handle:
        handle.write(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
