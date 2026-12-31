#!/usr/bin/env python3
"""Kinematics figures: DH frame assignment (2 images) and joint rotations and directions (2 images).

  figures/frames_dh_3d.png        DH frames 0-4 on the robot, arm in its zero pose
  figures/frames_dh_schematic.png classic side-view DH drawing with the DH table
  figures/joints_arm.png          positive rotation direction of every arm and gripper joint
  figures/joints_base.png         top view of the mecanum base: its 3 DOF and the wheels

Usage: python3 -I scripts/frame_figures.py   (source ROS 2 first)
"""

import math
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(PROJECT, 'ros', 'warehouse_robot'))
from render_robot import draw_robot, load_full_model, set_view  # noqa: E402
from warehouse_robot.arm_kinematics import ArmKinematics  # noqa: E402
from warehouse_robot.geometry import ARM_JOINTS, load_geometry  # noqa: E402

OUT = os.path.join(PROJECT, 'figures')
COLORS = {'x': '#d62728', 'y': '#2ca02c', 'z': '#1f77b4'}


def labelled_frame(ax, pose, length, index, axes='xyz', offset=(0, 0, 0)):
    origin = pose[:3, 3]
    for column, name in enumerate('xyz'):
        if name not in axes:
            continue
        tip = origin + length * pose[:3, column]
        ax.quiver(*origin, *(tip - origin), color=COLORS[name], linewidth=2, arrow_length_ratio=0.18)
        ax.text(*(tip + 0.004 * pose[:3, column] + np.asarray(offset)), f'{name}{index}',
                color=COLORS[name], fontsize=9, fontweight='bold')


def curved_arrow(ax, centre, axis, radius, label, color='#ff7f0e', span=1.6 * math.pi, start=0.0, label_at=None):
    """Arc around `axis` through `centre` in the positive (right-hand) direction, with a head."""
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    helper = np.array([0, 0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0, 0])
    u = np.cross(axis, helper)
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    angles = np.linspace(start, start + span, 60)
    arc = np.array([centre + radius * (math.cos(a) * u + math.sin(a) * v) for a in angles])
    ax.plot(*arc.T, color=color, lw=2.2)
    tangent = arc[-1] - arc[-3]
    ax.quiver(*arc[-3], *(tangent * 3.0), color=color, linewidth=2.2, arrow_length_ratio=0.9)
    where = arc[len(arc) // 2] if label_at is None else label_at
    ax.text(*where, label, color=color, fontsize=10, fontweight='bold')


def dh_3d(model, k):
    fig = plt.figure(figsize=(8, 8), dpi=120)
    ax = fig.add_subplot(projection='3d')
    draw_robot(ax, model, {}, max_triangles=5000, alpha=0.35)
    frames = [k.base @ t for t in k.frames([0, 0, 0, 0])]
    sides = [(-0.03, 0, 0), (0.0, 0, 0), (0.0, 0, 0), (0.0, 0, 0), (0.0, 0, 0)]
    for i, (pose, shift) in enumerate(zip(frames, sides)):
        labelled_frame(ax, pose, 0.045, i, axes='xz', offset=shift)
        ax.text(*(pose[:3, 3] + [-0.03, -0.02, 0.0]), f'O{i}', fontsize=9)
    base = np.eye(4)
    labelled_frame(ax, base, 0.06, 'B', axes='xyz')
    set_view(ax, (0.03, 0.0, 0.16), 0.17, 15, -62)
    ax.set_title('DH frame assignment, arm in its zero pose (straight up)\n'
                 'z_i = joint axes; x_i along the common normals; B = base_footprint', fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'frames_dh_3d.png'))
    plt.close(fig)


def dh_schematic(k):
    """Side view seen from the robot's right: x to the right, z up, y into the page."""
    fig, (ax, table_ax) = plt.subplots(1, 2, figsize=(12, 7), dpi=120, gridspec_kw={'width_ratios': [1.1, 1]})
    q = [0.0, math.radians(35), math.radians(60), math.radians(40)]  # a bent pose reads better
    frames = k.frames(q)
    pts = np.array([t[:3, 3] for t in frames])[:, [0, 2]]
    ax.plot(pts[:, 0], pts[:, 1], '-', color='0.35', lw=5, solid_capstyle='round', zorder=1)
    for i, t in enumerate(frames):
        o = t[:3, 3][[0, 2]]
        for column, name in ((0, 'x'), (2, 'z')):
            d = t[:3, column][[0, 2]]
            if np.linalg.norm(d) > 0.5:  # axis lies in the page
                ax.add_patch(FancyArrowPatch(o, o + 0.035 * d, arrowstyle='-|>', mutation_scale=14,
                                             color=COLORS[name], lw=2, zorder=3))
                ax.text(*(o + 0.041 * d), f'{name}{i}', color=COLORS[name], fontsize=11, fontweight='bold',
                        ha='center', va='center')
            else:  # axis perpendicular to the page: dot = towards the viewer, cross = away
                into = t[1, column] > 0  # +y points into the page in this view
                ax.plot(*o, marker='x' if into else '.', color=COLORS[name], ms=14 if into else 18, mew=2.5, zorder=4)
                ax.plot(*o, marker='o', mfc='none', color=COLORS[name], ms=16, mew=1.5, zorder=4)
                ax.text(o[0] - 0.012, o[1] - 0.016, f'{name}{i}', color=COLORS[name], fontsize=11, fontweight='bold')
        ax.text(o[0] + 0.006, o[1] + 0.006, f'O{i}', fontsize=10)
    names = ['d1', 'a2', 'a3', 'a4']
    for (p, q_), name in zip(zip(pts[:-1], pts[1:]), names):
        mid = (p + q_) / 2
        ax.text(mid[0] + 0.008, mid[1] - 0.004, name, fontsize=11, color='0.2', style='italic')
    ax.set_aspect('equal')
    ax.set_xlim(-0.05, 0.2)
    ax.set_ylim(-0.06, 0.16)
    ax.grid(alpha=0.25)
    ax.set_xlabel('x0 [m]')
    ax.set_ylabel('z0 [m]')
    ax.set_title('Side view from the robot\'s right (y0 into the page)\n'
                 'circled x = axis pointing into the page', fontsize=10)
    table_ax.axis('off')
    rows = [['1', 'theta1', f'd1 = {k.d1:.5f}', '0', '-90 deg'],
            ['2', 'theta2 - 90 deg', '0', f'a2 = {k.a2:.5f}', '0'],
            ['3', 'theta3', '0', f'a3 = {k.a3:.5f}', '0'],
            ['4', 'theta4', '0', f'a4 = {k.a4:.5f}', '0']]
    table = table_ax.table(cellText=rows, colLabels=['link', 'theta_i', 'd_i [m]', 'a_i [m]', 'alpha_i'],
                           loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.0, 2.4)
    table_ax.set_title('DH parameters (zero pose = arm straight up;\npositive theta2..theta4 tilt the arm forward)',
                       fontsize=11)
    table_ax.text(0.5, 0.12, f'Frame 0 sits on the base-rotation axis, at ({k.base[0, 3] * 1000:.1f}, '
                  f'{k.base[1, 3] * 1000:.1f}, {k.base[2, 3] * 1000:.1f}) mm\nin the base frame B '
                  '(floor point under the chassis centre).', ha='center', fontsize=10, transform=table_ax.transAxes)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'frames_dh_schematic.png'))
    plt.close(fig)


def joints_arm(model, k):
    q = [0.0, math.radians(20), math.radians(45), math.radians(60)]
    fig = plt.figure(figsize=(8.5, 8), dpi=120)
    ax = fig.add_subplot(projection='3d')
    poses = draw_robot(ax, model, dict(zip(ARM_JOINTS, q)), max_triangles=5000, alpha=0.45)
    frames = [k.base @ t for t in k.frames(q)]
    curved_arrow(ax, frames[0][:3, 3] + [0, 0, 0.005], [0, 0, 1], 0.05, 'theta1 +', label_at=frames[0][:3, 3] + [0.04, -0.07, 0.0])
    for i in (1, 2, 3):
        centre = frames[i][:3, 3]
        curved_arrow(ax, centre + [0, 0.03, 0], frames[i][:3, 2], 0.022, f'theta{i + 1} +',
                     span=1.3 * math.pi, start=-0.5 * math.pi, label_at=centre + [0.0, 0.065, 0.012])
    claw = poses['left_claw_link'][:3, 3]
    ax.text(*(claw + [0.02, 0.03, 0.01]), 'claws close (+)\nboth turn together', color='#9467bd', fontsize=9)
    set_view(ax, (0.05, 0.0, 0.15), 0.16, 22, -58)
    ax.set_title('Arm joints and their positive directions\n'
                 'theta1 turns the arm left (about z0); theta2-theta4 tilt it forward (about the pitch axes)',
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'joints_arm.png'))
    plt.close(fig)


def joints_base(geometry):
    base = geometry['base']
    lx, ly, r = base['half_wheelbase_lx'], base['half_track_ly'], base['wheel_radius']
    width = base['wheel_width']
    fig, ax = plt.subplots(figsize=(9, 8), dpi=120)
    ax.add_patch(Rectangle((-0.09, -0.045), 0.195, 0.09, color='0.3', alpha=0.85))
    ax.add_patch(Rectangle((-0.083, -0.04), 0.1, 0.08, color='0.15', alpha=0.9))
    ax.text(-0.033, 0.0, 'Jetson', color='white', ha='center', va='center', fontsize=9)
    ax.plot(geometry['arm']['base_offset_xyz'][0], 0.0, 'o', color='#ffbf00', ms=14, zorder=3)
    ax.text(geometry['arm']['base_offset_xyz'][0], -0.02, 'arm base', ha='center', fontsize=8, color='w')
    # Roller axes at the ground contact = the wheels' grip directions in the simulation (gazebo.xacro).
    rollers = {'FL': (1, 1, -1), 'FR': (1, -1, 1), 'RL': (-1, 1, 1), 'RR': (-1, -1, -1)}
    formulas = {'FL': 'w_FL = (vx - vy - L wz) / r', 'FR': 'w_FR = (vx + vy + L wz) / r',
                'RL': 'w_RL = (vx + vy - L wz) / r', 'RR': 'w_RR = (vx - vy + L wz) / r'}
    for name, (sx, sy, roll) in rollers.items():
        cx, cy = sx * lx, sy * ly
        ax.add_patch(Rectangle((cx - r, cy - width / 2), 2 * r, width, color='#f28e2b', alpha=0.9))
        for offset in np.linspace(-0.8, 0.8, 5) * r:  # roller axes at 45 degrees
            dx = 0.6 * width / 2
            ax.plot([cx + offset - dx * roll, cx + offset + dx * roll], [cy - dx, cy + dx], color='k', lw=1)
        ax.add_patch(FancyArrowPatch((cx - 0.02, cy + sy * 0.042), (cx + 0.025, cy + sy * 0.042),
                                     arrowstyle='-|>', mutation_scale=14, color='#d62728', lw=2))
        ax.text(cx, cy + sy * 0.058, f'{name}: + rolls forward\n{formulas[name]}', ha='center',
                va='center', fontsize=8.5)
    for (dx, dy), label in (((0.07, 0), 'vx'), ((0, 0.07), 'vy')):
        ax.add_patch(FancyArrowPatch((0, 0), (dx, dy), arrowstyle='-|>', mutation_scale=18, color='#4fa3e0', lw=3,
                                     zorder=6))
        ax.text(dx * 1.15 + 0.004, dy * 1.15, label, color='#4fa3e0', fontsize=12, fontweight='bold', zorder=6)
    ax.add_patch(FancyArrowPatch((0.03, -0.012), (-0.012, 0.03), connectionstyle='arc3,rad=0.6',
                                 arrowstyle='-|>', mutation_scale=16, color='#4fa3e0', lw=2.5, zorder=6))
    ax.text(0.025, 0.025, 'wz', color='#4fa3e0', fontsize=12, fontweight='bold', zorder=6)
    ax.set_aspect('equal')
    ax.set_xlim(-0.16, 0.16)
    ax.set_ylim(-0.16, 0.16)
    ax.set_xlabel('x (forward) [m]')
    ax.set_ylabel('y (left) [m]')
    ax.grid(alpha=0.25)
    ax.set_title('Mecanum base (external system, 3 DOF: vx, vy, wz), top view\n'
                 f'r = {r * 1000:.1f} mm, lx = {lx * 1000:.1f} mm, ly = {ly * 1000:.1f} mm, L = lx + ly; '
                 'black lines = roller axes', fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'joints_base.png'))
    plt.close(fig)


def main():
    geometry = load_geometry()
    k = ArmKinematics.from_geometry(geometry)
    model = load_full_model()
    os.makedirs(OUT, exist_ok=True)
    dh_3d(model, k)
    dh_schematic(k)
    joints_arm(model, k)
    joints_base(geometry)
    print('wrote frames_dh_3d.png, frames_dh_schematic.png, joints_arm.png, joints_base.png')


if __name__ == '__main__':
    main()
