#!/usr/bin/env python3
"""Inverse-kinematics validation with the Jacobian (report section "IK Validation", like HW1/2).

Required trajectory (the picking motion of the application), gripper pointing straight down:
  1. straight line: the tool descends 62 mm from the hover point A to the grasp point
     B on the 30 mm package (20 mm above the floor, fingertips 5 mm above it) in 4 s;
  2. half circle: the tool lifts the package back up to A along a 31 mm radius half
     circle that bows forward, in 6 s.
The path lies in the vertical plane 30 mm to the left of the arm, so all four joints move.

Tool velocity: each segment uses the cubic time scaling s(t) = 3(t/T)^2 - 2(t/T)^3, which
starts and stops at rest:
  line:  p(t) = A + (B - A) s(t),              pdot = (B - A) sdot(t)
  arc:   p(t) = C + R (cos b u + sin b w),      b = pi s(t),
         pdot = R pi sdot(t) (-sin b u + cos b w)
with C = (A + B) / 2, R = |A - B| / 2, u = (B - C) / R, w = forward. The gripper angle stays
at pi (pointing down), so phidot = 0.

Joint velocities: qdot = J_task(q)^-1 [pdot; phidot], integrated with Euler steps
q(k+1) = q(k) + qdot dt (dt = 10 ms), starting from the IK solution at A. Run twice: open
loop as in the homework, and with feedback K (x_desired - x) as the robot uses.

Usage: python3 -I Scripts/ik_validation.py   (source ROS 2 first)
"""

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
from render_robot import draw_robot, load_full_model, set_view  # noqa: E402
from warehouse_robot.arm_kinematics import ArmKinematics, line_path, semicircle_path  # noqa: E402
from warehouse_robot.geometry import ARM_JOINTS, load_geometry  # noqa: E402

OUT = os.path.join(PROJECT, 'Figures')
DT = 0.01
GAIN = 5.0  # 1/s, feedback on the task error for the closed-loop run
PLANE_Y = 0.030
REACH_X = 0.075
GRASP_HEIGHT = 0.020  # tool point above the floor: fingertips (15 mm further) clear it by 5 mm
DESCENT = 0.062


def build_path(k):
    floor = -k.base[2, 3]
    grasp = np.array([REACH_X, PLANE_Y, floor + GRASP_HEIGHT])
    hover = grasp + [0.0, 0.0, DESCENT]
    t1, p1, v1 = line_path(hover, grasp, 4.0, DT)
    t2, p2, v2 = semicircle_path(grasp, hover, [1.0, 0.0, 0.0], 6.0, DT)
    times = np.concatenate([t1, t2 + 4.0])
    positions = np.vstack([p1, p2])
    velocities = np.vstack([v1, v2])
    phi = np.full((len(times), 1), math.pi)
    reference = np.hstack([positions, phi])
    task_velocity = np.hstack([velocities, np.zeros((len(times), 1))])
    return times, reference, task_velocity, hover, grasp


def main():
    geometry = load_geometry()
    k = ArmKinematics.from_geometry(geometry)
    times, reference, task_velocity, hover, grasp = build_path(k)
    q0 = k.analytic_ik(*hover, math.pi)
    runs = {}
    for name, gain in (('open loop (homework)', 0.0), (f'with feedback K = {GAIN:g}/s', GAIN)):
        angles, rates = k.resolved_rate(q0, task_velocity, DT, gain=gain, task_reference=reference)
        drawn = np.array([k.task(q) for q in angles[1:]])
        error = np.linalg.norm(drawn[:, :3] - reference[:, :3], axis=1)
        runs[name] = dict(angles=angles, rates=rates, drawn=drawn, error=error)
    closed = runs[f'with feedback K = {GAIN:g}/s']
    within = all(k.within_limits(q) for q in closed['angles'])
    os.makedirs(OUT, exist_ok=True)

    # 1. 3D view: robot at the start, desired path and the path the tool drew
    model = load_full_model()
    to_robot = lambda p: p + k.base[:3, 3]  # noqa: E731  (frame 0 -> robot frame, no rotation)
    fig = plt.figure(figsize=(9, 8), dpi=120)
    ax = fig.add_subplot(projection='3d')
    draw_robot(ax, model, dict(zip(ARM_JOINTS, q0)), max_triangles=4000, alpha=0.35)
    ax.plot(*to_robot(reference[:, :3]).T, '--', color='k', lw=1.5, label='desired path')
    ax.plot(*to_robot(closed['drawn'][:, :3]).T, color='#d62728', lw=2.5, label='path drawn by the tool')
    for idx in np.linspace(0, len(closed['angles']) - 1, 7).astype(int):
        pts = np.array([to_robot(t[:3, 3]) for t in k.frames(closed['angles'][idx])])
        ax.plot(*pts.T, '-o', color='#1f77b4', lw=1, ms=3, alpha=0.6)
    ax.scatter(*to_robot(hover), color='g', s=40)
    ax.text(*to_robot(hover) + [0.01, 0, 0.01], 'A (start/end)', fontsize=9)
    ax.scatter(*to_robot(grasp), color='orange', s=40)
    ax.text(*to_robot(grasp) + [0.01, 0, -0.015], 'B (package)', fontsize=9)
    set_view(ax, (0.09, 0.02, 0.09), 0.12, 15, -55)
    ax.legend(loc='upper left')
    ax.set_title('IK validation: straight descent onto the package, then a half-circle lift\n'
                 '(robot frame; blue = arm at 7 instants)', fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'ik_path_3d.png'))
    plt.close(fig)

    # 2. The plane of the path: desired vs drawn
    fig, ax = plt.subplots(figsize=(7.5, 6.5), dpi=120)
    floor = -k.base[2, 3]
    ax.axhline(floor * 1000, color='#8c6d46', lw=2)
    ax.text(REACH_X * 1000 - 25, floor * 1000 + 2, 'floor', color='#8c6d46')
    ax.add_patch(plt.Rectangle(((REACH_X - 0.015) * 1000, floor * 1000), 30, 30, color='#e15759', alpha=0.25))
    ax.text((REACH_X - 0.013) * 1000, (floor + 0.032) * 1000, 'package', color='#e15759', fontsize=8)
    ax.plot(reference[:, 0] * 1000, reference[:, 2] * 1000, '--', color='k', lw=1.5, label='desired')
    styles = {'open loop (homework)': dict(color='#1f77b4', lw=2), f'with feedback K = {GAIN:g}/s':
              dict(color='#d62728', lw=1.5, ls=(0, (4, 2)))}
    for name, run in runs.items():
        ax.plot(run['drawn'][:, 0] * 1000, run['drawn'][:, 2] * 1000, label=f'drawn, {name}', **styles[name])
    ax.annotate('A', (hover[0] * 1000, hover[2] * 1000), xytext=(-15, 5), textcoords='offset points')
    ax.annotate('B', (grasp[0] * 1000, grasp[2] * 1000), xytext=(-15, -12), textcoords='offset points')
    ax.annotate('', xy=(REACH_X * 1000, (grasp[2] + 0.02) * 1000), xytext=(REACH_X * 1000, (hover[2] - 0.01) * 1000),
                arrowprops=dict(arrowstyle='->', color='0.4'))
    ax.set_aspect('equal')
    ax.grid(alpha=0.3)
    ax.set_xlabel('x0 (forward from the arm base) [mm]')
    ax.set_ylabel('z0 (height above the arm base) [mm]')
    ax.set_title(f'Tool path in the plane y0 = {PLANE_Y * 1000:.0f} mm', fontsize=11)
    ax.legend(loc='upper right', fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'ik_path_plane.png'))
    plt.close(fig)

    # 3. Errors
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=120)
    for name, run in runs.items():
        ax.plot(times, run['error'] * 1000, label=name, color=styles[name]['color'])
    ax.axvline(4.0, color='0.6', ls=':')
    ax.text(4.05, ax.get_ylim()[1] * 0.9, 'line -> arc', color='0.4', fontsize=8)
    ax.set_xlabel('time [s]')
    ax.set_ylabel('|drawn - desired| [mm]')
    ax.set_yscale('log')
    ax.grid(alpha=0.3, which='both')
    ax.legend()
    ax.set_title('Tool position error along the path', fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'ik_errors.png'))
    plt.close(fig)

    # 4. Joint angles and velocities
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 6.5), dpi=120, sharex=True)
    names = ['theta1', 'theta2', 'theta3', 'theta4']
    for i, n in enumerate(names):
        top.plot(np.concatenate([[0], times + DT]), np.degrees(closed['angles'][:, i]), label=n)
        bottom.plot(times, np.degrees(closed['rates'][:, i]), label=n)
    top.set_ylabel('joint angle [deg]')
    bottom.set_ylabel('joint velocity [deg/s]')
    bottom.set_xlabel('time [s]')
    for a in (top, bottom):
        a.grid(alpha=0.3)
        a.axvline(4.0, color='0.6', ls=':')
    top.legend(ncol=4, fontsize=8)
    top.set_title('Joint angles from qdot = J^-1 xdot (with feedback)', fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'ik_joints.png'))
    plt.close(fig)

    np.savetxt(os.path.join(OUT, 'ik_trajectory.csv'),
               np.column_stack([np.concatenate([[0], times + DT]), closed['angles']]),
               delimiter=',', header='t,arm_joint_1,arm_joint_2,arm_joint_3,arm_joint_4', comments='', fmt='%.6f')

    lines = [__doc__.split('Usage:')[0].strip(), '',
             f'Hover point A (frame 0): {np.round(hover * 1000, 1).tolist()} mm; grasp point B: '
             f'{np.round(grasp * 1000, 1).tolist()} mm',
             f'Start joint angles (closed-form IK at A): {np.round(np.degrees(q0), 2).tolist()} deg',
             f'{len(times)} steps of {DT * 1000:.0f} ms', '']
    for name, run in runs.items():
        lines.append(f'{name}: max error {run["error"].max() * 1000:.3f} mm, mean {run["error"].mean() * 1000:.3f} mm, '
                     f'error back at A {run["error"][-1] * 1000:.3f} mm, max gripper-angle error '
                     f'{np.degrees(np.abs(run["drawn"][:, 3] - math.pi).max()):.4f} deg')
    sin3 = min(abs(math.sin(q[2])) for q in closed['angles'])
    reach = min(math.hypot(*k.forward(q)[:2, 3]) for q in closed['angles'])
    lines.append(f'Joint limits respected: {within}. Distance from singular poses '
                 f'(det J_task = a2 a3 r sin(theta3)): smallest sin(theta3) = {sin3:.2f}, '
                 f'smallest horizontal reach r = {reach * 1000:.0f} mm')
    lines.append(f'Peak joint speed {np.degrees(np.abs(closed["rates"]).max()):.1f} deg/s')
    text = '\n'.join(lines)
    with open(os.path.join(OUT, 'ik_validation.txt'), 'w') as handle:
        handle.write(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
