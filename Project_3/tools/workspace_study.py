#!/usr/bin/env python3
"""Workspace study of the MasterPi arm for the report (topic 11), from the kinematics the robot runs.

Samples the four arm joints on a grid, puts the tool point (Project 2's DH model, frame 4 = 15 mm
behind the fingertips) in the robot frame (base_footprint: floor under the chassis centre), and
compares two joint ranges:
  - the CAD/URDF model's limits (Project 2, Gazebo): theta1 +-90 deg, theta2-4 +-120 deg;
  - the real servos: +-83 deg end to end (500-2500 us, ~166 deg), +-78 deg used by the mission.
Points inside the chassis (x < 0.12 m and z < 0.145 m, the mission's keep-out box) or below the
floor are dropped. Also reports how steeply the gripper can come down onto a shelf of each height
(the room mission's own planner).

    python3 tools/workspace_study.py [output.png]      (default: Project_3/Figures/workspace.png)
"""
import math
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'ros', 'warehouse_robot'))
from warehouse_robot.arm_kinematics import ArmKinematics  # noqa: E402
from warehouse_robot.geometry import load_geometry  # noqa: E402

CHASSIS = (0.12, 0.145)


def planar_points(kin, limit_deg, step_deg=3.0):
    """Tool points (x, z) in the robot frame with theta1 = 0, and the gripper angle (deg from up)."""
    g = np.radians(np.arange(-limit_deg, limit_deg + 1e-9, step_deg))
    q2, q3, q4 = np.meshgrid(g, g, g, indexing='ij')
    a2, a3, a4, d1 = kin.a2, kin.a3, kin.a4, kin.d1
    r = a2 * np.sin(q2) + a3 * np.sin(q2 + q3) + a4 * np.sin(q2 + q3 + q4)
    z = d1 + a2 * np.cos(q2) + a3 * np.cos(q2 + q3) + a4 * np.cos(q2 + q3 + q4)
    x, z = kin.base[0, 3] + r.ravel(), kin.base[2, 3] + z.ravel()
    phi = np.degrees((q2 + q3 + q4).ravel())
    keep = (z >= 0.0) & ~((x < CHASSIS[0]) & (z < CHASSIS[1]))
    return x[keep], z[keep], phi[keep]


def envelope(x, z, bins=80):
    """Outline of a point cloud: min and max z per x bin."""
    edges = np.linspace(x.min(), x.max(), bins + 1)
    centres, lo, hi = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (x >= a) & (x < b)
        if m.any():
            centres.append((a + b) / 2)
            lo.append(z[m].min())
            hi.append(z[m].max())
    return np.array(centres), np.array(lo), np.array(hi)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'Figures', 'workspace.png')
    geometry = load_geometry()
    kin = ArmKinematics.from_geometry(geometry)
    base_x, base_z = kin.base[0, 3], kin.base[2, 3]
    cases = [('CAD/URDF limits (+-120 deg)', 120.0, '#9aa5b1'), ('real servos, +-78 deg (mission)', 78.0, '#2a6fdb')]
    fig, (side, top) = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={'width_ratios': [1.25, 1]})
    lines = ['Workspace study (tool point = frame 4, robot frame; theta1 = 0 for the side view)']
    for name, limit, colour in cases:
        x, z, phi = planar_points(kin, limit)
        cx, lo, hi = envelope(x, z)
        side.fill_between(cx, lo, hi, color=colour, alpha=0.35 if limit > 100 else 0.55, label=name, lw=0)
        reach = np.hypot(x - base_x, z - (base_z + kin.d1))
        floor = x[z <= 0.03]
        lines.append('%s: x %.0f..%.0f mm, z %.0f..%.0f mm, max reach from the shoulder %.0f mm; '
                     'tool within 3 cm of the floor for x %.0f..%.0f mm' % (
                         name, x.min() * 1000, x.max() * 1000, z.min() * 1000, z.max() * 1000, reach.max() * 1000,
                         floor.min() * 1000 if floor.size else math.nan, floor.max() * 1000 if floor.size else math.nan))
        # top view: the farthest horizontal reach, swept over theta1
        r_max = x.max() - base_x
        t = np.radians(np.linspace(-min(limit, 90.0), min(limit, 90.0), 181))
        top.plot(base_x + r_max * np.cos(t), r_max * np.sin(t), color=colour, lw=2, label=name)
        top.fill(np.r_[base_x, base_x + r_max * np.cos(t), base_x], np.r_[0, r_max * np.sin(t), 0], color=colour,
                 alpha=0.12)
    # the robot and the task
    side.add_patch(plt.Rectangle((-0.12, 0.0), 0.24, 0.10, color='#444', alpha=0.8, label='chassis'))
    side.plot([base_x], [base_z], 'ko')
    side.annotate('arm base', (base_x, base_z), (base_x - 0.09, base_z + 0.04), arrowprops={'arrowstyle': '->'})
    for h, label in ((0.1143, 'place box top 4.5 in'), (0.0889, 'source box top 3.5 in')):
        side.axhline(h, color='#c2410c', ls='--', lw=1)
        side.text(0.30, h + 0.004, label, color='#c2410c', ha='right', fontsize=8)
    side.plot([0.15], [0.021], 's', color='#16a34a', ms=8, label='floor grasp (mission pick_x, grasp_z)')
    side.set(xlabel='x, forward [m]', ylabel='z, up [m]', title='Side view: where the tool point can be',
             xlim=(-0.15, 0.32), ylim=(-0.01, 0.36), aspect='equal')
    side.axhline(0, color='k', lw=0.8)
    side.legend(fontsize=8, loc='upper left')
    top.add_patch(plt.Rectangle((-0.11, -0.095), 0.22, 0.19, color='#444', alpha=0.8))
    top.plot([base_x], [0], 'ko')
    top.set(xlabel='x, forward [m]', ylabel='y, left [m]', title='Top view: farthest reach over the base joint',
            xlim=(-0.15, 0.32), ylim=(-0.27, 0.27), aspect='equal')
    top.legend(fontsize=8, loc='lower left')
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out, dpi=150)
    # gripper angle onto a shelf, from the mission's planner
    try:
        sys.path.insert(0, HERE)
        from shelf_reach import INCH, Planner
        planner = Planner(78.0)
        lines.append('Steepest grasp onto a shelf (mission planner, +-78 deg, cube 1.5 in back from the edge):')
        for h in (3.5, 4.0, 5.0, 6.0):
            plan = planner.plan_shelf_pick(1.5 * INCH + 0.0165 - 0.003, h * INCH)
            lines.append('  %.1f in shelf: gripper %s' % (h, 'out of reach' if plan is None else
                                                           '%.0f deg below level' % (math.degrees(plan[2]) - 90)))
    except Exception as error:      # needs ROS 2 Python (the planner lives in the mission node)
        lines.append('(shelf table skipped: %s)' % error)
    text = '\n'.join(lines)
    with open(os.path.splitext(out)[0] + '.txt', 'w') as handle:
        handle.write(text + '\n')
    print(text)
    print('figure: %s' % os.path.abspath(out))


if __name__ == '__main__':
    main()
