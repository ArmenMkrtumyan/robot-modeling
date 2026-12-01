#!/usr/bin/env python3
"""Plots of a mission run recorded by the mission node (~/.ros/warehouse_runs/<time>/).

  Figures/mission_trajectory.png  the robot path over the warehouse cell: Gazebo ground truth
                                  vs wheel odometry, with the pick and place events
  Figures/mission_tool_paths.png  every straight-line tool move (Jacobian IK) as planned vs
                                  as executed in Gazebo (FK of the measured joint angles)
  Figures/mission_summary.txt     the numbers behind both
  Figures/mission_decisions.png   the wrist camera at the two decisions: which box next (shelf A)
                                  and which slot (shelf B)
  Figures/warehouse_wrist_camera_*.png  the wrist camera snapshots the mission saved

Usage: python3 -I Scripts/plot_run.py [run folder]   (default: the latest run)
"""

import csv
import glob
import json
import math
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PROJECT, 'Package', 'warehouse_robot'))
from warehouse_robot.arm_kinematics import ArmKinematics  # noqa: E402
from warehouse_robot.geometry import load_geometry  # noqa: E402

OUT = os.path.join(PROJECT, 'Figures')
COLOURS = {'red': '#d62728', 'green': '#2ca02c', 'blue': '#1f77b4'}


def read_csv(path):
    with open(path) as handle:
        rows = list(csv.reader(handle))
    return rows[0], np.array(rows[1:], dtype=float)


def warehouse_background(ax, layout):
    w, l = layout['cell']['size']
    ax.add_patch(Rectangle((0, 0), w, l, fill=False, lw=2.5))
    for name, shelf in layout['shelves'].items():
        (x0, x1), (y0, y1) = shelf['x'], shelf['y']
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, color='#dd7a1f', alpha=0.5, ec='0.4'))
        ax.text((x0 + x1) / 2, y1 + 0.07, f'shelf {name}', ha='center', fontsize=8)
    for colour, (x, y) in layout['packages'].items():
        ax.add_patch(Rectangle((x - 0.015, y - 0.015), 0.03, 0.03, color=COLOURS[colour], alpha=0.5))
    slots = layout['slots'].values() if isinstance(layout['slots'], dict) else layout['slots']
    for i, (x, y) in enumerate(slots):
        ax.add_patch(Rectangle((x - 0.03, y - 0.03), 0.06, 0.06, fill=False, ec='0.35', lw=1.2))
        ax.text(x + 0.045, y, str(i + 1), fontsize=6, va='center')
    for colour, (x, y) in layout.get('already_stored', {}).items():
        ax.add_patch(Rectangle((x - 0.015, y - 0.015), 0.03, 0.03, color=COLOURS[colour], alpha=0.5, hatch='///'))


def main():
    runs = sorted(glob.glob(os.path.expanduser('~/.ros/warehouse_runs/*/')))
    run = sys.argv[1] if len(sys.argv) > 1 else runs[-1]
    _, pose = read_csv(os.path.join(run, 'pose.csv'))
    _, arm = read_csv(os.path.join(run, 'arm.csv'))
    with open(os.path.join(run, 'events.json')) as handle:
        log = json.load(handle)
    layout = log['layout']
    kin = ArmKinematics.from_geometry(load_geometry())
    lines = [f'Run {os.path.basename(os.path.normpath(run))}: {pose[-1, 0] - pose[0, 0]:.0f} s simulated']

    # 1. Base trajectory
    fig, ax = plt.subplots(figsize=(7.5, 6.5), dpi=120)
    warehouse_background(ax, layout)
    ax.plot(pose[:, 4], pose[:, 5], color='k', lw=1.8, label='true path (Gazebo)')
    ax.plot(pose[:, 1], pose[:, 2], color='#ff7f0e', lw=1.2, ls='--', label='wheel odometry')
    for event in log['events']:
        if event['event'].startswith(('picked', 'placed', 'holding', 'stored')):
            i = np.searchsorted(pose[:, 0], event['t'])
            i = min(i, len(pose) - 1)
            colour = event['event'].split()[2]
            ax.plot(pose[i, 4], pose[i, 5], 'o' if event['event'].startswith(('picked', 'holding')) else 's',
                    color=COLOURS.get(colour, 'k'), ms=7, mec='k')
    ax.plot(*pose[0, 4:6], '^', color='#ff7f0e', ms=10, mec='k', label='start')
    ax.set_aspect('equal')
    ax.set_xlim(-0.1, layout['cell']['size'][0] + 0.1)
    ax.set_ylim(-0.1, layout['cell']['size'][1] + 0.1)
    ax.grid(alpha=0.3)
    ax.legend(loc='lower right', fontsize=8)
    ax.set_xlabel('x [m] (east)')
    ax.set_ylabel('y [m] (north)')
    ax.set_title(f'Mission path in the warehouse cell\nrobot position at each pick (circles) and placement (squares)',
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'mission_trajectory.png'))
    plt.close(fig)
    drift = np.hypot(pose[:, 1] - pose[:, 4], pose[:, 2] - pose[:, 5])
    lines.append(f'Wheel odometry vs ground truth: mean {drift.mean() * 100:.1f} cm, final {drift[-1] * 100:.1f} cm '
                 f'(mecanum slip accumulates; picks use the wrist camera, so they are not affected)')

    # 2. Tool paths: planned vs executed
    segments = log['tool_paths']
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=120)
    for segment in segments:
        planned = np.array(segment['planned_tool_base'])
        t_plan = segment['t0'] + np.arange(1, len(planned) + 1) * segment['dt']
        mask = (arm[:, 0] >= segment['t0']) & (arm[:, 0] <= t_plan[-1])  # the next move starts right after
        if mask.sum() < 3:
            continue
        actual = np.array([(kin.base @ kin.forward(q))[:3, 3] for q in arm[mask, 1:5]])
        t_actual = arm[mask, 0]
        desired = np.column_stack([np.interp(t_actual, t_plan, planned[:, i]) for i in range(3)])
        error = np.linalg.norm(actual - desired, axis=1)
        settled = error[t_actual >= t_plan[-1]]
        colour = COLOURS.get(segment['label'].split()[1].rstrip(':'), 'k')
        axes[0].plot(t_plan - segment['t0'], planned[:, 2] * 1000, '--', color=colour, lw=1)
        axes[0].plot(t_actual - segment['t0'], actual[:, 2] * 1000, color=colour, lw=1.6, alpha=0.8)
        axes[1].plot(t_actual - segment['t0'], error * 1000, color=colour, lw=1.2, alpha=0.8)
        lines.append(f'{segment["label"]:24s}: max tracking error {error.max() * 1000:5.2f} mm, '
                     f'at the end {settled[-1] * 1000 if len(settled) else error[-1] * 1000:5.2f} mm')
    axes[0].set_xlabel('time from the start of the move [s]')
    axes[0].set_ylabel('tool height above the floor [mm]')
    axes[0].set_title('Straight-line tool moves: planned (dashed) vs executed in Gazebo', fontsize=10)
    axes[1].set_xlabel('time from the start of the move [s]')
    axes[1].set_ylabel('|executed - planned| [mm]')
    axes[1].set_title('Tool tracking error (colour = package)', fontsize=10)
    for a in axes:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'mission_tool_paths.png'))
    plt.close(fig)

    camera_figures(run)

    lines.append('Events:')
    lines += [f'  {e["t"] - pose[0, 0]:7.1f} s  {e["event"]}' for e in log['events']]
    text = '\n'.join(lines)
    with open(os.path.join(OUT, 'mission_summary.txt'), 'w') as handle:
        handle.write(text + '\n')
    print(text)


def camera_figures(run):
    """Copy the run's wrist camera snapshots and put the two decisions side by side."""
    import shutil
    for old in glob.glob(os.path.join(OUT, 'warehouse_wrist_camera_*.png')):
        os.remove(old)
    snapshots = sorted(glob.glob(os.path.join(run, 'wrist_camera_*.png')))
    for path in snapshots:
        shutil.copy(path, os.path.join(OUT, 'warehouse_' + os.path.basename(path)))
    shelf_a = os.path.join(run, 'wrist_camera_shelf_A.png')
    shelf_b = [p for p in snapshots if 'shelf_B_before' in p]
    if not os.path.exists(shelf_a) or not shelf_b:
        return
    panels = [(shelf_a, 'Which box next? The wrist camera finds the boxes on shelf A;\n'
                        'the robot fetches the nearest one on the pick list'),
              (max(shelf_b, key=os.path.getmtime), 'Which slot? At shelf B the camera sees which slots are taken;\n'
                                                   'the box goes into the first free one')]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=120)
    for ax, (path, title) in zip(axes, panels):
        ax.imshow(plt.imread(path))
        ax.set_title(title, fontsize=9)
        ax.axis('off')
    fig.suptitle('What the robot decides from its camera', fontsize=11, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(os.path.join(OUT, 'mission_decisions.png'))
    plt.close(fig)


if __name__ == '__main__':
    main()
