#!/usr/bin/env python3
"""Plot a go_to_goal pose.csv as trajectory and pose/error time series."""

import argparse
import csv
from pathlib import Path


def plot_pose(csv_path, goal_x, goal_y, tolerance=0.25):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    csv_path = Path(csv_path)
    with csv_path.open() as handle:
        rows = [{key: float(value) for key, value in row.items()}
                for row in csv.DictReader(handle)]
    if not rows:
        return
    times = [row['sim_time_s']-rows[0]['sim_time_s'] for row in rows]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    ax = axes[0, 0]
    ax.plot([r['x_m'] for r in rows], [r['y_m'] for r in rows], label='Measured pose')
    ax.scatter(rows[0]['x_m'], rows[0]['y_m'], c='green', label='Start', zorder=3)
    ax.scatter(goal_x, goal_y, c='red', marker='x', label='Goal', zorder=3)
    ax.add_patch(Circle((goal_x, goal_y), tolerance, fill=False, color='red'))
    ax.set(xlabel='x (m)', ylabel='y (m)', title='Trajectory in odom')
    ax.set_aspect('equal', adjustable='datalim')
    ax.legend()
    axes[0, 1].plot(times, [r['x_m'] for r in rows], label='x')
    axes[0, 1].plot(times, [r['y_m'] for r in rows], label='y')
    axes[0, 1].set(ylabel='Position (m)', title='Position')
    axes[0, 1].legend()
    axes[1, 0].plot(times, [r['yaw_rad'] for r in rows], label='/odom pose')
    if 'imu_yaw_rad' in rows[0]:
        axes[1, 0].plot(times, [r['imu_yaw_rad'] for r in rows],
                        linestyle='--', label='/imu control heading')
    axes[1, 0].set(ylabel='Heading (rad)', title='Orientation')
    axes[1, 0].legend()
    axes[1, 1].plot(times, [r['distance_m'] for r in rows], label='Distance')
    axes[1, 1].axhline(tolerance, color='red', linestyle='--', label='Tolerance')
    axes[1, 1].set(ylabel='Goal distance (m)', title='Position error')
    axes[1, 1].legend()
    for ax in axes.flat:
        ax.grid(alpha=0.3)
    for ax in [axes[0, 1], axes[1, 0], axes[1, 1]]:
        ax.set_xlabel('Elapsed simulation time (s)')
    fig.savefig(csv_path.with_name('pose.png'), dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv_path', type=Path)
    parser.add_argument('--goal-x', type=float, default=20.0)
    parser.add_argument('--goal-y', type=float, default=20.0)
    parser.add_argument('--tolerance', type=float, default=0.25)
    args = parser.parse_args()
    plot_pose(args.csv_path, args.goal_x, args.goal_y, args.tolerance)


if __name__ == '__main__':
    main()
