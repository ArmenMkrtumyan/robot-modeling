#!/usr/bin/env python3
"""Render the robot's meshes at given joint values with matplotlib (no ROS needed).

Example:
  python3 -I Scripts/render_robot.py --pose arm_joint_2=0.6 arm_joint_3=0.9 --out pose.png
"""

import argparse
import functools
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from urdf_tools import UrdfModel, apply, read_stl  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PACKAGE_DIR = os.path.normpath(os.path.join(HERE, '..', 'Package', 'warehouse_robot'))
CORE_URDF = os.path.join(PACKAGE_DIR, 'urdf', 'warehouse_robot_core.urdf.xacro')
LIGHT = np.array([0.4, -0.5, 0.75]) / np.linalg.norm([0.4, -0.5, 0.75])


@functools.lru_cache(maxsize=None)
def mesh_triangles(filename, max_triangles):
    triangles = read_stl(os.path.join(PACKAGE_DIR, 'meshes', os.path.basename(filename))).reshape(-1, 3, 3)
    if len(triangles) > max_triangles:  # the mecanum wheels have 46k triangles each
        keep = np.random.default_rng(0).choice(len(triangles), max_triangles, replace=False)
        triangles = triangles[np.sort(keep)]
    return triangles


def load_model(path=CORE_URDF):
    return UrdfModel.from_file(path)


def load_full_model():
    """The complete robot, expanded with the xacro tool.

    Needs the ROS environment sourced (for xacro and $(find warehouse_robot));
    falls back to the generated core model."""
    import shutil
    import subprocess
    top = os.path.join(PACKAGE_DIR, 'urdf', 'warehouse_robot.urdf.xacro')
    if shutil.which('xacro'):
        result = subprocess.run(['xacro', top], capture_output=True, text=True)
        if result.returncode == 0:
            return UrdfModel(result.stdout)
        print('xacro failed, using the core model:', result.stderr.strip()[:200])
    return load_model()


def draw_robot(ax, model, positions, base_pose=None, max_triangles=4000, alpha=1.0,
               frames=(), frame_length=0.03):
    """Draw every mesh; return the posed link transforms."""
    poses = model.link_transforms(positions)
    if base_pose is not None:
        poses = {name: base_pose @ pose for name, pose in poses.items()}
    for link, data in model.links.items():
        for visual in data['visuals']:
            if not visual['mesh']:
                continue
            triangles = mesh_triangles(visual['mesh'], max_triangles)
            world = apply(poses[link] @ visual['origin'], triangles.reshape(-1, 3)).reshape(-1, 3, 3)
            normals = np.cross(world[:, 1] - world[:, 0], world[:, 2] - world[:, 0])
            normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
            shade = 0.45 + 0.55 * np.abs(normals @ LIGHT)
            rgba = visual['rgba'] if visual['rgba'] is not None else np.array([0.7, 0.7, 0.7, 1])
            colors = np.clip(rgba[None, :3] * shade[:, None], 0, 1)
            ax.add_collection3d(Poly3DCollection(
                world, facecolors=np.column_stack([colors, np.full(len(colors), alpha)]),
                edgecolors='none', linewidths=0))
    for name in frames:
        draw_frame(ax, poses[name], frame_length, name)
    return poses


def draw_frame(ax, pose, length=0.03, label=None, width=2.0):
    origin = pose[:3, 3]
    for column, color in zip(range(3), ('#d62728', '#2ca02c', '#1f77b4')):
        tip = origin + length * pose[:3, column]
        ax.plot(*zip(origin, tip), color=color, linewidth=width)
    if label:
        ax.text(*(origin + 0.006), label, fontsize=7)


def set_view(ax, centre, half_size, elev=18, azim=-60):
    for setter, c in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), centre):
        setter(c - half_size, c + half_size)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=elev, azim=azim)
    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')
    ax.set_zlabel('z [m]')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--pose', nargs='*', default=[], help='joint=value pairs in rad')
    parser.add_argument('--frames', nargs='*', default=[], help='link frames to draw')
    parser.add_argument('--azim', type=float, default=-60)
    parser.add_argument('--elev', type=float, default=18)
    parser.add_argument('--out', required=True)
    parser.add_argument('--title', help='figure title (default: the pose)')
    args = parser.parse_args()
    positions = {k: float(v) for k, v in (item.split('=') for item in args.pose)}
    model = load_model()
    fig = plt.figure(figsize=(6, 6), dpi=120)
    ax = fig.add_subplot(projection='3d')
    draw_robot(ax, model, positions, frames=args.frames)
    set_view(ax, (0.03, 0.0, 0.14), 0.16, args.elev, args.azim)
    ax.set_title(args.title or ', '.join(args.pose) or 'zero pose')
    fig.tight_layout()
    fig.savefig(args.out)


if __name__ == '__main__':
    main()
