"""Access to the measured robot geometry and the named arm poses (YAML in config/)."""

import math
import os

import yaml

PACKAGE = 'warehouse_robot'
ARM_JOINTS = ('arm_joint_1', 'arm_joint_2', 'arm_joint_3', 'arm_joint_4')
CLAW_JOINTS = ('left_claw_joint', 'right_claw_joint')
WHEEL_JOINTS = ('wheel_fl_joint', 'wheel_fr_joint', 'wheel_rl_joint', 'wheel_rr_joint')


def config_path(name):
    """Prefer the source tree next to this module; fall back to the installed share folder."""
    source = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'config', name)
    if os.path.isfile(source):
        return os.path.normpath(source)
    from ament_index_python.packages import get_package_share_directory
    return os.path.join(get_package_share_directory(PACKAGE), 'config', name)


def load_config(name):
    with open(config_path(name), encoding='utf-8') as handle:
        return yaml.safe_load(handle)


def load_geometry():
    """Dimensions measured from the CAD by Scripts/rectify_urdf.py."""
    return load_config('robot_geometry.yaml')


def load_poses():
    """Named poses as {name: (arm angles in rad, claw angle in rad)}."""
    poses = {}
    for name, pose in load_config('poses.yaml').items():
        poses[name] = ([math.radians(v) for v in pose['arm_deg']], float(pose.get('gripper', 0.0)))
    return poses
