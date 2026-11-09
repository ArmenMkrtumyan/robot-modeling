"""Shared CAD steering geometry and access to the existing ros2_control interfaces."""

from dataclasses import dataclass
import math
import time
import xml.etree.ElementTree as ET


WHEEL_JOINTS = ('left_Fwheel_joint', 'right_Fwheel_joint',
                'left_Bwheel_joint', 'right_Bwheel_joint')
STEERING_JOINTS = ('left_Fknuckle_joint', 'right_Fknuckle_joint')
COMMAND_RATE = 20.0


@dataclass(frozen=True)
class SteeringGeometry:
    """CAD dimensions and direct position commands for two independent knuckles."""

    wheelbase: float
    track: float
    joint_limit: float

    @classmethod
    def from_urdf(cls, path):
        root = ET.parse(path).getroot()
        joints = {joint.get('name'): joint for joint in root.findall('joint')}
        selected = [joints[name] for name in (*STEERING_JOINTS, *WHEEL_JOINTS[2:])]
        if any(joint.find('parent').get('link') != 'base_link' for joint in selected):
            raise ValueError('Teleop expects steering and rear wheel joints on base_link.')
        origins = [[float(v) for v in joint.find('origin').get('xyz').split()]
                   for joint in selected]
        left, right, rear_left, rear_right = origins
        wheelbase = (left[0] + right[0] - rear_left[0] - rear_right[0]) / 2
        track = left[1] - right[1]
        bounds = [float(joint.find('limit').get(name))
                  for joint in selected[:2] for name in ('lower', 'upper')]
        if not (bounds[0] < 0 < bounds[1] and bounds[2] < 0 < bounds[3]):
            raise ValueError('Steering limits must allow movement on both sides of zero.')
        geometry = cls(wheelbase, track, min(abs(value) for value in bounds))
        if (not all(math.isfinite(v) and v > 0 for v in
                    (geometry.wheelbase, geometry.track, geometry.joint_limit))
                or geometry.joint_limit >= math.pi / 2):
            raise ValueError('Invalid steering geometry or joint limits in the model.')
        return geometry

    def joint_angles(self, left_angle, right_angle):
        """Map separately requested physical wheel angles to bounded CAD positions."""
        if not all(math.isfinite(value) for value in (left_angle, right_angle)):
            raise ValueError('Front steering angles must be finite.')
        left = max(-self.joint_limit, min(self.joint_limit, left_angle))
        right = max(-self.joint_limit, min(self.joint_limit, right_angle))
        # The CAD right knuckle has the opposite Z axis to the left knuckle.
        return left, -right


def controller_orders(path):
    import yaml
    config = yaml.safe_load(path.read_text())
    orders = []
    for controller, expected in [('velocity_controller', WHEEL_JOINTS),
                                 ('position_controller', STEERING_JOINTS)]:
        names = config[controller]['ros__parameters']['joints']
        if len(names) != len(expected) or set(names) != set(expected):
            raise ValueError(f'{controller} must command exactly {expected}; found {names}.')
        orders.append(names)
    return orders


def wait_for_controllers(node, client, publishers, timeout):
    import rclpy
    from controller_manager_msgs.srv import ListControllers
    deadline = time.monotonic() + timeout
    required = {'velocity_controller', 'position_controller', 'joint_state_broadcaster'}
    while time.monotonic() < deadline and rclpy.ok():
        if not client.wait_for_service(timeout_sec=0.1):
            continue
        future = client.call_async(ListControllers.Request())
        response_deadline = min(deadline, time.monotonic() + 2)
        while not future.done() and time.monotonic() < response_deadline and rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.05)
        if not future.done():
            future.cancel()
            continue
        response = future.result()
        active = {item.name for item in response.controller if item.state == 'active'}
        if required <= active and all(pub.get_subscription_count() for pub in publishers):
            return
        time.sleep(0.1)
    raise RuntimeError('Controllers are not ready. Launch car debug.launch.py paused:=false '
                       'in another terminal, then retry the command node.')
