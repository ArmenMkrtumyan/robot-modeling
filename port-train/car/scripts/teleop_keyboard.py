#!/usr/bin/env python3
"""Drive the car's existing wheel and steering controllers from a terminal."""

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import math
from pathlib import Path
import select
import signal
import sys
import termios
import time
import tty

from car_control import (COMMAND_RATE, controller_orders, STEERING_JOINTS,
                         SteeringGeometry, wait_for_controllers, WHEEL_JOINTS)


@dataclass
class DriveState:
    geometry: SteeringGeometry
    speed_step: float = 0.5
    max_speed: float = 3.0
    steering_step: float = 0.05
    max_steering: float = 0.5
    speed: float = 0.0
    steering: float = 0.0

    def __post_init__(self):
        self.max_steering = min(self.max_steering, self.geometry.joint_limit)

    def stop(self):
        self.speed = self.steering = 0.0

    def handle_key(self, key):
        key = key.lower()
        if key in ('\x1b', '\x03'):
            self.stop()
            return False
        if key in ('q', ' '):
            self.stop()
        elif key == 'w':
            self.speed = min(self.max_speed, self.speed + self.speed_step)
        elif key == 's':
            self.speed = max(-self.max_speed, self.speed - self.speed_step)
        elif key == 'a':
            self.steering = min(self.max_steering, self.steering + self.steering_step)
        elif key == 'd':
            self.steering = max(-self.max_steering, self.steering - self.steering_step)
        elif key == 'x':
            self.steering = 0.0
        return True

    def commands(self, wheel_order=WHEEL_JOINTS, steering_order=STEERING_JOINTS):
        angles = dict(zip(STEERING_JOINTS, self.geometry.joint_angles(
            self.steering, self.steering)))
        # All four wheel axes use the same positive-forward sign in this CAD model.
        wheels = dict.fromkeys(WHEEL_JOINTS, self.speed)
        return [wheels[name] for name in wheel_order], [angles[name] for name in steering_order]


@contextmanager
def terminal_input(stream):
    descriptor = stream.fileno()
    settings = termios.tcgetattr(descriptor)
    try:
        tty.setcbreak(descriptor)
        yield descriptor
    finally:
        termios.tcsetattr(descriptor, termios.TCSADRAIN, settings)


def read_key(descriptor, timeout):
    import os
    if not select.select([descriptor], [], [], timeout)[0]:
        return ''
    key = os.read(descriptor, 1)
    if not key:
        raise EOFError('Keyboard terminal closed.')
    if key == b'\x1b' and select.select([descriptor], [], [], 0.03)[0]:
        following = os.read(descriptor, 1)
        if following in (b'[', b'O'):
            # Consume terminal arrow/function-key sequences without treating ESC as quit.
            while select.select([descriptor], [], [], 0.03)[0]:
                part = os.read(descriptor, 1)
                if not part or 0x40 <= part[0] <= 0x7e:
                    break
            return ''
    return key.decode('ascii', errors='ignore')


def keyboard_loop(stream, state, publish, spin=lambda: None, running=lambda: True,
                  output=None):
    """Use wall time so stop commands still work while simulation time is paused."""
    output = output or sys.stdout
    previous = None
    try:
        with terminal_input(stream) as descriptor:
            while running():
                spin()
                if not state.handle_key(read_key(descriptor, 1 / COMMAND_RATE)):
                    break
                publish(state)
                current = (state.speed, state.steering)
                if current != previous:
                    left, right = state.geometry.joint_angles(state.steering, state.steering)
                    print(f'\rWheel speed {state.speed:+.2f} rad/s | '
                          f'Steering {state.steering:+.2f} rad | '
                          f'Joints [{left:+.3f}, {right:+.3f}]    ',
                          end='', file=output, flush=True)
                    previous = current
    finally:
        state.stop()
        # Repeat the zero command briefly before publishers are destroyed.
        for _ in range(6):
            publish(state)
            spin()
            time.sleep(1 / COMMAND_RATE)


def positive_number(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError('Use a positive, finite number.')
    return number


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--speed-step', type=positive_number, default=0.5,
                        help='Wheel angular speed increment in rad/s (default: 0.5).')
    parser.add_argument('--max-speed', type=positive_number, default=3.0,
                        help='Wheel angular speed bound in rad/s (default: 3.0).')
    parser.add_argument('--steering-step', type=positive_number, default=0.05,
                        help='Front-wheel steering increment in rad (default: 0.05).')
    parser.add_argument('--max-steering', type=positive_number, default=0.5,
                        help='Front-wheel angle bound in rad; also limited by CAD joint limits.')
    parser.add_argument('--startup-timeout', type=positive_number, default=30.0,
                        help='Seconds to wait for active controllers (default: 30).')
    return parser


def main(argv=None):
    parser = argument_parser()
    options, ros_args = parser.parse_known_args(argv)
    if ros_args and ros_args[0] != '--ros-args':
        parser.error('Unrecognized arguments: ' + ' '.join(ros_args))
    if not sys.stdin.isatty():
        parser.error('Keyboard input needs an interactive terminal. Run ros2 run car '
                     'teleop_keyboard in a separate terminal.')

    import rclpy
    from ament_index_python.packages import get_package_share_directory
    from controller_manager_msgs.srv import ListControllers
    from rclpy.signals import SignalHandlerOptions
    from std_msgs.msg import Float64MultiArray

    node = None
    handlers = {}

    def request_exit(signum, frame):
        raise KeyboardInterrupt

    try:
        package = Path(get_package_share_directory('car'))
        geometry = SteeringGeometry.from_urdf(package / 'urdf/car.urdf.xacro')
        wheel_order, steering_order = controller_orders(package / 'config/control.yaml')
        state = DriveState(geometry, options.speed_step, options.max_speed,
                           options.steering_step, options.max_steering)
        # Keep the ROS context alive while the finally block sends stop commands.
        rclpy.init(args=[sys.argv[0], *ros_args], signal_handler_options=SignalHandlerOptions.NO)
        for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGTSTP):
            handlers[signum] = signal.signal(signum, request_exit)
        node = rclpy.create_node('car_keyboard_control')
        wheels = node.create_publisher(Float64MultiArray, '/velocity_controller/commands', 10)
        steering = node.create_publisher(Float64MultiArray, '/position_controller/commands', 10)
        controllers = node.create_client(ListControllers, '/controller_manager/list_controllers')
        print('Waiting for the car controllers and command subscribers...', flush=True)
        wait_for_controllers(node, controllers, (wheels, steering), options.startup_timeout)

        def publish(current):
            wheel_values, steering_values = current.commands(wheel_order, steering_order)
            wheels.publish(Float64MultiArray(data=wheel_values))
            steering.publish(Float64MultiArray(data=steering_values))

        print('\nControl your train (click/focus this terminal):\n'
              '  W / S       increase / decrease wheel speed (through zero into reverse)\n'
              '  A / D       steer left / right\n'
              '  X           center steering\n'
              '  Q / Space   stop and center steering\n'
              '  Esc/Ctrl-C  stop and exit\n'
              'Speed persists between key presses; Q/Space stops it.\n'
              f'Steps: {state.speed_step:g} rad/s, {state.steering_step:g} rad. '
              f'Bounds: +/-{state.max_speed:g} rad/s, +/-{state.max_steering:.3f} rad.\n',
              flush=True)
        keyboard_loop(sys.stdin, state, publish,
                      spin=lambda: rclpy.spin_once(node, timeout_sec=0), running=rclpy.ok)
        print('\nStop commands sent. Teleop closed.', flush=True)
        return 0
    except KeyboardInterrupt:
        print('\nTeleop closed.', flush=True)
        return 0
    except (EOFError, OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
        print(f'\nTeleop error: {error}', file=sys.stderr, flush=True)
        return 1
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
        for signum, handler in handlers.items():
            signal.signal(signum, handler)


if __name__ == '__main__':
    raise SystemExit(main())
