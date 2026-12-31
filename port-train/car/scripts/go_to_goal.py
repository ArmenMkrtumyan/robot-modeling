#!/usr/bin/env python3
"""
Drive to an absolute odom goal through the car's existing three controllers.

Position comes from /odom; heading comes from the world-referenced /imu.
This is a forward point controller for a clear route, without obstacle avoidance.
Wheel commands are rad/s; steering commands are rad, using the CAD joint signs.
"""

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import signal
import sys
import time

from car_control import (COMMAND_RATE, controller_orders, STEERING_JOINTS,
                         SteeringGeometry, wait_for_controllers, WHEEL_JOINTS)


COMMAND_TOPICS = ('/velocity_controller/commands', '/position_controller/commands')
CONTROLLERS = {'joint_state_broadcaster', 'velocity_controller', 'position_controller'}


def wrap_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def quaternion_yaw(q, source):
    values = (q.x, q.y, q.z, q.w)
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f'{source} orientation contains a non-finite value.')
    norm = math.sqrt(sum(value*value for value in values))
    if abs(norm - 1.0) > 0.01:
        raise ValueError(f'{source} orientation is not a unit quaternion.')
    x, y, z, w = (value / norm for value in values)
    return math.atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))


def finite_number(value):
    number = float(value)
    if not math.isfinite(number):
        raise argparse.ArgumentTypeError('Use a finite number.')
    return number


def positive_number(value):
    number = finite_number(value)
    if number <= 0:
        raise argparse.ArgumentTypeError('Use a positive number.')
    return number


@dataclass(frozen=True)
class Command:
    distance: float
    heading_error: float
    wheel_speed: float
    steering: float
    reached: bool


class ProportionalGoal:
    """Proportional distance-to-wheel-speed and bearing-to-steering control."""

    def __init__(self, geometry, goal_x=20.0, goal_y=20.0, kp_distance=1.0,
                 kp_heading=0.75, max_wheel_speed=3.0, max_steering=0.5,
                 min_turn_radius=3.0, tolerance=0.25):
        values = (goal_x, goal_y, kp_distance, kp_heading, max_wheel_speed,
                  max_steering, min_turn_radius, tolerance)
        if not all(math.isfinite(v) for v in values) or min(values[2:]) <= 0:
            raise ValueError('Goal must be finite; gains, limits and tolerance must be positive.')
        self.geometry = geometry
        self.goal_x, self.goal_y = goal_x, goal_y
        self.kp_distance, self.kp_heading = kp_distance, kp_heading
        self.max_wheel_speed, self.tolerance = max_wheel_speed, tolerance
        # A nominal wheelbase/radius estimate keeps trailer turns gentle.
        self.steering_limit = min(max_steering, geometry.joint_limit,
                                  math.atan(geometry.wheelbase / min_turn_radius))
        self.reached = False

    def update(self, x, y, yaw):
        if not all(math.isfinite(v) for v in (x, y, yaw)):
            raise ValueError('Pose contains a non-finite coordinate or heading.')
        dx, dy = self.goal_x - x, self.goal_y - y
        distance = math.hypot(dx, dy)
        error = wrap_angle(math.atan2(dy, dx) - yaw)
        self.reached = self.reached or distance <= self.tolerance
        if self.reached:
            return Command(distance, error, 0.0, 0.0, True)
        steering = max(-self.steering_limit,
                       min(self.steering_limit, self.kp_heading * error))
        # Retain forward motion during turns: this front-steered car cannot pivot in place.
        alignment = max(0.25, math.cos(error))
        speed = min(self.max_wheel_speed, self.kp_distance * distance) * alignment
        return Command(distance, error, speed, steering, False)

    def joint_commands(self, command, wheel_order=WHEEL_JOINTS,
                       steering_order=STEERING_JOINTS):
        wheels = dict.fromkeys(WHEEL_JOINTS, float(command.wheel_speed))
        angles = dict(zip(STEERING_JOINTS, self.geometry.joint_angles(
            command.steering, command.steering)))
        return [wheels[name] for name in wheel_order], [angles[name] for name in steering_order]


class PoseFeedback:
    """Validate odometry and require advancing timestamps, including after pause."""

    def __init__(self):
        self.message = None
        self.pose = None
        self.stamp = None
        self.arrival = None

    def receive(self, message, now):
        if message.header.frame_id != 'odom' or message.child_frame_id != 'dummy_link':
            raise ValueError('Expected odom -> dummy_link pose feedback on /odom.')
        p, q = message.pose.pose.position, message.pose.pose.orientation
        twist = message.twist.twist
        values = (p.x, p.y, p.z, q.x, q.y, q.z, q.w,
                  twist.linear.x, twist.linear.y, twist.angular.z)
        if not all(math.isfinite(v) for v in values):
            raise ValueError('Odometry contains a non-finite pose or velocity.')
        yaw = quaternion_yaw(q, 'Odometry')
        stamp = message.header.stamp.sec + message.header.stamp.nanosec * 1e-9
        if self.stamp is not None:
            if stamp < self.stamp:
                raise ValueError('Simulation time moved backwards. Restart goal control.')
            if stamp == self.stamp:
                return
        self.pose = (p.x, p.y, yaw)
        self.message, self.stamp, self.arrival = message, stamp, now

    def require_fresh(self, now, timeout):
        if self.arrival is None or now - self.arrival > timeout:
            raise RuntimeError('Fresh /odom stopped arriving; zero commands sent. '
                               'Check the simulation, then restart this node.')


class ImuFeedback:
    """Heading of base_link in the world/odom frame, with its own watchdog."""

    def __init__(self):
        self.yaw = None
        self.stamp = None
        self.arrival = None

    def receive(self, message, now):
        if message.header.frame_id != 'base_link':
            raise ValueError('Expected base_link IMU feedback on /imu.')
        if message.orientation_covariance[0] < 0:
            raise ValueError('IMU does not provide orientation on /imu.')
        if not all(math.isfinite(value) for value in message.orientation_covariance):
            raise ValueError('IMU orientation covariance contains a non-finite value.')
        yaw = quaternion_yaw(message.orientation, 'IMU')
        stamp = message.header.stamp.sec + message.header.stamp.nanosec * 1e-9
        if self.stamp is not None:
            if stamp < self.stamp:
                raise ValueError('IMU simulation time moved backwards. Restart goal control.')
            if stamp == self.stamp:
                return
        self.yaw, self.stamp, self.arrival = yaw, stamp, now

    def require_fresh(self, now, timeout):
        if self.arrival is None or now - self.arrival > timeout:
            raise RuntimeError('Fresh /imu stopped arriving; zero commands sent. '
                               'Check the IMU bridge, then restart this node.')


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--goal-x', type=finite_number, default=20.0)
    parser.add_argument('--goal-y', type=finite_number, default=20.0)
    parser.add_argument('--kp-distance', type=positive_number, default=1.0,
                        help='Wheel rad/s per metre of distance error.')
    parser.add_argument('--kp-heading', type=positive_number, default=0.75,
                        help='Front-wheel steering rad per rad of bearing error.')
    parser.add_argument('--max-wheel-speed', type=positive_number, default=3.0)
    parser.add_argument('--max-steering', type=positive_number, default=0.5)
    parser.add_argument('--min-turn-radius', type=positive_number, default=3.0,
                        help='Geometric steering limit in metres, to soften trailer turns.')
    parser.add_argument('--tolerance', type=positive_number, default=0.25)
    parser.add_argument('--startup-timeout', type=positive_number, default=60.0)
    parser.add_argument('--odom-timeout', type=positive_number, default=5.0,
                        help='Wall seconds without advancing pose feedback before stopping.')
    parser.add_argument('--imu-timeout', type=positive_number, default=5.0,
                        help='Wall seconds without advancing IMU feedback before stopping.')
    parser.add_argument('--max-duration', type=positive_number, default=600.0,
                        help='Maximum drive duration in simulation seconds.')
    parser.add_argument('--output-dir', type=Path,
                        default=Path.home() / '.ros/car_goal_runs')
    return parser


def require_exclusive_commands(node):
    for topic in COMMAND_TOPICS:
        if node.count_publishers(topic) > 1:
            raise RuntimeError(f'Another node publishes {topic}. Close other drivers first.')


def drive(node, package, options, run, report):
    import rclpy
    from controller_manager_msgs.srv import ListControllers
    from geometry_msgs.msg import PoseStamped
    from nav_msgs.msg import Odometry, Path as PosePath
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Imu
    from std_msgs.msg import Float64MultiArray

    geometry = SteeringGeometry.from_urdf(package / 'urdf/car.urdf.xacro')
    orders = controller_orders(package / 'config/control.yaml')
    control = ProportionalGoal(
        geometry, options.goal_x, options.goal_y, options.kp_distance, options.kp_heading,
        options.max_wheel_speed, options.max_steering, options.min_turn_radius, options.tolerance)
    # Check before creating publishers, so a refused start cannot override a driver.
    if any(node.count_publishers(topic) for topic in COMMAND_TOPICS):
        raise RuntimeError('Command publisher already present. Close other drivers first.')
    publishers = [node.create_publisher(Float64MultiArray, topic, 10)
                  for topic in COMMAND_TOPICS]
    feedback = PoseFeedback()
    subscription = node.create_subscription(
        Odometry, '/odom', lambda msg: feedback.receive(msg, time.monotonic()),
        QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
    imu = ImuFeedback()
    imu_subscription = node.create_subscription(
        Imu, '/imu', lambda msg: imu.receive(msg, time.monotonic()),
        QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
    retained = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    path_publisher = node.create_publisher(PosePath, '/goal_control/path', retained)
    goal_publisher = node.create_publisher(PoseStamped, '/goal_control/goal', retained)
    client = node.create_client(ListControllers, '/controller_manager/list_controllers')
    path = PosePath()
    path.header.frame_id = 'odom'
    goal = PoseStamped()
    goal.header.frame_id = 'odom'
    goal.pose.position.x, goal.pose.position.y = options.goal_x, options.goal_y
    goal.pose.orientation.w = 1.0
    owned = False

    def publish(wheel_values=None, steering_values=None):
        for pub, values in zip(publishers, (wheel_values or [0.0]*4, steering_values or [0.0]*2)):
            pub.publish(Float64MultiArray(data=values))

    try:
        print('Waiting for the existing three active controllers, /odom and /imu...', flush=True)
        wait_for_controllers(node, client, publishers, options.startup_timeout)
        deadline = time.monotonic() + options.startup_timeout
        while (feedback.pose is None or imu.yaw is None) and rclpy.ok():
            if time.monotonic() >= deadline:
                missing = [topic for topic, ready in (
                    ('/odom', feedback.pose is not None), ('/imu', imu.yaw is not None))
                    if not ready]
                raise RuntimeError('No feedback on ' + ', '.join(missing) +
                                   '. Unpause Gazebo and check the sensor bridges.')
            rclpy.spin_once(node, timeout_sec=0.05)
        if not rclpy.ok():
            raise RuntimeError('ROS stopped before pose feedback was ready.')
        require_exclusive_commands(node)
        feedback.require_fresh(time.monotonic(), options.odom_timeout)
        imu.require_fresh(time.monotonic(), options.imu_timeout)
        owned = True
        start = feedback.stamp
        report.update(status='running', start_pose=list(feedback.pose),
                      start_imu_yaw_rad=imu.yaw,
                      feedback_topics={'position': '/odom', 'heading': '/imu'},
                      steering_limit_rad=control.steering_limit,
                      command_topics=list(COMMAND_TOPICS))
        print(f'Goal ({options.goal_x:g}, {options.goal_y:g}) in odom; '
              'position from /odom, heading from /imu; '
              'using existing wheel/steering controllers. Route must be clear.', flush=True)
        print(f'Pose CSV, result and plots: {run}', flush=True)
        next_report = next_check = 0.0
        last_logged = -math.inf
        stopped_at = None
        pending = None
        with (run / 'pose.csv').open('w', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(['sim_time_s', 'x_m', 'y_m', 'z_m', 'yaw_rad', 'distance_m',
                             'heading_error_rad', 'wheel_speed_rad_s', 'steering_rad',
                             'imu_yaw_rad', 'imu_sim_time_s'])
            while rclpy.ok():
                rclpy.spin_once(node, timeout_sec=1 / COMMAND_RATE)
                now = time.monotonic()
                feedback.require_fresh(now, options.odom_timeout)
                imu.require_fresh(now, options.imu_timeout)
                if feedback.stamp - start > options.max_duration:
                    raise RuntimeError('Simulation-time drive deadline reached; stopping.')
                if not all(pub.get_subscription_count() for pub in publishers):
                    raise RuntimeError('Wheel/steering command subscriber disappeared; stopping.')
                if now >= next_check:
                    require_exclusive_commands(node)
                    if pending is None:
                        pending = client.call_async(ListControllers.Request())
                        requested = now
                    next_check = now + 1.0
                if pending is not None:
                    if pending.done():
                        response = pending.result()
                        states = {c.name: c.state for c in response.controller}
                        report['controllers'] = states
                        if not all(states.get(name) == 'active' for name in CONTROLLERS):
                            raise RuntimeError('An existing controller became inactive; stopping.')
                        pending = None
                    elif now - requested > options.odom_timeout:
                        raise RuntimeError('Controller manager stopped responding; stopping.')
                command = control.update(feedback.pose[0], feedback.pose[1], imu.yaw)
                publish(*control.joint_commands(command, *orders))
                report.update(final_pose=list(feedback.pose), final_distance_m=command.distance,
                              final_imu_yaw_rad=imu.yaw,
                              elapsed_sim_s=feedback.stamp-start)
                if feedback.stamp - last_logged >= 0.1 - 1e-9:
                    msg = feedback.message
                    writer.writerow([feedback.stamp, feedback.pose[0], feedback.pose[1],
                                     msg.pose.pose.position.z, feedback.pose[2], command.distance,
                                     command.heading_error, command.wheel_speed, command.steering,
                                     imu.yaw, imu.stamp])
                    handle.flush()
                    point = PoseStamped()
                    point.header = msg.header
                    point.pose = msg.pose.pose
                    path.poses.append(point)
                    path.header.stamp = msg.header.stamp
                    path_publisher.publish(path)
                    goal.header.stamp = msg.header.stamp
                    goal_publisher.publish(goal)
                    last_logged = feedback.stamp
                if now >= next_report:
                    print(f'Pose ({feedback.pose[0]:.2f}, {feedback.pose[1]:.2f}), '
                          f'goal distance {command.distance:.2f} m, '
                          f'wheels {command.wheel_speed:.2f} rad/s', flush=True)
                    next_report = now + 5.0
                if command.reached:
                    if stopped_at is None:
                        stopped_at = feedback.stamp
                    twist = feedback.message.twist.twist
                    if feedback.stamp - stopped_at >= 0.5:
                        if (command.distance <= options.tolerance
                                and math.hypot(twist.linear.x, twist.linear.y) < 0.02
                                and abs(twist.angular.z) < 0.03):
                            report.update(status='reached', passed=True)
                            print('Goal reached and stationary feedback confirmed.', flush=True)
                            return
                    if feedback.stamp - stopped_at > 10:
                        raise RuntimeError('Robot did not settle inside the goal tolerance.')
            raise RuntimeError('ROS shut down before the goal was reached.')
    finally:
        if owned and rclpy.ok():
            # Wall time permits stopping even if simulation time is paused.
            for _ in range(6):
                publish()
                time.sleep(1 / COMMAND_RATE)
        # Retain subscription handles for the complete drive lifetime.
        del subscription, imu_subscription


def main(argv=None):
    parser = argument_parser()
    options, ros_args = parser.parse_known_args(argv)
    if ros_args and ros_args[0] != '--ros-args':
        parser.error('Unrecognized arguments: ' + ' '.join(ros_args))
    import rclpy
    from ament_index_python.packages import get_package_share_directory
    from rclpy.parameter import Parameter
    from rclpy.signals import SignalHandlerOptions

    timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    run = options.output_dir.expanduser() / timestamp
    run.mkdir(parents=True)
    report = {'passed': False, 'status': 'starting', 'goal_odom': [options.goal_x, options.goal_y],
              'tolerance_m': options.tolerance, 'settings': {
                  name: value for name, value in vars(options).items() if name != 'output_dir'}}
    node = None
    handlers = {}

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    try:
        rclpy.init(args=[sys.argv[0], *ros_args], signal_handler_options=SignalHandlerOptions.NO)
        for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGTSTP):
            handlers[signum] = signal.signal(signum, interrupt)
        node = rclpy.create_node('car_goal_control', parameter_overrides=[
            Parameter('use_sim_time', value=True)])
        package = Path(get_package_share_directory('car'))
        drive(node, package, options, run, report)
    except KeyboardInterrupt:
        report.update(status='interrupted', error='Interrupted; stop commands sent.')
    except Exception as error:
        report.update(status='failed', error=str(error))
        print(f'Goal control failed: {error}', file=sys.stderr, flush=True)
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
        for signum, handler in handlers.items():
            signal.signal(signum, handler)
        (run / 'result.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        if (run / 'pose.csv').is_file():
            try:
                from plot_pose import plot_pose
                plot_pose(run / 'pose.csv', options.goal_x, options.goal_y, options.tolerance)
            except Exception as error:
                print(f'Pose CSV saved; automatic plot failed: {error}', file=sys.stderr)
        print(f'Goal control status: {report["status"]}. Results: {run}', flush=True)
    # A requested shutdown is normal process termination, without claiming goal success.
    return 0 if report['passed'] or report['status'] == 'interrupted' else 1


if __name__ == '__main__':
    raise SystemExit(main())
