"""Building blocks of the warehouse mission (scripts/warehouse_mission.py).

Localization: start pose + odometry (wheel encoders for distance, IMU gyro for heading),
corrected whenever the ultrasonic measures a known surface (a wall or a shelf face).
Driving: holonomic proportional control of x, y and heading; the mecanum_drive node turns
the body velocity into wheel speeds. Docking: creep forward until the ultrasonic reads a set
distance. Arm: joint moves (closed-form IK) and straight-line tool paths (Jacobian IK).
Grasping: close the claws, then lock the package to the wrist (Gazebo holding joint).
Everything is logged to ~/.ros/warehouse_runs/<time>/ and the current step is published on
/mission/status, which camera_mosaic writes under the camera image shown in RViz.
"""

import csv
import json
import math
import os
import time

import numpy as np
import rclpy
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import Pose2D, Twist
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, JointState, Range
from std_msgs.msg import Empty, Float64MultiArray, String
from trajectory_msgs.msg import JointTrajectoryPoint

from warehouse_robot.arm_kinematics import ArmKinematics, line_path
from warehouse_robot.geometry import ARM_JOINTS, load_config, load_geometry, load_poses
from warehouse_robot.vision import yaw_from_quaternion

GRIPPER_OPEN, GRIPPER_HOLD = -0.20, 0.10   # rad: 54 mm and 32 mm between the fingertips
SNAPSHOT_TOPICS = {'wrist': 'wrist_camera/detections'}


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


class MissionBase(Node):

    def __init__(self, name, layout_file):
        super().__init__(name)
        self.declare_parameter('max_speed', 0.15)          # m/s
        self.declare_parameter('max_turn', 0.8)            # rad/s
        self.declare_parameter('output_dir', os.path.expanduser('~/.ros/warehouse_runs'))
        self.layout = load_config(layout_file)
        geometry = load_geometry()
        self.kin = ArmKinematics.from_geometry(geometry)
        self.sonar_ahead = geometry['ultrasonic_in_base_footprint'][0]
        self.poses = load_poses()
        self.start = self.layout['start']
        self.correction = np.eye(3)            # 2D transform removing measured odometry drift
        # published so map_markers can broadcast map -> odom: RViz then shows the robot and its
        # detections where the robot believes they are, aligned with the map
        self.correction_pub = self.create_publisher(Pose2D, 'localization/correction', 10)
        self.create_timer(1.0, self.publish_correction)
        self.odom = self.truth = self.joints = None
        self.sonar = math.inf
        self.wrist = None
        self.images = {}
        group = ReentrantCallbackGroup()
        self.create_subscription(Odometry, 'odom', self.on_odom, 20, callback_group=group)
        self.create_subscription(Odometry, 'ground_truth/odometry', self.on_truth, 20, callback_group=group)
        self.create_subscription(JointState, 'joint_states', self.on_joints, 20, callback_group=group)
        self.create_subscription(Range, 'ultrasonic/range', self.on_sonar, qos_profile_sensor_data, callback_group=group)
        self.create_subscription(String, 'packages/wrist', lambda m: setattr(self, 'wrist', json.loads(m.data)),
                                 10, callback_group=group)
        for key, topic in SNAPSHOT_TOPICS.items():
            self.create_subscription(Image, topic, lambda m, k=key: self.images.__setitem__(k, m),
                                     qos_profile_sensor_data, callback_group=group)
        self.cmd_pub = self.create_publisher(Twist, 'cmd_vel', 10)
        self.gripper_pub = self.create_publisher(Float64MultiArray, 'gripper_controller/commands', 10)
        self.status_pub = self.create_publisher(String, 'mission/status', 10)
        self.hold_pubs = {c: (self.create_publisher(Empty, f'package_{c}/attach', 10),
                              self.create_publisher(Empty, f'package_{c}/detach', 10))
                          for c in self.layout.get('packages', ('red', 'green', 'blue'))}
        self.arm_client = ActionClient(self, FollowJointTrajectory, 'arm_controller/follow_joint_trajectory',
                                       callback_group=group)
        self.run_dir = os.path.join(self.get_parameter('output_dir').value, time.strftime('%Y%m%d-%H%M%S'))
        os.makedirs(self.run_dir, exist_ok=True)
        self.pose_rows, self.arm_rows, self.events, self.tool_paths = [], [], [], []
        self.create_timer(0.1, self.record, callback_group=group)

    # ----- inputs and logging -----------------------------------------------------------
    def on_odom(self, m):
        q = m.pose.pose.orientation
        self.odom = (m.pose.pose.position.x, m.pose.pose.position.y, yaw_from_quaternion(q.x, q.y, q.z, q.w))

    def on_truth(self, m):
        q = m.pose.pose.orientation
        self.truth = (m.pose.pose.position.x, m.pose.pose.position.y, yaw_from_quaternion(q.x, q.y, q.z, q.w))

    def on_joints(self, m):
        index = {n: i for i, n in enumerate(m.name)}
        if all(n in index for n in ARM_JOINTS):
            self.joints = [m.position[index[n]] for n in ARM_JOINTS]

    def on_sonar(self, m):
        self.sonar = m.range

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def wait_until_ready(self):
        start, warned = time.monotonic(), False
        while rclpy.ok() and (self.odom is None or self.joints is None):
            if not warned and time.monotonic() - start > 30.0:
                missing = ' and '.join(n for n, v in (('wheel odometry', self.odom), ('joint states', self.joints))
                                       if v is None)
                self.get_logger().warn(f'still waiting for {missing}: are the controllers running? '
                                       '(look for a spawner error above)')
                warned = True
            time.sleep(0.2)

    def record(self):
        if self.odom is None:
            return
        x, y, yaw = self.world_pose()
        truth = self.truth or (math.nan, math.nan, math.nan)
        self.pose_rows.append([self.now(), x, y, yaw, *truth])
        if self.joints is not None:
            self.arm_rows.append([self.now(), *self.joints])

    def event(self, text):
        """Log a step and publish it on /mission/status (shown under the camera image in RViz).

        Not as a floating 3D text marker: RViz draws only the middle word of each line of a
        TEXT_VIEW_FACING marker, so a sentence came out as stray words ("move", "to", "the").
        """
        self.events.append({'t': self.now(), 'event': text})
        self.status_pub.publish(String(data=text))
        self.get_logger().info(text)

    def snapshot(self, key, name):
        """Save the latest image of a camera view (for the report and the video)."""
        message = self.images.get(key)
        if message is None:
            return
        from cv_bridge import CvBridge
        import cv2
        encoding = 'bgr8' if message.encoding in ('bgr8', 'rgb8') else 'mono8'
        cv2.imwrite(os.path.join(self.run_dir, f'{name}.png'), CvBridge().imgmsg_to_cv2(message, encoding))

    def save(self):
        with open(os.path.join(self.run_dir, 'pose.csv'), 'w', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(['t', 'x_odom', 'y_odom', 'yaw_odom', 'x_true', 'y_true', 'yaw_true'])
            writer.writerows(self.pose_rows)
        with open(os.path.join(self.run_dir, 'arm.csv'), 'w', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(['t', *ARM_JOINTS])
            writer.writerows(self.arm_rows)
        with open(os.path.join(self.run_dir, 'events.json'), 'w') as handle:
            json.dump({'events': self.events, 'tool_paths': self.tool_paths, 'layout': self.layout}, handle, indent=1)
        if rclpy.ok():
            self.get_logger().info(f'run saved to {self.run_dir}')
        else:                        # after Ctrl-C the ROS logger is gone
            print(f'run saved to {self.run_dir}', flush=True)

    # ----- localization -----------------------------------------------------------------
    def world_pose(self):
        """Pose in the world frame: start pose + odometry, corrected by the measurements."""
        sx, sy, syaw = self.start[0], self.start[1], math.radians(self.start[2])
        ox, oy, oyaw = self.odom
        x = sx + math.cos(syaw) * ox - math.sin(syaw) * oy
        y = sy + math.sin(syaw) * ox + math.cos(syaw) * oy
        cx, cy, _ = self.correction @ [x, y, 1.0]
        return cx, cy, wrap(syaw + oyaw + math.atan2(self.correction[1, 0], self.correction[0, 0]))

    def publish_correction(self):
        c = self.correction
        self.correction_pub.publish(Pose2D(x=float(c[0, 2]), y=float(c[1, 2]), theta=math.atan2(c[1, 0], c[0, 0])))

    def set_coordinate(self, axis, value):
        """Correct the estimate so that its x (or y) equals a measured value."""
        x, y, _ = self.world_pose()
        shift = np.eye(3)
        shift[:2, 2] = [value - x, 0.0] if axis == 'x' else [0.0, value - y]
        self.correction = shift @ self.correction
        self.publish_correction()

    def sonar_distance(self, samples=10):
        values, start = [], self.now()
        while len(values) < samples and self.now() - start < 4.0:
            if math.isfinite(self.sonar):
                values.append(self.sonar)
            time.sleep(0.1)
        return float(np.median(values)) if values else None

    def surface_coordinate(self, heading_deg, axis, coordinate, distance):
        """Robot coordinate from the ultrasonic distance to a known surface ahead of it."""
        heading = math.radians(heading_deg)
        along = math.cos(heading) if axis == 'x' else math.sin(heading)
        return coordinate - (distance + self.sonar_ahead) * along

    def relocalize(self, surfaces):
        """Face each known surface, measure it with the ultrasonic sensor, correct x or y."""
        for surface in surfaces:
            x, y, _ = self.world_pose()
            self.drive_to(x, y, surface['heading'], tolerance=0.03)
            distance = self.sonar_distance()
            if distance is not None:
                self.set_coordinate(surface['axis'], self.surface_coordinate(
                    surface['heading'], surface['axis'], surface['coordinate'], distance))
        truth = self.truth or (math.nan, math.nan, math.nan)
        x, y, yaw = self.world_pose()
        self.event(f'position checked against the wall (ultrasonic): off by '
                   f'{math.hypot(x - truth[0], y - truth[1]) * 100:.1f} cm from the Gazebo truth, heading '
                   f'{math.degrees(wrap(yaw - truth[2])):+.1f} deg')

    def to_world(self, bx, by):
        x, y, yaw = self.world_pose()
        return x + math.cos(yaw) * bx - math.sin(yaw) * by, y + math.sin(yaw) * bx + math.cos(yaw) * by

    def to_base(self, wx, wy):
        x, y, yaw = self.world_pose()
        dx, dy = wx - x, wy - y
        return math.cos(yaw) * dx + math.sin(yaw) * dy, -math.sin(yaw) * dx + math.cos(yaw) * dy

    # ----- base -------------------------------------------------------------------------
    def drive_to(self, x, y, heading_deg, tolerance=0.01, timeout=90.0):
        """Holonomic proportional control to a pose; the ultrasonic stops it for obstacles."""
        target_yaw = math.radians(heading_deg)
        deadline = self.now() + timeout
        v_max, w_max = self.get_parameter('max_speed').value, self.get_parameter('max_turn').value
        blocked_since = None
        while rclpy.ok() and self.now() < deadline:
            px, py, yaw = self.world_pose()
            ex, ey, eyaw = x - px, y - py, wrap(target_yaw - yaw)
            if math.hypot(ex, ey) < tolerance and abs(eyaw) < 0.02:
                break
            bx = math.cos(yaw) * ex + math.sin(yaw) * ey
            by = -math.sin(yaw) * ex + math.cos(yaw) * ey
            v = np.array([bx, by]) * 1.5
            if np.linalg.norm(v) > v_max:
                v *= v_max / np.linalg.norm(v)
            w = max(-w_max, min(w_max, 2.0 * eyaw))
            if v[0] > 0.02 and self.sonar < 0.12:   # something close ahead: wait for it to clear
                if blocked_since is None:
                    blocked_since = self.now()
                    self.event(f'ultrasonic: obstacle {self.sonar * 100:.0f} cm ahead, waiting')
                elif self.now() - blocked_since > 10.0:
                    self.event('still blocked after 10 s: giving up this move')
                    break
                v[:] = 0.0
            else:
                blocked_since = None
            cmd = Twist()
            cmd.linear.x, cmd.linear.y, cmd.angular.z = float(v[0]), float(v[1]), float(w)
            self.cmd_pub.publish(cmd)
            time.sleep(0.05)
        self.cmd_pub.publish(Twist())
        time.sleep(0.3)
        px, py, _ = self.world_pose()
        return math.hypot(x - px, y - py)

    def drive_path(self, waypoints):
        for x, y, heading in waypoints[:-1]:
            self.drive_to(x, y, heading, tolerance=0.05)
        return self.drive_to(*waypoints[-1])

    def dock(self, heading_deg, distance, speed=0.04, timeout=40.0):
        """Creep straight ahead until the ultrasonic reads `distance` (docking at a shelf)."""
        target_yaw = math.radians(heading_deg)
        deadline = self.now() + timeout
        while rclpy.ok() and self.now() < deadline and self.sonar > distance:
            _, _, yaw = self.world_pose()
            cmd = Twist()
            cmd.linear.x = float(min(speed, max(0.01, (self.sonar - distance) * 0.8)))
            cmd.angular.z = float(2.0 * wrap(target_yaw - yaw))
            self.cmd_pub.publish(cmd)
            time.sleep(0.05)
        self.cmd_pub.publish(Twist())
        time.sleep(0.4)
        return self.sonar_distance(samples=5)

    # ----- arm --------------------------------------------------------------------------
    def send_trajectory(self, points, times):
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = list(ARM_JOINTS)
        for q, t in zip(points, times):
            point = JointTrajectoryPoint()
            point.positions = [float(v) for v in q]
            point.time_from_start = Duration(seconds=float(t)).to_msg()
            goal.trajectory.points.append(point)
        self.arm_client.wait_for_server()
        future = self.arm_client.send_goal_async(goal)
        while not future.done():
            time.sleep(0.01)
        result = future.result().get_result_async()
        while not result.done():
            time.sleep(0.02)
        return result.result().result.error_code == 0

    def arm_to(self, q, seconds=2.0):
        """Joint move; turning the base joint goes through the upright pose to keep clear of the robot."""
        current = self.joints or [0.0] * 4
        if max(abs(wrap(a - b)) for a, b in zip(q, current)) < 0.02:
            return True   # already there
        if abs(wrap(q[0] - current[0])) > 0.3:
            upright_here, upright_there = [current[0], 0, 0, 0], [q[0], 0, 0, 0]
            return self.send_trajectory([upright_here, upright_there, q], [seconds * 0.6, seconds * 1.2, seconds * 1.9])
        return self.send_trajectory([q], [seconds])

    def arm_pose(self, name, seconds=2.0):
        return self.arm_to(self.poses[name][0], seconds)

    def tool_ik(self, x, y, z, phi=math.pi):
        """Tool point in the base frame and gripper angle -> joint angles (closed-form IK)."""
        p = np.array([x, y, z]) - self.kin.base[:3, 3]
        for elbow in (True, False):
            q = self.kin.analytic_ik(p[0], p[1], p[2], phi, elbow_up=elbow)
            if self.kin.within_limits(q):
                return q
        raise ValueError('tool target outside the joint limits')

    def tool_line(self, start, end, seconds, label, phi=math.pi):
        """Straight tool path (base frame) by the Jacobian IK: qdot = J^-1 (xdot + K e)."""
        dt = 0.05
        offset = self.kin.base[:3, 3]
        times, positions, velocities = line_path(np.asarray(start) - offset, np.asarray(end) - offset, seconds, dt)
        reference = np.hstack([positions, np.full((len(times), 1), phi)])
        rates = np.hstack([velocities, np.zeros((len(times), 1))])
        angles, _ = self.kin.resolved_rate(self.joints, rates, dt, gain=5.0, task_reference=reference)
        self.tool_paths.append({'label': label, 't0': self.now(), 'dt': dt,
                                'planned_tool_base': (positions + offset).tolist()})
        return self.send_trajectory(angles[1:], times + dt)

    def gripper(self, angle, wait=0.8):
        self.gripper_pub.publish(Float64MultiArray(data=[float(angle), float(angle)]))
        time.sleep(wait)

    def hold(self, colour, attach):
        for _ in range(3):
            self.hold_pubs[colour][0 if attach else 1].publish(Empty())
            time.sleep(0.1)

    def release_all(self):
        """The Gazebo holding joints start attached: release every package first."""
        for colour in self.hold_pubs:
            self.hold(colour, attach=False)

    # ----- perception -------------------------------------------------------------------
    def wait_for(self, attribute, key, timeout, min_items=1):
        start = self.now()
        while self.now() - start < timeout:
            data = getattr(self, attribute)
            if data and data['stamp'] > start + 0.3 and len(data[key]) >= min_items:
                return data[key]
            time.sleep(0.1)
        return []

    def wrist_boxes(self, frames=4, timeout=4.0, region=None):
        """Every box the wrist camera sees, averaged over a few frames: [(colour, world x, world y)].

        Two boxes of the same colour stay separate. `region`
        ((x0, x1), (y0, y1)) keeps only boxes on that part of the map, e.g. one shelf deck, which
        also drops the box held in the gripper (its ray meets the shelf plane next to the robot).
        """
        clusters, last_stamp, start, count = [], None, self.now(), 0
        while self.now() - start < timeout and count < frames:
            data = self.wrist
            if data and data['stamp'] > start + 0.3 and data['stamp'] != last_stamp:
                last_stamp, count = data['stamp'], count + 1
                for p in data['packages']:
                    x, y = self.to_world(p['x'], p['y'])[:2]
                    if region and not (region[0][0] <= x <= region[0][1] and region[1][0] <= y <= region[1][1]):
                        continue
                    for c in clusters:
                        if c['colour'] == p['colour'] and math.hypot(np.mean(c['x']) - x, np.mean(c['y']) - y) < 0.03:
                            c['x'].append(x)
                            c['y'].append(y)
                            break
                    else:
                        clusters.append({'colour': p['colour'], 'x': [x], 'y': [y]})
            time.sleep(0.1)
        need = min(2, max(1, count))      # seen in at least 2 frames: one-frame glitches are dropped
        return [(c['colour'], float(np.mean(c['x'])), float(np.mean(c['y'])))
                for c in clusters if len(c['x']) >= need]


def run_node(node):
    """Spin the node while its mission runs in a worker thread."""
    import threading
    from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)

    def mission():
        try:
            node.run()
        except Exception as error:   # after Ctrl-C the ROS context is gone: stop quietly
            if rclpy.ok():
                node.get_logger().error(f'mission stopped: {error!r}')
                raise

    worker = threading.Thread(target=mission, daemon=True)
    worker.start()
    try:
        while rclpy.ok() and worker.is_alive():
            executor.spin_once(timeout_sec=0.1)
    except (KeyboardInterrupt, ExternalShutdownException):   # Ctrl-C: a normal stop
        pass
    except Exception:
        if rclpy.ok():
            raise       # a real error
        # otherwise Ctrl-C shut ROS down between the rclpy.ok() check and spin_once: a normal stop
    finally:
        try:
            if worker.is_alive():           # stopped before the mission finished: keep what was recorded
                node.save()
            if rclpy.ok():
                node.cmd_pub.publish(Twist())   # leave the base stopped
            node.destroy_node()
            rclpy.try_shutdown()
        except (Exception, KeyboardInterrupt):   # second Ctrl-C, or ROS already shut down
            pass
