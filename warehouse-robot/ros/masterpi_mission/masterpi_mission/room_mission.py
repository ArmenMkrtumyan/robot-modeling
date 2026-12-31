#!/usr/bin/env python3
"""Room mission: move cubes onto a raised shelf behind the robot, with no map of the room.

"""
import json
import math
import os
import time

import cv2
import numpy as np
import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge
from geometry_msgs.msg import Twist
from rclpy.duration import Duration
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import BatteryState, CameraInfo, Image
from std_msgs.msg import Float64
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener

from warehouse_robot.mission_base import MissionBase, run_node, wrap
from warehouse_robot.vision import locate_on_floor, quaternion_matrix

from masterpi_mission.camera_geometry import height_at_row, locate_by_size, row_of, tilted
from masterpi_mission.room_layout import RoomLayout

CUBE = 0.033          # m, cube size (our cubes: 1.3 in)
CHASSIS = (0.12, 0.145)   # the arm stays out of x < 0.12 m and z < 0.145 m (base_footprint): body and sonar

PARAMETERS = {
    'stop_after': '',                  # '' = whole mission; or look | pick | shelf | place
    'pick_dry_run': False,             # the pick from above stops with the claws open at the grab height for 15 s
                                       # and lifts without closing: shows where the claws land (with stop_after pick)
    # the test cell (config/room_layout.yaml, or an absolute path): '' = none, find everything by sensor
    'layout': 'room_layout.yaml',
    'cubes_on': 'auto',                # auto | floor | shelf (a raised surface ahead of the start)
    'max_trips': 6,
    'joint_limit_deg': 78.0,           # servo end ~83 deg, 5 spare
    # named arm poses, degrees [base, shoulder, elbow, wrist]
    'pose_look_floor': [0.0, -20.0, 70.0, 72.0],    # camera 24 cm up, floor from 30 cm out to ~3 m
    'pose_look_near': [0.0, 0.0, 75.0, 72.0],       # camera 20 cm up, floor 20-52 cm ahead
    'pose_carry': [0.2, 18.9, 42.8, 73.3],          # held low in front (tool 19 cm ahead, 16 cm up, 45 deg down):
                                                    # clear of the sonar and the stereo camera's view; a held cube
                                                    # hangs ~3 cm above a 4.5 in box
    'pose_shelf_high': [0.0, -20.0, 70.0, 65.0],    # camera 24 cm up, 25 deg down at the shelf face
    'pose_look_close': [0.0, -20.0, 75.0, 63.0],    # the wrist tipped down: sees a cube on a shelf from the grabbing spot
    'pose_shelf_low': [0.0, 60.0, 5.0, 50.0],       # camera 20 cm up, same aim: the parallax view
    'cube_search_turns_deg': [30.0, -30.0, 60.0, -60.0, 90.0, -90.0, 135.0, -135.0, 180.0],
    # picking off the floor: the cube centre must end up pick_x ahead of the robot centre
    'pick_x': 0.150,
    'pick_tolerance': 0.010,           # m along the arm before the base moves to correct it
    'grasp_z': 0.021,                  # m: tool point height when closing on a cube (the lowest the +-78 deg joints allow)
    'shelf_grasp_z': 0.010,            # m, the same off a shelf, above its top
    'hover': 0.05,                     # m above the grasp height
    'standoff': 0.30,                  # m: where the robot stops to look at a cube close up
    'gripper_open': -0.20,             # rad: 54 mm between the fingertips
    'gripper_grip': 0.16,              # rad: squeezes a 33 mm cube (fingertips aim for ~26 mm)
    'gripper_release': 0.0,            # rad: 41 mm
    # rad, letting go of a cube on a shelf: 41 mm, 4 mm clear of the cube each side (opening wide
    # right above the top would swing the claws into it, and into a cube next to it)
    'gripper_place_release': 0.0,
    # the shelf
    'shelf_heading_deg': 180.0,        # where to look for it: behind the start pose
    'sweep_deg': 45.0,
    'sweep_step_deg': 10.0,
    'max_shelf_distance': 2.5,
    'look_distance': 0.30,             # sonar reading when looking at a shelf (the shelves may be ~60 cm apart)
    'place_inset': 0.04,               # cube centre this far in from the shelf's front edge
    'min_shelf_height': 0.07,
    'max_shelf_height': 0.165,
    'slot_spacing': 0.06,              # cubes side by side, centre to centre
    'second_look_distance': 0.20,      # sonar reading for the closer look at a cube on the source shelf
    'cube_blob_height': 0.024,         # m above the shelf top of a detected cube's image centre (detector)
    'shelf_backoff': 0.15,             # m to back away from the source shelf holding a cube
    'last_look_distance': 0.13,        # sonar for the arm camera's last look before closing in (claws clear of the cubes)
    'min_front_gap': 0.02,             # m: the closest the robot's front (sonar) goes to a shelf face
    'square_tolerance_deg': 3.0,       # turn square to a box face when the stereo camera sees it more askew
    'square_trust_deg': 6.0,           # deg: a reading this far outside what the last turn can have left is another face
    'square_step_deg': 12.0,           # at most this much per turn while squaring up, then look again
    'search_step_deg': 15.0,           # turning on to find a box: this much, then look
    'turn_around_gain': 1.2,           # the big turn of a turn-around makes ~0.8 of what odometry counts: command
                                       # this much more
    'turn_around_short_deg': 20.0,     # turning around to a box: turn this much less than 180 deg, then on in
                                       # search_step_deg steps until the stereo camera sees the box
    'stereo_max_face': 0.9,            # m: a face farther than this (or outside the arm's heights) is not a box to use
    'reach_slack': 0.012,              # m: plan this far beyond the arm's nearest reach (stopping a bit near still reaches)
    'stereo_lateral': 0.070,           # m: robot y of the stereo camera's left eye (cube sideways = this - lateral)
    'stereo_ahead': 0.117,             # m: robot x of the stereo camera: 1.3 cm ahead of the sonar
    'stereo_floor_pick': True,         # floor picks: fix the cube's position with the stereo camera first
    'stereo_standoff': 0.42,           # m from the cube (robot centre) for that look: the camera needs >= 23 cm
    'stereo_match': 0.07,              # m: a stereo cube this close to the arm camera's estimate is that cube
    'find_source_with_stereo': True,   # at the start, turn until the stereo camera sees a box with cubes
    'find_shelf_with_stereo': True,    # cubes picked from the floor: place them on the nearest box the stereo camera finds
    'shelf_search_step_deg': 30.0,
    'floor_search_distance': 0.45,     # m (sonar): back off this far from the shelf to look for a dropped cube
    'stereo_claw_view': False,         # after a pick, show the claws to the stereo camera (an arm move: off)
    'stereo_centre_tolerance': 0.005,  # m: the cube this close to straight ahead before driving in
    'lineup_yaw_tolerance_deg': 3.0,   # and the robot this square to the box (the claws aim across the robot,
                                       # cube_robot_y, so what is left does not matter)
    'lineup_yaw_limit_deg': 4.5,       # more askew than this after all the tries: not lined up
    'slide_speed': 0.20,               # m/s: constant-speed slide pulses, 5.7 rad/s at the wheels, ~24 % duty
    'slide_min_s': 0.04,               # s: the shortest slide pulse (0.8 cm commanded)
    'slide_efficiency': 0.50,          # share of a commanded slide the robot really makes (learned as it goes)
    'turn_speed': 1.3,                 # rad/s: constant-speed turn pulses, 5.1 rad/s at the wheels, ~22 % duty
    'turn_pulse_rate_dps': 85.0,       # deg/s a turn pulse turns once going (learned as it goes)
    'turn_pulse_dead_s': 0.108,        # s: the start of a turn pulse, before it gets going (learned as it goes)
    'pick_stop_margin': 0.012,         # m: stop this much farther than the planner's tightest stop
    'pose_clear': [0.2, 15.7, 31.2, 73.1],   # deg: the claws 4 cm above the hold pose, to back away after a drop
    'held_cube_below_tool': 0.02,      # m: a held cube's bottom below the fingertips' point
    'drop_max_fall': 0.045,            # m: let go from the hold pose if the cube falls at most this far
    'drop_min_stop': 0.045,            # m: the sonar's reading at the drop, at least
    'stereo_f_px': 586.2,              # px: the stereo camera's rectified focal length (640 px wide eyes)
    'stereo_cube_points': 0.12,        # a cube's depth points at least this share of its face's pixels
    'pose_show_stereo': [6.2, 75.0, 33.0, 9.0],   # deg: fingertips ~14 cm ahead of the stereo camera, both in its right eye
    'grasp_side_offset': 0.004,        # m, + = left: the arm's line is this far right of the stereo camera's middle;
                                       # the robot lines up that far off, so the arm comes straight down
    'grasp_reach': -0.003,             # m: fingertips this far beyond the cube's centre (it sits deeper in the claws)
    'colour_modes_file': '/config/colour_modes.yaml',   # the detector's colour samples (for the claw check)
    'min_margin_deg': 3.0,             # servo range kept spare when choosing how close to go
    # the camera's tilt correction in each viewing pose (deg; the servos report no angles), measured
    # from a shelf's floor edge
    'tilt_shelf_high_deg': -1.9,
    'floor_edge_tilt': False,          # measure the tilt from a shelf's floor edge each time
    'tilt_shelf_low_deg': -3.8,
    'fast_speed': 0.18,
    'slow_speed': 0.03,
    # no wheel encoders: the wheels start from rest only at >= 17 % power (~13.5 cm/s), so targets
    # are reached to within these, and fine positions come from the sonar and camera
    'min_tolerance': 0.008,            # m
    'yaw_tolerance': 0.035,            # rad (2 deg)
    'slowest_speed': 0.135,            # m/s the wheels really go at the lowest power (driver min_duty)
    'sonar_lag': 0.3,                  # s from a distance to its sonar reading (median filter): stop early
}


def to_matrix(transform):
    t, q = transform.translation, transform.rotation
    matrix = np.eye(4)
    matrix[:3, :3] = quaternion_matrix(q.x, q.y, q.z, q.w)
    matrix[:3, 3] = [t.x, t.y, t.z]
    return matrix


def shelf_edge_height(views, face_x, heights=np.arange(0.04, 0.22, 0.002)):
    """Height of a shelf's top edge from two camera views of its front face.

    views: [(image, K, camera pose 4x4 optical -> base_footprint)], face_x: the face's distance ahead
    of the robot centre (m, from the sonar). For each candidate height, the point on the face straight
    ahead at that height is projected into both images, and the strength of the horizontal edge on
    that image row is read off (a row profile of vertical gradients, robust over the image width).
    An edge on the face is strong at the same height in both views; an edge elsewhere in the room
    appears at different heights (parallax) and is not. The top edge is the highest strong one
    (books in a stack have edges between them). Returns (height or None, strength, [row in each view]).
    """
    scores, rows = [], []
    for frame, K, pose in views:
        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32), (5, 5), 0)
        gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
        h_img, w_img = gray.shape
        profile = np.percentile(gy[:, int(0.1 * w_img):int(0.9 * w_img)], 60, axis=1)
        profile = profile / (np.percentile(profile, 95) + 1e-6)
        inverse = np.linalg.inv(pose)
        view_rows, score = [], []
        for hh in heights:
            pc = inverse @ np.array([face_x, 0.0, hh, 1.0])
            v = K[1, 1] * pc[1] / pc[2] + K[1, 2] if pc[2] > 0 else -1
            view_rows.append(v)
            score.append(float(profile[int(round(v))]) if 1 <= v < h_img - 1 else 0.0)
        scores.append(np.array(score))
        rows.append(view_rows)
    combined = np.minimum(scores[0], scores[1])
    strong = np.nonzero(combined >= max(0.5 * combined.max(), 0.8))[0]
    if not len(strong):
        return None, float(combined.max()), None
    i = int(strong.max())
    return float(heights[i]), float(combined[i]), [r[i] for r in rows]


class RoomMission(MissionBase):

    def __init__(self):
        super().__init__('room_mission', 'warehouse.yaml')   # MissionBase needs a layout; only its odometry use is kept
        for name, value in PARAMETERS.items():
            self.declare_parameter(name, value)
        self.start = [0.0, 0.0, 0.0]          # no map: the start pose is the origin
        self.room = None                      # the test cell, if given: the start pose is then its start
        name = self.p('layout')
        if name:
            path = name if os.path.isabs(name) else os.path.join(
                get_package_share_directory('masterpi_mission'), 'config', name)
            self.room = RoomLayout.from_file(path, self.sonar_ahead)
            self.start = list(self.room.start)
        self.layout = {'mission': 'room', 'parameters': {n: self.p(n) for n in PARAMETERS},
                       'room_layout': self.room.data if self.room else None}
        self.filled, self.last_grasp, self.top_by_stereo = set(), None, None
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.raw, self.K = None, None
        self.create_subscription(Image, 'wrist_camera/image_raw', lambda m: setattr(self, 'raw', m),
                                 qos_profile_sensor_data)
        self.create_subscription(CameraInfo, 'wrist_camera/camera_info',
                                 lambda m: setattr(self, 'K', np.array(m.k).reshape(3, 3)), qos_profile_sensor_data)
        self.surface_pub = self.create_publisher(Float64, 'wrist_camera/plane_height', 10)
        self.tilt_pub = self.create_publisher(Float64, 'wrist_camera/tilt', 10)
        self.stereo_client = self.create_client(Trigger, 'stereo/measure_box')
        # the driver publishes /battery on every report from the expansion board: no reports, no control
        self.board_seen = None
        self.create_subscription(BatteryState, 'battery',
                                 lambda m: setattr(self, 'board_seen', time.monotonic()), 10)
        self.create_timer(0.5, self.watch_board)
        self.floor_client = self.create_client(Trigger, 'stereo/floor_cubes')
        self.last_stereo, self.cube_inset = None, {}
        self.tilts = {}     # arm pose -> camera tilt correction (rad) measured this run
        self.bridge = CvBridge()
        self.shelf_box = None   # (front face x, top height) in base_footprint while reaching over a shelf

    def p(self, name):
        return self.get_parameter(name).value

    def pose(self, name):
        return [math.radians(v) for v in self.p('pose_' + name)]

    # ----- arm: the real servo range -------------------------------------------------------
    def reachable(self, q):
        limit = math.radians(self.p('joint_limit_deg'))
        if any(abs(v) > limit for v in q):
            return False
        frames = [self.kin.base @ f for f in self.kin.frames(q)]
        elbow, wrist, tcp = frames[2][:3, 3], frames[3][:3, 3], frames[4][:3, 3]
        if any(pt[0] < CHASSIS[0] and pt[2] < CHASSIS[1] for pt in (elbow, wrist, (wrist + tcp) / 2, tcp)):
            return False
        if self.shelf_box is not None:        # over a shelf: elbow, wrist and gripper body 2 cm above its top
            face, top = self.shelf_box
            return all(not (pt[0] > face - 0.01 and pt[2] < top + 0.02) for pt in (elbow, wrist, (wrist + tcp) / 2))
        return True

    def tool_ik(self, x, y, z, phi=math.pi):
        """Closed-form IK (warehouse_robot), keeping to the servos' range and out of the chassis."""
        p = np.array([x, y, z]) - self.kin.base[:3, 3]
        for elbow in (True, False):
            try:
                q = self.kin.analytic_ik(p[0], p[1], p[2], phi, elbow_up=elbow)
            except ValueError:
                continue
            q[3] = wrap(q[3])
            if self.reachable(q):
                return q
        raise ValueError('tool at (%.3f, %.3f, %.3f), gripper %.0f deg: outside the servos\' reach'
                         % (x, y, z, math.degrees(phi)))

    def line_feasible(self, x, y, z0, z1, phi, steps=5):
        try:
            return [self.tool_ik(x, y, z, phi) for z in np.linspace(z0, z1, steps)]
        except ValueError:
            return None

    # ----- base -------------------------------------------------------------------------
    def watch_board(self):
        """Stop the mission when the expansion board stops answering: the wheels and the arm no longer obey."""
        if self.board_seen is None or time.monotonic() - self.board_seen < 3.0 or not rclpy.ok():
            return
        self.board_seen = None
        self.cmd_pub.publish(Twist())
        self.event('stopping: the expansion board has not answered for 3 s, so the wheels and the arm no longer '
                   'obey: switch the board off')
        self.save()
        rclpy.try_shutdown()

    def drive_to(self, x, y, heading_deg, tolerance=0.01, timeout=60.0, watch_sonar=True):
        """MissionBase.drive_to, with the sonar's obstacle stop optional (off next to a cube)."""
        target_yaw = math.radians(heading_deg)
        tolerance, yaw_tolerance = max(tolerance, self.p('min_tolerance')), self.p('yaw_tolerance')
        deadline = self.now() + timeout
        v_max, w_max = self.get_parameter('max_speed').value, self.get_parameter('max_turn').value
        blocked_since = None
        while rclpy.ok() and self.now() < deadline:
            px, py, yaw = self.world_pose()
            ex, ey, eyaw = x - px, y - py, wrap(target_yaw - yaw)
            if math.hypot(ex, ey) < tolerance and abs(eyaw) < yaw_tolerance:
                break
            bx = math.cos(yaw) * ex + math.sin(yaw) * ey
            by = -math.sin(yaw) * ex + math.cos(yaw) * ey
            v = np.array([bx, by]) * 1.5
            if np.linalg.norm(v) > v_max:
                v *= v_max / np.linalg.norm(v)
            w = max(-w_max, min(w_max, 2.0 * eyaw))
            if watch_sonar and v[0] > 0.02 and self.sonar < 0.12:
                if blocked_since is None:
                    blocked_since = self.now()
                    self.event('sonar: something %.0f cm ahead, waiting' % (self.sonar * 100))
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
        self.stop()
        px, py, _ = self.world_pose()
        return math.hypot(x - px, y - py)

    def stop(self):
        self.cmd_pub.publish(Twist())
        time.sleep(0.3)

    def turn_to(self, heading_deg):
        x, y, _ = self.world_pose()
        self.drive_to(x, y, heading_deg, tolerance=0.03)

    def heading_deg(self):
        return math.degrees(self.world_pose()[2])

    def approach(self, heading, distance, max_travel=3.0, timeout=90.0):
        """Drive straight along `heading` (rad) until the sonar reads `distance` (forwards or back)."""
        x0, y0, _ = self.world_pose()
        deadline = self.now() + timeout
        fast, slow = self.p('fast_speed'), self.p('slow_speed')
        first_side, still, moving = None, (self.now(), self.sonar), 0.0
        lag, close, started = self.p('sonar_lag'), False, None
        while rclpy.ok() and self.now() < deadline:
            if math.isfinite(self.sonar):
                close = self.sonar < 0.10
            elif close:       # it read a surface a few cm ahead and now nothing: too close to measure
                self.event('sonar: lost the surface a few cm ahead (too close to measure): stopping')
                break
            gap = self.sonar - distance
            side = gap > 0
            if first_side is None:
                first_side = side
            # there, or just crossed it; the sonar reports late, so stop what the robot covers meanwhile early
            # (only once it is really under way: from standstill the reading is not late, and a short move
            # would otherwise end before it starts)
            under_way = 0.0 if started is None else min(1.0, (self.now() - started) / lag)
            if abs(gap) < 0.004 + lag * moving * under_way or side != first_side:
                break
            # no wheel encoders: the sonar is the only proof the robot moves
            if math.isfinite(self.sonar) and math.isfinite(still[1]) and abs(self.sonar - still[1]) > 0.01:
                still = (self.now(), self.sonar)
            elif self.now() - still[0] > 1.0 and gap < 0 and math.isfinite(self.sonar):
                self.event('sonar: not getting farther (%.2f m): blocked behind, stopping' % self.sonar)
                break
            elif self.now() - still[0] > 1.0 and math.isfinite(self.sonar):
                # at 17 % power the wheels always turn: a reading that does not change means the robot is
                # blocked (or pushing something the sonar does not see). Never push harder.
                self.event('sonar: not getting closer (%.2f m for 1 s): blocked, stopping' % self.sonar)
                break
            x, y, yaw = self.world_pose()
            if math.hypot(x - x0, y - y0) > max_travel:
                self.event('drove %.1f m without reaching the surface: stopping' % max_travel)
                break
            cmd = Twist()
            speed = fast if not math.isfinite(gap) else min(fast, max(slow * 0.5, 0.8 * abs(gap)))
            moving = max(speed, self.p('slowest_speed'))
            cmd.linear.x = float(math.copysign(speed, gap if math.isfinite(gap) else 1.0))
            cmd.angular.z = float(2.0 * wrap(heading - yaw))
            self.cmd_pub.publish(cmd)
            started = started or self.now()
            time.sleep(0.05)
        self.stop()
        return self.sonar_distance(samples=5)

    def sweep(self, centre_deg, half_width, step):
        """Turn through centre +- half_width and read the sonar: [(heading_deg, metres or None)]."""
        readings = []
        for offset in np.arange(-half_width, half_width + 0.1, step):
            heading = centre_deg + offset
            self.turn_to(heading)
            readings.append((heading, self.sonar_distance(samples=5)))
        return readings

    # ----- camera -------------------------------------------------------------------------
    def set_surface(self, height, tilt=0.0):
        """Tell the detector what the cubes stand on (m) and the camera's tilt correction (rad)."""
        for _ in range(3):
            self.surface_pub.publish(Float64(data=float(height)))
            self.tilt_pub.publish(Float64(data=float(tilt)))
            time.sleep(0.05)

    def see_cubes(self, surface, frames=4, timeout=5.0, tilt=0.0):
        """Cubes standing on `surface` (m), averaged over a few frames: [(colour, world x, world y)].
        tilt: the camera's tilt correction in the current arm pose (rad; see tilt_fix)."""
        self.set_surface(surface, tilt)
        clusters, last, start, count = [], None, self.now(), 0
        while self.now() - start < timeout and count < frames:
            data = self.wrist
            if (data and data['stamp'] > start + 0.3 and data['stamp'] != last
                    and abs(data.get('surface', surface) - surface) < 0.001
                    and abs(data.get('tilt', tilt) - tilt) < 1e-4):
                last, count = data['stamp'], count + 1
                for c in data['packages']:
                    if not c.get('on_plane', True):     # located only from its size: not on this surface
                        continue
                    x, y = self.to_world(c['x'], c['y'])
                    for k in clusters:
                        if k['colour'] == c['colour'] and math.hypot(np.mean(k['x']) - x, np.mean(k['y']) - y) < 0.03:
                            k['x'].append(x)
                            k['y'].append(y)
                            break
                    else:
                        clusters.append({'colour': c['colour'], 'x': [x], 'y': [y]})
            time.sleep(0.05)
        need = min(2, max(1, count))
        return [(k['colour'], float(np.mean(k['x'])), float(np.mean(k['y']))) for k in clusters if len(k['x']) >= need]

    def nearest(self, cubes, colour=None, near=None, within=math.inf):
        x, y, _ = self.world_pose()
        ref = near or (x, y)
        options = [(math.hypot(cx - ref[0], cy - ref[1]), c, cx, cy) for c, cx, cy in cubes
                   if colour is None or c == colour]
        options = [o for o in options if o[0] <= within]
        return min(options)[1:] if options else None

    def fresh_frame(self, timeout=4.0):
        """Newest undistorted camera image taken after now, its K and the camera pose in base_footprint."""
        start = self.now()
        while rclpy.ok() and self.now() - start < timeout:
            m = self.raw
            if m is not None and self.K is not None and Time.from_msg(m.header.stamp).nanoseconds * 1e-9 > start + 0.3:
                try:
                    pose = to_matrix(self.tf_buffer.lookup_transform('base_footprint', m.header.frame_id,
                                                                     m.header.stamp, Duration(seconds=0.5)).transform)
                except Exception:
                    pose = to_matrix(self.tf_buffer.lookup_transform('base_footprint', m.header.frame_id,
                                                                     Time()).transform)
                return self.bridge.imgmsg_to_cv2(m, 'bgr8'), self.K.copy(), pose
            time.sleep(0.05)
        return None

    # ----- steps ----------------------------------------------------------------------------
    def look_for_cubes(self, turns=None):
        yaw0 = self.heading_deg()
        for offset in [0.0] + list(self.p('cube_search_turns_deg') if turns is None else turns):
            if offset:
                self.event('no cubes in view: turning %+.0f deg to look' % offset)
                self.turn_to(yaw0 + offset)
            self.arm_to(self.pose('look_floor'), 2.0)
            time.sleep(0.5)
            cubes = [c for c in self.see_cubes(0.0) if not self.is_ignored(c[1], c[2])]
            self.last_floor = cubes
            if cubes:
                x, y, _ = self.world_pose()
                self.event('wrist camera: ' + ', '.join('%s cube %.0f cm away' % (c, 100 * math.hypot(cx - x, cy - y))
                                                        for c, cx, cy in cubes))
                self.snapshot('wrist', 'cubes_seen_%d' % len(self.events))
                return cubes
        self.turn_to(yaw0)          # back to where it looked first
        return []

    def reach_cube(self, cx, cy):
        """Plan the grasp of the floor cube at world (cx, cy). If it is off the arm's sweet spot (pick_x
        straight ahead) or out of reach, first slide the robot (mecanum: forwards and sideways) to bring
        it there. Returns plan_pick's (margin, x, gripper angle, hover) or None."""
        bx, by = self.to_base(cx, cy)
        px = self.p('pick_x')
        plan = self.plan_pick(bx, by)
        if plan is None or math.hypot(bx - px, by) > self.p('pick_tolerance'):
            dx, dy = bx - px, by
            self.event('sliding the robot %.1f cm %s and %.1f cm %s to bring the cube under the gripper'
                       % (abs(dx) * 100, 'forward' if dx > 0 else 'back', abs(dy) * 100, 'left' if dy > 0 else 'right'))
            x, y, yaw = self.world_pose()
            self.drive_to(x + math.cos(yaw) * dx - math.sin(yaw) * dy, y + math.sin(yaw) * dx + math.cos(yaw) * dy,
                          math.degrees(yaw), tolerance=0.004, watch_sonar=False)
            bx, by = self.to_base(cx, cy)
            plan = self.plan_pick(bx, by)
        return plan

    def stereo_floor_cubes(self):
        """Cubes on the floor ahead from the stereo camera (dashboard stereo/floor_cubes), as world (x, y)."""
        if not self.floor_client.wait_for_service(timeout_sec=2.0):
            self.event('stereo camera: its floor-cube service is not running')
            return []
        future = self.floor_client.call_async(Trigger.Request())
        start = time.time()
        while rclpy.ok() and not future.done() and time.time() - start < 10.0:
            time.sleep(0.05)
        if not future.done():
            return []
        result = json.loads(future.result().message)
        x, y, yaw = self.world_pose()
        out = []
        for c in result.get('cubes', []):
            bx, by = self.p('stereo_ahead') + c['ahead'], self.p('stereo_lateral') - c['lateral']
            out.append((x + bx * math.cos(yaw) - by * math.sin(yaw), y + bx * math.sin(yaw) + by * math.cos(yaw)))
        return out

    def match_stereo(self, cx, cy, found):
        """The stereo cube that is the arm camera's cube at (cx, cy). The arm camera's offsets are mostly the
        same for all cubes, so each candidate's offset is also tried on the other cubes the arm camera saw
        (each should land on a stereo cube, if in its view). The (x, y) or None."""
        x, y, _ = self.world_pose()
        window = 0.08 + 0.15 * math.hypot(cx - x, cy - y)
        others = [(a[1], a[2]) for a in self.last_floor if math.hypot(a[1] - cx, a[2] - cy) > 0.02]
        best, best_score = None, math.inf
        for sx, sy in found:
            ox, oy = sx - cx, sy - cy
            if math.hypot(ox, oy) > window:
                continue
            score = math.hypot(ox, oy) * 0.5 + sum(
                min([0.06] + [math.hypot(ax + ox - tx, ay + oy - ty) for tx, ty in found]) for ax, ay in others)
            if score < best_score:
                best, best_score = (sx, sy), score
        return best

    def stereo_fix(self, colour, cx, cy):
        """The floor cube's position from the stereo camera: turn to the arm camera's estimate, look, match,
        then drive to stereo_standoff from it and look again. (cx, cy, True) with the stereo's position;
        (cx, cy, False) when the stereo camera cannot tell; (cx, cy, None) when the cube is not on the floor
        (the sonar meets something before it, or the stereo camera sees no floor cube there)."""
        x, y, _ = self.world_pose()
        heading = math.atan2(cy - y, cx - x)
        dist = math.hypot(cx - x, cy - y)
        far = self.p('stereo_standoff')
        self.arm_to(self.pose('carry'), 1.5)
        # a cube on top of a box looks far away to the arm camera (it assumes the floor): the sonar then
        # sees the box well before the cube
        self.turn_to(math.degrees(heading))
        ahead = self.sonar_distance(samples=5)
        if ahead is not None and self.sonar_ahead + ahead < dist - 0.10:
            self.event('sonar: something %.0f cm ahead, before the %s cube (%.0f cm away): it is not on the floor'
                       % (ahead * 100, colour, dist * 100))
            return cx, cy, None
        if dist - self.p('stereo_ahead') > 0.85:        # bring it into the stereo camera's range first
            self.drive_to(cx - 0.75 * math.cos(heading), cy - 0.75 * math.sin(heading), math.degrees(heading),
                          tolerance=0.02, watch_sonar=True)
            time.sleep(0.4)
        found = self.stereo_floor_cubes()
        best = self.match_stereo(cx, cy, found)
        if best is None:
            self.event('stereo camera: no floor cube where the arm camera sees the %s one (%d other%s seen): '
                       'not on the floor' % (colour, len(found), '' if len(found) == 1 else 's'))
            return cx, cy, None
        self.event('stereo camera: the %s cube is %.1f cm from the arm camera\'s estimate' % (
            colour, 100 * math.hypot(best[0] - cx, best[1] - cy)))
        x, y, _ = self.world_pose()
        if abs(math.hypot(best[0] - x, best[1] - y) - far) > 0.03:      # closer, for a sharper look
            heading = math.atan2(best[1] - y, best[0] - x)
            self.drive_to(best[0] - far * math.cos(heading), best[1] - far * math.sin(heading),
                          math.degrees(heading), tolerance=0.01, watch_sonar=True)
            time.sleep(0.4)
            again = min(self.stereo_floor_cubes(), default=None,
                        key=lambda q: math.hypot(q[0] - best[0], q[1] - best[1]))
            if again is not None and math.hypot(again[0] - best[0], again[1] - best[1]) < 0.05:
                self.event('stereo camera, closer: %.1f cm from its first look' % (
                    100 * math.hypot(again[0] - best[0], again[1] - best[1])))
                best = again
        bx, by = self.to_base(*best)
        self.event('stereo camera: the %s cube is %.0f cm ahead, %+.1f cm sideways' % (colour, bx * 100, by * 100))
        return best[0], best[1], True

    def pick(self, colour, cx, cy):
        """Drive up to the cube, check it close up, grasp it, lift it. True if it left the floor."""
        fixed = False
        if self.p('stereo_floor_pick'):
            x0, y0 = cx, cy
            cx, cy, fixed = self.stereo_fix(colour, cx, cy)
            if fixed is None:
                self.ignored.append((x0, y0))
                return False
        x, y, _ = self.world_pose()
        heading = math.atan2(cy - y, cx - x)
        standoff = self.p('standoff')
        self.arm_to(self.pose('look_near'), 1.5)
        self.event('driving to %.0f cm from the %s cube' % (standoff * 100, colour))
        self.drive_to(cx - standoff * math.cos(heading), cy - standoff * math.sin(heading),
                      math.degrees(heading), tolerance=0.01, watch_sonar=False)
        time.sleep(0.4)
        seen = self.nearest(self.see_cubes(0.0), colour, near=(cx, cy), within=0.08)
        if seen and fixed:
            self.event('close look: the arm camera puts the %s cube %.1f cm from the stereo position (keeping that)'
                       % (colour, 100 * math.hypot(seen[1] - cx, seen[2] - cy)))
        elif seen:
            self.event('close look: the %s cube is %.1f cm from the first estimate' % (
                colour, 100 * math.hypot(seen[1] - cx, seen[2] - cy)))
            cx, cy = seen[1], seen[2]
        else:
            self.event('close look: %s cube not in view, keeping the first estimate' % colour)
        # line up: cube straight ahead at pick_x
        x, y, _ = self.world_pose()
        heading = math.atan2(cy - y, cx - x)
        px = self.p('pick_x')
        self.event('lining up: the %s cube %.0f cm ahead of the robot centre' % (colour, px * 100))
        self.drive_to(cx - px * math.cos(heading), cy - px * math.sin(heading), math.degrees(heading),
                      tolerance=0.005, watch_sonar=False)
        grasp = self.p('grasp_z')
        self.gripper(self.p('gripper_open'), wait=0.3)
        plan = self.reach_cube(cx, cy)
        if plan is None:
            self.event('cannot get the arm above the %s cube' % colour)
            return False
        _, _, phi, gap = plan
        bx, by = self.to_base(cx, cy)
        self.arm_to(self.tool_ik(bx, by, grasp + gap, phi), 2.5)
        time.sleep(0.4)
        close = self.nearest(self.see_cubes(0.0, frames=3), colour, near=(cx, cy), within=0.05)
        if close and fixed:
            self.event('from above: the arm camera puts it %.1f cm off (keeping the stereo position)'
                       % (100 * math.hypot(close[1] - cx, close[2] - cy)))
        elif close:
            self.event('from above: correcting the grasp by %.1f cm' % (100 * math.hypot(close[1] - cx, close[2] - cy)))
            cx, cy = close[1], close[2]
            plan = self.reach_cube(cx, cy)
            if plan is None:
                self.event('the %s cube is outside the arm\'s reach' % colour)
                return False
            _, _, phi, gap = plan
        bx, by = self.to_base(cx, cy)
        hover = grasp + gap
        self.arm_to(self.tool_ik(bx, by, hover, phi), 1.0)
        self.event('picking the %s cube: gripper %.0f deg from up, straight down (Jacobian IK)'
                   % (colour, math.degrees(phi)))
        self.tool_line((bx, by, hover), (bx, by, grasp), 2.5, 'pick %s: descend' % colour, phi)
        self.gripper(self.p('gripper_grip'), wait=1.0)
        self.tool_line((bx, by, grasp), (bx, by, hover + 0.03), 2.0, 'pick %s: lift' % colour, phi)
        self.arm_to(self.pose('look_near'), 2.0)
        time.sleep(0.4)
        still = self.nearest(self.see_cubes(0.0, frames=3), colour, near=(cx, cy), within=0.04)
        self.snapshot('wrist', 'after_pick_%s_%d' % (colour, len(self.events)))
        if still:
            self.event('the %s cube is still on the floor: the grasp missed' % colour)
            self.gripper(self.p('gripper_release'), wait=0.3)
            return False
        self.arm_to(self.pose('carry'), 2.0)
        time.sleep(0.5)
        if self.holding(colour) is False:       # gone from its spot is not proof: it may have been pushed
            self.event('the %s cube is not between the claws: the grasp missed' % colour)
            self.gripper(self.p('gripper_release'), wait=0.3)
            return False
        self.event('holding the %s cube' % colour)
        return True

    def find_shelf(self, facing=None):
        """Turn to the shelf straight behind (facing, rad; default shelf_heading_deg) and drive to look_distance."""
        self.arm_to(self.pose('carry'), 1.5)
        if facing is None:
            facing = math.radians(self.p('shelf_heading_deg'))
        self.event('turning around to the shelf behind (heading %.0f deg)' % math.degrees(wrap(facing)))
        self.turn_to(math.degrees(facing))
        d = self.sonar_distance(samples=8)
        if d is None or d > self.p('max_shelf_distance'):
            self.event('no surface within %.1f m behind: no shelf' % self.p('max_shelf_distance'))
            return None
        got = self.approach(facing, self.p('look_distance'), max_travel=d + 0.3)
        self.event('in front of the shelf: sonar %.2f m' % (got or math.nan))
        return facing

    def stereo_box(self):
        """The box face ahead from the stereo camera (the dashboard's stereo/measure_box): a dict with face,
        above, height (m), yaw and tilt (deg), or None. The stereo camera is fixed to the chassis, so its
        heights do not depend on the arm servos' angles."""
        if not self.stereo_client.wait_for_service(timeout_sec=2.0):
            self.event('stereo camera: its measuring service is not running')
            return None
        sonar = self.sonar_distance(samples=5)
        for _ in range(2):
            future = self.stereo_client.call_async(Trigger.Request())
            start = time.time()
            while rclpy.ok() and not future.done() and time.time() - start < 10.0:
                time.sleep(0.05)
            if not future.done():
                continue
            result = json.loads(future.result().message)
            if 'error' not in result and 'height' in result:
                result['cubes'] = self.real_cubes(result.get('cubes', []))
                self.last_stereo = result
                self.event('stereo camera: box top %.1f cm high, its face %.1f cm from the camera (sonar %s), '
                           'robot turned %+.1f deg from square%s' % (
                               result['height'] * 100, result['face'] * 100,
                               '%.1f cm' % (sonar * 100) if sonar else 'none', result['yaw'],
                               '; cubes on it: ' + ', '.join('%.1f cm in at %+.1f cm' % (
                                   c['inset'] * 100, (self.p('stereo_lateral') - c['lateral']) * 100)
                                   for c in result['cubes']) if result.get('cubes') else ''))
                return result
            self.event('stereo camera: %s' % result.get('error', 'no height (camera_height not set)'))
        return None

    def real_cubes(self, cubes):
        """The stereo camera's cubes with enough depth points for a 33 mm cube at their distance (a real cube
        matches 26-80% of its face's pixels, 1100-3400 points at 30 cm)."""
        keep = []
        for c in cubes:
            z = (c.get('at') or [0, 0, 0])[2]
            need = self.p('stereo_cube_points') * (self.p('stereo_f_px') * CUBE / z) ** 2 if z > 0.05 else 0
            if c.get('points', need) >= need:
                keep.append(c)
            else:
                self.event('stereo camera: ignoring a "cube" %.1f cm in at %+.1f cm: %d depth points, a cube there '
                           'has %.0f or more' % (c['inset'] * 100, (self.p('stereo_lateral') - c['lateral']) * 100,
                                                 c['points'], need))
        return keep

    def measure_shelf(self):
        """Height of the shelf's top edge: from the stereo camera, else the highest edge at the sonar's
        distance in two arm-camera views."""
        d = self.sonar_distance(samples=8)
        if d is None:
            return None, None
        face_x = self.sonar_ahead + d
        stereo = self.stereo_box()
        if stereo is not None and 0.05 <= stereo['height'] <= self.p('max_shelf_height') + 0.03:
            self.event('shelf: front face %.0f cm ahead, top %.1f cm high (stereo camera)' % (face_x * 100, stereo['height'] * 100))
            return stereo['height'], face_x
        views = []
        for name in ('shelf_high', 'shelf_low'):
            self.arm_to(self.pose(name), 2.0)
            time.sleep(0.6)
            view = self.fresh_frame()
            if view is None:
                self.event('no camera image: cannot measure the shelf')
                return None, face_x
            fixed, _ = self.tilt_fix(view[0], view[1], view[2], face_x, name)
            views.append((view[0], view[1], fixed))
        height, strength, rows = shelf_edge_height(views, face_x)
        if height is None:
            self.event('shelf: no edge at the sonar distance in both views (best %.2f)' % strength)
            return None, face_x
        for k, (frame, _, _) in enumerate(views):
            v = int(round(rows[k]))
            marked = frame.copy()
            cv2.line(marked, (0, v), (marked.shape[1], v), (0, 255, 255), 2)
            cv2.putText(marked, 'shelf top %.1f cm at %.0f cm' % (height * 100, face_x * 100), (8, max(20, v - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.imwrite(os.path.join(self.run_dir, 'shelf_edge_view%d_%d.png' % (k + 1, len(self.events))), marked)
        self.event('shelf: front face %.0f cm ahead, top %.1f cm high (edge strength %.2f)'
                   % (face_x * 100, height * 100, strength))
        return height, face_x

    def cubes_on_shelf(self, height, face_x):
        """Base-frame y of the cubes already on the shelf top (seen from the high view)."""
        self.arm_to(self.pose('shelf_high'), 1.5)
        time.sleep(0.4)
        ys = []
        for c, wx, wy in self.see_cubes(height, frames=4, tilt=self.tilt('shelf_high')):
            bx, by = self.to_base(wx, wy)
            if face_x - 0.02 <= bx <= face_x + 0.5 and abs(by) < 0.5:
                ys.append(by)
        self.event('on the shelf already: ' + (', '.join('cube at %+.0f cm' % (y * 100) for y in ys) or 'nothing'))
        return ys

    def decide_spot(self, ys):
        """Side by side: the free spot next to the cubes already there, nearest the robot's centre line."""
        s = self.p('slot_spacing')
        if not ys:
            return 0.0
        candidates = sorted({round(y + d, 3) for y in ys for d in (s, -s)}, key=abs)
        for c in candidates:
            if all(abs(c - y) > 0.8 * s for y in ys):
                return c
        return candidates[0]

    # ----- cubes on a shelf ahead (the source shelf) ----------------------------------------
    def cube_source(self):
        """'floor' or 'shelf': where the cubes the robot starts facing stand."""
        mode = self.p('cubes_on')
        if mode in ('floor', 'shelf'):
            return mode
        ahead = self.sonar_distance(samples=8)
        self.arm_to(self.pose('look_floor'), 2.0)
        time.sleep(0.5)
        floor = [self.to_base(cx, cy)[0] for _, cx, cy in self.see_cubes(0.0)]
        face = self.sonar_ahead + ahead if ahead is not None else math.inf
        surface = ahead is not None and ahead < self.p('max_shelf_distance')
        on_floor = [x for x in floor if x < face + 0.10]
        self.event('sonar ahead: %s; cubes on the floor (camera): %s' % (
            '%.2f m' % ahead if ahead is not None else 'nothing', ', '.join('%.0f cm' % (x * 100) for x in floor) or 'none'))
        source = 'shelf' if surface and not on_floor else 'floor'
        self.event('the cubes are on %s' % ('the surface ahead (source shelf)' if source == 'shelf' else 'the floor'))
        return source

    def tilt_fix(self, frame, K, cam, face_x, name):
        """Correct the modelled camera tilt from a view of a shelf face face_x m ahead: its bottom edge is
        on the floor (height 0). The edge is the lowest horizontal edge across a good part of the image
        width (the shelf may be off to one side) near where the stored tilt puts it. Out of view, or
        implausible: the pose's stored tilt (tilt_<pose>_deg). Returns (pose, tilt rad)."""
        stored = math.radians(self.p('tilt_%s_deg' % name)) if ('tilt_%s_deg' % name) in PARAMETERS else 0.0
        if not self.p('floor_edge_tilt'):
            return tilted(cam, stored), stored
        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32), (5, 5), 0)
        gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
        h_img, w_img = gray.shape
        # the image border, where undistortion leaves a dark rim, is left out
        profile = np.percentile(gy[:, int(0.05 * w_img):int(0.95 * w_img)], 75, axis=1)
        v0 = row_of(K, tilted(cam, stored), face_x, 0.0)
        lo, hi = (int(max(15, v0 - 35)), int(min(h_img - 30, v0 + 35))) if v0 is not None else (0, 0)
        window = profile[lo:hi] if hi - lo > 20 else np.zeros(1)
        if window.max() < 4.0:
            self.event('camera tilt (%s view): floor edge out of view: using the stored %+.1f deg' % (name, math.degrees(stored)))
            return tilted(cam, self.tilts.get(name, stored)), self.tilts.get(name, stored)
        vb = lo + int(np.nonzero(window >= 0.5 * window.max())[0].max())
        angles = stored + np.radians(np.arange(-5.0, 5.01, 0.05))
        angle = float(min(angles, key=lambda a: abs(height_at_row(K, tilted(cam, a), vb, face_x))))
        if abs(angle - stored) > math.radians(4.9):
            self.event('camera tilt (%s view): the edge at row %d is over 5 deg from the stored %+.1f deg: using that'
                       % (name, vb, math.degrees(stored)))
            return tilted(cam, self.tilts.get(name, stored)), self.tilts.get(name, stored)
        marked = frame.copy()
        cv2.line(marked, (0, vb), (w_img, vb), (0, 255, 255), 2)
        cv2.putText(marked, 'floor edge: tilt %+.1f deg' % math.degrees(angle), (8, max(20, vb - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.imwrite(os.path.join(self.run_dir, 'tilt_%s_%d.png' % (name, len(self.events))), marked)
        self.tilts[name] = angle
        self.event('camera tilt (%s view): floor edge at row %d: corrected by %+.1f deg (stored %+.1f)'
                   % (name, vb, math.degrees(angle), math.degrees(stored)))
        return tilted(cam, angle), angle

    def tilt(self, pose):
        """The camera tilt correction (rad) for an arm pose: measured this run, else stored, else 0."""
        stored = ('tilt_%s_deg' % pose) in PARAMETERS
        return self.tilts.get(pose, math.radians(self.p('tilt_%s_deg' % pose)) if stored else 0.0)

    def top_edge_height(self, frame, K, cam, face_x, guess, boxes):
        """The shelf top's height from its front edge in a close view: the edge is at the face (sonar) and
        below the cubes standing on it; beside them (their shadows lie below them) it is the strongest
        horizontal edge between the cubes' bottoms and where a top 3 cm lower than `guess` would be.
        Close up, a degree of camera tilt is only ~3 mm of height. None if not found."""
        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32), (5, 5), 0)
        gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
        h_img, w_img = gray.shape
        bottom = max(b[1] + b[3] for b in boxes)
        v_low = row_of(K, cam, face_x, guess - 0.03)
        if v_low is None:
            return None
        lo, hi = int(bottom + 3), int(min(h_img - 20, v_low))
        cols = np.ones(w_img, bool)
        for x, _, w, _ in boxes:
            cols[max(0, int(x) - 10):int(x + w) + 10] = False
        cols[:30] = cols[-30:] = False
        if hi - lo < 5 or cols.sum() < 60:
            return None
        profile = np.median(gy[lo:hi][:, cols], axis=1)
        if profile.max() < 6.0:
            return None
        row = lo + int(np.argmax(profile))
        marked = frame.copy()
        cv2.line(marked, (0, row), (w_img, row), (0, 255, 255), 1)
        cv2.imwrite(os.path.join(self.run_dir, 'top_edge_%d.png' % len(self.events)), marked)
        return height_at_row(K, cam, row, face_x)

    def square_up(self, heading):
        """Turn the robot square to the box face ahead, by the stereo camera's yaw against it, and return the
        heading to drive along from now on (rad). After a turn, a reading outside 0.2-2.5 times the turn, and
        square_trust_deg more, is of another face: not trusted, and twice in a row ends the squaring up. Faces
        that cannot be a box the arm works on are not read at all (box_ahead)."""
        last, turned, secs, doubtful, misses = None, 0.0, 0.0, 0, 0
        for _ in range(12):
            box = self.box_ahead()
            if box is None:
                misses += 1
                if misses >= 2:
                    break
                continue
            misses = 0
            yaw = box['yaw']
            if last is not None:
                lo, hi = sorted((last - 0.2 * turned, last - 2.5 * turned))
                trust = self.p('square_trust_deg')
                if not lo - trust <= yaw <= hi + trust:
                    doubtful += 1
                    self.event('squaring up: the stereo camera reads %+.1f deg where the last turn should have left '
                               '%+.1f to %+.1f: another face, not trusted' % (yaw, lo, hi))
                    if doubtful >= 2:
                        break
                    continue
                doubtful = 0
                self.learn_turn((last - yaw) * math.copysign(1.0, turned), secs)
            if abs(yaw) < self.p('square_tolerance_deg'):
                break
            last = yaw
            # small steps, a look after each: turn slowly until the camera sees it right
            turn = turned = max(-self.p('square_step_deg'), min(self.p('square_step_deg'), yaw))
            self.event('squaring up to the box: turning %+.1f deg (the stereo camera reads %+.1f)' % (turn, yaw))
            # constant-speed pulses: turn_to's slow end stalls in the wheels' dead band
            secs = self.turn_step(turn)
        return math.radians(self.heading_deg()) if last is not None else heading

    def turn_step(self, deg):
        """One constant-speed turn pulse of about `deg` (+ = left); its length (s): the time the robot takes to
        get going, plus `deg` at the rate it turns once going."""
        eff = self.lineup_eff()
        rate = eff.get('rate', self.p('turn_pulse_rate_dps'))
        secs = min(3.0, eff.get('dead', self.p('turn_pulse_dead_s')) + abs(deg) / rate)
        self.pulse(0.0, 0.0, math.copysign(self.p('turn_speed'), deg), secs)
        return secs

    def learn_turn(self, turned, secs):
        """A turn pulse of `secs` turned the robot `turned` deg (by the stereo camera): the rate used from now on."""
        eff = self.lineup_eff()
        dead = eff.get('dead', self.p('turn_pulse_dead_s'))
        rate = eff.get('rate', self.p('turn_pulse_rate_dps'))
        if turned < 1.0:                      # it did not turn: the wheels need longer to get going
            eff['dead'] = min(0.2, dead + 0.02)
            return
        if secs - dead < 0.08:
            # a short pulse: its length is mostly the start, so learn that
            eff['dead'] = min(0.2, max(0.02, 0.5 * dead + 0.5 * (secs - turned / rate)))
            return
        eff['rate'] = 0.5 * rate + 0.5 * min(150.0, max(25.0, turned / (secs - dead)))

    def box_ahead(self):
        """The stereo camera's box face ahead, if it can be a box the arm works on: its top within the arm's heights
        and at most stereo_max_face away. Else None."""
        box = self.stereo_box()
        if box is None or 'height' not in box:
            return box
        lo, hi = self.p('min_shelf_height') - 0.03, self.p('max_shelf_height') + 0.03
        if lo <= box['height'] <= hi and box.get('face', 0.0) <= self.p('stereo_max_face'):
            return box
        self.event('stereo camera: a face %.1f cm high %.0f cm away is not a box the arm works on: not used'
                   % (box['height'] * 100, box.get('face', 0.0) * 100))
        self.last_stereo = None        # not an earlier reading either: that was of another box (or place)
        return None

    def look_for_box(self, what, sides=((-1.0, 56.0), (1.0, 56.0))):
        """After a turn: if the stereo camera sees no box face, turn in search_step_deg steps, looking after
        each, to one side up to its reach (deg) and back, then to the next. The face found, or None (the
        robot is then back where it started)."""
        box = self.box_ahead()
        if box is not None:
            return box
        step = self.p('search_step_deg')
        for side, reach in sides:
            turned = 0.0
            while turned + step <= reach + 0.1:
                self.turn_step(side * step)
                turned += step
                box = self.box_ahead()
                if box is not None:
                    self.event('found %s after turning %+.0f deg more in small steps' % (what, side * turned))
                    return box
            self.turn_step(-side * turned)
        self.event('no box face found turning %s' % ', '.join('%+.0f deg' % (side * reach) for side, reach in sides))
        return None

    def turn_around_to(self, facing_deg, what):
        """Turn around and make sure the box is seen: turn turn_around_short_deg less, then on in small steps,
        a stereo look after each, until the box is in view; if it is not, back and the other way. The face
        found, or None."""
        now = self.heading_deg()
        delta = math.degrees(wrap(math.radians(facing_deg - now)))
        side = 1.0 if delta >= 0 else -1.0
        short = min(self.p('turn_around_short_deg'), max(0.0, abs(delta) - 60.0))
        amount = min(abs(delta), (abs(delta) - short) * self.p('turn_around_gain'))   # never past the box
        self.event('turning around to %s: %.0f deg (odometry; really ~%.0f), then on in small steps until the stereo '
                   'camera sees it' % (what, amount, amount / self.p('turn_around_gain')))
        self.turn_to(now + side * amount / 2)     # in two halves: past 180 deg drive_to would turn the short way
        self.turn_to(now + side * amount)
        # on the same way first (the turn falls short of the box by design), at most 90 deg: farther round is the
        # other box; back the other way only if the turn went past it
        return self.look_for_box(what, sides=((side, short + 70.0), (-side, 50.0)))

    def dock_source(self):
        """Drive to look_distance from the source shelf ahead, keeping the start heading: (heading, look point)."""
        self.arm_to(self.pose('carry'), 1.5)
        d = self.sonar_distance(samples=8)
        if d is None:
            self.event('nothing ahead for the sonar: no source shelf')
            return None
        heading = math.radians(self.heading_deg())
        got, look = d, self.p('look_distance')
        if abs(d - look) > 0.02:            # backwards only a little: the other shelf may be right behind
            got = self.approach(heading, look, max_travel=d + 0.3 if d > look else look - d + 0.03)
        self.event('at the source shelf: sonar %.2f m' % (got or math.nan))
        heading = self.square_up(heading)
        x, y, _ = self.world_pose()
        return heading, (x, y)

    # ----- cubes in 3-D from two arm-camera views (motion stereo) -------------------------
    def camera_in_base(self):
        frame = self.raw.header.frame_id if self.raw is not None else 'wrist_camera_optical_frame'
        return to_matrix(self.tf_buffer.lookup_transform('base_footprint', frame, Time()).transform)

    def blob_view(self, frames=5, timeout=5.0):
        """The detector's cubes as image centres, median over a few frames: [(colour, u, v)]."""
        clusters, last, start, count = [], None, self.now(), 0
        while self.now() - start < timeout and count < frames:
            data = self.wrist
            if data and data['stamp'] > start + 0.3 and data['stamp'] != last:
                last, count = data['stamp'], count + 1
                for c in data['packages']:
                    for k in clusters:
                        if k['colour'] == c['colour'] and math.hypot(np.median(k['u']) - c['u'], np.median(k['v']) - c['v']) < 25:
                            k['u'].append(c['u'])
                            k['v'].append(c['v'])
                            k['box'].append(c.get('box'))
                            break
                    else:
                        clusters.append({'colour': c['colour'], 'u': [c['u']], 'v': [c['v']], 'box': [c.get('box')]})
            time.sleep(0.05)
        need = min(2, max(1, count))
        return [(k['colour'], float(np.median(k['u'])), float(np.median(k['v'])),
                 tuple(np.median([b for b in k['box'] if b], axis=0)) if any(k['box']) else None)
                for k in clusters if len(k['u']) >= need]

    def locate_cubes(self, heading, known_height=None):
        """The cubes on the surface ahead, from two arm-camera views (shelf_high pose): one from where the
        robot is and one closer (second_look_distance; the sonar measures the step). The height they stand
        on comes from triangulating the cubes seen in both, else from their size in the image. Their
        positions come from the closer view on that height, where the camera looks down more steeply.
        Returns ([(colour, base x, base y)] in the current base frame, height, sonar now) or ([], None, d).
        The height comes from the stereo camera when it measures one; known_height (the layout's ruler
        height) overrides both, and self.top_by_stereo keeps the stereo camera's for checking it."""
        self.top_by_stereo = None
        stereo = self.stereo_box()
        self.arm_to(self.pose('shelf_high'), 1.5)
        self.set_surface(0.10)
        time.sleep(0.6)
        d1 = self.sonar_distance(samples=10)
        first, view = self.blob_view(), self.fresh_frame()
        if d1 is None or not first or self.K is None or view is None:
            self.event('first view: %s' % ('no sonar reading' if d1 is None else 'no cubes in the arm camera'))
            return [], None, d1
        self.snapshot('wrist', 'source_view1_%d' % len(self.events))
        cam, tilt = self.tilt_fix(view[0], view[1], view[2], self.sonar_ahead + d1, 'shelf_high')
        width = view[0].shape[1]
        target = max(0.12, min(self.p('second_look_distance'), d1 - 0.12))   # a long step: better parallax
        self.approach(heading, target, max_travel=d1 - target + 0.05)
        time.sleep(0.6)
        d2 = self.sonar_distance(samples=10)
        second, close_view = self.blob_view(), self.fresh_frame()
        self.snapshot('wrist', 'source_view2_%d' % len(self.events))
        if d2 is None or d1 - d2 < 0.03:
            self.event('second view: the robot did not get closer (sonar %s)' % ('%.3f -> %.3f' % (d1, d2) if d2 else 'lost'))
            return [], None, d2
        delta = d1 - d2
        Kinv, R, c1 = np.linalg.inv(self.K), cam[:3, :3], cam[:3, 3]
        c2 = c1 + np.array([delta, 0.0, 0.0])        # the camera after the step, in the first base frame
        triangulated, sized = [], []
        for colour, u1, v1, box1 in first:
            r1 = R @ Kinv @ np.array([u1, v1, 1.0])
            best = None
            for colour2, u2, v2, _ in second:
                if colour2 != colour:
                    continue
                r2 = R @ Kinv @ np.array([u2, v2, 1.0])
                w0 = c1 - c2
                a, b, cc, d, e = r1 @ r1, r1 @ r2, r2 @ r2, r1 @ w0, r2 @ w0
                den = a * cc - b * b
                if abs(den) < 1e-12:
                    continue
                s1, t2 = (b * e - cc * d) / den, (a * e - b * d) / den
                gap = float(np.linalg.norm(c1 + s1 * r1 - c2 - t2 * r2))
                if s1 > 0 and t2 > 0 and (best is None or gap < best[0]):
                    best = (gap, float((c1 + s1 * r1 + c2 + t2 * r2)[2] / 2))
            if best and best[0] < 0.02:
                triangulated.append((colour, best[1] - self.p('cube_blob_height')))
        for blobs in (first, second):
            for colour, _, _, box in blobs:
                centre = locate_by_size(self.K, cam, box, width) if box else None
                if centre is not None:
                    sized.append((colour, float(centre[2]) - CUBE / 2))
        # only heights a shelf could have (and the arm could reach): a bad match gives nonsense
        triangulated = [(c, z) for c, z in triangulated if 0.05 <= z <= 0.20]
        sized = [(c, z) for c, z in sized if 0.05 <= z <= 0.20]
        if triangulated:
            height, how = float(np.median([z for _, z in triangulated])), 'two views: ' + ', '.join(
                '%s %.1f' % (c, z * 100) for c, z in triangulated)
        elif sized:
            height, how = float(np.median([z for _, z in sized])), 'their size: ' + ', '.join(
                '%s %.1f' % (c, z * 100) for c, z in sized)
        else:
            height, how = 0.15, 'nothing else: a typical 15'
        boxes = [b for _, _, _, b in second if b]
        if close_view is not None and boxes:
            edge = self.top_edge_height(close_view[0], close_view[1], cam, self.sonar_ahead + d2, height, boxes)
            if edge is not None and height - 0.03 <= edge <= height + 0.01:
                how = 'its front edge %.1f; %s' % (edge * 100, how)
                height = edge
        if stereo is not None and self.p('min_shelf_height') - 0.02 <= stereo['height'] <= self.p('max_shelf_height') + 0.03:
            how = 'the stereo camera %.1f; arm camera: %s' % (stereo['height'] * 100, how)
            height = stereo['height']
            self.top_by_stereo = height
        if known_height is not None:
            how = 'the layout %.1f; measured %.1f from %s' % (known_height * 100, height * 100, how)
            height = known_height
        cubes = []
        cam2 = cam.copy()       # the camera now: the arm has not moved, the robot has
        for colour, u, v, _ in second:
            point = locate_on_floor(self.K, cam2, u, v, height + self.p('cube_blob_height'))
            if point is not None:
                cubes.append((colour, float(point[0]), float(point[1])))
        for colour, u, v, _ in first:       # cubes only the far view saw (off to the side in the close one)
            point = locate_on_floor(self.K, cam, u, v, height + self.p('cube_blob_height'))
            if point is not None and not any(c == colour and math.hypot(x - point[0] + delta, y - point[1]) < 0.05
                                             for c, x, y in cubes):
                cubes.append((colour, float(point[0]) - delta, float(point[1])))
        self.event('cubes stand %.1f cm up (from %s cm); tilt %+.1f deg; two views %.1f cm apart'
                   % (height * 100, how, math.degrees(tilt), delta * 100))
        return cubes, height, d2

    def source_cubes(self, heading, known_height=None):
        """Cubes on the source shelf ahead: ([(colour, world x, world y)], shelf top height or None)."""
        found, height, d = self.locate_cubes(heading, known_height)
        if not found or d is None:
            return [], None
        face = self.sonar_ahead + d
        # how far in each cube stands, from the stereo camera: the stereo cube at the arm camera's sideways position
        self.cube_inset = {}
        for c, x, y in found:
            near = [k for k in (self.last_stereo or {}).get('cubes', [])
                    if abs(self.p('stereo_lateral') - k['lateral'] - y) < 0.03]
            if near:
                k = min(near, key=lambda k: abs(self.p('stereo_lateral') - k['lateral'] - y))
                self.cube_inset[c] = k['inset']
                self.event('the %s cube: %.1f cm in (stereo camera; arm camera %.1f cm)' % (c, k['inset'] * 100, (x - CUBE / 2 - face) * 100))
                found = [(c2, face + k['inset'] + CUBE / 2 if c2 == c else x2, y2) for c2, x2, y2 in found]
        # on the surface ahead (a flush cube can read slightly in front of its face)
        on = [(c, x, y) for c, x, y in found if face - 0.03 <= x <= face + 0.40 and abs(y) < 0.4]
        if not on:
            self.event('no cube on the surface %.0f cm ahead: %s' % (face * 100, ', '.join(
                '%s %.0f cm in' % (c, (x - face) * 100) for c, x, _ in found)))
            return [], None
        self.event('source shelf: top %.1f cm high; %s' % (height * 100, ', '.join(
            '%s %.0f cm in, %+.0f cm' % (c, (x - face) * 100, y * 100) for c, x, y in on)))
        return [(c,) + tuple(self.to_world(x, y)) for c, x, y in on], height

    def plan_shelf_pick(self, depth, height, xs=None):
        """(margin, tool x, gripper angle, hover) to lift a cube `depth` m in from the front edge of a shelf
        `height` m high (or put one there), the robot's front >= min_front_gap from the shelf face.
        The gripper comes down over the cube as steeply as the servos allow (nearly level,
        it comes at the cube, and its servo and the camera push the cube and the box): of the robot
        positions, the one allowing the steepest gripper angle with min_margin_deg spare (then the largest
        margin). How steep depends on the shelf: ~25 deg below level on a 6 in box, ~60 on a 3.5 in one."""
        z, need = height + self.p('shelf_grasp_z'), math.radians(self.p('min_margin_deg'))
        phis, hovers = range(90, 181, 5), (self.p('hover'), 0.04, 0.03)
        slack = 0.0
        if xs is None:
            xs = [x for x in np.arange(0.15, 0.2701, 0.005) if x - depth >= self.sonar_ahead + self.p('min_front_gap')]
            slack = self.p('reach_slack')   # then a little farther back, so stopping a bit near is still in reach
        best = None
        for x in xs:
            self.shelf_box = (x - depth, height)
            plan = self.plan_line(0.0, z, [x], phis, hovers, steepest=True)
            if plan is None:
                continue
            key = (plan[0] >= need, round(math.degrees(plan[2])), plan[0])
            if best is None or key > best[0]:
                best = (key, plan)
        best = best[1] if best else None
        if best is not None and slack > 0:
            self.shelf_box = (best[1] + slack - depth, height)
            farther = self.plan_line(0.0, z, [best[1] + slack], [round(math.degrees(best[2]))], hovers)
            if farther and farther[0] >= need:
                best = farther
        self.shelf_box = None
        return best

    def colour_tint(self, colour):
        """The colour's tint (LAB a-128, b-128, unit length) from the detector's colour samples."""
        if not hasattr(self, '_tints'):
            self._tints = {}
            try:
                with open(self.p('colour_modes_file')) as f:
                    for name, modes in yaml.safe_load(f)['modes'].items():
                        t = np.mean([np.array(m['mean'][1:3]) - 128.0 for m in modes], axis=0)
                        self._tints[name] = t / max(np.linalg.norm(t), 1e-6)
            except (OSError, KeyError, TypeError) as error:
                self.event('colour samples not readable (%s): cannot check the claws' % error)
        return self._tints.get(colour)

    def holding(self, colour, frames=3):
        """Is the `colour` cube between the claws? In the carry pose the arm camera looks up past the claws
        at the ceiling: a held cube fills the bottom of the image, dark against the bright ceiling (lit
        from above, its underside is nearly black) but still tinted its colour. None if it cannot tell."""
        expected = self.colour_tint(colour)
        results = []
        for _ in range(frames):
            view = self.fresh_frame()
            if view is None or expected is None:
                continue
            lab = cv2.cvtColor(view[0], cv2.COLOR_BGR2LAB).astype(np.float32)
            h, w = lab.shape[:2]
            band = lab[int(0.80 * h):int(0.95 * h), int(0.15 * w):int(0.85 * w)].reshape(-1, 3)
            top = lab[int(0.05 * h):int(0.50 * h), int(0.15 * w):int(0.85 * w)].reshape(-1, 3)
            tint = np.median(band[:, 1:], axis=0) - 128.0
            dark = np.median(band[:, 0]) < 0.6 * np.median(top[:, 0])
            along = float(tint @ expected)
            # a cube held at a tilt hangs lower: only a strip of it shows along the bottom edge of the image
            edge = lab[int(0.94 * h):, int(0.15 * w):int(0.85 * w), 1:].reshape(-1, 2) - 128.0
            e_along = edge @ expected
            edge_frac = float(np.mean((e_along > 12.0) & (e_along > 0.8 * np.linalg.norm(edge, axis=1))))
            straight = dark and along >= 6.0 and along >= 0.8 * np.linalg.norm(tint)
            results.append((straight or edge_frac >= 0.25, along, dark, edge_frac))
        if not results:
            return None
        results = [(bool(a), b, bool(c), e) for a, b, c, e in results]
        self.event('claw check: %s tint %.0f along %s, bottom %s than the ceiling, %.0f%% %s along the bottom edge'
                   % ('held' if sum(r[0] for r in results) * 2 > len(results) else 'not held', np.median([r[1] for r in results]),
                      colour, 'darker' if results[-1][2] else 'not darker', 100 * np.median([r[3] for r in results]), colour))
        return sum(r[0] for r in results) * 2 > len(results)

    def held_colours(self, frames=3, timeout=3.0):
        """Colours the detector sees between the closed claws over a few frames."""
        seen, last, start, count = set(), None, self.now(), 0
        while self.now() - start < timeout and count < frames:
            data = self.wrist
            if data and data['stamp'] > start + 0.2 and data['stamp'] != last:
                last, count = data['stamp'], count + 1
                seen.update(data.get('held', []))
            time.sleep(0.05)
        return seen

    def pick_from_shelf(self, colour, cx, cy, height, heading):
        """Centre the cube, look again closer, close in by sonar, lift it off the shelf. True if it left."""
        def where():
            d = self.sonar_distance(samples=5)
            face = self.sonar_ahead + d if d is not None else None
            bx, by = self.to_base(cx, cy)
            return face, bx, by
        def slide(by):
            x, y, yaw = self.world_pose()
            self.drive_to(x - math.sin(yaw) * by, y + math.cos(yaw) * by, math.degrees(heading),
                          tolerance=0.004, watch_sonar=False)
        def look(q1=0.0, name='shelf_high'):
            """The cube from an arm pose (base turned q1 rad), matched mainly by its sideways position: looking
            across the top at a shallow angle, the camera measures that best."""
            pose = self.pose(name)
            pose[0] = q1
            self.arm_to(pose, 1.5)
            time.sleep(0.4)
            ex, ey = self.to_base(cx, cy)
            best = None
            for c in self.see_cubes(height, frames=4, tilt=self.tilt(name)):
                if c[0] != colour:
                    continue
                bx_, by_ = self.to_base(c[1], c[2])
                if abs(by_ - ey) < 0.06 and (best is None or abs(by_ - ey) + 0.25 * abs(bx_ - ex) < best[0]):
                    best = (abs(by_ - ey) + 0.25 * abs(bx_ - ex), c)
            return best[1] if best else None
        inset = self.cube_inset.get(colour)
        def depth_x(bx, face):
            """The cube's centre x: from the stereo camera's depth when it has one, else the arm camera's
            (behind the front edge at least)."""
            return face + inset + CUBE / 2 if inset is not None else max(bx, face + CUBE / 2 + 0.005)
        face, bx, by = where()
        if face is None:
            self.event('the sonar lost the shelf face')
            return False
        self.event('picking the %s cube: %.1f cm in from the edge, %+.1f cm sideways' % (colour, (bx - face) * 100, by * 100))
        self.arm_to(self.pose('carry'), 1.5)
        if abs(by) > 0.004:
            slide(by)
        self.approach(heading, self.p('second_look_distance'), max_travel=0.3)
        seen = look()
        if seen:
            self.event('closer look: the %s cube is %.1f cm from the first estimate' % (
                colour, 100 * math.hypot(seen[1] - cx, seen[2] - cy)))
            cx, cy = seen[1], seen[2]
            self.snapshot('wrist', 'source_close_%s_%d' % (colour, len(self.events)))
        else:
            self.event('closer look: %s cube not in view, keeping the first estimate' % colour)
        for _ in range(3):      # centre on it by camera (the arm reaches the last 1.5 cm sideways itself)
            face, bx, by = where()
            if abs(by) <= 0.015:
                break
            self.arm_to(self.pose('carry'), 1.0)
            slide(by)
            seen = look()
            if not seen:
                self.event('after sliding: the %s cube is not in view' % colour)
                break
            cx, cy = seen[1], seen[2]
            self.event('after sliding: the %s cube is %+.1f cm sideways' % (colour, 100 * self.to_base(cx, cy)[1]))
        # From 20-30 cm the camera looks across the shelf top at a shallow angle; right above the cube it looks
        # down and measures how far in it stands: if it is then out of the arm's reach, the robot moves and the
        # arm looks again.
        grasp = height + self.p('shelf_grasp_z')
        for attempt in range(3):
            # the last look, after every sideways move: from here only a short straight drive in, the base's
            # most accurate motion
            self.arm_to(self.pose('carry'), 1.0)
            self.approach(heading, self.p('last_look_distance'), max_travel=0.25)
            seen = look()
            self.snapshot('wrist', 'last_look_%s_%d' % (colour, len(self.events)))
            if seen:
                cx, cy = seen[1], seen[2]
                self.event('last look from %.0f cm: the %s cube is %+.1f cm sideways'
                           % (self.p('last_look_distance') * 100, colour, 100 * self.to_base(cx, cy)[1]))
            else:
                self.event('last look: the %s cube is not in view; keeping the estimate' % colour)
            face, bx, by = where()
            if face is None:
                self.event('the sonar lost the shelf face')
                return False
            if abs(by) > 0.03:
                self.arm_to(self.pose('carry'), 1.0)
                slide(by)
                continue
            bx = depth_x(bx, face)
            # the tool point is the fingertips: aim it grasp_reach beyond the cube's centre so the cube sits
            # deeper between the fingers (a firmer hold)
            reach = self.p('grasp_reach')
            depth = bx - face
            plan = self.plan_shelf_pick(depth + reach, height)
            if plan is None:
                self.event('a cube %.1f cm in on a %.1f cm shelf is outside the arm\'s reach' % (depth * 100, height * 100))
                return False
            _, tool_x, phi, gap = plan
            self.arm_to(self.pose('carry'), 1.5)
            self.approach(heading, tool_x - depth - reach - self.sonar_ahead, max_travel=0.25)
            planned_x = tool_x
            for fix in range(3):
                face, bx, by = where()
                if face is None:
                    self.event('the sonar lost the shelf face up close')
                    return False
                # The final look, from the grabbing spot itself (the wrist tipped down): after it only the arm
                # moves. The base turns until the camera (which turns with the gripper) sees the cube straight
                # ahead, so how far sideways it is no longer depends on how far away the camera thinks it is
                aimed = None
                close = self.pose('look_close')
                tips = (self.kin.base @ self.kin.forward(close))[:3, 3]
                if tips[0] < face - 0.01 or tips[2] > height + CUBE + 0.01:     # fingertips clear of the shelf
                    ax, ay = self.kin.base[0, 3], self.kin.base[1, 3]
                    q1, seen = 0.0, None
                    for _ in range(3):
                        got = look(q1, 'look_close')
                        if not got:
                            break
                        seen = got
                        nbx, nby = self.to_base(got[1], got[2])
                        bearing = math.atan2(nby - ay, nbx - ax)
                        done = abs(bearing - q1) < math.radians(0.5)
                        q1 = bearing
                        if done:
                            break
                    self.snapshot('wrist', 'final_look_%s_%d' % (colour, len(self.events)))
                    if seen:
                        nbx, nby = self.to_base(seen[1], seen[2])
                        self.event('final look: the arm turned %+.1f deg to face the %s cube (%+.1f cm sideways, %.1f cm in)'
                                   % (math.degrees(q1), colour, nby * 100, (nbx - face) * 100))
                        cx, cy = seen[1], seen[2]
                        aimed = q1
                    else:
                        self.event('final look: the %s cube is not in view; keeping the estimate' % colour)
                    self.arm_to(self.pose('carry'), 1.5)
                    face, bx, by = where()
                    if face is None:
                        self.event('the sonar lost the shelf face up close')
                        return False
                bx = depth_x(bx, face)
                ax, ay = self.kin.base[0, 3], self.kin.base[1, 3]
                if aimed is not None:       # along the aimed direction, at the cube's distance from the arm
                    r = ((bx - ax) / math.cos(aimed) if inset is not None else
                         max(math.hypot(bx - ax, by - ay), (face + CUBE / 2 + 0.005 - ax) / math.cos(aimed)))
                    bx, by = ax + r * math.cos(aimed), ay + r * math.sin(aimed)
                    tx, ty = ax + (r + reach) * math.cos(aimed), ay + (r + reach) * math.sin(aimed)
                else:
                    tx, ty = bx + reach, by
                ty += self.p('grasp_side_offset')       # the arm's line vs the stereo camera's middle (+ = left)
                # planned as the same reach straight ahead (the shelf face is that much farther along the turn)
                along = math.atan2(ty - ay, tx - ax)
                x_eq = ax + math.hypot(tx - ax, ty - ay)
                plan = self.plan_shelf_pick(x_eq - (ax + (face - ax) / math.cos(along)), height, xs=[x_eq])
                if plan is not None:
                    break
                # out of reach from here: move the robot by the difference (sonar) and look again
                shift = planned_x - x_eq        # > 0: the cube is nearer than planned: back up
                d = self.sonar_distance(samples=5)
                self.event('the %s cube is %.1f cm %s than planned: moving the robot that much'
                           % (colour, abs(shift) * 100, 'nearer' if shift > 0 else 'farther'))
                if d is None:
                    break
                self.arm_to(self.pose('carry'), 1.0)
                self.approach(heading, d + shift, max_travel=0.08)
            if plan is None:
                self.event('the %s cube stays out of the arm\'s reach: starting over' % colour)
                continue
            _, tool_x, phi, gap = plan
            self.event('over the %s cube (try %d): %.1f cm in from the edge, front %.1f cm from the face, gripper %.0f deg from up'
                       % (colour, attempt + 1, (bx - face) * 100, (face - self.sonar_ahead) * 100, math.degrees(phi)))
            self.shelf_box = (face, height)
            try:
                self.gripper(self.p('gripper_open'), wait=0.3)
                try:
                    above = self.tool_ik(tx, ty, grasp + gap + 0.05, phi)
                except ValueError:
                    above = None
                if above is not None:
                    self.arm_to(above, 2.5)
                    self.tool_line((tx, ty, grasp + gap + 0.05), (tx, ty, grasp + gap), 1.0, 'pick %s: above' % colour, phi)
                else:
                    self.arm_to(self.tool_ik(tx, ty, grasp + gap, phi), 2.5)
                # the arm camera, right above the cube, checks where it is (only if it looks down: with the
                # gripper near level it sees over the cube)
                moved = False
                for _ in range(2 if phi >= math.radians(140) else 0):
                    time.sleep(0.5)
                    seen = self.nearest(self.see_cubes(height, frames=3), colour, near=self.to_world(bx, by), within=0.10)
                    self.snapshot('wrist', 'above_%s_%d' % (colour, len(self.events)))
                    if not seen:
                        self.event('above the %s cube: the arm camera does not see it; keeping the plan' % colour)
                        break
                    nbx, nby = self.to_base(seen[1], seen[2])
                    self.event('above the %s cube: the arm camera puts it %+.1f cm ahead, %+.1f cm sideways of the target'
                               % (colour, (nbx - bx) * 100, (nby - by) * 100))
                    if math.hypot(nbx - bx, nby - by) < 0.004:
                        break
                    if self.line_feasible(nbx + reach, nby, grasp + gap, grasp, phi) is None or abs(nby) > 0.02:
                        # out of reach from here (or well off to the side): back out, move the robot, look again
                        cx, cy = seen[1], seen[2]
                        self.tool_line((tx, ty, grasp + gap), (tx, ty, grasp + gap + 0.04), 1.0, 'pick %s: up' % colour, phi)
                        moved = True
                        break
                    bx, by = nbx, nby
                    tx, ty = bx + reach, by
                    self.arm_to(self.tool_ik(tx, ty, grasp + gap, phi), 1.0)
            except ValueError as error:
                self.event('arm: %s' % error)
                self.shelf_box = None
                return False
            self.shelf_box = None
            if not moved:
                break
            self.event('the %s cube is out of reach from here: moving the robot' % colour)
            self.arm_to(self.pose('carry'), 1.5)
            if abs(self.to_base(cx, cy)[1]) > 0.004:
                slide(self.to_base(cx, cy)[1])
        else:
            self.event('could not get the %s cube within the arm\'s reach' % colour)
            return False
        self.event('lifting the %s cube off the %.1f cm shelf: tool %.1f cm ahead (cube %.1f), %+.1f cm sideways, gripper %.0f deg from up'
                   % (colour, height * 100, tx * 100, bx * 100, by * 100, math.degrees(phi)))
        self.shelf_box = (face, height)
        try:
            self.tool_line((tx, ty, grasp + gap), (tx, ty, grasp), 2.5, 'pick %s: descend' % colour, phi)
            self.gripper(self.p('gripper_grip'), wait=1.0)
            self.tool_line((tx, ty, grasp), (tx, ty, grasp + gap + 0.03), 2.0, 'pick %s: lift' % colour, phi)
        except ValueError as error:
            self.event('arm: %s' % error)
            self.shelf_box = None
            return False
        self.shelf_box = None
        spot = self.to_world(bx, by)        # where the cube stood
        self.last_grasp = spot
        x, y, yaw = self.world_pose()
        back = self.p('shelf_backoff')
        self.drive_to(x - back * math.cos(yaw), y - back * math.sin(yaw), math.degrees(heading),
                      tolerance=0.01, watch_sonar=False)
        # two independent checks: the box (is the cube still at its spot?) and the claws (is it between them?)
        self.arm_to(self.pose('shelf_high'), 1.5)
        time.sleep(0.4)
        d = self.sonar_distance(samples=5)
        face = self.sonar_ahead + d if d is not None else None
        sy = self.to_base(*spot)[1]
        left = [c for c in self.see_cubes(height, frames=4, tilt=self.tilt('shelf_high')) if c[0] == colour
                and abs(self.to_base(c[1], c[2])[1] - sy) < 0.06
                and (face is None or face - 0.01 <= self.to_base(c[1], c[2])[0] <= face + 0.15)]
        self.snapshot('wrist', 'box_check_%s_%d' % (colour, len(self.events)))
        self.arm_to(self.pose('carry'), 2.0)
        time.sleep(0.5)
        held = self.holding(colour)
        self.snapshot('wrist', 'carrying_%s_%d' % (colour, len(self.events)))
        box_says = 'still on the box' if left else 'gone from its spot on the box'
        claw_says = {True: 'between the claws', False: 'not between the claws', None: 'claws not checked'}[held]
        agree = (bool(left) == (held is False)) if held is not None else None
        self.event('checks: the %s cube is %s; %s%s' % (
            colour, box_says, claw_says, '' if agree is None else (' (they agree)' if agree else ' (they disagree)')))
        self.arm_to(self.pose('carry'), 1.0)
        self.approach(heading, self.p('look_distance'), max_travel=0.3)
        self.stereo_claw_view(colour)
        if left or held is False:       # claws stay closed: the next try opens them anyway
            self.event('the grasp missed')
            return False
        self.event('holding the %s cube' % colour)
        return True

    def lineup_eff(self):
        """What constant-speed pulses really do (share of the command), learned along the run."""
        if getattr(self, '_lineup_eff', None) is None:
            self._lineup_eff = {'slide': self.p('slide_efficiency'), 'rate': self.p('turn_pulse_rate_dps')}
        return self._lineup_eff

    def stereo_line_up(self, pred, target, goal, heading, what):
        """Put the robot itself where the cube `target` (one of `pred`: name -> its robot y now, m, as expected) is
        at robot y `goal`, square to the box ahead: constant-speed pulses sized by what the earlier ones really
        did, the stereo camera measuring after each, until the target is within stereo_centre_tolerance of
        `goal` and the robot within lineup_yaw_tolerance_deg of square. The cubes move
        together when the robot slides: all are tracked, each recognised by where it should be (slides of at most
        3 cm commanded keep that unambiguous), and the target is followed even outside the stereo's view (both eyes
        see ~-8..+12 cm sideways at 30 cm). Returns (found, ok): found = (inset, robot y) of the target as last
        seen (None: not seen), ok = lined up."""
        stl = self.p('stereo_lateral')
        ytol, atol = self.p('stereo_centre_tolerance'), self.p('lineup_yaw_tolerance_deg')
        eff, pred = self.lineup_eff(), dict(pred)
        window, found, yaw, last, first_y, misses, insets = 0.04, None, 0.0, None, None, 0, []
        wanted = '' if goal == 0.0 else ' (wanted %+.1f)' % (goal * 100)
        x0, y0, _ = self.world_pose()
        for attempt in range(16):
            box = self.stereo_box()
            yaw = box['yaw'] if box else 0.0
            # (inset, sideways along the box's edge, sideways across the robot): the same when the robot is square
            seen = [(k['inset'], stl - k['lateral'], self.cube_robot_y(k, box))
                    for k in (box or {}).get('cubes', []) if k['inset'] < 0.08]
            pairs = []
            for inset_, y, yr in seen:
                c = min(pred, key=lambda c: abs(pred[c] - y))
                if abs(pred[c] - y) < window:
                    pairs.append((c, inset_, y, yr))
            if pairs:
                shift = float(np.median([y - pred[c] for c, _, y, _ in pairs]))
                pred = {c: v + shift for c, v in pred.items()}
            window = 0.025
            mine = [(inset_, y, yr) for c, inset_, y, yr in pairs if c == target]
            found = mine[0] if mine else None
            if found:
                insets.append(found[0])
            self.event('stereo camera: %s %s%s (%d cubes recognised)' % (
                what, 'is %.1f cm in, %+.1f cm sideways' % (found[0] * 100, found[1] * 100) if found
                else 'is out of its view, at about %+.1f cm sideways' % (pred[target] * 100), wanted, len(pairs)))
            if not pairs:                          # nothing matched: look again, wider
                misses += 1
                window = 0.04
                if misses >= 6:
                    break
                if box is not None and not -0.07 <= pred[target] <= 0.11:
                    # the target is out of the view by where it should be: slide toward it by the estimate (up to
                    # 8 cm a pulse), then look again
                    command = max(-0.08, min(0.08, (pred[target] - goal) / eff['slide']))
                    v = math.copysign(self.p('slide_speed'), command)
                    secs = max(self.p('slide_min_s'), abs(command) / self.p('slide_speed'))
                    self.pulse(0.0, v, 0.0, secs)
                    pred = {c: val - eff['slide'] * v * secs for c, val in pred.items()}
                continue
            misses = 0
            if found and first_y is None:
                first_y = found[1]
            if last and last[0] == 'slide' and found and last[2] is not None and abs(last[1]) >= 0.01:
                eff['slide'] = min(1.5, max(0.15, 0.5 * eff['slide'] + 0.5 * (last[2] - found[1]) / last[1]))
            if last and last[0] == 'turn' and box:
                self.learn_turn((last[2] - yaw) * math.copysign(1.0, last[2]), last[1])
            last = None
            if (found and abs(found[1] - goal) <= ytol and abs(yaw) <= atol) or attempt == 15:
                break
            if box and abs(yaw) > atol:            # square up first: a turned robot drives in askew
                last = ('turn', self.turn_step(yaw), yaw)
                window = 0.03
            else:
                error = (found[1] if found else pred[target]) - goal
                command = max(-0.03, min(0.03, error / eff['slide']))
                v = math.copysign(self.p('slide_speed'), command)
                secs = max(self.p('slide_min_s'), abs(command) / self.p('slide_speed'))
                self.pulse(0.0, v, 0.0, secs)
                expected = eff['slide'] * v * secs
                pred = {c: val - expected for c, val in pred.items()}
                last = ('slide', v * secs, found[1] if found else None)
                window = min(0.04, 0.02 + 0.8 * abs(v * secs))
        if found is None:
            return None, False
        # how deep in: the cubes do not move, so the median of every reading
        inset = float(np.median(insets))
        if abs(found[1] - goal) > 2 * ytol or abs(yaw) > self.p('lineup_yaw_limit_deg'):
            self.event('could not line up on %s (%+.1f cm from where wanted, robot %+.1f deg from square)'
                       % (what, (found[1] - goal) * 100, yaw))
            return (inset, found[2]), False
        # odometry counted the commanded pulses, not what the robot did: give it the measured heading and the
        # sideways move the cubes' shift shows
        self.set_heading(math.degrees(heading) - yaw)
        moved = (first_y - found[1]) if first_y is not None else 0.0
        self.set_coordinate('x', x0 - math.sin(heading) * moved)
        self.set_coordinate('y', y0 + math.cos(heading) * moved)
        self.event('lined up on %s: %+.1f cm sideways along the box%s, %+.1f cm across the robot, robot %+.1f deg '
                   'from square (slides made %.0f %% of the command, turn pulses %.0f deg/s)' % (
                       what, found[1] * 100, wanted, found[2] * 100, yaw, eff['slide'] * 100,
                       eff.get('rate', self.p('turn_pulse_rate_dps'))))
        # (inset, sideways across the robot): driving straight in along its own axis keeps the cube there
        return (inset, found[2]), True

    def cube_robot_y(self, cube, box):
        """A cube's sideways place across the robot (m, + = left) from the stereo camera's reading. Its 'lateral' runs
        along the box's edge, which is the robot's sideways only when the robot is square to the box; the cube's
        front face in the camera's own frame ('at') is across the robot whatever the turn."""
        if cube.get('at'):
            return self.p('stereo_lateral') - cube['at'][0]
        lean = math.radians(-(box or {}).get('yaw', 0.0))           # the robot's turn from square, + = left
        ahead = (box or {}).get('face', 0.3) + cube['inset']
        return self.p('stereo_lateral') - (cube['lateral'] * math.cos(lean) + ahead * math.sin(lean))

    def slide_open_loop(self, by, heading):
        """Slide `by` (m, + = left) in constant-speed pulses sized by what slides have really done this run, with
        nothing to measure the result by (odometry is told the expected move, not the commanded one)."""
        eff = self.lineup_eff()
        x0, y0, _ = self.world_pose()
        left, moved = by, 0.0
        while abs(left) > 0.004:
            command = max(-0.03, min(0.03, left / eff['slide']))
            v = math.copysign(self.p('slide_speed'), command)
            secs = max(self.p('slide_min_s'), abs(command) / self.p('slide_speed'))
            self.pulse(0.0, v, 0.0, secs)
            left -= eff['slide'] * v * secs
            moved += eff['slide'] * v * secs
        self.set_coordinate('x', x0 - math.sin(heading) * moved)
        self.set_coordinate('y', y0 + math.cos(heading) * moved)

    def pick_from_above(self, colour, cx, cy, height, heading):
        """The layout mission's pick off the source box: come down onto the cube from above, with no arm-camera
        looks (no arm moves up and down): the stereo camera (fixed to the chassis) lines the robot up on the
        cube from look_distance with the arm in the carry pose; the base drives straight in (its most accurate
        move) to the stand-off the planner gives; then the arm moves once, from straight up over the top to the
        open claws just above the cube, tilted down as far as the box allows, and comes straight down around it,
        closes and lifts. True if the cube left the box. Falls back to pick_from_shelf (arm-camera looks) if the
        stereo camera does not see the cube."""
        # The cubes on the box move together when the robot slides: track where each should be (robot y, m) from
        # the look and the layout; stereo_line_up recognises each one by that
        ey = self.to_base(cx, cy)[1]
        layout = {c: self.to_base(*xy)[1] for c, xy in self.room.cubes.items()}
        shift0 = ey - layout.get(colour, ey)
        gone = getattr(self, 'done_cubes', [])
        pred = {c: y + shift0 for c, y in layout.items() if c == colour or c not in gone}
        pred[colour] = ey
        self.arm_to(self.pose('carry'), 1.5)
        # the stereo camera measures from ~25 cm on (the look may have left the robot closer)
        self.approach(heading, self.p('look_distance'), max_travel=0.3)
        found, ok = self.stereo_line_up(pred, colour, -self.p('grasp_side_offset'), heading, 'the %s cube' % colour)
        if found is None:
            self.event('the stereo camera does not see the %s cube: lining up with the arm camera instead' % colour)
            return self.pick_from_shelf(colour, cx, cy, height, heading)
        if not ok:
            return False
        # from here along where the robot really points (within lineup_yaw_tolerance_deg of square): driving
        # straight along its own axis keeps the cube where the stereo camera measured it across the robot (`by`,
        # cube_robot_y), so the claws come down straight over it
        heading = math.radians(self.heading_deg())
        inset, by = found
        depth, reach = inset + CUBE / 2, self.p('grasp_reach')
        plan = self.plan_shelf_pick(depth + reach, height)
        if plan is None:
            self.event('a cube %.1f cm in on a %.1f cm shelf is outside the arm\'s reach' % (depth * 100, height * 100))
            return False
        tool_x = plan[1]
        grasp = height + self.p('shelf_grasp_z')
        ty = by + self.p('grasp_side_offset')     # the arm's line vs the stereo camera's middle (+ = left)
        # the planner's stop is near the near end of the stops that reach: aim pick_stop_margin farther, where the
        # gripper still comes down steeply
        want = tool_x - depth - reach - self.sonar_ahead + self.p('pick_stop_margin')
        for _ in range(3):        # drive in; if the sonar's stop leaves the cube out of reach, drive there again
            self.approach(heading, want, max_travel=0.3)
            d = self.sonar_distance(samples=5)
            if d is None:
                self.event('the sonar lost the shelf face up close')
                return False
            face = self.sonar_ahead + d
            tx = face + depth + reach
            # planned again where the robot really stopped and the cube really is, in 1 deg steps: on a 6 in box
            # one gripper angle fits only a 4 mm band of stops, but some angle fits every stop from 19.6 to
            # 22.4 cm (28 to 15 deg below level). The claws start >= 3 cm up.
            self.shelf_box = (face, height)
            plan = self.plan_line(ty, grasp, [tx], range(90, 181, 1), (self.p('hover'), 0.04, 0.03), steepest=True)
            if plan is not None:
                _, _, phi, gap = plan
                break
            self.event('the %s cube is out of reach from %.1f cm: moving to %.1f cm' % (colour, d * 100, want * 100))
        else:
            self.shelf_box = None
            self.event('could not get the %s cube within the arm\'s reach' % colour)
            return False
        bx = face + depth
        self.event('over the %s cube: %.1f cm in from the edge, %+.1f cm sideways (stereo camera), robot front %.1f cm '
                   'from the box, gripper %.0f deg below level, coming down %.1f cm onto it'
                   % (colour, depth * 100, by * 100, d * 100, math.degrees(phi) - 90, gap * 100))
        self.gripper(self.p('gripper_open'), wait=0.3)
        try:
            self.shelf_box = (face, height)
            self.arm_to(self.tool_ik(tx, ty, grasp + gap, phi), 2.5)      # over the top: claws open, above the cube
            self.tool_line((tx, ty, grasp + gap), (tx, ty, grasp), 2.0, 'pick %s: down' % colour, phi)
            if self.p('pick_dry_run'):
                self.event('dry run: the open claws are at the grab height over the %s cube for 15 s (tool %.1f cm '
                           'ahead, %+.1f cm sideways, %.1f cm up)' % (colour, tx * 100, ty * 100, grasp * 100))
                time.sleep(15.0)
                self.tool_line((tx, ty, grasp), (tx, ty, grasp + gap), 1.5, 'dry run %s: up' % colour, phi)
                self.shelf_box = None
                self.arm_to(self.pose('carry'), 3.0)
                self.event('dry run over: nothing grabbed')
                return True
            self.gripper(self.p('gripper_grip'), wait=1.0)
            self.tool_line((tx, ty, grasp), (tx, ty, grasp + gap), 1.5, 'pick %s: lift' % colour, phi)
        except ValueError as error:
            self.event('arm: %s' % error)
            self.shelf_box = None
            return False
        self.shelf_box = None
        self.event('lifted at the %s cube: tool %.1f cm ahead, %+.1f cm sideways' % (colour, tx * 100, ty * 100))
        spot = self.to_world(bx, by)
        self.last_grasp = spot
        x, y, yaw = self.world_pose()
        back = self.p('shelf_backoff')
        self.drive_to(x - back * math.cos(yaw), y - back * math.sin(yaw), math.degrees(heading),
                      tolerance=0.01, watch_sonar=False)
        # the grasp is trusted, as in Hiwonder's own MasterPi programs: the next look at this box tells
        # (run_layout): a cube still there was not carried
        self.arm_to(self.pose('carry'), 3.0)        # the low hold pose: ~11 deg from the lift's end, slowly
        self.approach(heading, self.p('look_distance'), max_travel=0.3)      # room for the claws in front
        self.stereo_claw_view(colour)
        self.event('took the %s cube (trusted; the next look at the box confirms it)' % colour)
        return True

    def stereo_claw_view(self, colour):
        """Hold the claws in front of the stereo camera (its right eye sees both fingertips) and save that frame."""
        if not self.p('stereo_claw_view'):
            return
        self.arm_to(self.pose('show_stereo'), 1.5)
        time.sleep(0.8)
        self.stereo_box()        # saves the raw frame (stereo_raw_<time>.png in the runs folder)
        self.last_stereo = None  # the claws were in that view: not a box measurement
        self.event('stereo camera: claws shown, frame saved as %s (the %s cube expected)'
                   % (time.strftime('stereo_raw_%Y%m%d-%H%M%S.png'), colour))
        self.arm_to(self.pose('carry'), 1.5)

    def pulse(self, vx, vy, wz, seconds):
        """Constant-speed body motion for a set time, then stop: fast enough for the wheels to respond."""
        cmd = Twist()
        cmd.linear.x, cmd.linear.y, cmd.angular.z = float(vx), float(vy), float(wz)
        end = time.time() + seconds
        while rclpy.ok() and time.time() < end:
            self.cmd_pub.publish(cmd)
            time.sleep(0.02)
        self.cmd_pub.publish(Twist())
        time.sleep(0.6)

    def slide_sideways(self, by, heading):
        """Strafe `by` m to the left (mecanum), keeping the heading."""
        x, y, yaw = self.world_pose()
        self.drive_to(x - math.sin(yaw) * by, y + math.cos(yaw) * by, math.degrees(heading),
                      tolerance=0.004, watch_sonar=False)

    def find_box_stereo(self):
        """Somewhere to put a cube picked from the floor: turn in steps until the stereo camera sees a box whose
        top is in the arm's placing range, square up, slide so the sonar hits its face, and drive to
        look_distance. The heading (rad), or None."""
        self.arm_to(self.pose('carry'), 1.5)
        lo, hi = self.p('min_shelf_height') - 0.01, self.p('max_shelf_height') + 0.01
        step = self.p('shelf_search_step_deg')
        for k in range(int(round(360.0 / step))):
            box = self.stereo_box()
            if box is not None and lo <= box['height'] <= hi and box['face'] < 1.0:
                self.event('a box %.1f cm high, %.0f cm ahead: placing there' % (box['height'] * 100, box['face'] * 100))
                heading = self.square_up(math.radians(self.heading_deg()))
                span = (self.last_stereo or {}).get('span')
                if span:
                    ends = sorted(self.p('stereo_lateral') - v for v in span)     # robot y of its two ends
                    if not ends[0] + 0.04 <= 0.0 <= ends[1] - 0.04:
                        by = min(max(0.0, ends[0] + 0.06), ends[1] - 0.06) if ends[1] - ends[0] > 0.12 \
                            else (ends[0] + ends[1]) / 2
                        self.event('its face spans %+.0f to %+.0f cm sideways: sliding %+.0f cm' % (
                            ends[0] * 100, ends[1] * 100, by * 100))
                        self.slide_sideways(by, heading)
                got = self.approach(heading, self.p('look_distance'), max_travel=1.2)
                self.event('in front of the box: sonar %.2f m' % (got or math.nan))
                return heading
            self.event('no box to place on ahead: turning %+.0f deg to look' % step)
            self.turn_to(self.heading_deg() + step)
            time.sleep(0.3)
        self.event('the stereo camera found no box %.0f-%.0f cm high all around' % (lo * 100, hi * 100))
        return None

    def face_source_shelf(self):
        """Turn in steps until the stereo camera sees a box with cubes on it, its top within the arm's shelf
        range (the robot may start, or end up after a search, facing elsewhere). True if it faces one."""
        lo, hi = self.p('min_shelf_height') - 0.02, self.p('max_shelf_height') + 0.03
        step = self.p('shelf_search_step_deg')
        for k in range(int(round(360.0 / step))):
            box = self.stereo_box()
            if box is not None and box.get('cubes') and lo <= box['height'] <= hi:
                if k:
                    self.event('the stereo camera sees a box with %d cube%s after turning %.0f deg' % (
                        len(box['cubes']), '' if len(box['cubes']) == 1 else 's', k * step))
                # square to its face, then slide until the nearest cube is straight ahead: the sonar (which
                # docking drives by) then hits the face instead of passing beside the box
                heading = self.square_up(math.radians(self.heading_deg()))
                cubes = [self.p('stereo_lateral') - c['lateral'] for c in (self.last_stereo or {}).get('cubes', [])
                         if c['inset'] < 0.08]
                if cubes and abs(min(cubes, key=abs)) > 0.03:
                    by = min(cubes, key=abs)
                    self.event('sliding %+.0f cm to put the nearest cube straight ahead' % (by * 100))
                    self.slide_sideways(by, heading)
                return True
            self.event('no box with cubes ahead: turning %+.0f deg to look' % step)
            self.arm_to(self.pose('carry'), 1.0)
            self.turn_to(self.heading_deg() + step)
            time.sleep(0.3)
        self.event('the stereo camera found no box with cubes all around')
        return False

    def pick_dropped(self, colour, source):
        """The cube left the shelf but is not in the claws: look for it on the floor in front of the shelf
        and pick it up from there. The colour picked, or None."""
        heading, (x0, y0) = source
        self.gripper(self.p('gripper_release'), wait=0.3)
        self.arm_to(self.pose('carry'), 1.5)
        self.event('looking for the %s cube on the floor' % colour)
        self.approach(heading, self.p('floor_search_distance'), max_travel=0.4)
        face_along = self.p('look_distance') + self.sonar_ahead      # the shelf face, from the docking spot
        floor = []
        for c, cx, cy in self.look_for_cubes(turns=[30.0, -30.0, 60.0, -60.0]):
            along = (cx - x0) * math.cos(heading) + (cy - y0) * math.sin(heading)
            if along < face_along - 0.03:        # cubes on the shelf top seem farther than its face
                floor.append((c, cx, cy))
        found = self.nearest(floor, colour) or self.nearest(floor)
        if not found:
            self.event('no cube on the floor in front of the shelf')
            return None
        c, cx, cy = found
        self.event('the %s cube is on the floor: picking it up from there' % c)
        if self.pick(c, cx, cy):
            return c
        again = self.refind_floor_cube(c, (cx, cy))
        if again and self.pick(c, again[1], again[2]):
            return c
        return None

    def is_ignored(self, cx, cy):
        """A cube seen where an earlier one turned out not to be on the floor (on a box, say)."""
        return any(math.hypot(cx - ix, cy - iy) < 0.25 for ix, iy in self.ignored)

    def refind_floor_cube(self, colour, near):
        """After a missed floor grasp: back off 15 cm, look at the floor again, and return the cube of that
        colour nearest its old spot (within 15 cm), or None."""
        x, y, yaw = self.world_pose()
        self.arm_to(self.pose('carry'), 1.0)
        self.drive_to(x - 0.15 * math.cos(yaw), y - 0.15 * math.sin(yaw), math.degrees(yaw), tolerance=0.02,
                      watch_sonar=False)
        again = None
        for pose in ('look_near', 'look_floor'):      # it is about 30 cm away: close for the floor pose
            self.arm_to(self.pose(pose), 2.0)
            time.sleep(0.5)
            again = self.nearest(self.see_cubes(0.0), colour, near=near, within=0.15)
            if again:
                break
        self.event('looking again: the %s cube %s' % (colour, 'is in view' if again else 'is not in view'))
        return again

    def return_to_source(self, source):
        heading, (lx, ly) = source
        self.event('going back to the source shelf')
        self.arm_to(self.pose('carry'), 1.5)
        self.drive_to(lx, ly, math.degrees(heading), tolerance=0.03)
        got = self.approach(heading, self.p('look_distance'), max_travel=0.6)
        self.event('back at the source shelf: sonar %.2f m' % (got or math.nan))

    def plan_line(self, y, z, xs, phis, hovers, steepest=False):
        """Best (margin, x, gripper angle, hover) for a vertical tool line ending at height z: the largest
        joint margin; with steepest, the gripper angle nearest straight down that keeps min_margin_deg (the
        largest margin if none does)."""
        best, steep = None, None
        limit, need = math.radians(self.p('joint_limit_deg')), math.radians(self.p('min_margin_deg'))
        for tx in xs:
            for phi_deg in phis:
                for hover in hovers:              # the highest hover that works
                    path = self.line_feasible(tx, y, z + hover, z, math.radians(phi_deg))
                    if path is None:
                        continue
                    margin = limit - max(abs(v) for q in path for v in q[1:])
                    plan = (margin, float(tx), math.radians(phi_deg), hover)
                    if best is None or margin > best[0]:
                        best = plan
                    if margin >= need and (steep is None or (phi_deg, margin) > (round(math.degrees(steep[2])), steep[0])):
                        steep = plan
                    break
        return steep if steepest and steep is not None else best

    def plan_pick(self, bx, by):
        """(margin, x, gripper angle, hover) to grasp a floor cube at base (bx, by); None if out of reach."""
        return self.plan_line(by, self.p('grasp_z'), [bx], np.arange(150.0, 200.1, 2.5),
                              (self.p('hover'), 0.04, 0.03))

    def plan_place(self, height):
        """(margin, tool x, gripper angle, hover) for placing on a shelf top at `height`."""
        return self.plan_line(0.0, height + 0.025, np.arange(0.17, 0.2801, 0.005), range(90, 181, 5),
                              (self.p('hover'), 0.04, 0.03))

    def place(self, colour, height, face_x, ys, heading, spot=None, place_inset=None, lineup=None):
        """Put the held cube on the shelf ahead: at `spot` (m, robot y; default: side by side with the cubes
        at `ys`), its centre place_inset (default the parameter) in from the front edge. With `lineup` (pred,
        target, goal: see stereo_line_up) the robot gets there sideways by a cube already on the shelf. Where the
        shelf's height allows (a 4.5 in box), the cube is let go from the hold pose, the base stopped with it over
        the spot."""
        # the cube sits grasp_reach behind the fingertips: they go that much beyond where its centre lands
        # (place_inset in from the edge); planned like a pick, keeping the arm clear of the shelf's edge
        inset = (self.p('place_inset') if place_inset is None else place_inset) + self.p('grasp_reach')
        before = (len([k for k in self.last_stereo.get('cubes', []) if k['inset'] < 0.08])
                  if self.last_stereo else None)          # the stereo camera's count at this shelf
        plan = self.plan_shelf_pick(inset, height)
        if plan is None:
            self.event('a %.1f cm shelf is outside the arm\'s reach' % (height * 100))
            return False
        _, tool_x, phi, hover_gap = plan
        spot = self.decide_spot(ys) if spot is None else spot
        tip = self.hold_fingertips()
        fall = tip[2] - self.p('held_cube_below_tool') - height
        drop = 0.003 <= fall <= self.p('drop_max_fall')
        self.event('placing the %s cube %+.1f cm sideways, %s' % (
            colour, spot * 100, 'letting go from the hold pose (%.1f cm above the top)' % (fall * 100) if drop
            else 'lowered by the arm, gripper at %.0f deg' % math.degrees(phi)))
        self.arm_to(self.pose('carry'), 1.5)
        if lineup is not None:
            pred, target, goal = lineup
            found, ok = self.stereo_line_up(pred, target, goal, heading, 'the cube already on the white box')
            if found is None:
                self.event('the stereo camera lost the cube already on the white box: sliding by the estimate')
                self.slide_open_loop(spot, heading)
            elif not ok:
                # still holding the cube: place it by the rest of the way
                self.event('placing anyway: sliding the rest of the way (%+.1f cm) by the estimate' % (
                    (found[1] - goal) * 100))
                self.slide_open_loop(found[1] - goal, heading)
        elif abs(spot) > 0.004:
            self.slide_open_loop(spot, heading)
        heading = math.radians(self.heading_deg())      # in along the robot's own axis (as for a pick)
        if drop:
            return self.place_by_dropping(colour, height, heading, inset, tip, fall, before)
        dock = tool_x - self.sonar_ahead - inset
        got = self.approach(heading, dock, max_travel=0.5)
        if got is None:
            self.event('the sonar lost the shelf face')
            return False
        face = self.sonar_ahead + got       # place relative to where the face really is
        z = height + 0.025
        plan = None
        # planned on the line it runs: down to z, from up to `hover` above
        self.shelf_box = (face, height)
        for dx in (0.0, 0.005, -0.005, 0.01, -0.01, 0.015, 0.02):     # a cm or two off the spot is fine
            plan = self.plan_line(0.0, z, [face + inset + dx], range(90, 181, 1),
                                  (self.p('hover'), 0.04, 0.03, 0.02), steepest=True)
            if plan is not None:
                break
        self.shelf_box = None
        if plan is None:
            self.event('stopped %.1f cm off the planned spot: cannot reach the shelf from here' % (100 * (face + inset - tool_x)))
            return False
        _, tool_x, phi, hover_gap = plan
        hover = z + hover_gap
        self.event('placing: front %.1f cm from the face, fingertips %.1f cm in, gripper %.0f deg from up'
                   % (got * 100, inset * 100, math.degrees(phi)))
        self.shelf_box = (face, height)
        try:
            path = self.line_feasible(tool_x, 0.0, hover, z, phi)
            if path is None:
                self.event('cannot reach the spot on the shelf from here')
                return False
            self.arm_to(path[0], 2.5)
            self.tool_line((tool_x, 0.0, hover), (tool_x, 0.0, z), 2.5, 'place %s: lower' % colour, phi)
            self.gripper(self.p('gripper_place_release'), wait=0.8)
            self.tool_line((tool_x, 0.0, z), (tool_x, 0.0, hover), 2.0, 'place %s: retreat' % colour, phi)
        except ValueError as error:
            self.event('arm: %s' % error)
            return False
        finally:
            self.shelf_box = None
        self.event('placed the %s cube on the shelf' % colour)
        self.arm_to(self.pose('carry'), 2.0)
        self.approach(heading, self.p('look_distance'), max_travel=0.5)
        self.check_placed(colour, height, before)
        return True

    def hold_fingertips(self):
        """Where the fingertips are in the hold (carry) pose: x, y, z in base_footprint (m)."""
        frames = [self.kin.base @ f for f in self.kin.frames(self.pose('carry'))]
        return frames[4][:3, 3]

    def place_by_dropping(self, colour, height, heading, inset, tip, fall, before):
        """Stop with the held cube over the spot (fingertips `inset` in from the face) and let go: no arm move."""
        # no nearer than drop_min_stop: the sonar reads nothing a few cm closer
        dock = max(tip[0] - self.sonar_ahead - inset, self.p('drop_min_stop'))
        for _ in range(3):
            self.approach(heading, dock, max_travel=0.5)
            d = self.sonar_distance(samples=5)
            if d is None:
                self.event('the sonar lost the white box up close')
                return False
            # 1 cm nearer puts the cube 1 cm deeper, 1.5 cm farther 1.5 cm shallower: both on the box
            if dock - 0.012 <= d <= dock + 0.015:
                break
            self.event('placing: stopped %.1f cm from the white box, the drop wants %.1f: moving again' % (d * 100, dock * 100))
        else:
            self.event('could not stop where the %s cube drops onto the white box' % colour)
            return False
        self.event('placing: front %.1f cm from the white box, the %s cube ~%.1f cm in and %.1f cm above its top: '
                   'letting go' % (d * 100, colour, (tip[0] - self.sonar_ahead - d - self.p('grasp_reach')) * 100,
                                   fall * 100))
        self.gripper(self.p('gripper_place_release'), wait=0.8)
        self.arm_to(self.pose('clear'), 2.0)            # claws up off the cube before backing away
        self.event('placed the %s cube on the shelf' % colour)
        self.approach(heading, self.p('look_distance'), max_travel=0.5)
        self.arm_to(self.pose('carry'), 2.0)
        self.check_placed(colour, height, before)
        return True

    def check_placed(self, colour, height, before):
        """Look at the shelf after placing: the stereo camera counts the cubes on it. Logged only: the cube is out
        of the claws either way. (No arm-camera look: no arm moves up and down.)"""
        box = self.stereo_box()
        after = len([k for k in (box or {}).get('cubes', []) if k['inset'] < 0.08]) if box else None
        self.event('place check: the stereo camera sees %s cube%s on the shelf (%s before), the %s cube placed'
                   % ('no' if after is None else after, '' if after == 1 else 's', '?' if before is None else before,
                      colour))

    def put_down(self, colour):
        """Nowhere to put it: set the cube back on the floor in front of the robot."""
        plan = self.plan_pick(self.p('pick_x'), 0.0)
        if plan is None:
            return
        _, x, phi, gap = plan
        grasp = self.p('grasp_z')
        self.arm_to(self.tool_ik(x, 0.0, grasp + gap, phi), 2.5)
        self.tool_line((x, 0.0, grasp + gap), (x, 0.0, grasp), 2.5, 'put down', phi)
        self.gripper(self.p('gripper_release'), wait=0.6)
        self.arm_to(self.pose('carry'), 2.0)
        self.event('put the %s cube back on the floor' % colour)

    def return_to_cubes(self, area):
        x, y, _ = self.world_pose()
        heading = math.atan2(area[1] - y, area[0] - x)
        distance = 0.30 + self.p('pick_x')
        self.event('going back to the cubes')
        self.arm_to(self.pose('carry'), 1.5)
        self.drive_to(area[0] - distance * math.cos(heading), area[1] - distance * math.sin(heading),
                      math.degrees(heading), tolerance=0.03)

    # ----- with a layout (config/room_layout.yaml), like the simulation's warehouse.yaml --------------
    def set_heading(self, heading_deg):
        """Correct the estimate so that its heading equals a measured one (about where the robot is)."""
        x, y, yaw = self.world_pose()
        d = wrap(math.radians(heading_deg) - yaw)
        c, s = math.cos(d), math.sin(d)
        turn = np.array([[c, -s, x - c * x + s * y], [s, c, y - s * x - c * y], [0.0, 0.0, 1.0]])
        self.correction = turn @ self.correction
        self.publish_correction()

    def expected_sonar(self, box):
        """The sonar reading the layout gives for the robot's estimated position, facing `box`."""
        x, _, _ = self.world_pose()
        return (box.face_x - x) * box.inward - self.sonar_ahead

    def relocalize_at(self, box):
        """Squared up to `box` (square_up first): the heading is the box's, and the sonar gives x."""
        before = self.world_pose()
        self.set_heading(box.facing_deg)
        d = self.sonar_distance(samples=8)
        if d is not None:
            self.set_coordinate('x', box.face_x - box.inward * (d + self.sonar_ahead))
        x, y, yaw = self.world_pose()
        self.event('position against the %s box: x %+.1f cm, heading %+.1f deg (odometry was off by %+.1f cm, %+.1f deg)'
                   % ('Amazon' if box is self.room.source else 'white', x * 100, math.degrees(yaw),
                      (before[0] - x) * 100, math.degrees(wrap(before[2] - yaw))))
        return d

    def check_height(self, box, measured, what):
        """Log a measured box top against the layout. Never stops the mission."""
        if measured is None:
            self.event('%s: no height measured; using the layout\'s %.1f cm' % (what, box.height * 100))
            return True
        off = measured - box.height
        self.event('%s: %.1f cm high (stereo camera), the layout says %.1f (%+.1f cm)%s' % (
            what, measured * 100, box.height * 100, off * 100,
            '' if abs(off) <= self.room.tol_height else ': going on with the layout\'s height'))
        return True

    def check_distance(self, box, what):
        """Does the sonar ahead agree with the layout? (the sonar reading, or None if it does not)"""
        d, want = self.sonar_distance(samples=8), self.expected_sonar(box)
        if d is None or abs(d - want) > self.room.tol_distance:
            self.event('%s: the sonar reads %s, the layout says %.1f cm: the scene disagrees with the layout' % (
                what, 'nothing' if d is None else '%.1f cm' % (d * 100), want * 100))
            return None
        self.event('%s: the sonar reads %.1f cm, the layout says %.1f' % (what, d * 100, want * 100))
        return d

    def check_start(self):
        """The robot stands where the layout puts it: the source box at the start distance, as high as listed."""
        self.arm_to(self.pose('carry'), 1.5)
        # do not depend on distances: the robot may start anywhere facing the source box; the
        # sonar says how far it is, and that sets x
        d = self.sonar_distance(samples=8)
        if d is None or not 0.15 <= d <= 1.2:
            self.event('start: the sonar %s: no box ahead to start from' % ('reads nothing' if d is None else
                                                                          'reads %.1f cm' % (d * 100)))
            return False
        self.set_coordinate('x', self.room.source.face_x - (d + self.sonar_ahead))
        self.event('start: the source box is %.1f cm ahead (sonar; the layout said %.1f): starting from there'
                   % (d * 100, self.room.start_distance * 100))
        box = self.stereo_box()
        return self.check_height(self.room.source, box['height'] if box else None, 'the Amazon box')

    def layout_source_cubes(self, heading):
        """The cubes on the source box, from the cameras (the layout's height): [(colour, world x, world y)], or
        None if the box measures differently from the layout. Anything off the box's top is ignored."""
        room = self.room
        cubes, _ = self.source_cubes(heading, room.source.height)
        if self.top_by_stereo is not None and not self.check_height(room.source, self.top_by_stereo, 'the Amazon box'):
            return None
        cubes = self.localize_on_cubes(cubes)
        kept = []
        for c, x, y in cubes:
            if not room.source.on_top(x, y):
                self.event('ignoring a %s blob %.0f cm ahead, %+.0f cm sideways of the box: not on its top' % (
                    c, x * 100, y * 100))
                continue
            if c in room.cubes:
                lx, ly = room.cubes[c]
                off = math.hypot(x - lx, y - ly)
                self.event('the %s cube is %.1f cm from its layout spot (%+.1f cm deeper, %+.1f cm left)%s' % (
                    c, off * 100, (x - lx) * 100, (y - ly) * 100,
                    '' if off <= room.tol_cube else ': farther than %.1f cm' % (room.tol_cube * 100)))
            kept.append((c, x, y))
        return kept

    def cubes_by_stereo(self, done):
        """The arm camera sees no cube from here, but the robot may only stand off to the side. The cubes the
        stereo camera sees on the box put the robot's y right against the layout spots of the cubes not moved
        yet: those spots, [(colour, world x, world y)], to pick from (the line-up finds each cube), or [] if it
        sees none either."""
        left = {c: xy for c, xy in self.room.cubes.items() if c not in done}
        seen = [self.p('stereo_lateral') - k['lateral'] for k in (self.last_stereo or {}).get('cubes', [])
                if k['inset'] < 0.08]
        if not left or not seen:
            return []
        spots = {c: self.to_base(*xy)[1] for c, xy in left.items()}
        pairs = [(min(spots, key=lambda c: abs(spots[c] - y)), y) for y in seen]
        dy = float(np.median([y - spots[c] for c, y in pairs]))
        matched = sorted({c for c, _ in pairs})
        x, y, yaw = self.world_pose()
        self.set_coordinate('x', x + dy * math.sin(yaw))
        self.set_coordinate('y', y - dy * math.cos(yaw))
        self.event('the arm camera sees no cube, the stereo camera %d on the box: the robot is %+.1f cm sideways of '
                   'where it counted; picking %s' % (len(seen), -dy * 100, ', '.join(matched)))
        return [(c,) + tuple(left[c]) for c in matched]

    def localize_on_cubes(self, cubes):
        """The cubes as landmarks: the camera measures their sideways positions relative to the robot well,
        and the layout says where they stand, so the median difference is the robot's y error. Applied when
        the cubes seen agree with each other; returns the cubes in the corrected frame."""
        room = self.room
        offsets = [y - room.cubes[c][1] for c, x, y in cubes
                   if c in room.cubes and room.source.on_top(x, y, margin=0.12)]
        if not offsets:
            return cubes
        dy = float(np.median(offsets))
        if max(offsets) - min(offsets) > room.tol_cube:
            self.event('position: the cubes seen disagree with the layout among themselves (%s cm): not correcting y'
                       % ', '.join('%+.1f' % (o * 100) for o in offsets))
            return cubes
        if abs(dy) < 0.003:
            return cubes
        _, y, _ = self.world_pose()
        self.set_coordinate('y', y - dy)
        self.event('position: the cubes are %+.1f cm sideways of their layout spots (%d seen): y corrected by that'
                   % (dy * 100, len(offsets)))
        return [(c, x, y - dy) for c, x, y in cubes]

    def anchor_on_cube(self, colour, seen_y):
        """After lifting a cube off the source box: before the pick, the look (corrected on the cubes as
        landmarks) put it at y = seen_y, and it did not move until the grasp, so the sideways difference
        from where the robot grasped it is odometry error from the slides that lined the robot up."""
        if self.last_grasp is None:
            return
        dy = self.last_grasp[1] - seen_y
        if abs(dy) > 0.15:
            self.event('position: the %s cube was grasped %+.1f cm sideways of where it was seen: implausible, '
                       'keeping the odometry' % (colour, dy * 100))
            return
        _, y, _ = self.world_pose()
        self.set_coordinate('y', y - dy)
        self.event('position: the %s cube was grasped %+.1f cm sideways of where it was seen: y corrected by that'
                   % (colour, dy * 100))

    def to_place_box(self):
        """Turn around to the place box, drive to look_distance from it, square up: its heading (rad) or None."""
        box = self.room.place
        self.arm_to(self.pose('carry'), 1.5)
        _, y, _ = self.world_pose()
        if abs(y - box.offset) > box.width / 2 - 0.03:
            self.event('the robot is %+.1f cm sideways of the white box\'s middle: its sonar would miss it'
                       % ((y - box.offset) * 100))
            return None
        self.turn_around_to(box.facing_deg, 'the white box')
        heading = math.radians(box.facing_deg)
        # square up by the stereo camera (it sees the whole face) before trusting the sonar
        self.square_up(heading)
        self.set_heading(box.facing_deg)
        d = self.check_distance(box, 'facing the white box')
        if d is None:
            d = self.place_box_where_measured(box)
            if d is None:
                return None
        look = self.p('look_distance')
        if abs(d - look) > 0.02:
            self.approach(heading, look, max_travel=abs(d - look) + 0.05)
        self.square_up(heading)
        self.relocalize_at(box)
        return heading

    def accept_place_height(self, measured):
        """The place box's top as the stereo camera measures it (any box the arm can place on):
        True if it is the layout's height, or another height in the arm's placing range (then used from now on)."""
        box = self.room.place
        if measured is None:
            self.event('the place box: no height measured (stereo camera): not placing blind')
            return False
        if abs(measured - box.height) <= self.room.tol_height:
            return self.check_height(box, measured, 'the white box')
        if not self.p('min_shelf_height') <= measured <= self.p('max_shelf_height'):
            self.event('the place box measures %.1f cm high: outside the arm\'s placing range (%.0f-%.1f cm)' % (
                measured * 100, self.p('min_shelf_height') * 100, self.p('max_shelf_height') * 100))
            return False
        self.event('the place box is %.1f cm high (stereo camera), not %.1f as the layout says: placing at %.1f'
                   % (measured * 100, box.height * 100, measured * 100))
        box.height = measured
        return True

    def place_box_where_measured(self, box):
        """The place box is not at the layout's distance (the sonar and the stereo camera are there to
        find it): accept it where it is if the stereo camera sees a face at the sonar's distance, as high as the
        layout's place box. The layout's place box and its places move there. The sonar reading, or None."""
        d = self.sonar_distance(samples=8)
        stereo = self.box_ahead()
        look = self.p('look_distance')
        if stereo is None and d is not None and look + 0.06 < d <= 1.2:
            # the stereo camera works best at 25-40 cm
            self.event('stereo camera: no box face from %.0f cm: driving in to %.0f cm to look again' % (d * 100, look * 100))
            self.approach(math.radians(self.heading_deg()), look, max_travel=d - look + 0.05)
            self.square_up(math.radians(self.heading_deg()))
            d = self.sonar_distance(samples=8)
            stereo = self.box_ahead()
        if d is None or stereo is None or not 0.15 <= d <= 1.5:
            return None
        along = stereo['face'] + self.p('stereo_ahead') - self.sonar_ahead      # the stereo's face, from the sonar
        if abs(along - d) > 0.04 or not self.accept_place_height(stereo['height']):
            self.event('the box ahead is %.1f cm high %.1f cm away (stereo camera; sonar %.1f): not the white box' % (
                stereo['height'] * 100, along * 100, d * 100))
            return None
        x, _, yaw = self.world_pose()
        face_x = x + math.cos(yaw) * (d + self.sonar_ahead)
        shift = self.room.move_place_box(face_x)
        self.event('the white box is %.1f cm %s than the layout says (sonar %.1f cm, stereo camera %.1f cm, %.1f cm '
                   'high): placing there' % (abs(shift) * 100, 'farther' if shift * box.inward > 0 else 'nearer',
                                             d * 100, along * 100, stereo['height'] * 100))
        return d

    def free_places(self, face_x):
        """Indices of the place box's places that are free: not filled this run, and no cube seen there by the
        stereo camera (its last measure_box: call it at this box first) or the arm camera."""
        places, taken, seen = self.room.places, set(self.filled), []
        for k in (self.last_stereo or {}).get('cubes', []):
            if k['inset'] < 0.08:
                seen.append(self.to_world(face_x + k['inset'] + CUBE / 2, self.p('stereo_lateral') - k['lateral'])[1])
        if not seen:                       # the arm camera only if the stereo camera saw none (they are the same cubes)
            for by in self.cubes_on_shelf(self.room.place.height, face_x):
                seen.append(self.to_world(face_x + 0.03, by)[1])
        merged = []
        for wy in sorted(seen):
            if merged and wy - merged[-1][-1] < 0.04:
                merged[-1].append(wy)
            else:
                merged.append([wy])
        seen = [float(np.mean(g)) for g in merged]
        mine = sorted(places[i][1] for i in self.filled)
        if mine and len(seen) == len(mine):
            # the cubes it put there this run, in order, show where the robot really stands
            dy = float(np.median([a - b for a, b in zip(sorted(seen), mine)]))
            if abs(dy) <= 0.12:
                x, y, _ = self.world_pose()
                self.set_coordinate('y', y - dy)
                seen = [wy - dy for wy in seen]
                self.event('position: the cubes placed this run are %+.1f cm sideways of their places: y corrected by that'
                           % (dy * 100))
        for wy in seen:
            i = min(range(len(places)), key=lambda i: abs(places[i][1] - wy))
            if abs(places[i][1] - wy) < self.room.place_spacing / 2:
                taken.add(i)
        free = [i for i in range(len(places)) if i not in taken]
        self.event('white box: places taken %s, free %s (1-%d from the left, seen from the start)' % (
            ', '.join(str(i + 1) for i in sorted(taken)) or 'none', ', '.join(str(i + 1) for i in free) or 'none',
            len(places)))
        return free

    def back_to_source(self, remaining):
        """Turn back to the source box, lined up with the nearest cube still there (layout), and dock at
        look_distance. True if the sonar finds the box where the layout says."""
        box = self.room.source
        self.arm_to(self.pose('carry'), 1.5)
        x, y, _ = self.world_pose()
        spots = [self.room.cubes[c] for c in remaining if c in self.room.cubes]
        ty = min(spots, key=lambda s: abs(s[1] - y))[1] if spots else y
        self.event('back to the Amazon box, lined up with the next cube\'s layout spot (%+.1f cm)' % (ty * 100))
        self.turn_around_to(box.facing_deg, 'the Amazon box')
        self.square_up(math.radians(box.facing_deg))       # fix the heading first
        self.relocalize_at(box)
        look = self.p('look_distance')
        self.drive_to(box.face_x - box.inward * (look + self.sonar_ahead), ty, box.facing_deg, tolerance=0.02)
        d = self.sonar_distance(samples=8)          # where the box is, not where the layout says
        if d is None or not 0.10 <= d <= 1.2:
            self.event('back at the source box: the sonar %s: no box ahead' % (
                'reads nothing' if d is None else 'reads %.1f cm' % (d * 100)))
            return False
        self.event('back at the source box: the sonar reads %.1f cm' % (d * 100))
        heading = math.radians(box.facing_deg)
        if abs(d - look) > 0.02:
            self.approach(heading, look, max_travel=abs(d - look) + 0.05)
        self.square_up(heading)
        return True

    def run_layout(self):
        room, stop = self.room, self.p('stop_after')
        self.event('room mission with a layout: cubes on the Amazon box ahead, the white box behind'
                   + (' [test: stop after %s]' % stop if stop else ''))
        self.event(room.describe())
        # the robot stands at the layout's start now, whatever the odometry counted before (the driver keeps
        # running between missions, e.g. while the robot is moved back to the start): the estimate starts there
        self.set_heading(room.start[2])
        self.set_coordinate('x', room.start[0])
        self.set_coordinate('y', room.start[1])
        self.gripper(self.p('gripper_release'), wait=0.3)
        self.ignored, self.last_floor, self.filled = [], [], set()
        moved, done, last_trip = 0, [], None
        self.done_cubes = done             # the pick line-up tracks only the cubes still on the box
        # docking squares the robot up to the box (stereo camera); so does every return to it
        if not self.check_start() or self.dock_source() is None:
            self.event('stopping: fix the scene (or the layout file) and start again')
            self.save()
            return
        heading = math.radians(room.source.facing_deg)
        while rclpy.ok() and moved < self.p('max_trips'):
            self.relocalize_at(room.source)
            x, y, _ = self.world_pose()
            look = (heading, (x, y))
            cubes = self.layout_source_cubes(heading)
            if cubes is None:
                self.event('stopping: the Amazon box measures differently from the layout')
                break
            if last_trip and any(c == last_trip[0] for c, _, _ in cubes):
                # the cube of the last trip is still here: that grasp missed and the trip carried nothing
                self.event('the %s cube is still on the box: the last trip carried nothing (the grasp missed); '
                           'picking it again' % last_trip[0])
                moved -= 1
                done.remove(last_trip[0])
                self.filled.discard(last_trip[1])
            elif last_trip:
                self.event('the %s cube is gone from the box: the last trip carried it' % last_trip[0])
            last_trip = None
            if not cubes:
                cubes = self.cubes_by_stereo(done)
            if not cubes:
                self.event('no cubes on the Amazon box' + (': all moved' if moved else ''))
                break
            colour, cx, cy = self.nearest(cubes)
            if stop == 'look':
                break
            from_shelf = self.pick_from_above(colour, cx, cy, room.source.height, heading)
            picked = from_shelf
            if not picked:
                self.event('trying the %s cube once more' % colour)
                self.arm_to(self.pose('carry'), 1.0)
                self.approach(heading, self.p('look_distance'), max_travel=0.3)
                self.square_up(heading)
                self.relocalize_at(room.source)
                found = self.layout_source_cubes(heading)
                if found is None:
                    self.event('stopping: the Amazon box measures differently from the layout')
                    break
                again = self.nearest(found, colour, near=(cx, cy), within=0.10)
                from_shelf = bool(again) and self.pick_from_above(colour, again[1], again[2], room.source.height, heading)
                picked = from_shelf
                cy = again[2] if again else cy
                if not picked and not again:      # not on the box any more: dropped?
                    got = self.pick_dropped(colour, look)
                    picked, colour = bool(got), got or colour
            if not picked:
                self.event('could not pick the %s cube: stopping' % colour)
                break
            if from_shelf:
                self.anchor_on_cube(colour, cy)
            if stop == 'pick':
                break
            place_heading = self.to_place_box()
            if place_heading is None:
                self.event('stopping: the white box is not where the layout says')
                self.put_down(colour)
                break
            self.last_stereo = None           # so that a failed reading here does not leave the source box's reading
            d = self.sonar_distance(samples=8)
            box = self.stereo_box()
            if d is None or not self.accept_place_height(box['height'] if box else None):
                self.event('stopping: %s' % ('the sonar lost the white box' if d is None else
                                             'the white box measures differently from the layout'))
                self.put_down(colour)
                break
            face_x = self.sonar_ahead + d
            free = self.free_places(face_x)
            if not free:
                self.event('the white box is full: stopping, putting the %s cube down' % colour)
                self.put_down(colour)
                break
            _, y, _ = self.world_pose()
            index = min(free, key=lambda i: abs(room.places[i][1] - y))
            spot = self.to_base(*room.places[index])[1]
            self.event('decision: the %s cube goes to place %d (the free one nearest the robot, %+.1f cm sideways)'
                       % (colour, index + 1, spot * 100))
            lineup = None
            seen = [self.p('stereo_lateral') - k['lateral'] for k in (box or {}).get('cubes', []) if k['inset'] < 0.08]
            if seen:
                # the cubes already on the box show where the robot really is sideways: this one goes its places'
                # spacing from the nearest of them, the robot lined up by the stereo camera on that one
                ref = min(range(len(seen)), key=lambda i: abs(seen[i] - spot))
                j = min(range(len(room.places)), key=lambda i: abs(self.to_base(*room.places[i])[1] - seen[ref]))
                spot = seen[ref] + self.to_base(*room.places[index])[1] - self.to_base(*room.places[j])[1]
                lineup = ({'cube %d' % i: y for i, y in enumerate(seen)}, 'cube %d' % ref, seen[ref] - spot)
                self.event('the cube on place %d is %+.1f cm sideways: the %s cube goes %+.1f cm (lined up on it)'
                           % (j + 1, seen[ref] * 100, colour, spot * 100))
            if stop == 'shelf':
                break
            if not self.place(colour, room.place.height, face_x, [], place_heading, spot=spot,
                              place_inset=room.place_inset(index), lineup=lineup):
                break
            self.filled.add(index)
            moved += 1
            done.append(colour)
            last_trip = (colour, index)
            if stop == 'place':
                break
            if not self.back_to_source([c for c in room.cubes if c not in done]):
                self.event('stopping: the Amazon box is not where the layout says')
                break
        self.event('mission complete: %d cube%s moved to the white box%s' % (
            moved, '' if moved == 1 else 's', ' (%s)' % ', '.join(done) if done else ''))
        self.save()

    # ----- mission --------------------------------------------------------------------------
    def run(self):
        self.wait_until_ready()
        if self.room is not None:
            self.run_layout()
            return
        stop = self.p('stop_after')
        self.event('room mission: cubes on the floor in front, a shelf (8-16 cm high) somewhere behind'
                   + (' [test: stop after %s]' % stop if stop else ''))
        self.gripper(self.p('gripper_release'), wait=0.3)
        moved, area, source, skips = 0, None, None, 0
        self.ignored, self.last_floor = [], []
        if self.p('find_source_with_stereo') and self.p('cubes_on') != 'floor' and not self.face_source_shelf() \
                and self.p('cubes_on') == 'shelf':
            self.event('no box with cubes found: stopping (not docking onto whatever is ahead)')
            self.save()
            return
        if self.cube_source() == 'shelf':
            source = self.dock_source()
            if source is None:
                self.save()
                return
        while rclpy.ok() and moved < self.p('max_trips'):
            if source:
                heading = self.square_up(source[0])
                source = (heading, source[1])
                cubes, top = self.source_cubes(heading)
                stereo_cubes = [self.p('stereo_lateral') - k['lateral'] for k in (self.last_stereo or {}).get('cubes', [])
                                if k['inset'] < 0.08]
                if not cubes and stereo_cubes:
                    by = min(stereo_cubes, key=abs)
                    self.event('the arm camera sees no cube but the stereo camera does (%+.0f cm sideways): sliding there'
                               % (by * 100))
                    self.arm_to(self.pose('carry'), 1.0)
                    self.slide_sideways(by, heading)
                    cubes, top = self.source_cubes(heading)
                if top is not None and not self.p('min_shelf_height') <= top <= self.p('max_shelf_height'):
                    self.event('the source shelf top (%.1f cm) is outside %.0f-%.1f cm: the arm cannot pick from it'
                               % (top * 100, self.p('min_shelf_height') * 100, self.p('max_shelf_height') * 100))
                    break
            else:
                cubes = self.look_for_cubes()
            if not cubes:
                self.event('no cubes in view' + (': all moved' if moved else ''))
                break
            colour, cx, cy = self.nearest(cubes)
            area = (cx, cy)
            if stop == 'look':
                break
            if source:
                picked = self.pick_from_shelf(colour, cx, cy, top, heading)
                if not picked:
                    self.event('trying the %s cube once more' % colour)
                    self.approach(heading, self.p('look_distance'), max_travel=0.3)
                    heading = self.square_up(heading)
                    source = (heading, source[1])
                    found, top2 = self.source_cubes(heading)
                    top = top2 if top2 is not None else top
                    again = self.nearest(found, colour, near=(cx, cy), within=0.10)
                    picked = bool(again) and self.pick_from_shelf(colour, again[1], again[2], top, heading)
                    if not picked and not again:      # not on the shelf any more: dropped?
                        got = self.pick_dropped(colour, source)
                        picked, colour = bool(got), got or colour
            else:
                picked = self.pick(colour, cx, cy)
                if not picked and self.is_ignored(cx, cy) and skips < 3:
                    skips += 1
                    self.event('skipping that one: looking for another')
                    continue
                if not picked:
                    self.event('trying the %s cube once more' % colour)
                    again = self.refind_floor_cube(colour, (cx, cy))
                    picked = bool(again) and self.pick(colour, again[1], again[2])
            if not picked:
                self.event('could not pick the %s cube: stopping' % colour)
                break
            if stop == 'pick':
                break
            if not source and self.p('find_shelf_with_stereo'):
                heading = self.find_box_stereo()
            else:
                heading = self.find_shelf(source[0] + math.pi if source else None)
            if heading is None:
                self.put_down(colour)
                break
            heading = self.square_up(heading)
            height, face_x = self.measure_shelf()
            if height is None or not self.p('min_shelf_height') <= height <= self.p('max_shelf_height'):
                if height is not None:
                    self.event('the shelf top (%.1f cm) is outside %.0f-%.1f cm: not placing'
                               % (height * 100, self.p('min_shelf_height') * 100, self.p('max_shelf_height') * 100))
                self.put_down(colour)
                break
            ys = self.cubes_on_shelf(height, face_x)
            if stop == 'shelf':
                break
            if not self.place(colour, height, face_x, ys, heading):
                break
            moved += 1
            if stop == 'place':
                break
            if source:
                self.return_to_source(source)
            else:
                self.return_to_cubes(area)
        self.event('mission complete: %d cube%s moved to the shelf' % (moved, '' if moved == 1 else 's'))
        self.save()


def main():
    rclpy.init()
    run_node(RoomMission())


if __name__ == '__main__':
    main()
