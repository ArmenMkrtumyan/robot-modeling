"""The layout mission's logic (RoomMission.run_layout) against a simulated cell: a robot whose strafes fall
30 % short and whose turns are 4 % off, a noisy sonar and cameras that report what is really there. The
arm, the grasp and the placing are stand-ins (they are tested on the robot); what this checks is the
sequence, the position corrections and the decisions against the layout.

    PYTHONPATH=<Project_3>/ros/warehouse_robot:<Project_3>/ros/masterpi_mission python3 -m pytest test/
"""
import math
import os

import numpy as np
import pytest

from masterpi_mission import room_mission
from masterpi_mission.room_layout import CUBE, RoomLayout

CONFIG = os.path.join(os.path.dirname(__file__), 'room_layout_3cubes.yaml')    # the 3-cube cell, for the harder cases
CELL = os.path.join(os.path.dirname(__file__), '..', 'config', 'room_layout.yaml')  # the mission's cell (2 cubes)
SONAR = 0.10344
STRAFE, TURN = 0.70, 1.04          # real motion per commanded: sideways, turning
wrap = room_mission.wrap


class SimMission(room_mission.RoomMission):

    def __init__(self, room, start_error=(0.0, 0.0, 0.0), heights=None, stop_after='', strafe=STRAFE, turn=TURN):
        self.strafe, self.turn_gain = strafe, turn
        self.room, self.sonar_ahead, self.start = room, SONAR, list(room.start)
        self.world = room                            # the cell as it really is (the layout, unless a test moves it)
        self.params = dict(room_mission.PARAMETERS, stop_after=stop_after)
        self.odom, self.correction, self.events = (0.0, 0.0, 0.0), np.eye(3), []
        self.truth = [room.start[0] + start_error[0], room.start[1] + start_error[1], math.radians(start_error[2])]
        self.heights = heights or {'source': room.source.height, 'place': room.place.height}
        self.on_source = dict(room.cubes)            # colour -> true (x, y)
        self.on_place, self.held = {}, None
        self.last_stereo, self.cube_inset, self.last_grasp, self.top_by_stereo = None, {}, None, None
        self.filled, self.ignored, self.last_floor = set(), [], []
        self.rng = np.random.default_rng(1)

    # ----- the simulated world ------------------------------------------------------------
    def p(self, name):
        return self.params[name]

    def event(self, text):
        self.events.append(text)

    def publish_correction(self):
        pass

    def pulse(self, vx, vy, wz, seconds):
        self.move(vx * seconds, vy * seconds, wz * seconds)

    def move(self, forward, left, turn):
        """Commanded body motion: odometry takes it as commanded, the robot does it with the errors."""
        ox, oy, oyaw = self.odom
        self.odom = (ox + math.cos(oyaw) * forward - math.sin(oyaw) * left,
                     oy + math.sin(oyaw) * forward + math.cos(oyaw) * left, oyaw + turn)
        tx, ty, tyaw = self.truth
        left *= self.strafe
        self.truth = [tx + math.cos(tyaw) * forward - math.sin(tyaw) * left,
                      ty + math.sin(tyaw) * forward + math.cos(tyaw) * left, wrap(tyaw + turn * self.turn_gain)]

    def facing_box(self):
        tx, ty, tyaw = self.truth
        if math.cos(tyaw) > 0.9:
            return self.world.source, 'source'
        if math.cos(tyaw) < -0.9:
            return self.world.place, 'place'
        return None, None

    def true_sonar(self):
        box, _ = self.facing_box()
        if box is None:
            return None
        tx, ty, tyaw = self.truth
        sx, sy = tx + math.cos(tyaw) * SONAR, ty + math.sin(tyaw) * SONAR
        d = (box.face_x - sx) / math.cos(tyaw)
        hit = sy + math.sin(tyaw) * d
        return d if abs(hit - box.offset) <= box.width / 2 and d > 0 else None

    def true_base(self, x, y):
        tx, ty, tyaw = self.truth
        dx, dy = x - tx, y - ty
        return math.cos(tyaw) * dx + math.sin(tyaw) * dy, -math.sin(tyaw) * dx + math.cos(tyaw) * dy

    # ----- stand-ins for the robot's actions and sensors ----------------------------------
    def sonar_distance(self, samples=10):
        d = self.true_sonar()
        return None if d is None else d + self.rng.normal(0, 0.003)

    def drive_to(self, x, y, heading_deg, tolerance=0.01, timeout=60.0, watch_sonar=True):
        px, py, yaw = self.world_pose()
        dx, dy = x - px, y - py
        self.move(math.cos(yaw) * dx + math.sin(yaw) * dy, -math.sin(yaw) * dx + math.cos(yaw) * dy, 0.0)
        self.move(0.0, 0.0, wrap(math.radians(heading_deg) - yaw))
        return 0.0

    def approach(self, heading, distance, max_travel=3.0, timeout=90.0):
        d = self.true_sonar()
        if d is not None and abs(d - distance) <= max_travel:
            self.move(d - distance, 0.0, 0.0)
        return self.sonar_distance()

    def square_up(self, heading):
        box, _ = self.facing_box()
        if box is not None:
            self.move(0.0, 0.0, wrap(math.radians(box.facing_deg) - self.truth[2]) / self.turn_gain)
        return math.radians(self.heading_deg())

    def stereo_box(self):
        box, which = self.facing_box()
        if box is None:
            return None
        d = self.true_sonar()
        if d is None:          # the real stereo camera sees the whole face over a wide angle, not where the sonar hits
            tx, _, tyaw = self.truth
            d = abs(box.face_x - (tx + math.cos(tyaw) * SONAR))
        cubes = self.on_source if which == 'source' else self.on_place
        seen = []
        for x, y in cubes.values():
            bx, by = self.true_base(x, y)
            seen.append({'lateral': self.p('stereo_lateral') - by, 'inset': abs(x - box.face_x) - CUBE / 2})
        self.last_stereo = {'height': self.heights[which] + self.rng.normal(0, 0.002), 'face': d, 'yaw': 0.0,
                            'cubes': seen}
        return self.last_stereo

    def source_cubes(self, heading, known_height=None):
        stereo = self.stereo_box()
        self.top_by_stereo = stereo['height'] if stereo else None
        found = [(c, *self.to_world(*self.true_base(x, y))) for c, (x, y) in self.on_source.items()]
        found.append(('red', *self.to_world(0.9, 0.4)))          # the red bag, far beyond the box
        return found, known_height

    def pick_from_shelf(self, colour, cx, cy, height, heading):
        x, y = self.on_source[colour]
        for _ in range(4):                       # slide until the camera sees it straight ahead
            by = self.true_base(x, y)[1]
            if abs(by) <= 0.004:
                break
            px, py, yaw = self.world_pose()
            self.drive_to(px - math.sin(yaw) * by, py + math.cos(yaw) * by, math.degrees(heading))
        bx, by = self.true_base(x, y)
        self.last_grasp = self.to_world(bx, by)
        self.held = self.on_source.pop(colour)
        self.approach(heading, self.p('look_distance'))
        return True

    def pick_from_above(self, colour, cx, cy, height, heading):     # the same stand-in (lines up, takes it)
        return self.pick_from_shelf(colour, cx, cy, height, heading)

    def cubes_on_shelf(self, height, face_x):
        return [self.true_base(x, y)[1] for x, y in self.on_place.values()]

    def place(self, colour, height, face_x, ys, heading, spot=None, place_inset=None, lineup=None):
        if abs(spot) > 0.005:
            wx, wy = self.to_world(0.0, spot)
            self.drive_to(wx, wy, math.degrees(heading))
        tx, ty, tyaw = self.truth
        reach = self.true_sonar() + SONAR + place_inset
        self.on_place[colour] = (tx + math.cos(tyaw) * reach, ty + math.sin(tyaw) * reach)
        self.held = None
        self.approach(heading, self.p('look_distance'))
        return True

    def put_down(self, colour):
        self.event('PUT DOWN %s' % colour)

    def arm_to(self, *args, **kwargs):
        pass

    def gripper(self, *args, **kwargs):
        pass

    def save(self):
        pass

    def pick_dropped(self, colour, source):
        return None


@pytest.fixture
def room(monkeypatch):
    monkeypatch.setattr(room_mission.rclpy, 'ok', lambda: True)     # no ROS context in the test
    return RoomLayout.from_file(CONFIG, SONAR)


@pytest.mark.parametrize('strafe, turn, start_error', [
    (0.70, 1.04, (0.01, 0.005, 2.0)),
    (0.50, 0.95, (-0.02, -0.025, -3.0)),      # half the strafe, turns 5 % short, placed 1 in off the line
    (1.00, 1.00, (0.0, 0.0, 0.0)),
])
def test_all_three_go_straight_across(room, strafe, turn, start_error):
    sim = SimMission(room, start_error=start_error, strafe=strafe, turn=turn)
    sim.run_layout()
    log = '\n'.join(sim.events)
    assert sorted(sim.on_place) == ['blue', 'green', 'red'], log
    assert 'mission complete: 3 cubes' in log
    assert 'ignoring a red blob' in log                     # the bag is not on the box
    for colour, (x, y) in sim.on_place.items():
        # straight across from where the cube stood (the places are on the same lines), despite strafes
        # falling short and turns off
        target = min(room.places, key=lambda p: abs(p[1] - room.cubes[colour][1]))
        assert abs(y - target[1]) < 0.012, (colour, y, target, log)
        assert abs(x - target[0]) < 0.012, (colour, x, target, log)


def test_starts_wherever_the_robot_is(room):
    """The robot starts 8 cm farther back than the layout says: the start is measured, not refused."""
    sim = SimMission(room, start_error=(-0.08, 0.0, 0.0))
    sim.run_layout()
    log = '\n'.join(sim.events)
    assert sorted(sim.on_place) == ['blue', 'green', 'red'], log
    assert 'starting from there' in log


def test_stops_when_there_is_no_box_ahead_at_the_start(room):
    sim = SimMission(room, start_error=(-1.5, 0.0, 0.0))     # 1.5 m back: nothing in the sonar's range
    sim.run_layout()
    assert not sim.on_place and 'no box ahead to start from' in '\n'.join(sim.events)


def test_places_on_a_box_of_another_height(room):
    """A place box lower or higher than the layout's, but in the arm's range: placed at the measured height."""
    listed = room.place.height
    sim = SimMission(room, heights={'source': room.source.height, 'place': listed - 0.03})
    sim.run_layout()
    log = '\n'.join(sim.events)
    assert sorted(sim.on_place) == ['blue', 'green', 'red'], log
    assert 'not %.1f as the layout says' % (listed * 100) in log
    assert room.place.height == pytest.approx(listed - 0.03, abs=0.006)       # placed at the measured height


def test_stops_when_the_place_box_is_too_high_for_the_arm(room):
    sim = SimMission(room, heights={'source': room.source.height, 'place': 0.20})
    sim.run_layout()
    log = '\n'.join(sim.events)
    assert not sim.on_place and 'PUT DOWN' in log, log
    assert "outside the arm's placing range" in log or 'not a box the arm works on' in log, log


def test_stop_after_shelf_holds_the_cube(room):
    sim = SimMission(room, stop_after='shelf')
    sim.run_layout()
    log = '\n'.join(sim.events)
    assert sim.held is not None and not sim.on_place
    assert 'goes to place 2' in log                         # green, from the middle: the middle place


class ArmSim(SimMission):
    """The real pick_from_above (stereo lining up, planner, arm motions) with a simulated arm: the claws close on
    the cube if the tool point ends within 1.2 cm of its centre sideways and 1.5 cm along."""

    def __init__(self, room, **kwargs):
        super().__init__(room, **kwargs)
        from warehouse_robot.arm_kinematics import ArmKinematics
        from warehouse_robot.geometry import load_geometry
        self.kin = ArmKinematics.from_geometry(load_geometry())
        self.shelf_box, self.tool, self.lines, self.arm_moves, self.claw = None, None, [], 0, None

    pick_from_above = room_mission.RoomMission.pick_from_above
    slide_sideways = room_mission.RoomMission.slide_sideways

    def arm_to(self, q, seconds=2.0):
        self.arm_moves += 1
        if not self.lines:
            self.moves_before_lines = self.arm_moves

    def tool_line(self, start, end, seconds, label, phi):
        self.tool_ik(*start, phi)
        self.tool_ik(*end, phi)               # raises ValueError if out of reach
        self.lines.append((label, start, end, phi))
        self.tool = end

    def gripper(self, angle, wait=0.8):
        if angle == self.p('gripper_grip') and self.tool is not None:
            colour = min(self.on_source, key=lambda c: math.hypot(*np.subtract(self.true_base(*self.on_source[c]),
                                                                                 self.tool[:2])))
            bx, by = self.true_base(*self.on_source[colour])
            if abs(self.tool[1] - by) < 0.012 and abs(self.tool[0] - bx) < 0.015:
                self.held = self.on_source.pop(colour)
                self.claw = colour

    def holding(self, colour, frames=3):
        return self.claw == colour

    def stereo_box(self):
        # both eyes see a cube on the box only from ~8 cm right to ~12 cm left of the robot's middle (at 30 cm),
        # and no face closer than ~25 cm
        d = self.true_sonar()
        if d is None or d < 0.22:
            return None
        box = super().stereo_box()
        if box is not None:
            box['cubes'] = [k for k in box['cubes'] if -0.08 <= self.p('stereo_lateral') - k['lateral'] <= 0.12]
        return box

    def snapshot(self, *args):
        pass


@pytest.mark.parametrize('strafe, colour', [(1.0, 'red'), (0.5, 'red'), (0.5, 'blue')])
def test_pick_from_above_lines_up_by_stereo_and_comes_down(room, strafe, colour):
    sim = ArmSim(room, strafe=strafe, start_error=(0.0, -0.02, 0.0))      # robot 2 cm right of the line
    assert sim.check_start() and sim.dock_source() is not None
    sim.arm_moves = 0                                                      # blue: 12 cm left, outside the stereo view
    sim.approach(0.0, 0.17)                                                # the two-view look ends 17 cm from the box
    x, y = room.cubes[colour]
    assert sim.pick_from_above(colour, x, y, room.source.height, 0.0), '\n'.join(sim.events)
    assert sim.claw == colour
    downs = [line for line in sim.lines if line[0].endswith('down')]
    assert len(downs) == 1
    _, start, end, phi = downs[0]
    assert start[:2] == end[:2] and start[2] > end[2]                      # straight down onto the cube
    assert math.degrees(phi) >= 110                                        # tilted down
    assert sim.moves_before_lines <= 2                                     # carry, over the cube: no up and down
    assert 'lined up on the %s cube' % colour in '\n'.join(sim.events)       # the robot itself in front of it


def test_white_box_farther_than_the_layout_is_found_by_its_sensors(room):
    """A place box farther away than the layout says is found by the sonar and the stereo camera."""
    import copy
    world = copy.deepcopy(room)
    world.move_place_box(world.place.face_x - 10 * 0.0254)          # really 10 in farther than the layout says
    sim = SimMission(room)
    sim.world = world
    sim.run_layout()
    log = '\n'.join(sim.events)
    assert sorted(sim.on_place) == ['blue', 'green', 'red'], log
    assert 'farther than the layout says' in log
    for colour, (x, y) in sim.on_place.items():
        target = min(world.places, key=lambda p: abs(p[1] - room.cubes[colour][1]))
        assert abs(y - target[1]) < 0.012 and abs(x - target[0]) < 0.012, (colour, x, y, target, log)


class MissOnce(SimMission):
    """The first grasp closes on nothing, but the mission (trusting the grasp, no check) carries on."""

    def __init__(self, room, **kwargs):
        super().__init__(room, **kwargs)
        self.missed = None

    def pick_from_above(self, colour, cx, cy, height, heading):
        if self.missed is None:
            self.missed = colour
            self.last_grasp = (cx, cy)
            self.approach(heading, self.p('look_distance'))
            return True                          # trusted: nothing in the claws
        return super().pick_from_above(colour, cx, cy, height, heading)

    def place(self, colour, height, face_x, ys, heading, spot=None, place_inset=None, lineup=None):
        if self.held is None:                    # empty claws open over the place: nothing lands
            self.approach(heading, self.p('look_distance'))
            return True
        return super().place(colour, height, face_x, ys, heading, spot, place_inset)


def test_a_missed_grasp_is_seen_on_the_next_look_and_picked_again(room):
    """No checks at the claws; which cubes are left on the box tells what was carried."""
    sim = MissOnce(room)
    sim.run_layout()
    log = '\n'.join(sim.events)
    assert sorted(sim.on_place) == ['blue', 'green', 'red'], log
    assert 'the %s cube is still on the box: the last trip carried nothing' % sim.missed in log
    assert 'mission complete: 3 cubes moved' in log, log


class DropSim(ArmSim):
    """The real place too: the held cube drops where the hold pose's fingertips are when the claws open."""

    def place(self, colour, *args, **kwargs):
        self.placing = colour
        return room_mission.RoomMission.place(self, colour, *args, **kwargs)

    def gripper(self, angle, wait=0.8):
        if angle == self.p('gripper_place_release') and self.held is not None:
            bx, by = self.hold_fingertips()[:2]
            tx, ty, tyaw = self.truth
            self.on_place[self.placing] = (tx + math.cos(tyaw) * bx - math.sin(tyaw) * by,
                                        ty + math.sin(tyaw) * bx + math.cos(tyaw) * by)
            self.held, self.claw = None, None
            return
        super().gripper(angle, wait)


@pytest.mark.parametrize('strafe', [0.3, 0.45, 1.0])
def test_places_by_letting_go_over_the_box_each_a_place_apart(room, strafe):
    """Each cube is let go over the place box; the robot lines up sideways on the cubes already there."""
    sim = DropSim(room, strafe=strafe)
    sim.run_layout()
    log = '\n'.join(sim.events)
    assert sorted(sim.on_place) == ['blue', 'green', 'red'], log
    assert log.count('above its top: letting go') == 3, log
    box = room.place
    ys = sorted(y for _, y in sim.on_place.values())
    for x, y in sim.on_place.values():                 # on the box: in from its face, within its width
        assert 0.02 <= abs(x - box.face_x) <= 0.07, (x, box.face_x, log)
    assert min(b - a for a, b in zip(ys, ys[1:])) >= 0.06, (ys, log)    # a cube's width apart and more


class _SquareStub:
    """Just what RoomMission.square_up uses: scripted stereo yaw readings, recorded turn pulses."""

    def __init__(self, readings):
        self.readings, self.turns, self.events = list(readings), [], []

    def p(self, name):
        return room_mission.PARAMETERS[name]

    def stereo_box(self):
        return {'yaw': self.readings.pop(0)} if self.readings else None

    def event(self, text):
        self.events.append(text)

    def lineup_eff(self):
        return {'slide': 0.4, 'turn': 1.0}

    def pulse(self, vx, vy, wz, seconds):
        self.turns.append(math.degrees(wz * seconds))

    def heading_deg(self):
        return 0.0

    def turn_step(self, deg):
        self.turns.append(deg)
        return 0.108 + abs(deg) / 53.5

    box_ahead = room_mission.RoomMission.box_ahead
    learn_turn = room_mission.RoomMission.learn_turn


def test_square_up_ignores_a_reading_of_another_face():
    # -21.3 deg (right), then the box's narrow end reads +30.5: a reading of another face
    stub = _SquareStub([-21.3, +30.5, +31.0])
    room_mission.RoomMission.square_up(stub, 0.0)
    assert len(stub.turns) == 1 and stub.turns[0] == pytest.approx(-12.0, abs=0.3)     # one step only
    assert any('another face' in e for e in stub.events)


def test_square_up_turns_in_small_steps_looking_after_each():
    # -24.5 deg read: turns in steps, a look after each
    stub = _SquareStub([-24.5, -12.5, -0.5])
    room_mission.RoomMission.square_up(stub, 0.0)
    assert [round(t, 1) for t in stub.turns] == [-12.0, -12.0]


def test_looks_for_the_box_turning_slowly_both_ways():
    stub = _SquareStub([])
    stub.turn_step = lambda deg: (stub.turns.append(deg), stub.readings.append(None))
    seen = iter([None] * 4 + [{'yaw': 3.0}])        # nothing for 3 steps right and back, then found on the left
    stub.stereo_box = lambda: next(seen)
    box = room_mission.RoomMission.look_for_box(stub, "the white box", sides=((-1.0, 45.0), (1.0, 45.0)))
    assert box == {'yaw': 3.0}
    assert stub.turns == [-15.0] * 3 + [45.0, 15.0]


def test_square_up_trusts_a_turn_that_went_farther_than_asked():
    # +29.0, then +7.6 after one step (the turn went farther than asked): the same face, not another
    stub = _SquareStub([+29.0, +7.6, +0.5])
    room_mission.RoomMission.square_up(stub, 0.0)
    assert stub.turns == [12.0, 7.6]
    assert not any('another face' in e for e in stub.events)


def test_faces_no_box_could_have_are_not_used():
    # squaring up to the place box, the stereo camera reads a face 52.9 cm high 114 cm away
    stub = _SquareStub([])
    stub.last_stereo = 'the white box'
    readings = iter([{'height': 0.529, 'face': 1.142, 'yaw': 3.2}, {'height': 0.121, 'face': 0.41, 'yaw': 8.2}])
    stub.stereo_box = lambda: next(readings)
    assert stub.box_ahead() is None and stub.last_stereo is None
    assert stub.box_ahead()['yaw'] == 8.2


def test_turn_pulses_are_sized_by_the_robots_real_turn_rate():
    # the robot turns ~53.5 deg/s once going, after ~0.11 s
    stub = _SquareStub([])
    pulses = []
    stub.pulse = lambda vx, vy, wz, secs: pulses.append((wz, secs))
    room_mission.RoomMission.turn_step(stub, -8.0)
    P = room_mission.PARAMETERS
    assert pulses[0][0] < 0 and pulses[0][1] == pytest.approx(P['turn_pulse_dead_s'] + 8.0 / P['turn_pulse_rate_dps'])


@pytest.mark.parametrize('with_at', [True, False])
def test_a_cube_seen_with_the_robot_askew_is_placed_across_the_robot(with_at):
    # lined up -0.1 cm along the box's edge, the robot turned 2.4 deg left (yaw -2.4), the box face 30.1 cm
    # from the camera, the cube 0.4 cm in: across the robot the cube is ~1.3 cm right, not -0.1
    stub = _SquareStub([])
    lean, lateral, ahead = math.radians(2.4), 0.070 + 0.001, 0.301 + 0.004
    cube = {'lateral': lateral, 'inset': 0.004}
    if with_at:
        cube['at'] = [lateral * math.cos(lean) + ahead * math.sin(lean), 0.0, ahead * math.cos(lean)]
    y = room_mission.RoomMission.cube_robot_y(stub, cube, {'yaw': -2.4, 'face': 0.301})
    assert y == pytest.approx(-0.0137, abs=0.001)
    square = room_mission.RoomMission.cube_robot_y(stub, {'lateral': lateral, 'inset': 0.004}, {'yaw': 0.0, 'face': 0.3})
    assert square == pytest.approx(-0.001)


def test_cubes_the_stereo_camera_still_sees_keep_the_mission_going():
    # back at the source box for blue (+8.1 cm), the robot stands ~1.5 cm left of the middle: the arm camera
    # sees no cube, the stereo camera sees blue 6.6 cm to the left
    stub = _SquareStub([])
    pose = {'x': -0.40, 'y': 0.081}
    stub.room = type('Room', (), {'cubes': {'blue': (0.015, 0.081), 'green': (0.015, 0.0), 'red': (0.015, -0.081)}})()
    stub.world_pose = lambda: (pose['x'], pose['y'], 0.0)
    stub.to_base = lambda wx, wy: (wx - pose['x'], wy - pose['y'])
    stub.set_coordinate = lambda k, v: pose.__setitem__(k, v)
    stub.last_stereo = {'cubes': [{'lateral': 0.070 - 0.066, 'inset': 0.001}]}
    cubes = room_mission.RoomMission.cubes_by_stereo(stub, ['green'])
    assert [c for c, _, _ in cubes] == ['blue']                       # only the one it sees
    assert pose['y'] == pytest.approx(0.015)
    stub.last_stereo = {'cubes': []}
    assert room_mission.RoomMission.cubes_by_stereo(stub, ['green']) == []


def test_the_two_cube_cell_moves_both_cubes(monkeypatch):
    # two cubes (which colours: the layout file)
    monkeypatch.setattr(room_mission.rclpy, 'ok', lambda: True)
    cell = RoomLayout.from_file(CELL, SONAR)
    assert len(cell.cubes) == 2
    sim = SimMission(cell)
    sim.run_layout()
    log = '\n'.join(sim.events)
    assert sorted(sim.on_place) == sorted(cell.cubes), log
    assert 'all moved' in log
