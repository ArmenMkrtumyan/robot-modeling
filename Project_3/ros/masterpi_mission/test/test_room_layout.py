"""Offline checks of the layout geometry and the mission's position corrections (no robot, no ROS graph).

    PYTHONPATH=<Project_3>/ros/warehouse_robot:<Project_3>/ros/masterpi_mission python3 -m pytest test/
"""
import math
import os

import numpy as np
import pytest

from masterpi_mission.room_layout import CUBE, INCH, RoomLayout

CONFIG = os.path.join(os.path.dirname(__file__), 'room_layout_3cubes.yaml')    # the 3-cube cell (the frame checks)
SONAR = 0.10344
START = RoomLayout.from_file(CONFIG, SONAR).start_distance   # as set up (layout file)


@pytest.fixture
def room():
    return RoomLayout.from_file(CONFIG, SONAR)


def test_frame(room):
    # the robot starts on the start line, facing the source box, its sonar `distance` from the face
    assert room.start[0] == pytest.approx(-(START + SONAR))
    assert room.start[1:] == [0.0, 0.0]
    assert room.source.face_x == 0.0 and room.place.face_x == pytest.approx(-42 * INCH)
    # as set up: blue on the left seen from the start (+y), red on the right, each cube's centre its inset
    # (to the front face) + half a cube into the box
    assert room.cubes['blue'] == pytest.approx((0.6 * INCH + CUBE / 2, 3.2 * INCH))
    assert room.cubes['red'][1] == pytest.approx(-3.2 * INCH)
    # places: on the far side of the place box's face (-x), same sideways lines as the cubes
    assert room.places[0] == pytest.approx((-42 * INCH - 1.5 * INCH - CUBE / 2, 3 * INCH))
    assert room.place_inset(1) == pytest.approx(1.5 * INCH + CUBE / 2)
    assert room.place_spacing == pytest.approx(3 * INCH)


def test_on_top(room):
    assert room.source.on_top(*room.cubes['green'])
    assert not room.source.on_top(-0.10, 0.0)                 # in front of the box: the floor
    assert not room.source.on_top(0.05, 0.30)                 # beside it
    assert room.place.on_top(*room.places[2])
    assert not room.place.on_top(*room.cubes['green'])


class FakeMission:
    """The RoomMission methods under test on a stand-in node: odometry and sonar set by hand."""

    def __init__(self, room):
        from masterpi_mission import room_mission
        M = room_mission.RoomMission
        for name in ('set_heading', 'expected_sonar', 'relocalize_at', 'world_pose', 'set_coordinate',
                     'to_world', 'to_base'):
            setattr(self, name, getattr(M, name).__get__(self))
        self.room, self.sonar_ahead, self.start = room, SONAR, list(room.start)
        self.odom, self.correction, self.events, self.reading = (0.0, 0.0, 0.0), np.eye(3), [], None

    def publish_correction(self):
        pass

    def event(self, text):
        self.events.append(text)

    def sonar_distance(self, samples=10):
        return self.reading


def test_expected_sonar_and_relocalize(room):
    m = FakeMission(room)
    assert m.expected_sonar(room.source) == pytest.approx(START)
    # odometry says the robot turned 180 deg and drove 2 cm towards the place box
    m.odom = (-0.02, 0.0, math.radians(180.0))
    x, y, yaw = m.world_pose()
    assert m.expected_sonar(room.place) == pytest.approx(x + room.gap - SONAR)
    m.reading = 0.300                       # squared up by the stereo camera: the sonar is the truth
    m.relocalize_at(room.place)
    x2, y2, yaw2 = m.world_pose()
    assert x2 == pytest.approx(room.place.face_x + 0.300 + SONAR)
    assert y2 == pytest.approx(y)
    assert math.degrees(abs(yaw2)) == pytest.approx(180.0)
    # driving straight on in the corrected frame moves along the room's -x
    m.odom = (-0.12, 0.0, math.radians(180.0))
    x3, y3, _ = m.world_pose()
    assert y3 == pytest.approx(y2, abs=1e-9) and x3 == pytest.approx(x2 - 0.10)


def test_set_heading_keeps_position(room):
    m = FakeMission(room)
    m.odom = (0.05, 0.03, math.radians(7.0))
    before = m.world_pose()
    m.set_heading(0.0)
    after = m.world_pose()
    assert after[:2] == pytest.approx(before[:2])
    assert after[2] == pytest.approx(0.0, abs=1e-9)
    # a cube 20 cm straight ahead in the robot frame is now straight ahead in the room frame too
    wx, wy = m.to_world(0.20, 0.0)
    assert wy == pytest.approx(after[1]) and wx == pytest.approx(after[0] + 0.20)


@pytest.mark.parametrize('height_in, at_least_deg', [(6.0, 115), (3.5, 145)])
def test_shelf_grasp_comes_down_over_the_cube(height_in, at_least_deg):
    """The planner picks the steepest gripper angle the servos allow, not the one with the most margin."""
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'tools'))
    from shelf_reach import Planner
    planner = Planner(78.0)
    margin, x, phi, hover = planner.plan_shelf_pick(1.5 * INCH + CUBE / 2 - 0.003, height_in * INCH)
    assert math.degrees(phi) >= at_least_deg
    assert math.degrees(margin) >= planner.p('min_margin_deg')
    assert x - (1.5 * INCH + CUBE / 2 - 0.003) - planner.sonar_ahead >= planner.p('min_front_gap') - 1e-9
