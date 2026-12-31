#!/usr/bin/env python3
"""How the arm grasps a cube on a shelf (and places one), from the room mission's own planner
(RoomMission.plan_shelf_pick, the warehouse_robot arm kinematics, the real servo limits): the gripper angle
(how far below level it comes down over the cube) and how close the robot's front gets to the box.

    python3 tools/shelf_reach.py [--limit 78] [--heights 3.5 4 6] [--insets 0.5 1 1.5]   (inches)

Needs ROS 2 (Jazzy) Python on the path, like the mission's tests.
"""
import argparse
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, '..', 'ros', 'warehouse_robot'),
                os.path.join(HERE, '..', 'ros', 'masterpi_mission')]

from masterpi_mission import room_mission  # noqa: E402
from warehouse_robot.arm_kinematics import ArmKinematics  # noqa: E402
from warehouse_robot.geometry import load_geometry  # noqa: E402

INCH, CUBE = 0.0254, room_mission.CUBE


class Planner:
    """The mission's planning methods on a stand-in node."""

    def __init__(self, limit):
        geometry = load_geometry()
        self.kin = ArmKinematics.from_geometry(geometry)
        self.sonar_ahead = geometry['ultrasonic_in_base_footprint'][0]
        self.params = dict(room_mission.PARAMETERS, joint_limit_deg=limit)
        self.shelf_box = None
        M = room_mission.RoomMission
        for name in ('reachable', 'tool_ik', 'line_feasible', 'plan_line', 'plan_shelf_pick'):
            setattr(self, name, getattr(M, name).__get__(self))

    def p(self, name):
        return self.params[name]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--limit', type=float, default=room_mission.PARAMETERS['joint_limit_deg'])
    ap.add_argument('--heights', type=float, nargs='+', default=[3.5, 4.0, 5.0, 6.0])
    ap.add_argument('--insets', type=float, nargs='+', default=[0.5, 1.0, 1.5])
    a = ap.parse_args()
    planner = Planner(a.limit)
    reach = planner.p('grasp_reach')
    print('servo limit +-%.0f deg; cube = %.1f in; inset = box front edge -> cube front face' % (a.limit, CUBE / INCH))
    for h in a.heights:
        for inset in a.insets:
            plan = planner.plan_shelf_pick(inset * INCH + CUBE / 2 + reach, h * INCH)
            if plan is None:
                print('  %.1f in box, cube %.1f in back: out of reach' % (h, inset))
                continue
            margin, x, phi, hover = plan
            front = x - (inset * INCH + CUBE / 2 + reach) - planner.sonar_ahead
            print('  %.1f in box, cube %.1f in back: gripper %2.0f deg below level, robot front %.1f in (%.1f cm) from '
                  'the box, %.0f deg servo margin' % (h, inset, math.degrees(phi) - 90, front / INCH, front * 100,
                                                     math.degrees(margin)))


if __name__ == '__main__':
    main()
