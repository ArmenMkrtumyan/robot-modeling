#!/usr/bin/env python3
"""Project 2 mission: fill a warehouse order by moving boxes from shelf A to shelf B.

Fully autonomous once started. What it is given (config/warehouse.yaml): where the shelves and
the storage slots on shelf B are, and the pick list (which colours to move). What it works out
itself, from its sensors, while it runs:
  - where the boxes on shelf A are (wrist camera, colour detection);
  - which box to fetch next: the nearest one still on the pick list (decide_next_box);
  - where to put it: it looks at shelf B and takes the first free slot (decide_slot); one slot
    already holds an old box, and the boxes it stored itself are seen the same way;
  - how to get there: ultrasonic docking, mecanum IK, closed-form and Jacobian arm IK.

Sequence: look at shelf A -> pick the nearest listed box -> look at shelf B -> place it in the
first free slot -> go back for the nearest remaining box (remembering where it saw the boxes,
and checking again when it gets there) -> ... until the list is done.
"""

import math

import numpy as np

from warehouse_robot.mission_base import GRIPPER_HOLD, GRIPPER_OPEN, MissionBase, run_node

HOVER = 0.04          # m above the grasp height (the arm is small: shelves are near its reach)
GRIPPER_RELEASE = 0.0 # rad: 41 mm between the fingertips, 5 mm clear of the box on each side; opening
                      # wide (54 mm) right above the deck swings the claws into it and shoves the robot
SLOT_REACH = 0.06     # a box marks the slot nearest to it as taken, if within half the 12 cm slot spacing


class WarehouseMission(MissionBase):

    def __init__(self):
        super().__init__('warehouse_mission', 'warehouse.yaml')
        self.shelf_height = self.layout['shelf_height']
        self.tool_angle = math.radians(self.layout['gripper_angle_deg'])
        self.grasp_z = self.shelf_height + 0.020     # tool point: 5 mm of finger below the box centre
        self.place_z = self.shelf_height + 0.024
        self.slots = [tuple(s) for s in self.layout['slots']]

    def shelf(self, name):
        return self.layout['shelves'][name]

    def line_x(self, name, distance):
        """Robot x where the ultrasonic reads `distance` from the shelf's front face."""
        s = self.shelf(name)
        return self.surface_coordinate(s['facing'], 'x', s['front_x'], distance)

    def correct_on_shelf(self, name):
        s = self.shelf(name)
        distance = self.sonar_distance(samples=5)
        if distance is not None:
            self.set_coordinate('x', self.surface_coordinate(s['facing'], 'x', s['front_x'], distance))

    def carry_pose(self):
        self.arm_to(self.tool_ik(0.13, 0.0, 0.17, self.tool_angle), 2.0)   # box high, clear of both shelves

    # ---------------------------------------------------------------- perception
    def look_at_shelf(self, name, y):
        """Stop 20 cm from a shelf at `y`, raise the wrist camera, list the boxes on its deck."""
        s = self.shelf(name)
        self.drive_to(self.line_x(name, self.layout['look_distance']), y, s['facing'], 0.02)
        self.correct_on_shelf(name)
        self.arm_pose('look', 2.5)
        m = 0.03
        deck = ((s['x'][0] - m, s['x'][1] + m), (s['y'][0] - m, s['y'][1] + m))
        boxes = self.wrist_boxes(region=deck)
        self.event(f'wrist camera, shelf {name}: '
                   + (', '.join(f'{c} box at ({x:.2f}, {y:.2f})' for c, x, y in boxes) or 'no boxes'))
        return boxes

    # ---------------------------------------------------------------- decisions
    def decide_next_box(self, known, wanted):
        """The box on the pick list that is closest to the robot now: (colour, (x, y)) or None."""
        x, y, _ = self.world_pose()
        options = sorted((math.hypot(p[0] - x, p[1] - y), c) for c, p in known.items() if c in wanted)
        if not options:
            return None
        if len(options) == 1:
            self.event(f'decision: fetch the {options[0][1]} box next, the last one on the list')
        else:
            self.event('decision: fetch the ' + options[0][1] + ' box next, the nearest on the list ('
                       + ', '.join(f'{c} {d:.2f} m' for d, c in options) + ')')
        return options[0][1], known[options[0][1]]

    def decide_slot(self, boxes):
        """First free slot on shelf B (index), from the boxes the camera sees there; None if full."""
        taken = set()
        for _, bx, by in boxes:
            distance, nearest = min((math.hypot(bx - sx, by - sy), i) for i, (sx, sy) in enumerate(self.slots))
            if distance < SLOT_REACH:
                taken.add(nearest)
        taken = sorted(taken)
        free = [i for i in range(len(self.slots)) if i not in taken]
        names = lambda indices: ', '.join(str(i + 1) for i in indices) or 'none'
        self.event(f'shelf B: slots taken {names(taken)}, free {names(free)}'
                   + (f' -> decision: slot {free[0] + 1}' if free else ' -> shelf B is full'))
        return free[0] if free else None

    # ---------------------------------------------------------------- actions
    def pick(self, colour, position):
        s = self.shelf('A')
        self.event(f'sliding sideways to line up with the {colour} box (mecanum wheels)')
        self.drive_to(self.line_x('A', self.layout['look_distance']), position[1], s['facing'], 0.008)
        self.event('driving up to shelf A until the ultrasonic reads 2.5 cm')
        self.dock(s['facing'], self.layout['dock_distance'])
        self.correct_on_shelf('A')
        bx, by = self.to_base(*position)
        self.gripper(GRIPPER_OPEN, wait=0.3)
        self.event(f'hovering above the {colour} box: close-up check with the wrist camera')
        self.arm_to(self.tool_ik(bx, by, self.grasp_z + HOVER, self.tool_angle), 2.0)
        bx, by = self.close_up_check(colour, position, bx, by)
        self.event(f'picking the {colour} box: gripper moves straight down (Jacobian IK)')
        self.tool_line((bx, by, self.grasp_z + HOVER), (bx, by, self.grasp_z), 2.5, f'pick {colour}: descend',
                       self.tool_angle)
        self.gripper(GRIPPER_HOLD)
        self.hold(colour, attach=True)
        self.tool_line((bx, by, self.grasp_z), (bx, by, self.grasp_z + HOVER), 2.0, f'pick {colour}: lift',
                       self.tool_angle)
        self.carry_pose()
        self.event(f'holding the {colour} box')
        self.drive_to(self.line_x('A', self.layout['look_distance']), position[1], s['facing'], 0.02)

    def close_up_check(self, colour, position, bx, by):
        """Re-measure the box from right above it and correct the grasp point (returns base x, y).

        From the look position (20 cm away, shallow view) the box position is good to about 1.5 cm;
        from the hover pose the camera is about 10 cm away and looks down on it, which is far more
        precise. A box grasped off-centre would be carried, and placed, off-centre.
        """
        s, m = self.shelf('A'), 0.03
        deck = ((s['x'][0] - m, s['x'][1] + m), (s['y'][0] - m, s['y'][1] + m))
        seen = [(x, y) for c, x, y in self.wrist_boxes(frames=3, region=deck) if c == colour]
        if not seen:
            self.event(f'close-up check: {colour} box not in view, keeping the first estimate')
            return bx, by
        x, y = min(seen, key=lambda p: math.hypot(p[0] - position[0], p[1] - position[1]))
        shift = math.hypot(x - position[0], y - position[1])
        if shift > 0.05:     # not the same box: keep the first estimate
            self.event(f'close-up check: nearest {colour} box is {shift * 100:.1f} cm away, keeping the first estimate')
            return bx, by
        self.event(f'close-up check: the {colour} box is {shift * 100:.1f} cm from the first estimate; correcting the grasp')
        bx, by = self.to_base(x, y)
        self.arm_to(self.tool_ik(bx, by, self.grasp_z + HOVER, self.tool_angle), 1.0)
        return bx, by

    def check_shelf_b(self, colour):
        """Carry the box to shelf B and look at it: returns the chosen slot index (or None)."""
        s = self.shelf('B')
        self.event(f'carrying the {colour} box to shelf B; looking for a free slot')
        centre = float(np.mean([y for _, y in self.slots]))
        # arrive in front of shelf B still facing the south wall (part of the 180 deg turn the robot
        # makes anyway) and measure it, so the y estimate is fresh for judging slots and placing
        line = self.line_x('B', self.layout['look_distance'])
        self.drive_to(line, centre, self.layout['localization'][0]['heading'], tolerance=0.03)
        self.relocalize(self.layout['localization'])
        boxes = self.look_at_shelf('B', centre)
        self.snapshot('wrist', f'wrist_camera_shelf_B_before_{colour}')
        slot = self.decide_slot(boxes)
        self.carry_pose()
        return slot

    def place(self, colour, index):
        s, (sx, sy) = self.shelf('B'), self.slots[index]
        line = self.line_x('B', self.layout['look_distance'])
        self.event(f'sliding sideways to line up with slot {index + 1}')
        self.drive_to(line, sy, s['facing'], 0.008)
        self.event('driving up to shelf B until the ultrasonic reads 2.5 cm')
        self.dock(s['facing'], self.layout['dock_distance'])
        self.correct_on_shelf('B')
        bx, by = self.to_base(sx, sy)
        self.arm_to(self.tool_ik(bx, by, self.place_z + HOVER, self.tool_angle), 2.0)
        self.tool_line((bx, by, self.place_z + HOVER), (bx, by, self.place_z), 2.5, f'place {colour}: lower',
                       self.tool_angle)
        self.hold(colour, attach=False)
        self.gripper(GRIPPER_RELEASE)
        self.event(f'stored the {colour} box in slot {index + 1}')
        self.tool_line((bx, by, self.place_z), (bx, by, self.place_z + HOVER), 2.0, f'place {colour}: retreat',
                       self.tool_angle)
        self.drive_to(line, sy, s['facing'], 0.02)
        self.arm_pose('look', 2.0)

    # ---------------------------------------------------------------- mission
    def run(self):
        self.wait_until_ready()
        wanted = list(self.layout['order'])
        self.event(f'order received: move the {", ".join(wanted)} boxes to shelf B')
        self.release_all()
        self.gripper(0.0, wait=0.2)
        shelf_a = self.shelf('A')
        known = {c: (x, y) for c, x, y in self.look_at_shelf('A', float(np.mean(shelf_a['y'])))}
        self.snapshot('wrist', 'wrist_camera_shelf_A')
        for colour in [c for c in wanted if c not in known]:
            self.event(f'no {colour} box on shelf A: skipping it')
            wanted.remove(colour)
        stored, first = [], True
        while wanted:
            choice = self.decide_next_box(known, wanted)
            if choice is None:
                break
            colour, position = choice
            if not first:      # back at shelf A: check the box is still where it was seen
                seen = {c: (x, y) for c, x, y in self.look_at_shelf('A', position[1])}
                known.update(seen)
                if colour not in seen:
                    self.event(f'the {colour} box is gone from shelf A: skipping it')
                    wanted.remove(colour)
                    known.pop(colour)
                    continue
                position = seen[colour]
            first = False
            self.snapshot('wrist', f'wrist_camera_before_{colour}')
            self.pick(colour, position)
            wanted.remove(colour)
            known.pop(colour)
            slot = self.check_shelf_b(colour)
            if slot is None:
                self.event(f'no free slot on shelf B: stopping, still holding the {colour} box')
                break
            self.place(colour, slot)
            stored.append(colour)
        self.event(f'order complete: stored {", ".join(stored) or "nothing"} (in that sequence)')
        self.event('mission complete')
        self.save()


def main():
    import rclpy
    rclpy.init()
    run_node(WarehouseMission())


if __name__ == '__main__':
    main()
