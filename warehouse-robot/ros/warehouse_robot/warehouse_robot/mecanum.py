"""Mecanum base kinematics, as in the proposal.

Body twist (vx forward, vy left, wz counter-clockwise) to wheel speeds, with wheel
radius r, half wheelbase lx, half track ly and L = lx + ly:

    w_FL = (vx - vy - L wz) / r        w_FR = (vx + vy + L wz) / r
    w_RL = (vx + vy - L wz) / r        w_RR = (vx - vy + L wz) / r

Wheel order everywhere: FL, FR, RL, RR; positive wheel speed rolls the wheel forward.
"""

import math

import numpy as np


class MecanumKinematics:

    def __init__(self, wheel_radius, half_wheelbase, half_track):
        self.r = float(wheel_radius)
        self.L = float(half_wheelbase + half_track)
        # Inverse kinematics: wheel speeds = J @ [vx, vy, wz].
        self.inverse = np.array([[1.0, -1.0, -self.L],
                                 [1.0, 1.0, self.L],
                                 [1.0, 1.0, -self.L],
                                 [1.0, -1.0, self.L]]) / self.r
        # Forward kinematics: the least-squares inverse, [vx, vy, wz] = F @ wheel speeds.
        self.forward = np.linalg.pinv(self.inverse)

    @classmethod
    def from_geometry(cls, geometry):
        base = geometry['base']
        return cls(base['wheel_radius'], base['half_wheelbase_lx'], base['half_track_ly'])

    def wheel_speeds(self, vx, vy, wz, max_speed=math.inf):
        """Wheel speeds in rad/s, scaled down together if any would exceed max_speed."""
        speeds = self.inverse @ np.array([vx, vy, wz], dtype=float)
        peak = np.abs(speeds).max()
        if peak > max_speed:
            speeds *= max_speed / peak
        return speeds

    def body_twist(self, wheel_speeds):
        """(vx, vy, wz) of the chassis from measured wheel speeds."""
        return self.forward @ np.asarray(wheel_speeds, dtype=float)
