"""Kinematics of the 4-DOF arm: DH forward kinematics, Jacobian and inverse kinematics.

Shared by the ROS nodes and the analysis scripts. Plain NumPy, no ROS, and Python 3.6
compatible, so the same file can later run on the robot's Jetson Nano.

Standard DH parameters (zero pose = arm straight up; positive q2..q4 tilt forward):

    i   theta_i       d_i   a_i   alpha_i
    1   q1            d1    0     -90 deg
    2   q2 - 90 deg   0     a2    0
    3   q3            0     a3    0
    4   q4            0     a4    0

Frame 0 lies on the arm_joint_1 axis at the top of the chassis, x forward, z up; it sits
at `base_offset` in the robot's base_footprint frame. Frame 4's x axis points along the
gripper to the tool point (between the fingertips). q1..q4 are the URDF joint values.

The arm has no wrist roll, so its tool can be placed at any reachable (x, y, z) with any
gripper angle phi = q2 + q3 + q4 (measured from straight up; pi = pointing down). The
inverse kinematics therefore controls the task vector [x, y, z, phi].
"""

import math

import numpy as np

# Rotation from DH frame 4 (x along the gripper, z = pitch axis) to the URDF gripper_tcp
# frame (z along the gripper, y = pitch axis): columns are tcp axes in frame-4 coordinates.
DH4_TO_TCP = np.array([[0.0, 0.0, 1.0],
                       [1.0, 0.0, 0.0],
                       [0.0, 1.0, 0.0]])


def dh_matrix(theta, d, a, alpha):
    """Standard DH homogeneous transform Rot_z(theta) Trans_z(d) Trans_x(a) Rot_x(alpha)."""
    ct, st, ca, sa = math.cos(theta), math.sin(theta), math.cos(alpha), math.sin(alpha)
    return np.array([[ct, -st * ca, st * sa, a * ct],
                     [st, ct * ca, -ct * sa, a * st],
                     [0.0, sa, ca, d],
                     [0.0, 0.0, 0.0, 1.0]])


class ArmKinematics:

    def __init__(self, d1, a2, a3, a4, base_offset=(0.0, 0.0, 0.0), limits=None):
        self.d1, self.a2, self.a3, self.a4 = float(d1), float(a2), float(a3), float(a4)
        self.base = np.eye(4)
        self.base[:3, 3] = base_offset
        self.limits = limits or [(-math.pi, math.pi)] * 4

    @classmethod
    def from_geometry(cls, geometry):
        arm = geometry['arm']
        limits = [tuple(arm['joint_limits']['arm_joint_%d' % i]) for i in range(1, 5)]
        return cls(arm['d1'], arm['a2'], arm['a3'], arm['a4_tcp'], arm['base_offset_xyz'], limits)

    # ----- forward kinematics -------------------------------------------------------------
    def dh_table(self, q):
        """Rows (theta, d, a, alpha) for joint values q."""
        q1, q2, q3, q4 = q
        return [(q1, self.d1, 0.0, -math.pi / 2),
                (q2 - math.pi / 2, 0.0, self.a2, 0.0),
                (q3, 0.0, self.a3, 0.0),
                (q4, 0.0, self.a4, 0.0)]

    def frames(self, q):
        """[T_0^0, T_0^1, ..., T_0^4] in frame 0."""
        transforms = [np.eye(4)]
        for row in self.dh_table(q):
            transforms.append(transforms[-1] @ dh_matrix(*row))
        return transforms

    def forward(self, q):
        """T_0^4: tool frame in frame 0."""
        return self.frames(q)[-1]

    def tool_in_base(self, q):
        """Tool point position in the robot's base_footprint frame."""
        return (self.base @ self.forward(q))[:3, 3]

    @staticmethod
    def gripper_angle(q):
        return q[1] + q[2] + q[3]

    def task(self, q):
        """[x, y, z, phi] of the tool in frame 0."""
        return np.append(self.forward(q)[:3, 3], self.gripper_angle(q))

    def planar_forward(self, q):
        """The same tool point from plane geometry, for checking the DH model by hand."""
        q1, q2, q3, q4 = q
        reach = (self.a2 * math.sin(q2) + self.a3 * math.sin(q2 + q3)
                 + self.a4 * math.sin(q2 + q3 + q4))
        height = (self.d1 + self.a2 * math.cos(q2) + self.a3 * math.cos(q2 + q3)
                  + self.a4 * math.cos(q2 + q3 + q4))
        return np.array([reach * math.cos(q1), reach * math.sin(q1), height])

    # ----- Jacobians ----------------------------------------------------------------------
    def jacobian(self, q):
        """6x4 geometric Jacobian in frame 0: column i = [z_{i-1} x (o_4 - o_{i-1}); z_{i-1}]."""
        transforms = self.frames(q)
        tool = transforms[-1][:3, 3]
        columns = []
        for t in transforms[:-1]:
            z, origin = t[:3, 2], t[:3, 3]
            columns.append(np.concatenate([np.cross(z, tool - origin), z]))
        return np.array(columns).T

    def task_jacobian(self, q):
        """4x4 Jacobian of [x, y, z, phi]: linear rows of the geometric Jacobian plus
        d(phi)/dq = [0, 1, 1, 1] (phi is the rotation about the pitch axes z1 = z2 = z3)."""
        return np.vstack([self.jacobian(q)[:3], [0.0, 1.0, 1.0, 1.0]])

    # ----- inverse kinematics -------------------------------------------------------------
    def analytic_ik(self, x, y, z, phi, elbow_up=True, reach_back=False):
        """Closed-form IK in frame 0 (the geometric method of the Jetson guide).

        Base yaw from the horizontal point, then subtract the tool offset to get the wrist,
        then solve the two-link shoulder/elbow in the arm plane. reach_back=True gives the
        other base branch: the base turned half a turn and the arm leaning backwards.
        """
        q1 = math.atan2(y, x)
        reach = math.hypot(x, y)
        if reach_back:
            q1 = math.atan2(-y, -x)
            reach = -reach
        wrist_r = reach - self.a4 * math.sin(phi)
        wrist_z = z - self.d1 - self.a4 * math.cos(phi)
        cosine = (wrist_r ** 2 + wrist_z ** 2 - self.a2 ** 2 - self.a3 ** 2) / (2 * self.a2 * self.a3)
        if abs(cosine) > 1.0 + 1e-9:
            raise ValueError('target is out of reach')
        q3 = math.acos(max(-1.0, min(1.0, cosine))) * (1.0 if elbow_up else -1.0)
        q2 = math.atan2(wrist_r, wrist_z) - math.atan2(self.a3 * math.sin(q3), self.a2 + self.a3 * math.cos(q3))
        return np.array([q1, q2, q3, phi - q2 - q3])

    def within_limits(self, q, margin=0.0):
        return all(lo + margin <= v <= hi - margin for v, (lo, hi) in zip(q, self.limits))

    def resolved_rate(self, q0, task_velocity, dt, gain=0.0, task_reference=None, damping=1e-4):
        """Inverse kinematics by integrating qdot = J^-1 (xdot + K (x_ref - x)).

        task_velocity: (N, 4) desired [vx, vy, vz, phidot] in frame 0.
        task_reference: (N, 4) desired [x, y, z, phi]; needed when gain > 0 (closed loop).
        With gain = 0 this is the open-loop Euler integration used for comparison.
        A small damping term keeps the solve well behaved next to singular poses.
        Returns joint angles (N+1, 4) and joint velocities (N, 4).
        """
        q = np.array(q0, dtype=float)
        angles, rates = [q.copy()], []
        for k, xdot in enumerate(np.asarray(task_velocity, dtype=float)):
            command = xdot.copy()
            if gain and task_reference is not None:
                command += gain * (task_reference[k] - self.task(q))
            jac = self.task_jacobian(q)
            qdot = np.linalg.solve(jac.T @ jac + damping * np.eye(4), jac.T @ command)
            q = q + qdot * dt
            angles.append(q.copy())
            rates.append(qdot)
        return np.array(angles), np.array(rates)


# ----- tool paths ------------------------------------------------------------------------
def smooth_step(t, duration):
    """Cubic time scaling s(t) = 3 tau^2 - 2 tau^3 and its derivative (starts and stops at rest)."""
    tau = min(max(t / duration, 0.0), 1.0)
    return 3 * tau ** 2 - 2 * tau ** 3, (6 * tau - 6 * tau ** 2) / duration


def line_path(start, end, duration, dt):
    """Straight line start -> end: p = p0 + (p1 - p0) s(t), pdot = (p1 - p0) sdot(t)."""
    start, end = np.asarray(start, float), np.asarray(end, float)
    times = np.arange(0.0, duration, dt)
    positions, velocities = [], []
    for t in times:
        s, sdot = smooth_step(t, duration)
        positions.append(start + (end - start) * s)
        velocities.append((end - start) * sdot)
    return times, np.array(positions), np.array(velocities)


def semicircle_path(start, end, bulge, duration, dt):
    """Half circle from start to end, bowing out towards the unit vector `bulge`.

    Centre c = (start + end) / 2, radius R = |end - start| / 2, u = (start - c) / R:
    p(beta) = c + R (cos(beta) u + sin(beta) w) for beta: 0 -> pi, where w is `bulge`
    made perpendicular to u. pdot = R betadot (-sin(beta) u + cos(beta) w), betadot = pi sdot.
    """
    start, end = np.asarray(start, float), np.asarray(end, float)
    centre = (start + end) / 2
    radius = np.linalg.norm(end - start) / 2
    u = (start - centre) / radius
    w = np.asarray(bulge, float) - (np.asarray(bulge, float) @ u) * u
    w /= np.linalg.norm(w)
    times = np.arange(0.0, duration, dt)
    positions, velocities = [], []
    for t in times:
        s, sdot = smooth_step(t, duration)
        beta, betadot = math.pi * s, math.pi * sdot
        positions.append(centre + radius * (math.cos(beta) * u + math.sin(beta) * w))
        velocities.append(radius * betadot * (-math.sin(beta) * u + math.cos(beta) * w))
    return times, np.array(positions), np.array(velocities)
