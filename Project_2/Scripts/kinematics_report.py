#!/usr/bin/env python3
"""Symbolic kinematics of the arm for the report (SymPy, like HW1/2).

Prints and saves (Figures/kinematics_output.txt and .tex):
  * the DH table, symbolic and with the measured dimensions;
  * each A_i and the final transformation T_0^4, checked at the home pose;
  * the 6x4 geometric Jacobian and the 4x4 task Jacobian used for inverse kinematics,
    with its determinant (singular poses);
  * a check that the symbolic results equal the numeric module the robot runs.

Usage: python3 -I Scripts/kinematics_report.py
"""

import io
import math
import os
import sys

import numpy as np
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PROJECT, 'Package', 'warehouse_robot'))
from warehouse_robot.arm_kinematics import ArmKinematics  # noqa: E402
from warehouse_robot.geometry import load_geometry  # noqa: E402

q1, q2, q3, q4 = sp.symbols('theta1 theta2 theta3 theta4', real=True)
d1, a2, a3, a4 = sp.symbols('d1 a2 a3 a4', positive=True)
JOINTS = [q1, q2, q3, q4]
DH = [(q1, d1, 0, -sp.pi / 2),
      (q2 - sp.pi / 2, 0, a2, 0),
      (q3, 0, a3, 0),
      (q4, 0, a4, 0)]


def dh_matrix(theta, d, a, alpha):
    return sp.Matrix([
        [sp.cos(theta), -sp.sin(theta) * sp.cos(alpha), sp.sin(theta) * sp.sin(alpha), a * sp.cos(theta)],
        [sp.sin(theta), sp.cos(theta) * sp.cos(alpha), -sp.cos(theta) * sp.sin(alpha), a * sp.sin(theta)],
        [0, sp.sin(alpha), sp.cos(alpha), d],
        [0, 0, 0, 1]])


def tidy(expr):
    return sp.simplify(sp.trigsimp(expr))


class Report:
    def __init__(self):
        self.text, self.tex = io.StringIO(), io.StringIO()

    def heading(self, title):
        line = '=' * len(title)
        print(f'\n{title}\n{line}', file=self.text)
        print(f'\\subsection*{{{title}}}', file=self.tex)

    def say(self, message):
        print(message, file=self.text)
        print(message.replace('_', r'\_') + '\n', file=self.tex)

    def matrix(self, name, value, latex_name=None):
        print(f'\n{name} =', file=self.text)
        print(sp.pretty(value, wrap_line=False, num_columns=250), file=self.text)
        print(f'\\[ {latex_name or name} = {sp.latex(value)} \\]', file=self.tex)


def main():
    geometry = load_geometry()
    arm = geometry['arm']
    values = {d1: arm['d1'], a2: arm['a2'], a3: arm['a3'], a4: arm['a4_tcp']}
    report = Report()

    report.heading('DH parameters')
    report.say('Standard DH. Zero pose = arm straight up; positive theta2..theta4 tilt the arm forward.')
    report.say('Frame 0 is on the base-rotation axis at the top of the chassis, '
               f'{arm["base_offset_xyz"][0] * 1000:.1f} mm ahead of and {arm["base_offset_xyz"][2] * 1000:.1f} mm '
               'above the floor point under the chassis centre.')
    header = f'{"i":>2} | {"theta_i":>16} | {"d_i (m)":>9} | {"a_i (m)":>9} | {"alpha_i":>8}'
    rows = [header, '-' * len(header)]
    for i, (theta, d, a, alpha) in enumerate(DH, start=1):
        rows.append(f'{i:>2} | {str(theta):>16} | {str(sp.N(sp.sympify(d).subs(values), 5)):>9} | '
                    f'{str(sp.N(sp.sympify(a).subs(values), 5)):>9} | {str(sp.deg(alpha)) + " deg":>8}')
    print('\n'.join(rows), file=report.text)
    print('\\begin{tabular}{c|c|c|c|c} $i$ & $\\theta_i$ & $d_i$ (m) & $a_i$ (m) & $\\alpha_i$ \\\\ \\hline', file=report.tex)
    for i, (theta, d, a, alpha) in enumerate(DH, start=1):
        print(f'{i} & ${sp.latex(theta)}$ & {sp.N(sp.sympify(d).subs(values), 5)} & '
              f'{sp.N(sp.sympify(a).subs(values), 5)} & ${sp.latex(sp.deg(alpha))}^\\circ$ \\\\', file=report.tex)
    print('\\end{tabular}\n', file=report.tex)
    report.say('d1 = {:.5f}, a2 = {:.5f}, a3 = {:.5f}, a4 = {:.5f} m (a4 reaches the grasp point, '
               '15 mm behind the fingertips).'.format(*[values[s] for s in (d1, a2, a3, a4)]))

    report.heading('Link transformations')
    transforms = [dh_matrix(*row) for row in DH]
    for i, a_matrix in enumerate(transforms, start=1):
        report.matrix(f'A{i}', sp.simplify(a_matrix), f'A_{i}')

    report.heading('Final transformation T_0^4')
    t04 = sp.eye(4)
    for a_matrix in transforms:
        t04 = t04 * a_matrix
    t04 = sp.Matrix(4, 4, lambda r, c: sp.trigsimp(sp.simplify(t04[r, c])))
    report.matrix('T04', t04, 'T_0^4')
    home = t04.subs({q1: 0, q2: 0, q3: 0, q4: 0}).subs(values)
    report.matrix('T04 at the home pose (all zero, arm straight up)', sp.N(home, 5), 'T_0^4(0)')
    report.say('Check: the tool is straight above frame 0 at d1 + a2 + a3 + a4 = '
               f'{sum(values.values()):.5f} m, with x4 pointing up along the gripper.')

    report.heading('Geometric Jacobian (6x4, frame 0)')
    report.say('Column i = [z_(i-1) x (o_4 - o_(i-1)) ; z_(i-1)] for revolute joints.')
    frames = [sp.eye(4)]
    for a_matrix in transforms:
        frames.append(sp.Matrix(4, 4, lambda r, c: sp.simplify((frames[-1] * a_matrix)[r, c])))
    tool = frames[-1][:3, 3]
    columns = []
    for t in frames[:-1]:
        z, origin = t[:3, 2], t[:3, 3]
        columns.append(sp.Matrix.vstack(z.cross(tool - origin), z))
    jacobian = sp.Matrix(sp.BlockMatrix([columns]).as_explicit())
    jacobian = sp.Matrix(6, 4, lambda r, c: sp.trigsimp(sp.simplify(jacobian[r, c])))
    report.matrix('J', jacobian)

    report.heading('Task Jacobian for inverse kinematics (4x4)')
    report.say('The arm has no wrist roll, so the IK controls x = [x, y, z, phi], with gripper angle '
               'phi = theta2 + theta3 + theta4 (rotation about the parallel axes z1 = z2 = z3). Its rows '
               'are the three linear rows of J plus dphi/dtheta = [0, 1, 1, 1].')
    task = sp.Matrix.vstack(jacobian[:3, :], sp.Matrix([[0, 1, 1, 1]]))
    report.matrix('J_task', task, 'J_{task}')
    determinant = sp.factor(sp.trigsimp(sp.simplify(task.det())))
    report.matrix('det(J_task)', determinant, r'\det J_{task}')
    report.say('Singular poses: det = 0 when sin(theta3) = 0 (elbow straight or folded) or when the '
               'tool point lies on the base-rotation axis (zero horizontal reach).')
    report.say('Inverse kinematics: qdot = J_task^-1 xdot, integrated q(k+1) = q(k) + qdot dt '
               '(Scripts/ik_validation.py).')

    report.heading('Check against the numeric code the robot runs')
    kinematics = ArmKinematics.from_geometry(geometry)
    t_func = sp.lambdify(JOINTS, t04.subs(values), 'numpy')
    j_func = sp.lambdify(JOINTS, jacobian.subs(values), 'numpy')
    rng = np.random.default_rng(7)
    worst_t = worst_j = 0.0
    for _ in range(100):
        q = rng.uniform(-math.pi / 2, math.pi / 2, 4)
        worst_t = max(worst_t, np.abs(np.array(t_func(*q), float) - kinematics.forward(q)).max())
        worst_j = max(worst_j, np.abs(np.array(j_func(*q), float) - kinematics.jacobian(q)).max())
    report.say(f'100 random poses: max |T04 difference| = {worst_t:.1e}, max |J difference| = {worst_j:.1e}.')

    out_dir = os.path.join(PROJECT, 'Figures')
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'kinematics_output.txt'), 'w') as handle:
        handle.write(report.text.getvalue())
    with open(os.path.join(out_dir, 'kinematics_output.tex'), 'w') as handle:
        handle.write(report.tex.getvalue())
    print(report.text.getvalue())


if __name__ == '__main__':
    main()
