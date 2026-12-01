"""Building blocks for the Gazebo world generator: SDF snippets for boxes, tape and packages.

Used by Scripts/make_warehouse_world.py.
"""

import os

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
PACKAGE = os.path.join(PROJECT, 'Package', 'warehouse_robot')
PACKAGE_RGB = {'red': (0.85, 0.08, 0.08), 'green': (0.08, 0.65, 0.18), 'blue': (0.10, 0.22, 0.85)}


def load(name):
    with open(os.path.join(PACKAGE, 'config', name)) as handle:
        return yaml.safe_load(handle)


def material(rgb, alpha=1.0, emissive=None):
    colour = ' '.join(f'{c:.3f}' for c in rgb)
    glow = f'<emissive>{emissive}</emissive>' if emissive else ''
    return f'<material><ambient>{colour} {alpha}</ambient><diffuse>{colour} {alpha}</diffuse>{glow}</material>'


def box_model(name, centre, size, rgb, collides=True, yaw=0.0, emissive=None):
    box = '<box><size>{:.4f} {:.4f} {:.4f}</size></box>'.format(*size)
    collision = f'<collision name="collision"><geometry>{box}</geometry></collision>' if collides else ''
    return (f'    <model name="{name}"><static>true</static>'
            f'<pose>{centre[0]:.4f} {centre[1]:.4f} {centre[2]:.4f} 0 0 {yaw:.5f}</pose><link name="link">{collision}'
            f'<visual name="visual"><geometry>{box}</geometry>{material(rgb, emissive=emissive)}</visual>'
            '</link></model>\n')


def span_box(name, x, y, z, rgb, collides=True):
    return box_model(name, ((x[0] + x[1]) / 2, (y[0] + y[1]) / 2, (z[0] + z[1]) / 2),
                     (x[1] - x[0], y[1] - y[0], z[1] - z[0]), rgb, collides)


def tape_square(name, centre, size, rgb, tape=0.025):
    """A square of floor tape (visual only)."""
    cx, cy = centre
    sx, sy = (size, size) if np.isscalar(size) else size
    parts = []
    for i, (x, y, w, h) in enumerate([(cx, cy + sy / 2, sx + tape, tape), (cx, cy - sy / 2, sx + tape, tape),
                                      (cx - sx / 2, cy, tape, sy), (cx + sx / 2, cy, tape, sy)]):
        parts.append(box_model(f'{name}_tape_{i}', (x, y, 0.0016), (w, h, 0.001), rgb, collides=False))
    return ''.join(parts)


def package_model(colour, position, size, mass):
    inertia = mass * size * size / 6
    box = f'<box><size>{size} {size} {size}</size></box>'
    return (f'    <model name="package_{colour}"><pose>{position[0]:.4f} {position[1]:.4f} {size / 2 + 0.001:.4f} 0 0 0</pose>'
            f'<link name="body"><inertial><mass>{mass}</mass><inertia><ixx>{inertia:.3e}</ixx><iyy>{inertia:.3e}</iyy>'
            f'<izz>{inertia:.3e}</izz><ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>'
            f'<collision name="collision"><geometry>{box}</geometry><surface><friction><ode><mu>0.8</mu><mu2>0.8</mu2>'
            f'</ode></friction></surface></collision><visual name="visual"><geometry>{box}</geometry>'
            f'{material(PACKAGE_RGB[colour])}</visual></link></model>\n')
