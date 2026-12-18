"""The test cell (config/room_layout.yaml), in metres in the room frame.

Room frame: origin on the floor at the middle of the source box's front edge; x points from the
robot's start towards that box (the robot's forward at the start), y to the robot's left at the start,
z up. So the source box's top is x in [0, depth], the place box's front face is at x = -gap (the robot
faces heading 180 deg there), and the robot starts at heading 0.
"""
import yaml

INCH = 0.0254
CUBE = 0.033          # m, the cubes' size (1.3 in)


class Box:
    def __init__(self, data, scale, face_x, facing_deg):
        self.height = float(data['height']) * scale
        self.width = float(data['width']) * scale
        self.depth = float(data['depth']) * scale
        self.offset = float(data.get('offset', 0.0)) * scale
        self.face_x = face_x
        self.facing_deg = facing_deg          # the robot's heading when it faces this box
        self.inward = 1.0 if facing_deg == 0.0 else -1.0   # +x into the box from its front face

    def spot(self, item, scale):
        """Room (x, y) of a cube's centre given as {offset, inset} (inset to its front face)."""
        inset = float(item['inset']) * scale + CUBE / 2
        return self.face_x + self.inward * inset, self.offset + float(item['offset']) * scale

    def on_top(self, x, y, margin=0.02):
        """Is the room point (x, y) over this box's top (within `margin` m)?"""
        into = (x - self.face_x) * self.inward
        return -margin <= into <= self.depth + margin and abs(y - self.offset) <= self.width / 2 + margin


class RoomLayout:

    def __init__(self, data, sonar_ahead):
        unit = data.get('units', 'in')
        scale = {'in': INCH, 'cm': 0.01, 'm': 1.0}[unit]
        self.data = data
        self.source = Box(data['source_box'], scale, 0.0, 0.0)
        place = data['place_box']
        self.gap = float(place['gap']) * scale
        self.place = Box(place, scale, -self.gap, 180.0)
        self.cubes = {c: self.source.spot(item, scale) for c, item in data['source_box']['cubes'].items()}
        self.places = [self.place.spot(item, scale) for item in place['places']]
        start = data['start']
        self.start_distance = float(start['distance']) * scale           # sonar reading at the start
        self.start = [-(self.start_distance + sonar_ahead), float(start.get('offset', 0.0)) * scale, 0.0]
        tol = data.get('tolerance', {})
        self.tol_height = float(tol.get('height', 0.6)) * scale
        self.tol_distance = float(tol.get('distance', 2.0)) * scale
        self.tol_cube = float(tol.get('cube', 1.5)) * scale
        self.place_spacing = min((abs(a[1] - b[1]) for i, a in enumerate(self.places) for b in self.places[i + 1:]),
                                 default=0.06)

    @classmethod
    def from_file(cls, path, sonar_ahead):
        with open(path, encoding='utf-8') as handle:
            return cls(yaml.safe_load(handle), sonar_ahead)

    def move_place_box(self, face_x):
        """The place box measured elsewhere (its front face at room x `face_x`): it and its places move there."""
        shift = face_x - self.place.face_x
        self.place.face_x = face_x
        self.gap = -face_x
        self.places = [(x + shift, y) for x, y in self.places]
        return shift

    def place_inset(self, index):
        """A place's cube centre, in from the place box's front edge (m)."""
        return (self.place.face_x - self.places[index][0])

    def describe(self):
        cm = lambda v: '%.1f' % (v * 100)  # noqa: E731
        return ('layout: Amazon box %s cm high, cubes %s; white box %s cm high, %s cm away face to face, places at %s cm; '
                'start %s cm from the Amazon box, %+.1f cm sideways' % (
                    cm(self.source.height),
                    ', '.join('%s %s cm in at %+.1f' % (c, cm(x - CUBE / 2), y * 100) for c, (x, y) in self.cubes.items()),
                    cm(self.place.height), cm(self.gap), ', '.join('%+.1f' % (y * 100) for _, y in self.places),
                    cm(self.start_distance), self.start[1] * 100))
