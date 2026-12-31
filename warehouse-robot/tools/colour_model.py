"""Colour detection calibrated on the real boxes.

Each colour is one or more samples ("modes") measured from the camera: for a cube, its lit top and
its shaded side are different colours, so each gets its own mode. A mode is the mean and spread
(covariance) of the sample's pixels in Lab. A pixel belongs to a colour if it is close to one of
its modes, measured in standard deviations (Mahalanobis distance); lightness L gets extra slack,
because lighting changes brightness much more than it changes hue.

Every possible Lab value is classified once into a lookup table, so classifying a frame is a single
table lookup per pixel. Blobs are then filtered like warehouse_robot's find_blobs (compact, not cut off by
the image edge).

Plain Python 3.6+, NumPy and OpenCV: it runs on the Jetson itself and in the ROS 2 container.
"""
import cv2
import numpy as np

COLOURS = ("red", "green", "blue")
Q = 4                                    # lookup table bins: 256 / 4 = 64 per Lab channel
REGULARISE = np.diag([16.0, 4.0, 4.0])   # minimum spread, so a very uniform sample is not razor-thin
L_SLACK = 3.0                            # lightness may vary 3x more (in std devs) than a and b
MIN_L = 25                               # near-black pixels carry no colour


def measure(lab_pixels):
    """A mode from a sample of Lab pixels (N x 3): robustly drops pixels of a different colour."""
    p = lab_pixels[lab_pixels[:, 0] >= MIN_L].astype(np.float64)
    if len(p) < 30:
        raise ValueError("too few lit pixels in the sample")
    med = np.median(p, axis=0)
    mad = np.median(np.abs(p - med), axis=0) * 1.4826 + 1.0   # robust standard deviation
    keep = np.all(np.abs(p[:, 1:] - med[1:]) <= 2.5 * mad[1:], axis=1)
    p = p[keep]
    if len(p) < 30:
        raise ValueError("the sample is not one colour")
    return {"mean": [float(v) for v in p.mean(axis=0)], "cov": np.cov(p.T).tolist(), "pixels": int(len(p))}


def distance2(mode, lab):
    """Squared distance of Lab values (N x 3) from a mode, in standard deviations (L given slack)."""
    scale = np.diag([1.0 / L_SLACK, 1.0, 1.0])
    inv = np.linalg.inv(scale @ (np.array(mode["cov"]) + REGULARISE) @ scale)
    d = (np.asarray(lab, np.float64) - np.array(mode["mean"])) @ scale
    return np.einsum("ij,jk,ik->i", d, inv, d)


class ColourModel:
    def __init__(self, modes, threshold=3.0):
        """modes: {colour: [mode, ...]} with modes from measure(). threshold in standard deviations."""
        self.modes = {c: list(m) for c, m in modes.items() if m}
        self.threshold = threshold
        self.names = [c for c in COLOURS if c in self.modes] + sorted(set(self.modes) - set(COLOURS))
        self.lut = self._build()

    def _build(self):
        centres = np.arange(256 // Q) * Q + Q / 2.0
        grid = np.stack(np.meshgrid(centres, centres, centres, indexing="ij"), -1).reshape(-1, 3)
        best = np.full(len(grid), self.threshold ** 2)
        label = np.zeros(len(grid), np.uint8)              # 0 = no colour
        for index, colour in enumerate(self.names, 1):
            for mode in self.modes[colour]:
                d2 = distance2(mode, grid)
                closer = d2 < best
                best[closer] = d2[closer]
                label[closer] = index
        label[grid[:, 0] < MIN_L] = 0
        return label

    def classify(self, bgr):
        """Label image: 0 = no colour, i = self.names[i - 1]."""
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB) // Q
        bins = 256 // Q
        index = (lab[..., 0].astype(np.int32) * bins + lab[..., 1]) * bins + lab[..., 2]
        return self.lut[index]

    def find_blobs(self, bgr, min_area=300, max_aspect=2.2, min_fill=0.45):
        """Compact coloured blobs: list of dicts with colour, centre (u, v), area and box."""
        labels = self.classify(bgr)
        height, width = labels.shape
        kernel = np.ones((3, 3), np.uint8)
        blobs = []
        for index, colour in enumerate(self.names, 1):
            mask = cv2.morphologyEx((labels == index).astype(np.uint8) * 255, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)   # join a cube's faces
            count, _, stats, centres = cv2.connectedComponentsWithStats(mask)
            for i in range(1, count):
                x, y, w, h, area = (int(v) for v in stats[i])
                if area < min_area:
                    continue
                if x <= 0 or y <= 0 or x + w >= width or y + h >= height:
                    continue  # cut off by the image edge: its centre would be wrong
                if max(w, h) / float(max(1, min(w, h))) > max_aspect or area / float(w * h) < min_fill:
                    continue  # long and thin, or a scattered patch: not a box
                blobs.append({"colour": colour, "u": float(centres[i][0]), "v": float(centres[i][1]),
                              "area": area, "box": (x, y, w, h)})
        return blobs

    def coverage(self, bgr):
        """Share of the frame labelled as each colour (a calibration that matches too much is too loose)."""
        labels = self.classify(bgr)
        return {c: float(np.mean(labels == i)) for i, c in enumerate(self.names, 1)}


# ---- automatic calibration: find the three boxes with no stored samples ----------------------------
# Pixels are grouped by hue (angle in the Lab a-b plane) after removing the scene's overall colour cast
# (the median a and b of the frame), so this works under any roughly white room light. The reference
# hues are how this wrist camera sees the boxes; each colour accepts +-HUE_TOLERANCE around its own.
HUES = {"red": 10.0, "green": 165.0, "blue": 245.0}
HUE_TOLERANCE = 50.0
MIN_CHROMA = 12.0          # how far from grey a pixel must be to count as coloured
CAST_LIMIT = 15.0          # a very colourful background must not be mistaken for the light's cast
GUIDE = (0.15, 0.20, 0.85, 0.95)   # the boxes are searched for here: x0, y0, x1, y1 as fractions
MAX_SIZE_RATIO = 5.0       # the three picks must be roughly the same size, like three equal boxes


def guide_box(width, height):
    x0, y0, x1, y1 = GUIDE
    return int(x0 * width), int(y0 * height), int(x1 * width), int(y1 * height)


def find_boxes(bgr, min_area=300):
    """One red, one green and one blue box inside the guide region, found by hue alone.

    Returns (found, problems): found maps colour -> {"mask", "box", "area"} for the largest compact
    blob of that hue whose centre is in the guide region; problems lists what went wrong, in words.
    """
    height, width = bgr.shape[:2]
    gx0, gy0, gx1, gy1 = guide_box(width, height)
    lab = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32), (5, 5), 0)
    lit = lab[..., 0] >= MIN_L
    if np.count_nonzero(lit) < 0.05 * width * height:
        return {}, ["the view is too dark"]
    a, b = lab[..., 1] - 128.0, lab[..., 2] - 128.0
    a -= float(np.clip(np.median(a[lit]), -CAST_LIMIT, CAST_LIMIT))
    b -= float(np.clip(np.median(b[lit]), -CAST_LIMIT, CAST_LIMIT))
    coloured = lit & (np.hypot(a, b) >= MIN_CHROMA)
    hue = np.degrees(np.arctan2(b, a)) % 360.0
    kernel = np.ones((5, 5), np.uint8)

    found, problems = {}, []
    for colour in COLOURS:
        off = np.abs((hue - HUES[colour] + 180.0) % 360.0 - 180.0)
        mask = (coloured & (off <= HUE_TOLERANCE)).astype(np.uint8) * 255
        mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel), cv2.MORPH_CLOSE, kernel)
        count, labels, stats, centres = cv2.connectedComponentsWithStats(mask)
        best = None
        for i in range(1, count):
            x, y, w, h, area = (int(v) for v in stats[i])
            u, v = centres[i]
            if area < min_area or area > 0.08 * width * height:
                continue  # too small to sample, or far bigger than a box
            if not (gx0 <= u <= gx1 and gy0 <= v <= gy1):
                continue
            if x <= 0 or y <= 0 or x + w >= width or y + h >= height:
                continue
            if max(w, h) / float(max(1, min(w, h))) > 2.2 or area / float(w * h) < 0.45:
                continue
            if best is None or area > best[0]:
                best = (area, i, (x, y, w, h))
        if best is None:
            problems.append("no %s box in the grey frame" % colour)
        else:
            found[colour] = {"mask": labels == best[1], "box": best[2], "area": best[0]}

    if len(found) >= 2:
        areas = [f["area"] for f in found.values()]
        if max(areas) > MAX_SIZE_RATIO * min(areas):
            sizes = ", ".join("%s %d px" % (c, f["area"]) for c, f in found.items())
            problems.append("the picks differ too much in size (%s): something else colourful in view?" % sizes)
    return found, problems


def box_modes(bgr, mask):
    """Samples (modes) for one box: its main face, plus a second face if a big part looks different."""
    mask = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0   # skip the edge pixels
    pixels = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[mask]
    modes = [measure(pixels)]
    rest = pixels[distance2(modes[0], pixels) > 3.0 ** 2]   # not covered by the first sample
    if len(rest) >= max(150, 0.25 * len(pixels)):
        try:
            modes.append(measure(rest))
        except ValueError:
            pass
    return modes

