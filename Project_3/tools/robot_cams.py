#!/usr/bin/env python3
"""Robot camera viewer, runs on the Jetson.

Opens the STEEReoCAM stereo camera and the arm's USB camera (found by name: their /dev/videoN
numbers can swap between boots) and shows them, both eyes of the stereo pair on top and the wrist
camera below, with:
  * colour detection boxes on the wrist feed (colour_model.py, calibrated on the real boxes);
  * a status panel: frame rates, the Jetson's temperatures and input power;
  * colour calibration. In a new room: put the red, green and blue boxes inside the grey frame on the
    wrist view and press Shift+A; the boxes are found by hue, sampled, checked and saved, replacing
    the old samples (the previous file is kept as colour_modes.yaml.bak). Press a to add another
    view (a different distance or angle) to the current samples. By hand, one colour at a time: hold
    a box so one face fills the small square in the middle and press r, g or b (Shift = start that
    colour over). Over HTTP: /calibrate?colour=auto|red|green|blue[&replace=1]. Samples are saved to
    ~/masterpi/config/colour_modes.yaml, which the robot's detector loads too.

Two ways to watch:
  * a window on the Jetson's own monitor (default when a desktop is running; q or Esc closes it);
  * a web page served on the Jetson only, http://127.0.0.1:8091 (from another computer, through
    an SSH tunnel: ssh -N -L 8091:127.0.0.1:8091 <jetson>). Frames are JPEG-encoded only while
    the page is open, so nobody watching costs nothing.
    /snapshot.jpg is the composite view, /wrist.jpg and /stereo.jpg are full-resolution frames.

Only one program can own a camera: stop this viewer before running anything else that opens them.
Written for the Jetson's Python 3.6.
"""
import argparse
import glob
import os
import shutil
import subprocess
import textwrap
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn

import cv2
import numpy as np
import yaml

from colour_model import COLOURS, ColourModel, box_modes, find_boxes, guide_box, measure

TITLE = "Robot cameras"
STEREO_H, WRIST_W, WRIST_H, WIDTH = 520, 640, 480, 1280
BOX_COLOURS = {"red": (0, 0, 255), "green": (0, 200, 0), "blue": (255, 90, 0)}
FONT = cv2.FONT_HERSHEY_SIMPLEX
TARGET = 40   # calibration square in the middle of the wrist view, pixels
KEYS = {ord("r"): ("red", False), ord("g"): ("green", False), ord("b"): ("blue", False),
        ord("R"): ("red", True), ord("G"): ("green", True), ord("B"): ("blue", True)}
AUTO_KEYS = {ord("a"): False, ord("A"): True}   # automatic: add a view / start over (new room)
PICK_SHOW = 6.0   # s the automatic calibration's picks stay outlined on the wrist view


def read_int(path):
    try:
        with open(path) as f:
            return int(f.read())
    except (OSError, ValueError, TypeError):
        return None


INA = (glob.glob("/sys/bus/i2c/drivers/ina3221x/*/iio:device0") or [None])[0]
THERMAL = {}
for zone in glob.glob("/sys/class/thermal/thermal_zone*"):
    try:
        with open(zone + "/type") as f:
            THERMAL[f.read().strip()] = zone + "/temp"
    except OSError:
        pass


class Cam:
    """Owns one camera; a thread keeps the newest frame and reopens the device if it stalls."""

    def __init__(self, device, grey, rate):
        self.device = device
        self.grey = grey
        self.period = 1.0 / rate  # frames are copied out at most this often; the rest are only grabbed
        self.frame = None
        self.seq = 0
        self.fps = 0.0
        self.error = "starting"
        self.lock = threading.Lock()

    def _open(self):
        cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
        if self.grey:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"GREY"))
            cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
        return cap

    def run(self):
        while True:
            cap = self._open()
            if not cap.isOpened():
                self.error = "cannot open /dev/video%d" % self.device
                time.sleep(2)
                continue
            failures, count, t0, last = 0, 0, time.time(), 0.0
            while failures < 30:
                if not cap.grab():
                    failures += 1
                    time.sleep(0.05)
                    continue
                failures, count = 0, count + 1
                now = time.time()
                if now - t0 >= 1.0:
                    self.fps, count, t0 = count / (now - t0), 0, now
                if now - last < self.period:
                    continue
                ok, frame = cap.retrieve()
                if ok:
                    last = now
                    with self.lock:
                        self.frame, self.seq, self.error = frame, self.seq + 1, None
            cap.release()
            self.fps, self.error = 0.0, "/dev/video%d stopped delivering frames; reopening" % self.device
            time.sleep(1)

    def latest(self):
        with self.lock:
            return self.frame


def work_area():
    """Usable desktop area (x, y, width, height) without the panels; the whole 1080p screen if unknown."""
    try:
        out = subprocess.check_output(["xprop", "-root", "_NET_WORKAREA"], universal_newlines=True, timeout=2)
        x, y, w, h = (int(v) for v in out.split("=")[1].split(",")[:4])
        return x, y, w, h
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return 0, 0, 1920, 1080


def label(img, text, org, colour=(255, 255, 255), scale=0.6):
    cv2.putText(img, text, org, FONT, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, colour, 1, cv2.LINE_AA)


class Colours:
    """Colour samples measured on the real boxes, saved to YAML; the detector is rebuilt on every change.

    calibrate() measures the colour inside the target square. Each press adds a sample to that colour
    (up to MAX_SAMPLES, e.g. a box's lit top and its shaded side); replace=True starts the colour over.
    """
    MAX_SAMPLES = 4
    MAX_OUTSIDE = 5.0   # percent: a sample matching more of the scene than this is not one box's colour

    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()
        self.message = ""
        self.picks, self.picks_time = [], 0.0   # (colour, box) found by the last automatic calibration
        self.modes = {}
        if os.path.exists(path):
            with open(path) as f:
                data = yaml.safe_load(f) or {}
            self.modes = {c: list(m) for c, m in (data.get("modes") or {}).items() if m}
        self.model = ColourModel(self.modes) if self.modes else None

    def find_blobs(self, frame, min_area):
        model = self.model
        return model.find_blobs(frame, min_area=min_area) if model is not None else []

    def status(self):
        with self.lock:
            return ", ".join("%s %d" % (c, len(self.modes.get(c, []))) for c in COLOURS)

    def calibrate(self, frame, colour, replace=False):
        if frame is None:
            return "no wrist frame to measure"
        h, w = frame.shape[:2]
        y0, x0 = h // 2 - TARGET // 2, w // 2 - TARGET // 2
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        try:
            mode = measure(lab[y0:y0 + TARGET, x0:x0 + TARGET].reshape(-1, 3))
        except ValueError as e:
            self.message = "%s not saved: %s" % (colour, e)
            return self.message
        mode["when"] = time.strftime("%Y-%m-%d %H:%M")
        with self.lock:
            modes = dict(self.modes)
            kept = [] if replace else list(modes.get(colour, []))[-(self.MAX_SAMPLES - 1):]
            modes[colour] = kept + [mode]
            model = ColourModel(modes)
            # Strictness check: how much of everything outside the square now counts as this colour.
            matches = model.classify(frame) == model.names.index(colour) + 1
            matches[y0:y0 + TARGET, x0:x0 + TARGET] = False
            outside = 100.0 * np.count_nonzero(matches) / (h * w - TARGET * TARGET)
            if outside > self.MAX_OUTSIDE:
                self.message = "%s NOT saved: it would match %.0f%% of the view" % (colour, outside)
                print(self.message, flush=True)
                return self.message
            self.modes, self.model = modes, model
            self._save()
            self.message = "%s sample %d saved; %.1f%% of the rest matches" % (
                colour, len(modes[colour]), outside)
        print(self.message, flush=True)
        return self.message

    def auto_calibrate(self, frame, replace=False, min_area=300):
        """Find the three boxes in the guide frame, sample them, check the result and save it."""
        if frame is None:
            return "no wrist frame to measure"
        h, w = frame.shape[:2]
        found, problems = find_boxes(frame, min_area)
        self.picks = [(c, f["box"]) for c, f in found.items()]
        self.picks_time = time.time()
        if problems:
            self.message = "auto NOT saved: " + "; ".join(problems)
            print(self.message, flush=True)
            return self.message
        new = {}
        try:
            for colour, f in found.items():
                new[colour] = box_modes(frame, f["mask"])
        except ValueError as e:
            self.message = "auto NOT saved: %s box: %s" % (colour, e)
            print(self.message, flush=True)
            return self.message
        stamp = time.strftime("%Y-%m-%d %H:%M")
        with self.lock:
            modes = dict(self.modes)
            for colour, fresh in new.items():
                for mode in fresh:
                    mode["when"], mode["how"] = stamp, "auto"
                kept = [] if replace else list(modes.get(colour, []))
                modes[colour] = (kept + fresh)[-self.MAX_SAMPLES:]
            model = ColourModel(modes)
            labels, blobs = model.classify(frame), model.find_blobs(frame, min_area)
            failed, report = [], []
            for colour, f in found.items():
                index = model.names.index(colour) + 1
                near = cv2.dilate(f["mask"].astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
                outside = 100.0 * np.count_nonzero((labels == index) & ~near) / float(h * w)
                x, y, bw, bh = f["box"]
                seen = any(b["colour"] == colour and x <= b["u"] <= x + bw and y <= b["v"] <= y + bh
                           for b in blobs)
                if outside > self.MAX_OUTSIDE:
                    failed.append("%s would match %.0f%% of the view" % (colour, outside))
                elif not seen:
                    failed.append("%s box not detected with its own sample" % colour)
                report.append("%s %d" % (colour, len(new[colour])))
            if failed:
                self.message = "auto NOT saved: " + "; ".join(failed)
                print(self.message, flush=True)
                return self.message
            if replace and os.path.exists(self.path):
                shutil.copyfile(self.path, self.path + ".bak")
            self.modes, self.model = modes, model
            self._save()
            extra = [b["colour"] for b in blobs
                     if not any(b["colour"] == c and bx <= b["u"] <= bx + bw_ and by <= b["v"] <= by + bh_
                                for c, (bx, by, bw_, bh_) in self.picks)]
            self.message = "auto: %s samples %s" % ("saved new" if replace else "added",
                                                   ", ".join(report))
            if replace:
                self.message += " (old ones replaced)"
            if extra:
                self.message += ". WARNING: also matches other things: " + ", ".join(sorted(set(extra)))
        print(self.message, flush=True)
        return self.message

    def _save(self):
        directory = os.path.dirname(self.path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            f.write("# Wrist camera colour samples measured on the real boxes (robot_cams.py, keys A/a, r/g/b).\n"
                    "# Each: mean and covariance in OpenCV 8-bit Lab (L 0..255; a and b offset by 128).\n")
            yaml.safe_dump({"modes": self.modes}, f, default_flow_style=None)
        os.replace(tmp, self.path)


def compose(stereo, wrist, detect, colours, min_area):
    canvas = np.zeros((STEREO_H + WRIST_H, WIDTH, 3), np.uint8)

    frame = stereo.latest()
    if frame is not None:
        small = cv2.resize(frame[::2, ::2], (WIDTH, STEREO_H), interpolation=cv2.INTER_LINEAR)
        canvas[:STEREO_H] = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR) if small.ndim == 2 else small
        label(canvas, "stereo left", (10, 25))
        label(canvas, "stereo right", (WIDTH // 2 + 10, 25))
    if stereo.error:
        label(canvas, "stereo: " + stereo.error, (10, STEREO_H // 2), (80, 80, 255))

    blobs, focus = [], None
    frame = wrist.latest()
    if frame is not None:
        view = frame if frame.shape[:2] == (WRIST_H, WRIST_W) else cv2.resize(frame, (WRIST_W, WRIST_H))
        view = view.copy()
        focus = cv2.Laplacian(cv2.cvtColor(view, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
        if detect:
            blobs = colours.find_blobs(view, min_area)
            for b in blobs:
                x, y, w, h = b["box"]
                colour = BOX_COLOURS.get(b["colour"], (255, 255, 255))
                cv2.rectangle(view, (x, y), (x + w, y + h), colour, 2)
                label(view, b["colour"], (x, max(15, y - 6)), colour, 0.5)
        gx0, gy0, gx1, gy1 = guide_box(WRIST_W, WRIST_H)
        cv2.rectangle(view, (gx0, gy0), (gx1, gy1), (150, 150, 150), 1)
        if time.time() - colours.picks_time < PICK_SHOW:
            for colour, (x, y, w, h) in colours.picks:
                cv2.rectangle(view, (x - 4, y - 4), (x + w + 4, y + h + 4), (255, 255, 255), 3)
                label(view, "picked " + colour, (x, min(WRIST_H - 6, y + h + 20)), (255, 255, 255), 0.5)
        cy, cx = WRIST_H // 2 - TARGET // 2, WRIST_W // 2 - TARGET // 2
        cv2.rectangle(view, (cx, cy), (cx + TARGET, cy + TARGET), (255, 255, 255), 1)
        canvas[STEREO_H:, :WRIST_W] = view
        label(canvas, "wrist camera", (10, STEREO_H + 25))
    if wrist.error:
        label(canvas, "wrist: " + wrist.error, (10, STEREO_H + WRIST_H // 2), (80, 80, 255))

    lines = [time.strftime("%Y-%m-%d %H:%M:%S"),
             "stereo  %4.1f fps   (both eyes, 3200x1300 grey)" % stereo.fps,
             "wrist   %4.1f fps   (640x480 colour)" % wrist.fps]
    if focus is not None:
        lines.append("wrist focus score %.0f   (higher = sharper)" % focus)
    if not detect:
        lines.append("colour detection off")
    else:
        lines.append("detected: %s" % (", ".join(b["colour"] for b in blobs) or "nothing"))
        lines.append("colour samples: " + colours.status())
    temps = ["%s %d C" % (name.split("-")[0], read_int(path) // 1000)
             for name, path in sorted(THERMAL.items())
             if name in ("CPU-therm", "GPU-therm") and read_int(path) is not None]
    lines.append("   ".join(temps))
    power, volts = read_int("%s/in_power0_input" % INA), read_int("%s/in_voltage0_input" % INA)
    if power is not None and volts is not None:
        lines.append("Jetson input  %.1f W  at %.2f V" % (power / 1000.0, volts / 1000.0))
    lines.append("new room: 3 boxes in the grey frame, Shift+A")
    lines.append("a = add a view; one colour: square + r/g/b")
    if colours.message:
        lines += textwrap.wrap(colours.message, 56)[:3]
    lines.append("q or Esc closes this window")
    for i, text in enumerate(lines):
        label(canvas, text, (WRIST_W + 20, STEREO_H + 36 + 30 * i))
    return canvas


class Hub:
    """Latest composite frame; JPEG-encoded on demand, once per frame however many viewers."""

    def __init__(self, quality):
        self.quality = quality
        self.cond = threading.Condition()
        self.canvas, self.seq = None, 0
        self.jpeg, self.jpeg_seq = None, -1

    def publish(self, canvas):
        with self.cond:
            self.canvas, self.seq = canvas, self.seq + 1
            self.cond.notify_all()

    def next_jpeg(self, last_seq, timeout=5.0):
        with self.cond:
            self.cond.wait_for(lambda: self.seq != last_seq, timeout)
            seq, canvas = self.seq, self.canvas
            if seq == self.jpeg_seq or canvas is None:
                return seq, self.jpeg
        data = encode(canvas, self.quality)
        with self.cond:
            if seq > self.jpeg_seq:
                self.jpeg, self.jpeg_seq = data, seq
        return seq, data


def encode(img, quality):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else None


PAGE = b"""<!doctype html>
<html><head><meta charset="utf-8"><title>Robot cameras</title>
<style>html,body{margin:0;height:100%;background:#111}
body{display:flex;align-items:center;justify-content:center}
img{max-width:100vw;max-height:100vh}</style></head>
<body><img src="/stream" alt="Robot cameras, live"></body></html>"""


def make_handler(hub, stereo, wrist, colours):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code, ctype, body):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _jpeg(self, data):
            if data is None:
                self._send(503, "text/plain", b"no frame yet")
            else:
                self._send(200, "image/jpeg", data)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                self._send(200, "text/html; charset=utf-8", PAGE)
            elif path == "/snapshot.jpg":
                self._jpeg(hub.next_jpeg(-1, 0)[1])
            elif path == "/calibrate":
                query = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
                colour = (query.get("colour") or [""])[0]
                replace = (query.get("replace") or ["0"])[0] == "1"
                if colour == "auto":
                    self._send(200, "text/plain", colours.auto_calibrate(wrist.latest(), replace).encode())
                elif colour not in COLOURS:
                    self._send(400, "text/plain", b"use /calibrate?colour=auto|red|green|blue[&replace=1]")
                else:
                    self._send(200, "text/plain", colours.calibrate(wrist.latest(), colour, replace).encode())
            elif path in ("/wrist.jpg", "/stereo.jpg"):
                frame = (wrist if path == "/wrist.jpg" else stereo).latest()
                self._jpeg(None if frame is None else encode(frame, 90))
            elif path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                seq = -1
                try:
                    while True:
                        seq, data = hub.next_jpeg(seq)
                        if data is None:
                            continue
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n"
                                         b"Content-Length: %d\r\n\r\n" % len(data))
                        self.wfile.write(data)
                        self.wfile.write(b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self._send(404, "text/plain", b"not found")

    return Handler


def find_video(kind):
    """/dev/videoN number of the stereo camera (kind "stereo": the OV2311 CSI sensor) or of the wrist
    USB camera (kind "wrist": "icspring camera"; failing that, any camera that is neither the stereo one
    nor the EMEET room webcam). Looked up by name because the numbers change between boots."""
    names = {}
    for path in glob.glob("/sys/class/video4linux/video*"):
        try:
            with open(os.path.join(path, "name")) as f:
                names[int(path.rsplit("video", 1)[1])] = f.read()
        except (OSError, ValueError):
            continue
    if kind == "stereo":
        wanted = [n for n, name in sorted(names.items()) if "ov2311" in name]
    else:
        wanted = ([n for n, name in sorted(names.items()) if "icspring" in name] or
                  [n for n, name in sorted(names.items()) if "ov2311" not in name and "EMEET" not in name])
    return wanted[0] if wanted else (0 if kind == "stereo" else 1)


class Server(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stereo", type=int, help="stereo camera, /dev/videoN (default: found by name)")
    p.add_argument("--wrist", type=int, help="wrist USB camera, /dev/videoN (default: found by name)")
    p.add_argument("--fps", type=float, default=15.0, help="display and stream rate")
    p.add_argument("--quality", type=int, default=75, help="stream JPEG quality 1-100")
    p.add_argument("--bind", default="127.0.0.1", help="web page address (127.0.0.1 = Jetson only)")
    p.add_argument("--port", type=int, default=8091)
    p.add_argument("--no-window", action="store_true", help="web page only, no window on the monitor")
    p.add_argument("--window-width", type=int, default=1088,
                   help="window width in pixels; it sits in the top-right corner, leaving the left "
                        "of the screen (about 820 px) free for a terminal")
    p.add_argument("--no-detect", action="store_true", help="skip the colour detector")
    p.add_argument("--colours", default=os.path.expanduser("~/masterpi/config/colour_modes.yaml"),
                   help="measured colour samples (written by the r/g/b calibration)")
    p.add_argument("--min-area", type=int, default=300,
                   help="smallest blob in pixels (a cube's top face 30 cm away is about 600-1000)")
    a = p.parse_args()

    stereo_dev = find_video("stereo") if a.stereo is None else a.stereo
    wrist_dev = find_video("wrist") if a.wrist is None else a.wrist
    print("stereo camera /dev/video%d, wrist camera /dev/video%d" % (stereo_dev, wrist_dev), flush=True)
    stereo, wrist = Cam(stereo_dev, True, a.fps), Cam(wrist_dev, False, a.fps)
    for cam in (stereo, wrist):
        threading.Thread(target=cam.run, daemon=True).start()

    hub = Hub(a.quality)
    colours = Colours(a.colours)
    server = Server((a.bind, a.port), make_handler(hub, stereo, wrist, colours))
    threading.Thread(target=server.serve_forever, daemon=True).start()

    window = not a.no_window and bool(os.environ.get("DISPLAY"))
    if window:
        cv2.namedWindow(TITLE, cv2.WINDOW_AUTOSIZE)
        area_x, area_y, area_w, area_h = work_area()
        frame_w, frame_h = 6, 32                      # window border and title bar
        win_w = min(a.window_width, area_w - frame_w)
        win_h = win_w * (STEREO_H + WRIST_H) // WIDTH
        if win_h > area_h - frame_h:                  # too tall for the space between the panels
            win_h = area_h - frame_h
            win_w = win_h * WIDTH // (STEREO_H + WRIST_H)
        win_x, win_y = area_x + area_w - win_w - frame_w, area_y
    print("web page: http://%s:%d   window on monitor: %s" % (a.bind, a.port, "yes" if window else "no"),
          flush=True)

    period = 1.0 / a.fps
    shown = False  # the window reports "not visible" until the desktop has drawn it once
    frames = 0
    while True:
        start = time.time()
        canvas = compose(stereo, wrist, not a.no_detect, colours, a.min_area)
        hub.publish(canvas)
        if window:
            shown_canvas = canvas
            if (win_w, win_h) != (WIDTH, STEREO_H + WRIST_H):
                shown_canvas = cv2.resize(canvas, (win_w, win_h), interpolation=cv2.INTER_AREA)
            cv2.imshow(TITLE, shown_canvas)
            frames += 1
            if frames in (1, 10):   # again after the desktop's own placement has happened
                cv2.moveWindow(TITLE, win_x, win_y)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                print("closed with the keyboard; exiting", flush=True)
                break
            if key in KEYS:
                colours.calibrate(wrist.latest(), *KEYS[key])
            elif key in AUTO_KEYS:
                colours.auto_calibrate(wrist.latest(), AUTO_KEYS[key], a.min_area)
            if cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) >= 1:
                shown = True
            elif shown:
                print("window closed; exiting", flush=True)
                break
        time.sleep(max(0.0, period - (time.time() - start)))
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
