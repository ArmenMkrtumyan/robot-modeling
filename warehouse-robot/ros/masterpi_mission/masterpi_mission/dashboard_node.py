#!/usr/bin/env python3
"""Live review page for the real robot: what each camera sees and what each sensor says is ahead.

Served on the Jetson at 127.0.0.1:8092 only. Open it on the PC through an SSH tunnel:
    ssh -N -L 8092:127.0.0.1:8092 <user>@<jetson>      then  http://127.0.0.1:8092
The page runs in the PC's browser, so it also shows the PC's room webcam (overhead_cam.py,
http://127.0.0.1:8090) next to the robot's two cameras.
"""
import glob
import json
import math
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import rclpy
import yaml
from cv_bridge import CvBridge
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import BatteryState, Image, Range
from std_msgs.msg import String
from std_srvs.srv import Trigger

from masterpi_mission.stereo_geometry import MIN_DISPARITY, NUM_DISPARITIES, StereoRig

FRONT_X = 0.1034      # m: the sonar's face ahead of the robot centre: "the front"
CUBE = 0.033          # m
EYE_W, EYE_H = 640, 520   # each stereo eye is 1600 x 1300; worked on at 0.4 scale
PATTERN = (9, 6)


def find_camera(name):
    for path in sorted(glob.glob("/sys/class/video4linux/video*")):
        try:
            with open(os.path.join(path, "name")) as handle:
                if name.lower() in handle.read().lower():
                    index = int(path.rsplit("video", 1)[1])
                    if os.path.exists("/dev/video%d" % index):
                        return index
        except (OSError, ValueError):
            continue
    return None


def jpeg(image, quality=75):
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return data.tobytes() if ok else None


class Stereo:
    """The STEEReoCAM: capture, optional rectification + depth, and its own calibration."""

    def __init__(self, node, device_name, calibration_file, window):
        self.node, self.calibration_file, self.window = node, calibration_file, window
        self.device = find_camera(device_name)
        self.lock = threading.Lock()
        self.eyes, self.eyes_time = None, 0.0   # (left, right) grey at EYE_W x EYE_H, when taken
        self.view = None                   # JPEG for the page
        self.depth = None                  # m along the optical axis, straight ahead
        self.error = None if self.device is not None else "no camera named '%s'" % device_name
        self.calib = self.load()
        self.calibrating = None            # dict while collecting views
        self.message = "calibrated (rms %.2f px, baseline %.1f cm)" % (
            self.calib["rms"], self.calib["baseline"] * 100) if self.calib else "not calibrated"
        if self.device is not None:
            threading.Thread(target=self.capture, daemon=True).start()
            threading.Thread(target=self.process, daemon=True).start()

    # ----- calibration file -----
    def load(self):
        try:
            rig = StereoRig(self.calibration_file)
        except (OSError, KeyError, TypeError, ValueError, cv2.error):
            return None
        return {"maps": rig.maps, "f": rig.f, "baseline": rig.baseline, "rms": float(rig.data.get("rms", 0)),
                "front_offset": rig.front_offset, "data": rig.data, "rig": rig}

    def save(self, data):
        os.makedirs(os.path.dirname(self.calibration_file), exist_ok=True)
        if os.path.exists(self.calibration_file):
            os.replace(self.calibration_file, self.calibration_file + ".bak")
        with open(self.calibration_file, "w") as handle:
            yaml.safe_dump(data, handle, default_flow_style=None)
        self.calib = self.load()

    # ----- threads -----
    def capture(self):
        while rclpy.ok():
            cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"GREY"))
            cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
            failures, last = 0, 0.0
            while rclpy.ok() and failures < 30:
                if not cap.grab():
                    failures += 1
                    time.sleep(0.05)
                    continue
                failures = 0
                if time.time() - last < 0.2:          # 5 frames a second are enough here
                    continue
                ok, frame = cap.retrieve()
                if not ok or frame is None:
                    continue
                last = time.time()
                if frame.ndim == 3:
                    frame = frame[:, :, 0]
                half = frame.shape[1] // 2
                eyes = tuple(cv2.resize(frame[:, s:s + half], (EYE_W, EYE_H), interpolation=cv2.INTER_AREA)
                             for s in (0, half))
                with self.lock:
                    self.eyes, self.eyes_time, self.error = eyes, time.time(), None
            cap.release()
            self.error = "stereo camera stopped delivering frames; reopening"
            time.sleep(1.0)

    def process(self):
        sgbm = cv2.StereoSGBM_create(minDisparity=MIN_DISPARITY, numDisparities=NUM_DISPARITIES, blockSize=7,
                                     P1=8 * 49, P2=32 * 49, uniquenessRatio=10, speckleWindowSize=60, speckleRange=2)
        while rclpy.ok():
            time.sleep(0.25)
            with self.lock:
                eyes = self.eyes
            if eyes is None:
                continue
            left, right = eyes
            shown = cv2.cvtColor(left, cv2.COLOR_GRAY2BGR)
            other = right
            if self.calibrating is not None:
                shown = self.collect(left, right, shown)
            elif self.calib:
                (m1, m2) = self.calib["maps"]
                left = cv2.remap(left, m1[0], m1[1], cv2.INTER_LINEAR)
                right = cv2.remap(right, m2[0], m2[1], cv2.INTER_LINEAR)
                shown, other = cv2.cvtColor(left, cv2.COLOR_GRAY2BGR), right
                wx, wy = self.window
                x0, x1 = int(EYE_W * (0.5 - wx / 2)), int(EYE_W * (0.5 + wx / 2))
                y0, y1 = int(EYE_H * (0.5 - wy / 2)), int(EYE_H * (0.5 + wy / 2))
                band = slice(max(0, y0 - 8), min(EYE_H, y1 + 8))
                disp = sgbm.compute(left[band], right[band]).astype(np.float32) / 16.0
                d = disp[y0 - band.start:y1 - band.start, x0:x1]
                valid = d[d > MIN_DISPARITY + 1]
                self.depth = (self.calib["f"] * self.calib["baseline"] / float(np.median(valid))
                              if valid.size > 0.15 * d.size else None)
                cv2.rectangle(shown, (x0, y0), (x1, y1), (0, 220, 0), 2)
                label = "%.0f cm from the camera" % (self.depth * 100) if self.depth else "no depth"
                cv2.putText(shown, label, (x0, max(18, y0 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 0), 2)
            else:
                cv2.putText(shown, "not calibrated", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 140, 255), 2)
            pair = np.hstack([shown, cv2.cvtColor(other, cv2.COLOR_GRAY2BGR)])
            cv2.line(pair, (EYE_W, 0), (EYE_W, EYE_H), (60, 60, 60), 2)
            for text, x in (("left eye", 8), ("right eye", EYE_W + 8)):
                cv2.putText(pair, text, (x, EYE_H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            self.view = jpeg(pair)

    # ----- calibration -----
    def start_calibration(self, square_mm, views=20):
        self.calibrating = {"square": square_mm / 1000.0, "views": views, "left": [], "right": [],
                            "taken": [], "last": None, "steady": 0}
        self.message = "calibrating: show the checkerboard to the stereo camera (0/%d views)" % views

    def collect(self, left, right, shown):
        c = self.calibrating
        flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
        ok_l, cl = cv2.findChessboardCorners(left, PATTERN, flags=flags)
        ok_r, cr = cv2.findChessboardCorners(right, PATTERN, flags=flags) if ok_l else (False, None)
        if ok_l and ok_r:
            term = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
            cl = cv2.cornerSubPix(left, cl, (5, 5), (-1, -1), term)
            cr = cv2.cornerSubPix(right, cr, (5, 5), (-1, -1), term)
            moved = np.abs(cl - c["last"]).max() if c["last"] is not None else 99
            c["steady"] = c["steady"] + 1 if moved < 2.0 else 0
            c["last"] = cl
            centre, size = cl.reshape(-1, 2).mean(axis=0), float(np.ptp(cl.reshape(-1, 2)[:, 0]))
            new = all(np.linalg.norm(centre - t[0]) > 40 or abs(size - t[1]) / t[1] > 0.15 for t in c["taken"])
            if c["steady"] >= 2 and new:
                c["left"].append(cl)
                c["right"].append(cr)
                c["taken"].append((centre, size))
                self.message = "calibrating: %d/%d views" % (len(c["taken"]), c["views"])
            cv2.drawChessboardCorners(shown, PATTERN, cl, True)
        else:
            c["last"], c["steady"] = None, 0
        for centre, _ in c["taken"]:
            cv2.circle(shown, (int(centre[0]), int(centre[1])), 6, (0, 255, 0), -1)
        cv2.putText(shown, self.message, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        if len(c["taken"]) >= c["views"]:
            self.calibrating = None
            threading.Thread(target=self.calibrate, args=(c,), daemon=True).start()
        return shown

    def calibrate(self, c):
        self.message = "computing the stereo calibration..."
        board = np.zeros((PATTERN[0] * PATTERN[1], 3), np.float32)
        board[:, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2) * c["square"]
        objects, size = [board] * len(c["left"]), (EYE_W, EYE_H)
        try:
            rms1, K1, D1, _, _ = cv2.calibrateCamera(objects, c["left"], size, None, None)
            rms2, K2, D2, _, _ = cv2.calibrateCamera(objects, c["right"], size, None, None)
            rms, K1, D1, K2, D2, R, T, _, _ = cv2.stereoCalibrate(
                objects, c["left"], c["right"], K1, D1, K2, D2, size, flags=cv2.CALIB_FIX_INTRINSIC)
        except cv2.error as error:
            self.message = "stereo calibration failed: %s" % error
            return
        if T[0] > 0:
            self.message = "the stereo halves look swapped (T x > 0): check /config/stereo_camera.yaml"
            return
        data = {"width": EYE_W, "height": EYE_H, "K1": K1.flatten().tolist(), "D1": D1.flatten().tolist(),
                "K2": K2.flatten().tolist(), "D2": D2.flatten().tolist(), "R": R.flatten().tolist(),
                "T": T.flatten().tolist(), "rms": float(rms), "rms_left": float(rms1), "rms_right": float(rms2),
                "square_mm": c["square"] * 1000, "views": len(c["left"]), "date": time.strftime("%Y-%m-%d %H:%M")}
        self.save(data)
        self.message = "calibrated: rms %.2f px (eyes %.2f, %.2f), baseline %.1f cm" % (
            rms, rms1, rms2, np.linalg.norm(T) * 100)

    def match_sonar(self, sonar):
        if not (self.calib and self.depth and sonar and math.isfinite(sonar)):
            return "needs a stereo depth and a sonar reading (face a flat wall 40-100 cm away)"
        data = dict(self.calib["data"])
        data["front_offset"] = float(self.depth - sonar)
        self.save(data)
        return "stereo camera sits %.1f cm behind the robot's front (set from the sonar)" % (data["front_offset"] * 100)

    def measure_box(self, log_dir, hint=None):
        """The box face ahead from a frame taken after now (stereo_geometry.StereoRig.measure_box), without
        its image, which is saved in log_dir."""
        if not self.calib:
            return {"error": "the stereo camera is not calibrated"}
        start = time.time()
        while time.time() - start < 3.0 and self.eyes_time < start + 0.25:
            time.sleep(0.05)
        with self.lock:
            eyes = self.eyes
        if eyes is None or self.eyes_time < start:
            return {"error": "no fresh stereo frame"}
        rig = self.calib["rig"]
        result = rig.measure_box(*rig.rectify(*eyes), hint=hint)
        raw = np.hstack(eyes)
        cv2.imwrite(os.path.join(log_dir, time.strftime("stereo_raw_%Y%m%d-%H%M%S.png")), raw)
        image = result.pop("image", None)
        if image is not None:
            name = os.path.join(log_dir, time.strftime("stereo_box_%Y%m%d-%H%M%S.png"))
            cv2.imwrite(name, image)
            result["image_file"] = name
        return result

    def floor_cubes(self, log_dir):
        """Cubes on the floor ahead from a frame taken after now (stereo_geometry.StereoRig.floor_cubes); the
        annotated image is saved in log_dir."""
        if not self.calib:
            return {"error": "the stereo camera is not calibrated", "cubes": []}
        start = time.time()
        while time.time() - start < 3.0 and self.eyes_time < start + 0.25:
            time.sleep(0.05)
        with self.lock:
            eyes = self.eyes
        if eyes is None or self.eyes_time < start:
            return {"error": "no fresh stereo frame", "cubes": []}
        rig = self.calib["rig"]
        result = rig.floor_cubes(*rig.rectify(*eyes))
        cv2.imwrite(os.path.join(log_dir, time.strftime("stereo_raw_floor_%Y%m%d-%H%M%S.png")), np.hstack(eyes))
        image = result.pop("image", None)
        if image is not None:
            name = os.path.join(log_dir, time.strftime("stereo_floor_%Y%m%d-%H%M%S.png"))
            cv2.imwrite(name, image)
            result["image_file"] = name
        return result

    def front_distance(self):
        """m from the robot's front to what is straight ahead, or None."""
        if not (self.calib and self.depth):
            return None
        offset = self.calib.get("front_offset")
        return self.depth - offset if offset is not None else None


class Dashboard(Node):

    def __init__(self):
        super().__init__("dashboard")
        self.declare_parameter("port", 8092)
        self.declare_parameter("stereo_device_name", "ov2311")
        self.declare_parameter("stereo_calibration_file", "/config/stereo_camera.yaml")
        self.declare_parameter("stereo_window", [0.25, 0.2])   # width, height fractions, centred
        self.declare_parameter("history_seconds", 180.0)
        self.declare_parameter("log_dir", "/ws/runs")
        p = lambda name: self.get_parameter(name).value  # noqa: E731
        self.bridge = CvBridge()
        self.wrist_jpeg, self.wrist_time = None, 0.0
        self.sonar, self.cubes, self.cubes_time, self.surface = None, [], 0.0, None
        self.odom, self.battery, self.status = None, None, []
        self.history = []
        self.log = None
        try:
            os.makedirs(p("log_dir"), exist_ok=True)
            self.log = open(os.path.join(p("log_dir"), time.strftime("dashboard_%Y%m%d-%H%M%S.csv")), "w", buffering=1)
            self.log.write("time,sonar_m,arm_cube_m,arm_cube_colour,arm_cube_side_m,stereo_m,stereo_depth_m,"
                           "odom_x_m,odom_y_m,heading_deg,battery_v,mission_status\n")
        except OSError as error:
            self.get_logger().warn("no reading log: %s" % error)
        self.last_status_logged = None
        self.stereo = Stereo(self, p("stereo_device_name"), p("stereo_calibration_file"), p("stereo_window"))
        self.create_subscription(Image, "wrist_camera/detections", self.on_wrist, qos_profile_sensor_data)
        self.create_subscription(Range, "ultrasonic/range", self.on_sonar, qos_profile_sensor_data)
        self.create_subscription(String, "packages/wrist", self.on_cubes, 10)
        self.create_subscription(Odometry, "odom", self.on_odom, 10)
        self.create_subscription(BatteryState, "battery", lambda m: setattr(self, "battery", m.voltage), 10)
        self.create_subscription(String, "mission/status", self.on_status, 10)
        self.create_timer(0.2, self.sample)
        self.create_service(Trigger, "stereo/measure_box", self.on_measure_box)
        self.create_service(Trigger, "stereo/floor_cubes", self.on_floor_cubes)
        server = ThreadingHTTPServer(("127.0.0.1", p("port")), make_handler(self))
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.get_logger().info("dashboard on http://127.0.0.1:%d (tunnel it to the PC)" % p("port"))

    def on_measure_box(self, request, response):
        result = self.stereo.measure_box(self.get_parameter("log_dir").value, hint=self.sonar)
        response.success = "error" not in result
        response.message = json.dumps(result)
        return response

    def on_floor_cubes(self, request, response):
        result = self.stereo.floor_cubes(self.get_parameter("log_dir").value)
        response.success = "error" not in result
        response.message = json.dumps(result)
        return response

    def on_wrist(self, message):
        now = time.time()
        if now - self.wrist_time < 0.2:
            return
        self.wrist_time = now
        self.wrist_jpeg = jpeg(self.bridge.imgmsg_to_cv2(message, "bgr8"))

    def on_sonar(self, message):
        self.sonar = message.range if math.isfinite(message.range) else None

    def on_cubes(self, message):
        data = json.loads(message.data)
        # the distance from the cube's size: it does not depend on what the cube stands on
        self.cubes = [(c["colour"], c["size"][0], c["size"][1]) if c.get("size") else (c["colour"], c["x"], c["y"])
                      for c in data.get("packages", [])]
        self.surface = data.get("surface")
        self.cubes_time = time.time()

    def on_odom(self, m):
        q = m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.odom = (m.pose.pose.position.x, m.pose.pose.position.y, math.degrees(yaw))

    def on_status(self, message):
        self.status = (self.status + [(time.strftime("%H:%M:%S"), message.data)])[-12:]

    def nearest_cube(self):
        if time.time() - self.cubes_time > 1.5 or not self.cubes:
            return None
        colour, x, y = min(self.cubes, key=lambda c: c[1])
        return {"colour": colour, "front": x - FRONT_X - CUBE / 2, "side": y}

    def sample(self):
        cube = self.nearest_cube()
        row = [time.time(), self.sonar, cube["front"] if cube else None, self.stereo.front_distance()]
        horizon = time.time() - self.get_parameter("history_seconds").value
        self.history = [r for r in self.history if r[0] > horizon] + [row]
        if self.log:
            f = lambda v, fmt="%.4f": "" if v is None else fmt % v  # noqa: E731
            status = self.status[-1][1] if self.status else ""
            new_status = status if status != self.last_status_logged else ""
            self.last_status_logged = status
            odom = self.odom or (None, None, None)
            self.log.write(",".join([
                time.strftime("%H:%M:%S", time.localtime(row[0])) + ("%.1f" % (row[0] % 1))[1:],
                f(row[1]), f(row[2]), cube["colour"] if cube else "", f(cube["side"] if cube else None), f(row[3]),
                f(self.stereo.depth), f(odom[0]), f(odom[1]), f(odom[2], "%.1f"), f(self.battery, "%.2f"),
                '"%s"' % new_status.replace('"', "'")]) + "\n")

    def state(self):
        cube = self.nearest_cube()
        stereo = self.stereo
        return {
            "time": time.strftime("%H:%M:%S"),
            "sonar": self.sonar,
            "cube": cube,
            "cubes": [{"colour": c, "front": x - FRONT_X - CUBE / 2, "side": y} for c, x, y in self.cubes]
            if time.time() - self.cubes_time < 1.5 else [],
            "surface": self.surface,
            "stereo": stereo.front_distance(),
            "stereo_depth": stereo.depth,
            "stereo_calibrated": bool(stereo.calib),
            "stereo_offset_set": bool(stereo.calib and stereo.calib.get("front_offset") is not None),
            "stereo_message": stereo.error or stereo.message,
            "odom": self.odom,
            "battery": self.battery,
            "status": self.status,
            "history": [[round(r[0], 2)] + [None if v is None else round(v, 4) for v in r[1:]]
                        for r in self.history],
        }


def make_handler(node):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, code, kind, body):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def stream(self, source):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            last = None
            try:
                while rclpy.ok():
                    data = source()
                    if data is not None and data is not last:
                        last = data
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n"
                                         % len(data) + data + b"\r\n")
                    time.sleep(0.1)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            url = urlparse(self.path)
            query = parse_qs(url.query)
            if url.path == "/":
                self.send(200, "text/html; charset=utf-8", PAGE.encode())
            elif url.path == "/state.json":
                self.send(200, "application/json", json.dumps(node.state()).encode())
            elif url.path == "/wrist.mjpg":
                self.stream(lambda: node.wrist_jpeg)
            elif url.path == "/stereo.mjpg":
                self.stream(lambda: node.stereo.view)
            elif url.path in ("/wrist.jpg", "/stereo.jpg"):
                data = node.wrist_jpeg if url.path == "/wrist.jpg" else node.stereo.view
                self.send(200 if data else 503, "image/jpeg" if data else "text/plain", data or b"no image yet")
            elif url.path == "/stereo/calibrate":
                try:
                    square = float(query.get("square_mm", [""])[0])
                except ValueError:
                    square = 0.0
                if not 2.0 <= square <= 100.0:
                    self.send(400, "text/plain", b"give square_mm (the checkerboard square's size in mm)")
                    return
                node.stereo.start_calibration(square)
                self.send(200, "text/plain", node.stereo.message.encode())
            elif url.path == "/stereo/measure_box":
                result = node.stereo.measure_box(node.get_parameter("log_dir").value, hint=node.sonar)
                result["sonar"] = node.sonar
                self.send(200, "application/json", json.dumps(result).encode())
            elif url.path == "/stereo/floor_cubes":
                self.send(200, "application/json",
                          json.dumps(node.stereo.floor_cubes(node.get_parameter("log_dir").value)).encode())
            elif url.path == "/stereo/match_sonar":
                self.send(200, "text/plain", node.stereo.match_sonar(node.sonar).encode())
            else:
                self.send(404, "text/plain", b"not found")
    return Handler


PAGE = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>MasterPi review</title>
<style>
  :root { --bg:#111418; --card:#1b2027; --ink:#e8ecf1; --dim:#8b95a3; --sonar:#4ea1ff; --arm:#ff9f43; --stereo:#2ecc71; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--ink); font:14px/1.4 system-ui, sans-serif; }
  header { display:flex; justify-content:space-between; align-items:baseline; padding:10px 16px; }
  header h1 { font-size:18px; margin:0; font-weight:600; }
  header span { color:var(--dim); }
  .views { display:grid; grid-template-columns: 1fr 0.75fr 1.5fr; gap:10px; padding:0 16px; align-items:start; }
  .tile { background:var(--card); border-radius:8px; overflow:hidden; }
  .tile h2 { font-size:13px; font-weight:600; color:var(--dim); margin:0; padding:6px 10px; }
  .tile img { width:100%; display:block; background:#000; min-height:120px; }
  .lower { display:grid; grid-template-columns: 1fr 1.6fr 1fr; gap:10px; padding:10px 16px 16px; }
  .cards { display:grid; gap:10px; }
  .card { background:var(--card); border-radius:8px; padding:10px 12px; border-left:4px solid var(--c); }
  .card .name { color:var(--dim); font-size:12px; }
  .card .value { font-size:30px; font-weight:650; font-variant-numeric:tabular-nums; }
  .card .note { color:var(--dim); font-size:12px; min-height:16px; }
  .panel { background:var(--card); border-radius:8px; padding:10px 12px; }
  .panel h3 { margin:0 0 6px; font-size:13px; color:var(--dim); font-weight:600; }
  canvas { width:100%; height:260px; display:block; }
  .legend span { margin-right:14px; font-size:12px; }
  .legend i { display:inline-block; width:12px; height:3px; margin-right:5px; vertical-align:middle; }
  ol { margin:0; padding-left:0; list-style:none; font-size:12.5px; max-height:220px; overflow:auto; }
  ol li { padding:2px 0; border-bottom:1px solid #262c35; }
  ol li b { color:var(--dim); font-weight:500; margin-right:6px; }
  .facts { display:grid; grid-template-columns:auto 1fr; gap:2px 10px; font-size:13px; margin-bottom:8px; }
  .facts div:nth-child(odd) { color:var(--dim); }
  button, input { background:#262c35; color:var(--ink); border:1px solid #39414d; border-radius:6px; padding:4px 8px; font:inherit; }
  button { cursor:pointer; }
  .tools { display:flex; gap:6px; align-items:center; flex-wrap:wrap; margin-top:6px; }
</style></head>
<body>
<header><h1>MasterPi review</h1><span id="clock">connecting...</span></header>
<div class="views">
  <div class="tile"><h2>Room webcam (PC)</h2><img src="http://127.0.0.1:8090/stream" alt="room webcam: is overhead_cam.py running on the PC?"></div>
  <div class="tile"><h2>Arm camera: cube detector</h2><img src="/wrist.mjpg" alt="arm camera"></div>
  <div class="tile"><h2>Stereo camera: both eyes</h2><img src="/stereo.mjpg" alt="stereo camera"></div>
</div>
<div class="lower">
  <div class="cards">
    <div class="card" style="--c:var(--sonar)"><div class="name">Sonar: distance ahead</div><div class="value" id="v_sonar">-</div><div class="note">straight ahead, 15&deg; beam</div></div>
    <div class="card" style="--c:var(--arm)"><div class="name">Arm camera: nearest cube</div><div class="value" id="v_arm">-</div><div class="note" id="n_arm"></div></div>
    <div class="card" style="--c:var(--stereo)"><div class="name">Stereo camera: straight ahead</div><div class="value" id="v_stereo">-</div><div class="note" id="n_stereo"></div></div>
  </div>
  <div class="panel">
    <h3>Distance from the robot's front, last 3 minutes (cm)</h3>
    <div class="legend"><span><i style="background:var(--sonar)"></i>sonar</span><span><i style="background:var(--arm)"></i>arm camera (nearest cube)</span><span><i style="background:var(--stereo)"></i>stereo</span></div>
    <canvas id="chart"></canvas>
  </div>
  <div class="panel">
    <h3>Robot</h3>
    <div class="facts"><div>Position</div><div id="f_pose">-</div><div>Battery</div><div id="f_batt">-</div><div>Cubes seen</div><div id="f_cubes">-</div></div>
    <h3>Mission</h3>
    <ol id="status"><li>no mission messages yet</li></ol>
    <h3 style="margin-top:8px">Stereo calibration</h3>
    <div class="note" id="n_cal" style="color:var(--dim);font-size:12px"></div>
    <div class="tools">square <input id="square" size="4" placeholder="mm"> <button onclick="calibrate()">Calibrate stereo</button>
      <button onclick="matchSonar()" title="face a flat wall 40-100 cm away">Match sonar</button>
      <button onclick="measureBox()" title="the box face 23-120 cm ahead: its distance and height">Measure box</button></div>
  </div>
</div>
<script>
const $ = id => document.getElementById(id);
const cm = v => v == null ? "-" : (v * 100).toFixed(1) + " cm";
async function calibrate() {
  const r = await fetch("/stereo/calibrate?square_mm=" + encodeURIComponent($("square").value));
  $("n_cal").textContent = await r.text();
}
async function measureBox() {
  const r = await (await fetch("/stereo/measure_box")).json();
  $("n_cal").textContent = r.error ? r.error : "box face " + (r.face * 100).toFixed(1) + " cm from the camera (sonar " +
    (r.sonar ? (r.sonar * 100).toFixed(1) : "-") + "), top " + (r.height ? (r.height * 100).toFixed(1) + " cm high" :
    (r.above * 100).toFixed(1) + " cm above the camera") + ", robot turned " + r.yaw.toFixed(1) + " deg from square";
}
async function matchSonar() { $("n_cal").textContent = await (await fetch("/stereo/match_sonar")).text(); }
function draw(history) {
  const c = $("chart"), ctx = c.getContext("2d"), dpr = window.devicePixelRatio || 1;
  const W = c.clientWidth, H = c.clientHeight;
  c.width = W * dpr; c.height = H * dpr; ctx.scale(dpr, dpr); ctx.clearRect(0, 0, W, H);
  if (!history.length) return;
  const t1 = history[history.length - 1][0], t0 = t1 - 180;
  let vals = history.flatMap(r => r.slice(1)).filter(v => v != null).map(v => v * 100);
  let hi = Math.max(50, ...vals) * 1.1, lo = 0;
  const L = 36, B = 18, x = t => L + (W - L - 6) * (t - t0) / 180, y = v => (H - B) - (H - B - 6) * (v - lo) / (hi - lo);
  ctx.strokeStyle = "#2a313b"; ctx.fillStyle = "#8b95a3"; ctx.font = "11px system-ui"; ctx.lineWidth = 1;
  const step = hi > 200 ? 50 : hi > 100 ? 25 : 10;
  for (let v = 0; v <= hi; v += step) { ctx.beginPath(); ctx.moveTo(L, y(v)); ctx.lineTo(W, y(v)); ctx.stroke(); ctx.fillText(v, 4, y(v) + 4); }
  for (let s = 0; s <= 180; s += 30) ctx.fillText("-" + s + "s", x(t1 - s) - 12, H - 4);
  const colours = ["#4ea1ff", "#ff9f43", "#2ecc71"];
  colours.forEach((col, k) => {
    ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.beginPath(); let pen = false;
    for (const r of history) { const v = r[k + 1]; if (v == null) { pen = false; continue; }
      const px = x(r[0]), py = y(v * 100); if (pen) ctx.lineTo(px, py); else ctx.moveTo(px, py); pen = true; }
    ctx.stroke();
  });
}
async function tick() {
  try {
    const s = await (await fetch("/state.json")).json();
    $("clock").textContent = "robot time " + s.time;
    $("v_sonar").textContent = cm(s.sonar);
    $("v_arm").textContent = s.cube ? cm(s.cube.front) : "-";
    const assumed = s.cube ? " (from its size in the image, about ±10%)" : "";
    $("n_arm").textContent = (s.cube ? s.cube.colour + " cube, " + Math.abs(s.cube.side * 100).toFixed(1) + " cm " + (s.cube.side > 0 ? "left" : "right") : "no cube in view") + assumed;
    $("v_stereo").textContent = s.stereo != null ? cm(s.stereo) : (s.stereo_depth != null ? cm(s.stereo_depth) + "*" : "-");
    $("n_stereo").textContent = !s.stereo_calibrated ? "not calibrated yet" : !s.stereo_offset_set ? "* from the camera: press Match sonar facing a wall" : "median depth in the green box";
    $("n_cal").textContent = s.stereo_message || "";
    $("f_pose").textContent = s.odom ? `x ${(s.odom[0]*100).toFixed(1)} cm, y ${(s.odom[1]*100).toFixed(1)} cm, heading ${s.odom[2].toFixed(1)}°` : "-";
    $("f_batt").textContent = s.battery ? s.battery.toFixed(2) + " V" : "-";
    $("f_cubes").textContent = s.cubes.length ? s.cubes.map(c => `${c.colour} ${(c.front*100).toFixed(0)} cm`).join(", ") : "none";
    $("status").innerHTML = s.status.length ? s.status.slice().reverse().map(([t, m]) => `<li><b>${t}</b>${m.replace(/</g, "&lt;")}</li>`).join("") : "<li>no mission messages yet</li>";
    draw(s.history);
  } catch (e) { $("clock").textContent = "no connection to the robot"; }
}
setInterval(tick, 400); tick();
</script>
</body></html>
"""


def main():
    rclpy.init()
    node = Dashboard()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
