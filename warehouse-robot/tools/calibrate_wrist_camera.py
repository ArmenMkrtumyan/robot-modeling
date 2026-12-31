#!/usr/bin/env python3
"""Calibrate the wrist camera (lens focal length, centre and distortion) with a checkerboard.

Runs on the Jetson itself, not in the ROS container, so it can show the camera on the Jetson's
monitor. Hold a checkerboard (printed, or shown full screen on a phone; 9 x 6 inner corners)
20-50 cm in front of the wrist camera and move it around: near the corners of the picture, tilted
left/right/up/down, nearer and farther. A view is taken automatically when the board is found,
sharp (held still for a moment) and different from the views already taken. After
--views views it calibrates and writes ~/masterpi/config/wrist_camera.yaml, which the ROS camera
node (wrist_camera, /config/wrist_camera.yaml in the container) uses to straighten every frame.
The square size does not matter for the lens values, so any screen size works.

    ~/masterpi/robot_cams.sh stop          # the viewer holds the camera
    DISPLAY=:0 XAUTHORITY=~/.Xauthority python3 calibrate_wrist_camera.py [--views 20] [--no-window]

Plain Python 3.6+ with OpenCV and NumPy. The camera is found by name: /dev/videoN changes per boot.
"""
import argparse
import glob
import os
import time

import cv2
import numpy as np
import yaml


def find_camera(name):
    for path in sorted(glob.glob("/sys/class/video4linux/video*")):
        try:
            with open(os.path.join(path, "name")) as handle:
                if name.lower() in handle.read().lower():
                    return int(path.rsplit("video", 1)[1])
        except (OSError, ValueError):
            continue
    return None


def describe(corners, cols):
    """Where the board is and how it lies: centre (px), size (px), left/right edge ratio (tilt)."""
    pts = corners.reshape(-1, 2)
    centre = pts.mean(axis=0)
    size = np.sqrt(cv2.contourArea(cv2.convexHull(pts.astype(np.float32))))
    left = np.linalg.norm(pts[0] - pts[-cols])
    right = np.linalg.norm(pts[cols - 1] - pts[-1])
    top = np.linalg.norm(pts[0] - pts[cols - 1])
    bottom = np.linalg.norm(pts[-cols] - pts[-1])
    return centre, size, left / max(right, 1e-6), top / max(bottom, 1e-6)


def is_new(view, taken):
    centre, size, tilt_x, tilt_y = view
    for c, s, tx, ty in taken:
        if (np.linalg.norm(centre - c) < 45 and abs(size - s) / s < 0.15
                and abs(tilt_x - tx) < 0.08 and abs(tilt_y - ty) < 0.08):
            return False
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device-name", default="icspring")
    p.add_argument("--cols", type=int, default=9, help="inner corners across")
    p.add_argument("--rows", type=int, default=6, help="inner corners down")
    p.add_argument("--views", type=int, default=20)
    p.add_argument("--out", default=os.path.expanduser("~/masterpi/config/wrist_camera.yaml"))
    p.add_argument("--no-window", action="store_true")
    a = p.parse_args()

    index = find_camera(a.device_name)
    if index is None:
        raise SystemExit("no camera named %r" % a.device_name)
    cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("/dev/video%d gives no frames: stop the viewer first (~/masterpi/robot_cams.sh stop)" % index)
    h, w = frame.shape[:2]
    window = not a.no_window and bool(os.environ.get("DISPLAY"))
    pattern = (a.cols, a.rows)
    board = np.zeros((a.cols * a.rows, 3), np.float32)
    board[:, :2] = np.mgrid[0:a.cols, 0:a.rows].T.reshape(-1, 2)
    taken, image_points, last, steady = [], [], None, 0
    os.makedirs("/tmp/wrist_calibration", exist_ok=True)
    print("wrist camera /dev/video%d %dx%d: show the checkerboard (%d x %d inner corners); %d views needed"
          % (index, w, h, a.cols, a.rows, a.views), flush=True)
    while len(taken) < a.views:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.05)
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(
            gray, pattern, flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK)
        shown = frame.copy()
        if found:
            corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1),
                                       (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01))
            moved = np.abs(corners - last).max() if last is not None and last.shape == corners.shape else 99
            steady = steady + 1 if moved < 1.5 else 0
            last = corners
            view = describe(corners, a.cols)
            if steady >= 3 and is_new(view, taken):
                taken.append(view)
                image_points.append(corners)
                cv2.imwrite("/tmp/wrist_calibration/view%02d.png" % len(taken), frame)
                print("view %d/%d taken (centre %.0f,%.0f, size %.0f px)" % (len(taken), a.views, view[0][0],
                                                                             view[0][1], view[1]), flush=True)
            cv2.drawChessboardCorners(shown, pattern, corners, found)
        else:
            last, steady = None, 0
        for c, _, _, _ in taken:
            cv2.circle(shown, (int(c[0]), int(c[1])), 6, (0, 255, 0), -1)
        cv2.putText(shown, "views %d/%d  (hold still; cover the whole picture)" % (len(taken), a.views),
                    (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        if window:
            cv2.imshow("wrist camera calibration", shown)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                raise SystemExit("stopped")
    cap.release()
    rms, K, D, _, _ = cv2.calibrateCamera([board] * len(image_points), image_points, (w, h), None, None)
    data = {"image_width": w, "image_height": h, "camera_matrix": [float(v) for v in K.flatten()],
            "dist_coeffs": [float(v) for v in D.flatten()[:5]], "rms_px": float(rms), "views": len(image_points),
            "date": time.strftime("%Y-%m-%d %H:%M")}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    if os.path.exists(a.out):
        os.replace(a.out, a.out + ".bak")
    with open(a.out, "w") as handle:
        yaml.safe_dump(data, handle, default_flow_style=None)
    hfov = 2 * np.degrees(np.arctan(w / 2.0 / K[0, 0]))
    print("calibrated: rms %.2f px, fx %.0f fy %.0f, centre %.0f,%.0f, horizontal view %.0f deg, distortion %s"
          % (rms, K[0, 0], K[1, 1], K[0, 2], K[1, 2], hfov, np.round(D.flatten()[:5], 3)), flush=True)
    print("written to %s" % a.out, flush=True)
    if rms > 1.0:
        print("rms above 1 px: the views may be blurred; consider running it again", flush=True)


if __name__ == "__main__":
    main()
