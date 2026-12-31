#!/usr/bin/env python3
"""Overhead camera server.

Owns the USB camera and shares it two ways:
  * a live MJPEG view for a browser:  http://127.0.0.1:8090
  * the newest frame on disk:          <outdir>/latest.jpg (refreshed every --save-every s)
Optionally keeps a timestamped history:  <outdir>/history/YYYYmmdd-HHMMSS.jpg

Every frame is stamped with the local time so a stale image is easy to spot.
Binds to 127.0.0.1 by default, so only this computer can open the view.
"""
import argparse
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2

PAGE = b"""<!doctype html>
<html><head><meta charset="utf-8"><title>Overhead camera</title>
<style>
  html,body{margin:0;height:100%;background:#111}
  body{display:flex;align-items:center;justify-content:center}
  img{max-width:100vw;max-height:100vh}
</style></head>
<body><img src="/stream" alt="Live overhead camera"></body></html>"""


class Camera:
    def __init__(self, device, width, height, fps, quality):
        self.cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open camera {device}")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.quality = quality
        self.jpeg = None
        self.seq = 0
        self.stamp = 0.0
        self.cond = threading.Condition()

    def run(self):
        failures = 0
        while True:
            ok, frame = self.cap.read()
            if not ok:
                failures += 1
                if failures > 50:  # ~5 s without frames: camera unplugged or hung
                    print("camera stopped delivering frames; exiting", flush=True)
                    os._exit(1)
                time.sleep(0.1)
                continue
            failures = 0
            now = time.time()
            label = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now))
            for color, thickness in (((0, 0, 0), 5), ((255, 255, 255), 2)):
                cv2.putText(frame, label, (14, 40), cv2.FONT_HERSHEY_SIMPLEX,
                            1.1, color, thickness, cv2.LINE_AA)
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
            if not ok:
                continue
            with self.cond:
                self.jpeg = buf.tobytes()
                self.seq += 1
                self.stamp = now
                self.cond.notify_all()

    def current(self):
        with self.cond:
            return self.seq, self.jpeg, self.stamp

    def wait_next(self, last_seq, timeout=5.0):
        with self.cond:
            self.cond.wait_for(lambda: self.seq != last_seq, timeout)
            return self.seq, self.jpeg


def save_frames(cam, outdir, every, history_every, keep):
    latest, tmp = outdir / "latest.jpg", outdir / ".latest.jpg.tmp"
    history = outdir / "history"
    last_history = 0.0
    while True:
        time.sleep(every)
        _, data, stamp = cam.current()
        if data is None:
            continue
        tmp.write_bytes(data)
        os.replace(tmp, latest)  # atomic: readers never see a half-written file
        if history_every and stamp - last_history >= history_every:
            history.mkdir(exist_ok=True)
            name = time.strftime("%Y%m%d-%H%M%S.jpg", time.localtime(stamp))
            (history / name).write_bytes(data)
            last_history = stamp
            old = sorted(history.glob("*.jpg"))[:-keep]
            for f in old:
                f.unlink()


def make_handler(cam):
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

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                self._send(200, "text/html; charset=utf-8", PAGE)
            elif path == "/snapshot.jpg":
                _, data, _ = cam.current()
                if data is None:
                    self._send(503, "text/plain", b"no frame yet")
                else:
                    self._send(200, "image/jpeg", data)
            elif path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                seq = -1
                try:
                    while True:
                        seq, data = cam.wait_next(seq)
                        if data is None:
                            continue
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n"
                                         b"Content-Length: %d\r\n\r\n" % len(data))
                        self.wfile.write(data)
                        self.wfile.write(b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass  # viewer closed the tab
            else:
                self._send(404, "text/plain", b"not found")

    return Handler


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", type=int, default=0, help="V4L2 index, /dev/videoN")
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--quality", type=int, default=80, help="JPEG quality 1-100")
    p.add_argument("--bind", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8090)
    p.add_argument("--outdir", type=Path, default=Path.home() / "robotcam")
    p.add_argument("--save-every", type=float, default=1.0, help="seconds between latest.jpg writes")
    p.add_argument("--history-every", type=float, default=0.0,
                   help="seconds between history frames (0 = no history)")
    p.add_argument("--keep", type=int, default=5000, help="history frames to keep")
    a = p.parse_args()

    a.outdir.mkdir(parents=True, exist_ok=True)
    cam = Camera(a.device, a.width, a.height, a.fps, a.quality)
    threading.Thread(target=cam.run, daemon=True).start()
    threading.Thread(target=save_frames, daemon=True,
                     args=(cam, a.outdir, a.save_every, a.history_every, a.keep)).start()

    server = ThreadingHTTPServer((a.bind, a.port), make_handler(cam))
    server.daemon_threads = True
    print(f"live view: http://{a.bind}:{a.port}   latest frame: {a.outdir / 'latest.jpg'}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
