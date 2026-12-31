#!/usr/bin/env python3
"""Container self-test: ROS 2 messaging, cameras, serial port, cv_bridge and the warehouse_robot package.

Run inside the container (robot.sh check does it). Each line is OK or FAIL with the reason.
"""
import os
import platform
import sys
import time

results = []


def check(name, fn):
    try:
        detail = fn()
        results.append(True)
        print("OK    %-22s %s" % (name, detail or ""), flush=True)
    except Exception as e:  # report and carry on with the other checks
        results.append(False)
        print("FAIL  %-22s %s: %s" % (name, type(e).__name__, e), flush=True)


def ros_messaging():
    import rclpy
    from std_msgs.msg import String
    rclpy.init()
    node = rclpy.create_node("container_check")
    got = []
    node.create_subscription(String, "check", lambda m: got.append(m.data), 10)
    pub = node.create_publisher(String, "check", 10)
    deadline = time.time() + 10
    while not got and time.time() < deadline:
        pub.publish(String(data="hello"))
        rclpy.spin_once(node, timeout_sec=0.2)
    node.destroy_node()
    rclpy.shutdown()
    if not got:
        raise RuntimeError("published but received nothing in 10 s")
    return "published and received '%s' (%s)" % (got[0], os.environ.get("RMW_IMPLEMENTATION", "default RMW"))


def find_video(kind):
    """/dev/videoN of the stereo camera (OV2311) or the wrist camera ("icspring", else any camera that is
    not the stereo one or the EMEET room webcam): the numbers change between boots."""
    import glob
    names = {}
    for path in glob.glob("/sys/class/video4linux/video*"):
        with open(path + "/name") as f:
            names[int(path.rsplit("video", 1)[1])] = f.read()
    if kind == "stereo":
        wanted = [n for n, name in sorted(names.items()) if "ov2311" in name]
    else:
        wanted = ([n for n, name in sorted(names.items()) if "icspring" in name] or
                  [n for n, name in sorted(names.items()) if "ov2311" not in name and "EMEET" not in name])
    if not wanted:
        raise RuntimeError("no %s camera found in /sys/class/video4linux" % kind)
    return wanted[0]


def camera(kind, grey):
    def fn():
        import cv2
        index = find_video(kind)
        cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
        if grey:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"GREY"))
            cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
        if not cap.isOpened():
            raise RuntimeError("cannot open /dev/video%d (is the camera viewer still running?)" % index)
        frames, start, shape = 0, time.time(), None
        while time.time() - start < 3:
            ok, frame = cap.read()
            if ok:
                frames, shape = frames + 1, frame.shape
        cap.release()
        if not frames:
            raise RuntimeError("opened but no frames in 3 s")
        return "/dev/video%d: %d frames in 3 s, shape %s" % (index, frames, shape)
    return fn


def serial_port():
    import serial
    with serial.Serial("/dev/ttyTHS1", 1000000, timeout=0.1):
        pass
    return "/dev/ttyTHS1 opens (pyserial %s)" % serial.VERSION


def bridge():
    import numpy as np
    from cv_bridge import CvBridge
    img = np.zeros((480, 640, 3), np.uint8)
    msg = CvBridge().cv2_to_imgmsg(img, "bgr8")
    back = CvBridge().imgmsg_to_cv2(msg, "bgr8")
    return "round trip %s" % (back.shape,)


def warehouse_package():
    from warehouse_robot.arm_kinematics import ArmKinematics  # noqa: F401
    from warehouse_robot.geometry import load_config
    from warehouse_robot import mission_base  # noqa: F401  (needs rclpy and control_msgs)
    cfg = load_config("warehouse.yaml")
    return "package imports, warehouse.yaml has %d top-level keys" % len(cfg)


print("container: %s, Python %s, OpenCV %s" % (platform.machine(), platform.python_version(),
                                               __import__("cv2").__version__), flush=True)
check("ROS 2 messaging", ros_messaging)
check("stereo camera", camera("stereo", True))
check("wrist camera", camera("wrist", False))
check("serial port", serial_port)
check("cv_bridge", bridge)
check("warehouse_robot package", warehouse_package)
print("%d of %d checks passed" % (sum(results), len(results)))
sys.exit(0 if all(results) else 1)
