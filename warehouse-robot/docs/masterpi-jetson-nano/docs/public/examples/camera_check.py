"""Save a headless camera frame and an optional OpenCV Lab mask."""

import argparse
import sys


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--usb-index", type=int, help="number from /dev/videoN")
    source.add_argument("--pipeline", help="GStreamer pipeline ending in appsink")
    source.add_argument("--input-image", help="test a saved image")
    parser.add_argument("--output", default="frame.jpg", help="path for the frame")
    parser.add_argument("--lower", type=int, nargs=3, metavar=("L", "A", "B"))
    parser.add_argument("--upper", type=int, nargs=3, metavar=("L", "A", "B"))
    parser.add_argument("--mask-output", default="mask.png")
    return parser


def read_frame(cv2, args):
    if args.input_image:
        frame = cv2.imread(args.input_image)
        if frame is None:
            raise RuntimeError("could not read the input image")
        return frame

    if args.pipeline:
        capture = cv2.VideoCapture(args.pipeline, cv2.CAP_GSTREAMER)
    else:
        capture = cv2.VideoCapture(args.usb_index, cv2.CAP_V4L2)
    try:
        if not capture.isOpened():
            raise RuntimeError("could not open the camera source")
        frame = None
        for _ in range(8):
            ok, candidate = capture.read()
            if ok and candidate is not None:
                frame = candidate
        if frame is None:
            raise RuntimeError("camera opened but returned no frames")
        return frame
    finally:
        capture.release()


def save_image(cv2, path, image):
    if not cv2.imwrite(path, image):
        raise RuntimeError("could not write {}".format(path))


def main():
    parser = build_parser()
    args = parser.parse_args()
    if (args.lower is None) != (args.upper is None):
        parser.error("supply both --lower and --upper")
    if args.lower is not None:
        for low, high in zip(args.lower, args.upper):
            if not 0 <= low <= high <= 255:
                parser.error("Lab thresholds must satisfy 0 ≤ lower ≤ upper ≤ 255")

    try:
        import cv2
        import numpy as np
    except ImportError as error:
        parser.exit(1, "OpenCV or NumPy is unavailable. {}\n".format(error))

    try:
        frame = read_frame(cv2, args)
        save_image(cv2, args.output, frame)
        print("Saved {}×{} frame to {}".format(frame.shape[1], frame.shape[0], args.output))
        if args.lower is not None:
            lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
            lower = np.array(args.lower, dtype=np.uint8)
            upper = np.array(args.upper, dtype=np.uint8)
            mask = cv2.inRange(lab, lower, upper)
            save_image(cv2, args.mask_output, mask)
            print("Saved mask to {}".format(args.mask_output))
    except (RuntimeError, cv2.error) as error:
        parser.exit(1, "{}\n".format(error))
    return 0


if __name__ == "__main__":
    sys.exit(main())
