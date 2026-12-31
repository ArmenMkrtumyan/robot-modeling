"""Bounded bring-up commands for a verified MasterPi Model A serial connection."""

import argparse
import sys
import time


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, help="confirmed serial device")
    parser.add_argument("--baud", required=True, type=int, help="baud from the matching SDK")
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("led", help="blink the two controller LEDs")

    wheels = commands.add_parser("wheels", help="pulse the four motor outputs")
    wheels.add_argument("--duties", nargs=4, type=int, required=True, metavar=("M1", "M2", "M3", "M4"))
    wheels.add_argument("--seconds", type=float, default=0.25)
    wheels.add_argument("--confirm-motion", action="store_true")

    servo = commands.add_parser("servo", help="send one known safe servo pulse")
    servo.add_argument("--channel", type=int, choices=range(1, 7), required=True)
    servo.add_argument("--pulse-us", type=int, required=True)
    servo.add_argument("--confirm-motion", action="store_true")
    return parser


def validate(parser, args):
    if args.command is None:
        parser.error("choose led, wheels, or servo")
    if args.baud <= 0:
        parser.error("--baud must be positive")
    if args.command in ("wheels", "servo") and not args.confirm_motion:
        parser.error("secure the robot, then supply --confirm-motion")
    if args.command == "wheels":
        if max(map(abs, args.duties)) > 25:
            parser.error("bench duty is limited to ±25")
        if not 0 < args.seconds <= 1:
            parser.error("--seconds must be greater than 0 and at most 1")
    if args.command == "servo" and not 500 <= args.pulse_us <= 2500:
        parser.error("pulse must be 500–2500 µs and within your measured safe limits")


def blink(board):
    amber = [[1, 36, 16, 0], [2, 36, 16, 0]]
    off = [[1, 0, 0, 0], [2, 0, 0, 0]]
    try:
        for _ in range(2):
            board.set_rgb(amber)
            time.sleep(0.35)
            board.set_rgb(off)
            time.sleep(0.25)
    finally:
        board.set_rgb(off)


def pulse_wheels(board, duties, seconds):
    targets = [[port, duty] for port, duty in enumerate(duties, 1)]
    stop = [[port, 0] for port in range(1, 5)]
    try:
        board.set_motor_duty(targets)
        time.sleep(seconds)
    finally:
        board.set_motor_duty(stop)


def main():
    parser = build_parser()
    args = parser.parse_args()
    validate(parser, args)

    try:
        from common.ros_robot_controller_sdk import Board
    except ImportError as error:
        parser.exit(1, "SDK import failed. Check PYTHONPATH and PySerial. {}\n".format(error))

    try:
        board = Board(device=args.port, baudrate=args.baud)
        if args.command == "led":
            blink(board)
            print("LED packets sent. Check for two visible flashes.")
        elif args.command == "wheels":
            pulse_wheels(board, args.duties, args.seconds)
            print("Pulse and zero-duty commands sent. Check that the wheels stopped.")
        else:
            board.pwm_servo_set_position(0.5, [[args.channel, args.pulse_us]])
            time.sleep(0.6)
            print("Servo packet sent. Check the joint position.")
    except KeyboardInterrupt:
        print("Interrupted. Verify motion has stopped.", file=sys.stderr)
        return 130
    except (OSError, TypeError) as error:
        print("Controller command failed. {}. Cut robot power if motion continues.".format(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
