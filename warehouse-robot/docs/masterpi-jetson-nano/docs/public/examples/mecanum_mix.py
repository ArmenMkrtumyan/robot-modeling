"""Print a normalized mecanum pattern without connecting to the robot."""

import argparse

WHEEL_NAMES = ("FL", "FR", "RL", "RR")


def wheel_duties(forward, left, turn, limit):
    values = (
        forward - left - turn,
        forward + left + turn,
        forward + left - turn,
        forward - left + turn,
    )
    scale = max(1.0, max(map(abs, values)))
    return [round(limit * value / scale) for value in values]


def port_duties(wheels, signed_ports):
    duties = [0] * 4
    for duty, port in zip(wheels, signed_ports):
        duties[abs(port) - 1] = duty if port > 0 else -duty
    return duties


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for axis in ("forward", "left", "turn"):
        parser.add_argument("--" + axis, type=float, default=0)
    parser.add_argument("--limit", type=int, choices=range(1, 26), default=18)
    parser.add_argument("--ports", type=int, nargs=4, metavar=WHEEL_NAMES,
                        help="signed port IDs in FL, FR, RL, RR order")
    args = parser.parse_args()
    if not all(-1 <= axis <= 1 for axis in (args.forward, args.left, args.turn)):
        parser.error("each axis must be between -1 and 1")
    if args.ports and sorted(map(abs, args.ports)) != [1, 2, 3, 4]:
        parser.error("--ports needs a unique signed ID for each port from 1 to 4")

    wheels = wheel_duties(args.forward, args.left, args.turn, args.limit)
    print(" ".join("{}={}".format(name, duty) for name, duty in zip(WHEEL_NAMES, wheels)))
    if args.ports:
        print("M1 M2 M3 M4")
        print(" ".join(map(str, port_duties(wheels, args.ports))))


if __name__ == "__main__":
    main()
