#!/bin/bash
# ROS 2 Jazzy container for the MasterPi, on the Jetson. Lives in ~/masterpi/docker/.
#
#   ./robot.sh image [base.tar]   load the base image (from a tar, if given) and build masterpi:jazzy
#   ./robot.sh build              colcon build of ~/masterpi/ws (Project 2 package and robot packages)
#   ./robot.sh check              self-test: ROS 2 messaging, cameras, serial, cv_bridge, Project 2
#   ./robot.sh shell              interactive shell in a throwaway container
#   ./robot.sh run CMD...         run one command in a throwaway container (stdin passed in)
#   ./robot.sh up [ARG:=VAL...]   start the robot's base programs (robot.launch.py: driver, drive,
#                                 sensors, detector, dashboard) in the background; tests and the
#                                 mission then run beside it with "run" (never a second driver)
#   ./robot.sh down               stop them (the driver stops the wheels on the way out)
#   ./robot.sh logs [N]           their last N log lines
#
# Set PROXY=http://<host>:<port> to download packages through a proxy.
set -e
cd "$(dirname "$0")"
IMAGE=masterpi:jazzy
WS="$HOME/masterpi/ws"
CONFIG="$HOME/masterpi/config"   # calibration files (Project_3/config), mounted at /config
mkdir -p "$WS/src" "$CONFIG"

# Only the robot's hardware is passed in: cameras, the expansion board's serial port, I2C (sonar).
DEVICES=()
for dev in /dev/video0 /dev/video1 /dev/ttyTHS1 /dev/i2c-1; do
  [ -e "$dev" ] && DEVICES+=(--device "$dev")
done
RUN=(docker run --rm --runtime runc --network host --ipc host "${DEVICES[@]}"
     -v "$WS:/ws" -v "$CONFIG:/config" -v /etc/localtime:/etc/localtime:ro -w /ws)

case "$1" in
  image)
    if [ -n "$2" ]; then docker load -i "$2"; fi
    ARGS=()
    if [ -n "$PROXY" ]; then ARGS=(--build-arg "http_proxy=$PROXY" --build-arg "https_proxy=$PROXY"); fi
    docker build --network host "${ARGS[@]}" -t "$IMAGE" .
    ;;
  build)
    "${RUN[@]}" "$IMAGE" colcon build --symlink-install
    ;;
  check)
    viewer=~/masterpi/robot_cams.sh
    was_running=no
    if [ -x "$viewer" ] && "$viewer" status | grep -q running; then
      was_running=yes; "$viewer" stop >/dev/null; sleep 1   # the viewer owns the cameras
    fi
    status=0
    "${RUN[@]}" -v "$PWD/check.py:/check.py:ro" "$IMAGE" python3 /check.py || status=$?
    if [ "$was_running" = yes ]; then "$viewer" start >/dev/null; fi
    exit $status
    ;;
  run)
    shift
    "${RUN[@]}" -i "$IMAGE" "$@"
    ;;
  shell)
    "${RUN[@]}" -it "$IMAGE" bash
    ;;
  up)
    shift
    docker rm -f masterpi_stack >/dev/null 2>&1 || true
    "${RUN[@]}" -d --name masterpi_stack "$IMAGE" ros2 launch masterpi_mission robot.launch.py "$@"
    ;;
  down)
    if docker stop -t 15 masterpi_stack >/dev/null 2>&1; then echo stopped; else echo "not running"; fi
    ;;
  logs)
    docker logs --tail "${2:-40}" masterpi_stack 2>&1
    ;;
  *)
    sed -n '2,15p' "$0"; exit 1
    ;;
esac
