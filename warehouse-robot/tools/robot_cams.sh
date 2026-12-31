#!/bin/bash
# Start, stop or check the robot camera viewer on the Jetson (window on its monitor + local web page).
# Usage: ./robot_cams.sh start|stop|status   (from ~/masterpi on the Jetson)
cd "$(dirname "$0")" || exit 1
PIDFILE=robot_cams.pid

running() { [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; }

case "$1" in
  start)
    if running; then echo "already running (pid $(cat $PIDFILE))"; exit 0; fi
    export DISPLAY="${DISPLAY:-:0}" XAUTHORITY="${XAUTHORITY:-$HOME/.Xauthority}"
    setsid nohup python3 robot_cams.py "${@:2}" > robot_cams.log 2>&1 < /dev/null &
    echo $! > "$PIDFILE"
    echo "started (pid $!)"
    ;;
  stop)
    if running; then kill "$(cat $PIDFILE)"; echo "stopped"; else echo "not running"; fi
    rm -f "$PIDFILE"
    ;;
  status)
    if running; then echo "running (pid $(cat $PIDFILE))"; else echo "not running"; fi
    ;;
  *)
    echo "usage: $0 start|stop|status [robot_cams.py options]"; exit 1
    ;;
esac
