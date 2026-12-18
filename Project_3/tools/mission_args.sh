#!/bin/bash
# ~/masterpi/mission_args.sh -p name:=value ...   (the room mission with extra parameters)
cd ~/masterpi/docker
docker ps --format '{{.Names}}' | grep -qx masterpi_stack || { echo "robot stack not running: ./robot.sh up"; exit 1; }
./robot.sh run bash -c "source /ws/install/setup.bash && exec ros2 run masterpi_mission room_mission --ros-args \
  --params-file /ws/install/masterpi_mission/share/masterpi_mission/config/room_mission.yaml $*" 2>&1 | grep --line-buffered -vE "^\s*$"
