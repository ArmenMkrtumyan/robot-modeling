#!/bin/bash
# Stop every simulation process of this project (Gazebo, the launch, our nodes, RViz) and wait
# until they are really gone. Leftovers from an earlier run fight the next one (duplicate nodes,
# "controller already loaded", time jumping backwards), so run this before relaunching.
# Note: it stops ALL Gazebo / ROS launch / RViz processes on this machine, not just one run.
PATTERN='[g]z sim|[r]os2 laun[c]h|[w]arehouse_robot/lib/|[p]arameter_bridge|[r]obot_state_publisher|[c]ontroller_manager/spawner|[r]os_gz_sim/create|[r]viz2'
pkill -f "$PATTERN"
for i in $(seq 1 20); do
  pgrep -f "$PATTERN" > /dev/null || { echo "all stopped"; exit 0; }
  sleep 0.5
done
pkill -9 -f "$PATTERN"; sleep 1
pgrep -fa "$PATTERN" || echo "all stopped (forced)"
