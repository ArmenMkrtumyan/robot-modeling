#!/bin/bash
# Source ROS 2 and the robot workspace (mounted at /ws), then run the container's command.
set -e
source /opt/ros/jazzy/setup.bash
if [ -f /ws/install/setup.bash ]; then
  source /ws/install/setup.bash
fi
exec "$@"
