# ENPM662 — Project 1

Train with one locomotive and three wagons, implemented in ROS 2 Jazzy and
Gazebo Harmonic on Ubuntu 24.04.

| Team member | UMD directory ID |
| --- | --- |
| Armen Mkrtumyan | amkrtumy |
| Mubarak Babalola | Mbabalol |
| Philip Huang | phuang16 |

[Private GitHub repository](https://github.com/ArmenMkrtumyan/ENPM662)

## Files

- `Package/car/`: ROS 2 source package, robot meshes, controllers, sensors and maps.
- `Videos/`: [teleoperation](Videos/teleoperation.mp4) and [autonomous control](Videos/autonomous.mp4).
- `Plots/recorded_run/`: [position graph](Plots/recorded_run/pose.png), measured CSV and success result from the recorded autonomous run.
- [Report/report.pdf](Report/report.pdf): implementation, challenges, results, required RViz LiDAR figure and video links.

## Why two maps?

Each map supports a different demonstration. The compact port keeps keyboard
driving responsive and provides a closed lap. The larger goal yard provides
space for the recorded `(0,0)` to `(20,20)` autonomous route.

| Map | Size | Used by |
| --- | --- | --- |
| Compact port | 30 × 22.5 m | Teleoperation: `debug.launch.py` |
| Lightweight goal yard | 48 × 38 m | Autonomous control: `goal_demo.launch.py` |

Both custom maps and their assets are included under `Package/car/worlds/`.

## Build

From this folder, copy the package into a fresh workspace:

```bash
source /opt/ros/jazzy/setup.bash
mkdir -p ~/enpm662_project1_ws/src
cp -R Package/car ~/enpm662_project1_ws/src/
cd ~/enpm662_project1_ws
rosdep install --from-paths src --ignore-src --rosdistro jazzy -r -y
colcon build --packages-select car
source install/local_setup.bash
```

In every additional terminal:

```bash
source /opt/ros/jazzy/setup.bash
source ~/enpm662_project1_ws/install/local_setup.bash
```

## Run

Teleoperation — terminal 1:

```bash
ros2 launch car debug.launch.py paused:=false
```

Terminal 2:

```bash
ros2 run car teleop_keyboard
```

W/S changes speed, A/D steers, X centers steering, Q/Space stops, and Esc exits.
Speed persists between keypresses. RViz displays LiDAR on `/scan`; switch one
image display's Topic to view each camera.

Autonomous control — stop teleop and close the previous simulation first:

```bash
ros2 launch car goal_demo.launch.py rviz:=false
```

This launches the goal map and controller. Position comes from `/odom`, heading
from `/imu`; the train stops within 0.25 m of `(20,20)`. The recorded run finished
with **0.2486 m error in 112.62 simulation seconds**. New runs save results under
`~/.ros/car_goal_runs/`.

## Submit

Add your planned CAD examples, then commit and push `Project_1`.
Submit `amkrtumy_Proj1.zip` containing `amkrtumy_Project1/` with these files;
upload the native SolidWorks assembly and referenced parts separately as
`assembly.zip`. Exclude workspace `build/`, `install/` and `log/` folders.
