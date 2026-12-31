# Port train

A locomotive with three wagons, modeled in SolidWorks and simulated in a container port, with
ROS 2 Jazzy and Gazebo Harmonic on Ubuntu 24.04. It can be driven from the keyboard or drive itself
to a goal position.

| Camera view | RViz LiDAR returns |
| --- | --- |
| ![Wagon camera image of the terminal](images/camera_view.png) | ![Green LiDAR returns around the train](images/rviz_lidar.png) |

Videos: [teleoperation](
https://github.com/user-attachments/assets/a173d71d-2e3b-434a-8ab5-2be8399a5c45
) · [autonomous control](
https://github.com/user-attachments/assets/ebd983c5-cb91-4ba4-b42f-3c05c4291550
)

## How it works

- The CAD assembly is exported to URDF; wheel and steering controllers move the train.
- LiDAR and camera readings are displayed in RViz.
- A proportional controller uses position and heading to drive toward (20, 20).

## Files

- `car/`: ROS 2 source package, robot meshes, controllers, sensors and maps.
- `videos/`: recordings of teleoperation and autonomous control.
- `plots/recorded_run/`: [position graph](plots/recorded_run/pose.png), measured CSV and success result from the recorded autonomous run.
- `images/`: the pictures in this README.

## Why two maps?

Each map supports a different demonstration. The compact port keeps keyboard
driving responsive and provides a closed lap. The larger goal yard provides
space for the recorded `(0,0)` to `(20,20)` autonomous route.

| Map | Size | Used by |
| --- | --- | --- |
| Compact port | 30 × 22.5 m | Teleoperation: `debug.launch.py` |
| Lightweight goal yard | 48 × 38 m | Autonomous control: `goal_demo.launch.py` |

Both custom maps and their assets are included under `car/worlds/`.

## Build

From this folder, copy the package into a fresh workspace:

```bash
source /opt/ros/jazzy/setup.bash
mkdir -p ~/port_train_ws/src
cp -R car ~/port_train_ws/src/
cd ~/port_train_ws
rosdep install --from-paths src --ignore-src --rosdistro jazzy -r -y
colcon build --packages-select car
source install/local_setup.bash
```

In every additional terminal:

```bash
source /opt/ros/jazzy/setup.bash
source ~/port_train_ws/install/local_setup.bash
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

![Position over time and path of the recorded run](plots/recorded_run/pose.png)

The train turns toward the goal and then follows an almost diagonal path.

## Challenges

- Getting LiDAR to work in both Gazebo and RViz.
- Aligning the CAD assembly toward +X and defining consistent joint frames for Gazebo.
- Fitting the chassis, wheels and front steering mechanism within the target dimensions.
- Rechecking joint axes and masses after the export settings reset between SW2URDF runs.
- Creating the custom maps.
