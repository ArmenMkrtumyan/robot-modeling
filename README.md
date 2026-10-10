# ENPM662 Project 0 
# Armen Mkrtumyan - 10/09/26

Open-loop TurtleBot3 controllers using ROS 2 Jazzy and Gazebo Harmonic.

## Requirements

- ROS 2 Jazzy
- TurtleBot3 Burger simulation
- Gazebo Harmonic

## Controllers

- `tb_open_loop`: move at 0.1 m/s for 10 seconds, then stop.
- `tb_accel`: accelerate for 4 seconds, cruise for 6 seconds,
  decelerate for 4 seconds, then stop.

Both scenarios travel 1 meter in a straight line.

Scenario 2 uses a maximum speed of 0.1 m/s and acceleration
and deceleration magnitudes of 0.025 m/s².

The controllers use elapsed simulation time.

## Build

From this repository's root, copy the package into a ROS workspace:

```bash
mkdir -p ~/test_ws/src
cp -rn tb_control ~/test_ws/src/
source /opt/ros/jazzy/setup.bash
cd ~/test_ws
colcon build --packages-select tb_control
source install/setup.bash
```

## Run

In each new terminal, load the environment:

```bash
source /opt/ros/jazzy/setup.bash
source ~/test_ws/install/setup.bash
export TURTLEBOT3_MODEL=burger
```

Start Gazebo:

```bash
ros2 launch turtlebot3_gazebo empty_world.launch.py
```

In another terminal, run one controller at a time:

```bash
# Scenario 1
ros2 run tb_control scenario_1 --ros-args -p use_sim_time:=true

# Scenario 2
ros2 run tb_control scenario_2 --ros-args -p use_sim_time:=true
```

## Plotting

Plotting is configured manually using the preferred ROS 2 plotting tool. In the recordings, I used PlotJuggler.

## Recording links

1. https://youtu.be/biZ4cJ4wgfA
2. https://youtu.be/NzWgpH6yhMc
3. https://youtu.be/2sTuRP-PURE

## Confirmed installations

The newer versions were confirmed with instructor

```bash
codecaine@armens-macbook:~/Desktop/ENPM662$ lsb_release -a
No LSB modules are available.
Distributor ID:	Ubuntu
Description:	Ubuntu 24.04.5 LTS
Release:	24.04
Codename:	noble
codecaine@armens-macbook:~/Desktop/ENPM662$ git --version
git version 2.43.0
codecaine@armens-macbook:~/Desktop/ENPM662$ echo $ROS_DISTRO
jazzy
```
<img width="1280" height="831" alt="telegram-cloud-photo-size-2-5354896110499078611-y" src="https://github.com/user-attachments/assets/55919a8d-b215-43d9-a6f1-70f5adcbd03f" />

