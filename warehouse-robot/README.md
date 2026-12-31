# Warehouse robot

An autonomous mobile manipulator, designed and tested in simulation and then built for real: a
Hiwonder MasterPi (mecanum base, 4-DOF arm with a two-claw gripper) controlled by an NVIDIA Jetson
Nano running ROS 2 Jazzy. The robot finds coloured cubes on one box, picks them up and places them on
another box behind it, fully autonomously.

**[Video of the real robot](https://youtu.be/h9McEsA5OzU)** ·
**[Video of the simulation](https://youtu.be/g3yeAbre09k)**

This page covers the real robot. The Gazebo simulation, the kinematics and their validation are in
[docs/simulation.md](docs/simulation.md). Both use the same `warehouse_robot` package.

## What the robot does

![The mission step by step, seen by a webcam in the room](figures/mission_sequence.jpg)

Two boxes face each other with the robot between them: the cubes on the source box ahead of the
robot, the place box behind it. For every cube, the robot:

1. Measures the source box with its stereo camera and ultrasonic sensor and squares up to it.
2. Finds the cubes on top with the stereo camera and the wrist camera, and lines up with the nearest.
3. Lowers the open gripper straight onto the cube, closes and lifts.
4. Turns around, finds the place box with the stereo camera and squares up to it.
5. Places the cube on the free place nearest to it; the stereo camera confirms the cube is there.
6. Returns to the source box for the next cube, until no cube is left.

The expected layout of the cell is given in `ros/masterpi_mission/config/room_layout.yaml`; the
sensors find the actual positions and do the final alignment.

## Hardware

| Part | Role |
| --- | --- |
| Hiwonder MasterPi chassis | Mecanum base (4 DC motors), 4-DOF arm and gripper (5 PWM servos) |
| Hiwonder expansion board | Motor and servo driver, battery voltage; serial link to the Jetson |
| Jetson Nano 4 GB (JetPack 4.3) | Runs all the robot's software |
| Wrist camera (USB) | Cube colour and position, mounted on the gripper |
| e-con STEEReoCAM stereo camera | Box distance, angle and height, and the cubes on top |
| Hiwonder ultrasonic sensor (I2C) | Distance to the box ahead |
| 2 × 18650 battery (7.4 V) | Motors and servos; the Jetson runs from a 5 V power bank |

Wiring from the Jetson's 40-pin header to the board's header, same pin number on both ends
(pins 2 and 4, 5 V, are not connected):

| Pin | Signal |
| --- | --- |
| 1 | 3.3 V |
| 3, 5 | I2C SDA, SCL (ultrasonic sensor, through the board) |
| 6, 9 | Ground |
| 8, 10 | UART TX, RX (`/dev/ttyTHS1`) |

## Software

ROS 2 Jazzy runs in a Docker container on the Jetson (`docker/`). Three ROS 2 packages:

- `masterpi_driver`: the hardware driver. It offers the same interfaces as Gazebo's controllers in
  the simulation (wheel speeds, arm trajectories, gripper, joint states), so the simulation's nodes run
  unchanged on the real robot.
- `masterpi_mission`: the sensors, perception and the mission.
- `warehouse_robot`: the robot model, the Gazebo simulation, and what the real robot shares with it: the
  mecanum drive node and the kinematics library (DH model, forward and inverse kinematics).

![The nodes and what flows between them](figures/system_diagram.png)

**Perception.** The wrist camera classifies each pixel against colour samples of the real cubes
(mean and covariance in the Lab colour space), keeps compact blobs, and places each cube by
projecting its pixel through the arm's forward kinematics onto the box top. The stereo camera uses
its factory calibration: the two images are rectified, matched with semi-global block matching
(OpenCV), and turned into 3D points, from which the nearest box face gives the box's distance,
angle and height, and the points above it give the cubes on top.

![What the wrist camera sees during the run](figures/robot_view.jpg)

**Control.** The base is driven by a proportional pose controller on the odometry, through the
mecanum inverse kinematics. At each box the heading and distance are reset from the stereo camera
and the ultrasonic sensor, and the sideways position from the cubes. The arm uses the closed-form
inverse kinematics of the arm's DH model within the servos' ±78° range, and moves the gripper
along straight lines to grasp and place.

## Files

| Path | Contents |
| --- | --- |
| `ros/masterpi_driver/` | Hardware driver node and its settings; Hiwonder's official board SDK in `hiwonder_official/` |
| `ros/masterpi_mission/` | Sensor, perception and mission nodes, launch file, mission settings and cell layout, tests |
| `ros/warehouse_robot/` | Robot model, kinematics library, mecanum drive and the Gazebo simulation |
| `docker/` | `Dockerfile` and `robot.sh` (build, start, stop) |
| `config/` | Calibration: cube colours, wrist camera lens, stereo camera |
| `tools/` | Mission launcher, calibration tools, arm reach and workspace studies (used by the tests), room webcam server |
| `scripts/` | Kinematics, validation and plotting scripts, world generator, URDF correction (see [docs/simulation.md](docs/simulation.md)) |
| `cad/` | SolidWorks-to-URDF export of the CAD assembly |
| `figures/` | Figures of the real robot and of the simulation |
| `docs/` | [Simulation guide](docs/simulation.md) and an offline [MasterPi on Jetson Nano guide](docs/masterpi-jetson-nano/README.md) |

## Setup on the Jetson

Requirements: JetPack 4.3 with the STEEReoCAM driver from e-con Systems, and Docker (included in
JetPack). Free the serial port for the board and allow the user to use Docker:

```bash
sudo systemctl disable --now nvgetty
sudo usermod -aG docker,dialout $USER     # then log out and back in
```

From this folder, copy the files to where `robot.sh` expects them, then build:

```bash
mkdir -p ~/masterpi/ws/src ~/masterpi/config
cp -r docker ~/masterpi/
cp -r ros/masterpi_driver ros/masterpi_mission ros/warehouse_robot ~/masterpi/ws/src/
cp config/*.yaml ~/masterpi/config/
cp tools/mission_args.sh ~/masterpi/
cd ~/masterpi/docker
./robot.sh image      # the Docker image
./robot.sh build      # the ROS 2 workspace
./robot.sh check      # self-test: ROS 2, both cameras, serial port
```

## Run

Set up the cell as in `room_layout.yaml` (inches): the cubes on the source box, the place box behind
the robot, the robot between them facing the cubes. Switch on the robot's battery, then:

```bash
cd ~/masterpi/docker
./robot.sh up                  # all the robot's nodes but the mission (ready in about 25 s)
~/masterpi/mission_args.sh     # the mission
./robot.sh down                # stop everything
```

Each run is logged in `~/masterpi/ws/runs/`: the mission's events, the robot's path, the arm's joint
angles and the camera images at each step.

## Tests without the robot

On any computer with ROS 2 Jazzy, from this folder:

```bash
source /opt/ros/jazzy/setup.bash
PYTHONPATH=$PWD/ros/warehouse_robot:$PWD/ros/masterpi_mission:$PYTHONPATH \
    python3 -m pytest ros/masterpi_mission/test/
```

These run the mission's decisions against a simulated cell and check the layout geometry and the
arm's reach.

## Results

| Check | Result |
| --- | --- |
| Mission | Both cubes (red and blue) picked from the source box and placed on the place box in one autonomous run of 455 s; the stereo camera confirmed each cube on the box |
| Video | [youtu.be/h9McEsA5OzU](https://youtu.be/h9McEsA5OzU) |
| Tests without the robot | 32 of 32 pass |

## Credits

`ros/masterpi_driver/masterpi_driver/hiwonder_official/` holds Hiwonder's official expansion board
SDK (`ros_robot_controller_sdk.py`), unchanged except that its Chinese comments are translated to
English. The stereo calibration is read from the STEEReoCAM's own memory (e-con Systems).
