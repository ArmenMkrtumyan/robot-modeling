# Robot modeling

Robots modeled in CAD, simulated in Gazebo and, for the warehouse robot, built and run for real.
Everything runs on ROS 2 Jazzy and Gazebo Harmonic.

## [Warehouse robot](warehouse-robot/)

A mecanum-wheeled robot with a 4-DOF arm that finds coloured cubes with its cameras, picks them up and
places them on another box, fully autonomously. Designed and tested in simulation, then built on a
Hiwonder MasterPi with an NVIDIA Jetson Nano.

**[Video of the real robot](https://youtu.be/h9McEsA5OzU)** ·
**[Video of the simulation](https://youtu.be/g3yeAbre09k)**

![The mission step by step, seen by a webcam in the room](warehouse-robot/figures/mission_sequence.jpg)

- Real robot: two cubes picked and placed in one autonomous run, each confirmed by the stereo camera.
- Simulation: both boxes stored within 1 cm of their slot centres.
- Kinematics: DH model, URDF and Gazebo agree within 0.007 mm.

## [Port train](port-train/)

A locomotive with three wagons, LiDAR and cameras in a simulated container port. It can be driven from
the keyboard or drive itself to a goal: 0.25 m from the target after a route of about 28 m.

![Green LiDAR returns around the train in RViz](port-train/images/rviz_lidar.png)

## Contributors

Both projects were built together by Armen Mkrtumyan, Mubarak Babalola and Philip Huang.
