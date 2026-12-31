# Basic Development Course

## Linux Basics {#linux-basics}

Begin with directory navigation, SSH, device files, and service status. Practice `pwd`, `ls -l`, `ip -br addr`, and `systemctl status` while the robot is powered down. Identify which computer your shell is connected to before copying a command from a lesson.

## Python Basics {#python-basics}

Use the Nano's installed `python3`. Learn to pass command-line arguments, handle an exception, and put hardware cleanup in `finally`. Run the included [mecanum mixer](./6.motion_control_course.md#mecanum-motion) on a saved port map as a first program. It prints values without touching hardware.

## Docker Basics {#docker-basics}

Complete the LED and camera checks on the Nano host first. If a later project uses containers, select a base image compatible with the installed Jetson Linux release. Grant access to the specific camera or serial device the container needs and keep hardware ownership with a single process.

## ROS 2 Basics {#ros-2-basics}

The bench examples use the Python SDK directly. If you later wrap the controller in ROS 2, choose a ROS distribution and install method compatible with your host or container. Use separate nodes for image processing and motion, and define a stop behavior when a command becomes stale.

## Jetson and Expansion Board {#jetson-and-expansion-board}

Review the [Jetson header](./1.getting_ready.md#jetson-nano) and [controller wiring](./1.getting_ready.md#power-on). UART carries commands to the Model A. The camera uses USB or CSI and the glowing sonar uses I²C. Bring up one interface at a time so failures are easier to isolate.

## OpenCV Basics {#opencv-basics}

Start with a saved image, then add the camera. Practice color-space conversion, threshold masks, contours, and image coordinates before introducing movement. The [vision chapter](./9.ai_vision_project_course.md) covers the same sequence on the Jetson.

### Sources

- [Hiwonder Basic Development index](https://wiki.hiwonder.com/projects/MasterPi/en/latest/docs/general_basic_courses.html)
- [NVIDIA Jetson Linux R32 documentation](https://developer.nvidia.com/embedded/linux-tegra-r3276)
- [ROS 2 installation guide](https://docs.ros.org/en/rolling/Installation.html)
- [OpenCV tutorials](https://docs.opencv.org/4.x/d9/df8/tutorial_root.html)
