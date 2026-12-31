# Appendix

## Download Examples {#download-examples}

These files are included with this wiki. Download them here or find them under `site/examples/` in the ZIP.

| File | Use |
| --- | --- |
| <a href="/examples/bench.py" download>bench.py</a> | Blink the board LEDs or run a guarded wheel or servo test through the matching vendor SDK |
| <a href="/examples/mecanum_mix.py" download>mecanum_mix.py</a> | Print a wheel pattern and convert to your measured motor port order |
| <a href="/examples/camera_check.py" download>camera_check.py</a> | Save a USB or CSI camera frame and optionally generate a Lab mask |
| <a href="/examples/action-example.json" download>action-example.json</a> | Review and edit a small arm action sequence |

## Vendor References {#vendor-references}

| Resource | Use |
| --- | --- |
| [Hiwonder MasterPi documentation](https://wiki.hiwonder.com/projects/MasterPi/en/latest/docs/1.getting_ready.html) | Stock assembly illustrations, connector orientation, and original exercises |
| [MasterPi Pi 5 files](https://drive.google.com/drive/folders/1ITE36I92D72CQ20wkGrHpR-vIw0Ro8cy) | Vendor source and images for the Pi 5 kit. Use the source for your expansion board and the Nano's own system image. |
| [Model A board introduction](https://wiki.hiwonder.com/projects/Raspberry-Pi-5-Expansion-Board/en/latest/docs/1_Raspberry_Pi_Expansion_Board_Introduction.html) | Board variants and interfaces |
| [Expansion board control lessons](https://wiki.hiwonder.com/projects/Raspberry-Pi-5-Expansion-Board/en/latest/docs/2_Expansion_Board_Control_Lesson.html) | Serial SDK, RGB, motor, and PWM examples |
| [Jetson Nano 4GB getting started](https://developer.nvidia.com/embedded/learn/get-started-jetson-nano-devkit) | Nano SD card image and first boot |
| [Jetson Linux R32.7.6](https://developer.nvidia.com/embedded/linux-tegra-r3276) | Original Nano software, hardware guides, and driver release notes |
| [Glowing ultrasonic sensor](https://wiki.hiwonder.com/projects/Glowing-Ultrasonic-Sensor/en/latest/) | Sensor and I²C reference |

## Bench Record {#bench-record}

Keep one record per physical build. Fill in the board-dependent values before running hardware examples.

| Record | Value to confirm |
| --- | --- |
| Nano carrier and installed L4T | Printed carrier model and `/etc/nv_tegra_release` output |
| Hiwonder board | Printed revision, connector variant, and SDK version |
| Power | Nano input supply and separate robot battery input |
| UART | Jetson device, board-side TX/RX/GND, logic voltage, baud, and LED test result |
| Chassis | Four wheel locations, signed port map, and stop behavior |
| Arm | PWM channel mapping, neutral, and safe pulse limits for each joint |
| Camera | Model, input device, capture mode, and calibration file |
| Sonar | Sensor revision, I²C bus and address, and distance test result |

The Nano header and Model A interfaces are documented by their manufacturers. This guide's combined hardware procedure and actuator examples require verification on your setup. Log the LED test before the first wheel test and confirm a stop after each motion pulse.

## Troubleshooting Index {#troubleshooting}

| Symptom | Start here |
| --- | --- |
| Nano fails to boot or restarts | [Charging and power-on](./1.getting_ready.md#power-on) |
| UART opens but board LEDs stay dark | [First hardware tests](./2.getting_started_with_play.md#first-hardware-tests) |
| Chassis direction is wrong | [Motor and wheel map](./6.motion_control_course.md#mecanum-motion) |
| Servo binds or moves backward | [Individual servo calibration](./7.basic_course_kinematics.md#individual-servos) |
| Black or missing camera frame | [USB and CSI capture](./9.ai_vision_project_course.md#single-color-recognition) |
| Site unavailable from a laptop | [LAN mode and HTTP binding](./11_network_configuration.md#lan-mode) |

### About this edition

An independent Jetson Nano adaptation with original text, drawings, and examples. Hiwonder's manuals and SDK are available through the vendor links above.
