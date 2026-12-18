#!/usr/bin/env python3
"""MasterPi hardware driver: the real-robot stand-in for Gazebo's ros2_control in Project 2.

Talks to the Hiwonder expansion board over the Jetson's UART with Hiwonder's official SDK
(hiwonder_official/) and offers the interfaces the Project 2 nodes used in simulation:

  wheel_controller/commands   Float64MultiArray, rad/s, FL FR RL RR    -> motor duty
  arm_controller/follow_joint_trajectory   FollowJointTrajectory action -> arm PWM servos
  gripper_controller/commands Float64MultiArray, claw angle in rad     -> gripper PWM servo
  joint_states                commanded wheel speeds and servo positions (open loop: the MasterPi
                              has no wheel encoders and no servo feedback)
  imu                         from the board, if it reports one
  battery                     BatteryState from the board's voltage reports

Safety: the wheels stop when wheel commands stop for command_timeout, when the battery is low
(latched until restart), and when the node exits. The arm and gripper ignore commands unless
arm_enabled is set.
"""
import math
import sys
import threading
import time

import rclpy
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import BatteryState, Imu, JointState
from std_msgs.msg import Float64MultiArray

from masterpi_driver.hiwonder_official.ros_robot_controller_sdk import Board

PARAMETERS = {
    "serial_device": "/dev/ttyTHS1",
    "baudrate": 1000000,
    "command_timeout": 0.5,
    "startup_beep": True,
    "wheel_joints": ["wheel_fl_joint", "wheel_fr_joint", "wheel_rl_joint", "wheel_rr_joint"],
    "wheel_motor_ports": [1, 2, 3, 4],
    "wheel_signs": [1, 1, 1, 1],
    # Duty (%) -> wheel speed (rad/s) on the floor, ascending from (0, 0); the first nonzero row is the
    # slowest the wheels turn from rest. Interpolated; extrapolated from the last two rows up to max_duty.
    "wheel_duty_table": [0.0, 100.0],
    "wheel_speed_table": [0.0, 15.0],
    "battery_reference_voltage": 0.0,   # V the table was measured at; duty scaled by it / battery (0 = off)
    "min_duty": 0.0,                    # % the slowest wheel gets: what reliably starts every motion from rest
    "max_duty": 60.0,
    "arm_enabled": False,
    "arm_joints": ["arm_joint_1", "arm_joint_2", "arm_joint_3", "arm_joint_4"],
    "arm_channels": [6, 5, 4, 3],
    "arm_zero_pulse": [1500, 1500, 1500, 1500],
    "arm_pulse_per_rad": [636.6, 636.6, 636.6, 636.6],
    "arm_min_pulse": [1000, 1000, 1000, 1000],
    "arm_max_pulse": [2000, 2000, 2000, 2000],
    "arm_start_position": [0.0, 0.0, 0.0, 0.0],
    "arm_start_duration": 2.0,
    "gripper_joints": ["left_claw_joint", "right_claw_joint"],
    "gripper_channel": 1,
    "gripper_zero_pulse": 1500,
    "gripper_pulse_per_rad": 636.6,
    "gripper_min_pulse": 1000,
    "gripper_max_pulse": 2000,
    "battery_warn_voltage": 7.0,
    "battery_stop_voltage": 6.6,
    "imu_accel_scale": 9.80665,
    "imu_gyro_scale": math.pi / 180.0,
    "imu_frame": "imu_link",
    "publish_rate": 50.0,
}


def seconds(duration):
    return duration.sec + duration.nanosec * 1e-9


class MasterPiHardware(Node):

    def __init__(self):
        super().__init__("masterpi_hw")
        for name, default in PARAMETERS.items():
            # dynamic typing: the YAML may say 60 or 60.0
            self.declare_parameter(name, default, ParameterDescriptor(dynamic_typing=True))
        c = {name: self.get_parameter(name).value for name in PARAMETERS}
        for name, value in c.items():          # rclpy may hand arrays back as array.array
            if not isinstance(value, (str, bool, int, float)):
                c[name] = list(value)
        self.c = c
        self.check_config()

        device = c["serial_device"]
        try:
            self.board = Board(device=device, baudrate=c["baudrate"], timeout=0.1)
        except Exception as e:  # serial.SerialException, PermissionError, FileNotFoundError
            raise SystemExit("cannot open the expansion board's serial port %s: %s" % (device, e))
        self.board.enable_reception()
        self.io = threading.Lock()              # one writer at a time on the serial port
        self.state = threading.Lock()           # commanded state shared between callbacks

        # wheels
        self.wheel_command, self.wheel_command_time = [0.0] * 4, None
        self.wheel_speed, self.wheel_position = [0.0] * 4, [0.0] * 4
        self.last_duty, self.last_duty_time, self.last_wheel_tick = None, 0.0, time.monotonic()
        self.stale_logged = True
        # board reports
        self.battery_voltage, self.battery_time, self.start_time = None, None, time.monotonic()
        self.low_readings, self.battery_low, self.battery_warned = 0, False, 0.0
        self.imu_seen = False
        # arm and gripper (no feedback: positions are what was last commanded)
        self.arm_segment = None                 # (start time, from, to, duration)
        self.arm_position = None
        self.gripper_angle = None

        timers = MutuallyExclusiveCallbackGroup()
        self.create_subscription(Float64MultiArray, "wheel_controller/commands", self.on_wheels, 10)
        self.create_subscription(Float64MultiArray, "gripper_controller/commands", self.on_gripper, 10)
        self.joint_pub = self.create_publisher(JointState, "joint_states", 10)
        self.imu_pub = self.create_publisher(Imu, "imu", qos_profile_sensor_data)
        self.battery_pub = self.create_publisher(BatteryState, "battery", 10)
        self.create_timer(0.02, self.wheel_tick, callback_group=timers)
        self.create_timer(0.01, self.imu_tick, callback_group=timers)
        self.create_timer(0.1, self.board_tick, callback_group=timers)
        self.create_timer(1.0 / c["publish_rate"], self.publish_joint_states, callback_group=timers)
        self.arm_server = ActionServer(self, FollowJointTrajectory, "arm_controller/follow_joint_trajectory",
                     execute_callback=self.execute_trajectory, goal_callback=self.on_goal,
                     cancel_callback=lambda goal: CancelResponse.ACCEPT,
                     callback_group=ReentrantCallbackGroup())

        self.send_duty([0.0] * 4)
        if c["startup_beep"]:
            with self.io:
                self.board.set_buzzer(1900, 0.08, 0.05, 1)
        if c["arm_enabled"]:
            self.move_arm(c["arm_start_position"], c["arm_start_duration"])
            self.get_logger().info("arm enabled: moving to the start position")
        else:
            self.get_logger().warn("arm disabled (arm_enabled: false): arm and gripper commands are ignored")
        self.get_logger().info("connected to the expansion board on %s at %d baud" % (device, c["baudrate"]))

    # ---- configuration ------------------------------------------------------------------------
    def check_config(self):
        c = self.c
        for name in ("wheel_joints", "wheel_motor_ports", "wheel_signs"):
            if len(c[name]) != 4:
                raise SystemExit("%s needs 4 entries (FL, FR, RL, RR)" % name)
        if sorted(c["wheel_motor_ports"]) != [1, 2, 3, 4]:
            raise SystemExit("wheel_motor_ports must use each of the ports 1-4 once")
        if any(s not in (-1, 1) for s in c["wheel_signs"]):
            raise SystemExit("wheel_signs must be 1 or -1")
        for name in ("arm_channels", "arm_zero_pulse", "arm_pulse_per_rad", "arm_min_pulse",
                     "arm_max_pulse", "arm_start_position"):
            if len(c[name]) != len(c["arm_joints"]):
                raise SystemExit("%s needs one entry per arm joint" % name)
        if not 0.0 < c["max_duty"] <= 100.0:
            raise SystemExit("max_duty must be in (0, 100]")

    # ---- wheels -------------------------------------------------------------------------------
    def on_wheels(self, message):
        if len(message.data) != 4:
            self.get_logger().warn("wheel command needs 4 speeds (FL, FR, RL, RR)",
                                   throttle_duration_sec=5.0)
            return
        with self.state:
            self.wheel_command, self.wheel_command_time = [float(v) for v in message.data], time.monotonic()

    def wheel_tick(self):
        c, now = self.c, time.monotonic()
        with self.state:
            fresh = self.wheel_command_time is not None and \
                now - self.wheel_command_time <= c["command_timeout"]
            speeds = list(self.wheel_command) if fresh else [0.0] * 4
            moving = any(abs(v) > 1e-6 for v in self.wheel_command)
        if not fresh and moving and not self.stale_logged:
            self.get_logger().warn("no wheel commands for %.1f s: wheels stopped" % c["command_timeout"])
            self.stale_logged = True
        if fresh:
            self.stale_logged = False
        if self.battery_low:
            speeds = [0.0] * 4

        duties, applied = [], []
        for speed, sign in zip(speeds, c["wheel_signs"]):
            duty, real = self.duty_for(abs(speed))
            applied.append(math.copysign(real, speed))
            duties.append(sign * math.copysign(duty, speed))
        if duties != self.last_duty or now - self.last_duty_time > 0.2:   # refresh at 5 Hz
            self.send_duty(duties)

        dt, self.last_wheel_tick = now - self.last_wheel_tick, now
        with self.state:
            self.wheel_speed = applied
            self.wheel_position = [p + v * dt for p, v in zip(self.wheel_position, applied)]

    def duty_for(self, speed):
        """(duty %, the wheel speed it gives) for a wheel speed >= 0 rad/s, from the measured table.
        Below the slowest speed that starts every motion from rest (min_duty, else the table's first
        row) the wheel gets that speed, not a stall; above what max_duty gives, it gets max_duty.
        The speed returned is what the wheel really does, so the odometry follows the robot."""
        c = self.c
        duty_t, speed_t = c["wheel_duty_table"], c["wheel_speed_table"]
        if speed < 0.02:
            return 0.0, 0.0
        start = max(c["min_duty"], duty_t[1])
        k = next((k for k in range(1, len(duty_t)) if start <= duty_t[k]), len(duty_t) - 1)
        slowest = speed_t[k - 1] + (speed_t[k] - speed_t[k - 1]) * (start - duty_t[k - 1]) / (duty_t[k] - duty_t[k - 1])
        speed = max(speed, slowest)
        i = next((k for k in range(1, len(speed_t)) if speed <= speed_t[k]), len(speed_t) - 1)
        s0, s1, d0, d1 = speed_t[i - 1], speed_t[i], duty_t[i - 1], duty_t[i]
        duty = d0 + (d1 - d0) * (speed - s0) / (s1 - s0)
        if duty > c["max_duty"]:
            duty = c["max_duty"]
            speed = s0 + (s1 - s0) * (duty - d0) / (d1 - d0)
        reference, battery = c["battery_reference_voltage"], self.battery_voltage
        if reference > 0 and battery:          # a fuller battery turns the same duty faster
            duty = min(c["max_duty"], duty * max(0.8, min(1.3, reference / battery)))
        return duty, speed

    def send_duty(self, duties):
        ports = self.c["wheel_motor_ports"]
        with self.io:
            self.board.set_motor_duty([[port, float(duty)] for port, duty in zip(ports, duties)])
        self.last_duty, self.last_duty_time = list(duties), time.monotonic()

    def stop_motors(self):
        try:
            self.send_duty([0.0] * 4)
        except Exception as e:  # the port may already be gone
            self.get_logger().error("could not send the stop command: %s" % e)

    # ---- board reports ------------------------------------------------------------------------
    def board_tick(self):
        c, now = self.c, time.monotonic()
        millivolts = self.board.get_battery()
        if millivolts is not None:
            self.battery_voltage, self.battery_time = millivolts / 1000.0, now
            v = self.battery_voltage
            self.low_readings = self.low_readings + 1 if v < c["battery_stop_voltage"] else 0
            if self.low_readings >= 5 and not self.battery_low:
                self.battery_low = True
                self.get_logger().error("battery at %.2f V (below %.2f V): wheels stopped until restart; "
                                        "charge the robot battery" % (v, c["battery_stop_voltage"]))
                with self.io:
                    self.board.set_buzzer(2400, 0.1, 0.1, 3)
            elif v < c["battery_warn_voltage"] and now - self.battery_warned > 30.0:
                self.get_logger().warn("battery low: %.2f V" % v)
                self.battery_warned = now
            message = BatteryState()
            message.header.stamp = self.get_clock().now().to_msg()
            message.voltage = v
            message.present = True
            message.power_supply_technology = BatteryState.POWER_SUPPLY_TECHNOLOGY_LION
            self.battery_pub.publish(message)
        last = self.battery_time or self.start_time
        if now - last > 3.0:
            self.get_logger().warn("no reports from the expansion board for %.0f s: is its power switch on, "
                                   "and are GND/TX/RX wired?" % (now - last), throttle_duration_sec=10.0)

    def imu_tick(self):
        data = self.board.get_imu()
        if data is None:
            return
        if not self.imu_seen:
            self.imu_seen = True
            self.get_logger().info("the board reports an IMU: publishing /imu")
        ax, ay, az, gx, gy, gz = data
        a, g = self.c["imu_accel_scale"], self.c["imu_gyro_scale"]
        message = Imu()
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = self.c["imu_frame"]
        message.orientation_covariance[0] = -1.0          # no orientation estimate
        message.linear_acceleration.x, message.linear_acceleration.y, message.linear_acceleration.z = \
            ax * a, ay * a, az * a
        message.angular_velocity.x, message.angular_velocity.y, message.angular_velocity.z = \
            gx * g, gy * g, gz * g
        self.imu_pub.publish(message)

    # ---- arm and gripper ----------------------------------------------------------------------
    def arm_now(self):
        """Commanded arm position now, interpolated along the current servo move."""
        with self.state:
            segment, position = self.arm_segment, self.arm_position
        if segment is None:
            return position
        start, origin, target, duration = segment
        f = min(1.0, max(0.0, (time.monotonic() - start) / duration))
        return [a + f * (b - a) for a, b in zip(origin, target)]

    def move_arm(self, target, duration):
        """Send the arm toward target (rad) over duration (s). Returns True if a limit clipped it."""
        c, clipped, positions = self.c, False, []
        for i, angle in enumerate(target):
            pulse = c["arm_zero_pulse"][i] + c["arm_pulse_per_rad"][i] * angle
            limited = min(c["arm_max_pulse"][i], max(c["arm_min_pulse"][i], pulse))
            clipped |= abs(limited - pulse) > 1.0
            positions.append([int(c["arm_channels"][i]), int(round(limited))])
        origin = self.arm_now() or list(target)
        with self.io:
            self.board.pwm_servo_set_position(max(0.02, duration), positions)
        with self.state:
            self.arm_segment = (time.monotonic(), origin, list(target), max(0.02, duration))
            self.arm_position = list(target)
        return clipped

    def on_goal(self, goal):
        if not self.c["arm_enabled"]:
            self.get_logger().error("arm trajectory rejected: the arm is disabled (arm_enabled: false)")
            return GoalResponse.REJECT
        if sorted(goal.trajectory.joint_names) != sorted(self.c["arm_joints"]):
            self.get_logger().error("arm trajectory rejected: joints %s, expected %s"
                                    % (list(goal.trajectory.joint_names), self.c["arm_joints"]))
            return GoalResponse.REJECT
        n = len(self.c["arm_joints"])
        if not goal.trajectory.points or any(len(p.positions) != n for p in goal.trajectory.points):
            self.get_logger().error("arm trajectory rejected: every point needs %d positions" % n)
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def execute_trajectory(self, handle):
        trajectory = handle.request.trajectory
        order = [list(trajectory.joint_names).index(j) for j in self.c["arm_joints"]]
        result = FollowJointTrajectory.Result()
        start, previous, clipped = time.monotonic(), 0.0, False
        for point in trajectory.points:
            t = seconds(point.time_from_start)
            clipped |= self.move_arm([point.positions[i] for i in order], t - previous)
            while True:                       # wait for this segment's end time
                if handle.is_cancel_requested:
                    self.move_arm(self.arm_now(), 0.05)   # hold where it is
                    handle.canceled()
                    result.error_string = "canceled"
                    return result
                remaining = start + t - time.monotonic()
                if remaining <= 0.0:
                    break
                time.sleep(min(remaining, 0.02))
            previous = t
        if clipped:
            self.get_logger().warn("arm trajectory reached a servo pulse limit and was clipped")
        handle.succeed()
        result.error_code = FollowJointTrajectory.Result.SUCCESSFUL
        return result

    def on_gripper(self, message):
        if not self.c["arm_enabled"]:
            self.get_logger().warn("gripper command ignored: the arm is disabled", throttle_duration_sec=10.0)
            return
        if not message.data:
            return
        c, angle = self.c, float(message.data[0])
        pulse = c["gripper_zero_pulse"] + c["gripper_pulse_per_rad"] * angle
        pulse = min(c["gripper_max_pulse"], max(c["gripper_min_pulse"], pulse))
        with self.io:
            self.board.pwm_servo_set_position(0.3, [[int(c["gripper_channel"]), int(round(pulse))]])
        with self.state:
            self.gripper_angle = angle

    # ---- joint states -------------------------------------------------------------------------
    def publish_joint_states(self):
        # build plain lists: the message's position/velocity fields are array.array once set
        with self.state:
            names = list(self.c["wheel_joints"])
            position = [float(p) for p in self.wheel_position]
            velocity = [float(v) for v in self.wheel_speed]
            gripper = self.gripper_angle
        arm = self.arm_now()
        if arm is not None:
            names += list(self.c["arm_joints"])
            position += [float(a) for a in arm]
            velocity += [0.0] * len(arm)
        if gripper is not None:
            names += list(self.c["gripper_joints"])
            position += [float(gripper)] * len(self.c["gripper_joints"])
            velocity += [0.0] * len(self.c["gripper_joints"])
        message = JointState(name=names, position=position, velocity=velocity)
        message.header.stamp = self.get_clock().now().to_msg()
        self.joint_pub.publish(message)


def main():
    rclpy.init()
    node = None
    try:
        node = MasterPiHardware()
        executor = MultiThreadedExecutor(num_threads=4)
        executor.add_node(node)
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:
        if rclpy.ok():
            raise
        # shutdown (SIGTERM from docker stop) can surface as RCLError mid-wait: a normal exit
    finally:
        if node is not None:
            node.stop_motors()
            print("[masterpi_hw] driver stopped: wheels stopped", file=sys.stderr, flush=True)
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
