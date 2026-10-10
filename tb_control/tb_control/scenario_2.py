import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TwistStamped
from rclpy.duration import Duration

class AccelerationController(Node):
    def __init__(self):
        super().__init__("tb_accel")

        distance = 1.0 # meters
        self.max_speed = 0.1 # meters per second
        acceleration = 0.025 # meters per second squared

        if distance <= 0 or self.max_speed <= 0 or acceleration <= 0:
            raise ValueError("Distance, maximum speed, and acceleration must be positive.")

        # Acceleration and deceleration take the same time: t = v_max / a
        ramp_seconds = self.max_speed / acceleration

        # Distance covered during each ramp: d = 0.5 * a * t²
        ramp_distance = 0.5 * acceleration * ramp_seconds ** 2

        # The rest of the distance is covered at constant speed
        cruise_distance = distance - 2 * ramp_distance

        if cruise_distance < 0:
            raise ValueError("Distance is too short to reach the maximum speed.")

        # Cruise time: t = d / v_max
        cruise_seconds = cruise_distance / self.max_speed

        # Calculate when each phase ends
        self.ramp_time = Duration(seconds=ramp_seconds)
        self.cruise_end = Duration(seconds=ramp_seconds + cruise_seconds)
        self.stop_time = Duration(seconds=2 * ramp_seconds + cruise_seconds)

        # Message type, destination topic, history depth: up to 10 messages
        self.publisher = self.create_publisher(TwistStamped, "/cmd_vel", 10)
        self.start_time = None

        # 1 update every 0.1 seconds => 10 updates each simulation second
        self.timer = self.create_timer(0.1, self.move)

    def move(self):
        now = self.get_clock().now()

        # On the first call this block runs, then it is skipped
        if self.start_time is None:
            self.start_time = now

        elapsed = now - self.start_time

        message = TwistStamped()  # New velocity message, initially zero
        message.header.stamp = now.to_msg()  # When the command was created

        if elapsed < self.ramp_time:
            # Accelerating: v = v_max * (elapsed time / ramp time)
            fraction = elapsed.nanoseconds / self.ramp_time.nanoseconds
            message.twist.linear.x = self.max_speed * fraction

        elif elapsed < self.cruise_end:
            # Cruising: keep the maximum speed
            message.twist.linear.x = self.max_speed

        elif elapsed < self.stop_time:
            # Decelerating: v = v_max * (remaining time / ramp time)
            remaining = self.stop_time.nanoseconds - elapsed.nanoseconds
            fraction = remaining / self.ramp_time.nanoseconds
            message.twist.linear.x = self.max_speed * fraction

        else:
            # After the movement is finished, stop
            message.twist.linear.x = 0.0

        self.publisher.publish(message)  # Actually sending the command

def main(args=None):
    rclpy.init(args=args)
    node = AccelerationController()

    try:
        rclpy.spin(node)  # Start processing this node's events
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == "__main__":
    main()
