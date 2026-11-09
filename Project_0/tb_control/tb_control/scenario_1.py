import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TwistStamped
from rclpy.duration import Duration

class OpenLoopController(Node):
    def __init__(self):
        super().__init__("tb_open_loop")

        distance = 1.0 # meters
        travel_seconds = 10 # seconds

        if distance <= 0 or travel_seconds <= 0:
            raise ValueError("Distance and travel time must be positive.")

        # Constant velocity: v = distance / travel time
        self.speed = distance / travel_seconds
        self.travel_time = Duration(seconds=travel_seconds)

        # Message type, destination topic, history depth: up to 10 messages
        self.publisher = self.create_publisher(TwistStamped, "/cmd_vel", 10)
        self.start_time = None

        # 1 update every 0.1 seconds => move is called 10 times each simulation second
        self.timer = self.create_timer(0.1, self.move)

    def move(self):
        now = self.get_clock().now()

        # On the first call this block runs, then it is skipped on later calls
        if self.start_time is None:
            self.start_time = now

        elapsed = now - self.start_time

        message = TwistStamped() # New velocity message, with velocities initially zero
        message.header.stamp = now.to_msg() # Filling in when the command was created

        if elapsed < self.travel_time:
            message.twist.linear.x = self.speed # Moving: keep the calculated constant speed
        else:
            message.twist.linear.x = 0.0 # After the selected travel time, stop

        self.publisher.publish(message) # Actually sending the command

def main(args=None):
    rclpy.init(args=args)
    node = OpenLoopController()

    try:
        rclpy.spin(node) # Start processing this node's events, including the timer
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == "__main__":
    main()
