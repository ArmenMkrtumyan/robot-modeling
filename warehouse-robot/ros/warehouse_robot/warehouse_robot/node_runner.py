"""Spin a ROS 2 node until it is stopped, treating Ctrl-C as a normal stop.

Ctrl-C reaches every node twice (from the terminal and forwarded by ros2 launch), and the ROS
context can be shut down in the middle of a spin or while a callback is publishing. rclpy then
raises KeyboardInterrupt, ExternalShutdownException or RCLError ("context is not valid"). None
of those is a fault, so they are not printed as tracebacks; any error while ROS is still running is.
"""

import rclpy
from rclpy.executors import ExternalShutdownException


def spin_until_stopped(node):
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:
        if rclpy.ok():
            raise                  # a real error while running
    finally:
        try:
            node.destroy_node()
            rclpy.try_shutdown()
        except Exception:          # second Ctrl-C, or ROS already shut down
            pass
        except KeyboardInterrupt:
            pass
