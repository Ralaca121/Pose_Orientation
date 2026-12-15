import math

import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from tf2_ros import TransformBroadcaster


class CircleTF(Node):
    def __init__(self):
        # Publish sample transforms at 20 Hz for testing the TF display.
        super().__init__("circle_tf_node")
        self.br = TransformBroadcaster(self)
        self.t0 = self.get_clock().now()
        self.create_timer(0.05, self.tick)  # 20 Hz

    def make(self, child, a, now):
        # Place a sample object on a circle in the camera's x-z plane.
        t = TransformStamped()
        t.header.stamp = now.to_msg()
        t.header.frame_id = "camera_optical_frame"
        t.child_frame_id = child
        t.transform.translation.x = 0.2 * math.cos(a)
        t.transform.translation.y = 0.0
        t.transform.translation.z = 0.5 + 0.2 * math.sin(a)
        t.transform.rotation.y = math.sin(a / 2)
        t.transform.rotation.w = math.cos(a / 2)
        return t

    def tick(self):
        # Move the two sample frames on opposite sides of the circle.
        now = self.get_clock().now()
        a = 0.5 * (now - self.t0).nanoseconds * 1e-9
        self.br.sendTransform([
            self.make("fake_object", a, now),
            self.make("fake_object_2", a + math.pi, now),  # opposite side
        ])


def main():
    # Start the sample publisher and clean up when interrupted.
    rclpy.init()
    node = CircleTF()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()
