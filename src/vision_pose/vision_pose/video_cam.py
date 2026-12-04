import cv2
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge


class VideoCam(Node):
    def __init__(self):
        super().__init__('video_cam')
        self.declare_parameter('video_path', '')
        path = self.get_parameter('video_path').value
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            self.get_logger().error(f'Cannot open video: {path}')
        self.bridge = CvBridge()
        self.pub = self.create_publisher(Image, '/camera/image_raw', 10)
        self.create_timer(1 / 30, self.tick)

    def tick(self):
        ok, frame = self.cap.read()
        if not ok:
            # Loop the video when it ends.
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            return
        frame = cv2.resize(frame, (640, 480))
        msg = self.bridge.cv2_to_imgmsg(frame, 'bgr8')
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'camera_optical_frame'
        self.pub.publish(msg)


def main():
    rclpy.init()
    rclpy.spin(VideoCam())


if __name__ == '__main__':
    main()