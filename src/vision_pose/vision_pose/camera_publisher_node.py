from pathlib import Path

import cv2
import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image


def load_camera_info(path, frame_id):
    # Load ROS camera calibration fields from a camera-info YAML file.
    with open(path) as f:
        d = yaml.safe_load(f)
    msg = CameraInfo()
    msg.header.frame_id = frame_id
    msg.width = d["image_width"]
    msg.height = d["image_height"]
    msg.distortion_model = d["distortion_model"]
    msg.d = d["distortion_coefficients"]["data"]
    msg.k = d["camera_matrix"]["data"]
    msg.r = d["rectification_matrix"]["data"]
    msg.p = d["projection_matrix"]["data"]
    return msg


class CameraPublisher(Node):
    def __init__(self):
        # Open the camera and configure the image and calibration topics.
        super().__init__("camera_publisher_node")
        self.declare_parameter("device", 0)
        self.declare_parameter("width", 640)
        self.declare_parameter("height", 480)
        self.declare_parameter("fps", 30.0)
        self.declare_parameter("frame_id", "camera_optical_frame")
        default_camera_info = (
            Path(get_package_share_directory("vision_pose")) /
            "config" / "camera_info.yaml")
        self.declare_parameter(
            "camera_info_file", str(default_camera_info))

        self.frame_id = self.get_parameter("frame_id").value
        self.info = load_camera_info(
            self.get_parameter("camera_info_file").value, self.frame_id)

        # Calibration is valid only for the camera and resolution it describes.
        self.cap = cv2.VideoCapture(self.get_parameter("device").value, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.get_parameter("width").value)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.get_parameter("height").value)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            raise RuntimeError("Cannot open camera")

        self.image_pub = self.create_publisher(Image, "/camera/image_raw", 10)
        self.info_pub = self.create_publisher(CameraInfo, "/camera/camera_info", 10)
        self.create_timer(1.0 / self.get_parameter("fps").value, self.tick)

    def tick(self):
        # Publish one image with its matching camera-info timestamp.
        ok, frame = self.cap.read()
        if not ok:
            self.get_logger().warn("Frame grab failed")
            return
        stamp = self.get_clock().now().to_msg()
        img = Image()
        img.header.stamp = stamp
        img.header.frame_id = self.frame_id
        img.height, img.width = frame.shape[:2]
        img.encoding = "bgr8"
        img.is_bigendian = 0
        img.step = img.width * 3
        img.data = frame.tobytes()
        # Use the same timestamp for the image and its calibration.
        self.info.header.stamp = stamp
        self.image_pub.publish(img)
        self.info_pub.publish(self.info)


def main():
    # Run the publisher until interrupted and release the camera.
    rclpy.init()
    node = CameraPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.cap.release()
    node.destroy_node()
    rclpy.try_shutdown()
