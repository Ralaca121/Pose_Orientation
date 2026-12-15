"""Estimate ArUco and bbox-based object poses from separate ROS publishers."""

from ament_index_python.packages import get_package_share_directory
import cv2
from geometry_msgs.msg import TransformStamped
import numpy as np
from pose_msgs.msg import DetectedObjectArray
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import TransformBroadcaster
from vision_pose import pose_utils as pu
import yaml


class PoseEstimatorNode(Node):
    """Estimate ArUco and markerless object transforms from ROS topics."""

    def __init__(self):
        """Load configuration and subscribe to image, intrinsics, and detections."""
        # Marker sizes and object heights provide the scale for pose estimation.
        super().__init__('pose_estimator_node')
        default_config = (
            get_package_share_directory('vision_pose') +
            '/config/pose_estimator.yaml')
        self.declare_parameter('config_file', default_config)
        self.declare_parameter('min_detection_confidence', 0.0)
        config_path = self.get_parameter('config_file').value
        with open(config_path, encoding='utf-8') as config_file:
            config = yaml.safe_load(config_file)

        self.parent_frame = config.get('parent_frame', 'camera_optical_frame')
        self.marker_frames = {}
        self.marker_sizes = {}
        self.markerless_objects = {}
        for obj in config['classes'].values():
            name = str(obj['name'])
            if obj['type'] == 'aruco':
                self.marker_frames[int(obj['aruco_id'])] = name
                self.marker_sizes[name] = float(obj['marker_size_m'])
            elif obj['type'] == 'markerless':
                dimensions = np.asarray(obj['dimensions_m'], dtype=np.float64)
                if dimensions.shape != (3,) or not np.all(np.isfinite(dimensions)):
                    raise ValueError(f'Invalid dimensions for {name}')
                if np.any(dimensions <= 0):
                    raise ValueError(f'Dimensions must be positive for {name}')
                self.markerless_objects[name] = float(dimensions[1])
            else:
                raise ValueError(f'Unsupported object type for {name}: {obj["type"]}')

        dictionary_name = config.get('aruco_dictionary', 'DICT_4X4_50')
        self.aruco_dictionary = cv2.aruco.getPredefinedDictionary(
            getattr(cv2.aruco, dictionary_name))
        self.aruco_parameters = cv2.aruco.DetectorParameters_create()
        self.aruco_parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX

        self.K = None
        self.dist = None
        self._warned_principal_point = False
        self.tf_broadcaster = TransformBroadcaster(self)
        self.create_subscription(Image, '/camera/image_raw', self.on_image, 10)
        self.create_subscription(
            CameraInfo, '/camera/camera_info', self.on_camera_info, 10)
        self.create_subscription(
            DetectedObjectArray, '/detected_objects', self.on_detections, 10)
        self.get_logger().info(
            f'Pose estimator started; TF parent is {self.parent_frame}')

    def on_camera_info(self, msg):
        """Update camera calibration and flag a displaced principal point."""
        # Ignore invalid intrinsics rather than using them for subsequent poses.
        K = np.asarray(msg.k, dtype=np.float64).reshape(3, 3)
        dist = np.asarray(msg.d, dtype=np.float64).reshape(-1, 1)
        if not np.all(np.isfinite(K)) or K[0, 0] <= 0 or K[1, 1] <= 0:
            self.get_logger().error('Ignoring invalid camera intrinsics')
            return
        self.K = K
        self.dist = dist

        image_center_y = msg.height / 2.0
        cy = K[1, 2]
        if (not self._warned_principal_point and msg.height > 0 and
                abs(cy - image_center_y) > msg.height * 0.1):
            self.get_logger().warning(
                f'Camera principal point cy={cy:.1f}px differs from image '
                f'center {image_center_y:.1f}px; sanity-check calibration '
                'before relying on precise poses')
            self._warned_principal_point = True

    def make_transform(self, child_frame, position, quaternion, stamp):
        """Construct a transform relative to the configured optical frame."""
        # The supplied timestamp keeps the transform aligned with its source message.
        transform = TransformStamped()
        transform.header.stamp = stamp
        transform.header.frame_id = self.parent_frame
        transform.child_frame_id = child_frame
        transform.transform.translation.x = float(position[0])
        transform.transform.translation.y = float(position[1])
        transform.transform.translation.z = float(position[2])
        transform.transform.rotation.x = float(quaternion[0])
        transform.transform.rotation.y = float(quaternion[1])
        transform.transform.rotation.z = float(quaternion[2])
        transform.transform.rotation.w = float(quaternion[3])
        return transform

    def on_image(self, msg):
        """Detect configured ArUco markers and publish their solved poses."""
        # Marker poses require camera intrinsics before they can be solved.
        if self.K is None:
            return
        if msg.encoding != 'bgr8' or msg.step < msg.width * 3:
            self.get_logger().warning(
                f'Unsupported camera image encoding/layout: {msg.encoding}',
                throttle_duration_sec=2.0)
            return

        # Strip any row padding before reshaping the image into BGR pixels.
        rows = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
        frame = rows[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = cv2.aruco.detectMarkers(
            gray, self.aruco_dictionary, parameters=self.aruco_parameters)
        if ids is None:
            return

        transforms = []
        for marker_corners, marker_id in zip(corners, ids.flatten()):
            frame_name = self.marker_frames.get(int(marker_id))
            if frame_name is None:
                continue
            result = pu.solve_marker_pose(
                marker_corners, self.marker_sizes[frame_name], self.K, self.dist)
            if result is None:
                continue
            rvec, tvec, _ = result
            if tvec[2, 0] <= 0:
                continue
            transforms.append(self.make_transform(
                frame_name, tvec.reshape(3), pu.rvec_to_quaternion(rvec),
                msg.header.stamp))

        if transforms:
            self.tf_broadcaster.sendTransform(transforms)

    def on_detections(self, msg):
        """Publish best-confidence markerless XYZ estimates for each class."""
        # Depth depends on camera intrinsics and the configured object height.
        if self.K is None:
            self.get_logger().warning(
                'Skipping detections until camera intrinsics arrive',
                throttle_duration_sec=2.0)
            return

        min_confidence = float(
            self.get_parameter('min_detection_confidence').value)
        # Each label maps to one TF frame, so select its strongest detection.
        best_by_label = {}
        for detection in msg.objects:
            name = detection.label
            if name not in self.markerless_objects:
                continue
            confidence = float(detection.confidence)
            if not np.isfinite(confidence) or confidence < min_confidence:
                continue
            previous = best_by_label.get(name)
            if previous is None or confidence > float(previous.confidence):
                best_by_label[name] = detection

        transforms = []
        for name, detection in best_by_label.items():
            bbox = (
                detection.x_min, detection.y_min,
                detection.x_max, detection.y_max)
            try:
                position = pu.bbox_to_camera_xyz(
                    bbox, self.markerless_objects[name], self.K)
            except ValueError as error:
                self.get_logger().warning(
                    f'Skipping invalid detection for {name}: {error}',
                    throttle_duration_sec=2.0)
                continue
            # A bounding box gives position here, but not object orientation.
            transforms.append(self.make_transform(
                name, position, (0.0, 0.0, 0.0, 1.0), msg.header.stamp))

        if transforms:
            self.tf_broadcaster.sendTransform(transforms)


def main():
    """Run the pose estimator ROS node."""
    # Shut down the node cleanly when the process is interrupted.
    rclpy.init()
    node = PoseEstimatorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
