import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from geometry_msgs.msg import TransformStamped
from tf2_ros import TransformBroadcaster, StaticTransformBroadcaster
from cv_bridge import CvBridge

# Marker ID -> TF frame name. ID 0 is on the bin, ID 1 on the computer.
MARKER_FRAMES = {0: 'obj1_aruco', 1: 'obj2_aruco'}


def rotation_to_quaternion(R):
    """Convert a 3x3 rotation matrix to (x, y, z, w)."""
    trace = np.trace(R)
    if trace > 0:
        s = 0.5 / np.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (R[2, 1] - R[1, 2]) * s
        y = (R[0, 2] - R[2, 0]) * s
        z = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return x, y, z, w


class ArucoPose(Node):
    def __init__(self):
        super().__init__('aruco_pose')

        # Side of the black square in metres (measured on the printed tag).
        self.declare_parameter('marker_size', 0.15)
        # Placeholder intrinsics for 640x480. Replace with the values from
        # camera_info.yaml once the PiCamera has been calibrated.
        self.declare_parameter('fx', 500.0)
        self.declare_parameter('fy', 500.0)
        self.declare_parameter('cx', 320.0)
        self.declare_parameter('cy', 240.0)

        s = self.get_parameter('marker_size').value
        self.K = np.array([
            [self.get_parameter('fx').value, 0.0, self.get_parameter('cx').value],
            [0.0, self.get_parameter('fy').value, self.get_parameter('cy').value],
            [0.0, 0.0, 1.0]])
        self.D = np.zeros(5)  # no distortion until calibrated

        # Marker corners in the marker's own frame, in the same order
        # that detectMarkers returns them (TL, TR, BR, BL).
        h = s / 2.0
        self.obj_points = np.array([[-h, h, 0], [h, h, 0],
                                    [h, -h, 0], [-h, -h, 0]], dtype=np.float32)

        # OpenCV 4.6 ArUco API.
        self.dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        self.params = cv2.aruco.DetectorParameters_create()
        self.params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX

        self.bridge = CvBridge()
        self.tf_broadcaster = TransformBroadcaster(self)
        self.create_subscription(Image, '/camera/image_raw', self.on_image, 10)
        self.debug_pub = self.create_publisher(Image, '/aruco/debug_image', 10)

        # OpenCV poses live in the optical frame (x right, y down, z forward).
        # This fixed transform links it to camera_link (x forward, y left, z up).
        static = StaticTransformBroadcaster(self)
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = 'camera_link'
        t.child_frame_id = 'camera_optical_frame'
        t.transform.rotation.x = -0.5
        t.transform.rotation.y = 0.5
        t.transform.rotation.z = -0.5
        t.transform.rotation.w = 0.5
        static.sendTransform(t)

        self.get_logger().info(f'ArUco pose node started (marker size {s} m)')

    def on_image(self, msg):
        frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = cv2.aruco.detectMarkers(
            gray, self.dictionary, parameters=self.params)

        if ids is None:
            self.get_logger().warn('No markers visible', throttle_duration_sec=2.0)
            self.debug_pub.publish(msg)
            return

        cv2.aruco.drawDetectedMarkers(frame, corners, ids)

        for marker_corners, marker_id in zip(corners, ids.flatten()):
            frame_name = MARKER_FRAMES.get(int(marker_id))
            if frame_name is None:
                continue  # a tag we don't use

            ok, rvec, tvec = cv2.solvePnP(
                self.obj_points, marker_corners.reshape(4, 2), self.K, self.D,
                flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if not ok:
                continue

            R, _ = cv2.Rodrigues(rvec)
            qx, qy, qz, qw = rotation_to_quaternion(R)
            x, y, z = tvec.flatten()

            t = TransformStamped()
            t.header.stamp = msg.header.stamp
            t.header.frame_id = 'camera_optical_frame'
            t.child_frame_id = frame_name
            t.transform.translation.x = float(x)
            t.transform.translation.y = float(y)
            t.transform.translation.z = float(z)
            t.transform.rotation.x = float(qx)
            t.transform.rotation.y = float(qy)
            t.transform.rotation.z = float(qz)
            t.transform.rotation.w = float(qw)
            self.tf_broadcaster.sendTransform(t)

            cv2.drawFrameAxes(frame, self.K, self.D, rvec, tvec, 0.1)
            self.get_logger().info(
                f'{frame_name}: x={x:.3f} y={y:.3f} z={z:.3f} m',
                throttle_duration_sec=1.0)

        self.debug_pub.publish(self.bridge.cv2_to_imgmsg(frame, 'bgr8'))


def main():
    rclpy.init()
    rclpy.spin(ArucoPose())


if __name__ == '__main__':
    main()