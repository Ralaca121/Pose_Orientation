"""Detect object poses from a camera and publish TF frames and an annotated image.

ArUco markers and YOLO keypoints share one camera stream. Object geometry and
the parent frame are configured in objects.yaml.
"""

import cv2
import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from sensor_msgs.msg import Image
from tf2_ros import TransformBroadcaster

from vision_pose import pose_utils as pu

DEFAULT_CONFIG = '/root/ros2_ws/src/vision_pose/config/objects.yaml'


class ObjectPoseNode(Node):

    def __init__(self):
        # Configure the camera, enabled detectors and ROS outputs.
        super().__init__('object_pose_node')

        self.declare_parameter('config_file', DEFAULT_CONFIG)
        self.declare_parameter('publish_image', True)
        self.declare_parameter('image_scale', 0.5)

        cfg_path = self.get_parameter('config_file').value
        with open(cfg_path) as f:
            self.cfg = yaml.safe_load(f)
        self.get_logger().info(f'Loaded config {cfg_path}')

        self.parent_frame = self.cfg.get('parent_frame', 'camera_optical_frame')
        cam = self.cfg['camera']
        # Intrinsics and distortion must match the camera's capture resolution.
        self.K, self.dist = pu.load_calibration(cam['calib_file'])

        self.cap = cv2.VideoCapture(int(cam.get('device', 0)), cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(cam.get('width', 640)))
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(cam.get('height', 480)))
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Limit buffered frames to reduce lag.
        if not self.cap.isOpened():
            raise RuntimeError('Cannot open camera. Is another program using it? ls /dev/video*')
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.get_logger().info(f'Camera open at {w}x{h}')

        a = self.cfg.get('aruco', {}) or {}
        self.aruco_enabled = bool(a.get('enabled', True))
        if self.aruco_enabled:
            dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, a['dictionary']))
            self.aruco = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
            # The physical marker size sets the scale of its estimated pose.
            self.marker_length = float(a['marker_length_m'])
            self.marker_frames = {int(k): str(v) for k, v in a['markers'].items()}

        kp = self.cfg.get('keypoint_model', {}) or {}
        self.kp_enabled = bool(kp.get('enabled', False))
        if self.kp_enabled:
            from ultralytics import YOLO
            self.model = YOLO(kp['path'], task='pose')
            self.kp_imgsz = int(kp.get('imgsz', 416))
            self.kp_conf = float(kp.get('conf', 0.5))
            self.kpt_min_conf = float(kp.get('kpt_conf', 0.5))
            self.max_reproj = float(kp.get('max_reproj_px', 8.0))
            self.kp_objects = {}
            for cls_name, obj in kp['objects'].items():
                self.kp_objects[str(cls_name)] = {
                    'frame': str(obj.get('frame', cls_name)),
                    'points': np.array(obj['points'], dtype=np.float64),
                    'connections': obj.get('connections', [])}
            self.get_logger().info(f'Keypoint model loaded: {kp["path"]}')

        self.tf_broadcaster = TransformBroadcaster(self)
        self.image_pub = self.create_publisher(Image, 'object_pose/image', 1)
        self.alpha = float(self.cfg.get('smoothing_alpha', 1.0))
        self.smoothers = {}

        fps = float(cam.get('fps', 15))
        # This is the requested timer rate; inference can make updates slower.
        self.timer = self.create_timer(1.0 / fps, self.tick)

    def make_transform(self, child_frame, t, q, stamp):
        # TF translation uses metres; quaternion order is x, y, z, w.
        msg = TransformStamped()
        msg.header.stamp = stamp
        msg.header.frame_id = self.parent_frame
        msg.child_frame_id = child_frame
        msg.transform.translation.x = float(t[0])
        msg.transform.translation.y = float(t[1])
        msg.transform.translation.z = float(t[2])
        msg.transform.rotation.x = float(q[0])
        msg.transform.rotation.y = float(q[1])
        msg.transform.rotation.z = float(q[2])
        msg.transform.rotation.w = float(q[3])
        return msg

    def detect_aruco(self, frame, gray):
        # Estimate poses for configured markers and draw their outlines.
        found = []
        corners, ids, _ = self.aruco.detectMarkers(gray)
        if ids is None:
            return found
        cv2.aruco.drawDetectedMarkers(frame, corners, ids)
        for c, marker_id in zip(corners, ids.flatten()):
            name = self.marker_frames.get(int(marker_id))
            if name is None:
                continue
            res = pu.solve_marker_pose(c, self.marker_length, self.K, self.dist)
            if res is None:
                continue
            rvec, tvec, err = res
            found.append((name, rvec, tvec, err))
        return found

    def detect_keypoints(self, frame):
        # Estimate object poses from YOLO keypoints and annotate the image.
        found = []
        r = self.model.predict(frame, imgsz=self.kp_imgsz, conf=self.kp_conf, verbose=False)[0]
        if r.keypoints is None or r.boxes is None or len(r.boxes) == 0:
            return found
        xy = r.keypoints.xy.cpu().numpy()
        kc = None if r.keypoints.conf is None else r.keypoints.conf.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy().astype(int)
        conf = r.boxes.conf.cpu().numpy()

        # Publish one transform per class, using its most confident detection.
        best = {}
        for i in range(len(cls)):
            name = r.names[int(cls[i])]
            if name in self.kp_objects and (name not in best or conf[i] > conf[best[name]]):
                best[name] = i
        xyxy = r.boxes.xyxy.cpu().numpy()
        for name, i in best.items():
            obj = self.kp_objects[name]
            x1, y1, x2, y2 = map(int, xyxy[i])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"{name} {conf[i]:.2f}",
                (x1, max(y1 - 8, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2,
            )
            keypoints = xy[i]
            keypoint_conf = None if kc is None else kc[i]
            # Connections index the same keypoints as the configured 3D points.
            for first, second in obj['connections']:
                if (keypoint_conf is not None
                        and min(keypoint_conf[first], keypoint_conf[second]) < self.kpt_min_conf):
                    continue
                p1 = tuple(np.round(keypoints[first]).astype(int))
                p2 = tuple(np.round(keypoints[second]).astype(int))
                cv2.line(frame, p1, p2, (255, 255, 255), 1)

            for u, v in keypoints:
                cv2.circle(frame, (int(u), int(v)), 4, (0, 255, 255), -1)
            # Match 2D detections to the object's 3D points to estimate its pose.
            res = pu.solve_keypoint_pose(obj['points'], xy[i], None if kc is None else kc[i],
                                         self.K, self.dist, min_conf=self.kpt_min_conf)
            if res is None:
                continue
            rvec, tvec, err, n_used = res
            # Reject poses whose projected points are too far from the detections.
            if err > self.max_reproj:
                continue
            found.append((obj['frame'], rvec, tvec, err))
        return found

    def tick(self):
        # Process one frame and publish the accepted poses.
        ok, frame = self.cap.read()
        if not ok:
            self.get_logger().warn('No camera frame', throttle_duration_sec=2.0)
            return
        stamp = self.get_clock().now().to_msg()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        detections = []
        if self.aruco_enabled:
            detections += self.detect_aruco(frame, gray)
        if self.kp_enabled:
            detections += self.detect_keypoints(frame)

        transforms = []
        for name, rvec, tvec, err in detections:
            t = tvec.reshape(3)
            q = pu.rvec_to_quaternion(rvec)
            # Keep independent smoothing history for each object frame.
            if self.alpha < 1.0:
                sm = self.smoothers.setdefault(name, pu.PoseSmoother(self.alpha))
                t, q = sm.update(t, q)
            transforms.append(self.make_transform(name, t, q, stamp))
            # Axes show the raw pose; the published transform may be smoothed.
            cv2.drawFrameAxes(frame, self.K, self.dist, rvec, tvec, 0.03)
            cv2.putText(frame, f'{name} x={t[0]:.2f} y={t[1]:.2f} z={t[2]:.2f}m',
                        (10, 25 + 22 * len(transforms)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            self.get_logger().info(
                f'{name}: t=({t[0]:+.3f}, {t[1]:+.3f}, {t[2]:+.3f}) m  reproj={err:.1f}px',
                throttle_duration_sec=1.0)

        if transforms:
            self.tf_broadcaster.sendTransform(transforms)

        # Avoid resizing and copying the image when nobody is viewing it.
        if self.get_parameter('publish_image').value and self.image_pub.get_subscription_count() > 0:
            s = float(self.get_parameter('image_scale').value)
            small = cv2.resize(frame, None, fx=s, fy=s) if s != 1.0 else frame
            msg = Image()
            msg.header.stamp = stamp
            msg.header.frame_id = self.parent_frame
            self.image_pub.publish(pu.fill_image_msg(msg, small))

    def destroy_node(self):
        # Release the camera so calibration or another node can use it.
        self.cap.release()
        super().destroy_node()


def main():
    # Run the node until interrupted, then release its resources.
    rclpy.init()
    node = ObjectPoseNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
