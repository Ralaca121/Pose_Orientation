"""Camera calibration, pose estimation, and image conversion helpers."""
import array

import cv2
import numpy as np


def load_calibration(path):
    """Load the camera matrix K (3x3) and distortion coefficients.

    Expects a .npz file saved with np.savez(path, K=K, dist=dist).
    Calibrate at the same resolution used during capture.
    """
    # OpenCV expects a 3x3 matrix and a column of distortion coefficients.
    data = np.load(path)
    K = np.asarray(data['K'], dtype=np.float64).reshape(3, 3)
    dist = np.asarray(data['dist'], dtype=np.float64).reshape(-1, 1)
    return K, dist


def rotation_matrix_to_quaternion(R):
    """3x3 rotation matrix -> quaternion (x, y, z, w), the order ROS uses."""
    # Select a numerically stable branch based on the matrix diagonal.
    R = np.asarray(R, dtype=np.float64)
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0.0:
        s = 2.0 * np.sqrt(tr + 1.0)
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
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
    q = np.array([x, y, z, w])
    q /= np.linalg.norm(q)
    if q[3] < 0:  # Choose a consistent sign for equivalent quaternions.
        q = -q
    return q


def rvec_to_quaternion(rvec):
    """OpenCV rotation vector (Rodrigues) -> quaternion (x, y, z, w)."""
    # Convert through a rotation matrix before constructing the ROS quaternion.
    R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
    return rotation_matrix_to_quaternion(R)


def rvec_to_euler_deg(rvec):
    """Rotation vector -> (roll, pitch, yaw) in degrees, for printing only."""
    # Euler angles are useful for diagnostics; TF uses quaternions instead.
    R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
    sy = np.hypot(R[0, 0], R[1, 0])
    if sy > 1e-6:
        roll = np.arctan2(R[2, 1], R[2, 2])
        pitch = np.arctan2(-R[2, 0], sy)
        yaw = np.arctan2(R[1, 0], R[0, 0])
    else:  # At gimbal lock, choose zero yaw.
        roll = np.arctan2(-R[1, 2], R[1, 1])
        pitch = np.arctan2(-R[2, 0], sy)
        yaw = 0.0
    return np.degrees([roll, pitch, yaw])


def aruco_object_points(marker_length):
    """3D corners of a square marker, centred on the marker, z = 0.

    Order matches the ArUco detector: top-left, top-right, bottom-right,
    bottom-left. This is the order SOLVEPNP_IPPE_SQUARE expects.
    """
    # The marker origin is at its centre, with half the side on either side.
    h = marker_length / 2.0
    return np.array([[-h,  h, 0.0],
                     [ h,  h, 0.0],
                     [ h, -h, 0.0],
                     [-h, -h, 0.0]], dtype=np.float64)


def reprojection_error(object_pts, image_pts, rvec, tvec, K, dist):
    """Mean distance in pixels between detected and re-projected points."""
    # Compare observed points with where the estimated pose places them.
    proj, _ = cv2.projectPoints(object_pts, rvec, tvec, K, dist)
    return float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - image_pts.reshape(-1, 2), axis=1)))


def solve_marker_pose(corners, marker_length, K, dist):
    """Pose of one ArUco marker. corners: (1,4,2) or (4,2) array from the detector."""
    # IPPE_SQUARE uses the known marker size and its four detected corners.
    obj = aruco_object_points(marker_length)
    img = np.asarray(corners, dtype=np.float64).reshape(4, 2)
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok:
        return None
    return rvec, tvec, reprojection_error(obj, img, rvec, tvec, K, dist)


def bbox_to_camera_xyz(bbox, object_height, K):
    """
    Estimate camera-frame XYZ from an axis-aligned box and object height.

    The box is (x_min, y_min, x_max, y_max) in image pixels. Object height and
    the returned position are in metres; the estimate assumes a vertical object.
    """
    # Reject invalid measurements before applying the pinhole-camera model.
    bbox = np.asarray(bbox, dtype=np.float64).reshape(4)
    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    object_height = float(object_height)
    if not np.all(np.isfinite(bbox)):
        raise ValueError('Bounding box coordinates must be finite')
    if not np.isfinite(object_height) or object_height <= 0:
        raise ValueError('Object height must be finite and positive')
    if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
        raise ValueError('Bounding box must have positive width and height')
    if not np.all(np.isfinite(K)) or K[0, 0] <= 0 or K[1, 1] <= 0:
        raise ValueError('Camera intrinsics must have finite positive focal lengths')

    u = (bbox[0] + bbox[2]) / 2.0
    v = (bbox[1] + bbox[3]) / 2.0
    # Estimate depth from the apparent height, then back-project the box centre.
    z = K[1, 1] * object_height / (bbox[3] - bbox[1])
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    return np.array([x, y, z], dtype=np.float64)


def solve_keypoint_pose(model_pts, image_pts, kpt_conf, K, dist,
                        min_conf=0.5, min_points=4):
    """Pose of an object from detected 2D keypoints and its 3D keypoint model.

    Model points are in metres and must follow the training-label order.
    Image points are in pixels; kpt_conf may be None. Returns rotation,
    translation, mean reprojection error in pixels, and the number of points
    used, or None if there are too few points or no valid pose.
    """
    # Pair model and image points in order and exclude missing or uncertain ones.
    model_pts = np.asarray(model_pts, dtype=np.float64).reshape(-1, 3)
    image_pts = np.asarray(image_pts, dtype=np.float64).reshape(-1, 2)
    n = min(len(model_pts), len(image_pts))
    model_pts, image_pts = model_pts[:n], image_pts[:n]

    keep = np.ones(n, dtype=bool)
    if kpt_conf is not None:
        keep &= np.asarray(kpt_conf).reshape(-1)[:n] >= min_conf
    keep &= (image_pts[:, 0] > 0) | (image_pts[:, 1] > 0)  # Exclude missing points.
    if keep.sum() < min_points:
        return None

    obj, img = model_pts[keep], image_pts[keep]
    # SQPnP provides an initial pose; LM refines it against the retained points.
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        return None
    rvec, tvec = cv2.solvePnPRefineLM(obj, img, K, dist, rvec, tvec)
    if tvec[2, 0] <= 0:  # Reject poses behind the camera.
        return None
    return rvec, tvec, reprojection_error(obj, img, rvec, tvec, K, dist), int(keep.sum())


class PoseSmoother:
    """Exponential moving average on position, normalised lerp on rotation.

    A lower alpha smooths more strongly but adds lag; 1.0 disables smoothing.
    """

    def __init__(self, alpha=0.5):
        # Initialise an independent history for one object frame.
        self.alpha = alpha
        self.t = None
        self.q = None

    def update(self, t, q):
        # Blend the new position and orientation with the previous estimate.
        t = np.asarray(t, dtype=np.float64).reshape(3)
        q = np.asarray(q, dtype=np.float64).reshape(4)
        if self.t is None:
            self.t, self.q = t, q
        else:
            if np.dot(self.q, q) < 0:  # Align quaternion signs before blending.
                q = -q
            self.t = self.alpha * t + (1 - self.alpha) * self.t
            self.q = self.alpha * q + (1 - self.alpha) * self.q
            self.q /= np.linalg.norm(self.q)
        return self.t.copy(), self.q.copy()


def fill_image_msg(msg, frame_bgr):
    """Copy an OpenCV BGR image into a sensor_msgs/Image message.

    We avoid cv_bridge on purpose: it is compiled against a specific NumPy
    version and breaks easily when pip packages (e.g. ultralytics) are added.
    """
    # ROS bgr8 messages store three bytes per pixel, with no row padding here.
    h, w = frame_bgr.shape[:2]
    msg.height = h
    msg.width = w
    msg.encoding = 'bgr8'
    msg.is_bigendian = 0
    msg.step = w * 3
    msg.data = array.array('B', np.ascontiguousarray(frame_bgr).tobytes())
    return msg
