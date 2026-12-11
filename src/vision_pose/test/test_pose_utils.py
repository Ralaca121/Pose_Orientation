import cv2
import numpy as np
import pytest

from vision_pose import pose_utils


def test_bbox_to_camera_xyz_uses_height_and_box_center():
    K = np.array([
        [1000.0, 0.0, 320.0],
        [0.0, 900.0, 240.0],
        [0.0, 0.0, 1.0],
    ])

    position = pose_utils.bbox_to_camera_xyz(
        (270.0, 150.0, 370.0, 330.0), 0.2, K)

    np.testing.assert_allclose(position, (0.0, 0.0, 1.0))


@pytest.mark.parametrize(
    'bbox, object_height',
    [
        ((10.0, 20.0, 10.0, 40.0), 0.2),
        ((10.0, 40.0, 30.0, 20.0), 0.2),
        ((10.0, 20.0, 30.0, 40.0), 0.0),
        ((10.0, 20.0, float('nan'), 40.0), 0.2),
    ],
)
def test_bbox_to_camera_xyz_rejects_invalid_measurements(bbox, object_height):
    K = np.eye(3)
    K[0, 0] = 100.0
    K[1, 1] = 100.0

    with pytest.raises(ValueError):
        pose_utils.bbox_to_camera_xyz(bbox, object_height, K)


def test_solve_marker_pose_recovers_synthetic_translation():
    K = np.array([
        [900.0, 0.0, 320.0],
        [0.0, 900.0, 240.0],
        [0.0, 0.0, 1.0],
    ])
    dist = np.zeros(5)
    object_points = pose_utils.aruco_object_points(0.058)
    expected_tvec = np.array([[0.1], [-0.05], [0.7]])
    image_points, _ = cv2.projectPoints(
        object_points, np.zeros((3, 1)), expected_tvec, K, dist)

    result = pose_utils.solve_marker_pose(
        image_points, 0.058, K, dist)

    assert result is not None
    _, tvec, reprojection_error = result
    np.testing.assert_allclose(tvec, expected_tvec, atol=1e-5)
    assert reprojection_error < 1e-4
