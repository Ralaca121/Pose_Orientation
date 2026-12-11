# Pose_Orientation

## Phase 2 pose estimation

The Member 2 pose estimator is a separate ROS node. Run it alongside the
camera publisher and the detector; do not run the legacy `object_pose_node`
with `camera_publisher_node`, because the legacy node opens the camera itself.

The Phase 1 camera publisher already exists. Run it inside the ROS container
with `ros2 run vision_pose camera_publisher_node`; it publishes images and
calibration on `/camera/image_raw` and `/camera/camera_info`.

The estimator subscribes to `/camera/image_raw` and `/camera/camera_info` for
ArUco poses, and `/detected_objects` for markerless poses. It publishes
`bin_aruco`, `computer_aruco`, `water_bottle_markerless`, `mug_markerless`,
and `phone_markerless` transforms relative to `camera_optical_frame`.

The current checkout defines `/detected_objects` as
`pose_msgs/DetectedObjectArray`, whose entries contain `label`, `confidence`,
and pixel bounds `x_min`, `y_min`, `x_max`, `y_max`. Confirm that payload with
Member 1 before treating it as the final detector interface. Markerless XYZ
uses the measured object height and the box height; its orientation is
temporarily identity because a box alone cannot determine 3D orientation.
Keypoints are needed for markerless 6-DoF pose.

Run the estimator inside the ROS container after building the workspace:

```sh
ros2 run vision_pose pose_estimator_node
```

The estimator uses the 0.058 m ArUco side length and reads the camera
intrinsics from `/camera/camera_info`. Confirm configured physical object
dimensions before relying on markerless depth. The current calibration has
`cy` about 335 px for a 480 px image (image center 240 px); sanity-check this
offset before relying on precise pose results. The reported RMS reprojection
error is 0.343 px, but a low RMS alone does not resolve that principal-point
concern.