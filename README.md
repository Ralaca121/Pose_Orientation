# Pose Orientation

This project implemented, is a system that is capable of performing pose estimation, orientation and object detection using ROS 2 Jazzy on a Raspberry Pi. It uses a camera to detect ArUco markers and  keypoints on objects using a pose model, and displays the annotated image and transforms in RViz.

The instructions below use the repository at
`/home/pde3802/Projects/Pose_Orientation`. Docker mounts this directory as
`/ws`: for example, the host's `src/vision_pose/config/objects.yaml` is
`/ws/src/vision_pose/config/objects.yaml` inside the container. Commands are
labelled **Pi host**, **container**, or **Colab**; run them in the specified
place.

## Project Structure
```text
Pose_Orientation/
├── .dockerignore
├── .gitignore
├── .streamlit/
│   └── config.toml
├── Dockerfile
├── README.md
├── PDE3802 Assessment2.pptx
├── app.py
├── style.css
├── start.sh
├── requirement-ui.txt
├── calib.npz
├── rviz.log
├── model_creation_code.ipynb
├── frames_2026-12-10_10.57.15.gv
├── frames_2026-12-10_10.57.15.pdf
├── marker_0.png
├── marker_1.png
├── marker_2.png
├── marker_3.png
├── marker_4.png
├── marker_5.png
├── assets/
│   ├── calibration.mp4
│   ├── rviz.json
│   └── start.png
├── models/
│   ├── test_bin.jpg
│   └── best_ncnn_model/
│       ├── metadata.yaml
│       ├── model.ncnn.bin
│       ├── model.ncnn.param
│       └── model_ncnn.py
├── src/
│   ├── pose_msgs/
│   │   ├── CMakeLists.txt
│   │   ├── package.xml
│   │   └── msg/
│   │       ├── DetectedObject.msg
│   │       └── DetectedObjectArray.msg
│   └── vision_pose/
│       ├── package.xml
│       ├── setup.cfg
│       ├── setup.py
│       ├── config/
│       │   ├── calib.npz
│       │   ├── camera_info.yaml
│       │   ├── objects.yaml
│       │   └── pose_estimator.yaml
│       ├── launch/
│       │   └── pose_demo.launch.py
│       ├── models/
│       │   └── .gitkeep
│       ├── resource/
│       │   └── vision_pose
│       ├── rviz/
│       │   └── pose_demo.rviz
│       └── vision_pose/
│           ├── __init__.py
│           ├── camera_publisher_node.py
│           ├── circle_tf_node.py
│           ├── frames_2026-12-10_10.57.15.pdf
│           ├── object_pose_node.py
│           ├── pose_estimator_node.py
│           ├── pose_utils.py
│           └── video_cam.py
└── tools/
    ├── calibrate_camera.py
    ├── capture_images.py
    ├── kp_pnp_check.py
    ├── make_markers.py
    ├── make_test_video.py
    └── npz_to_camera_info.py
```

## 1. Train and export a model in Google Colab
Run the  training notebook `model_creation_code.ipynb`
in [Google Colab](https://colab.research.google.com/)
the dataset is already linked to inside the code file. The notebook must train an Ultralytics **pose**
model, not just an object detector.

1. In Colab, choose **Runtime > Change runtime type** and select a GPU if one
   is available and you need training acceleration.
2. Click **Runtime > Run all** to run the full notebook. This installs the
   dependencies, trains the model, exports it to NCNN, and downloads
   `pose_ncnn.zip`.`

The notebook must have Ultralytics installed; follow its installation cell.
The export step may need additional dependencies and internet access. This
produces `pose_ncnn.zip` containing the contents of the NCNN model directory.
The Pi runs the exported directory, so `best.pt` is **not** required at
runtime.

## 2. Transfer the model to the Pi

Copy the downloaded ZIP to the Pi, for example using `scp` from the computer
where it was downloaded:

```sh
scp pose_ncnn.zip pde3802@<pi-address>:/home/pde3802/
```

Replace `<pi-address>` with the Pi's address. Alternatively, download the ZIP
from Drive directly onto the Pi. On the **Pi host**, extract it to a new
directory so that the working model is not overwritten:

```sh
cd /home/pde3802/Projects/Pose_Orientation
python3 -m zipfile -l /home/pde3802/pose_ncnn.zip
python3 -m zipfile -e /home/pde3802/pose_ncnn.zip models/pose_416_new
ls models/pose_416_new
```

Choose a different destination if `models/pose_416_new` already exists. The
model directory should directly contain `metadata.yaml`, `model.ncnn.param`,
and `model.ncnn.bin`. Check `metadata.yaml`: it should say `task: pose`, have
`imgsz: [416, 416]` (possibly on separate YAML lines), and have
`kpt_shape: [6, 3]` for the current configuration. Confirm the class names
and keypoint order match your dataset and object configuration.

To use the new model, edit `src/vision_pose/config/objects.yaml` on the host:

```yaml
keypoint_model:
  enabled: true
  path: /ws/models/pose_416_new/
  imgsz: 416
```

Keep the other existing `keypoint_model` settings and object points. Restart
the launch after changes. To keep using the current model, leave the path as
`/ws/models/best_ncnn_model/`; its current metadata describes a 416×416 pose
model with six keypoints. The model directory may be untracked and `.pt`
files are ignored by Git: check `git status` and transfer or back up needed
assets separately rather than assuming a clone contains them.

## 3. Check configuration and dependencies

### Camera and calibration

Edit `src/vision_pose/config/objects.yaml` on the host. The current camera
settings use `/dev/video0`, 640×480, and a requested 25 FPS. The camera must
be accessible inside the container and not already in use by another process.

The app saves successful calibrations to `src/vision_pose/config/calib.npz`.
The pose configuration points to the same file at
`/ws/src/vision_pose/config/calib.npz` inside the container. A separate
`calib.npz` may also exist at the repository root; the pose demo does not use
it with the current configuration. Use the calibration for **your camera at
the capture resolution** and back it up before recalibrating. If you change
`calib_file`, update the app's calibration path as well so both use the same
file.

ArUco marker size is in metres and should match the measured black square.
The model's 3D object points are also in metres; measure them for the actual
objects and preserve the order used in training labels. Calibration,
correspondence errors and low-confidence detections can make position or
orientation inaccurate even when an image is displayed.

### Software

The setup below assumes:

- Docker, a graphical X11 session, `xhost`, and a USB camera on the Pi host.
- A ROS 2 Jazzy image named `pde3802/ros:jazzy-vision`. Use your actual image
  name if different; see `docker images`.
- A compatible Python 3.12 environment at
  `Pose_Orientation/.vision_venv/lib/python3.12/site-packages`, containing
  Ultralytics, NCNN, CPU PyTorch, NumPy, PyYAML, and an OpenCV build with
  ArUco support. The command below accesses it through the `/ws` mount.

On this Pi, the reference environment was copied into the repository. For a
new checkout, if the compatible reference environment exists, copy it on the
**Pi host** (check that the destination does not already exist and that there
is enough disk space first):

```sh
cd /home/pde3802/Projects/Pose_Orientation
cp -a -n /home/pde3802/ros2_ws/.vision_venv .vision_venv
```

`.vision_venv` is ignored by Git and must be copied or provisioned separately.
Virtual environments are not generally relocatable: this setup uses the
copied `site-packages` through `PYTHONPATH` with the container's Python rather
than activating the copied environment or using its scripts.

The checked-in `Dockerfile` installs ROS, RViz, colcon, NumPy, OpenCV, and
PyYAML, but **does not install Ultralytics, NCNN, or PyTorch**. Building that
Dockerfile alone is not sufficient for inference. If the reference virtual
environment is unavailable, provision a compatible Python 3.12, CPU-only
inference environment in the image or another mounted location first. Avoid
blindly installing a GPU PyTorch stack on the Pi: it can consume substantial
disk space. The reference environment is separate from this repository and
is not included in a clone.

To build an image from this repository's Dockerfile, run on the **Pi host**:

```sh
cd /home/pde3802/Projects/Pose_Orientation
docker build -t pose-orientation:local .
```

You can substitute `pose-orientation:local` for the image name in the run
command below, but the resulting image still needs compatible inference
dependencies and may need additional runtime setup. The demonstrated command
uses the existing `pde3802/ros:jazzy-vision` image.

## 4. Start the Streamlit UI

On the Pi's local X11 desktop, open a **host terminal** and run:

```sh
cd /home/pde3802/Projects/Pose_Orientation
./start.sh
```

The script checks its prerequisites, temporarily authorizes host root for
X11 if needed, starts Docker, builds ROS, and starts Streamlit. Wait for
Streamlit to start, then open **http://127.0.0.1:8501** on the Pi. Calibrate
if needed, then select **Launch RViz** in the UI. Stop RViz from the UI
before recalibrating. To finish, select **Stop RViz**, then press `Ctrl+C` in
the terminal. The script revokes the X11 authorization only if it added it.
If `pose_orientation_gui` already exists, stop that session before starting a
new one; the script will not replace an existing container.

The script uses `/dev/video0`, the `pde3802/ros:jazzy-vision` image, and the
Python 3.12 inference environment described above. It also requires UI
packages in `.vision_venv/ui-site-packages`. On this Pi those packages are
already installed. To provision them once on another compatible Pi, run the
following **inside the container** with `/ws` mounted:

```sh
python3 -m pip install --no-cache-dir --target /ws/.vision_venv/ui-site-packages \
  'streamlit==1.68.0' streamlit-lottie 'numpy==1.26.4' \
  'pandas==2.2.3' 'pyarrow==19.0.1'
```

The UI dependencies are ignored by Git and persist across container removal,
but a new checkout needs its own compatible dependencies. The temporary ROS
build is recreated on every start. The UI listens only on this Pi, not on
other devices on the network.

### Manual ROS launch

These steps use the Pi's local graphical desktop. They do not describe an SSH
X11-forwarding setup.

On the **Pi host**, open a terminal on the desktop:

```sh
cd /home/pde3802/Projects/Pose_Orientation
echo "$DISPLAY"
ls /dev/video0
ls /home/pde3802/Projects/Pose_Orientation/.vision_venv/lib/python3.12/site-packages
xhost +SI:localuser:root
```

`DISPLAY` should identify the active desktop display. The `xhost` command
grants host root access to this X server; revoke it after the container exits
as shown below. Then start the container from the **same host terminal**:

```sh
docker run --rm -it --name pose_orientation_gui \
  --network host --ipc host \
  --device=/dev/video0:/dev/video0 \
  -e DISPLAY="${DISPLAY:-:0}" \
  -e QT_X11_NO_MITSHM=1 \
  -e LIBGL_ALWAYS_SOFTWARE=1 \
  -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
  -v /home/pde3802/Projects/Pose_Orientation:/ws \
  -e PYTHONPATH=/ws/.vision_venv/lib/python3.12/site-packages \
  -w /ws \
  pde3802/ros:jazzy-vision bash
```

Change both device paths if your camera is not `/dev/video0`, and update the
camera's `device` in the YAML accordingly. Software rendering can help with
graphics-driver errors, but uses CPU and may reduce performance. If a
container with this name is already running, enter it with
`docker exec -it pose_orientation_gui bash` instead; it must already have the
required mounts and camera device.

The prompt is now **inside the container**. Build and launch:

```sh
source /opt/ros/jazzy/setup.bash
colcon --log-base /tmp/pose-log build --symlink-install \
  --packages-up-to vision_pose \
  --build-base /tmp/pose-build \
  --install-base /tmp/pose-install
source /tmp/pose-install/setup.bash
ros2 launch vision_pose pose_demo.launch.py rviz:=true
```

One terminal is enough: the launch starts the camera/pose node, static
transform, and RViz. Keep it open while using the UI. Stop with `Ctrl+C`,
then run `exit` to leave the container. On the **Pi host**, revoke the X
server permission:

```sh
xhost -SI:localuser:root
```

The container uses `--rm` and the build is in `/tmp`, so the temporary build
and install disappear when the container exits. Rebuild next time. Source
files and configuration under the mounted `/ws` remain on the host. These
temporary build paths also avoid using stale or root-owned workspace build
outputs. To run without RViz, use `rviz:=false`.

## 5. Use RViz

The launch looks for `/ws/src/vision_pose/rviz/pose_demo.rviz`. If present,
it loads that layout; if missing, RViz opens with defaults. The RViz directory
may be untracked, so ensure it is present in any new checkout.

The saved layout uses fixed frame `camera_link`, an **Image** display for
`/object_pose/image`, and a **TF** display. Point the camera at a configured
marker or trained object to see the annotated image and detected frames.
Not all TF frames are enabled in the saved layout: expand the TF display's
frame list and enable any additional frames you need.

If the layout did not load, set **Global Options > Fixed Frame** to
`camera_link`, then use **Add** to add an **Image** display and set its topic
to `/object_pose/image`. Add **TF** to view coordinate frames. Save changes
through **File > Save Config As** if you want to keep a different layout.

## 6. Troubleshooting

| Problem | Checks and remedies |
| --- | --- |
| RViz says `could not connect to display` or the Qt `xcb` plugin failed | Run `echo "$DISPLAY"` and `xhost +SI:localuser:root` on the Pi's graphical host session, not in the container. Check the X11 socket mount and `DISPLAY`. An SSH session requires its own X11 forwarding setup. Run the `xhost -...` command after use. |
| RViz opens but the saved layout is missing | Check that `src/vision_pose/rviz/pose_demo.rviz` exists on the host and `/ws/src/vision_pose/rviz/pose_demo.rviz` exists in the container. The launch falls back to default RViz settings when the file is absent. |
| `No module named ultralytics`, `ncnn`, or `torch` | Check that the copied site-packages directory exists under `/ws` and check `PYTHONPATH` in the container. The packages must be compatible with the container's Python 3.12 and architecture. The Dockerfile alone does not provide inference dependencies. |
| Missing `cv2.aruco.ArucoDetector` | Check the OpenCV imported **inside** the container and use a compatible OpenCV build with ArUco support. Python packages on the host are not automatically available in Docker. |
| Model fails to load, has no keypoints, or metadata errors occur | Verify the configured `/ws/models/...` directory exists in the container and contains a pose NCNN export and its metadata. Confirm the task, class names, six-keypoint shape and 416 input size. A bounding-box-only export is not a pose model. |
| Camera fails to open or no image appears | Check the device on the host, Docker's `--device` mapping, and the YAML device number. Stop other applications or nodes using the camera. In RViz, select `/object_pose/image`; the node publishes the image when there is a subscriber. |
| Missing calibration or implausible poses | Check the container path in `calib_file`, the camera and resolution used for calibration, marker size, measured 3D points and training-label order. Do not assume a separate root calibration file is identical. |
| Package not found or stale build paths | Build and source the `/tmp/pose-install` overlay in the **current container shell**. Use `vision_pose`, not the reference workspace's `pde3802_pose`. Do not source an unrelated workspace over it. |
| Slow image or RViz | Inference runs before image publication, so model speed affects displayed FPS. Keep `imgsz: 416` for the current fixed-size export. Reduce RViz rendering load, check CPU usage and cooling, and avoid unnecessary displays. Software rendering also uses CPU. Changing camera resolution requires appropriate calibration. |
| Disk full or downloads fail | Check `df -h /` and `docker system df`; inspect unused data before removing anything. Check network and DNS on both host and container. Avoid downloading large GPU dependencies to the Pi unintentionally. |

## Other nodes

The repository also contains a separate camera-publisher and pose-estimator
pipeline. The demo above uses `object_pose_node`, which opens the camera
itself; do not run it alongside `camera_publisher_node` on the same camera.
The separate estimator consumes camera topics and `/detected_objects`
(`pose_msgs/DetectedObjectArray`); its markerless box-based orientation is
not equivalent to the demo's keypoint-based pose.

## Team Contribution

At the start of the project, we used separate branches based on our planned
division of work. As the system evolved, we changed our workflow and continued
development together on a shared branch. Both Virtuoso O and Ralaca121
contributed to the work on that branch, so the GitHub commit and contributor
statistics do not fully reflect each member's participation.

| Team member | Student number | Contribution | Contribution % | Related files |
|---|---|---|---|---|
| Odunayo Ojomo | M01090080 | Code integration; dataset capture and labelling; model training and PnP checks | 100% | [Capture images](tools/capture_images.py), [Training notebook](model_creation_code.ipynb), [PnP check](tools/kp_pnp_check.py) |
| Rayan Sedoyeka | M01015305 | UI; presentation and launcher; TF and RViz setup | 100% | [UI](app.py), [Styles](style.css), [Launcher](start.sh), [Presentation](PDE3802%20Assessment2.pptx), [ROS launch](src/vision_pose/launch/pose_demo.launch.py) |
| Both | — | Keypoint modelling, calibration, ArUco setup, debugging and Pi setup | — | [Object configuration](src/vision_pose/config/objects.yaml), [Calibration](tools/calibrate_camera.py), [Pose utilities](src/vision_pose/vision_pose/pose_utils.py), [Dockerfile](Dockerfile) |

## Assessment 2 Video
Link to Assessment 2 video: `https://drive.google.com/file/d/10M_tXrsA9WHWkj9LDy4kuzyqmd-8qowH/view?usp=sharing`
