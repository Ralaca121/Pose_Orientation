#!/usr/bin/env bash
set -e

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
IMAGE="pde3802/ros:jazzy-vision"
CONTAINER="pose_orientation_gui"

for command in docker xhost; do
    if ! command -v "$command" >/dev/null 2>&1; then
        echo "Error: $command is required on the Pi host." >&2
        exit 1
    fi
done

if [ -z "${DISPLAY:-}" ]; then
    echo "Error: DISPLAY is not set. Run this from the Pi's graphical desktop." >&2
    exit 1
fi
if [[ ! "$DISPLAY" =~ ^:([0-9]+)(\.[0-9]+)?$ ]]; then
    echo "Error: DISPLAY=$DISPLAY is not a local X11 display." >&2
    exit 1
fi
if [ ! -S "/tmp/.X11-unix/X${BASH_REMATCH[1]}" ]; then
    echo "Error: no X11 socket found for DISPLAY=$DISPLAY. Use the Pi's local X11 desktop." >&2
    exit 1
fi
if [ ! -c /dev/video0 ]; then
    echo "Error: /dev/video0 is unavailable. Connect the camera before starting." >&2
    exit 1
fi
if [ ! -f "$ROOT/.vision_venv/lib/python3.12/site-packages/ultralytics/__init__.py" ] ||
   [ ! -f "$ROOT/.vision_venv/ui-site-packages/streamlit/__init__.py" ]; then
    echo "Error: Python dependencies are missing. See the UI setup in README.md." >&2
    exit 1
fi
if ! docker info >/dev/null 2>&1; then
    echo "Error: cannot access Docker. Check that Docker is running and your user has access." >&2
    exit 1
fi
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "Error: Docker image $IMAGE is missing. See README.md." >&2
    exit 1
fi
if docker container inspect "$CONTAINER" >/dev/null 2>&1; then
    echo "Error: container $CONTAINER already exists. Stop the existing session before starting another." >&2
    exit 1
fi

if ! xhost_access="$(xhost)"; then
    echo "Error: cannot access the X11 display. Run this on the Pi's graphical desktop." >&2
    exit 1
fi
added_xhost=0
cleanup() {
    # Preserve access that was already granted before this script ran.
    if [ "$added_xhost" -eq 1 ]; then
        if ! xhost -SI:localuser:root >/dev/null; then
            echo "Warning: could not revoke X11 access for root." >&2
        fi
    fi
}
trap cleanup EXIT

if ! printf '%s\n' "$xhost_access" | grep -Fxq 'SI:localuser:root'; then
    xhost +SI:localuser:root
    added_xhost=1
fi

echo "Building ROS packages; this may take a few minutes."
echo "When Streamlit is ready, open http://127.0.0.1:8501 on this Pi."
docker run --rm -it --name "$CONTAINER" \
    --network host --ipc host \
    --device=/dev/video0:/dev/video0 \
    -e DISPLAY="$DISPLAY" \
    -e QT_X11_NO_MITSHM=1 \
    -e LIBGL_ALWAYS_SOFTWARE=1 \
    -e STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
    -v "$ROOT:/ws" \
    -w /ws \
    "$IMAGE" bash -c '
        set -e
        source /opt/ros/jazzy/setup.bash
        # The container is temporary; the mounted Python packages persist on the host.
        export PYTHONPATH="/ws/.vision_venv/lib/python3.12/site-packages:/ws/.vision_venv/ui-site-packages${PYTHONPATH:+:$PYTHONPATH}"
        python3 -c "import cv2, numpy, pandas, pyarrow, streamlit, streamlit_lottie, ultralytics, ncnn; assert hasattr(cv2.aruco, \"ArucoDetector\"), \"OpenCV ArUco support is missing\""
        colcon --log-base /tmp/pose-log build --symlink-install \
            --packages-up-to vision_pose \
            --build-base /tmp/pose-build --install-base /tmp/pose-install
        source /tmp/pose-install/setup.bash
        exec python3 -m streamlit run app.py \
            --global.developmentMode=false \
            --server.address=127.0.0.1 --server.port=8501
    '
