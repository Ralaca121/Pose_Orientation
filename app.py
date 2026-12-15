import base64
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time
import uuid

import numpy as np
import streamlit as st
from streamlit_lottie import st_lottie


ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
CONFIG = ROOT / "src" / "vision_pose" / "config" / "objects.yaml"
CALIBRATION = CONFIG.parent / "calib.npz"
LOG_FILE = ROOT / "rviz.log"
PREVIEW = "--preview" in sys.argv[1:]
CALIBRATION_IMAGE_COUNT = 50
CALIBRATION_INTERVAL = 2.5

st.set_page_config(
    page_title="Pose Orientation",
    page_icon="📷",
    layout="wide",
)

if "page" not in st.session_state:
    st.session_state.page = "landing"

if "calibration_result" not in st.session_state:
    st.session_state.calibration_result = None


def navigate(page):
    # Store the selected page before rerunning the Streamlit script.
    st.session_state.page = page
    st.rerun()


def load_styles():
    # Embed the local start image so the CSS can display it without a file URL.
    css = (ROOT / "style.css").read_text(encoding="utf-8")
    start_image = base64.b64encode((ASSETS / "start.png").read_bytes()).decode("ascii")
    css = css.replace("__START_IMAGE__", f'url("data:image/png;base64,{start_image}")')
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def show_rviz_animation():
    # Load the optional Lottie animation for the RViz panel.
    path = ASSETS / "rviz.json"

    if not path.exists():
        st.info("Add `assets/rviz.json` to display the RViz animation.")
        return

    try:
        animation = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        st.error(f"Could not load the Lottie animation: {error}")
        return

    st_lottie(animation, key="rviz_animation")


# Keep the launch process handle across Streamlit reruns.
@st.cache_resource
def rviz_state():
    # The cached dictionary holds the process across page reruns.
    return {"process": None}


def rviz_running():
    # A process handle alone is not enough; the launch may have exited.
    process = rviz_state()["process"]
    return process is not None and process.poll() is None


def launch_rviz():
    # Start the ROS launch in the background and write its output to rviz.log.
    if PREVIEW:
        st.info("Preview mode: ROS and RViz were not started.")
        return

    if rviz_running():
        st.warning("RViz is already running.")
        return

    if not CALIBRATION.exists():
        st.error(f"Run calibration first; {CALIBRATION} is missing.")
        return

    command = [
        "ros2",
        "launch",
        "vision_pose",
        "pose_demo.launch.py",
        f"config_file:={CONFIG}",
    ]

    try:
        with LOG_FILE.open("a", encoding="utf-8") as log:
            # A separate process group lets Stop RViz signal the ROS launch tree.
            process = subprocess.Popen(
                command,
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

        rviz_state()["process"] = process
        time.sleep(2)

        if process.poll() is not None:
            st.error(f"ROS launch exited early. Check {LOG_FILE}.")
        else:
            st.info(f"ROS launch is running. Check {LOG_FILE} for node errors.")
    except OSError as error:
        st.error(f"Could not start ROS: {error}")


def stop_rviz():
    # Signal the launch process group so its ROS children can shut down too.
    if PREVIEW:
        st.info("Preview mode: no ROS process was started.")
        return

    process = rviz_state()["process"]

    if process is None or process.poll() is not None:
        st.info("RViz is not running.")
        return

    try:
        os.killpg(process.pid, signal.SIGINT)
        st.info("Stop signal sent to ROS and RViz.")
    except ProcessLookupError:
        st.info("ROS and RViz have already stopped.")
    except OSError as error:
        st.error(f"Could not stop ROS: {error}")


@st.dialog("Camera calibration")
def calibration_popup():
    # Capture checkerboard images, calculate intrinsics and show the result.
    if st.session_state.calibration_result is None:
        st.write(
            "Use a flat, well-lit checkerboard and keep all inner corners "
            "visible throughout capture."
        )
        st.markdown(
            "1. Hold the board in front of the camera, with no glare or blur.\n"
            "2. Slowly move it across the frame and vary its distance.\n"
            "3. Tilt it gently left, right, up and down. Pause briefly at "
            "different angles while the images are captured."
        )
        st.caption(
            f"{CALIBRATION_IMAGE_COUNT} images are captured "
            f"{CALIBRATION_INTERVAL} seconds apart. "
            "Use the same camera and resolution for calibration and operation."
        )
        st.subheader("Checkerboard measurements")
        st.caption("Count the inner corner intersections, not the squares.")
        left, right = st.columns(2)
        with left:
            cols = st.number_input("Inner corners across", min_value=2, value=9)
        with right:
            rows = st.number_input("Inner corners down", min_value=2, value=6)
        square_size = st.number_input(
            "Square side length in metres",
            min_value=0.001,
            value=0.025,
            format="%.3f",
        )

        if rviz_running():
            st.warning("Stop RViz before calibrating so it releases the camera.")
            return

        if PREVIEW:
            st.info("Preview mode: no camera is opened and no calibration file is saved.")

        if not st.button(
            "Preview calibration" if PREVIEW else "Start capture",
            type="primary",
            use_container_width=True,
        ):
            return

        if PREVIEW:
            st.session_state.calibration_result = {"preview": True}
            st.rerun(scope="fragment")

        message = st.empty()
        progress = st.progress(0, text="Preparing calibration...")
        temporary_calibration = None

        def run_command(command, capture_progress=False):
            # Retain command output so it can be shown if calibration fails.
            lines = []

            with subprocess.Popen(
                command,
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            ) as process:
                for line in process.stdout:
                    lines.append(line)

                    if capture_progress:
                        # capture_images.py reports progress as [current/total].
                        match = re.match(r"\[(\d+)/(\d+)\]", line)
                        if match:
                            current, total = map(int, match.groups())
                            progress.progress(
                                min(80, int(current / total * 80)),
                                text=f"Capturing image {current} of {total}...",
                            )

                return_code = process.wait()

            output = "".join(lines)

            if return_code != 0:
                raise subprocess.CalledProcessError(
                    return_code,
                    command,
                    output=output,
                )

            return output

        try:
            # A fresh folder prevents old images being used in a new calibration.
            name = f"calib_{uuid.uuid4().hex[:12]}"
            image_folder = Path.home() / "dataset" / name

            descriptor, temporary_name = tempfile.mkstemp(
                prefix=".calib_",
                suffix=".npz",
                dir=CALIBRATION.parent,
            )
            os.close(descriptor)
            temporary_calibration = Path(temporary_name)

            capture_command = [
                sys.executable,
                "-u",
                str(ROOT / "tools" / "capture_images.py"),
                "--name",
                name,
                "--count",
                str(CALIBRATION_IMAGE_COUNT),
                "--interval",
                str(CALIBRATION_INTERVAL),
            ]

            calibration_command = [
                sys.executable,
                "-u",
                str(ROOT / "tools" / "calibrate_camera.py"),
                str(image_folder),
                "--cols",
                str(cols),
                "--rows",
                str(rows),
                "--square",
                str(square_size),
                "--out",
                str(temporary_calibration),
            ]

            message.info(
                "Hold the checkerboard in front of the camera. "
                "Slowly move it around and tilt it at different angles, "
                "keeping the whole board visible."
            )
            progress.progress(0, text="Preparing to capture images...")
            run_command(capture_command, capture_progress=True)

            message.info(
                "Image capture is complete. You can put the board down. "
                "Please wait while calibration runs."
            )
            progress.progress(85, text="Calculating camera parameters...")
            output = run_command(calibration_command)

            # The calibration script prints the RMS error rather than saving it.
            match = re.search(
                r"RMS re-projection error:\s*([0-9.eE+-]+)",
                output,
            )
            if not match:
                raise ValueError(
                    "The calibration script did not report an RMS error."
                )

            rms = float(match.group(1))

            with np.load(temporary_calibration, allow_pickle=False) as data:
                matrix = data["K"]

                if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
                    raise ValueError("The camera matrix is invalid.")

                result = {
                    "rms": rms,
                    "fx": float(matrix[0, 0]),
                    "fy": float(matrix[1, 1]),
                    "cx": float(matrix[0, 2]),
                    "cy": float(matrix[1, 2]),
                }

            if not np.isfinite(rms):
                raise ValueError("The RMS error is invalid.")

            # Keep the previous calibration if either command fails.
            temporary_calibration.chmod(0o644)
            temporary_calibration.replace(CALIBRATION)

            message.empty()
            progress.progress(100, text="Calibration complete")
            st.session_state.calibration_result = result

        except subprocess.CalledProcessError as error:
            message.empty()
            st.session_state.calibration_result = {
                "error": (
                    f"Calibration failed with exit code {error.returncode}."
                ),
                "details": error.stdout,
            }
        except (OSError, ValueError, KeyError) as error:
            message.empty()
            st.session_state.calibration_result = {
                "error": str(error),
            }
        finally:
            if temporary_calibration is not None:
                temporary_calibration.unlink(missing_ok=True)

    result = st.session_state.calibration_result

    if result.get("preview"):
        st.success("Calibration dialog preview complete.")
        st.caption("No images were captured and no calibration file was changed.")
        if st.button("Close", type="primary"):
            st.session_state.calibration_result = None
            st.rerun()
    elif "error" in result:
        st.error(result["error"])

        if result.get("details"):
            with st.expander("Error details"):
                st.code(result["details"])

        st.write("Close this popup, check the camera, and try again.")
    else:
        st.success("Calibration complete!")
        st.caption(f"Saved to {CALIBRATION}")
        st.metric("RMS re-projection error", f'{result["rms"]:.3f} px')

        fx, fy = st.columns(2)
        fx.metric("fx", f'{result["fx"]:.2f}')
        fy.metric("fy", f'{result["fy"]:.2f}')
        cx, cy = st.columns(2)
        cx.metric("cx", f'{result["cx"]:.2f}')
        cy.metric("cy", f'{result["cy"]:.2f}')

        if st.button("Done", type="primary"):
            st.session_state.calibration_result = None
            st.rerun()


load_styles()

if st.session_state.page == "landing":
    st.markdown(
        '<h1 class="hero-title">Pose Orientation</h1>'
        '<p class="hero-subtitle">using RViz</p>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="hero-copy">Visualizing 3D object detection and pose '
        'orientation in RViz using <code>tf2</code> coordinate frames.</p>',
        unsafe_allow_html=True,
    )
    _, button_column, _ = st.columns([1.5, 1, 1.5])
    with button_column:
        if st.button("Start", key="start", use_container_width=True):
            navigate("menu")
    st.markdown(
        '<div class="hero-footer"><span>01 &nbsp; CALIBRATE</span>'
        '<span>02 &nbsp; VISUALIZE</span><span>03 &nbsp; ANALYZE</span></div>',
        unsafe_allow_html=True,
    )

elif st.session_state.page == "menu":
    if st.button("Back", key="back"):
        navigate("landing")

    st.title("Pose Orientation")
    st.write("Prepare your camera, then launch the visualization.")
    if PREVIEW:
        st.info("Preview mode is active. Camera capture and ROS launch are disabled.")

    calibration_column, rviz_column = st.columns(2, gap="large")

    with calibration_column:
        with st.container(border=True):
            video = ASSETS / "calibration.mp4"
            if video.exists():
                with st.container(key="calibration-video"):
                    video_data = base64.b64encode(video.read_bytes()).decode("ascii")
                    st.markdown(
                        '<video autoplay loop muted playsinline '
                        'aria-label="Camera calibration demonstration">'
                        f'<source src="data:video/mp4;base64,{video_data}" '
                        'type="video/mp4"></video>',
                        unsafe_allow_html=True,
                    )
            else:
                st.info("Add `assets/calibration.mp4` to show the calibration video.")
            if st.button("Calibrate camera", use_container_width=True):
                st.session_state.calibration_result = None
                calibration_popup()

    with rviz_column:
        with st.container(border=True):
            show_rviz_animation()
            launch_column, stop_column = st.columns(2)
            with launch_column:
                if st.button("Launch RViz", use_container_width=True):
                    launch_rviz()
            with stop_column:
                if st.button("Stop RViz", use_container_width=True):
                    stop_rviz()

