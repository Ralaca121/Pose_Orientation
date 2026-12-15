import sys
import numpy as np
import yaml


def main(npz_path, out_path, width=640, height=480, name="pi_camera"):
    # Convert saved camera intrinsics to ROS camera-info YAML.
    data = np.load(npz_path)
    K = np.asarray(data["K"], dtype=float).reshape(3, 3)
    dist = np.asarray(data["dist"], dtype=float).ravel()
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    info = {
        "image_width": width,
        "image_height": height,
        "camera_name": name,
        "camera_matrix": {"rows": 3, "cols": 3, "data": K.ravel().tolist()},
        "distortion_model": "plumb_bob",
        "distortion_coefficients": {"rows": 1, "cols": len(dist), "data": dist.tolist()},
        # Monocular camera: identity rectification and no stereo translation.
        "rectification_matrix": {"rows": 3, "cols": 3, "data": np.eye(3).ravel().tolist()},
        "projection_matrix": {"rows": 3, "cols": 4,
                              "data": [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]},
    }
    with open(out_path, "w") as f:
        yaml.safe_dump(info, f, sort_keys=False)
    print(f"wrote {out_path}: fx={fx:.1f} fy={fy:.1f} cx={cx:.1f} cy={cy:.1f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
