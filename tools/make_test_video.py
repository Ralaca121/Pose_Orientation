import os
import cv2
import numpy as np

W, H = 640, 480
K = np.array([[500, 0, 320], [0, 500, 240], [0, 0, 1]], float)
SIZE = 0.15  # Black marker side in metres.

img = cv2.imread('tools/marker_0.png', cv2.IMREAD_GRAYSCALE)
n = img.shape[0]
half = SIZE / 2 * n / 700  # Include the white border in the projected image size.
src = np.float32([[0, 0], [n, 0], [n, n], [0, n]])
obj = np.float32([[-half, half, 0], [half, half, 0],
                  [half, -half, 0], [-half, -half, 0]])
R0 = np.diag([1.0, -1.0, -1.0])  # Face the marker towards the camera.

os.makedirs('data', exist_ok=True)
out = cv2.VideoWriter('data/synthetic.mp4', cv2.VideoWriter_fourcc(*'mp4v'), 30, (W, H))

N = 600  # 20 seconds at 30 fps.
for i in range(N):
    t = i / N
    if 400 <= i < 460:  # Simulate the marker leaving view for two seconds.
        frame = np.full((H, W), 200, np.uint8)
    else:
        z = 0.55 + 0.25 * np.sin(2 * np.pi * t * 2)
        x = 0.05 * np.sin(2 * np.pi * t * 1.5)
        ang = np.radians(40 * np.sin(2 * np.pi * t * 3))
        Ry, _ = cv2.Rodrigues(np.array([0.0, ang, 0.0]))
        rvec, _ = cv2.Rodrigues(Ry @ R0)
        tvec = np.array([x, 0.0, z])
        pts, _ = cv2.projectPoints(obj, rvec, tvec, K, None)
        M = cv2.getPerspectiveTransform(src, pts.reshape(4, 2).astype(np.float32))
        frame = cv2.warpPerspective(img, M, (W, H), borderValue=200)
        if i % 30 == 0:
            print(f'frame {i}: true z = {z:.3f} m')
    out.write(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
out.release()