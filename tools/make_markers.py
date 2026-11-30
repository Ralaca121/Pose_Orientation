import cv2

aruco = cv2.aruco
dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)

for marker_id in (0, 1):
    if hasattr(aruco, "generateImageMarker"):
        img = aruco.generateImageMarker(dictionary, marker_id, 700)
    else:
        img = aruco.drawMarker(dictionary, marker_id, 700)
    img = cv2.copyMakeBorder(img, 100, 100, 100, 100,
                             cv2.BORDER_CONSTANT, value=255)
    cv2.imwrite(f"marker_{marker_id}.png", img)
    print(f"saved marker_{marker_id}.png")