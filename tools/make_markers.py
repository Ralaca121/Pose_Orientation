import cv2

aruco = cv2.aruco
dictionary = aruco.getPredefinedDictionary(aruco.DICT_5X5_100)

for marker_id in range(6):
    # OpenCV renamed this marker-generation function in newer releases.
    if hasattr(aruco, "generateImageMarker"):
        img = aruco.generateImageMarker(dictionary, marker_id, 700)
    else:
        img = aruco.drawMarker(dictionary, marker_id, 700)
    # Leave a white margin so the black marker edge remains distinguishable.
    img = cv2.copyMakeBorder(img, 100, 100, 100, 100,
                             cv2.BORDER_CONSTANT, value=255)
    cv2.imwrite(f"marker_{marker_id}.png", img)
    print(f"saved marker_{marker_id}.png")