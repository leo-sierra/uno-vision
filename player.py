import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

def token_searching(image):

    token = detect_form(image)
    if token:
        cx, cy = token
        active_player = "Unknown"
        if cx > 850 and cy > 1800:
            active_player = "p1"
        elif cx > 2950 and cy < 1800:
            active_player = "p2"
        elif cx < 2950 and cy < 750:
            active_player = "p3"
        elif cx < 850 and cy > 750:
            active_player = "p4"

        return active_player
    else:
        print("No token detected")
        return None



def detect_form(image_path):
    if not os.path.exists(image_path):
        print(f"Error : The file {image_path} doesn't exist")
        return None
    image = cv2.imread(str(image_path))
    
    # First we determine which backgound it is
    mean_color_bgr = cv2.mean(image)[:3]
    is_white_bg = all(c > 200 for c in mean_color_bgr)
    if is_white_bg:
        coords = black_token(image)
    else:
        coords = yellow_token(image)
    return coords


def black_token(image):
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, threshold = cv2.threshold(gray_image, 133, 255, cv2.THRESH_BINARY_INV)
    
    contours, _ = cv2.findContours(threshold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return None

    biggest_contour = max(contours, key=cv2.contourArea)
    M = cv2.moments(biggest_contour)
    if M["m00"] != 0:
        center_x = int(M["m10"] / M["m00"])
        center_y = int(M["m01"] / M["m00"])
        return (center_x, center_y)
    return None


def yellow_token(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    low_yellow = np.array([20, 100, 100])
    high_yellow = np.array([27, 255, 255])
    mask = cv2.inRange(hsv, low_yellow, high_yellow)

    contours, hierarchy = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if contours is None or hierarchy is None:
        return None

    hierarchy = hierarchy[0]
    best_circle = None
    max_compacity = 0

    for i, cnt in enumerate(contours):
        if hierarchy[i][3] == -1:
            external_area = cv2.contourArea(cnt)
            perimeter = cv2.arcLength(cnt, True)
            hole_area = 0
            child_id = hierarchy[i][2]

            while child_id != -1:
                hole_area += cv2.contourArea(contours[child_id])
                child_id = hierarchy[child_id][0]

            net_area = external_area - hole_area
            if net_area < 23000: # We noticed that the area of the token is usually between 23000 and 30000
                continue
            compacity = (4 * np.pi * net_area) / (perimeter * perimeter)


            if compacity > max_compacity:
                max_compacity = compacity
                best_circle = cnt


    if best_circle is not None:
        M = cv2.moments(best_circle)

        if M["m00"] != 0:
            center_x = int(M["m10"] / M["m00"])
            center_y = int(M["m01"] / M["m00"])
            return (center_x, center_y)

    return None