import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
#from pathlib import Path

"""
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_DIR = os.path.join(BASE_DIR, "train_images")
TEST_DIR = os.path.join(BASE_DIR, "test_images")
REF_DIR = os.path.join(BASE_DIR, "reference_images")
"""

#"""
def token_searching(image):
    """
    image_path = os.path.join(TEST_DIR, image)
    if not os.path.exists(image_path):
        print(f"Error : the image '{image}' doesn't exist")
        return
    """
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

        #debug
        """
        img_bgr = cv2.imread(str(image_path))
        
        # On dessine le point (en rouge BGR : 0, 0, 255)
        cv2.circle(img_bgr, (cx, cy), 50, (0, 0, 255), -1) 


        # Ligne verticale X = 2950 (Limite J2/J3)
        cv2.line(img_bgr, (2950, 0), (2950, 1800), (255, 255, 0), 10)
        # Ligne verticale X = 1000 (Limite J4/J1)
        cv2.line(img_bgr, (1000, 750), (1000, 2662), (255, 255, 0), 10)
        # Ligne horizontale Y = 750 (Limite J3/J4)
        cv2.line(img_bgr, (0, 750), (2950, 750), (255, 255, 0), 10)
        # Ligne horizontale Y = 1800 (Limite J2/J1)
        cv2.line(img_bgr, (1000, 1800), (4000, 1800), (255, 255, 0), 10)
        
        # Conversion pour l'affichage Matplotlib
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        
        plt.figure(figsize=(10, 8))
        plt.imshow(img_rgb)
        plt.title(f"Barycentre détecté : ({cx}, {cy})")
        plt.axis('off')
        plt.show()
        #"""
        return active_player
    else:
        print("No token detected")
        return None

#"""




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

    # debug
    """
    plt.imshow(thresh, cmap='gray')
    plt.title("Visualisation du Threshold (Noir et Blanc)")
    plt.show()
    #"""
    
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

    # debug
    """
    plt.imshow(masque, cmap='gray')
    plt.title("Visualisation du Masque Jaune (Debug)")
    plt.show()
    #"""

    contours, hierarchy = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if contours is None or hierarchy is None:
        return None

    hierarchy = hierarchy[0]
    best_circle = None
    max_compacity = 0
    # debug
    # best_area = 0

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

            #debug
            #print(f"Forme {i} - Aire Nette: {net_area:.0f}, Compacité: {compacity:.3f}")

            if compacity > max_compacity:
                max_compacity = compacity
                best_circle = cnt
                #debug
                #best_area = net_area

    if best_circle is not None:
        M = cv2.moments(best_circle)
        #debug
        #print(f" Meilleure compacité : Aire Nette: {best_area:.0f}, Compacité: {compacity:.3f}")

        if M["m00"] != 0:
            center_x = int(M["m10"] / M["m00"])
            center_y = int(M["m01"] / M["m00"])
            return (center_x, center_y)

    return None