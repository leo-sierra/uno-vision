"""
Active player detection via marker token.

Detects the position of the marker token in the full game frame,
then maps the position to the corresponding player zone.

Background detection:
  - Grey/white table → look for black token (dark blob)
  - Complex/coloured table → look for yellow token (HSV masking)
"""

import cv2
import numpy as np
import os


def token_searching(image_path):
    """
    Detect the active player from a full game frame.

    Parameters
    ----------
    image_path : str or Path
        Path to the raw game frame image.

    Returns
    -------
    'p1' | 'p2' | 'p3' | 'p4' | None
    """
    coords = detect_form(str(image_path))
    if coords is None:
        return None

    cx, cy = coords
    if   cx > 850  and cy > 1800: return "p1"
    elif cx > 2950 and cy < 1800: return "p2"
    elif cx < 2950 and cy < 750:  return "p3"
    elif cx < 850  and cy > 750:  return "p4"
    return None


# ── Internal helpers ──────────────────────────────────────────────────────────

def detect_form(image_path):
    """Dispatch to the correct detector based on background colour."""
    if not os.path.exists(image_path):
        print(f"[player] file not found: {image_path}")
        return None

    image = cv2.imread(image_path)
    if image is None:
        return None

    mean_bgr  = cv2.mean(image)[:3]
    is_white  = all(c > 200 for c in mean_bgr)
    return black_token(image) if is_white else yellow_token(image)


def black_token(image):
    """
    Detect the dark rectangular marker token on a plain white/grey background.
    Finds the largest dark contour and returns its centroid.
    """
    gray      = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 133, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None

    biggest = max(contours, key=cv2.contourArea)
    M = cv2.moments(biggest)
    if M["m00"] == 0:
        return None
    return (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"]))


def yellow_token(image):
    """
    Detect the yellow circular marker token on a complex/coloured background.
    Finds the most circular yellow contour above a minimum area threshold.
    """
    hsv  = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([20, 100, 100]), np.array([27, 255, 255]))

    contours, hierarchy = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if not contours or hierarchy is None:
        return None

    hierarchy   = hierarchy[0]
    best        = None
    best_compact = 0

    for i, cnt in enumerate(contours):
        if hierarchy[i][3] != -1:     # skip inner contours
            continue
        ext_area = cv2.contourArea(cnt)
        perim    = cv2.arcLength(cnt, True)
        if perim == 0:
            continue

        # subtract hole area
        hole_area = 0
        child = hierarchy[i][2]
        while child != -1:
            hole_area += cv2.contourArea(contours[child])
            child      = hierarchy[child][0]

        net_area = ext_area - hole_area
        if net_area < 23000:          # token is typically 23K–30K px²
            continue

        compactness = (4 * np.pi * net_area) / (perim ** 2)
        if compactness > best_compact:
            best_compact = compactness
            best         = cnt

    if best is None:
        return None

    M = cv2.moments(best)
    if M["m00"] == 0:
        return None
    return (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"]))
