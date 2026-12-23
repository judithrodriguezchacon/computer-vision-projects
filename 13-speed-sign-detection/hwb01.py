"""Bonus homework: color segmentation and circular speed-sign detection.

Complete both functions. Submit this file only. Keep any additional helpers
in this file. Do not run experiments, load files, or display figures on import.
"""
import cv2
import numpy as np


RED_HUE_LOW = 10       
RED_HUE_HIGH = 165
RED_MIN_SAT = 70
RED_MIN_VAL = 40
BAND_INNER = 0.78
OUTSIDE_OUTER = 1.18
INTERIOR = 0.55


def red_mask(image):
    """Return a uint8 mask of red pixels, shape (H, W), values 0 or 255.

    Input: BGR uint8 image. Do not modify it. Implement the color segmentation
    yourself, using Lecture 09. No supplied red-mask implementation is used.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    low_hue = cv2.inRange(hsv, (0, RED_MIN_SAT, RED_MIN_VAL),(RED_HUE_LOW, 255, 255))
    high_hue = cv2.inRange(hsv,(RED_HUE_HIGH, RED_MIN_SAT, RED_MIN_VAL),(179, 255, 255))
    mask = cv2.bitwise_or(low_hue, high_hue)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    
    
    return mask


def _fill_holes(mask):
    h, w = mask.shape
    padded = np.zeros((h + 2, w + 2), np.uint8)
    padded[1:-1, 1:-1] = mask
    flood = padded.copy()
    ff_mask = np.zeros((h + 4, w + 4), np.uint8)
    cv2.floodFill(flood, ff_mask, (0, 0), 255)
    holes = cv2.bitwise_not(flood)[1:-1, 1:-1]
    return cv2.bitwise_or(mask, holes)


def _hough_candidates(binary, min_r, max_r):
    smooth = cv2.GaussianBlur(binary, (9, 9), 2)
    found = []
    for acc_thresh in (60, 40, 25, 15):
        circles = cv2.HoughCircles(smooth, cv2.HOUGH_GRADIENT,dp=1.5,minDist=20,param1=100,param2=acc_thresh,minRadius=min_r,maxRadius=max_r,)
        if circles is not None:
            found.append(circles[0])
        if sum(len(c) for c in found) >= 15:
            break
    if not found:
        return np.empty((0, 3), np.float32)
    
    return np.vstack(found).astype(np.float32)


def _ring_fraction(mask, cx, cy, r_in, r_out, n_angles=72, n_radii=6):
    h, w = mask.shape
    angles = np.linspace(0,2 * np.pi, n_angles, endpoint=False)
    radii = np.linspace(r_in, r_out, n_radii)
    rr, aa = np.meshgrid(radii, angles)            # (n_angles, n_radii)
    xs = np.round(cx+rr * np.cos(aa)).astype(int)
    ys = np.round(cy+rr * np.sin(aa)).astype(int)
    inside= (xs>= 0) & (xs< w)&(ys >= 0)&(ys< h)
    vals = np.zeros(xs.shape, bool)
    vals[inside] = mask[ys[inside], xs[inside]]>0

    return vals.mean(), vals.any(axis=1).mean()


def _disk_fraction(mask, cx, cy, r):
    h, w = mask.shape
    x0, x1 = int(max(cx - r, 0)), int(min(cx + r + 1, w))
    y0, y1 = int(max(cy - r, 0)), int(min(cy + r + 1, h))
    if x1 <= x0 or y1 <= y0:
        return 0.0
    yy, xx = np.mgrid[y0:y1, x0:x1]
    disk = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
    return float((mask[y0:y1, x0:x1][disk] > 0).mean())


def _score(mask, cx, cy, r):
    band, coverage = _ring_fraction(mask, cx, cy, BAND_INNER * r, 0.97 * r)
    outside, _ = _ring_fraction(mask, cx, cy, 1.06 * r, OUTSIDE_OUTER * r)
    interior = _disk_fraction(mask, cx, cy, INTERIOR * r)
    return band * coverage ** 2 * (1.0 - outside) * (1.0 - interior)


def detect_sign(image):
    """Return a numeric NumPy array [center_x, center_y, radius], shape (3,).

    Input: BGR uint8 image, shape (1000, 750, 3). Do not modify it.
    Use your red_mask result and cv2.HoughCircles in the detection pipeline.
    Return original image coordinates. Target the outside of the red border.
    Return None if no circle is detected. Each graded photo contains one target.
    Additional helper functions are allowed in this file.
    """
    h, w = image.shape[:2]
    mask = red_mask(image)

    big = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, big)
    filled = _fill_holes(closed)

    min_r = 15
    max_r = min(h, w) // 2
    candidates = np.vstack([
        _hough_candidates(filled, min_r, max_r),
        _hough_candidates(closed, min_r, max_r),
    ])
    if len(candidates) == 0:
        return None

    best, best_score = None, 0.0
    for cx, cy, r in candidates:
        score = _score(closed, cx, cy, r)
        if score > best_score:
            best, best_score = (cx, cy, r), score
    if best is None:
        return None

    cx, cy, r = best
    r = min(r, cx, cy, (w - 1) - cx, (h - 1) - cy)
    if not np.isfinite([cx, cy, r]).all() or r <= 0:
        return None
    return np.array([cx, cy, r], dtype=np.float64)