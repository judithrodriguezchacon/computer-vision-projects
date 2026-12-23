"""HW08: Document corners. Due Wednesday, October 28, 2026.

Complete detect_document. Keep intersect_lines unchanged.
Submit only hw08.py. Run: python evaluate.py
"""
import cv2
import numpy as np


def intersect_lines(line1, line2):
    """Intersect two Hough (r, theta) lines; return (x,y), or None if parallel."""
    r1, t1 = line1
    r2, t2 = line2
    matrix = np.array([[np.cos(t1), np.sin(t1)],
                       [np.cos(t2), np.sin(t2)]], dtype=float)
    if abs(np.linalg.det(matrix)) < 1e-6:
        return None
    return np.linalg.solve(matrix, np.array([r1, r2], dtype=float))


def detect_document(image):
    """Return a numeric NumPy array of four (x, y) corners, shape (4, 2).

    Input: BGR uint8 image, shape (1000, 750, 3). Do not modify it.
    Corner order is arbitrary; use original input coordinates.
    Use cv2.HoughLines and the provided intersect_lines helper.
    Return np.empty((0, 2)) if no document can be detected.
    Additional helper functions are allowed in this file.
    """

    # Preprocess the image and compute an edge image.
    greyImg = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    lowthreshold = 10
    upperthreshold = 200
    smoothImg = cv2.GaussianBlur(greyImg, (7,7), 0)
    edgeImg = cv2.Canny(smoothImg, lowthreshold, upperthreshold)

    # Call cv2.HoughLines to generate candidate boundary lines.
    lines = cv2.HoughLines(edgeImg, rho=1, theta=np.pi/180, threshold=150) #(N,1,2)
    
    # Select four distinct document boundaries from the candidates.
    top = []
    bottom = []
    left = []
    right = []
    if lines is None:
        return (np.empty((0,2)))
    for line in lines:
        rho, theta = line[0]
        if (np.pi / 6 < theta < 5 * np.pi / 6): #horizontal lnes
            #to check if it's top or bottom we evaluate where it crosses the middle point
            y = (rho - 375* np.cos(theta)) /(np.sin(theta)+1e-6) #added 1e-6 to avoid zero div
            if 50<y<480:
                top.append((rho, theta, y))
            elif 520<y < 920:  #fix choosing image border 
                bottom.append((rho, theta, y))

        else: #nonhorizontal ~ verticalish
            x = (rho- 500 * np.sin(theta))/(np.cos(theta)+1e-6) #avoid zero div 
            if 20< x< 360:
                left.append((rho, theta, x))
            elif 390 < x< 730:
                right.append((rho, theta, x))
        
    if len(top) == 0 or len(bottom) == 0 or len(left) == 0 or len(right) == 0:
        return np.empty((0, 2)) 
    best_top_tuple = min(top, key=lambda item: item[2]) #smallest y
    best_bottom_tuple = max(bottom, key=lambda item: item[2]) #largest intercept
    best_right_tuple = max(right, key=lambda item: item[2])
    best_left_tuple = min(left, key=lambda item: item[2])

    #extract coords
    best_top = (best_top_tuple[0], best_top_tuple[1])
    best_bottom = (best_bottom_tuple[0], best_bottom_tuple[1])
    best_left = (best_left_tuple[0], best_left_tuple[1])
    best_right = (best_right_tuple[0], best_right_tuple[1])


    # Call the provided intersect_lines helper to compute the four returned corners from appropriate pairs of selected lines.
    c1 = intersect_lines(best_top, best_left)
    c2 = intersect_lines(best_top, best_right)
    c3 = intersect_lines(best_bottom, best_left)
    c4 = intersect_lines(best_bottom, best_right)

    if c1 is None or c2 is None or c3 is None or c4 is None:
        return(np.empty((0,2)))
    else: 
        corners = np.array([c1,c2,c3,c4], dtype=np.float32)
        return corners



