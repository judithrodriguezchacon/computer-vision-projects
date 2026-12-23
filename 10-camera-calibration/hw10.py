"""HW10: Camera simulation and calibration. Due Wednesday, November 11, 2026.

Set SQUARE_SIZE_MM and complete the four functions below.
Submit hw10.py and your photos.
Run:  python evaluate.py projection
      python evaluate.py calibration photos
"""
import cv2
import numpy as np

# TODO: side length of one square of YOUR printed or displayed checkerboard, in mm.
SQUARE_SIZE_MM = 25.4 


def project_points(X_w, K, R_c_w, t_c_w):
    """Return the pixel coordinates (u, v) of N world points, shape (N, 2).

    X_w:   (N, 3) array; row i is the world point ^wX_i.
    K:     (3, 3) intrinsic matrix.
    R_c_w: (3, 3) rotation ^cR_w from the world frame to the camera frame.
    t_c_w: (3, 1) translation ^ct_w from the world frame to the camera frame.

    Use NumPy. Do not call cv2.projectPoints in this function.
    """
    X_w = np.array(X_w, dtype=float).reshape(-1,3)
    t_c_w = np.array(t_c_w, dtype=float).reshape(3,1)
    Xc= np.matmul(R_c_w, X_w.T) + t_c_w
    x = np.matmul(K,Xc)
    uv = x[:2] / x[2]
    trans = uv.T

    return trans

def board_points(pattern_size, square_size):
    """Return the board points ^bX_i = (X, Y, 0), float32, shape (columns*rows, 3).

    pattern_size = (columns, rows) counts INNER corners, e.g., (8, 6).
    Start at (0, 0, 0) and go row by row: X increases fastest, then Y.
    Neighboring corners are square_size apart.
    """
    cols,rows= pattern_size
    y_ind,x_ind=np.mgrid[0:rows, 0:cols]
    points = np.column_stack((
        x_ind.ravel()*square_size,
        y_ind.ravel()*square_size,
        np.zeros(cols*rows)
    )).astype(np.float32)

    return points

def detect_board(image, pattern_size):
    """Return the refined corners from cv2.cornerSubPix, or None if not found.

    image: BGR uint8 photo. Do not modify it.
    Use cv2.findChessboardCorners, then refine with cv2.cornerSubPix.
    Return the refined corners as OpenCV returns them: float32, one (x, y)
    per corner, columns*rows corners in OpenCV's order.
    """
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCorners(grey,pattern_size)
    if not found: 
        return None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    window = (11, 11)   
    zeroLoc = (-1, -1)
    betterCorners = cv2.cornerSubPix(grey,corners,window,zeroLoc,criteria)
    
    
    return betterCorners


def calibrate_camera(images, pattern_size, square_size):
    """Calibrate the camera from checkerboard photos.

    images: a list of BGR uint8 photos, all the same size.
            Loop over it with `for image in images:`.
    Skip photos in which detect_board returns None.

    Return the five outputs of cv2.calibrateCamera, unchanged:
        rms, K, dist, rvecs, tvecs
    """
    objp = board_points(pattern_size,square_size)
    obj_points,img_points =[],[]
    image_size=None
    for image in images:
        image_size=(image.shape[1],image.shape[0])
        corners=detect_board(image,pattern_size)
        if corners is None:
            continue
        obj_points.append(objp)
        img_points.append(corners)

        
    return cv2.calibrateCamera(obj_points,img_points,image_size,None,None)
