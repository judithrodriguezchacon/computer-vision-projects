"""HW11: 3D reconstruction from two views. Due Monday, November 23, 2026.

Complete the three functions below. Submit hw11.py, your two photos, and calibration.json.
Run:  python evaluate.py
      python evaluate.py --photos photos
"""
import cv2
import numpy as np


def reconstruct_sparse(image1, image2, K, dist):
    """Relative pose and sparse 3D points from two photos.

    image1, image2: BGR uint8 photos of the same size.
    K: (3, 3) intrinsic matrix.  dist: lens distortion coefficients.

    Return pts1, pts2, R, t, X:
        pts1, pts2: (N, 2) matched pixels in image1 and image2 (as given, distorted)
        R: (3, 3) and t: (3, 1) pose of camera 2 relative to camera 1, X_2 = R X_1 + t
        X: (N, 3) triangulated points in camera 1's frame; row i belongs to match i
    """
    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(image1, None)
    kp2, des2 = sift.detectAndCompute(image2, None)

    bf = cv2.BFMatcher()
    matches = bf.knnMatch(des1, des2, k=2)

    good_matches = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good_matches.append(m)

    pts1_list = []
    pts2_list = []
    for m in good_matches:
        pts1_list.append(kp1[m.queryIdx].pt)#(x, y) in image1
        pts2_list.append(kp2[m.trainIdx].pt)  

    pts1_dist = np.float32(pts1_list)
    pts2_dist = np.float32(pts2_list)

    if len(pts1_dist) < 8:
        raise ValueError("not enough matches for sparse reconstruction")

    pts1_undist = cv2.undistortPoints(pts1_dist.reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2)
    pts2_undist = cv2.undistortPoints(pts2_dist.reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2)

    E, mask = cv2.findEssentialMat(
        pts1_undist,
        pts2_undist,
        cameraMatrix=K,
        method=cv2.RANSAC,
        prob=0.999,
        threshold=1.0,)
   
    mask = mask.ravel().astype(bool)

    pts1 = pts1_dist[mask]
    pts2 = pts2_dist[mask]
    pts1_u_inliers = pts1_undist[mask]
    pts2_u_inliers = pts2_undist[mask]

    _, R, t, pose_mask = cv2.recoverPose(
        E,
        pts1_u_inliers,
        pts2_u_inliers,
        cameraMatrix=K,)
   
    pose_mask = pose_mask.ravel().astype(bool)

    pts1 = pts1[pose_mask]
    pts2 = pts2[pose_mask]
    pts1_u_inliers = pts1_u_inliers[pose_mask]
    pts2_u_inliers = pts2_u_inliers[pose_mask]

    I3x3 = np.eye(3, 3)
    zero_vec = np.zeros((3, 1))
    P1 = np.matmul(K, np.hstack((I3x3, zero_vec)))
    P2 = np.matmul(K, np.hstack((R, t)))

    trans4d_hmg = cv2.triangulatePoints(P1, P2, pts1_u_inliers.T, pts2_u_inliers.T)

    X = (trans4d_hmg[:3, :] / trans4d_hmg[3, :]).T
    return pts1, pts2, R, t, X


def rectify_pair(image1, image2, K, dist, R, t):
    """Rectify both photos using the pose R, t of camera 2 relative to camera 1.

    Return rect1, rect2, R1, R2, P1, P2, Q:
        rect1, rect2: rectified BGR uint8 images, the same size as the inputs
        R1, R2, P1, P2, Q: the outputs of cv2.stereoRectify
    """
    h, w = image1.shape[:2]
    image_size = (w, h)

    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
        cameraMatrix1=K,
        distCoeffs1=dist,
        cameraMatrix2=K,
        distCoeffs2=dist,
        imageSize=image_size,
        R=R,
        T=t,
        flags=cv2.CALIB_ZERO_DISPARITY,
        alpha=0,
    )

    map1x, map1y = cv2.initUndistortRectifyMap(
        cameraMatrix=K,
        distCoeffs=dist,
        R=R1,
        newCameraMatrix=P1,
        size=image_size,
        m1type=cv2.CV_32FC1
    )

    map2x, map2y = cv2.initUndistortRectifyMap(
        cameraMatrix=K,
        distCoeffs=dist,
        R=R2,
        newCameraMatrix=P2,
        size=image_size,
        m1type=cv2.CV_32FC1
    )

    rect1 = cv2.remap(image1, map1x, map1y, interpolation=cv2.INTER_LINEAR)
    rect2 = cv2.remap(image2, map2x, map2y, interpolation=cv2.INTER_LINEAR)

    return rect1, rect2, R1, R2, P1, P2, Q


def reconstruct_dense(rect1, rect2, Q):
    """Disparity and dense 3D points from a rectified pair.

    Return disparity, valid, points:
        disparity: (H, W) float32 disparity in pixels
        valid: (H, W) Boolean, True where the 3D point is usable (finite, positive depth)
        points: (H, W, 3) 3D points in rectified camera 1's frame
    """
    gray1 = cv2.cvtColor(rect1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(rect2, cv2.COLOR_BGR2GRAY)

    min_disp = 0
    num_disp = 16 * 12
    block_size = 5

    stereo = cv2.StereoSGBM_create(
        minDisparity=min_disp,
        numDisparities=num_disp,
        blockSize=block_size,
        P1=8 * 3 * block_size ** 2,
        P2=32 * 3 * block_size ** 2,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=32,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
    )

    raw_disparity = stereo.compute(gray1, gray2)
    disparity = raw_disparity.astype(np.float32) / 16.0

    points = cv2.reprojectImageTo3D(disparity, Q)

    valid_disp = disparity > min_disp
    finite_pts = np.isfinite(points).all(axis=2)
    positive_depth = points[:, :, 2] > 0

    valid = valid_disp & finite_pts & positive_depth


    return disparity, valid, points