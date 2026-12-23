"""HW09: detect and track one moving animal using optical flow.

Submit only this file. Use the course cv Conda environment.
Allowed flow methods: cv2.calcOpticalFlowPyrLK,
cv2.calcOpticalFlowFarneback, or DISOpticalFlow_create(...).calc(...).
You may add helpers here. Keep experiments and file I/O out of the function.
"""
import cv2
import numpy as np


def track_animal(frames):
    """Return one [x, y, width, height] box for each input frame.

    frames: tuple of BGR uint8 arrays, each shaped (685, 1280, 3),
            in chronological order at 10 frames per second.
            Do not modify the supplied arrays; copy them if needed.
    returns: real numeric NumPy array of shape (len(frames), 4).
             Coordinates refer to the supplied image, not a resized image.
             Use [nan, nan, nan, nan] for a missing detection.

    No initial box is supplied. Use one algorithm and parameter policy for
    every clip. You may keep an estimate when the animal briefly stops.
    """
    boxes = np.full((len(frames), 4), np.nan, dtype=float)
    num_frames = len(frames)

    if num_frames == 0:
        return boxes
    img_h, img_w = frames[0].shape[:2]
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]

    last_box = None  #tracking animal loc across frames

    for i in range(num_frames):
        curr_gray = grays[i]
        if i > 0:
            ref_gray = grays[i - 1]
        elif num_frames > 1:
            ref_gray = grays[1]  # Backward flow for frame 0
        else:
            ref_gray = None
        if ref_gray is None:
            continue

        flow = cv2.calcOpticalFlowFarneback( #ferneback
            prev=ref_gray,
            next=curr_gray,
            flow=None,
            pyr_scale=0.5,
            levels=3,
            winsize=13,
            iterations=3,
            poly_n=5,
            poly_sigma=1.1,
            flags=cv2.OPTFLOW_FARNEBACK_GAUSSIAN
        )

        magnitude = np.hypot(flow[..., 0], flow[..., 1])
        mag_blurred = cv2.GaussianBlur(magnitude, (7, 7), 0)
        thresh_val = max(0.8, np.percentile(mag_blurred, 90)) #thresholding (90 percentile to isolate real animal motion)

        _, motion_mask = cv2.threshold(mag_blurred, thresh_val, 255, cv2.THRESH_BINARY)
        motion_mask = motion_mask.astype(np.uint8)

        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        cleaned_mask = cv2.morphologyEx(motion_mask, cv2.MORPH_CLOSE, kernel_close)
        cleaned_mask = cv2.dilate(cleaned_mask, kernel_dilate, iterations=1)


        contours, _ = cv2.findContours(cleaned_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid_rects = []
        min_area = 50

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area >= min_area:
                bx, by, bw, bh = cv2.boundingRect(cnt)
                rect_energy = np.sum(mag_blurred[by:by+bh, bx:bx+bw])
                valid_rects.append((bx, by, bx + bw, by + bh, area, rect_energy))

        if not valid_rects:
            if last_box is not None:
                boxes[i] = last_box
            else:
                boxes[i] = [np.nan, np.nan, np.nan, np.nan]
            continue

        max_gap_x = 35
        max_gap_y = 15
        clusters = []
        visited = [False] * len(valid_rects)

        for j in range(len(valid_rects)):
            if visited[j]:
                continue
            cluster = [valid_rects[j]]
            visited[j] = True
            queue = [valid_rects[j]]
            while queue:
                curr = queue.pop(0)
                cx1, cy1, cx2, cy2, _, _ = curr

                for k in range(len(valid_rects)):
                    if visited[k]:
                        continue
                    rx1, ry1, rx2, ry2, _, _ = valid_rects[k]

                    dx = max(0, max(cx1 - rx2, rx1 - cx2))
                    dy = max(0, max(cy1 - ry2, ry1 - cy2))


                    if dx <= max_gap_x and dy <= max_gap_y:
                        visited[k] = True
                        cluster.append(valid_rects[k])
                        queue.append(valid_rects[k])


            clusters.append(cluster)

        if last_box is not None and not np.isnan(last_box[0]):
            last_cx = last_box[0] + last_box[2] / 2
            last_cy = last_box[1] + last_box[3] / 2

            def cluster_dist(cl):
                x1_c = min(r[0] for r in cl)
                y1_c = min(r[1] for r in cl)
                x2_c = max(r[2] for r in cl)
                y2_c = max(r[3] for r in cl)
                return np.hypot((x1_c + x2_c) / 2 - last_cx, (y1_c + y2_c) / 2 - last_cy)

            nearby_clusters = [cl for cl in clusters if cluster_dist(cl) < 200]
            if nearby_clusters:
                best_cluster = max(nearby_clusters, key=lambda cl: sum(r[5] for r in cl))
            else:
                boxes[i] = last_box
                continue
        else:
            ground_clusters = []
            for cl in clusters:
                min_y = min(r[1] for r in cl)
                if min_y >= 80:  # Avoid upper canopy on frame 0
                    ground_clusters.append(cl)

            if ground_clusters:
                best_cluster = max(ground_clusters, key=lambda cl: sum(r[5] for r in cl))
            else:
                best_cluster = max(clusters, key=lambda cl: sum(r[5] for r in cl))

        x1 = min(r[0] for r in best_cluster)
        y1 = min(r[1] for r in best_cluster)
        x2 = max(r[2] for r in best_cluster)
        y2 = max(r[3] for r in best_cluster)

        w_box = x2 - x1
        h_box = y2 - y1
        if h_box > 1.35 * w_box and h_box > 50:
            sub = mag_blurred[int(y1):int(y2), int(x1):int(x2)]
            if sub.size > 0:
                row_sums = np.sum(sub, axis=1)
                max_r = np.argmax(row_sums)
                # Keep rows with at least 25% of peak row motion energy
                valid_r = np.where(row_sums >= 0.25 * row_sums[max_r])[0]
                if len(valid_r) > 0:
                    y1_new = y1 + valid_r[0]
                    y2_new = y1 + valid_r[-1] + 1
                    y1, y2 = y1_new, y2_new

        margin = 2
        x1_clamped = max(0.0, float(x1 - margin))
        y1_clamped = max(0.0, float(y1 - margin))
        x2_clamped = min(float(img_w), float(x2 + margin))
        y2_clamped = min(float(img_h), float(y2 + margin))

        w = x2_clamped - x1_clamped
        h = y2_clamped - y1_clamped

        if w > 0 and h > 0:
            box = [x1_clamped, y1_clamped, w, h]
            boxes[i] = box
            last_box = box
        else:
            if last_box is not None:
                boxes[i] = last_box
            else:
                boxes[i] = [np.nan, np.nan, np.nan, np.nan]
    return boxes