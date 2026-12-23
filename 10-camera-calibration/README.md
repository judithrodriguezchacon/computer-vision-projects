# Camera Simulation and Calibration

Simulates how a pinhole camera projects 3D points, then calibrates a real phone camera from checkerboard photos I took.

![Detected checkerboards](results/calibration/overview.jpg)

**What I implemented:** 3D-to-pixel projection in NumPy, checkerboard corner detection with sub-pixel refinement, and camera calibration, in `hw10.py`. The evaluation code was provided.

**Results**
- All 6 projection checks pass, including a comparison with `cv2.projectPoints`.
- The board was found in all 14 photos.
- RMS reprojection error: 0.37 px.

The estimated camera parameters are in [`calibration.json`](calibration.json).

**Run it**

```bash
python evaluate.py projection
python evaluate.py calibration photos
```

[Assignment instructions](https://ariarobotics.github.io/cv/assignments/hw10/index.html) · [Back to all projects](../README.md)
