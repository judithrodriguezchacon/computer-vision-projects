# Computer Vision Projects

Thirteen computer vision projects in Python, from writing image filters by hand to 3D reconstruction and neural networks. I completed them for CSCI 437, a computer vision course.

| Tracking an animal with optical flow | 3D reconstruction from two photos |
|---|---|
| ![Animal tracking](09-animal-tracking/results/tracking.gif) | ![3D reconstruction](11-3d-reconstruction/results/reconstruction.jpg) |

## Highlights

- **[3D Reconstruction](11-3d-reconstruction/):** recovers camera motion to within 0.4 degrees on the sample pair and builds a dense 3D point cloud.
- **[Animal Tracking](09-animal-tracking/):** finds and follows a raccoon in trail-camera video with no starting position.
- **[Digit Recognition](12-digit-recognition/):** a CNN with about 95,000 parameters that reaches 99.25% test accuracy.
- **[Camera Calibration](10-camera-calibration/):** calibrates my phone camera with 0.37 px reprojection error.

## All projects

| # | Project | Main techniques |
|---|---|---|
| 01 | [Image Basics](01-image-basics/) | Grayscale conversion, array indexing |
| 02 | [Image Filtering](02-image-filtering/) | Correlation, convolution, Sobel |
| 03 | [Laplacian Pyramids](03-laplacian-pyramids/) | Multi-scale images, compression |
| 04 | [Hybrid Images](04-hybrid-images/) | Fourier transform, frequency filtering |
| 05 | [Canny Edge Detection](05-canny-edge-detection/) | Gradients, non-maximum suppression, hysteresis |
| 06 | [Feature Detection](06-feature-detection/) | Harris corners, SIFT |
| 07 | [Feature Matching](07-feature-matching/) | Ratio test, mutual matching |
| 08 | [Document Detection](08-document-detection/) | Canny, Hough lines |
| 09 | [Animal Tracking](09-animal-tracking/) | Dense optical flow, motion clustering |
| 10 | [Camera Calibration](10-camera-calibration/) | Pinhole model, checkerboard calibration |
| 11 | [3D Reconstruction](11-3d-reconstruction/) | Essential matrix, triangulation, stereo |
| 12 | [Digit Recognition](12-digit-recognition/) | PyTorch, MLP, CNN, data augmentation |
| 13 | [Speed Sign Detection](13-speed-sign-detection/) | HSV segmentation, Hough circles |

## Getting started

```bash
python -m pip install -r requirements.txt
cd 08-document-detection
python evaluate.py
```

Each folder has its own README with the results and the command to run it. Accuracy figures come from the sample data supplied with each assignment.

**Tools:** Python, OpenCV, NumPy, PyTorch, Matplotlib

## Credits

The [assignments](https://ariarobotics.github.io/cv/assignments/), starter code, evaluation scripts, and most sample images come from the course and are shared with the professor's permission. Each project's README says which parts I implemented.
