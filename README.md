# Computer Vision Projects

Hi! These are the projects I made in my CSCI437: Computer Vision class at the Colorado School of Mines, instructed by Prof. Kaveh Fathian. Check out his course website! https://ariarobotics.github.io/cv/

The projects include writing image filters by hand, 3D reconstruction, and neural networks.


## Projects

| Name | Main techniques |
|---|---|
| [Image Basics](01-image-basics/) | Grayscale conversion, array indexing |
| [Image Filtering](02-image-filtering/) | Correlation, convolution, Sobel |
| [Laplacian Pyramids](03-laplacian-pyramids/) | Multi-scale images, compression |
| [Hybrid Images](04-hybrid-images/) | Fourier transform, frequency filtering |
| [Canny Edge Detection](05-canny-edge-detection/) | Gradients, non-maximum suppression, hysteresis |
| [Feature Detection](06-feature-detection/) | Harris corners, SIFT |
| [Feature Matching](07-feature-matching/) | Ratio test, mutual matching |
| [Document Detection](08-document-detection/) | Canny, Hough lines |
| [Animal Tracking](09-animal-tracking/) | Dense optical flow, motion clustering |
| [Camera Calibration](10-camera-calibration/) | Pinhole model, checkerboard calibration |
| [3D Reconstruction](11-3d-reconstruction/) | Essential matrix, triangulation, stereo |
| [Digit Recognition](12-digit-recognition/) | PyTorch, MLP, CNN, data augmentation |
| [Speed Sign Detection](13-speed-sign-detection/) | HSV segmentation, Hough circles |


My favorite projects were:
- **[3D Reconstruction](11-3d-reconstruction/):** recovers camera motion to within 0.4 degrees on the sample pair and builds a dense 3D point cloud.
- **[Animal Tracking](09-animal-tracking/):** finds and follows a raccoon in trail-camera video with no starting position.
- **[Digit Recognition](12-digit-recognition/):** a CNN with about 95,000 parameters that reaches 99.25% test accuracy.
- **[Camera Calibration](10-camera-calibration/):** calibrates my phone camera with 0.37 px reprojection error.

**Check out each project's README to learn more!** 

## Credits

The [assignments](https://ariarobotics.github.io/cv/assignments/), starter code, evaluation scripts, and most sample images come from the course and are shared with the professor's permission. Each project's README says which parts I implemented.
