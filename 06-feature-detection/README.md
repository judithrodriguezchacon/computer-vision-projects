# Feature Detection: Harris and SIFT

Finds distinctive points in a skyline image and compares how the detections change when the image is rotated or scaled.

![Harris corners and SIFT keypoints](results/hw06_features.png)

**What I implemented:** the Harris corner response, from smoothed gradients to the final score, and SIFT feature extraction with OpenCV, in `hw06.py`. Corner selection and plotting code was provided.

The rotated and scaled versions are in [`results/hw06_transformations.png`](results/hw06_transformations.png).

**Run it**

```bash
python hw06.py --output-dir results
```

[Assignment instructions](https://ariarobotics.github.io/cv/assignments/hw06/index.html) · [Back to all projects](../README.md)
