# Canny Edge Detection

The main stages of the Canny edge detector, built step by step and applied to a night-time dashcam image.

![Canny stages](results/hw05_output.png)

**What I implemented:** image gradients, non-maximum suppression to thin the edges, and hysteresis thresholding with connected components, in `hw05.py`. It does not call `cv2.Canny`. The derivative kernels, interpolation helper, and plots were provided.

The effect of the smoothing and threshold settings is shown in [`results/hw05_parameters.png`](results/hw05_parameters.png).

**Run it**

```bash
python hw05.py --output-dir results
```

[Assignment instructions](https://ariarobotics.github.io/cv/assignments/hw05/index.html) · [Back to all projects](../README.md)
