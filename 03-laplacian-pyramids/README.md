# Laplacian Pyramids and Compression

Splits an image into detail layers at several scales, rebuilds it, and compresses it by zeroing small coefficients.

![Reconstructions at increasing thresholds](results/hw03_output.png)

**What I implemented:** building the pyramid, reconstructing the image, thresholding the detail layers, and measuring how many coefficients remain, in `hw03.py`. Loading and montage code was provided.

**Results** (3 levels)

| Threshold | Detail coefficients kept |
|---|---|
| none | 100% (maximum reconstruction error 3e-8) |
| 0.01 | 74.5% |
| 0.03 | 46.4% |
| 0.08 | 12.3% |

**Run it**

```bash
python hw03.py ../01-image-basics/my_image.png
```

[Assignment instructions](https://ariarobotics.github.io/cv/assignments/hw03/index.html) · [Back to all projects](../README.md)
