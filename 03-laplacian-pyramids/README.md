# Laplacian Pyramids and Compression

Splits an image into detail layers at several scales, rebuilds it, and compresses it by zeroing small coefficients.

![Reconstructions at increasing thresholds](results/hw03_output.png)

**What I implemented:** building the pyramid, reconstructing the image, thresholding the detail layers, and measuring how many coefficients remain, in `hw03.py`. Loading and montage code was provided.

**Results:** Reconstructed a 3-level Laplacian pyramid and compared exact rebuilding against magnitude thresholding on the detail layers. Keeping only coefficients above `T=0.01` retained **74%** of the coefficients with minimal visible loss, while raising the threshold to `T=0.08` dropped retention to **12%**, visibly smoothing out fine texture and background detail.

**Run it**

```bash
python hw03.py ../01-image-basics/my_image.png
```

[Assignment instructions](https://ariarobotics.github.io/cv/assignments/hw03/index.html) · [Back to all projects](../README.md)
