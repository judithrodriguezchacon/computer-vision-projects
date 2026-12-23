# Image Filtering from Scratch

2-D correlation and convolution written with explicit loops instead of a library filter, then used for blurring, Sobel edges, and sharpening.

![Filter results](results/hw02_output.png)

**What I implemented:** `correlate2d` (zero padding, same-size output), `convolve2d` (kernel flip plus correlation), and `median_filter3x3`, in `hw02.py`. The kernels, noise generator, and montage code were provided.

**Result:** correlation and convolution match exactly for the symmetric box kernel and differ for the antisymmetric Sobel kernel, as expected.

The median filter removes most of the salt-and-pepper noise while keeping edges sharper than averaging would.

**Limitation:** `correlate2d` supports square kernels only.

**Run it**

```bash
python hw02.py ../01-image-basics/my_image.png
```

[Assignment instructions](https://ariarobotics.github.io/cv/assignments/hw02/index.html) · [Back to all projects](../README.md)
