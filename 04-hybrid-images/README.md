# Hybrid Images with the Fourier Transform

Combines the low frequencies of one portrait with the high frequencies of another. Up close you see Einstein; from far away you see Marilyn Monroe.

![Hybrid image at decreasing sizes](results/hw04_distance.png)

**What I implemented:** the centered log-magnitude spectrum, filtering in the frequency domain with the DFT and inverse DFT, and the hybrid image itself, in `hw04.py`. The Gaussian mask and plotting code were provided.

![Inputs, filtered images, and spectra](results/hw04_output.png)

**Run it**

```bash
python hw04.py --output-dir results
```

[Assignment instructions](https://ariarobotics.github.io/cv/assignments/hw04/index.html) · [Back to all projects](../README.md)
