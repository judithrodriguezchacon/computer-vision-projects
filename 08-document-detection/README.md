# Document Boundary Detection

Finds the four corners of a page in a photo, the first step of a document scanner.

![Detected documents](results/public_overview.jpg)

**What I implemented:** `detect_document` in `hw08.py`. It runs Canny edge detection and a Hough line transform, sorts the lines into top, bottom, left, and right candidates, picks the outermost ones, and intersects them to get the corners. The line-intersection helper and evaluation code were provided.

**Result:** all 12 corners across the three sample photos are within 8 px of the reference corners.

**Limitation:** the position ranges are tuned for 750 x 1000 photos with the page roughly centered.

**Run it**

```bash
python evaluate.py
```

[Assignment instructions](https://ariarobotics.github.io/cv/assignments/hw08/index.html) · [Back to all projects](../README.md)
