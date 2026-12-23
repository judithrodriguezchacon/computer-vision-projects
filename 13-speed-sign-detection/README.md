# Speed Sign Detection

Finds round speed-limit signs in snowy street photos using color and shape. This was a bonus assignment.

![Detected sign](results/sign2_overlay.jpg)

**What I implemented**, in `hwb01.py`:
1. **Color:** a red mask in HSV space, cleaned with morphological operations.
2. **Shape:** circle candidates from the Hough circle transform.
3. **Scoring:** each candidate is rated on how well it matches a red ring with a non-red center, and the best one is kept.

The evaluation code was provided.

**Result:** full marks for center and radius accuracy on all three sample photos.

**Run it**

```bash
python evaluate.py
```

[Assignment instructions](https://ariarobotics.github.io/cv/assignments/hwb01/index.html) · [Back to all projects](../README.md)
