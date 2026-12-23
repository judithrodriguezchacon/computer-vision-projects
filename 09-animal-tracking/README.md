# Animal Tracking with Optical Flow

Finds and follows a raccoon in a trail-camera clip, with no starting position given.

![Tracking result](results/tracking.gif)

**What I implemented:** `track_animal` in `hw09.py`. It computes dense Farneback optical flow between frames, keeps the strongest motion, groups nearby moving regions, and picks the group closest to the previous position with the most motion. If the animal pauses, the last box is kept. The loading and evaluation code was provided.

**Results** on 90 annotated frames of the 186-frame sample clip:

| Metric | Value |
|---|---|
| Mean overlap (IoU) with the reference box | 0.53 |
| Frames at or above the assignment's 0.20 IoU target | 84 of 90 |

**Run it**

The video frames (about 65 MB) are not stored here. Download the starter files from the assignment page and copy the `frames/` folder into this one, then run:

```bash
python evaluate.py
```

[Assignment instructions](https://ariarobotics.github.io/cv/assignments/hw09/index.html) · [Back to all projects](../README.md)
