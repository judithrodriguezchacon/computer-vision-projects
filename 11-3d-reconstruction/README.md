# 3D Reconstruction from Two Photos

Recovers the camera motion between two photos of the same scene and rebuilds the scene in 3D.

![Rectified pair, disparity map, and top view](results/reconstruction.jpg)

**What I implemented**, in `hw11.py`:
1. **Sparse reconstruction:** SIFT matching, essential matrix with RANSAC, relative pose, and triangulation.
2. **Rectification:** warping both photos so matching points lie on the same row.
3. **Dense reconstruction:** semi-global stereo matching and reprojection to 3D.

The evaluation and figure code was provided.

**Results** on the sample courtyard photos:

| Metric | Value |
|---|---|
| Rotation error | 0.06 degrees |
| Translation direction error | 0.36 degrees |
| Triangulated points | 870 |
| Median reprojection error | 0.04 px |
| Dense 3D points | 486,578 |

**Run it**

```bash
python evaluate.py
```

This also writes `results/dense.ply`, a point cloud you can open in MeshLab. It is not stored here because of its size.

[Assignment instructions](https://ariarobotics.github.io/cv/assignments/hw11/index.html) · [Back to all projects](../README.md)
