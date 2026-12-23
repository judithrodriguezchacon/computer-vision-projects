# Feature Matching

Matches SIFT features between two images and removes unreliable matches with a ratio test and a mutual check.

![Matches after each filtering step](results/hw07_matches.png)

**What I implemented:** the ratio test, the mutual-match filter, and the full matching pipeline, in `hw07.py`. SIFT extraction, evaluation, and plotting were provided.

**Results** on an image rotated by 20 degrees and scaled to 80%, where the correct positions are known (tolerance 3 px):

| Method | Matches | Correct position |
|---|---|---|
| Nearest neighbor only | 800 | 54.3% |
| Ratio test (0.75) | 411 | 98.8% |
| Ratio test (0.75) and mutual | 397 | 99.2% |

**Run it**

```bash
python hw07.py --output-dir results
```

[Assignment instructions](https://ariarobotics.github.io/cv/assignments/hw07/index.html) · [Back to all projects](../README.md)
