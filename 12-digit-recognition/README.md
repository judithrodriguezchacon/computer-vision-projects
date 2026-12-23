# Handwritten Digit Recognition

Two PyTorch networks trained on a 10,000-image subset of MNIST: a multilayer perceptron (MLP) and a small convolutional network (CNN).

![Digits the CNN got wrong](results/mistakes_cnn.png)

**What I implemented:** both network designs and the training loop, in `hw12.py`. Training uses random rotation, scaling, and shifts, the AdamW optimizer with a cosine learning-rate schedule, label smoothing, and keeps the weights with the best validation accuracy. Data loading and evaluation code was provided.

**Results** on 2,000 test images:

| Model | Parameters | Test accuracy |
|---|---|---|
| MLP | 270,346 | 97.70% |
| CNN | 95,194 | 99.25% |

**Run it**

```bash
python evaluate.py    # test the saved models
python hw12.py        # train both again (replaces mlp.pt and cnn.pt)
```

[Assignment instructions](https://ariarobotics.github.io/cv/assignments/hw12/index.html) · [Back to all projects](../README.md)
