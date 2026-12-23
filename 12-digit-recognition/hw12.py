"""HW12: Handwritten digit recognition with neural networks. Due Monday, December 7, 2026.

Complete build_mlp, build_cnn, and train_model. Then train and save both networks, and test them:
    python hw12.py        # trains both networks and saves mlp.pt and cnn.pt
    python evaluate.py    # public tests
Submit hw12.py, mlp.pt, and cnn.pt.
"""
import torch
from torch import nn
import copy
import math
import torch.nn.functional as F


from hw12_support import Standardize, accuracy, load_mnist


def build_mlp():
    """A new, untrained MLP as an nn.Sequential.

    Input: images of shape (N, 1, 28, 28) with pixel values in [0, 1]. Output: (N, 10) class scores.
    Rules: 2 to 4 nn.Linear layers, hidden layers of at most 256 neurons, no convolutions.
    """
    return nn.Sequential(
        Standardize(0.0, 1.0),
        nn.Flatten(),
        nn.Linear(28 * 28, 256),
        nn.BatchNorm1d(256),
        nn.GELU(),
        nn.Dropout(0.25),
        nn.Linear(256,256),
        nn.BatchNorm1d(256),
        nn.GELU(),
        nn.Dropout(0.25),
        nn.Linear(256,10),
    )

def build_cnn():
    """A new, untrained CNN as an nn.Sequential.

    Input: images of shape (N, 1, 28, 28) with pixel values in [0, 1]. Output: (N, 10) class scores.
    Rules: 1 to 3 nn.Conv2d layers (at most 64 channels, kernels at most 5 x 5), then
    1 to 2 nn.Linear layers (hidden layer of at most 128 neurons); at most 100,000 parameters.
    """
    return nn.Sequential(
        Standardize(0.0,1.0),
        nn.Conv2d(1, 24,kernel_size=3,padding=1),
        nn.BatchNorm2d(24),
        nn.GELU(),
        nn.MaxPool2d(2),
        nn.Conv2d(24, 48,kernel_size=3, padding= 1),
        nn.BatchNorm2d(48),
        nn.GELU(),
        nn.MaxPool2d(2),
        nn.Conv2d(48,64,kernel_size=3,padding=1),
        nn.BatchNorm2d(64),
        nn.GELU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Dropout(0.25),
        nn.Linear(64*3*3, 96),
        nn.BatchNorm1d(96),
        nn.GELU(),
        nn.Dropout(0.25),
        nn.Linear(96, 10),
    )


def train_model(model, X_train, y_train, X_val, y_val, epochs):
    """Train `model` for `epochs` epochs on the training images, and return the trained network.

    X_train, X_val: float32 tensors of shape (N, 1, 28, 28) with values in [0, 1].
    y_train, y_val: int64 tensors of shape (N,) with the digits 0-9.
    Train only on the training images; use the validation images to choose settings and to monitor training.
    """
    device = torch.device("cpu")
    model.to(device)
    X_train, y_train = X_train.to(device), y_train.to(device)
    X_val, y_val = X_val.to(device), y_val.to(device)
    if isinstance(model[0], Standardize):
        model[0].mean.copy_(X_train.mean())
        model[0].std.copy_(X_train.std().clamp_min(1e-8))

    batch_size = 128
    optimizer = torch.optim.AdamW(model.parameters(),lr=1.5e-3,weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=max(1, epochs),eta_min=1e-5)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_val_acc =-1.0
    best_state =copy.deepcopy(model.state_dict())
    n_samples,_,height,width= X_train.shape

    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n_samples, device=device)

        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            xb=X_train[idx]
            yb=y_train[idx]

            bsz = xb.shape[0]
            angles = (torch.rand(bsz,device=device, dtype=xb.dtype)*2.0 - 1.0) * (10.0 *math.pi/180.0)
            scales = torch.empty(bsz,device=device, dtype=xb.dtype).uniform_(0.92,1.08)
            tx = (torch.rand(bsz,device=device, dtype=xb.dtype)*2.0 - 1.0) * (4.0/width)
            ty = (torch.rand(bsz,device=device, dtype=xb.dtype) *2.0 - 1.0) *(4.0/height)

            cos_a = torch.cos(angles) / scales
            sin_a = torch.sin(angles) / scales

            theta = torch.zeros((bsz, 2, 3), device=device, dtype=xb.dtype)
            theta[:,0,0] = cos_a
            theta[:,0,1] = -sin_a
            theta[:,0,2] = tx
            theta[:,1,0] = sin_a
            theta[:,1,1] = cos_a
            theta[:,1,2] = ty

            grid = F.affine_grid(theta,xb.size(),align_corners=False)
            xb = F.grid_sample(xb,grid,mode="bilinear",padding_mode="zeros",align_corners=False)

            optimizer.zero_grad()
            logits=model(xb)
            loss=criterion(logits, yb)
            loss.backward()
            optimizer.step()

        scheduler.step()

        val_acc = accuracy(model, X_val, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    return model


if __name__ == "__main__":
    EPOCHS = {"mlp": 10, "cnn": 10}          # choose the number of epochs for each network
    torch.manual_seed(0)
    X_train, y_train, X_val, y_val, _, _ = load_mnist()     # the test images are for evaluate.py only

    for name, build in (("mlp", build_mlp), ("cnn", build_cnn)):
        model = train_model(build(), X_train, y_train, X_val, y_val, EPOCHS[name])
        torch.save(model.state_dict(), f"{name}.pt")
        print(f"{name.upper()}: validation accuracy {100 * accuracy(model, X_val, y_val):.1f}%, saved {name}.pt")
