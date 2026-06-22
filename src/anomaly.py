"""Training and scoring for the autoencoder anomaly detector."""

import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from .model import ConvAutoencoder


def reconstruction_error(model, images):
    """Per image mean squared reconstruction error, shape (n,).

    A higher value means the model rebuilt the image worse, which is the
    anomaly score.
    """
    model.eval()
    with torch.no_grad():
        recon = model(images)
        err = (recon - images) ** 2
        return err.flatten(start_dim=1).mean(dim=1)


def train_autoencoder(train_images, epochs=30, lr=1e-3, batch_size=32, seed=0):
    """Fit a ConvAutoencoder on normal images only. Returns the trained model."""
    torch.manual_seed(seed)
    model = ConvAutoencoder(in_channels=train_images.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    n = train_images.shape[0]
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            batch = train_images[idx]
            optimizer.zero_grad()
            recon = model(batch)
            loss = loss_fn(recon, batch)
            loss.backward()
            optimizer.step()
    return model


def image_auroc(scores, labels):
    """Image level AUROC where label 1 is anomalous and higher score is more anomalous."""
    labels = torch.as_tensor(labels).cpu().numpy()
    scores = torch.as_tensor(scores).cpu().numpy()
    return float(roc_auc_score(labels, scores))
