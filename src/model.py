"""A small convolutional autoencoder for single channel images.

The encoder downsamples to a compact bottleneck and the decoder reconstructs
the input. Trained only on normal images, it learns to rebuild normal texture
well and reconstructs unseen defect regions poorly, so reconstruction error
becomes an anomaly score.
"""

import torch
import torch.nn as nn


class ConvAutoencoder(nn.Module):
    def __init__(self, in_channels=1, base=16, latent=32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, base, 3, stride=2, padding=1),   # 32 -> 16
            nn.ReLU(inplace=True),
            nn.Conv2d(base, base * 2, 3, stride=2, padding=1),      # 16 -> 8
            nn.ReLU(inplace=True),
            nn.Conv2d(base * 2, latent, 3, stride=2, padding=1),    # 8 -> 4
            nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(latent, base * 2, 4, stride=2, padding=1),   # 4 -> 8
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(base * 2, base, 4, stride=2, padding=1),     # 8 -> 16
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(base, in_channels, 4, stride=2, padding=1),  # 16 -> 32
            nn.Sigmoid(),
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z)
