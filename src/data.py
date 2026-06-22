"""Synthetic industrial texture data for anomaly detection.

Normal images are smooth low frequency gradient textures. Anomalous images
are the same textures with small bright or dark defect blobs stamped onto
them, which mimics scratches, dents, or contamination on an inspected part.
"""

import torch


def _base_texture(n, size, generator):
    """Build n smooth gradient textures of shape (n, 1, size, size) in [0, 1]."""
    coords = torch.linspace(0.0, 1.0, size)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")

    # Random low frequency parameters per image so textures vary but stay smooth.
    freq = 1.0 + 2.0 * torch.rand(n, 1, 1, generator=generator)
    phase = 2.0 * torch.pi * torch.rand(n, 1, 1, generator=generator)
    angle = torch.pi * torch.rand(n, 1, 1, generator=generator)

    xx = xx.unsqueeze(0)
    yy = yy.unsqueeze(0)
    proj = xx * torch.cos(angle) + yy * torch.sin(angle)
    pattern = 0.5 + 0.5 * torch.sin(2.0 * torch.pi * freq * proj + phase)
    return pattern.unsqueeze(1).clamp(0.0, 1.0)


def make_normal_batch(n, size=32, seed=0):
    """Return a batch of normal textures, shape (n, 1, size, size)."""
    generator = torch.Generator().manual_seed(seed)
    return _base_texture(n, size, generator)


def make_anomalous_batch(n, size=32, seed=0, n_defects=2, defect_radius=3):
    """Return normal textures with bright or dark defect blobs added."""
    generator = torch.Generator().manual_seed(seed)
    imgs = _base_texture(n, size, generator)

    coords = torch.arange(size)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")

    for i in range(n):
        for _ in range(n_defects):
            cx = torch.randint(0, size, (1,), generator=generator).item()
            cy = torch.randint(0, size, (1,), generator=generator).item()
            dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
            mask = (dist2 <= defect_radius ** 2).float()
            # Push pixels hard toward 0 or 1 so the defect is a clear local outlier.
            sign = 1.0 if torch.rand(1, generator=generator).item() > 0.5 else -1.0
            target = 1.0 if sign > 0 else 0.0
            imgs[i, 0] = imgs[i, 0] * (1.0 - mask) + target * mask

    return imgs.clamp(0.0, 1.0)


def make_dataset(n_train=128, n_test_normal=64, n_test_anom=64, size=32, seed=0):
    """Build a train set of normals plus a labelled test set.

    Returns train, test_images, test_labels where label 0 is normal and label
    1 is anomalous. Seeds are offset so train and test never share images.
    """
    train = make_normal_batch(n_train, size=size, seed=seed)
    test_normal = make_normal_batch(n_test_normal, size=size, seed=seed + 1000)
    test_anom = make_anomalous_batch(n_test_anom, size=size, seed=seed + 2000)

    test_images = torch.cat([test_normal, test_anom], dim=0)
    test_labels = torch.cat([
        torch.zeros(n_test_normal, dtype=torch.long),
        torch.ones(n_test_anom, dtype=torch.long),
    ])
    return train, test_images, test_labels
