import torch

from src.data import make_dataset
from src.anomaly import reconstruction_error, train_autoencoder, image_auroc


def _fit():
    train, test_images, test_labels = make_dataset(
        n_train=128, n_test_normal=64, n_test_anom=64, size=32, seed=7
    )
    model = train_autoencoder(train, epochs=40, lr=1e-3, batch_size=32, seed=7)
    scores = reconstruction_error(model, test_images)
    return scores, test_labels


def test_reconstruction_error_shape_and_nonnegative():
    train, test_images, _ = make_dataset(n_train=32, n_test_normal=8, n_test_anom=8, seed=1)
    model = train_autoencoder(train, epochs=5, seed=1)
    err = reconstruction_error(model, test_images)
    assert err.shape == (16,)
    assert err.min() >= 0.0


def test_anomalies_have_higher_error_on_average():
    scores, labels = _fit()
    normal_mean = scores[labels == 0].mean().item()
    anom_mean = scores[labels == 1].mean().item()
    assert anom_mean > normal_mean


def test_auroc_clearly_above_half():
    scores, labels = _fit()
    auroc = image_auroc(scores, labels)
    assert auroc > 0.75


def test_auroc_is_valid_probability():
    scores, labels = _fit()
    auroc = image_auroc(scores, labels)
    assert 0.0 <= auroc <= 1.0
