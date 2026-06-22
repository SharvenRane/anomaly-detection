import torch

from src.data import make_normal_batch, make_anomalous_batch, make_dataset


def test_shapes_and_range():
    normal = make_normal_batch(8, size=32, seed=1)
    anom = make_anomalous_batch(8, size=32, seed=1)
    assert normal.shape == (8, 1, 32, 32)
    assert anom.shape == (8, 1, 32, 32)
    for t in (normal, anom):
        assert t.min() >= 0.0
        assert t.max() <= 1.0


def test_normal_is_smooth_relative_to_anomalous():
    # Defects introduce sharp local jumps, so total variation should be larger
    # on anomalous images than on the smooth normals.
    normal = make_normal_batch(16, size=32, seed=2)
    anom = make_anomalous_batch(16, size=32, seed=2)

    def total_variation(x):
        dx = (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean()
        dy = (x[:, :, 1:, :] - x[:, :, :-1, :]).abs().mean()
        return (dx + dy).item()

    assert total_variation(anom) > total_variation(normal)


def test_dataset_labels_and_disjoint():
    train, test_images, test_labels = make_dataset(
        n_train=32, n_test_normal=16, n_test_anom=16, size=32, seed=3
    )
    assert train.shape == (32, 1, 32, 32)
    assert test_images.shape == (32, 1, 32, 32)
    assert test_labels.shape == (32,)
    assert int(test_labels.sum()) == 16  # half anomalous
    # Train normals and test normals come from different seeds, so they differ.
    test_normal = test_images[:16]
    assert not torch.allclose(train[:16], test_normal)
