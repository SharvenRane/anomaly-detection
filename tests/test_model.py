import torch

from src.model import ConvAutoencoder


def test_output_shape_matches_input():
    model = ConvAutoencoder(in_channels=1)
    x = torch.rand(4, 1, 32, 32)
    out = model(x)
    assert out.shape == x.shape


def test_output_in_unit_range():
    model = ConvAutoencoder(in_channels=1)
    x = torch.rand(4, 1, 32, 32)
    out = model(x)
    assert out.min() >= 0.0
    assert out.max() <= 1.0


def test_gradients_flow():
    model = ConvAutoencoder(in_channels=1)
    x = torch.rand(2, 1, 32, 32)
    out = model(x)
    loss = ((out - x) ** 2).mean()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert any(g.abs().sum().item() > 0 for g in grads)
