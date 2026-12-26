"""Small building blocks shared by the world model, policy and critic."""

import torch
from torch import nn


class Normalizer(nn.Module):
    """Tracks the mean and spread of everything it has been shown."""

    def __init__(self, dim: int):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        x = x.reshape(-1, x.shape[-1])
        n = x.shape[0]
        total = self.count + n
        delta = x.mean(0) - self.mean
        spread = self.var * self.count + x.var(0, unbiased=False) * n
        self.var.copy_((spread + delta**2 * self.count * n / total) / total)
        self.mean.add_(delta * n / total)
        self.count.copy_(total)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / (self.var.sqrt() + 1e-2)


def build_mlp(input_dim: int, hidden: tuple[int, ...], output_dim: int) -> nn.Sequential:
    """(Linear, LayerNorm, GELU) per hidden layer, as in the official code."""
    layers: list[nn.Module] = []
    for width in hidden:
        layers += [nn.Linear(input_dim, width), nn.LayerNorm(width), nn.GELU()]
        input_dim = width
    return nn.Sequential(*layers, nn.Linear(input_dim, output_dim))
