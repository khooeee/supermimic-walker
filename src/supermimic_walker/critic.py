"""Estimates how much reward is still to come from a state."""

import torch
from torch import nn

from supermimic_walker.networks import Normalizer, build_mlp
from supermimic_walker.speed_task import CRITIC_DIM


class Critic(nn.Module):
    def __init__(self, hidden: tuple[int, ...]):
        super().__init__()
        self.normalizer = Normalizer(CRITIC_DIM)
        self.mlp = build_mlp(CRITIC_DIM, hidden, 1)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.normalizer(obs)).squeeze(-1)
