"""The controller: turns what it sees into 6 joint targets, each between -1 and 1."""

import torch
from torch import nn

from supermimic_walker.body import NUM_ACTIONS
from supermimic_walker.networks import Normalizer, build_mlp
from supermimic_walker.speed_task import OBS_DIM


class Policy(nn.Module):
    def __init__(self, hidden: tuple[int, ...]):
        super().__init__()
        self.normalizer = Normalizer(OBS_DIM)
        self.mlp = build_mlp(OBS_DIM, hidden, NUM_ACTIONS)
        with torch.no_grad():  # start close to standing still
            self.mlp[-1].weight.mul_(0.1)
            self.mlp[-1].bias.zero_()

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.mlp(self.normalizer(obs)))
