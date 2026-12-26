"""The learned, differentiable copy of the simulator (f in the paper)."""

import torch
from torch import nn

from supermimic_walker.body import CONTEXT_DIM, DT, NUM_ACTIONS, SUBSTEPS
from supermimic_walker.networks import Normalizer, build_mlp


class WorldModel(nn.Module):
    """Predicts how every speed changes, then moves the positions to match.

    The network never sees how far the walker has gone, because the floor is the same everywhere.
    """

    INPUT_DIM = 17 + NUM_ACTIONS + CONTEXT_DIM
    # Share of a control step's speed change that has built up, on average, over its substeps.
    SUBSTEP_COEFF = (SUBSTEPS + 1) / (2 * SUBSTEPS)

    def __init__(self, hidden: tuple[int, ...]):
        super().__init__()
        self.normalizer = Normalizer(self.INPUT_DIM)
        self.mlp = build_mlp(self.INPUT_DIM, hidden, 9)

    @staticmethod
    def inputs(state, action, context) -> torch.Tensor:
        return torch.cat([state[..., 1:], action, context], dim=-1)

    def forward(self, state, action, context) -> torch.Tensor:
        position, speed = state[..., :9], state[..., 9:]
        change = self.mlp(self.normalizer(self.inputs(state, action, context)))
        position = position + DT * (speed + self.SUBSTEP_COEFF * change)
        return torch.cat([position, speed + change], dim=-1)
