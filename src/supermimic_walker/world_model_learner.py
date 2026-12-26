"""Step 2 of the loop: teach the world model to predict the simulator (Eq. 1)."""

import torch

from supermimic_walker.config import Config
from supermimic_walker.optimizers import Optimizers
from supermimic_walker.replay_buffer import ReplayBuffer
from supermimic_walker.world_model import WorldModel

# An error this big counts as 1 in the loss: metres and radians, then the same per second.
NOMINAL_ERROR = [0.02, 0.01, 0.02] + [0.05] * 6 + [0.1, 0.1, 0.5] + [1.0] * 6


class WorldModelLearner:
    def __init__(self, world_model: WorldModel, cfg: Config):
        self.world_model, self.cfg = world_model, cfg
        self.optimizers = Optimizers(world_model, cfg.lr)
        self.nominal_error = torch.tensor(NOMINAL_ERROR, device=cfg.device)

    def update(self, buffer: ReplayBuffer) -> torch.Tensor:
        self.world_model.requires_grad_(True)
        total = 0.0
        for _ in range(self.cfg.wm_batches):
            loss = self.loss(buffer.sample(self.cfg.window + 1, self.cfg.wm_batch_size))
            self.optimizers.step(loss)
            total = total + loss.detach()
        return total / self.cfg.wm_batches

    def loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Start from a logged state, replay the logged actions, compare every step."""
        state, loss = batch["state"][0], 0.0
        for j in range(self.cfg.window):
            state = self.world_model(state, batch["action"][j], batch["context"][0])
            loss = loss + (((state - batch["state"][j + 1]) / self.nominal_error) ** 2).mean()
        return loss / self.cfg.window
