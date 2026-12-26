"""Muon for hidden layers and Adam for the rest, as in the official code."""

import torch
from torch import nn


class Optimizers:
    def __init__(self, network: nn.Module, lr: float, betas=(0.9, 0.999)):
        layers = [m for m in network.mlp if isinstance(m, nn.Linear)]
        hidden = [layer.weight for layer in layers[1:-1]]
        hidden_ids = {id(p) for p in hidden}
        rest = [p for p in network.parameters() if id(p) not in hidden_ids]
        self.params = list(network.parameters())
        self.parts = [
            torch.optim.Adam(rest, lr=lr, betas=betas),
            torch.optim.Muon(hidden, lr=lr, adjust_lr_fn="match_rms_adamw"),
        ]

    def set_lr(self, lr: float) -> None:
        for part in self.parts:
            part.param_groups[0]["lr"] = lr

    def step(self, loss: torch.Tensor, clip_value: float | None = None) -> torch.Tensor:
        """One gradient step with the paper's clipping. Returns the size of the gradient."""
        for part in self.parts:
            part.zero_grad(set_to_none=True)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(self.params, 1.0)
        if clip_value is not None:
            nn.utils.clip_grad_value_(self.params, clip_value)
        for part in self.parts:
            part.step()
        return norm
