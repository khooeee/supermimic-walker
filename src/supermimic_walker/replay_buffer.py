"""Remembers recent simulator steps; the newest overwrite the oldest."""

import torch


class ReplayBuffer:
    def __init__(self, buffer_steps: int, num_envs: int, device: str):
        self.buffer_steps, self.num_envs, self.device = buffer_steps, num_envs, device
        self.filled = 0
        self._next = 0
        self._data: dict[str, torch.Tensor] = {}

    def insert(self, frame: dict[str, torch.Tensor]) -> None:
        """Add one step from every environment."""
        for name, value in frame.items():
            if name not in self._data:
                shape = (self.buffer_steps, *value.shape)
                self._data[name] = torch.zeros(shape, dtype=value.dtype, device=self.device)
            self._data[name][self._next] = value
        self._next = (self._next + 1) % self.buffer_steps
        self.filled = min(self.filled + 1, self.buffer_steps)

    def sample(self, length: int, batch_size: int) -> dict[str, torch.Tensor]:
        """Windows of `length` steps in a row, none crossing the end of an episode."""
        if self.filled < length:
            raise RuntimeError(f"need {length} steps, have {self.filled}")
        oldest = self._next if self.filled == self.buffer_steps else 0
        offsets = torch.arange(length, device=self.device).unsqueeze(1)
        steps, envs, found = [], [], 0
        while found < batch_size:
            tries = 2 * batch_size
            age = torch.randint(self.filled - length + 1, (tries,), device=self.device)
            env = torch.randint(self.num_envs, (tries,), device=self.device)
            step = (oldest + age + offsets) % self.buffer_steps
            whole = (~self._data["done"][step[:-1], env].any(0)).nonzero().squeeze(-1)
            steps.append(step[:, whole])
            envs.append(env[whole])
            found += len(whole)
        step, env = torch.cat(steps, 1)[:, :batch_size], torch.cat(envs)[:batch_size]
        return {name: value[step, env] for name, value in self._data.items()}
