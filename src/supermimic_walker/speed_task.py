"""The task: walk at the speed asked for, in step with the reference gait, without falling.

Everything here is a plain formula, shared by the simulator and the imagined rollouts.
A state is described in body.py. A goal is two numbers: the speed asked for and the point in the
step cycle.
"""

import math

import torch

from supermimic_walker.body import (
    CONTEXT_DIM,
    DT,
    NUM_ACTIONS,
    STAND_HEIGHT,
    STAND_JOINTS,
    STATE_DIM,
)
from supermimic_walker.reference_gait import reference_gait, step_rate

OBS_DIM = (STATE_DIM - 1) + NUM_ACTIONS + 3
CRITIC_DIM = OBS_DIM + CONTEXT_DIM


class SpeedTask:
    MIN_HEIGHT_DROP = 0.3  # metres below standing before it counts as a fall
    MAX_PITCH = 0.8  # radians
    SOFTNESS = 0.05

    def __init__(self, device: str):
        self.stand = torch.tensor(STAND_JOINTS, device=device)
        self.action_scale = torch.tensor([0.7, 0.9, 0.5] * 2, device=device)
        noise = [0.01, 0.02] + [0.01] * 6 + [0.1, 0.1, 0.2] + [0.5] * 6
        self.noise = torch.tensor(noise, device=device)

    def joint_targets(self, action: torch.Tensor) -> torch.Tensor:
        """The angles the motors aim for."""
        return self.stand + self.action_scale * action

    @staticmethod
    def advance(goal: torch.Tensor) -> torch.Tensor:
        """The goal one step later: same speed, a little further through the step cycle."""
        speed, phase = goal.unbind(-1)
        phase = (phase + 2 * math.pi * DT * step_rate(speed)) % (2 * math.pi)
        return torch.stack([speed, phase], dim=-1)

    @staticmethod
    def describe(goal: torch.Tensor) -> torch.Tensor:
        speed, phase = goal.unbind(-1)
        return torch.stack([speed, phase.sin(), phase.cos()], dim=-1)

    def actor_obs(self, state, last_action, goal) -> torch.Tensor:
        """What the policy sees: noisy sensors, its last action and the goal."""
        sensors = state[..., 1:] + self.noise * torch.randn_like(state[..., 1:])
        return torch.cat([sensors, last_action, self.describe(goal)], dim=-1)

    def critic_obs(self, state, last_action, goal, context) -> torch.Tensor:
        return torch.cat([state[..., 1:], last_action, self.describe(goal), context], dim=-1)

    def reward(self, state, action, last_action, goal) -> torch.Tensor:
        """Between 0 and 1 per step."""
        speed, phase = goal.unbind(-1)
        # Falls off slowly, so there is still a slope to follow when far from the speed.
        on_speed = 1 / (1 + ((state[..., 9] - speed) / 0.4) ** 2)
        miss = ((state[..., 3:9] - reference_gait(speed, phase)) ** 2).mean(-1)
        in_step = torch.exp(-miss / 0.05)
        upright = torch.exp(-((state[..., 2] / 0.3) ** 2))
        height = torch.exp(-(((state[..., 1] - STAND_HEIGHT) / 0.15) ** 2))
        smooth = torch.exp(-((action - last_action) ** 2).mean(-1) / 0.1)
        return 0.4 * on_speed + 0.3 * in_step + 0.1 * upright + 0.05 * height + 0.15 * smooth

    def error(self, state) -> torch.Tensor:
        """Above 1 means the walker has fallen."""
        drop = (STAND_HEIGHT - state[..., 1]) / self.MIN_HEIGHT_DROP
        return torch.maximum(drop, state[..., 2].abs() / self.MAX_PITCH)

    def soft_termination(self, state) -> torch.Tensor:
        """A smooth stand-in for "fallen", so gradients can flow through survival."""
        return torch.sigmoid((self.error(state) - 1) / self.SOFTNESS)
