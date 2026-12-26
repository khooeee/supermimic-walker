"""The reference motion: joint angles for simple alternating steps at a given speed.

Stands in for the recorded motions in the paper. It ignores balance and contact, so copying it
exactly would fall over; the controller has to find a version that works.
"""

import math

import torch

from supermimic_walker.body import STAND_JOINTS

LEG_LENGTH = 0.9


def step_rate(speed: torch.Tensor) -> torch.Tensor:
    """Full cycles (one step with each leg) per second."""
    return 1.2 + 0.4 * speed


def reference_gait(speed: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
    """The 6 joint angles to aim for. `phase` is the point in the cycle, in radians."""
    moving = (speed / 0.4).clamp(max=1)  # fades to standing still at 0 m/s
    swing = speed / (4 * step_rate(speed) * LEG_LENGTH)  # just enough to cover the ground
    legs = []
    for offset in (0.0, math.pi):
        at = phase + offset
        lift = moving * (-torch.sin(at)).clamp(min=0)  # only while the leg swings forward
        hip = STAND_JOINTS[0] + swing * torch.cos(at) + 0.25 * lift
        knee = STAND_JOINTS[1] - 0.6 * lift
        ankle = STAND_JOINTS[2] - swing * torch.cos(at) + 0.1 * lift
        legs += [hip, knee, ankle]
    return torch.stack(legs, dim=-1)
