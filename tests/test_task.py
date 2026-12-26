import math

import torch

from supermimic_walker.body import STAND_HEIGHT, STAND_JOINTS
from supermimic_walker.reference_gait import reference_gait, step_rate
from supermimic_walker.speed_task import SpeedTask


def test_the_reference_stands_still_at_zero_speed():
    gait = reference_gait(torch.zeros(5), torch.linspace(0, 6, 5))
    assert torch.allclose(gait, torch.tensor(STAND_JOINTS).expand(5, 6))


def test_the_legs_do_the_same_thing_half_a_cycle_apart():
    speed, phase = torch.full((5,), 1.5), torch.linspace(0, 6, 5)
    now, later = reference_gait(speed, phase), reference_gait(speed, phase + math.pi)
    assert torch.allclose(now[:, :3], later[:, 3:], atol=1e-5)


def test_a_step_cycle_takes_the_time_it_should():
    goal = torch.tensor([[1.0, 0.0]])
    steps = round(1 / (0.02 * step_rate(torch.tensor(1.0)).item()))
    for _ in range(steps):
        goal = SpeedTask.advance(goal)
    assert abs(math.sin(goal[0, 1])) < 0.2 and math.cos(goal[0, 1]) > 0.9


def test_perfect_walking_scores_one():
    task, goal = SpeedTask("cpu"), torch.tensor([[1.2, 0.7]])
    state = torch.zeros(1, 18)
    state[:, 1], state[:, 9] = STAND_HEIGHT, 1.2
    state[:, 3:9] = reference_gait(goal[:, 0], goal[:, 1])
    action = torch.zeros(1, 6)
    assert torch.allclose(task.reward(state, action, action, goal), torch.ones(1))
    assert task.error(state) < 1
    state[:, 2] = 1.0
    assert task.error(state) > 1
