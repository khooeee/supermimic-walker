import torch

from supermimic_walker.body import STAND_HEIGHT, STAND_JOINTS
from supermimic_walker.walker_sim import WalkerSim


def test_holding_the_standing_pose_keeps_most_walkers_up():
    sim = WalkerSim(32, seed=0)
    fell = torch.zeros(32, dtype=torch.bool)
    for _ in range(100):
        fell |= sim.step(torch.zeros(32, 6))["terminated"]
    assert fell.float().mean() < 0.3


def test_walkers_that_fall_start_again_standing():
    sim = WalkerSim(8, seed=0)
    sim.state[:, 2] = 1.5  # tipped over
    result = sim.step(torch.zeros(8, 6))
    assert result["terminated"].all()
    state = sim.observe()["state"]
    assert (state[:, 1] - STAND_HEIGHT).abs().max() < 0.05
    assert (state[:, 3:9] - torch.tensor(STAND_JOINTS)).abs().max() < 0.16
    assert (sim.time == 0).all()


def test_each_walker_is_built_differently_and_told_so():
    sim = WalkerSim(8, seed=0)
    grips = [model.geom_friction[0, 0] for model in sim.models]
    expected = 0.85 + 0.35 * sim.context[:, 0]
    assert torch.allclose(torch.tensor(grips, dtype=torch.float32), expected)
    assert len(set(grips)) == 8
