"""Score a policy in the real simulator on a fixed set of unseen walkers and speeds."""

import torch

from supermimic_walker.speed_task import SpeedTask
from supermimic_walker.walker_sim import WalkerSim

EVAL_SEED = 12345


@torch.no_grad()
def evaluate(policy, device: str, episodes: int = 256) -> dict[str, float]:
    """`return` is the share of the best possible reward; falling early scores low."""
    sim, task = WalkerSim(episodes, seed=EVAL_SEED), SpeedTask(device)
    alive = torch.ones(episodes, dtype=torch.bool)
    total, miss, steps_alive = (torch.zeros(episodes) for _ in range(3))
    for _ in range(WalkerSim.EPISODE_STEPS):
        now = {name: value.to(device) for name, value in sim.observe().items()}
        result = sim.step(policy(task.actor_obs(now["state"], now["last_action"], now["goal"])))
        total += alive * result["reward"]
        miss += alive * (result["final_state"][:, 9] - result["final_goal"][:, 0]).abs()
        steps_alive += alive
        alive &= ~result["terminated"]
    return {
        "return": (total / WalkerSim.EPISODE_STEPS).mean().item(),
        "fall_rate": 1 - alive.float().mean().item(),
        "speed_error": (miss.sum() / steps_alive.sum()).item(),
    }
