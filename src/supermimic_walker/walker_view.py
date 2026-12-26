"""One trained walker in the simulator, for watching rather than training."""

import mujoco
import numpy as np
import torch

from supermimic_walker.config import Config
from supermimic_walker.policy import Policy
from supermimic_walker.speed_task import SpeedTask
from supermimic_walker.walker_sim import WalkerSim


class WalkerView:
    def __init__(self, path: str, speed: float):
        self.policy = Policy(Config().policy_hidden)
        self.policy.load_state_dict(torch.load(path)["policy"])
        self.task = SpeedTask("cpu")
        self.sim = WalkerSim(1, seed=5, threads=1)
        self.sim.NEW_SPEED_CHANCE = 0  # only set_speed changes it
        self.sim.EPISODE_STEPS = float("inf")
        self.model = self.sim.models[0]
        self.data = mujoco.MjData(self.model)
        self.speed = speed
        self.step()

    @torch.no_grad()
    def step(self, push: float = 0.0) -> bool:
        """Move one control step (0.02 s), after a shove of `push` m/s. True if the walker fell."""
        self.sim.state[0, 9] += push
        self.sim.goal[:, 0] = self.speed
        now = self.sim.observe()
        action = self.policy(self.task.actor_obs(now["state"], now["last_action"], now["goal"]))
        fell = bool(self.sim.step(action)["terminated"][0])
        self.data.qpos[:], self.data.qvel[:] = self.sim.state[0, :9], self.sim.state[0, 9:]
        mujoco.mj_forward(self.model, self.data)
        return fell

    def limbs(self) -> list[dict]:
        """Each body part as a thick line, seen from the side."""
        parts = []
        for index in range(self.model.ngeom):
            geom = self.model.geom(index)
            if geom.name == "floor":
                continue
            radius, half_length = geom.size[0], geom.size[1]
            middle = self.data.geom_xpos[index]
            along = self.data.geom_xmat[index].reshape(3, 3)[:, 2] * half_length
            ends = [np.round((middle + sign * along)[[0, 2]], 4).tolist() for sign in (-1, 1)]
            if geom.name == "torso":
                ends.sort(key=lambda end: end[1])  # hips first
            parts.append(
                {"name": geom.name, "radius": float(radius), "from": ends[0], "to": ends[1]}
            )
        return parts
