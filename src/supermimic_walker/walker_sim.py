"""The "real" simulator: many walkers in MuJoCo at once, on the processor, with no gradients."""

import copy
from pathlib import Path

import mujoco
import numpy as np
import torch
from mujoco import rollout

from supermimic_walker.body import (
    CONTEXT_DIM,
    MAX_SPEED,
    NUM_ACTIONS,
    STAND_HEIGHT,
    STAND_JOINTS,
    STATE_DIM,
    SUBSTEPS,
)
from supermimic_walker.speed_task import SpeedTask

MODEL = Path(__file__).parent / "walker.xml"
MODEL_HEIGHT = 1.24  # torso height in walker.xml when its height joint reads 0


class WalkerSim:
    EPISODE_STEPS = 500  # 10 seconds
    NEW_SPEED_CHANCE = 1 / 200  # per step, so the speed changes every 4 seconds or so
    # Each walker differs: floor grip, torso weight and motor strength.
    CONTEXT_LOW = np.array([0.5, 0.8, 0.8])
    CONTEXT_HIGH = np.array([1.2, 1.3, 1.2])

    def __init__(self, num_envs: int, seed: int = 0, threads: int = 8):
        self.num_envs = num_envs
        self.rng = np.random.default_rng(seed)
        self.task = SpeedTask("cpu")
        spread = self.rng.uniform(-1, 1, (num_envs, CONTEXT_DIM))
        self.context = torch.tensor(spread, dtype=torch.float32)
        self.models = [self._make_model(row) for row in spread]
        self.workers = [mujoco.MjData(self.models[0]) for _ in range(threads)]
        self.pool = rollout.Rollout(nthread=threads)
        self.state = np.zeros((num_envs, STATE_DIM))
        self.last_action = torch.zeros(num_envs, NUM_ACTIONS)
        self.goal = torch.zeros(num_envs, 2)
        self.time = torch.zeros(num_envs, dtype=torch.long)
        self._reset(np.ones(num_envs, dtype=bool))

    def observe(self) -> dict[str, torch.Tensor]:
        return {
            "state": self._as_tensor(self.state),
            "last_action": self.last_action,
            "goal": self.goal,
            "context": self.context,
        }

    def step(self, action: torch.Tensor) -> dict[str, torch.Tensor]:
        """Move every walker for one control step. Finished episodes restart straight away."""
        action = action.detach().cpu().clamp(-1, 1)
        control = np.repeat(self.task.joint_targets(action).numpy()[:, None], SUBSTEPS, axis=1)
        start = np.concatenate([np.zeros((self.num_envs, 1)), self.state], axis=1)
        after, _ = self.pool.rollout(self.models, self.workers, start, control)
        self.state = after[:, -1, 1:19].copy()
        broken = ~np.isfinite(self.state).all(1)
        self.state[broken] = 0
        self.state[broken, 1] = -MODEL_HEIGHT  # on the floor, so it counts as a fall
        self.time = self.time + 1

        state = self._as_tensor(self.state)
        terminated = self.task.error(state) > 1
        truncated = (self.time >= self.EPISODE_STEPS) & ~terminated
        result = {
            "reward": self.task.reward(state, action, self.last_action, self.goal),
            "terminated": terminated,
            "truncated": truncated,
            "final_state": state,
            "final_goal": self.goal,
            "action": action,
        }
        self.last_action = action
        self.goal = self.task.advance(self.goal)
        self._change_speed(self.rng.random(self.num_envs) < self.NEW_SPEED_CHANCE)
        self._reset((terminated | truncated).numpy())
        return result

    def _make_model(self, spread: np.ndarray) -> mujoco.MjModel:
        middle, half = (
            (self.CONTEXT_HIGH + self.CONTEXT_LOW) / 2,
            (self.CONTEXT_HIGH - self.CONTEXT_LOW) / 2,
        )
        grip, weight, strength = middle + half * spread
        model = copy.copy(self._base_model())
        model.geom_friction[:, 0] = grip
        torso = model.body("torso").id
        model.body_mass[torso] *= weight
        model.body_inertia[torso] *= weight
        model.actuator_gainprm[:, 0] *= strength
        model.actuator_biasprm[:, 1:3] *= strength
        return model

    @staticmethod
    def _base_model() -> mujoco.MjModel:
        if not hasattr(WalkerSim, "_model"):
            WalkerSim._model = mujoco.MjModel.from_xml_path(str(MODEL))
        return WalkerSim._model

    @staticmethod
    def _as_tensor(state: np.ndarray) -> torch.Tensor:
        """MuJoCo's numbers with the height measured from the floor."""
        tensor = torch.tensor(state, dtype=torch.float32)
        tensor[:, 1] += MODEL_HEIGHT
        return tensor

    def _change_speed(self, mask: np.ndarray) -> None:
        fresh = torch.tensor(self.rng.uniform(0, MAX_SPEED, self.num_envs), dtype=torch.float32)
        speed = torch.where(torch.tensor(mask), fresh, self.goal[:, 0])
        self.goal = torch.stack([speed, self.goal[:, 1]], dim=-1)

    def _reset(self, mask: np.ndarray) -> None:
        """Stand still in a slightly different pose each time."""
        n = self.num_envs
        fresh = self.rng.uniform(-1, 1, (n, 18)) * np.array(
            [0, 0, 0.1] + [0.15] * 6 + [0.2, 0, 0.3] + [0.5] * 6
        )
        fresh[:, 1] += STAND_HEIGHT + 0.03 - MODEL_HEIGHT
        fresh[:, 3:9] += np.array(STAND_JOINTS)
        self.state = np.where(mask[:, None], fresh, self.state)
        keep = torch.tensor(~mask)
        self.last_action = self.last_action * keep.unsqueeze(-1)
        self.time = self.time * keep
        phase = torch.tensor(self.rng.uniform(0, 2 * np.pi, n), dtype=torch.float32)
        self.goal = torch.stack(
            [self.goal[:, 0], torch.where(keep, self.goal[:, 1], phase)], dim=-1
        )
        self._change_speed(mask)
