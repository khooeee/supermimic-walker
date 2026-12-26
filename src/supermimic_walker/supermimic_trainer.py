"""The SuperMimic loop: collect, fit the world model, improve the policy (Alg. A.1)."""

import math

import torch

from supermimic_walker.config import Config
from supermimic_walker.critic import Critic
from supermimic_walker.policy import Policy
from supermimic_walker.policy_learner import PolicyLearner
from supermimic_walker.replay_buffer import ReplayBuffer
from supermimic_walker.speed_task import SpeedTask
from supermimic_walker.walker_sim import WalkerSim
from supermimic_walker.world_model import WorldModel
from supermimic_walker.world_model_learner import WorldModelLearner


class SuperMimicTrainer:
    def __init__(self, cfg: Config):
        torch.manual_seed(cfg.seed)
        self.cfg, self.task = cfg, SpeedTask(cfg.device)
        self.sim = WalkerSim(cfg.num_envs, seed=cfg.seed)
        self.buffer = ReplayBuffer(cfg.buffer_steps, cfg.num_envs, cfg.device)
        self.world_model = WorldModel(cfg.wm_hidden).to(cfg.device)
        self.policy = Policy(cfg.policy_hidden).to(cfg.device)
        self.critic = Critic(cfg.critic_hidden).to(cfg.device)
        self.world_model_learner = WorldModelLearner(self.world_model, cfg)
        self.policy_learner = PolicyLearner(self.policy, self.critic, self.world_model, cfg)
        self.sim_steps = 0

    def iterate(self, progress: float) -> dict[str, torch.Tensor]:
        """One round. `progress` runs from 0 to 1 over training and sets the learning rate."""
        self._set_learning_rate(progress)
        self._collect()
        while self.buffer.filled <= self.cfg.window:
            self._collect()
        world_model_loss = self.world_model_learner.update(self.buffer)
        start = self.buffer.sample(1, self.cfg.policy_batch_size)
        stats = self.policy_learner.update({name: value[0] for name, value in start.items()})
        return {"world_model_loss": world_model_loss, **stats}

    def _set_learning_rate(self, progress: float) -> None:
        floor = self.cfg.final_lr_share
        share = floor + (1 - floor) * (1 + math.cos(math.pi * min(progress, 1.0))) / 2
        for optimizers in (
            self.world_model_learner.optimizers,
            self.policy_learner.policy_optimizers,
            self.policy_learner.critic_optimizers,
        ):
            optimizers.set_lr(share * self.cfg.lr)

    @torch.no_grad()
    def _collect(self) -> None:
        frames = []
        for _ in range(self.cfg.collect_steps):
            now = {name: value.to(self.cfg.device) for name, value in self.sim.observe().items()}
            action = self.policy(self.task.actor_obs(now["state"], now["last_action"], now["goal"]))
            action = action + self.cfg.action_noise * torch.randn_like(action)
            result = self.sim.step(action)
            now["action"] = result["action"].to(self.cfg.device)
            now["done"] = (result["terminated"] | result["truncated"]).to(self.cfg.device)
            self.buffer.insert(now)
            frames.append(now)
        self.sim_steps += self.cfg.collect_steps * self.cfg.num_envs
        self._update_normalizers({k: torch.cat([f[k] for f in frames]) for k in frames[0]})

    def _update_normalizers(self, seen: dict[str, torch.Tensor]) -> None:
        state, last_action, goal = seen["state"], seen["last_action"], seen["goal"]
        context = seen["context"]
        self.world_model.normalizer.update(self.world_model.inputs(state, seen["action"], context))
        self.policy.normalizer.update(self.task.actor_obs(state, last_action, goal))
        self.critic.normalizer.update(self.task.critic_obs(state, last_action, goal, context))
