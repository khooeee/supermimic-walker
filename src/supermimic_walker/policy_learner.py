"""Step 3 of the loop: improve the policy inside the world model (Eq. 2 and 3)."""

import torch

from supermimic_walker.config import Config
from supermimic_walker.critic import Critic
from supermimic_walker.optimizers import Optimizers
from supermimic_walker.policy import Policy
from supermimic_walker.speed_task import SpeedTask
from supermimic_walker.world_model import WorldModel


class PolicyLearner:
    def __init__(self, policy: Policy, critic: Critic, world_model: WorldModel, cfg: Config):
        self.policy, self.critic, self.world_model, self.cfg = policy, critic, world_model, cfg
        self.task = SpeedTask(cfg.device)
        self.policy_optimizers = Optimizers(policy, cfg.lr, betas=(0.9, 0.95))
        self.critic_optimizers = Optimizers(critic, cfg.lr)
        self.max_value = 1 / (1 - cfg.gamma)  # the most reward that can ever be left

    def update(self, start: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        self.world_model.requires_grad_(False)
        self.critic.requires_grad_(False)
        objective, rollout = self.imagine(start)
        grad_norm = self.policy_optimizers.step(-objective.mean(), clip_value=0.1)
        return {
            "imagined_return": objective.mean().detach(),
            "grad_norm": grad_norm,
            "critic_loss": self._fit_critic(*rollout),
        }

    def imagine(self, start: dict[str, torch.Tensor]):
        """Play the policy inside the world model, keeping every step differentiable."""
        cfg, task = self.cfg, self.task
        state, last_action = start["state"], start["last_action"]
        goal, context = start["goal"], start["context"]
        objective, survival = 0.0, 1.0
        observations, rewards, dones = [], [], []
        for t in range(cfg.horizon):
            observations.append(task.critic_obs(state, last_action, goal, context).detach())
            action = self.policy(task.actor_obs(state, last_action, goal))
            state = self.world_model(state, action, context)
            reward = task.reward(state, action, last_action, goal)
            done = task.soft_termination(state)
            last_action, goal = action, task.advance(goal)
            objective = objective + cfg.gamma**t * survival * reward
            survival = survival * (1 - done)
            rewards.append(reward.detach())
            dones.append(done.detach())
        last = task.critic_obs(state, last_action, goal, context)
        value = self.critic(last).clamp(max=self.max_value)
        objective = objective + cfg.gamma**cfg.horizon * survival * value
        observations.append(last.detach())
        return objective, (torch.stack(observations), torch.stack(rewards), torch.stack(dones))

    def _fit_critic(self, observations, rewards, dones) -> torch.Tensor:
        cfg = self.cfg
        self.critic.requires_grad_(True)
        with torch.no_grad():
            values = self.critic(observations)
            target, targets = values[-1], []
            for t in reversed(range(cfg.horizon)):
                blend = (1 - cfg.lam) * values[t + 1] + cfg.lam * target
                target = rewards[t] + cfg.gamma * (1 - dones[t]) * blend
                targets.append(target)
            targets = torch.stack(targets[::-1]).clamp(max=self.max_value).flatten()
        inputs, total = observations[:-1].flatten(0, 1), 0.0
        for _ in range(cfg.critic_epochs):
            order = torch.randperm(len(targets), device=targets.device)
            for index in order.chunk(cfg.critic_minibatches):
                loss = (self.critic(inputs[index]) - targets[index]).pow(2).mean()
                self.critic_optimizers.step(loss)
                total = total + loss.detach()
        return total / (cfg.critic_epochs * cfg.critic_minibatches)
