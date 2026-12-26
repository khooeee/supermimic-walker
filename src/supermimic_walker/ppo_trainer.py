"""The usual way to train such a controller: PPO, trial and error in the simulator."""

import torch
from torch import nn
from torch.distributions import Normal, kl_divergence

from supermimic_walker.body import NUM_ACTIONS
from supermimic_walker.config import Config
from supermimic_walker.critic import Critic
from supermimic_walker.policy import Policy
from supermimic_walker.speed_task import SpeedTask
from supermimic_walker.walker_sim import WalkerSim


class PpoTrainer:
    """Common defaults for robot control; same networks and simulator as SuperMimic."""

    ROLLOUT, EPOCHS, MINIBATCHES = 24, 5, 4
    CLIP = 0.2

    def __init__(self, cfg: Config):
        torch.manual_seed(cfg.seed)
        self.cfg, self.task, self.sim_steps = cfg, SpeedTask(cfg.device), 0
        self.sim = WalkerSim(cfg.ppo_envs, seed=cfg.seed)
        self.policy = Policy(cfg.policy_hidden).to(cfg.device)
        self.critic = Critic(cfg.critic_hidden).to(cfg.device)
        start = torch.full((NUM_ACTIONS,), cfg.ppo_start_std, device=cfg.device)
        self.log_std = nn.Parameter(start.log())
        self.lr = 1e-3
        params = [*self.policy.parameters(), *self.critic.parameters(), self.log_std]
        self.optimizer = torch.optim.Adam(params, lr=self.lr)

    def iterate(self, progress: float) -> dict[str, torch.Tensor]:
        """One round. PPO sets its own learning rate, so `progress` is not used."""
        batch = self._collect()
        size = len(batch["advantage"])
        for _ in range(self.EPOCHS):
            order = torch.randperm(size, device=self.cfg.device)
            for index in order.chunk(self.MINIBATCHES):
                self._update({name: value[index] for name, value in batch.items()})
        self.policy.normalizer.update(batch["obs"])
        self.critic.normalizer.update(batch["critic_obs"])
        return {"std": self.log_std.exp().mean().detach(), "lr": torch.tensor(self.lr)}

    @torch.no_grad()
    def _collect(self) -> dict[str, torch.Tensor]:
        device, steps = self.cfg.device, []
        for _ in range(self.ROLLOUT):
            now = {name: value.to(device) for name, value in self.sim.observe().items()}
            told = (now["last_action"], now["goal"])
            obs = self.task.actor_obs(now["state"], *told)
            critic_obs = self.task.critic_obs(now["state"], *told, now["context"])
            mean = self.policy(obs)
            dist = Normal(mean, self.log_std.exp())
            action = dist.sample()
            result = self.sim.step(action)
            result = {name: value.to(device) for name, value in result.items()}
            final = self.task.critic_obs(
                result["final_state"],
                result["action"],
                self.task.advance(now["goal"]),
                now["context"],
            )
            steps.append(
                {
                    "obs": obs,
                    "critic_obs": critic_obs,
                    "action": action,
                    "mean": mean,
                    "log_prob": dist.log_prob(action).sum(-1),
                    "value": self.critic(critic_obs),
                    "next_value": self.critic(final) * ~result["terminated"],
                    "reward": result["reward"],
                    "ended": result["terminated"] | result["truncated"],
                }
            )
        self.sim_steps += self.ROLLOUT * self.cfg.ppo_envs
        return self._add_advantages(steps)

    def _add_advantages(self, steps: list[dict]) -> dict[str, torch.Tensor]:
        gamma, advantage = self.cfg.gamma, 0.0
        for step in reversed(steps):
            delta = step["reward"] + gamma * step["next_value"] - step["value"]
            advantage = delta + gamma * self.cfg.lam * ~step["ended"] * advantage
            step["advantage"], step["return"] = advantage, advantage + step["value"]
        batch = {name: torch.cat([step[name] for step in steps]) for name in steps[0]}
        batch["std"] = self.log_std.exp().expand_as(batch["mean"]).clone()
        spread = batch["advantage"].std() + 1e-8
        batch["advantage"] = (batch["advantage"] - batch["advantage"].mean()) / spread
        return batch

    def _update(self, b: dict[str, torch.Tensor]) -> None:
        dist = Normal(self.policy(b["obs"]), self.log_std.exp())
        with torch.no_grad():
            kl = kl_divergence(Normal(b["mean"], b["std"]), dist).sum(-1).mean().item()
            if kl > 2 * self.cfg.ppo_target_kl:
                self.lr = max(1e-5, self.lr / 1.5)
            elif kl < self.cfg.ppo_target_kl / 2:
                self.lr = min(1e-2, self.lr * 1.5)
            self.optimizer.param_groups[0]["lr"] = self.lr
        ratio = (dist.log_prob(b["action"]).sum(-1) - b["log_prob"]).exp()
        clipped = ratio.clamp(1 - self.CLIP, 1 + self.CLIP)
        gain = torch.minimum(ratio * b["advantage"], clipped * b["advantage"]).mean()
        value_loss = (self.critic(b["critic_obs"]) - b["return"]).pow(2).mean()
        self.optimizer.zero_grad(set_to_none=True)
        (value_loss - gain).backward()
        # Clipped apart, so large value errors do not shrink the policy's step.
        nn.utils.clip_grad_norm_([*self.policy.parameters(), self.log_std], 1.0)
        nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.optimizer.step()
