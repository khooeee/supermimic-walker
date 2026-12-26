"""Every knob of a run. Comments give the paper's value where this differs."""

from dataclasses import dataclass


@dataclass
class Config:
    seed: int = 0
    device: str = "mps"
    # Data collection
    num_envs: int = 512  # paper: 4096
    collect_steps: int = 4  # simulator steps per environment between updates
    buffer_steps: int = 500  # paper: 1000 per environment
    action_noise: float = 0.1
    # World model
    window: int = 8  # k in Eq. 1
    wm_batches: int = 4  # paper: 10
    wm_batch_size: int = 512  # paper: 2048
    # Imagination and policy
    horizon: int = 32  # H in Eq. 2
    policy_batch_size: int = 512  # paper: 4096
    gamma: float = 0.99
    lam: float = 0.95
    critic_epochs: int = 5
    critic_minibatches: int = 4
    # Shared
    lr: float = 2e-3  # paper: 2e-4, for much larger networks
    final_lr_share: float = 0.03
    wm_hidden: tuple[int, ...] = (256, 256, 256)  # paper: (2048, 2048, 2048)
    policy_hidden: tuple[int, ...] = (256, 256)  # paper: (2048, 1024, 512, 256)
    critic_hidden: tuple[int, ...] = (256, 128)
    # PPO. Tried 512, 1024 and 2048 walkers; 512 learned fastest.
    ppo_envs: int = 512
    ppo_target_kl: float = 0.01  # how far each round may move the policy
    ppo_start_std: float = 0.5  # size of the random exploration at the start
