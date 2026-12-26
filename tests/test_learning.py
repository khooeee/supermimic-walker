import torch

from supermimic_walker.config import Config
from supermimic_walker.ppo_trainer import PpoTrainer
from supermimic_walker.supermimic_trainer import SuperMimicTrainer

SMALL = Config(
    device="cpu",
    num_envs=32,
    wm_batch_size=64,
    policy_batch_size=32,
    horizon=6,
    ppo_envs=32,
    wm_hidden=(64, 64),
    policy_hidden=(64, 64),
    critic_hidden=(64, 64),
)


def test_the_world_model_learns_to_predict_the_simulator():
    trainer = SuperMimicTrainer(SMALL)
    for _ in range(8):
        trainer._collect()
    first = trainer.world_model_learner.update(trainer.buffer)
    for _ in range(40):
        last = trainer.world_model_learner.update(trainer.buffer)
    assert last < first / 3


def test_replay_windows_match_what_the_simulator_did():
    """The state after each stored action must be the next stored state."""
    trainer = SuperMimicTrainer(SMALL)
    for _ in range(8):
        trainer._collect()
    batch = trainer.buffer.sample(3, 50)
    moved = batch["state"][1:, :, 0] - batch["state"][:-1, :, 0]
    average_speed = (batch["state"][1:, :, 9] + batch["state"][:-1, :, 9]) / 2
    assert (moved - 0.02 * average_speed).abs().max() < 0.02
    assert torch.allclose(batch["last_action"][1:], batch["action"][:-1])


def test_gradient_reaches_every_policy_weight_through_the_imagined_steps():
    trainer = SuperMimicTrainer(SMALL)
    trainer.iterate(0.0)
    start = {k: v[0] for k, v in trainer.buffer.sample(1, 32).items()}
    trainer.policy.zero_grad()
    trainer.policy_learner.imagine(start)[0].sum().backward()
    assert all(p.grad.abs().sum() > 0 for p in trainer.policy.parameters())


def test_ppo_runs_a_round():
    trainer = PpoTrainer(SMALL)
    before = [p.clone() for p in trainer.policy.parameters()]
    trainer.iterate(0.0)
    assert trainer.sim_steps == 24 * 32
    assert any(not torch.equal(a, b) for a, b in zip(before, trainer.policy.parameters()))
