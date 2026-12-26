"""Train one controller and record its score in the real simulator along the way."""

import time

import torch

from supermimic_walker.config import Config
from supermimic_walker.evaluate import evaluate
from supermimic_walker.ppo_trainer import PpoTrainer
from supermimic_walker.supermimic_trainer import SuperMimicTrainer

TRAINERS = {"supermimic": SuperMimicTrainer, "ppo": PpoTrainer}
EVALUATIONS = 15


def seconds_per_iteration(method: str, cfg: Config, iterations: int) -> float:
    """Training speed with nothing else running, after a short warm-up."""
    trainer = TRAINERS[method](cfg)
    for _ in range(5):
        trainer.iterate(0.0)
    torch.mps.synchronize()
    began = time.perf_counter()
    for _ in range(iterations):
        trainer.iterate(0.0)
    torch.mps.synchronize()
    return (time.perf_counter() - began) / iterations


def run_experiment(method: str, cfg: Config, iterations: int, on_score=lambda score: None):
    """Returns (trainer, record)."""
    torch.set_num_threads(1)
    trainer, scores = TRAINERS[method](cfg), []
    for i in range(iterations + 1):
        if i >= len(scores) * iterations / EVALUATIONS:
            score = {"iteration": i, "sim_steps": trainer.sim_steps}
            scores.append(score | evaluate(trainer.policy, cfg.device))
            on_score(scores[-1])
        if i < iterations:
            trainer.iterate(i / iterations)
    return trainer, {"method": method, "seed": cfg.seed, "scores": scores}
