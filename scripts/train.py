"""Train one controller and print its progress: uv run scripts/train.py"""

import argparse
from pathlib import Path

import torch

from supermimic_walker.config import Config
from supermimic_walker.run_experiment import run_experiment

ITERATIONS = {"supermimic": 1000, "ppo": 600}  # about a minute and a half each on an M5


def show(score: dict[str, float]) -> None:
    print(
        f"round {score['iteration']:>5}  {score['sim_steps'] / 1e6:5.2f}M sim steps  "
        f"score {score['return']:.3f}  falls {score['fall_rate']:6.1%}  "
        f"speed off by {score['speed_error']:.2f} m/s",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=ITERATIONS, default="supermimic")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--iterations", type=int)
    args = parser.parse_args()
    iterations = args.iterations or ITERATIONS[args.method]
    trainer, _ = run_experiment(args.method, Config(seed=args.seed), iterations, show)
    path = Path("runs") / f"{args.method}-{args.seed}.pt"
    path.parent.mkdir(exist_ok=True)
    world_model = getattr(trainer, "world_model", None)
    torch.save(
        {
            "policy": trainer.policy.cpu().state_dict(),
            "world_model": world_model and world_model.cpu().state_dict(),
        },
        path,
    )
    print("Saved", path)
