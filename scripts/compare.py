"""SuperMimic against PPO with equal training time: uv run scripts/compare.py

First times each method alone, then gives each the number of rounds that fit in the time budget.
The runs themselves share the machine, which changes how long they take but not what they learn.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from supermimic_walker.config import Config
from supermimic_walker.run_experiment import run_experiment, seconds_per_iteration

SEEDS = (0, 1, 2)


def job(method: str, seed: int, iterations: int, seconds: float) -> dict:
    _, record = run_experiment(method, Config(seed=seed), iterations)
    for score in record["scores"]:
        score["seconds"] = score["iteration"] * seconds
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=90, help="training time per run")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    jobs = []
    for method, sample in (("supermimic", 100), ("ppo", 40)):
        seconds = seconds_per_iteration(method, Config(), sample)
        iterations = round(args.seconds / seconds)
        print(f"{method}: {1000 * seconds:.0f} ms a round, {iterations} rounds", flush=True)
        jobs += [(method, seed, iterations, seconds) for seed in SEEDS]
    records = []
    with ProcessPoolExecutor(args.workers) as pool:
        for record in pool.map(job, *zip(*jobs, strict=True)):
            records.append(record)
            last = record["scores"][-1]
            print(
                f"{record['method']:10s} seed {record['seed']}  score {last['return']:.3f}  "
                f"falls {last['fall_rate']:.1%}  speed off by {last['speed_error']:.2f} m/s  "
                f"{last['sim_steps'] / 1e6:.1f}M sim steps",
                flush=True,
            )
    out = Path("results")
    out.mkdir(exist_ok=True)
    (out / "methods.json").write_text(json.dumps(records, indent=1) + "\n")
