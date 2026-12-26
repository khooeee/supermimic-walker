# SuperMimic walker

The training method from the SuperMimic paper (arXiv 2610.28480) on a flat, two-legged walker in MuJoCo, compared with PPO. The step after [supermimic-cartpole](https://github.com/khooeee/supermimic-cartpole). Results are in [README.md](README.md).

Check changes with `uv run ruff check . && uv run pytest -q`.

## Code map (`src/supermimic_walker/`)

- **Body and task:** `walker.xml` and `body.py` (the robot), `speed_task.py` (goal, reward, falling), `reference_gait.py` (the steps to imitate).
- **Simulator:** `walker_sim.py` (many walkers in MuJoCo), `walker_view.py` (one walker, for watching).
- **The method:** `supermimic_trainer.py` (the loop), `world_model.py` and `world_model_learner.py` (Eq. 1), `policy.py`, `critic.py` and `policy_learner.py` (Eq. 2 and 3), `replay_buffer.py`, `optimizers.py` (Muon and Adam).
- **Comparison:** `ppo_trainer.py`, `evaluate.py`, `run_experiment.py`. Every knob is in `config.py`.
- **`scripts/`:** `train.py`, `compare.py`, `plot.py`, `animate.py` and `watch.py`, which serves `demo/live.html`. Charts and numbers go to `results/`; saved controllers go to `runs/`, which git ignores.

## Rules

- MuJoCo runs on the processor and gives no gradients. The learner may only see what goes in and out.
- Both methods share the networks, simulator, reward and scoring. Tune them equally, and say in the README what was tried.
- Compare methods at equal training time, timed with nothing else running.
- When code that affects training changes, rerun `compare.py` and `plot.py` and update the README numbers together. Report every seed.
