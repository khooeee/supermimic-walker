# SuperMimic walker

[SuperMimic](https://arxiv.org/abs/2610.28480) trains a humanoid robot's controller inside a learned copy of the simulator. This repo tries the same method on a flat, two-legged walker with 6 motors, and compares it with PPO, the usual trial-and-error method. It follows [supermimic-cartpole](https://github.com/khooeee/supermimic-cartpole), which explains the idea.

It trains on a laptop in about a minute and a half. It says nothing about the paper's humanoid results.

![The walker changing speed](results/walk.gif)

## The task

Walk at the speed asked for, from 0 to 2 m/s, without falling. The speed changes every few seconds. Every walker has a different floor grip, torso weight and motor strength, and the controller isn't told which.

Part of the reward is for matching a reference: a simple formula for alternating steps (`reference_gait.py`). It stands in for the recorded motions in the paper. Without it, the walker hit the right speed by galloping with one leg always in front.

## Results

Score is the share of the best possible reward over 10 seconds in MuJoCo, on 256 walkers not used in training. Each method got 90 seconds of training per run, on an Apple M5.

| | SuperMimic | PPO |
|---|---|---|
| Score (each of 3 runs) | 0.951, 0.950, 0.951 | 0.941, 0.942, 0.942 |
| Falls | none | none |
| Speed off by | 0.07 m/s | 0.08 m/s |
| Time to reach 0.90 | 18–30 s | 30 s |
| Time to reach 0.94 | 36–48 s | 78–90 s |
| Simulator steps used | 2.0 million | 5.4 million |

![Score against training time and simulator steps](results/methods.png)

**SuperMimic learns from far fewer simulator steps,** a bit over a third as many here. That matters more as the simulator gets slower. MuJoCo runs this walker so fast that the saving barely shows in training time.

**Most of its lead in score comes from the optimizer, not the method.** SuperMimic uses Muon for its hidden layers, as the official code does, while PPO uses Adam, as is usual. Swapping them, with one run each:

| | Adam | Muon and Adam |
|---|---|---|
| SuperMimic | 0.940 | 0.951 (3 runs) |
| PPO | 0.942 (3 runs) | 0.945 |

With the same optimizer they tie on Adam, and SuperMimic is slightly ahead on Muon.

**What was tuned.** Each method got a similar number of short trial runs. For SuperMimic these covered the learning rate (3e-4, 1e-3, 2e-3) and imagining 16 steps instead of 32. For PPO they covered the number of walkers (512, 1024, 2048), how far each round may move the policy, and how much it explores at first. The learning rate mattered most: at 3e-4 SuperMimic lost clearly to PPO.

## Run it

```bash
uv run scripts/train.py      # train one controller, about 2 minutes with scoring
uv run scripts/watch.py      # watch it live in a browser: set the speed, push it
uv run scripts/animate.py    # redraw the animation
uv run scripts/compare.py    # all 6 runs, about 8 minutes
uv run scripts/plot.py       # redraw the chart
```

Needs a Mac with Apple silicon. Change `device` in `src/supermimic_walker/config.py` to run elsewhere.

## What differs from the paper

- **Smaller everything:** 512 simulators instead of 4,096, networks 256 wide instead of 2,048, and about 1,000 updates instead of 320,000. `config.py` lists the paper's value next to each one.
- **Higher learning rate:** 2e-3 instead of 2e-4.
- **The controller sees more than a real robot could,** such as its own forward speed, with a little noise added.
- **Left out:** recorded motions, observation history, and practising hard motions more often.

## License

[MIT](LICENSE)
