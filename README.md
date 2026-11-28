# Curriculum_Learning

Investigating whether **pretraining task difficulty improves models' generalizable skills** on a **Franka Emika Panda** arm in **MuJoCo MJX / `mujoco_playground`** using GPU-parallel reinforcement learning (Google Colab Pro).

## Core Design Principles
1. **Strictly Controlled Reward Function (Method A):** Every task in the 50-task bank uses the exact same frozen multi-entity keypoint reward (`curriculum_learning/rewards.py`) with fixed constants and a uniform binary success threshold ($\epsilon = 3\text{ cm}$).
2. **Unified 155-D Observation Space:** Every task outputs the exact same fixed-size observation vector (Panda proprioception + 3 masked entity keypoint slots), so one policy network can train and transfer across any subset of tasks.
3. **Empirical Difficulty Calibration:** Rather than assuming task difficulty, we measure each task's learning curve (`steps_to_50pct`, `steps_to_80pct`, `success_auc`) with a standardized baseline PPO setup.

## Repository Layout
- `TASKS.md` — Full 50-task Method A Franka Panda specification across 7 skill families.
- `curriculum_learning/rewards.py` — Frozen Method A reward & unified 155-D observation builder.
- `curriculum_learning/env_base.py` — MuJoCo model introspection & base MJX wrapper interface.
- `curriculum_learning/tasks/push_cube_short.py` — Task #1 (`PushCubeShort`, `★`, $M=1$).
- `curriculum_learning/train_baseline.py` — Brax PPO baseline training, evaluation, and difficulty logging.
- `notebooks/01_baseline_push_cube_short.ipynb` — Ready-to-run Google Colab Pro notebook.
- `tests/test_method_a.py` — Local unit & MuJoCo physics verification tests.

## Quickstart (Google Colab Pro)
1. Upload or push this repository to GitHub and open `notebooks/01_baseline_push_cube_short.ipynb` in Google Colab with an **L4** or **A100** GPU runtime.
2. Run all cells to install `playground` + `brax`, verify `PushCubeShort`, train the baseline PPO policy (~2–4 min on L4/A100), inspect learning curves, and watch the rendered rollout video.

## Local Verification
```bash
pytest -v
```
