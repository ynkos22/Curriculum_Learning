# Curriculum Learning for Robotic Manipulation

Does pretraining on harder tasks lead to better generalization than pretraining on easier ones?

This repo tests that question on a 7-DoF Franka Emika Panda arm in MuJoCo MJX (`mujoco_playground`) with Brax PPO across 50 manipulation tasks spanning 7 skill families. All tasks share the same 155-D observation space, 8-D delta-position action space, and a single keypoint-based reward function (no per-task reward shaping).

## Experiment Overview

**Phase 1 — Difficulty Calibration (50 tasks, 3 seeds each)**
Rather than guessing task difficulty, we train single-task PPO from scratch on all 50 tasks under identical hyperparameters (`episode_length=500`, `40M` steps, `2048` parallel envs) and rank them empirically by area under the learning curve (`D_auc`), sample efficiency (`T_50`, `T_80`), and final success rate (`S_final`).

**Phase 2 — Multi-Task Pretraining & Transfer (5 conditions, 3 seeds each)**
Using the Phase 1 rankings, we hold out 14 unseen tasks (8 learnable, 6 ultra-hard, covering all 7 skill families) and construct matched 6-task pretraining pools (`easy`, `medium`, `hard`, `uniform`, `curriculum`). Each model is pretrained for `120M` total environment steps, then evaluated on the 14 held-out tasks at `0`, `5M`, `10M`, `20M`, and `40M` fine-tuning steps against the Phase 1 from-scratch baseline.

### Summary of 3-Seed Transfer Results (14 Held-Out Tasks)

| Pretraining Condition | 0-shot | 5M | 10M | 20M | 40M | $\Delta D_{\text{AUC}}$ @40M | $p$ vs. Scratch |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Hard-Only | 26.3% | 33.4% | 43.4% | 51.0% | 59.1% | +0.271 | 0.009 |
| Medium-Only | 15.4% | 24.0% | 33.3% | 45.5% | 51.7% | +0.196 | 0.023 |
| Uniform Mix | 2.8% | 11.1% | 21.4% | 28.0% | 41.0% | +0.051 | 0.203 |
| From Scratch | 0.0% | 3.6% | 11.6% | 25.2% | 35.6% | 0.000 | — |
| Easy-Only | 1.0% | 5.4% | 12.6% | 26.0% | 34.4% | +0.008 | 0.779 |
| Curriculum | 2.9% | 7.0% | 16.6% | 24.8% | 31.9% | -0.002 | 0.933 |

## Repo Structure

```text
curriculum_learning/
  rewards.py            # Shared multi-entity keypoint reward and 155-D obs builder
  env_base.py           # MuJoCo scene utilities
  mjx_collision_ext.py  # (CYLINDER, BOX) collider for CPU JAX tests
  train_baseline.py     # Single-task PPO trainer (from scratch or fine-tuning)
  train_multitask.py    # Simultaneous multi-task PPO trainer (and staged curriculum)
  eval_transfer.py      # Zero-shot and fine-tuning evaluation runner
  phase2_splits.py      # Deterministic task splits derived from Phase 1 rankings
  logging_utils.py      # Metrics, checkpointing, and summary table builders
  tasks/                # 50 Panda tasks across 7 skill families

scripts/                # Sweep, analysis, plotting, and notebook generation scripts
docs/                   # Methodology, Phase 2 design, and engineering log
tests/                  # Unit and smoke tests (CPU JAX backend)
TASKS.md                # Full list of all 50 tasks
```

## Running Tests

```bash
pytest tests/test_method_a.py tests/test_phase1_pipeline.py tests/test_phase2_splits.py tests/test_transfer_pipeline.py tests/test_analyze_phase2_transfer.py -v
```
