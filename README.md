# Curriculum Learning for Robotic Manipulation

**Question:** Does pretraining on harder tasks transfer better than pretraining on easier ones?

**Answer:** Yes. Pretraining on hard tasks gave the best transfer to unseen tasks. Easy-only and curriculum pretraining did no better than training from scratch.

Slides: [docs/Pretraining Task Difficulty & Generalization in Robotic Manipulation.pdf](docs/Pretraining%20Task%20Difficulty%20%26%20Generalization%20in%20Robotic%20Manipulation.pdf)

Presentation video: [docs/Final_presentation.mp4](docs/Final_presentation.mp4)

## Setup

- Robot: 7-DoF Franka Panda in MuJoCo MJX (`mujoco_playground`)
- Algorithm: Brax PPO
- Tasks: 50 manipulation tasks in 7 skill families (listed in [TASKS.md](TASKS.md))
- All tasks share one 155-D observation space, one 8-D action space, and one keypoint reward. No per-task reward shaping.

## Method

**Phase 1: Measure difficulty.** Train PPO from scratch on each of the 50 tasks (3 seeds, 40M steps, 500-step episodes, 2048 envs, same hyperparameters for all). Rank tasks by area under the learning curve (`D_auc`), steps to 50%/80% success, and final success.

**Phase 2: Pretrain and transfer.** Hold out 14 tasks (8 learnable, 6 ultra-hard, all 7 families covered). Build five 6-task pretraining pools: `easy`, `medium`, `hard`, `uniform`, `curriculum`. Pretrain each for 120M steps (3 seeds), then fine-tune on the held-out tasks and measure success at 0, 5M, 10M, 20M, and 40M steps. Compare against the Phase 1 from-scratch runs.

## Results

Mean success on the 14 held-out tasks, 3 seeds:

| Pretraining | 0-shot | 5M | 10M | 20M | 40M | ΔD_AUC @40M | p vs. scratch |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Hard | 26.3% | 33.4% | 43.4% | 51.0% | 59.1% | +0.271 | 0.009 |
| Medium | 15.4% | 24.0% | 33.3% | 45.5% | 51.7% | +0.196 | 0.023 |
| Uniform | 2.8% | 11.1% | 21.4% | 28.0% | 41.0% | +0.051 | 0.203 |
| Scratch | 0.0% | 3.6% | 11.6% | 25.2% | 35.6% | 0.000 | — |
| Easy | 1.0% | 5.4% | 12.6% | 26.0% | 34.4% | +0.008 | 0.779 |
| Curriculum | 2.9% | 7.0% | 16.6% | 24.8% | 31.9% | -0.002 | 0.933 |

Figures and per-run metrics are in [runs/](runs/): Phase 1 figures in `runs/phase1_calibration_final/report/`, Phase 2 figures in `runs/phase2_report_3seed/`.

## Pretrained weights

Weights for all 393 runs are on Hugging Face: [ynkos/curriculum-learning-panda](https://huggingface.co/ynkos/curriculum-learning-panda). The folders match `runs/`, so you can evaluate or fine-tune without retraining.

```python
from huggingface_hub import hf_hub_download
path = hf_hub_download("ynkos/curriculum-learning-panda", "phase2_pretrain/hard/seed_0/params.pkl")
```

Fine-tune from it on a task:

```bash
python -m curriculum_learning.train_baseline --task <Task> --restore_params_path <path>
```

See the Hugging Face page for the file layout and how to load a policy.

## Install

```bash
pip install -r requirements.txt huggingface_hub
```

## Layout

```text
curriculum_learning/
  rewards.py            # Shared keypoint reward and 155-D observation
  env_base.py           # MuJoCo scene helpers
  mjx_collision_ext.py  # Cylinder-box collider for CPU JAX tests
  train_baseline.py     # Single-task PPO (scratch or fine-tune)
  train_multitask.py    # Multi-task PPO, including staged curriculum
  eval_transfer.py      # Zero-shot and fine-tuning evaluation
  phase2_splits.py      # Task splits built from Phase 1 rankings
  logging_utils.py      # Metrics, checkpoints, summary tables
  tasks/                # The 50 tasks

scripts/                # Sweep launchers (local and Modal), analysis, plots
runs/                   # Per-run metrics, summary tables, report figures (weights on Hugging Face)
docs/                   # Presentation slides (PDF) and video
TASKS.md                # Task list
```
