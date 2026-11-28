# Curriculum_Learning

Investigating whether **pretraining task difficulty improves models' generalizable skills** on a **Franka Emika Panda** arm in **MuJoCo MJX / `mujoco_playground`** using GPU-parallel Brax PPO (Modal L4 GPUs & Google Colab).

## Core Design Principles
1. **Strictly Controlled Reward Function (Method A):** All 50 tasks share the exact same frozen banked, cliff-free multi-entity keypoint reward (`curriculum_learning/rewards.py`, `METHOD_A_CONFIG`) with uniform binary success ($\max_i d_{\text{kp}} < 3\text{ cm}$ sustained over the final 5 steps) and zero per-task reward hacks.
2. **Unified 155-D Observation Space:** Every task outputs the same fixed-size observation vector (`build_unified_obs`: 35-D Panda proprioception + 3 masked 40-D entity keypoint slots), so one policy network can train and transfer across any subset of tasks.
3. **Empirical Difficulty Calibration (Phase 1):** Rather than assuming difficulty, all 50 tasks are calibrated under a frozen PPO budget (`H=500`, `B=40M`, `NUM_ENVS=2048` on L4/A100, 3 seeds) to rank tasks by $D_{\text{AUC}}$, $T_{50}$, $T_{80}$, and $S_{\text{final}}$.

## Repository Layout
- `TASKS.md` — Specification of all 50 Franka Panda tasks across 7 skill families.
- `curriculum_learning/` — Core package:
  - `rewards.py` — Frozen Method A reward (`METHOD_A_CONFIG`) & 155-D observation builder.
  - `env_base.py`, `mjx_collision_ext.py` — MuJoCo introspection & custom JAX `(CYLINDER, BOX)` collider.
  - `tasks/` — `custom_panda_base.py`, 5 pilot task modules, and 7 skill-family modules (`TASK_REGISTRY`: 50 tasks).
  - `train_baseline.py`, `logging_utils.py` — Brax PPO trainer, early stopping, video/keyframe rendering, and calibration table aggregation.
- `scripts/` — Execution & reporting CLIs:
  - `modal_calibration_sweep.py` — Primary parallel Modal L4 sweep runner (isolated subprocess per job, persistent Modal Volume `curriculum-learning-phase1`).
  - `run_calibration_sweep.py` — Local / single-GPU sharded sweep runner.
  - `generate_report_assets.py` — Publication figures (`fig1`–`fig4`), Markdown/LaTeX tables, and summary report.
  - `sync_notebooks.py` — Bundler for the standalone Colab fallback notebook (`notebooks/03_phase1_50task_sweep.ipynb`).
- `docs/` — Living research & engineering documentation:
  - `METHODOLOGY.md` — Frozen experimental protocol, equations, and metrics.
  - `ENGINEERING_LOG.md` — Living engineering & troubleshooting log of all issues faced and how they were solved (Issues 1–17).
  - `PROJECT_STATUS_AND_PLAN.md` — Current status, cloud storage map, Phase 1 results, and Phase 2 plan.
- `tests/` — Unit, pipeline, collider, and 50-task physics verification tests.

## Running Sweeps on Modal
```bash
# Run selected shards/seeds in parallel across Modal L4 GPUs:
modal run --detach scripts/modal_calibration_sweep.py --shards 0,1,2,3 --seeds 1,2

# Download persisted runs locally into runs/phase1_calibration_final/:
modal volume get --force curriculum-learning-phase1 phase1_calibration_final runs/
```

## Local Verification
```bash
pytest tests/test_method_a.py tests/test_phase1_pipeline.py tests/test_mjx_collision_ext.py -v
```
