# Pilot Diagnostics, Engineering Issues & Scientific Iteration Log

This document records every technical, physical, and algorithmic issue discovered during early pilot runs of **`Curriculum_Learning`**, along with quantitative evidence, root-cause analysis, and the exact global fix applied. Preserving this record supports transparent reporting and ablation analysis later.

---

## Summary Table: Pilot v1 vs. Pilot v2

| Task | $M$ | Pilot v1 Outcome (10M steps, T4, `v1` config) | Issue Revealed | Pilot v2 Outcome (20M steps, `v2` config) |
|---|---:|---|---|---|
| `PushCubeShort` | 1 | Solved cleanly (5M steps, `impl="jax"`, T4) | Slow `impl="jax"` (~1.5k steps/s) | *(Pending v2 run)* |
| `OpenDrawer` | 1 | `96.9%` sustained success, **invalid physics** | Arm links (`link5`–`link7`) had `contype=0` and phased through thin `mjx_cabinet` plate | *(Pending v2 run)* |
| `PickPlaceCube6DoF` | 1 | `35.9%` sustained success, `kp = 3.29 cm` (still climbing at 10M) | Under-powered PPO (`lr=3e-4`, `gamma=0.97`, `H=150`) + `k_kp=8.0` gradient saturation | *(Pending v2 run)* |
| `StackTwoCubes` | 2 | `0.0%` success; froze at `ee = 3.26 cm` | Hover local optimum (`alpha=0.25` vs `beta/M=0.375`) + CUDA OOM on Task 3 (`NUM_ENVS=1024`) | *(Pending v2 run)* |

---

## Detailed Issue Log

### Issue 1 — Physics Exploit Caught by Visual Audit (`OpenDrawer` Arm Ghosting)
* **Category:** Simulator / Embodiment Physics
* **Symptom:** In Pilot v1, `OpenDrawer` reached `96.9%` sustained episode success rapidly, **but inspecting `rollout.mp4` revealed the Panda forearm/wrist passing straight through the translucent green cabinet plate** and pushing from behind.
* **Root Cause:**
  1. In DeepMind's MJX `mjx_panda.xml`, all upper arm and wrist meshes (`link0`–`link7`) have `contype=0, conaffinity=0` (visual-only for speed). Only `left_finger_pad`, `right_finger_pad`, and `hand_capsule` had collisions.
  2. DeepMind's `mjx_cabinet.xml` represents the cabinet as a single thin floating plate; their original `PandaOpenCabinet` hid ghosting via a hand-crafted `no_barrier_collision` reward penalty. Because our **Method A** strictly forbids per-task reward hacks, PPO exploited the missing collisions.
* **Global Fix Applied (`custom_panda_base.py`, `open_drawer.py`):**
  1. Injected 4 lightweight invisible collision capsules on `link4`–`link7` (`contype=0, conaffinity=3, group=3`) + enabled `hand_capsule` (`conaffinity=3`) across **every** custom Panda task. Because `(0 & 3) == 0`, robot links never self-collide while colliding solidly with the floor (`contype=1`) and all obstacles/objects (`contype=2` or `3`).
  2. Replaced `mjx_cabinet.xml` with a physically solid enclosed tabletop drawer housing (5 static outer box walls + sliding inner drawer tray + standoff front handle with 4 cm finger clearance).
* **Research Takeaway:** Quantitative success curves alone are insufficient in RL benchmarks—automated `rollout.mp4` and `rollout_keyframes.png` visual auditing is essential to rule out simulator exploits before locking a task bank.

---

### Issue 2 — Multi-Entity Hover Local Optimum & Distance-Reward Saturation (`StackTwoCubes`, `PickPlaceCube6DoF`)
* **Category:** Controlled Reward Calibration (Method A)
* **Symptom:**
  * On `StackTwoCubes` ($M=2$), PPO converged to a local optimum hovering `~3.26 cm` from Cube A without ever grasping/moving it (`0.0%` success).
  * On `PickPlaceCube6DoF`, error plateaued near `3.29 cm` (just outside the `3.0 cm` success threshold) while still slowly improving at 10M steps.
* **Root Cause:**
  1. Under v1 constants (`alpha=0.25, beta=0.75`), for $M=2$ each entity only contributes `beta / M = 0.375` while hovering near an unsolved entity yields `alpha = 0.25` for zero risk—creating a strong local attractor when grasping is risky.
  2. `k_kp = 8.0` caused `1 - tanh(8.0 * d)` to saturate very flat beyond `~20 cm` (`1 - tanh(2.4) ≈ 0.016`), starving early exploration gradients on wide-workspace 6-DoF and multi-object tasks.
* **Global Fix Applied (`rewards.py` — frozen across all 50 tasks):**
  * Adjusted frozen Method A constants once before full calibration to **`alpha = 0.10`, `beta = 0.90`** (9:1 goal-to-reach ratio) and **`k_kp = 5.0`** (smooth, non-saturating gradient across `0–40 cm`).
* **Research Takeaway:** A universal reward shared across $M \in \{1, 2, 3\}$ tasks must keep the reach-shaping weight $\alpha$ small relative to $\beta / M_{\max}$ so multi-entity tasks do not stall in a reach-only local optimum.

---

### Issue 3 — Fixed Baseline PPO Floor Effect on Hard Tasks
* **Category:** Baseline RL Hyperparameters & Horizon
* **Symptom:** `PickPlaceCube6DoF` reached `kp = 3.29 cm` (`35.9%` success) and was still climbing steeply when the 10M-step budget ended; `StackTwoCubes` ($M=2$) also needs more time per episode to execute two sequential pick-and-place motions cleanly.
* **Root Cause:** Pilot v1 used conservative defaults (`lr=3e-4`, `entropy_cost=1e-2`, `discounting=0.97`, `episode_length=150`, `budget_steps=10M`). At `dt=0.02 s`, `150` steps is only `3.0 s` of physical time—tight for 2-object stacking—and `discounting=0.97` has an effective horizon of only `~33` steps (`0.66 s`), making PPO myopic on multi-stage tasks.
* **Global Fix Applied (`train_baseline.py`, `run_calibration_sweep.py`):**
  * Aligned fixed PPO defaults with DeepMind's Panda manipulation recipe: **`learning_rate=1e-3`, `entropy_cost=2e-2`, `discounting=0.99` (effective horizon ~100 steps / 2.0 s), `num_minibatches=16`, `episode_length=200` (4.0 s), `budget_steps=20_000_000`**.
  * Retained early stopping (`>= 95%` sustained success for 3 consecutive evals) so easy tasks still finish in ~1–2 minutes without wasting compute.
* **Research Takeaway:** While hyperparameters must remain strictly frozen across all 50 tasks, validating them on the hardest multi-stage pilot tasks first prevents an artificial "floor effect" where solvable hard tasks collapse to 0%.

---

### Issue 4 — GPU VRAM OOM Across Sequential Tasks on T4 (15 GB)
* **Category:** GPU Parallelization & Memory Management
* **Symptom:** Running multiple tasks sequentially inside one Python process on a 15 GB Tesla T4 at `NUM_ENVS=1024` triggered CUDA Out-Of-Memory on Task 3 (`StackTwoCubes`).
* **Root Cause:**
  1. Default `naconmax = 12 * 8192 = 98,304` over-allocated contact buffers for 1–2 object tabletop scenes.
  2. Warp (`warp-lang`) CUDA mempools and JAX/XLA compiled buffers accumulate across distinct environments inside a single long-lived Python process, even after `jax.clear_caches()`.
* **Global Fix Applied (`custom_panda_base.py`, task configs, `run_calibration_sweep.py`):**
  1. Reduced `naconmax` to `24 * 1024` (24,576 — ample headroom for 1–3 primitive objects without wasting VRAM).
  2. Added **per-job subprocess isolation** in `run_calibration_sweep.py` (`--in_process` optional) so each `(task, seed)` exits its OS process cleanly and returns 100% of CUDA memory before the next task starts.

---

### Issue 5 — Physics Backend Throughput (`impl="jax"` vs. `impl="warp"`)
* **Category:** GPU Parallelization Performance
* **Evidence:**
  * Same Tesla T4 GPU: `impl="jax"` achieved `~1,465 env steps/sec` (~15–20 min for 5M steps).
  * Switching to `impl="warp"` (native CUDA kernels via `resolve_impl("auto")`) achieved **`~72,000 env steps/sec`** (~4 min for 10M steps) — a **~40×–50× speedup**!
* **Fix Applied:** `resolve_impl("auto")` selects `"warp"` automatically on CUDA GPUs and `"jax"` on CPU-only machines.

---

### Issue 6 — Package Ecosystem & Colab Compatibility Fixes
1. **`playground >= 1.0` Breaking Architecture Change:** Unpinned `pip install playground` pulled `v1.1.0` (which migrated to `mujoco-warp`/`reaf` and requires C++ builds on Windows). Pinned `"playground>=0.0.4,<1.0.0"`, `"mujoco>=3.2.0,<4.0.0"`, `"mujoco-mjx>=3.2.0,<4.0.0"` in `requirements.txt` and notebook Cell 1.
2. **JAX ≥ 0.11 Deprecations vs. Brax 0.14 / Colab Flax:** JAX 0.11 removed `jax.device_put_replicated` and `jax.core.get_opaque_trace_state`. Added automatic shims in `_ensure_brax_jax_compat()` inside `train_baseline.py` and pinned `"flax>=0.12"` in Colab Cell 1.
3. **Headless OpenGL Rendering Order:** Importing `mujoco` before setting `os.environ["MUJOCO_GL"] = "egl"` caused `MjrContext` failure on headless Colab. Moved `MUJOCO_GL="egl"` to line 1 of Cell 1 before any `mujoco` import.

---

## Versioning Rule for Clean Experiment Data
**Never mix runs from different reward/physics/hyperparameter versions (e.g., Pilot v1 and Pilot v2) in the same `phase1_calibration/` directory**, even under different seeds (`seed_0` vs `seed_1`), because `rebuild_phase1_tables()` averages all `seed_*` folders per task into `task_rankings.csv`. Always isolate each protocol version in its own folder (e.g., `phase1_pilot_v1/`, `phase1_pilot_v2/`, and finally `phase1_calibration_final/`).
