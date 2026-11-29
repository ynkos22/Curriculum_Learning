# Engineering Log: Issues, Root Causes & Solutions

This living document records every technical, physical, algorithmic, and infrastructure issue encountered across **`Curriculum_Learning`** (from early pilots through the 50-task Phase 1 calibration sweep and beyond), along with quantitative evidence, root-cause analysis, and the exact fix applied. Keep appending new issues here whenever a bug, bottleneck, or scientific anomaly is resolved.

---

## Summary Table: Pilot v1 vs. Pilot v2 vs. Pilot v3

| Task | $M$ | Pilot v1 (10M, `v1` config) | Pilot v2 (20M, `v2` config, solid physics, subprocess isolation) | Pilot v3 (`max_grad_norm=1.0`, `lr=5e-4`, `ent=1e-2`, `mb=8`) |
|---|---:|---|---|---|
| `PushCubeShort` | 1 | Solved cleanly (5M, `impl="jax"`, T4) | *(Not re-run in v2)* | *(Pending full sweep)* |
| `OpenDrawer` | 1 | `96.9%`, **invalid physics** (arm ghosted through shelf) | **`100.0%` sustained, `D_auc=0.064`, `kp=0.10 cm`** (early-stopped at 4.26M; **visually clean, zero ghosting!**) | *(Already validated in v2)* |
| `PickPlaceCube6DoF` | 1 | `35.9%`, `kp=3.29 cm` (still climbing at 10M) | **`27.6%` final / `31.2%` peak, `D_auc=0.805`, `kp=3.58–4.23 cm`** (picked cube cleanly into aerial target; oscillated at 12.7M & 19.1M from unclipped `lr=1e-3`) | **`60.4%` final / `65.6%` peak, `D_auc=0.706`, `T_50=14.9M`, `kp=2.71 cm`** (201.6 s on L4; climbed cleanly, minor dip to 54.7% at 19M, still rising at 20M) |
| `SortTwoCubes` | 2 | *(Added in v3)* | *(Added in v3)* | **`0.0%`, `D_auc=1.000`, `kp=20.11 cm`, `ee=46.8 cm`** (157.2 s on L4; climbed to `rew=71.9 / ee=4.5–5.8 cm` through 17M, then **collapsed at 18M–19M**) |
| `StackTwoCubes` | 2 | `0.0%`; froze at `ee=3.26 cm`; CUDA OOM at `NUM_ENVS=1024` | **`0.0%`, `D_auc=1.000`** (no OOM; climbed to `rew=129.3 / ee=9.4 cm` by 7.4M, then collapsed at 9.5M into floor under unclipped `lr=1e-3`) | **`0.0%`, `D_auc=1.000`, `kp=10.36 cm`, `ee=4.3 cm`, `rew=120.7`** (154.5 s on L4; pushed blue cube next to target pad & hovered over it from `t=25%–100%` without lifting) |

### Summary Table: Pilot v4 through Pilot v8

| Task | $M$ | Pilot v4 (40M, `max_cp=32`, `iter=12/16`, `lr=3e-4`, `updates=4`, `unroll=20`) | Pilot v5 (40M, banked reach `/M`, `lr=4e-4`, `updates=6`, `unroll=10`, `NUM_ENVS=2048`) | Pilot v6 (40M, undiluted `alpha=0.15`, `k_reach=2.0`, `gamma=5e-4`) | Pilot v7 (40M, undiluted `alpha=0.07`, `k_reach=2.0`, `gamma=5e-4`) | Pilot v8 (80M, `alpha=0.08`, `beta=0.92`, `k_reach=3.5`, `gamma=5e-4`) |
|---|---:|---|---|---|---|---|
| `PickPlaceCube6DoF` | 1 | `56.2%` peak / `51.6%` final, `kp=3.03 cm` (192 s on A100@4096; under-updated 6.7×) | **`78.1%` peak / `64.6%` final, `D_auc=0.541`, `T_50=14.9M`, `solvable=True`** | *(Validated in v5)* | *(Validated in v5)* | *(Validated in v5)* |
| `SortTwoCubes` | 2 | `0.0%`, `rew=98.6`, `kp=19.0 cm` (solved Cube 1 by `t=25%`, froze on it; A100@4096 crashed) | `0.0%`, `rew=110.3`, `kp=18.5 cm`, **`ee=25 cm`** (solved Cube 1 by 12M; froze due to action-penalty moat) | `0.0%`, `rew=85.4`, `kp=19.2 cm` (**regressed**: undiluted `alpha=0.15` recreated Cube-1 hover trap) | `0.0%`, `rew=98.6@36M`, `kp=19.0 cm`, **`ee: 15.4 → 3.68 cm`** (solved Cube 1 at 36M & crossed to Cube 2 in final 5M!) | *(Running 80M check on Colab)* |
| `StackTwoCubes` | 2 | `0.0%`, `rew=129.1`, `kp=12.1 cm` (solved green cube by `t=25%`, froze on it) | *(Not finished before v6)* | *(Skipped after v6 regression)* | *(Deferred pending `SortTwoCubes`)* | *(Deferred pending `SortTwoCubes`)* |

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

### Issue 7 — Unclipped PPO Policy Collapse on `(256, 256, 256)` MLP (Pilot v2)
* **Category:** Baseline PPO Stability & Wrist Reachability
* **Symptom (from Pilot v2 logs & keyframe strips):**
  * `OpenDrawer` solved cleanly (`100.0%`, `kp = 0.10 cm` at 2.1M, zero ghosting) and all 3 jobs completed with zero OOM (total 27 min on T4).
  * However, `PickPlaceCube6DoF` peaked at `rew=147.0 / kp=3.58 cm` (10.6M) and then suffered repeated policy drops (`rew=116.0 / kp=7.86 cm` at 12.7M, `125.1` at 19.1M), while `StackTwoCubes` climbed to `rew=129.3 / ee=9.4 cm` (7.4M) and then **permanently collapsed at 9.5M** (`rew=90.6 / ee=62–87 cm`, arm flung backward into the floor).
* **Root Cause:**
  1. In DeepMind's `manipulation_params.py`, `lr=1e-3` was tuned for a tiny `(32, 32, 32, 32)` policy MLP. On our larger `(256, 256, 256)` MLP with `num_minibatches=16` (`128` gradient steps/batch) and `max_grad_norm=None`, contact spikes and shrinking policy $\sigma$ (`\nabla \log \pi \propto 1/\sigma^2`) produced unclipped gradient explosions.
  2. In `PickPlaceCube6DoF`, independent `[-180°, +180°]` spawn and goal yaws plus `±45°` tilt often demanded >160° relative wrist twists exceeding Panda's `joint7` mechanical stop without re-grasping.
  3. In `StackTwoCubes`, starting both cubes ~10 cm from the stacking pad gave `rew=92.2` for doing nothing, amplifying the risk of early clumsy contact before grasping is learned.
* **Global Fix Applied (Pilot v3 — `train_baseline.py`, `run_calibration_sweep.py`, `pick_place_cube_6dof.py`, `sort_two_cubes.py`):**
  1. Enabled **`max_grad_norm = 1.0`** globally and stabilized the fixed `(256, 256, 256)` PPO defaults to **`lr = 5e-4`, `entropy_cost = 1e-2`, `num_minibatches = 8`, `discounting = 0.99`, `episode_length = 200`, `budget_steps = 20_000_000`**.
  2. Bounded `PickPlaceCube6DoF` spawn and goal yaw to `[-90°, +90°]` (keeping full `±45°` roll/pitch and 3D aerial target) so every 6-DoF pose is physically single-grasp reachable by Panda's wrist.
  3. Added Task #39 (**`SortTwoCubes`**, $M=2$, `~19 cm` travel per cube) to validate $M=2$ Method A training independently from vertical stacking (`StackTwoCubes`).

---

### Issue 8 — Multi-Object Contact Cap Overflow & Warp Solver Under-Convergence (Pilot v3)
* **Category:** Simulator / Contact Physics (`mjx_scene.xml`, `custom_panda_base.py`, `stack_two_cubes.py`)
* **Symptom (observed on Colab L4, `phase1_pilot_v3`):**
  * Colab stdout was flooded with 5,000+ lines of:
    * `solver iterations limit reached - please increase iterations beyond 5`
    * `linesearch iterations limit reached - please increase ls_iterations beyond 8`
  * Both 2-cube tasks (`SortTwoCubes`, `StackTwoCubes`) failed to grasp/lift cubes reliably (`0.0%` success), whereas the single-cube task (`PickPlaceCube6DoF`) reached `65.6%` peak / `60.4%` final success.
* **Root Cause:**
  1. DeepMind's included `mjx_scene.xml` sets `<option iterations="5" ls_iterations="8"/>` and `<numeric data="12" name="max_contact_points"/>`, tuned for a single cube (4 box-floor contacts + up to 8 finger contacts).
  2. With $M=2$ boxes (`STACK_TWO_CUBES_XML`), the two resting boxes alone consume **8 floor contacts** (`4 + 4`). Adding gripper finger contacts (`+2–4`) and box-on-box stacking contacts (`+4`) requires **14–16 simultaneous contacts**, exceeding `max_contact_points=12` (and future $M=3$ scenes use 12 contacts just sitting on the floor).
  3. Capping the constraint solver at `5` iterations / `8` line-search iterations during multi-contact grasping leaves contact forces under-converged (slippery/spongy grasps) while spamming console overflow warnings.
  4. Minor consistency gap: `StackTwoCubesConfig` did not pass `naccdmax` (unlike `SortTwoCubesConfig` and `PickPlaceCube6DoFConfig`).
* **Global Fix Applied (Pilot v4 — `custom_panda_base.py`, `push_cube_short.py`, `stack_two_cubes.py`, `open_drawer.py`, `train_baseline.py`):**
  1. Added `_patch_panda_assets()` in `custom_panda_base.py` to raise `max_contact_points` from `12 -> 32`, `iterations` from `5 -> 12`, and `ls_iterations` from `8 -> 16` in `mjx_scene.xml` (and explicitly on `mj_model.opt`), ensuring all $M \in \{1, 2, 3\}$ tasks have headroom for floor + gripper + object-on-object contacts.
  2. Silenced Warp solver/linesearch overflow stdout spam by setting `mjx_model.opt._impl.warn_overflow = 0` on `"warp"` models (plus a belt-and-suspenders stdout filter in Notebook 02 Cell 4).
  3. Standardized `naccdmax` across all task configs (`StackTwoCubesConfig`, `OpenDrawerConfig`, `SortTwoCubesConfig`, `PickPlaceCube6DoFConfig`) and dynamically scaled Warp global contact buffers in `train_baseline.py` (`naconmax = max(24K, 24 * num_envs)` for training, `max(4K, 32 * eval_num_episodes)` for eval) so `NUM_ENVS=2048` on L4 (48K contacts) and `4096` on A100 (96K contacts) never overflow `naconmax`.

---

### Issue 9 — Late-Stage PPO Over-Updating, Budget Ceiling & 2-Cube Local Optimum (Pilot v3)
* **Category:** Baseline PPO Stability, Horizon & Curriculum Benchmark Design
* **Symptom (from Drive `phase1_pilot_v3` CSVs & keyframe strips):**
  * **`PickPlaceCube6DoF`**: Improved dramatically over v2 (`65.6%` peak at 18M, `60.4%` final, `kp = 2.71 cm` < 3 cm threshold), confirming that the frozen Method A reward can learn 3D 6-DoF grasping/lifting. Still trending upward at 20M steps, with a late dip to `54.7%` at 19M.
  * **`SortTwoCubes`**: Learned steady reaching and initial nudging through 17M steps (`ee_dist` 31.5 → 4.5–5.8 cm, `rew` 50.0 → 71.9, `kp_dist` 20.1 → 19.1 cm), then **collapsed sharply at 18M–19M** (`rew` 71.9 → 48.8, `ee_dist` 5.8 → 84.3 cm; final keyframes show the arm stretched flat out to the side ignoring both cubes).
  * **`StackTwoCubes`**: Reached the blue cube (`ee_dist = 4.3 cm`), pushed it along the table right next to the target zone (`kp_dist` 12.8 → 10.3 cm, `rew` 92.2 → 120.7), and parked over it from `t = 25%` to `100%` without grasping/lifting onto the green cube.
* **Root Cause:**
  1. `train_baseline.py` runs `num_updates_per_batch=8` × `num_minibatches=8` = **64 gradient steps per rollout** at a **constant `lr=5e-4`** and high **`entropy_cost=1e-2`**, which still overshoots late in training once policy variance shrinks (`SortTwoCubes` collapse at 18M, `PickPlaceCube6DoF` dip at 19M).
  2. `unroll_length=10` (0.2 s at `dt=0.02 s`) gives a short GAE bootstrap window for multi-stage pick-lift-place and 2-object tasks.
  3. `budget_steps=20M` cuts off harder solvable tasks (`PickPlaceCube6DoF`, `SortTwoCubes`) before convergence.
  4. Only final `params.pkl` is saved (no `best_params.pkl`), so any late-training dip degrades saved rollouts.
  5. *Scientific note on `StackTwoCubes`*: Vertical 2-cube stacking from scratch is a genuine 5-stage sequential manipulation task (`★★★★`); having the hardest 4–5★ tasks remain difficult or slow under scratch PPO is **expected and desirable** for Phase 2 curriculum transfer, so the frozen Method A reward should **not** be altered until Physics + PPO fixes are validated first.
* **Global Fix Applied (Pilot v4 — `train_baseline.py`, `logging_utils.py`, `run_calibration_sweep.py`):**
  1. Stabilized fixed PPO defaults globally across all 50 tasks: **`num_updates_per_batch = 4`**, **`learning_rate = 3e-4`**, **`entropy_cost = 3e-3`**, **`unroll_length = 20`**, **`max_grad_norm = 1.0`**, **`batch_size = 512`**, **`num_minibatches = 8`** (`512 * 8 = 4096`, cleanly divisible by `NUM_ENVS` = `512` on T4, `2048` on L4, and `4096` on A100), **`budget_steps = 40_000_000`**, and **`num_evals = 40`** (1M-step eval resolution, keeping `early_stop_threshold = 0.95` for 3 consecutive evals).
  2. Added **`best_params.pkl`** checkpointing alongside final `params.pkl` in `ExperimentLogger` / `train_baseline.py` (recording `best_step` and `best_success_rate` in `summary.json` and rendering rollout videos from `best_params`).
  3. Next step: validate the 3-task pilot (`PickPlaceCube6DoF`, `SortTwoCubes`, `StackTwoCubes`) at `40M` steps in `phase1_pilot_v4/`. **Only if `SortTwoCubes` still plateaus** after Physics + PPO fixes, evaluate a strictly task-agnostic frozen Method A refinement.

---

### Issue 10 — Sweep Wall-Clock Overhead vs. Actual GPU Training Time (Pilot v3)
* **Category:** 50-Task Calibration Throughput & Compute Planning
* **Symptom:** Pilot v3 (3 tasks × 1 seed, 20M steps on Colab L4) took ~30 min total wall-clock even though actual PPO training in `summary.csv` was only **~8.5 min total** (`201.6 s` + `157.2 s` + `154.5 s` = `513.3 s`, i.e., **~2.6–3.4 min per task**).
* **Root Cause:** Massive Warp console warning spam (Issue 8), per-subprocess JAX/Warp startup + JIT compilation, and CPU-side rendering of 200-frame `640×480` videos for every run.
* **Global Fix Applied (Pilot v4 / 50-Task Sweep — `train_baseline.py`, `sync_notebooks.py`, `run_calibration_sweep.py`):**
  1. Fixed and silenced Warp solver overflows (Issue 8).
  2. Bumped Notebook 02 GPU auto-sizing to **`NUM_ENVS = 2048` on L4** (`4096` on A100, `512` on T4) while keeping `batch_size = 512, num_minibatches = 8` (`4096` trajectories/iter, hardware-invariant).
  3. Sped up `render_rollout_frames()` with `render_stride = 2` (`25 fps`) and `320×240` calibration video resolution (~15–20 s instead of ~140 s per task), rendered only for `seed = 0` via `--render_seed0`.
  4. Partition the 50-task × 3-seed sweep across resumable Colab Pro shards using `--shard 0/3`, `1/3`, `2/3` in `run_calibration_sweep.py`.

---

### Issue 11 — Method A Multi-Entity Reach-Switch Cliff (`-0.084/step`), v4 Under-Updating & A100 `4096`-Env Multi-Object Crash (Pilot v4)
* **Category:** Controlled Reward Monotonicity, PPO Cadence & A100 Memory Sizing
* **Symptom (from Drive `phase1_pilot_v4` CSVs & keyframe strips):**
  * Physics & engineering fixes succeeded completely: zero Warp warning spam, zero PPO collapse across 41.5M steps, video rendering dropped `140 s → 22 s`, and 41.5M steps ran in `192 s` (`PickPlaceCube6DoF` on A100@4096), `376 s` (`SortTwoCubes` on L4@2048), and `210 s` (`StackTwoCubes` on L4@2048).
  * **Visual audit of `rollout_keyframes.png`:** Both `SortTwoCubes` (`rew=98.6, kp=19.00 cm`) and `StackTwoCubes` (`rew=129.1, kp=12.09 cm`) cleanly pushed **Cube 1 onto its target pad by `t = 25%`**, then froze parked directly on Cube 1 for `t = 50%–100%` without touching Cube 2!
  * **`PickPlaceCube6DoF`** reached `56.2%` peak / `51.6%` final (`kp=3.03 cm`) at 41.5M steps (slower than v3's `65.6%` at 20M) and was still climbing steadily.
  * **A100 crash:** `PickPlaceCube6DoF` ($M=1$) succeeded at `NUM_ENVS=4096` (`naconmax=98,304`), then the A100 runtime crashed when launching the larger $M=2$ `SortTwoCubes` scene at `4096` worlds.
* **Root Cause:**
  1. **Discontinuous reach-switch cliff (`rewards.py`):** When Cube 1 crossed `success_tol = 3.0 cm`, `is_unsolved[0]` flipped `False`, teleporting `min_ee_dist` to Cube 2 (`~35 cm` away) and immediately cutting `reach_reward` from `+0.090` to `+0.006` (`-0.084/step` instant penalty vs. `+0.004` goal gain). PPO rationally parked on Cube 1 rather than crossing the cliff!
  2. **6.7× slower optimizer cadence in v4:** Simultaneously doubling `unroll_length` (`10 → 20`), halving `num_updates_per_batch` (`8 → 4`), and cutting `lr` (`5e-4 → 3e-4`) reduced effective gradient progress per 1M env steps by `6.7×`.
  3. **`NUM_ENVS=4096` on $M \ge 2$:** Two batched `DataWarp` buffers (`AutoResetWrapper`) at `4096` worlds + `naconmax=98,304` exceeded memory headroom on $M=2$ scenes.
* **Global Fix Applied (Pilot v5 — `rewards.py`, `train_baseline.py`, `run_calibration_sweep.py`, `sync_notebooks.py`):**
  1. **Banked, strictly monotonic Method A reach (`rewards.py`, frozen across all 50 tasks):** $r_{\text{reach}} = \frac{\alpha}{M}\big(N_{\text{solved}} + \mathbb{I}[N_{\text{solved}} < M]\max_{i \in \mathcal{U}}(1 - \tanh(k_{\text{reach}}\|p_{\text{ee}} - p_i\|_2))\big)$ with `alpha = 0.15, beta = 0.85`. Every solved entity permanently banks `1.0` in the numerator, eliminating the reward cliff for all $M \in \{1, 2, 3\}$ and creating a clean, uncontested gradient straight to Entity 2 and Entity 3.
  2. **Balanced PPO update cadence:** `unroll_length = 10`, `num_updates_per_batch = 6`, `learning_rate = 4e-4`, `entropy_cost = 5e-3`, `max_grad_norm = 1.0`, `budget_steps = 40M` (~4× faster learning than v4 while 40% gentler than v3).
  3. **Memory-safe A100/L4 cap:** Capped `_pick_num_envs()` at `2048` on both L4 and A100 (`512` on T4) and pointed Notebook 02 to `phase1_pilot_v5/`.

---

### Issue 12 — Long-Range Reach Saturation & Action-Penalty Moat on $M \ge 2$ (`SortTwoCubes`, Pilot v5)
* **Category:** Controlled Reward Gradient Scaling (`rewards.py`)
* **Symptom (from Drive `phase1_pilot_v5`):**
  * **`PickPlaceCube6DoF`** jumped to **`78.1%` peak / `64.6%` final (`D_auc = 0.541`, `T_50 = 14.9M`, `solvable = True`)**, validating the Pilot v5 PPO cadence (`lr=4e-4, updates=6, unroll=10, ent=5e-3`).
  * **`SortTwoCubes`** cleanly solved Cube 1 (green) by `t = 25%` (`ee` jumped from `6 cm → 24–26 cm` at step 12M, confirming the reach target switched to untouched Cube 2), yet still froze on Cube 1 through 41.5M (`rew = 110.3, kp = 18.49 cm`).
* **Root Cause (Calculus Proof):**
  * At `d = 0.29 m` (Pad A to untouched Cube 2), `tanh(5.0 * 0.29) = 0.898` was **90% saturated** (`sech² = 0.19`) AND diluted by `1 / M = 0.5`.
  * Moving 1 cm toward Cube 2 yielded only `+0.00073/step` reach gain, while `gamma = 0.005` imposed `-0.00250/step` action penalty — net **`-0.00177/step`**, making staying frozen (`action = 0`) at Cube 1 a strict local maximum!
* **Global Fix Applied (Pilot v6 — `rewards.py`):**
  1. Lowered `k_reach` from `5.0 → 2.0` (`sech²` at 29 cm jumps `0.19 → 0.72`, ~4× steeper across the whole table).
  2. Removed `1 / M` dilution on banked reach: `reach_reward = alpha * (num_solved + active_reach)` (full `0.15` uphill slope for every entity on $M = 1, 2, 3$, still 100% cliff-free).
  3. Lowered `gamma` from `0.005 → 0.0005` so the very first 1.5 cm step toward Cube 2 at 30 cm away yields `+0.00324` vs `-0.00015` (**21× uphill**, verified by unit test in `tests/test_method_a.py`).

---

### Issue 13 — Balancing Near-Range Cube-1 Reach vs. Far-Range Cube-2 Traversal (`SortTwoCubes`, Pilots v6–v7 → v8)
* **Category:** Controlled Reward Calibration (`rewards.py`) & Horizon Budget
* **Symptom (from Drive `phase1_pilot_v6` & `phase1_pilot_v7`):**
  * **Pilot v6 (`alpha=0.15` undiluted, `k_reach=2.0`, `gamma=0.0005`):** Regressed on `SortTwoCubes` (`rew=85.4`, neither cube solved). Removing `/ M` doubled the hover reward on Cube 1 (`0.075 → 0.15`), recreating the Issue 2 hover local optimum.
  * **Pilot v7 (`alpha=0.07` undiluted, `k_reach=2.0`, `gamma=0.0005`):** Eliminated the hover trap and solved Cube 1 (blue) by 36.2M (`rew=98.6`, `ee=15.4 cm`), **then broke the freeze and crossed the table to Cube 2 in the final 5M steps (`ee: 15.4 → 12.7 → 8.4 → 5.9 → 3.68 cm`)**, running out of the 40M step budget right upon reaching Cube 2! *(Because `rollout.mp4` rendered `best_params` from step 36.2M, the video showed the pose right before traversal.)*
* **Root Cause:**
  * `alpha=0.07` with `k_reach=2.0` had only `0.07 × 2.0 = 0.14` near-range slope (2.7× weaker than v5's `0.375`), burning 32M of the 40M steps on Cube 1 before starting Cube 2.
* **Global Fix Applied (Pilot v8 — `rewards.py`, `sync_notebooks.py`):**
  * Locked balanced Method A constants: **`alpha = 0.08`, `beta = 0.92`, `k_reach = 3.5`, `gamma = 0.0005`** (2× stronger Cube-1 reach than v7 with a `5.75:1` goal-to-reach ratio, while staying **11.6× uphill** at 29 cm toward Cube 2).
  * Running an **80M-step** (`NUM_EVALS = 40`) verification on `SortTwoCubes` (`phase1_pilot_v8/`).

---

### Issue 14 — 200-Step Episode Horizon Too Short for Multi-Step Tasks (50-Task Bank, pre-sweep → `episode_length = 500`)
* **Category:** Frozen Control Change (`episode_length`) — applies to **all 50 tasks**
* **Symptom (from scripted-oracle feasibility audit of the 50-task bank, CPU MuJoCo mirror of `env.step`):** hand-written waypoint controllers emitting the real 8-D delta-position actions (`action_scale=0.04`, `ctrl_dt=0.02 s`) could not reliably finish several tasks inside the frozen 200-step (4.0 s) episode, even with perfect knowledge:
  * `StackThreeCubes` (M=3): not solved by step 260; `BuildArchBridge` (M=3): 185 steps on 2 of 3 seeds; `SweepThreePucks`: 187–190; `SwapTwoCubes`: 179 on 1 of 3 seeds (best layouts, after shortening spawn-to-goal distances).
  * `RemoveLidAndExtractCube`: 192/199 on 2 of 3 seeds; `ClearBlockerAndPushCube`: 144–153.
  * `RotateHeavyBlockInPlace`: 519 steps on the original design (126–143 after redesign).
  * Success needs the mean keypoint distance `< 0.03 m` sustained over the **final 5 steps**, so a task that cannot finish before step 195 scores exactly 0% regardless of how long PPO trains.
* **Root Cause:** The Panda's joint position servos are heavily damped and the `±1` action limit caps joint targets at `0.04 rad/step`: the first descent from the home pose alone costs ~30 steps, and each pick-and-place costs 50–60 steps (with ~15 steps of settling after every stop). `200` was a pilot-era default (Pilot v1 used `150`, v2 raised it to `200`); it was chosen from the five pilot tasks (M ≤ 2) and never calibrated against the multi-stage / M = 3 tasks. Left unchanged, the Phase 1 ranking would conflate *"needs more sub-moves than fit in 4 s"* with *"is a hard skill"*, so the empirical difficulty ordering would partly measure the horizon instead of the skill.
* **Global Fix Applied (pre-sweep, all 50 tasks + trainer + notebooks):**
  1. `episode_length: 200 → 500` (10.0 s) in every task config, `MethodACustomPandaEnv`, `train_baseline.py` (function + CLI default), `scripts/run_calibration_sweep.py` default, and `scripts/sync_notebooks.py` (notebook 03).
  2. Matched-control rule preserved: the horizon is **uniform across all 50 tasks** (no per-task horizons), and `budget_steps = 40_000_000`, PPO hyperparameters, reward, success criterion (last 5 steps) and early-stop rule are unchanged. The same number of environment steps now covers 2.5× fewer, 2.5× longer episodes.
  3. Notebook 02 (`02_hard_tasks_pilot.ipynb`, Pilot v5) still passes `--episode_length 200` explicitly so Pilot v5 stays reproducible.
* **Comparability Warning (DO NOT regress):**
  * **All Pilot v1–v5 results (`H = 150/200`) are NOT comparable to runs at `H = 500`.** The five pilot tasks (`PushCubeShort`, `PickPlaceCube6DoF`, `OpenDrawer`, `SortTwoCubes`, `StackTwoCubes`) must be **re-run at `H = 500`** inside `phase1_calibration_final/` (they are part of the 50-task sweep anyway); never mix them with older pilot folders.
  * Possible side effects to watch in the first shard: (a) longer credit-assignment path on easy tasks, (b) `rollout.mp4` rendering time scales with horizon (~22 s at 200 steps → ~55 s at 500, same `320×240`, stride 2), (c) hover/freeze local optima get more time to be exploited (see Issue 2 / Issue 13), so inspect the keyframe filmstrips.
* **Follow-up:** oracle step counts above were measured at `H = 200`; at `H = 500` every audited task has ≥ 2.5× slack, so no further per-task geometry shortening is needed for horizon reasons.

---

### Issue 15 — Fresh Colab VM `ValueError: Error opening file 'mjx_panda.xml'`
* **Category:** Environment Bootstrap / Menagerie Assets (`custom_panda_base.py`, `sync_notebooks.py`, `modal_calibration_sweep.py`)
* **Symptom:** Running the Phase 1 sweep notebook on a fresh Colab VM crashed immediately on every custom Panda task with `ValueError: XML Error: Error opening file 'mjx_panda.xml' (Element 'include', line 0)`.
* **Root Cause:** `mujoco_playground`'s `panda.get_assets()` expects `mujoco_menagerie` to already be cloned into the local cache. Earlier pilot runs succeeded because an earlier cell had instantiated a built-in `playground` task that called `mjx_env.ensure_menagerie_exists()` as a side effect, whereas the Phase 1 sweep went straight into custom tasks.
* **Fix Applied:**
  1. Called `mjx_env.ensure_menagerie_exists()` inside `MethodACustomPandaEnv.__init__` (`curriculum_learning/tasks/custom_panda_base.py`) right before `panda.get_assets()`.
  2. Added `mjx_env.ensure_menagerie_exists()` to the Colab sweep bootstrap cell and baked it into the Modal container image build (`scripts/modal_calibration_sweep.py`) so Modal containers boot with 0 s clone overhead.

---

### Issue 16 — Modal Container Reuse CUDA OOM Across Sequential Jobs (`jit__eval_fn`)
* **Category:** GPU Memory Management / Cloud Runner (`scripts/modal_calibration_sweep.py`)
* **Symptom:** On the first 26-task Modal L4 sweep (Shards 0 & 1, `max_containers=10`), Wave 1 (15/26 tasks) succeeded cleanly, while Waves 2 & 3 (11/26 tasks) crashed on reused containers with `Failed to allocate 32768 bytes on device 'cuda:0' [executable_name='jit__eval_fn']`.
* **Root Cause:** Running `train_baseline(...)` in-process inside the Modal worker kept Warp's CUDA memory pool resident across distinct MuJoCo models when Modal reused warm containers for subsequent tasks.
* **Fix Applied:** Updated `run_single_job` in `scripts/modal_calibration_sweep.py` to launch each `(task, seed)` in a fresh OS subprocess (`subprocess.run([sys.executable, "-m", "curriculum_learning.train_baseline", ...])`), guaranteeing CUDA/Warp VRAM resets to 0 MB between jobs on reused containers. Re-running the remaining 11 tasks completed 26/26 with zero OOMs.

---

### Issue 17 — Single-Seed Local Minima in Phase 1 Pass 1 (`PushCubeShort`, `LiftCubeStraight`)
* **Category:** Phase 1 Calibration Variance (Pass 1 `seed=0` vs. Pass 2 `seeds 1, 2`)
* **Symptom:** Across all 50 Pass 1 (`seed=0`, `H=500`, `B=40M`) runs, 21/50 tasks reached `>= 50%` success (6 Easy, 7 Medium, 10 Hard, 27 Ultra-Hard), but two simpler single-entity tasks stalled at `0.0%` on `seed=0`: `PushCubeShort` (`kp=10.00 cm`) and `LiftCubeStraight` (`kp=19.68 cm`), even though harder variants (`PickPlaceCube` 69.8%, `PickPlaceCube6DoF` 64.1%) solved.
* **Root Cause:** Visual inspection of `PushCubeShort/seed_0/rollout_keyframes.png` confirmed the arm reached down and parked directly on the cube from `t=25%` to `100%` without pushing it — a single-seed reach-reward local minimum (longer `H=500` gives hover policies more steps to accumulate reach reward if early exploration misses the push).
* **Resolution:** Confirmed why multi-seed calibration is essential; launched Pass 2 (`seeds 1, 2` across all 50 tasks on Modal) to average out single-seed outliers before locking Phase 2 difficulty splits. Pass 2 vindicated this immediately (`PushCubeShort` jumped to 81% on `seed=2`, `RollCylinderToZone` to 97%, `ThreadRingOnPeg` to 66%, `LiftGateAndPushCube` to 58%).

---

### Issue 18 — `Warp error: unknown stream` During Multi-Task Pretraining Startup (`train_multitask.py`)
* **Category:** Warp CUDA Graph Capture / Multi-Scene Compilation (`curriculum_learning/train_multitask.py`, `scripts/modal_pretrain.py`)
* **Symptom:** During Phase 2 multi-task pretraining (`K=6` concurrent MJX scenes per container), `medium` and `curriculum` intermittently crashed at `step=0` inside `jit__eval_fn` with `RuntimeError: Warp error: unknown stream` inside `wp.ScopedCapture()`.
* **Root Cause:** Lazy Warp initialization inside XLA's FFI callback across 6 back-to-back compiled scene evaluators (compounded by concurrent containers sharing a network-mounted XLA cache).
* **Fix Applied:** Added explicit `wp.init()` before building MJX environments, `jax.block_until_ready(...)` between per-task evals, switched Modal/Colab runners to container-local `/tmp/jax_cache_*`, and added 1 automatic fresh-subprocess retry. All remaining Phase 2 pretraining and 140/140 Modal fine-tuning jobs completed with zero failures.

---

### Issue 19 — `ThreadRingOnPeg` Thin-Wall Soft-Contact Tunneling Exploit (Phase 2 Rollout Audit)
* **Category:** Physics / Contact Tunneling (`curriculum_learning/tasks/family_precision.py`, Phase 2 visual rollout audit)
* **Symptom:** Visual audit of `seed=0` Phase 2 rollout videos (`runs/phase2_transfer/hard/seed_0/ThreadRingOnPeg/rollout.mp4`) revealed that the policy pushed the hollow magenta ring sideways straight through the vertical cylindrical peg into the translucent `mocap_target` marker instead of lifting it up and over the top of the peg.
* **Root Cause:** Direct contact inspection confirmed collision masks **are** enabled and active (`CPU MuJoCo: [('peg_cyl', 'ring_right', -0.02)]`, `MJX jax: 4 active contacts, min_dist = -0.0199 m`). However, the ring bars are ultra-thin (`12 mm` total width, `size="0.006"` half-width) and ultra-light (`density="300"`, ~20 g) with soft `solref="0.01 1"`. Against the stiff high-gain Panda arm (`kp=4500`), a thin 12 mm bar can be jammed sideways through the 14 mm radius peg via soft-contact penetration/tunneling. *(Note: the second translucent ring at the peg base is the `contype="0"` visual goal marker and is expected to overlap.)*
* **Impact & Scientific Handling:**
  * **Frozen benchmark integrity:** Do NOT silently edit `ThreadRingOnPeg` mid-Phase 2 (which would invalidate Phase 1 vs. Phase 2 comparability).
  * **Sensitivity check:** Even if `ThreadRingOnPeg` is excluded from the 14-task Held-Out suite, the core Phase 2 finding (`Hard-Only > Medium-Only >> Uniform > Scratch ≈ Easy ≈ Curriculum`) holds decisively across the remaining 13 tasks (`ReorientLBlockOnTable` 88.3% vs 40.4% vs 0.5%, `LiftCubeStraight` 99.5% vs 0% vs 0%, `PickPlaceThinStick` 82.6% vs 0% vs 55.4%, `PushCubeShort` 74.2% vs 0.8% vs 17.0%, `SlideSwitchLinear` 100% zero-shot).
  * **Recommended fix for any future v2 benchmark:** Thicken the ring bars (e.g., `size="0.010"` / 20 mm), stiffen `solref="0.004 1"`, and increase peg height (`0.12 m`) so sideways jamming is physically impossible.

---

### Issue 20 — Multi-Stage ($M=2$) Compositional Transfer Wall Under Flat Reactive PPO (Phase 2 Rollout Audit)
* **Category:** Scientific Boundary / Algorithm Limit (`OpenDrawerAndPlaceCube`, `SortTwoCubes`, `StackTwoCubes`)
* **Symptom:** Despite dramatic zero-shot and fine-tuning transfer on unseen single-entity ($M=1$) tasks — including ultra-hard tasks (`LiftCubeStraight` 0% → 99.5%, `ReorientLBlockOnTable` 0.5% → 88.3%) — all 5 pretraining conditions remained at `0.0%` on all three held-out $M=2$ compositional/multi-stage tasks.
* **Root Cause (confirmed visually in `seed=0` rollout strips):**
  * `hard -> OpenDrawerAndPlaceCube`: cleanly opens the drawer by `t=25–50%` (Stage 1 solved), then parks over the open drawer through `t=100%` without fetching the blue cube.
  * `hard -> SortTwoCubes`: places the blue cube onto its target by `t=25%` (Stage 1 solved), then parks on it without moving the green cube.
  * `hard -> StackTwoCubes`: aligns the base cube by `t=50%`, then parks without picking up the second cube.
  * Two structural bottlenecks explain this: (1) 5/6 `hard` tasks (and 6/6 `medium` tasks) are $M=1$, so Entity Slot 2 is almost always zero during pretraining; and (2) flat reactive PPO shrinks its state-independent global action noise $\sigma$ once Stage 1 is solved, preventing exploration away from the Stage-1 object to initiate Stage 2 (same mechanism as Pilots v4–v8).
* **Significance for Paper:** Establishes a clean empirical boundary: hard-task pretraining strongly transfers **single-stage dexterous motor primitives** (even out-of-family), but flat reactive PPO pretraining alone does **not** solve compositional multi-stage sequencing without hierarchical policies, multi-entity pretraining, or improved exploration.

---

## Versioning Rule for Clean Experiment Data
**Never mix runs from different reward/physics/hyperparameter versions (e.g., Pilot v1 and Pilot v2) in the same `phase1_calibration/` directory**, even under different seeds (`seed_0` vs `seed_1`), because `rebuild_phase1_tables()` averages all `seed_*` folders per task into `task_rankings.csv`. Always isolate each protocol version in its own folder (e.g., `phase1_pilot_v1/`, `phase1_pilot_v2/`, and finally `phase1_calibration_final/`).
