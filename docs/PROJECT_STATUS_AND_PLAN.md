# Project Status, Architecture Inventory & Forward Plan (`Curriculum_Learning`)

> **Purpose:** Single-file resumption & handoff guide so any new session can pick up immediately with zero lost context.
> **Last Updated:** 2026-11-29 (Phase 1 150/150 complete; Phase 2 pretraining 15/15 & transfer 210/210 complete across 3 seeds; all data + reports local)

---

## 0. Fast-Resume Checklist (Start Here in a New Session)

1. **Repo & Local Python Environment (Windows ARM64 CPU — no local NVIDIA GPU):**
   - Repo root: `c:\Coding\ML\ML_work\Cur_lear_proj\Curriculum_Learning`
   - Python / pytest: `.\.venv\Scripts\python.exe` and `.\.venv\Scripts\pytest.exe tests/test_method_a.py tests/test_phase1_pipeline.py tests/test_mjx_collision_ext.py -v`
   - Local tests run with `impl="jax"` (CPU, with custom `(CYLINDER, BOX)` collider in `curriculum_learning/mjx_collision_ext.py`); GPU runs auto-resolve `impl="auto"` → `"warp"`.
2. **All 50 / 50 Tasks Implemented & Registered:**
   - `TASK_REGISTRY` and `TASK_METADATA` in `curriculum_learning/tasks/__init__.py` cover all 50 tasks across 7 skill families (`5` pilot modules + `7` `family_*.py` modules).
3. **Cloud Compute & Storage Map:**
   - **Primary GPU Runner (Modal):** `scripts/modal_calibration_sweep.py` (workspace `aw-0604`, 10 concurrent L4 containers, fresh OS subprocess per job so CUDA/Warp VRAM resets to 0 MB between jobs).
   - **Modal Volume:** `curriculum-learning-phase1` mounted at `/vol/runs/phase1_calibration_final/` (holds Modal Shards 0 & 1 `seed=0` + all 50 tasks `seeds 1, 2`).
   - **Google Drive (Colab Shards 2 & 3 `seed=0` archive):** `phase1_calibration_final` (folder ID `1EtI87eD7gU6UGD12XyA2iPH8OmHNnJqG`, account `AW.0604@outlook.com`). The 4 temporary Colab shard notebooks (`shard0..3`) and old pilot notebooks (`01`, `02`) have been retired and removed; `notebooks/03_phase1_50task_sweep.ipynb` remains as a single Colab fallback.
   - **Local Canonical Runs Folder (gitignored):** `runs/phase1_calibration_final/` (contains all 126 Modal runs + merged 50-task 3-seed `combined_summary_3seed.csv` and `combined_task_rankings_3seed.csv`).
4. **Phase 1 Empirical Calibration (`seeds 0, 1, 2`, `H=500`, `B=40M`) — 150 / 150 Complete:**
   - **3-Seed Success Spread (`S_final_mean`):** 8/50 Mastered (`>=90%`), 10/50 Solvable (`50–89%`), 8/50 Partial (`10–49%`), 8/50 Trace (`>0–9%`), 16/50 Unsolved (`0%`) — **18/50 mean >= 50%** and **26/50 best-seed >= 50%**.
   - **3-Seed Difficulty Spread (`D_auc_mean`):** 7 Easy (`<0.35`), 6 Medium (`0.35–0.65`), 12 Hard (`0.65–0.95`), 25 Ultra-Hard (`>=0.95`, graded by `final_kp_dist` `4.4–19.9 cm`).
   - **Pass 2 vindication:** `ThreadRingOnPeg` reached 66%, `LiftGateAndPushCube` ($M=2$) reached 58%, `RollCylinderToZone` reached 97%, `PushCubeWide` reached 69%, and `PushCubeShort` reached 81% on `seed=2`.
5. **Phase 2 Pretraining & Transfer Evaluation — 100% Complete Locally (3 Seeds):**
   - **Pretraining (`runs/phase2_pretrain/`):** **15 / 15** complete (`easy`, `medium`, `hard`, `uniform`, `curriculum` × 3 seeds, 120M steps each).
   - **Transfer Eval (`runs/phase2_transfer/`):** **210 / 210** complete (5 conditions × 3 seeds × 14 unseen Held-Out tasks × 40M steps, yielding exact `0 / 5M / 10M / 20M / 40M` horizons) + 140 `seed=0` rollout videos + `zero_shot_results.csv` (700 rows) + 18 Hero multi-horizon runs (`runs/phase2_hero_snapshots/`, 90 videos).
   - **3-Seed Headline Results (`runs/phase2_report_3seed/`):** `Hard-Only` **59.1%** (`ΔD_auc = +0.271`, `p = 0.009**` vs. Scratch, `p < 0.001***` vs. Easy) > `Medium-Only` **51.7%** (`+0.196`, `p = 0.023*`) >> `Uniform` **41.0%** (`+0.051`) > `Scratch` **35.6%** ≈ `Easy-Only` **34.4%** (`+0.008`) ≈ `Curriculum` **31.9%** (`-0.002`). Excluding `ThreadRingOnPeg` (Issue 19 `mujoco_warp` thin-wall tunneling audit): `Hard-Only` **57.1%** (`+0.267`) vs. `Easy-Only` **34.4%** (`+0.010`) — unchanged.
   - **Next:** Deep-dive data analysis, optional `ultra_hard` inverted-U check / policy-$\sigma$ mechanism diagnostic, and presentation/paper drafting.

---

## 1. Research Question & Controlled Variables (Do Not Break)

**Research Question:** *Does the difficulty of tasks during pretraining improve models' generalizable skills?*
Specifically, under **matched compute, architecture, observation space, and reward structure**, do Franka Emika Panda policies pretrained on harder manipulation tasks transfer better (zero-shot & fine-tuning) to held-out tasks than policies pretrained on easier tasks?

### Strictly Frozen Controls Across All 50 Tasks
1. **Embodiment & Physics (`custom_panda_base.py`):**
   - Franka Emika Panda (`7-DoF` arm + parallel jaw gripper, `8-D` delta-position action space, `ctrl_dt=0.02 s`, `sim_dt=0.005 s`, `action_scale=0.04`).
   - Primitive MuJoCo geoms only (`box`, `cylinder`, `capsule`, `sphere`) + standard joints (`free`, `slide`, `hinge`).
   - Global arm collision capsules (`link4`–`link7`, `contype=0, conaffinity=3, group=3`) + `hand_capsule` (`conaffinity=3`) so robot links never self-collide (`(0 & 3) == 0`) while colliding solidly with floor and all scene obstacles/cabinets (prevents ghosting exploits).
   - Patched `mjx_scene.xml`: `max_contact_points = 32` (up from 12 for $M=2, 3$), `iterations = 12`, `ls_iterations = 16`, Warp `warn_overflow = 0`, and dynamic Warp contact buffers (`naconmax = naccdmax = max(24K, 24 * num_envs)` for training, `max(4K, 32 * eval_num_episodes)` for eval).
2. **Frozen Reward Function — Method A Banked Multi-Entity Keypoint Average (`curriculum_learning/rewards.py`):**
   - **Never add per-task reward terms, stage bonuses, or task-specific weights.**
   - Every task exposes $M \in \{1, 2, 3\}$ active entities, each with a grasp site $p_i \in \mathbb{R}^3$ and $K = 4$ canonical keypoints ($s = 0.04\text{ m}$).
   - Banked, strictly monotonic (cliff-free, undiluted) formula (Pilot v6):
     $$r_t = \alpha\Big(N_{\text{solved}} + \mathbb{I}[N_{\text{solved}} < M]\cdot\max_{i \in \mathcal{U}}\big(1 - \tanh(k_{\text{reach}}\|p_{\text{ee}} - p_i\|_2)\big)\Big) + \frac{\beta}{M}\sum_{i=1}^{M}\Big(1 - \tanh\big(k_{\text{kp}}\cdot d_{\text{kp}}(X_i, G_i)\big)\Big) - \gamma\cdot\frac{1}{A}\|a_t\|_2^2$$
   - Frozen constants (`METHOD_A_CONFIG`): `alpha=0.08`, `beta=0.92`, `gamma=0.0005`, `k_reach=3.5`, `k_kp=5.0`, `success_tol=0.03 m`, `keypoint_scale=0.04 m`, `max_entities=3`.
   - Uniform binary success: $\max_{i \le M} d_{\text{kp}}(X_i, G_i) < 0.03\text{ m}$ sustained across the **final 5 steps** of an episode.
3. **Unified 155-D Observation Space (`build_unified_obs`):**
   - `arm_qpos(9) + arm_qvel(9) + ee_pos(3) + ee_rot6d(6) + last_action(8) = 35` proprioception
   - `+ 3 slots × 40` (`mask(1), grasp_rel_ee(3), obj_kp_rel_ee(12), goal_kp_rel_obj(12), goal_kp_rel_ee(12)`) = **155-D** (inactive slots identically zeroed).
4. **Frozen Baseline PPO Hyperparameters (Pilot v5, `train_baseline.py` & `run_calibration_sweep.py`):**
   - Brax PPO, `normalize_observations=True`, Policy MLP `(256, 256, 256)`, Value MLP `(256, 256, 256)`.
   - `budget_steps=40_000_000`, `num_evals=40` (1M/eval), `episode_length=500` (10.0 s; raised from 200 pre-sweep, see ENGINEERING_LOG Issue 14; Pilots v1–v5 used 150/200 and must be re-run at 500), `learning_rate=4e-4`, `entropy_cost=5e-3`, `discounting=0.99`, `max_grad_norm=1.0`, `batch_size=512`, `num_minibatches=8`, `num_updates_per_batch=6`, `unroll_length=10`.
   - `NUM_ENVS`: `512` (T4), `2048` (L4 & A100; capped at 2048 because `512 * 8 = 4096` is divisible by `512` and `2048`, and `4096` crashed A100 on $M=2$ scenes).
   - Early stopping: `episode_success_rate >= 0.95` for `3` consecutive evals (with plateau imputation when computing $D_{\text{AUC}}$).
   - Checkpoints & Media: saves both `params.pkl` and `best_params.pkl`; renders `rollout.mp4` (`320×240`, `render_stride=2`, `25 fps`, ~22 s/task) + `rollout_keyframes.png` from `best_params` on `seed_0`.

---

## 2. What Is Already Built & Verified

### Core Package (`curriculum_learning/`)
| File | Status | Responsibility |
|---|---|---|
| `curriculum_learning/rewards.py` | Complete & tested | Frozen `METHOD_A_CONFIG`, banked cliff-free `compute_method_a_reward`, `pose_to_keypoints`, `quat_to_mat`, `build_unified_obs` (155-D). |
| `curriculum_learning/env_base.py` | Complete & tested | MuJoCo introspection (`find_gripper_site_id`, `find_free_object_body`, `find_target_mocap_id`, `find_panda_arm_indices`) and `MethodAPandaBase`. |
| `curriculum_learning/logging_utils.py` | Complete & tested | Drive-safe `ExperimentLogger` (`config.json`, streaming `history.csv`, atomic `summary.json`, `params.pkl`, `best_params.pkl`), `compute_calibration_summary` (with early-stop plateau imputation), `is_run_complete`, `rebuild_phase1_tables` (`summary.csv`, `task_rankings.csv`). |
| `curriculum_learning/train_baseline.py` | Complete & tested | Brax PPO trainer, JAX ≥ 0.11 compatibility shims (`_ensure_brax_jax_compat`), single-compile 64-episode deterministic evaluator, `best_params` tracking, fast `320×240` stride-2 video rendering + `save_rollout_filmstrip`, dynamic Warp `naconmax`/`naccdmax` scaling. |
| `curriculum_learning/tasks/custom_panda_base.py` | Complete & tested | `MethodACustomPandaEnv` base class with `_patch_panda_assets` (arm capsules + `max_contact_points=32` + `iterations=12/16`), `warn_overflow=0`, `resolve_impl("auto")`. |
| `curriculum_learning/tasks/push_cube_short.py` | Complete & tested | Task #1 `PushCubeShort` (`★`, $M=1$). |
| `curriculum_learning/tasks/pick_place_cube_6dof.py` | Complete & tested | Task #16 `PickPlaceCube6DoF` (`★★★★`, $M=1$, reachable `±90°` yaw + `±45°` roll/pitch). |
| `curriculum_learning/tasks/open_drawer.py` | Complete & tested | Task #35 `OpenDrawer` (`★★★`, $M=1$, enclosed tabletop cabinet + standoff green handle). |
| `curriculum_learning/tasks/sort_two_cubes.py` | Complete & tested | Task #39 `SortTwoCubes` (`★★★`, $M=2$). |
| `curriculum_learning/tasks/stack_two_cubes.py` | Complete & tested | Task #42 `StackTwoCubes` (`★★★★`, $M=2$). |
| `curriculum_learning/tasks/__init__.py` | Has 5 pilot tasks | `TASK_REGISTRY`, `TASK_METADATA`, `make_task(task_name, impl="auto", **kwargs)`. *(Next: wire in Tasks #6–#50.)* |

### Scripts, Notebooks, Tests & Docs
| File | Status | Responsibility |
|---|---|---|
| `scripts/run_calibration_sweep.py` | Complete & tested | Resumable, sharded (`--shard 0/3`) sweep CLI with per-job OS subprocess isolation (0 MB CUDA VRAM leakage across tasks). |
| `scripts/generate_report_assets.py` | Complete & tested | Generates high-DPI `.png` + vector `.pdf` figures (`fig1`–`fig4`), `table_rankings.md`, `table_rankings.tex`, and `report_summary.md`. |
| `scripts/sync_notebooks.py` | Complete & tested | Self-bootstraps all Python files into Colab notebooks `01` & `02` (needs `family_*.py` added to `FILES_TO_BUNDLE` + new `03_phase1_50task_sweep.ipynb`). |
| `notebooks/01_baseline_push_cube_short.ipynb` | Synced | Single-task Task #1 smoke notebook. |
| `notebooks/02_hard_tasks_pilot.ipynb` | Synced & pushed to Drive | Pilot v5 notebook (`phase1_pilot_v5/`), `NUM_ENVS=2048` on L4/A100, fallback Warp warning filter. |
| `tests/test_method_a.py` | 7/7 passing | Reward/obs invariance, keypoints, and `M=2, 3` zero-reward-cliff regression tests. |
| `tests/test_phase1_pipeline.py` | 6/6 passing | Logging, early-stop imputation, report assets, arm capsules, solid drawer, `max_contact_points=32`, solver `12/16`, Pilot v5 defaults. |
| `TASKS.md` | Complete | Full specification of all 50 tasks across 7 skill families. |
| `docs/METHODOLOGY.md` | Up to date (v5) | Controlled variables, Method A equations, Phase 1 difficulty metrics ($D_{\text{AUC}}, T_{50}, T_{80}, S_{\text{final}}$), decision log. |
| `docs/ENGINEERING_LOG.md` | Up to date (Issues 1–17) | Living engineering & troubleshooting log of all physics, reward, PPO, VRAM, and cloud-runner issues and solutions. |

---

## 3. Pilot Iteration Summary (Lessons Already Learned — Do Not Regress)

| Pilot | Setup & Key Changes | Key Result | Bug Found → Fixed In Next Pilot |
|---|---|---|---|
| **v1** | T4, `impl="warp"`, 10M, `lr=3e-4`, `H=150`, `alpha=0.25` | `impl="warp"` gave **40–50×** speedup (~72k steps/s). `OpenDrawer` 96.9% (**exploit**), `PickPlaceCube6DoF` 35.9%, `StackTwoCubes` 0% (hover trap + T4 OOM). | Arm ghosting → arm capsules + solid cabinet; hover trap → `alpha=0.10, k_kp=5.0`; T4 OOM → `naconmax=24K` + subprocess isolation. |
| **v2** | T4, 20M, `lr=1e-3`, `ent=2e-2`, `mb=16`, `max_grad_norm=None` | **Zero OOM.** `OpenDrawer` hit **100.0% (`D_auc=0.064`, `kp=0.10 cm`, zero ghosting)**. `PickPlaceCube6DoF` 31.2% peak; `StackTwoCubes` collapsed at 9.5M. | Unclipped gradient explosions on `(256,256,256)` MLP → `max_grad_norm=1.0`, `lr=5e-4`, `mb=8`, reachable `±90°` 6-DoF yaw; added `SortTwoCubes`. |
| **v3** | L4, 20M, `max_grad_norm=1.0`, `lr=5e-4`, `ent=1e-2`, `mb=8` | `PickPlaceCube6DoF` jumped to **65.6% peak / 60.4% final (`kp=2.71 cm`)**; `SortTwoCubes` collapsed at 18M; 5,000+ Warp overflow warning lines; 140 s video render. | `max_contact_points=12` starved $M\ge2$; `iterations=5/8` spammed logs → `max_contact_points=32`, `iterations=12/16`, `warn_overflow=0`, `40M` budget, `best_params.pkl`, `320×240` stride-2 video (22 s). |
| **v4** | A100/L4, 40M, `lr=3e-4`, `updates=4`, `unroll=20`, `NUM_ENVS=2048/4096` | **Zero spam, zero collapse, 22 s rendering, 3.2–6.3 min/task.** Keyframes proved BOTH `SortTwoCubes` & `StackTwoCubes` solved Cube 1 by `t=25%` then froze on it! `PickPlaceCube6DoF` hit 56.2% on A100@4096 before A100 crashed on `SortTwoCubes`@4096. | Found **`-0.084/step` Method A reach cliff** on crossing `3 cm` → **banked cliff-free reach** (`alpha=0.15, beta=0.85`); restored PPO cadence (`unroll=10, updates=6, lr=4e-4, ent=5e-3`); capped A100/L4 at `NUM_ENVS=2048`. |
| **v5** | L4/A100, 40M, `NUM_ENVS=2048`, `lr=4e-4`, `updates=6`, `unroll=10`, banked reach (`k_reach=5.0, gamma=0.005`) | **`PickPlaceCube6DoF` hit `78.1%` peak / `64.6%` final (`D_auc=0.541, T_50=14.9M, solvable=True`)!** `SortTwoCubes` solved Cube 1 (`ee` jumped `6→25 cm`) then froze (`rew=110.3, kp=18.5 cm`). | At `29 cm`, `tanh(5d)` was 90% saturated + diluted by `1/M` (`+0.00073` reach gain < `-0.0025` action penalty = strict local max!). Fixed in v6: `k_reach=2.0`, `gamma=0.0005`, undiluted `alpha*(N_solved + active_reach)` (**21× uphill** on step 1). |
| **v6** | **Current (on Drive, `phase1_pilot_v6/`)** | Tests `SortTwoCubes` & `StackTwoCubes` under v6 unsaturated undiluted banked reach. | Go/No-Go gate: `SortTwoCubes` solves both cubes cleanly (`PickPlaceCube6DoF` & `OpenDrawer` already validated). |

---

## 4. Exact Task Bank Build Status (40 / 50 Written; 35 / 50 Verified; 10 Remaining to Write + 5 Quick Geometry Fixes)

### Already Registered & Verified (5 / 50)
- #1 `PushCubeShort` (`push_cube_short.py`) — OK
- #16 `PickPlaceCube6DoF` (`pick_place_cube_6dof.py`) — OK (`78.1%` peak in Pilot v5)
- #35 `OpenDrawer` (`open_drawer.py`) — OK (`100.0%` sustained in Pilot v2)
- #39 `SortTwoCubes` (`sort_two_cubes.py`) — OK (validating v6 reach fix on Colab)
- #42 `StackTwoCubes` (`stack_two_cubes.py`) — OK (validating v6 reach fix on Colab)

### Written On Disk (Untracked — 35 Tasks Across 5 Files; Audited 2026-11-28)
*(All 5 files export `FAMILY_TASKS` and `FAMILY_METADATA`. 30 / 35 already pass `MjModel` + zero non-floor home contacts `nf=0`; the 5 failures are ALL the exact same MJX limitation: `(mjGEOM_CYLINDER, mjGEOM_BOX)` collisions are unimplemented in MJX `impl="jax"` because Panda finger pads are boxes.)*

| Module (`curriculum_learning/tasks/`) | Tasks Covered | Status | Exact Fixes Needed Before Registration |
|---|---|---:|---|
| `family_push_roll.py` | #2–#8 (7 tasks) | **5/7 OK (`nf=0`)** | Replace `type="cylinder"` with `type="capsule"` or flat `box` (or 2-box octagonal puck) in **`PushFlatDisc`** (#3) and **`RollCylinderToZone`** (#7). Passing: `PushCubeWide`, `PushLongBarPose`, `PushCubeAroundWall`, `PushCubeThroughMaze`, `RollSphereIntoPocket`. |
| `family_reorient.py` | #9–#13 (5 tasks) | **5/5 OK (`nf=0`)** | **None — ready to register!** Passing: `KnockDownBlock`, `TipBlockUpright`, `RotateHeavyBlockInPlace`, `FlipSlab180`, `ReorientLBlockOnTable`. |
| `family_pick_place.py` | #14–#15, #17–#22 (8 tasks) | **7/8 OK (`nf=0`)** | Replace `type="cylinder"` with `type="capsule"` (upright capsule or rounded prism) in **`PickPlaceCylinder`** (#17). Passing: `LiftCubeStraight`, `PickPlaceCube`, `PickPlaceThinStick`, `PickPlaceSlipperyCube`, `PickPlaceLBlock`, `PickOverBarrier`, `PickUnderOverhang`. |
| `family_precision.py` | #23–#30 (8 tasks) | **7/8 OK (`nf=0`)** | Replace vertical peg `type="cylinder"` with `type="capsule"` (or slim square peg `type="box"`) in **`ThreadRingOnPeg`** (#29). Passing: `DropCubeInBin`, `ExtractCubeFromTightBin`, `PlaceCubeOnPedestal`, `InsertBlockLooseSlot`, `InsertBlockTightSlot`, `BalanceBarOnFulcrum`, `InsertPegHorizontal`. |
| `family_articulated.py` | #31–#34, #36–#38 (7 tasks) | **6/7 OK (`nf=0`)** | Replace dial base/knob `type="cylinder"` with `type="box"` / `type="capsule"` in **`TurnRotaryDial`** (#38). Passing: `PressButton`, `CloseDrawer`, `SlideSwitchLinear`, `ToggleLever`, `LiftHingedLid`, `OpenHingedDoor`. |

### Not Yet Written (10 Tasks Across 2 Files — For Claude Agents)
| Module to Create (`curriculum_learning/tasks/`) | Tasks to Implement (see `TASKS.md`) | Count | Implementation Notes |
|---|---|---:|---|
| `family_multi_object.py` | #40 `SwapTwoCubes` ($M=2$), #41 `SweepThreePucks` ($M=3$), #43 `StackThreeCubes` ($M=3$), #44 `BuildArchBridge` ($M=3$) | 4 | Inherit `MethodACustomPandaEnv`, accept `(task_config=None, impl="auto", naconmax=None, naccdmax=None)`, export `FAMILY_TASKS` & `FAMILY_METADATA`. **Do NOT use `type="cylinder"`** on pucks (use low-profile `box` or `capsule`) so MJX `impl="jax"` works cleanly! |
| `family_multi_stage.py` | #45 `ClearBlockerAndPushCube` ($M=2$), #46 `RemoveLidAndExtractCube` ($M=2$), #47 `OpenDrawerAndPlaceCube` ($M=2$), #48 `OpenDrawerAndRetrieveCube` ($M=2$), #49 `LiftGateAndPushCube` ($M=2$), #50 `SlideLatchAndOpenDoor` ($M=2$) | 6 | Same `MethodACustomPandaEnv` contract. Use `contype="2" conaffinity="1"` on housings/drawers/gates (collides with robot `0/3` and cubes `3/3`, does NOT jam against sibling `2/1` housing!). For #50 `SlideLatchAndOpenDoor`, ensure latch physically blocks door tab at `qpos=0` and clears it when slid open. |

### Final Wiring Checklist (After All 7 `family_*.py` Pass)
1. Register all 50 tasks in `curriculum_learning/tasks/__init__.py` (`len(TASK_REGISTRY) == 50`, `len(TASK_METADATA) == 50`).
2. Add `tests/test_all_50_tasks.py` verifying every task (`impl="jax"`): `obs.shape == (155,)`, `action_size == 8`, `max_contact_points == 32`, `iterations == 12/16`, arm capsules present, `nf == 0` at home & reset, `init_kp > 0.04 m`, finite obs/reward after 5 zero-action steps.
3. Add all 7 `family_*.py` modules to `FILES_TO_BUNDLE` in `scripts/sync_notebooks.py` and generate `notebooks/03_phase1_50task_sweep.ipynb` (sharded `--shard 0/4`..`3/4`, `NUM_ENVS=2048` on L4/A100, writing to `phase1_calibration_final/`).
4. Run `.\.venv\Scripts\python.exe scripts/sync_notebooks.py` and `.\.venv\Scripts\pytest.exe -v`, then commit cleanly to `main`.

---

## 5. Step-by-Step Plan Moving Forward

### Stage A — Validate Pilot v5 & Wire All 50 Tasks (Immediate)
1. **Audit Pilot v5 on Google Drive (`phase1_pilot_v5/`):**
   - Verify `PickPlaceCube6DoF` (~75–95%+), `SortTwoCubes` (both cubes solved cleanly), and `StackTwoCubes` (leaves Cube 1 to attempt Cube 2; fine if vertical stacking stays hard from scratch).
   - Record major findings & fixes in `docs/ENGINEERING_LOG.md`.
2. **Complete & Wire All 50 Tasks:**
   - Ensure all 7 `family_*.py` modules exist and pass physics checks.
   - Register all 50 tasks in `curriculum_learning/tasks/__init__.py` (`len(TASK_REGISTRY) == 50`, `len(TASK_METADATA) == 50`).
   - Add `tests/test_all_50_tasks.py` testing every single one of the 50 tasks (`impl="jax"`):
     - `obs.shape == (155,)`, `action_size == 8`, `max_contact_points == 32`, `iterations == 12/16`, arm capsules present,
     - zero unexpected contacts at `"home"` keyframe & `reset`,
     - `init_kp > 0.04 m` (never starts solved), finite obs/reward/qpos after 5 zero-action steps.
   - Update `scripts/sync_notebooks.py` to bundle all 7 `family_*.py` modules and generate **`notebooks/03_phase1_50task_sweep.ipynb`** (configurable `SHARD = "0/4"`, `SEEDS = "0"`, `RUNS_DIR = .../phase1_calibration_final/`, `NUM_ENVS = 2048` on L4/A100), then push it to Google Drive.
   - Run full `pytest -v` and commit to `main`.

### Stage B — Phase 1: Empirical Difficulty Calibration of All 50 Tasks
Run in **2 passes** across 3–4 parallel browser Colab Pro tabs (L4/A100) using `--shard 0/4`, `1/4`, `2/4`, `3/4` into one shared Drive folder (`phase1_calibration_final/`):
1. **Pass 1 (`--seeds 0 --render_seed0`, all 50 tasks):**
   - Easy/medium tasks early-stop in ~30–90 s; hard tasks run ~3–6 min (`40M` steps @ `NUM_ENVS=2048`). Total wall clock across 4 shards: ~1–1.5 hours.
   - **Visual Audit:** Inspect all 50 `rollout_keyframes.png` filmstrips to verify zero physics exploits, unreachable goals, or broken contacts before running seeds 1 & 2.
2. **Pass 2 (`--seeds 1 2`, no video rendering, all 50 tasks):**
   - Produces full 3-seed `D_auc_mean ± std`, `T_50_median`, `T_80_median`, `S_final_mean ± std`, and `solvable` (`S_final >= 0.60`) in `task_rankings.csv`.
3. **Export Phase 1 Report Assets:**
   - Run `scripts/generate_report_assets.py` → `fig1`–`fig4` (`.png` + `.pdf`), `table_rankings.md`, `table_rankings.tex`, `report_summary.md`.

### Stage C — Phase 2: Core Pretraining-Difficulty vs. Generalization Experiment
1. **Stratified Task Splits (from empirical `task_rankings.csv`, never hand-guessed):**
   - **Held-Out Evaluation Suite (~10–12 tasks):** Stratified across skill families and empirical difficulty quantiles, plus unsolvable/near-ceiling compositional stress tests (e.g., `StackTwoCubes`, `StackThreeCubes`, `SlideLatchAndOpenDoor`).
   - **Pretraining Pools (matched task count $N_{\text{pool}}$ and matched total training steps $B_{\text{pretrain}}$):**
     - **Easy Pretraining Pool** (bottom quantile of solvable `D_auc`)
     - **Medium Pretraining Pool** (middle quantile of solvable `D_auc`)
     - **Hard Pretraining Pool** (top quantile of solvable `D_auc` with `S_final >= 0.60`)
     - **Uniform / Mixed-Difficulty Baseline** (equal mix across Easy/Medium/Hard)
     - **Curriculum Baseline** (Easy → Medium → Hard progression under the same total step budget)
2. **Multi-Task Pretraining Pipeline (to build in Phase 2):**
   - Add `curriculum_learning/train_multitask.py`: unified 155-D policy trained across a pool of tasks (vectorized task-sharded parallel envs or round-robin synchronized PPO updates with shared observation normalization and frozen Method A reward), saving checkpoints at matched step intervals across 3 seeds per condition.
3. **Transfer Evaluation (`curriculum_learning/eval_transfer.py`):**
   - **Zero-Shot Transfer:** Evaluate pretrained checkpoints directly on all held-out tasks (64 deterministic episodes each).
   - **Fine-Tuning Sample Efficiency:** Fine-tune each pretrained checkpoint (vs. scratch baseline) on every held-out task for a fixed fine-tuning budget; measure transfer $D_{\text{AUC}}$, $T_{50}$, $T_{80}$, and $S_{\text{final}}$.
   - **Statistical Analysis:** Bootstrap CIs / paired tests comparing Hard vs. Medium vs. Easy vs. Uniform vs. Curriculum pretraining across seeds and skill families.

### Stage D — Phase 3: Ablations & Paper/Presentation Deliverables
- Ablation check: does Hard pretraining help specifically on **cross-family** transfer, **higher-$M$ compositional** transfer, or **in-family** precision?
- Compile final publication plots, keyframe comparisons, LaTeX tables, and slide deck figures from `docs/` and Drive artifacts.

---

## 6. Known Environment Gotchas (Quick Reference)
- **VS Code Colab extension:** Frequently hangs silently on `"Assigning server..."` (check `View → Output → Colab`). Browser Colab works reliably and we can push/pull notebooks & Drive outputs directly with `gdrive` CLI.
- **Package pins (Cell 1 & `requirements.txt`):** Must pin `"playground>=0.0.4,<1.0.0"`, `"mujoco>=3.2.0,<4.0.0"`, `"mujoco-mjx>=3.2.0,<4.0.0"`, `"flax>=0.12"` (playground ≥ 1.0 dropped the MJX/Brax API).
- **EGL order:** `os.environ["MUJOCO_GL"] = "egl"` MUST be set before any `import mujoco` on headless Colab.
- **PowerShell:** Avoid nested double quotes inside single-quoted `python -c` commands on Windows; prefer script files or pytest.
- **Data hygiene:** Never mix runs from different reward/PPO/physics versions in the same `phase1_*` Drive folder.
