# Methodology & Experiment Log — `Curriculum_Learning`

> **Research Question:** *Does the difficulty of tasks during pretraining improve models' generalizable skills?*
> Specifically, do robotic manipulation policies pretrained on harder tasks learn more generalizable skills than policies pretrained on easier tasks under matched compute, architecture, and reward structure?

---

## 1. Controlled Experimental Variables

To ensure observed generalization differences reflect **task difficulty** rather than hidden confounders, the following four variables are held strictly constant across all 50 tasks:

### 1.1 Fixed Embodiment & Simulator
* **Robot:** Franka Emika Panda (7-DoF arm + parallel jaw gripper, 8-D delta-position action space, 9-D proprioceptive `qpos`/`qvel`).
* **Physics Engine:** MuJoCo 3.x + MJX / MuJoCo Warp (`playground < 1.0`, `ctrl_dt = 0.02 s`, `sim_dt = 0.005 s`, `action_scale = 0.04`).
* **Scene Geometry Constraint:** All custom scenes use primitive MuJoCo geoms (`box`, `cylinder`, `capsule`, `sphere`) and standard joints (`free`, `slide`, `hinge`) for GPU-parallel throughput.

### 1.2 Controlled Reward Function — Method A (Multi-Entity Keypoint Average)
Hand-crafting separate rewards per task confounds *task difficulty* with *reward-shaping quality* and introduces hidden human motion hints. Instead, every task uses the **exact same frozen formula** defined in [rewards.py](../curriculum_learning/rewards.py) (`METHOD_A_CONFIG`):

Each task exposes $M \in \{1, 2, 3\}$ active target entities (free objects and/or articulated moving links), each with a grasp/contact site $p_i \in \mathbb{R}^3$ and $K = 4$ canonical body-attached keypoints $X_i \in \mathbb{R}^{4 \times 3}$ (origin + 3 orthogonal axis tips at offset $s = 0.04\text{ m}$) with target keypoints $G_i$.

$$d_{\text{kp}}(X_i, G_i) = \frac{1}{4}\sum_{k=1}^{4}\|X_{i,k} - G_{i,k}\|_2$$

$$r_t = \alpha \Big(1 - \tanh\big(k_{\text{reach}} \cdot \min_{i \in \mathcal{U}} \|p_{\text{ee}} - p_i\|_2\big)\Big) + \frac{\beta}{M}\sum_{i=1}^{M}\Big(1 - \tanh\big(k_{\text{kp}} \cdot d_{\text{kp}}(X_i, G_i)\big)\Big) - \gamma \cdot \frac{1}{A}\|a_t\|_2^2$$

| Frozen Constant | Value | Role |
|---|---:|---|
| $\alpha$ | `0.25` | Gripper reach toward nearest unsolved entity ($\mathcal{U}$) |
| $\beta$ | `0.75` | Mean keypoint progress across all $M$ active entities |
| $\gamma$ | `0.005` | Mean squared action regularization |
| $k_{\text{reach}}$ | `5.0` | Reach shaping steepness ($\text{m}^{-1}$) |
| $k_{\text{kp}}$ | `8.0` | Keypoint distance shaping steepness ($\text{m}^{-1}$) |
| $\epsilon$ (`success_tol`) | `0.03 m` | Uniform binary success threshold across all 50 tasks |
| `keypoint_scale` | `0.04 m` | Unifies 3D position + 3D orientation in meters |
| `max_entities` | `3` | Fixed slot budget ($M \in \{1, 2, 3\}$) |

### 1.3 Unified Observation Space (155-D)
Every task outputs an identical **155-dimensional** float32 vector so one policy network trains and transfers across any subset of the 50 tasks without architecture changes:

| Block | Dim | Contents |
|---|---:|---|
| Arm + Finger `qpos` | 9 | 7 arm joints + 2 gripper finger joints |
| Arm + Finger `qvel` | 9 | 7 arm velocities + 2 gripper velocities |
| End-Effector Pose | 9 | TCP position (3) + continuous 6D rotation (6) |
| Previous Action | 8 | Last applied 8-D action |
| Entity Slots ($\times 3$) | 120 | Per slot (40): `mask`(1), `grasp_rel_ee`(3), `obj_kp_rel_ee`(12), `goal_kp_rel_obj`(12), `goal_kp_rel_ee`(12); zero-masked when inactive |
| **Total** | **155** | Identical across all 50 tasks |

### 1.4 Fixed Baseline RL Algorithm (Phase 1 Calibration)
* **Algorithm:** Brax PPO with observation normalization (`normalize_observations=True`).
* **Architecture:** Policy MLP `(256, 256, 256)`, Value MLP `(256, 256, 256)`.
* **Fixed Pilot Hyperparameters:** `learning_rate=3e-4`, `entropy_cost=1e-2`, `discounting=0.97`, `batch_size=512`, `num_minibatches=8`, `num_updates_per_batch=8`, `unroll_length=10`, `episode_length=150`.
* *(Frozen after the 3-task hard-pilot validation—never tuned per task.)*

---

## 2. Phase 1 Difficulty Measurement Protocol

Rather than guessing task difficulty, every task in [TASKS.md](../TASKS.md) is calibrated empirically from scratch across **3 random seeds** over a fixed environment-step budget $B$ (hardware-independent):

* **Sustained Episode Success Rate $S(t) \in [0, 1]$:** Evaluated on **64 deterministic rollouts** at each checkpoint. An episode succeeds iff $\max_{i} d_{\text{kp}}(X_i, G_i) < 0.03\text{ m}$ holds for **all of the final 5 steps** (prevents 1-frame fly-by successes and ensures fairness across short and multi-stage tasks).
* **Primary Difficulty Score ($D_{\text{AUC}} \in [0, 1]$):**
  $$D_{\text{AUC}} = 1 - \frac{1}{B}\int_0^B S(t)\,dt$$
  Captures both sample efficiency and asymptotic mastery without right-censoring ties (`0.0` = instant mastery, `1.0` = unsolvable).
* **Secondary Sample-Complexity Metrics ($T_{50}, T_{80}$):** First environment step where $S(t) \ge 0.50$ (or $0.80$) for **2 consecutive eval checkpoints**.
* **Solvability Gate ($S_{\text{final}}$):** Mean $S(t)$ over the final 3 eval checkpoints. Tasks with $S_{\text{final}} \ge 0.60$ are eligible for pretraining pools; tasks below `0.60` are separated into held-out stress tests so unsolvable exploration failures never confound "hard" pretraining.
* **Controlled Early Stopping:** If a task sustains $S(t) \ge 0.95$ for **3 consecutive evals**, training stops early and its plateau $S(t_{\text{stop}})$ is imputed across $[t_{\text{stop}}, B]$ when computing $D_{\text{AUC}}$.

---

## 3. Stored Artifacts & Presentation Pipeline

Every calibration run writes self-contained documentation artifacts to `<RUNS_DIR>/phase1_calibration/<task_name>/seed_<k>/`:
1. `config.json` — Exact reproducibility snapshot (git commit, GPU, `impl`, PPO args, frozen `METHOD_A_CONFIG`, UTC timestamp).
2. `history.csv` — Streaming per-eval curve (`step`, `elapsed_sec`, `eval_reward`, `episode_success_rate`, `any_step_success_rate`, `step_success_frac`, `mean_final_kp_dist_m`, `median_final_kp_dist_m`, `mean_final_ee_dist_m`).
3. `summary.json` — Final `D_auc`, `T_50`, `T_80`, `S_final`, `S_max`, wall time, and termination status.
4. `params.pkl` — Saved policy checkpoint.
5. `rollout.mp4` + `rollout_keyframes.png` (5-frame trajectory filmstrip for static slides/papers, saved on `seed_0`).

Master tables (`summary.csv`, `task_rankings.csv`) are auto-rebuilt at the root of `phase1_calibration/`.

### Generating Paper / Presentation Figures & Tables
```bash
python scripts/generate_report_assets.py \
    --phase_dir runs/phase1_calibration \
    --out_dir reports/phase1
```
Produces high-DPI `.png` + vector `.pdf` charts (`fig1_difficulty_spectrum`, `fig2_learning_curves`, `fig3_difficulty_by_family`, `fig4_speed_vs_ceiling`), plus ready-to-paste `table_rankings.md`, `table_rankings.tex`, and `report_summary.md`.

---

## 4. Experiment & Decision Log

| Date | Milestone / Decision | Outcome / Notes |
|---|---|---|
| 2026-11-27 | Selected Franka Emika Panda in MuJoCo MJX (`playground<1.0`) + Brax PPO for GPU-parallel meta-learning on Colab Pro. | Pinned `playground<1.0` & `mujoco<4.0` (v1.1+ moved to `reaf`/`mujoco-warp`); added JAX ≥ 0.11 `device_put_replicated` shim for Brax 0.14.2. |
| 2026-11-27 | Locked Method A (Multi-Entity Keypoint Average) as a strictly controlled reward function and drafted 50-task bank across 7 skill families ([TASKS.md](../TASKS.md)). | Eliminates per-task reward shaping confounds while natively supporting $M \in \{1, 2, 3\}$ multi-stage tasks. |
| 2026-11-27 | First baseline validation on Task #1 (`PushCubeShort`, T4 GPU, `impl="jax"`, 5M steps). | Learned cleanly and visually solved push task in rendered rollout video. |
| 2026-11-27 | Implemented Phase 1 calibration logger, sharded sweep runner, and 3 diverse hard pilot tasks (`OpenDrawer`, `PickPlaceCube6DoF`, `StackTwoCubes`). | Ready for Colab Pro L4/A100 `impl="warp"` pilot run (`notebooks/02_hard_tasks_pilot.ipynb`) to verify fixed PPO hyperparameters on hard tasks. |
