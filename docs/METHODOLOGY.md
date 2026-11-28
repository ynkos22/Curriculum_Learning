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

$$r_t = \alpha\Big(N_{\text{solved}} + \mathbb{I}[N_{\text{solved}} < M]\cdot\max_{i \in \mathcal{U}}\big(1 - \tanh(k_{\text{reach}}\|p_{\text{ee}} - p_i\|_2)\big)\Big) + \frac{\beta}{M}\sum_{i=1}^{M}\Big(1 - \tanh\big(k_{\text{kp}} \cdot d_{\text{kp}}(X_i, G_i)\big)\Big) - \gamma \cdot \frac{1}{A}\|a_t\|_2^2$$

| Frozen Constant | Value | Role |
|---|---:|---|
| $\alpha$ | `0.08` | Undiluted banked multi-entity reach toward nearest unsolved entity ($\mathcal{U}$); solved entities bank `1.0` with zero cliff and balanced near/far gradient |
| $\beta$ | `0.92` | Mean keypoint progress across all $M$ active entities (`5.75:1` goal-to-reach on $M=2$) |
| $\gamma$ | `0.0005` | Mild mean squared action regularization (small enough not to create a long-range reach moat) |
| $k_{\text{reach}}$ | `3.5` | Reach shaping steepness ($\text{m}^{-1}$; fast near-range Cube-1 reach while staying 11.6× uphill at 29 cm) |
| $k_{\text{kp}}$ | `5.0` | Keypoint distance shaping steepness ($\text{m}^{-1}$; smooth non-saturating gradient 0–40 cm) |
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
* **Fixed Calibrated Hyperparameters (v5, post-pilot):** `learning_rate=4e-4`, `entropy_cost=5e-3`, `discounting=0.99`, `max_grad_norm=1.0`, `batch_size=512`, `num_minibatches=8`, `num_updates_per_batch=6`, `unroll_length=10`, `episode_length=500` (10.0 s; raised from 200 pre-sweep, see [ENGINEERING_LOG.md](ENGINEERING_LOG.md) Issue 14), `budget_steps=40_000_000` (`num_evals=40`).
* **Physics & Memory Controls:** Non-self-colliding arm capsules (`link4`–`link7`, `contype=0, conaffinity=3`) + `hand_capsule` on all tasks; `max_contact_points=32`, `iterations=12`, `ls_iterations=16`, Warp `warn_overflow=0`, dynamic `naconmax = max(24K, 24 * num_envs)`, and subprocess isolation per `(task, seed)` in `run_calibration_sweep.py` to prevent Warp/XLA CUDA mempool accumulation across 50 tasks.
* *(Frozen across all 50 tasks—never tuned per task.)*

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
4. `params.pkl` + `best_params.pkl` — Final and best-eval policy checkpoints.
5. `rollout.mp4` (`320×240`, stride-2 / `25 fps`) + `rollout_keyframes.png` (5-frame trajectory filmstrip for static slides/papers, saved on `seed_0`).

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

*(For full root-cause breakdowns, evidence, and the complete engineering & troubleshooting history of every physics, reward, PPO, VRAM, and cloud-runner issue uncovered so far, see [ENGINEERING_LOG.md](ENGINEERING_LOG.md).)*

| Date | Milestone / Decision | Outcome / Notes |
|---|---|---|
| 2026-11-27 | Selected Franka Emika Panda in MuJoCo MJX (`playground<1.0`) + Brax PPO for GPU-parallel meta-learning on Colab Pro. | Pinned `playground<1.0` & `mujoco<4.0` (v1.1+ moved to `reaf`/`mujoco-warp`); added JAX ≥ 0.11 `device_put_replicated` shim for Brax 0.14.2. |
| 2026-11-27 | Locked Method A (Multi-Entity Keypoint Average) as a strictly controlled reward function and drafted 50-task bank across 7 skill families ([TASKS.md](../TASKS.md)). | Eliminates per-task reward shaping confounds while natively supporting $M \in \{1, 2, 3\}$ multi-stage tasks. |
| 2026-11-27 | First baseline validation on Task #1 (`PushCubeShort`, T4 GPU, `impl="jax"`, 5M steps). | Learned cleanly and visually solved push task in rendered rollout video. |
| 2026-11-27 | Implemented Phase 1 calibration logger, sharded sweep runner, and 3 diverse hard pilot tasks (`OpenDrawer`, `PickPlaceCube6DoF`, `StackTwoCubes`). | Ran Pilot v1 on Colab T4 with `impl="warp"` (~72k env steps/sec, ~4 min per 10M steps — 40×–50× faster than `impl="jax"`). |
| 2026-11-27 | Audited Pilot v1 videos & curves (`OpenDrawer`: 96.9% but arm ghosted through thin `mjx_cabinet` plate; `PickPlaceCube6DoF`: `kp=3.29 cm`, 35.9% still climbing at 10M; `StackTwoCubes`: froze at `ee=3.26 cm` hover local optimum; OOM on Task 3 at `NUM_ENVS=1024`). | Applied 4 global pre-50-task fixes (Pilot v2): (1) added `link4`–`link7` collision capsules (`contype=0, conaffinity=3`) + solid enclosed tabletop `OpenDrawer`; (2) updated frozen Method A to `alpha=0.10, beta=0.90, k_kp=5.0`; (3) aligned PPO defaults with DeepMind Panda config (`lr=1e-3, entropy=2e-2, gamma=0.99, H=200, B=20M`); (4) reduced `naconmax` to `24*1024` + added per-job subprocess VRAM isolation. |
| 2026-11-27 | Audited Pilot v2 results (27 min total on T4, 0 OOM): `OpenDrawer` hit **100.0% (`D_auc=0.064`, `kp=0.10 cm`, zero ghosting)**; `PickPlaceCube6DoF` picked cube cleanly (`kp=3.58 cm`, `31.2%` peak) but oscillated at 12.7M/19.1M; `StackTwoCubes` climbed to `rew=129.3 / ee=9.4 cm` then collapsed at 9.5M into floor. | Applied Pilot v3 stability fix: added **`max_grad_norm=1.0`**, tuned fixed `(256,256,256)` PPO defaults to `lr=5e-4, entropy=1e-2, num_minibatches=8`, bounded `PickPlaceCube6DoF` yaw to reachable `±90°`, and added `SortTwoCubes` ($M=2$) to validate multi-object Method A. |
| 2026-11-28 | Audited Pilot v3 on Colab L4 (`PickPlaceCube6DoF` jumped to **65.6% peak / 60.4% final, `kp=2.71 cm`** and still rising at 20M; `SortTwoCubes` reached `ee=4.5 cm` then collapsed at 18M; `StackTwoCubes` pushed blue cube next to pad; 5,000+ Warp solver overflow warning lines truncated Colab logs). | Applied Pilot v4 global fixes: (1) raised `max_contact_points=32`, `iterations=12`, `ls_iterations=16`, silenced Warp `warn_overflow=0`, and scaled `naconmax = max(24K, 24*num_envs)`; (2) stabilized fixed PPO defaults to `lr=3e-4, ent=3e-3, num_updates_per_batch=4, unroll_length=20, budget_steps=40M` + `best_params.pkl`; (3) bumped L4 `NUM_ENVS=2048` and sped up calibration video rendering (`320×240`, stride-2 / 25 fps). |
| 2026-11-28 | Audited Pilot v4 from Drive (zero spam, zero collapse, 22 s video rendering, 3.2–6.3 min per 41.5M steps): keyframes showed BOTH `SortTwoCubes` and `StackTwoCubes` solved Cube 1 by `t = 25%` then froze on it for `t = 50%–100%`; `PickPlaceCube6DoF` finished on A100@4096 in 192 s (`56.2%` peak, still rising) before A100 crashed on `SortTwoCubes`@4096. | Applied Pilot v5 global fixes: (1) replaced discontinuous reach switch with **banked cliff-free Method A reach** (`alpha=0.15, beta=0.85`, eliminating the `-0.084/step` penalty when Entity 1 crosses `3 cm`); (2) restored PPO update cadence (`unroll_length=10, num_updates_per_batch=6, lr=4e-4, entropy_cost=5e-3`, 4× faster learning than v4 while staying stable); (3) capped A100/L4 `NUM_ENVS=2048` to prevent `4096`-world $M \ge 2$ memory crashes. |
| 2026-11-28 | Scripted-oracle audit of the 50-task bank showed M=3 and multi-stage tasks cannot finish inside the 200-step episode (e.g. `StackThreeCubes` >260 steps, `RotateHeavyBlockInPlace` 519). | Raised `episode_length` 200 → 500 uniformly for all 50 tasks (frozen control change, ENGINEERING_LOG Issue 14); Pilots v1–v5 are not comparable and the 5 pilot tasks are re-run inside `phase1_calibration_final/`. |
