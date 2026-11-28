# Phase 2 Experimental Design: Pretraining Difficulty vs. Generalization

> **Status:** Task splits locked (`curriculum_learning/phase2_splits.py`), derived deterministically from Phase 1 3-seed calibration (150/150 runs complete).
> **Date:** 2026-11-28

---

## 1. Phase 1 Calibration Summary (50 Tasks × 3 Seeds = 150 Runs)

All 50 Franka Panda manipulation tasks were calibrated under strictly frozen controls (`METHOD_A_CONFIG`, 155-D unified observation space, `H = 500`, `B = 40M`, `NUM_ENVS = 2048` on L4, Brax PPO `(256, 256, 256)` MLPs, 3 seeds `0, 1, 2`).

- **Canonical 3-seed data:** `runs/phase1_calibration_final/combined_task_rankings_3seed.csv` & `combined_summary_3seed.csv` (Modal Volume `curriculum-learning-phase1` holds all 100 Pass 2 runs + 26 Pass 1 runs; Google Drive `1EtI87eD7gU6UGD12XyA2iPH8OmHNnJqG` holds the 24 Colab Pass 1 runs).
- **3-Seed Success Spread (`S_final_mean`):**
  - Mastered (`>= 90%`): **8 / 50**
  - Solvable (`50% – 89%`): **10 / 50**
  - Partial (`10% – 49%`): **8 / 50**
  - Trace (`>0% – 9%`): **8 / 50**
  - Unsolved (`0.0%`): **16 / 50**
  - **18 / 50** have 3-seed mean `>= 50%`; **26 / 50** reach `>= 50%` on at least one seed.

---

## 2. Deterministic Systematic Split Rule (Zero Cherry-Picking)

To eliminate subjective task selection, all 50 tasks are ordered strictly by `(D_auc_mean ascending, final_kp_dist_mean ascending, task_name ascending)` and partitioned into 4 empirical bands:

1. **Band 1 — Easy (ranks 1–9, 9 tasks):** `D_auc ∈ [0.096, 0.417]`
2. **Band 2 — Medium (ranks 10–18, 9 tasks):** `D_auc ∈ [0.446, 0.833]`
3. **Band 3 — Hard (ranks 19–26, 8 tasks):** `D_auc ∈ [0.848, 0.983]` *(all remaining tasks with best-seed `S >= 50%`)*
4. **Band 4 — Ultra-Hard (ranks 27–50, 24 tasks):** `D_auc ∈ [0.992, 1.000]` *(unsolved from scratch at 40M)*

Within each band, Held-Out Evaluation tasks are selected via **uniform stride**:
- **Band 1:** hold out indices `[2, 5, 8]` (3 tasks) → **6** `Easy-Only` pretrain tasks.
- **Band 2:** hold out indices `[2, 5, 8]` (3 tasks) → **6** `Medium-Only` pretrain tasks.
- **Band 3:** hold out indices `[3, 7]` (2 tasks) → **6** `Hard-Only` pretrain tasks.
- **Band 4:** stride-4 `[0, 4, 8, 12, 16, 20]` → **6** `Ultra-Hard-Only` pretrain tasks; offset stride-4 `[2, 6, 10, 14, 18, 22]` → **6** Held-Out Ultra-Hard tasks; remaining **12** tasks untouched as reserve.
- **Uniform Mix & Curriculum ($K = 6$):** indices `[1, 4]` from each of `Easy-Only`, `Medium-Only`, and `Hard-Only` (strict subset of pretrain tasks; zero overlap with Held-Out).

---

## 3. Locked Pretraining Pools (Matched $K = 6$ Tasks per Condition)

| Condition | Mean `D_auc` | `D_auc` Range | Mean `S_final` | Tasks ($K = 6$) |
| :--- | :---: | :---: | :---: | :--- |
| **`easy`** | **0.213** | `0.096 – 0.377` | 98.6% | `PressButton`, `ToggleLever`, `CloseDrawer`, `OpenHingedDoor`, `LiftHingedLid`, `SlideLatchAndOpenDoor` |
| **`medium`** | **0.658** | `0.446 – 0.792` | 61.0% | `TurnRotaryDial`, `KnockDownBlock`, `RollCylinderToZone`, `PickPlaceCube`, `RotateHeavyBlockInPlace`, `PickPlaceLBlock` |
| **`hard`** | **0.884** | `0.848 – 0.922` | 45.3% | `PushLongBarPose`, `PickPlaceCube6DoF`, `PickPlaceCylinder`, `PickPlaceSlipperyCube`, `LiftGateAndPushCube`, `PushCubeWide` |
| **`ultra_hard`** | **0.998** | `0.992 – 1.000` | 0.2% | `InsertBlockLooseSlot`, `PushCubeThroughMaze`, `TipBlockUpright`, `DropCubeInBin`, `PickUnderOverhang`, `OpenDrawerAndRetrieveCube` |
| **`uniform`** | **0.579** | `0.114 – 0.915` | 58.0% | `ToggleLever`, `LiftHingedLid`, `KnockDownBlock`, `RotateHeavyBlockInPlace`, `PickPlaceCube6DoF`, `LiftGateAndPushCube` |
| **`curriculum`** | **0.579** | `0.114 – 0.915` | 58.0% | Same 6 tasks as `uniform`, staged Easy → Medium → Hard with light replay |

### Curriculum Stage Schedule (3 Equal Compute Stages)
- **Stage 1 (0–33% steps):** 100% Easy (`ToggleLever` 50%, `LiftHingedLid` 50%)
- **Stage 2 (33–67% steps):** 80% Medium (`KnockDownBlock` 40%, `RotateHeavyBlockInPlace` 40%) + 20% Easy replay (10% each)
- **Stage 3 (67–100% steps):** 70% Hard (`PickPlaceCube6DoF` 35%, `LiftGateAndPushCube` 35%) + 20% Medium replay (10% each) + 10% Easy replay (5% each)

---

## 4. Locked Held-Out Evaluation Suite (14 Tasks — Strictly Unseen)

Covers **all 7 / 7 skill families** (`articulated`: 2, `push`: 3, `reorient`: 2, `pick_place`: 2, `precision`: 2, `multi_object`: 2, `multi_stage`: 1):

- **Learnable Held-Out (8 tasks, `D_auc ∈ [0.164, 0.983]`) — tests sample-efficiency speedup:**
  - `OpenDrawer` (`0.164`), `SlideSwitchLinear` (`0.232`), `RollSphereIntoPocket` (`0.417`), `PushFlatDisc` (`0.557`), `FlipSlab180` (`0.777`), `PickPlaceThinStick` (`0.833`), `ThreadRingOnPeg` (`0.869`), `PushCubeShort` (`0.983`)
- **Ultra-Hard Held-Out (6 tasks, `D_auc ∈ [0.997, 1.000]`) — tests capability unlock over 0% scratch baseline:**
  - `ReorientLBlockOnTable` (`0.997`), `SortTwoCubes` (`1.000`), `StackTwoCubes` (`1.000`), `InsertBlockTightSlot` (`1.000`), `LiftCubeStraight` (`1.000`), `OpenDrawerAndPlaceCube` (`1.000`)

---

## 5. Multi-Task Pretraining Protocol (Decoupled from Eval)

- **Controlled Variables:** Exact same Brax PPO `(256, 256, 256)` policy & value MLPs, `RunningStatisticsState` obs normalizer, 155-D unified observation space, frozen `METHOD_A_CONFIG` reward, `H = 500`, `lr = 4e-4`, `entropy_cost = 5e-3`, `discounting = 0.99`, `max_grad_norm = 1.0`, `num_updates_per_batch = 6`.
- **Matched Compute:** Every condition trains for the exact same total environment steps (`B_pretrain = 120,000,000` steps = 20M steps/task equivalent across 6 tasks) across 3 seeds (`0, 1, 2`).
- **Simultaneous Multi-Task Updates (No Arbitrary Order):** Static conditions (`easy`, `medium`, `hard`, `ultra_hard`, `uniform`) collect rollouts from all 6 tasks simultaneously on every update step and compute a single combined PPO gradient over all active tasks.
- **Checkpoint Compatibility:** Saved checkpoints (`params.pkl`, `best_params.pkl`, plus stage snapshots) use the exact Brax tuple `(normalizer_params, policy_params, value_params)` so they drop directly into `train_baseline.py` / `eval_transfer.py` for zero-shot or fine-tuning evaluation later.
- **Skill-Family Confound Mitigation:** Because Band 1 is predominantly `articulated_mechanisms`, Phase 2 evaluation will report both **overall transfer** and **out-of-family (cross-family) transfer** across all 7 held-out skill families.
