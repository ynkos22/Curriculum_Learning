"""Locked Phase 2 Pretraining & Held-Out Evaluation Task Splits.

Generated deterministically from the 3-seed Phase 1 empirical difficulty ranking
(`runs/phase1_calibration_final/combined_task_rankings_3seed.csv`, 50 tasks x 3 seeds = 150 runs),
sorted by (`D_auc_mean` ascending, `final_kp_dist_mean` ascending, `task_name` ascending).

Systematic Split Rule (zero hand-picking):
  1. Partition the 50 ranked tasks into 4 empirical bands:
     - Band 1 (Easy,       ranks  1- 9,  9 tasks): D_auc in [0.096, 0.417]
     - Band 2 (Medium,     ranks 10-18,  9 tasks): D_auc in [0.446, 0.833]
     - Band 3 (Hard,       ranks 19-26,  8 tasks): D_auc in [0.848, 0.983]
     - Band 4 (Ultra-Hard, ranks 27-50, 24 tasks): D_auc in [0.992, 1.000]
  2. Uniform-stride holdout within each band:
     - Band 1: hold out indices [2, 5, 8] (3 tasks) -> 6 Easy-Only pretrain tasks
     - Band 2: hold out indices [2, 5, 8] (3 tasks) -> 6 Medium-Only pretrain tasks
     - Band 3: hold out indices [3, 7]    (2 tasks) -> 6 Hard-Only pretrain tasks
     - Band 4: stride-4 [0, 4, 8, 12, 16, 20] -> 6 Ultra-Hard-Only pretrain tasks
               (pool defined but not run in Phase 2; optional follow-up);
               offset stride-4 [2, 6, 10, 14, 18, 22] -> 6 Held-Out Ultra-Hard tasks;
               remaining 12 tasks kept as untouched reserve.
  3. Uniform Mix & Curriculum (K = 6):
     - Indices [1, 4] from each of Easy-Only, Medium-Only, and Hard-Only
       (strict subset of pretrain tasks; zero overlap with Held-Out).
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from curriculum_learning.tasks import TASK_METADATA, TASK_REGISTRY

# Matched K = 6 pretraining pools
PRETRAIN_POOLS: Dict[str, Tuple[str, ...]] = {
    "easy": (
        "PressButton",
        "ToggleLever",
        "CloseDrawer",
        "OpenHingedDoor",
        "LiftHingedLid",
        "SlideLatchAndOpenDoor",
    ),
    "medium": (
        "TurnRotaryDial",
        "KnockDownBlock",
        "RollCylinderToZone",
        "PickPlaceCube",
        "RotateHeavyBlockInPlace",
        "PickPlaceLBlock",
    ),
    "hard": (
        "PushLongBarPose",
        "PickPlaceCube6DoF",
        "PickPlaceCylinder",
        "PickPlaceSlipperyCube",
        "LiftGateAndPushCube",
        "PushCubeWide",
    ),
    # Defined but not run in Phase 2 (optional follow-up); kept so scripts/tests can still select it.
    "ultra_hard": (
        "InsertBlockLooseSlot",
        "PushCubeThroughMaze",
        "TipBlockUpright",
        "DropCubeInBin",
        "PickUnderOverhang",
        "OpenDrawerAndRetrieveCube",
    ),
    "uniform": (
        "ToggleLever",
        "LiftHingedLid",
        "KnockDownBlock",
        "RotateHeavyBlockInPlace",
        "PickPlaceCube6DoF",
        "LiftGateAndPushCube",
    ),
    "curriculum": (
        "ToggleLever",
        "LiftHingedLid",
        "KnockDownBlock",
        "RotateHeavyBlockInPlace",
        "PickPlaceCube6DoF",
        "LiftGateAndPushCube",
    ),
}

# Staged sampling weights for the `curriculum` condition (same 6 tasks as `uniform`).
# Each stage runs for 1/3 of the total pretraining budget (e.g., 40M / 40M / 40M = 120M steps).
CURRICULUM_STAGES: Tuple[Dict[str, float], ...] = (
    # Stage 1 (0 - 33%): 100% Easy (2 tasks)
    {
        "ToggleLever": 0.50,
        "LiftHingedLid": 0.50,
    },
    # Stage 2 (33% - 67%): 80% Medium + 20% Easy replay
    {
        "ToggleLever": 0.10,
        "LiftHingedLid": 0.10,
        "KnockDownBlock": 0.40,
        "RotateHeavyBlockInPlace": 0.40,
    },
    # Stage 3 (67% - 100%): 70% Hard + 20% Medium replay + 10% Easy replay
    {
        "ToggleLever": 0.05,
        "LiftHingedLid": 0.05,
        "KnockDownBlock": 0.10,
        "RotateHeavyBlockInPlace": 0.10,
        "PickPlaceCube6DoF": 0.35,
        "LiftGateAndPushCube": 0.35,
    },
)

# Strictly unseen Held-Out Evaluation Suite (14 tasks covering all 7 skill families)
HELD_OUT_LEARNABLE: Tuple[str, ...] = (
    "OpenDrawer",
    "SlideSwitchLinear",
    "RollSphereIntoPocket",
    "PushFlatDisc",
    "FlipSlab180",
    "PickPlaceThinStick",
    "ThreadRingOnPeg",
    "PushCubeShort",
)

HELD_OUT_ULTRA_HARD: Tuple[str, ...] = (
    "ReorientLBlockOnTable",
    "SortTwoCubes",
    "StackTwoCubes",
    "InsertBlockTightSlot",
    "LiftCubeStraight",
    "OpenDrawerAndPlaceCube",
)

HELD_OUT_ALL: Tuple[str, ...] = HELD_OUT_LEARNABLE + HELD_OUT_ULTRA_HARD

# Untouched Band-4 reserve tasks (12 tasks)
RESERVE_BAND4_TASKS: Tuple[str, ...] = (
    "BalanceBarOnFulcrum",
    "PushCubeAroundWall",
    "ClearBlockerAndPushCube",
    "RemoveLidAndExtractCube",
    "InsertPegHorizontal",
    "BuildArchBridge",
    "SweepThreePucks",
    "PlaceCubeOnPedestal",
    "SwapTwoCubes",
    "PickOverBarrier",
    "StackThreeCubes",
    "ExtractCubeFromTightBin",
)


def validate_splits() -> None:
    """Assert zero train/eval leakage, exact K=6 pools, and full 50-task partition."""
    all_pretrain = set()
    for name, tasks in PRETRAIN_POOLS.items():
        if len(tasks) != 6:
            raise ValueError(f"Pool '{name}' has {len(tasks)} tasks, expected 6.")
        if len(set(tasks)) != 6:
            raise ValueError(f"Pool '{name}' contains duplicate tasks.")
        for t in tasks:
            if t not in TASK_REGISTRY:
                raise ValueError(f"Unknown task '{t}' in pool '{name}'.")
        all_pretrain.update(tasks)

    if set(PRETRAIN_POOLS["uniform"]) != set(PRETRAIN_POOLS["curriculum"]):
        raise ValueError("Uniform and curriculum pools must contain the exact same 6 tasks.")

    for idx, stage in enumerate(CURRICULUM_STAGES):
        total_w = sum(stage.values())
        if abs(total_w - 1.0) > 1e-6:
            raise ValueError(f"Curriculum stage {idx} weights sum to {total_w}, expected 1.0.")
        if not set(stage.keys()).issubset(set(PRETRAIN_POOLS["curriculum"])):
            raise ValueError(f"Curriculum stage {idx} contains task outside curriculum pool.")

    held_out = set(HELD_OUT_ALL)
    reserve = set(RESERVE_BAND4_TASKS)

    if all_pretrain & held_out:
        raise ValueError(f"Train/eval leakage detected: {sorted(all_pretrain & held_out)}")
    if all_pretrain & reserve:
        raise ValueError(f"Train/reserve overlap detected: {sorted(all_pretrain & reserve)}")
    if held_out & reserve:
        raise ValueError(f"Eval/reserve overlap detected: {sorted(held_out & reserve)}")

    union_all = all_pretrain | held_out | reserve
    expected_all = set(TASK_REGISTRY.keys())
    if union_all != expected_all:
        missing = sorted(expected_all - union_all)
        extra = sorted(union_all - expected_all)
        raise ValueError(f"Splits do not partition all 50 tasks. missing={missing}, extra={extra}")

    held_out_families = {TASK_METADATA[t]["skill_family"] for t in HELD_OUT_ALL}
    all_families = {m["skill_family"] for m in TASK_METADATA.values()}
    if held_out_families != all_families:
        raise ValueError(
            f"Held-out suite missing skill families: {sorted(all_families - held_out_families)}"
        )


def get_pretrain_tasks(condition: str) -> List[str]:
    """Return the ordered list of K=6 pretraining task names for a condition."""
    if condition not in PRETRAIN_POOLS:
        raise KeyError(
            f"Unknown pretraining condition '{condition}'. "
            f"Valid options: {sorted(PRETRAIN_POOLS.keys())}"
        )
    return list(PRETRAIN_POOLS[condition])
