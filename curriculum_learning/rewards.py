"""Frozen Method A Multi-Entity Keypoint Reward & Unified Observation Builder.

Every task in the 50-task bank imports this single frozen reward function and
unified 155-D observation builder so that reward design and network architecture
remain strictly controlled variables across all difficulty levels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np

try:
    import jax
    import jax.numpy as jnp

    _HAS_JAX = True
except ImportError:
    jax = None
    jnp = None
    _HAS_JAX = False


PANDA_QPOS_DIM = 9      # 7 arm joints + 2 gripper finger joints
PANDA_QVEL_DIM = 9      # 7 arm velocities + 2 gripper finger velocities
PANDA_ACTION_DIM = 8    # 7 arm actuators + 1 gripper actuator
NUM_KEYPOINTS = 4       # Origin + 3 orthogonal axis tips


@dataclass(frozen=True)
class MethodARewardConfig:
    """Strictly frozen reward constants shared across all 50 tasks."""

    alpha: float = 0.08         # Undiluted banked reach weight per entity (balanced near-range & cliff-free on M>=2)
    beta: float = 0.92          # Mean keypoint progress weight across M entities (5.75:1 goal-to-reach on M=2)
    gamma: float = 0.0005       # Mild L2 action regularization (small enough not to block 30 cm traversal)
    k_reach: float = 3.5        # Reach tanh steepness (1/m; 2x faster Cube-1 reach than 2.0, still 11.6x uphill at 29 cm)
    k_kp: float = 5.0           # Keypoint distance tanh steepness (1/m; smooth gradient 0-40 cm)
    success_tol: float = 0.03   # Uniform binary success threshold (3 cm)
    keypoint_scale: float = 0.04  # Local orthogonal axis offset (4 cm)
    max_entities: int = 3       # Fixed entity slot budget (M in {1, 2, 3})


METHOD_A_CONFIG = MethodARewardConfig()

# Canonical local keypoints: origin + 3 orthogonal axis tips (4, 3).
# Unifies 3D position and 3D orientation into a single Euclidean distance (meters).
LOCAL_KEYPOINTS = np.array(
    [
        [0.0, 0.0, 0.0],
        [METHOD_A_CONFIG.keypoint_scale, 0.0, 0.0],
        [0.0, METHOD_A_CONFIG.keypoint_scale, 0.0],
        [0.0, 0.0, METHOD_A_CONFIG.keypoint_scale],
    ],
    dtype=np.float32,
)

# Unified observation dimension across all 50 tasks:
# proprio: qpos(9) + qvel(9) + ee_pos(3) + ee_rot6d(6) + last_action(8) = 35
# per entity slot: mask(1) + grasp_rel(3) + obj_kp_rel(12) + goal_kp_rel_obj(12) + goal_kp_rel_ee(12) = 40
# total = 35 + 3 * 40 = 155
PROPRIO_OBS_DIM = PANDA_QPOS_DIM + PANDA_QVEL_DIM + 3 + 6 + PANDA_ACTION_DIM
ENTITY_SLOT_OBS_DIM = 1 + 3 + (NUM_KEYPOINTS * 3) * 3
UNIFIED_OBS_DIM = PROPRIO_OBS_DIM + METHOD_A_CONFIG.max_entities * ENTITY_SLOT_OBS_DIM


def _resolve_xp(arr: Any, xp: Any = None):
    if xp is not None:
        return xp
    if _HAS_JAX and isinstance(arr, jax.Array):
        return jnp
    return np


def quat_to_mat(quat: Any, xp: Any = None):
    """Convert MuJoCo quaternion [w, x, y, z] to a 3x3 rotation matrix."""
    xp = _resolve_xp(quat, xp)
    norm = xp.sqrt(xp.sum(quat * quat, axis=-1, keepdims=True) + 1e-12)
    q = quat / norm
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]

    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - z * w)
    r02 = 2.0 * (x * z + y * w)

    r10 = 2.0 * (x * y + z * w)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - x * w)

    r20 = 2.0 * (x * z - y * w)
    r21 = 2.0 * (y * z + x * w)
    r22 = 1.0 - 2.0 * (x * x + y * y)

    row0 = xp.stack([r00, r01, r02], axis=-1)
    row1 = xp.stack([r10, r11, r12], axis=-1)
    row2 = xp.stack([r20, r21, r22], axis=-1)
    return xp.stack([row0, row1, row2], axis=-2)


def pose_to_keypoints(
    pos: Any,
    mat: Any,
    local_kp: Any = LOCAL_KEYPOINTS,
    xp: Any = None,
):
    """Map local keypoints (K, 3) into world coordinates given pos (3,) and mat (3, 3) or (9,)."""
    xp = _resolve_xp(pos, xp)
    rot = xp.reshape(mat, (3, 3))
    lkp = xp.asarray(local_kp, dtype=xp.float32)
    return pos[None, :] + lkp @ rot.T


def compute_entity_keypoint_dists(
    obj_keypoints: Any,
    goal_keypoints: Any,
    xp: Any = None,
):
    """Return mean Euclidean keypoint distance (meters) per entity slot: shape (M_max,)."""
    xp = _resolve_xp(obj_keypoints, xp)
    diff = obj_keypoints - goal_keypoints
    # +1e-12 avoids NaN autodiff gradients at zero distance in JAX.
    per_kp = xp.sqrt(xp.sum(diff * diff, axis=-1) + 1e-12)
    return xp.mean(per_kp, axis=-1)


def compute_method_a_reward(
    ee_pos: Any,
    grasp_positions: Any,
    obj_keypoints: Any,
    goal_keypoints: Any,
    entity_mask: Any,
    action: Any,
    cfg: MethodARewardConfig = METHOD_A_CONFIG,
    xp: Any = None,
) -> Tuple[Any, Dict[str, Any]]:
    """Compute the strictly frozen Method A Multi-Entity Keypoint Reward.

    Args:
        ee_pos: (3,) gripper TCP world position.
        grasp_positions: (M_max, 3) grasp/contact site world positions.
        obj_keypoints: (M_max, K, 3) current entity keypoints in world frame.
        goal_keypoints: (M_max, K, 3) goal entity keypoints in world frame.
        entity_mask: (M_max,) binary float mask (1.0 active, 0.0 padded).
        action: (A,) action vector applied at this step.
        cfg: Frozen reward constants (never altered per task).

    Returns:
        (reward_scalar, metrics_dict)
    """
    xp = _resolve_xp(ee_pos, xp)
    mask = xp.asarray(entity_mask, dtype=xp.float32)
    is_active = mask > 0.5
    num_active = xp.maximum(xp.sum(mask), 1.0)

    # 1. Per-entity keypoint distance (meters) and solved status
    kp_dists = compute_entity_keypoint_dists(obj_keypoints, goal_keypoints, xp=xp)
    is_solved = is_active & (kp_dists < cfg.success_tol)
    is_unsolved = is_active & (~is_solved)
    num_solved = xp.sum(xp.asarray(is_solved, dtype=xp.float32))
    any_unsolved = xp.any(is_unsolved)

    # 2. Banked, strictly monotonic reach toward nearest active *unsolved* entity.
    #    Each solved entity permanently banks 1.0 in the reach numerator so crossing
    #    success_tol never creates a negative reward cliff on M>=2 tasks.
    reach_candidates = xp.where(any_unsolved, is_unsolved, is_active)

    ee_diff = grasp_positions - ee_pos[None, :]
    ee_dists = xp.sqrt(xp.sum(ee_diff * ee_diff, axis=-1) + 1e-12)
    masked_ee_dists = xp.where(reach_candidates, ee_dists, 1e6)
    min_ee_dist = xp.min(masked_ee_dists)
    active_reach = xp.where(
        any_unsolved, 1.0 - xp.tanh(cfg.k_reach * min_ee_dist), 0.0
    )
    reach_reward = cfg.alpha * (num_solved + active_reach)

    # 3. Mean keypoint progress across all M active entities
    per_entity_goal = (1.0 - xp.tanh(cfg.k_kp * kp_dists)) * mask
    goal_reward = cfg.beta * (xp.sum(per_entity_goal) / num_active)

    # 4. Small action smoothness/magnitude penalty
    action_penalty = cfg.gamma * xp.mean(action * action)

    reward = xp.asarray(reach_reward + goal_reward - action_penalty, dtype=xp.float32)

    # Uniform binary success metric
    max_kp_dist = xp.max(xp.where(is_active, kp_dists, 0.0))
    mean_kp_dist = xp.sum(kp_dists * mask) / num_active
    success = xp.asarray(max_kp_dist < cfg.success_tol, dtype=xp.float32)

    metrics = {
        "reward": reward,
        "reach_reward": xp.asarray(reach_reward, dtype=xp.float32),
        "goal_reward": xp.asarray(goal_reward, dtype=xp.float32),
        "action_penalty": xp.asarray(action_penalty, dtype=xp.float32),
        "min_ee_dist": xp.asarray(min_ee_dist, dtype=xp.float32),
        "keypoint_dist": xp.asarray(max_kp_dist, dtype=xp.float32),
        "mean_kp_dist": xp.asarray(mean_kp_dist, dtype=xp.float32),
        "success": success,
    }
    return reward, metrics


def build_unified_obs(
    arm_qpos: Any,
    arm_qvel: Any,
    ee_pos: Any,
    ee_mat: Any,
    last_action: Any,
    grasp_positions: Any,
    obj_keypoints: Any,
    goal_keypoints: Any,
    entity_mask: Any,
    xp: Any = None,
):
    """Build the fixed-size 155-D observation vector shared by all 50 tasks."""
    xp = _resolve_xp(ee_pos, xp)
    rot = xp.reshape(ee_mat, (3, 3))
    ee_rot6d = xp.concatenate([rot[:, 0], rot[:, 1]], axis=-1)

    mask = xp.asarray(entity_mask, dtype=xp.float32)
    mask_col = mask[:, None]
    mask_kp = mask[:, None, None]

    grasp_rel = (grasp_positions - ee_pos[None, :]) * mask_col
    obj_kp_rel = ((obj_keypoints - ee_pos[None, None, :]) * mask_kp).reshape(
        mask.shape[0], -1
    )
    goal_kp_rel_obj = ((goal_keypoints - obj_keypoints) * mask_kp).reshape(
        mask.shape[0], -1
    )
    goal_kp_rel_ee = ((goal_keypoints - ee_pos[None, None, :]) * mask_kp).reshape(
        mask.shape[0], -1
    )

    entity_block = xp.concatenate(
        [mask_col, grasp_rel, obj_kp_rel, goal_kp_rel_obj, goal_kp_rel_ee],
        axis=-1,
    ).reshape(-1)

    return xp.concatenate(
        [
            xp.asarray(arm_qpos, dtype=xp.float32),
            xp.asarray(arm_qvel, dtype=xp.float32),
            xp.asarray(ee_pos, dtype=xp.float32),
            xp.asarray(ee_rot6d, dtype=xp.float32),
            xp.asarray(last_action, dtype=xp.float32),
            entity_block,
        ],
        axis=-1,
    )
