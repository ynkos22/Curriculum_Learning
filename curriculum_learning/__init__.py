"""Curriculum_Learning: Method A Franka Emika Panda manipulation benchmark (MJX)."""

from curriculum_learning.rewards import (
    LOCAL_KEYPOINTS,
    METHOD_A_CONFIG,
    MethodARewardConfig,
    UNIFIED_OBS_DIM,
    build_unified_obs,
    compute_method_a_reward,
    pose_to_keypoints,
)

__all__ = [
    "LOCAL_KEYPOINTS",
    "METHOD_A_CONFIG",
    "MethodARewardConfig",
    "UNIFIED_OBS_DIM",
    "build_unified_obs",
    "compute_method_a_reward",
    "pose_to_keypoints",
]
