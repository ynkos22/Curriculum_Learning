"""Base wrapper and MuJoCo model introspection utilities for Method A Panda tasks."""

from __future__ import annotations

from typing import Any, Optional, Sequence, Tuple

import mujoco
import numpy as np

from curriculum_learning.rewards import UNIFIED_OBS_DIM


def find_gripper_site_id(
    mj_model: mujoco.MjModel,
    candidates: Sequence[str] = ("gripper", "link_tcp", "attachment_site", "tcp"),
) -> int:
    """Locate the Panda gripper TCP site ID robustly across XML variants."""
    for name in candidates:
        site_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, name)
        if site_id >= 0:
            return int(site_id)
    if mj_model.nsite > 0:
        return int(mj_model.nsite - 1)
    raise ValueError("No sites found in MuJoCo model for gripper TCP.")


def find_free_object_body(
    mj_model: mujoco.MjModel,
    preferred_names: Sequence[str] = ("box", "cube", "object"),
) -> Tuple[int, int, int]:
    """Locate a free-joint object body and return (body_id, qpos_adr, dof_adr)."""
    for name in preferred_names:
        body_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, name)
        if body_id >= 0:
            jnt_adr = int(mj_model.body_jntadr[body_id])
            jnt_num = int(mj_model.body_jntnum[body_id])
            for j in range(jnt_adr, jnt_adr + jnt_num):
                if mj_model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                    return int(body_id), int(mj_model.jnt_qposadr[j]), int(mj_model.jnt_dofadr[j])

    # Fallback: first body in the model that owns a free joint.
    for j in range(mj_model.njnt):
        if mj_model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            body_id = int(mj_model.jnt_bodyid[j])
            return body_id, int(mj_model.jnt_qposadr[j]), int(mj_model.jnt_dofadr[j])

    raise ValueError("No free-joint object body found in MuJoCo model.")


def find_target_mocap_id(
    mj_model: mujoco.MjModel,
    candidates: Sequence[str] = ("mocap_target", "target"),
) -> Optional[int]:
    """Locate an optional mocap body index used for visual goal markers."""
    for name in candidates:
        body_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, name)
        if body_id >= 0 and mj_model.body_mocapid[body_id] >= 0:
            return int(mj_model.body_mocapid[body_id])
    if mj_model.nmocap > 0:
        return 0
    return None


def find_panda_arm_indices(mj_model: mujoco.MjModel) -> Tuple[np.ndarray, np.ndarray]:
    """Return the 9 Panda qpos and qvel indices (7 arm joints + 2 finger joints)."""
    joint_names = [f"joint{i}" for i in range(1, 8)] + ["finger_joint1", "finger_joint2"]
    qpos_idx = []
    qvel_idx = []
    for name in joint_names:
        jid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid >= 0:
            qpos_idx.append(int(mj_model.jnt_qposadr[jid]))
            qvel_idx.append(int(mj_model.jnt_dofadr[jid]))
    if len(qpos_idx) == 9:
        return np.asarray(qpos_idx, dtype=np.int32), np.asarray(qvel_idx, dtype=np.int32)
    return np.arange(9, dtype=np.int32), np.arange(9, dtype=np.int32)


class MethodAPandaBase:
    """Shared MjxEnv property delegation mixin for all Method A Panda tasks."""

    _base_env: Any

    @property
    def xml_path(self) -> str:
        return self._base_env.xml_path

    @property
    def action_size(self) -> int:
        return self._base_env.action_size

    @property
    def observation_size(self) -> int:
        return UNIFIED_OBS_DIM

    @property
    def mj_model(self) -> mujoco.MjModel:
        return self._base_env.mj_model

    @property
    def mjx_model(self) -> Any:
        return self._base_env.mjx_model

    @property
    def dt(self) -> float:
        return self._base_env.dt

    @property
    def sim_dt(self) -> float:
        return self._base_env.sim_dt

    @property
    def n_substeps(self) -> int:
        return self._base_env.n_substeps

    @property
    def backend(self) -> str:
        return "mjx"

    def render(self, trajectory: Any, **kwargs) -> Any:
        return self._base_env.render(trajectory, **kwargs)
