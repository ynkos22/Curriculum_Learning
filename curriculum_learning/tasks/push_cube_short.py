"""Task #1: PushCubeShort (★, M=1).

Push a cube 10 cm straight ahead on a flat table to a target pose using the
Franka Emika Panda arm under the strictly frozen Method A reward function.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np

from curriculum_learning.env_base import (
    MethodAPandaBase,
    find_free_object_body,
    find_gripper_site_id,
    find_panda_arm_indices,
    find_target_mocap_id,
)
from curriculum_learning.rewards import (
    LOCAL_KEYPOINTS,
    METHOD_A_CONFIG,
    NUM_KEYPOINTS,
    PANDA_ACTION_DIM,
    build_unified_obs,
    compute_method_a_reward,
    pose_to_keypoints,
)

try:
    from mujoco_playground._src import mjx_env as _mjx_env
    _MJX_ENV_BASE = _mjx_env.MjxEnv
except Exception:  # pragma: no cover - optional base class for isinstance checks
    _MJX_ENV_BASE = object


@dataclass(frozen=True)
class PushCubeShortConfig:
    """Task geometry/spawn configuration (reward stays strictly frozen)."""

    episode_length: int = 500
    spawn_x_range: Tuple[float, float] = (0.45, 0.50)
    spawn_y_range: Tuple[float, float] = (-0.05, 0.05)
    push_distance: float = 0.10  # 10 cm straight ahead (+x)
    action_scale: float = 0.04
    impl: str = "auto"  # 'warp' on GPU, 'jax' on CPU


class PushCubeShort(MethodAPandaBase, _MJX_ENV_BASE):
    """Task #1 (★, M=1): Push a cube 10 cm straight ahead on the table."""

    task_name = "PushCubeShort"
    skill_family = "non_prehensile_push"
    num_entities = 1
    est_difficulty = 1

    def __init__(
        self,
        task_config: Optional[PushCubeShortConfig] = None,
        impl: str = "auto",
    ):
        # Lazy imports avoid stale None bindings after %pip install in notebooks
        # and surface the exact missing dependency if an import fails.
        import jax
        import jax.numpy as jnp
        from mujoco import mjx
        from mujoco_playground import registry

        from curriculum_learning.tasks.custom_panda_base import resolve_impl

        self._jax = jax
        self._jnp = jnp
        self._mjx = mjx

        self.task_config = task_config or PushCubeShortConfig()
        effective_impl = (
            self.task_config.impl
            if (impl == "auto" and self.task_config.impl != "auto")
            else impl
        )
        resolved_impl = resolve_impl(effective_impl)

        base_cfg = registry.get_default_config("PandaPickCube")
        if hasattr(base_cfg, "action_scale"):
            base_cfg.action_scale = self.task_config.action_scale
        if hasattr(base_cfg, "episode_length"):
            base_cfg.episode_length = self.task_config.episode_length
        if hasattr(base_cfg, "impl"):
            base_cfg.impl = resolved_impl

        self._config = base_cfg
        self._base_env = registry.load("PandaPickCube", config=base_cfg)
        if resolved_impl == "warp" and hasattr(self._base_env, "_mjx_model"):
            opt_impl = getattr(self._base_env._mjx_model.opt, "_impl", None)
            if opt_impl is not None and hasattr(opt_impl, "warn_overflow"):
                self._base_env._mjx_model = self._base_env._mjx_model.replace(
                    opt=self._base_env._mjx_model.opt.replace(
                        _impl=opt_impl.replace(warn_overflow=0)
                    )
                )

        # Robustly introspect MuJoCo indices once at construction time.
        mj_model = self._base_env.mj_model
        self._gripper_site_id = find_gripper_site_id(mj_model)
        self._obj_body_id, self._obj_qpos_adr, self._obj_dof_adr = (
            find_free_object_body(mj_model)
        )
        self._target_mocap_id = find_target_mocap_id(mj_model)
        arm_qpos_idx, arm_qvel_idx = find_panda_arm_indices(mj_model)
        self._arm_qpos_idx = jnp.asarray(arm_qpos_idx, dtype=jnp.int32)
        self._arm_qvel_idx = jnp.asarray(arm_qvel_idx, dtype=jnp.int32)

        # Exact table-resting z height of the cube from the base XML.
        self._obj_init_z = float(mj_model.qpos0[self._obj_qpos_adr + 2])
        self._local_kp = jnp.asarray(LOCAL_KEYPOINTS, dtype=jnp.float32)

        # Entity mask for M=1 inside fixed M_max=3 unified slots.
        mask = np.zeros((METHOD_A_CONFIG.max_entities,), dtype=np.float32)
        mask[0] = 1.0
        self._entity_mask = jnp.asarray(mask, dtype=jnp.float32)

    @property
    def unwrapped(self) -> "PushCubeShort":
        return self

    def _pack_single_entity(
        self,
        obj_pos: Any,
        obj_mat: Any,
        goal_pos: Any,
        goal_mat: Any,
    ):
        """Pack M=1 entity pose & goal into fixed M_max=3 Method A slot tensors."""
        jnp = self._jnp
        m_max = METHOD_A_CONFIG.max_entities
        obj_kp_0 = pose_to_keypoints(obj_pos, obj_mat, self._local_kp, xp=jnp)
        goal_kp_0 = pose_to_keypoints(goal_pos, goal_mat, self._local_kp, xp=jnp)

        grasp_positions = jnp.zeros((m_max, 3), dtype=jnp.float32).at[0].set(obj_pos)
        obj_keypoints = (
            jnp.zeros((m_max, NUM_KEYPOINTS, 3), dtype=jnp.float32)
            .at[0]
            .set(obj_kp_0)
        )
        goal_keypoints = (
            jnp.zeros((m_max, NUM_KEYPOINTS, 3), dtype=jnp.float32)
            .at[0]
            .set(goal_kp_0)
        )
        return grasp_positions, obj_keypoints, goal_keypoints

    def _compute_obs_and_reward(
        self,
        data: Any,
        goal_pos: Any,
        goal_mat: Any,
        action: Any,
    ):
        jnp = self._jnp
        arm_qpos = data.qpos[self._arm_qpos_idx]
        arm_qvel = data.qvel[self._arm_qvel_idx]
        ee_pos = data.site_xpos[self._gripper_site_id]
        ee_mat = data.site_xmat[self._gripper_site_id]
        obj_pos = data.xpos[self._obj_body_id]
        obj_mat = data.xmat[self._obj_body_id]

        grasp_positions, obj_keypoints, goal_keypoints = self._pack_single_entity(
            obj_pos, obj_mat, goal_pos, goal_mat
        )
        reward, metrics = compute_method_a_reward(
            ee_pos=ee_pos,
            grasp_positions=grasp_positions,
            obj_keypoints=obj_keypoints,
            goal_keypoints=goal_keypoints,
            entity_mask=self._entity_mask,
            action=action,
            cfg=METHOD_A_CONFIG,
            xp=jnp,
        )
        obs = build_unified_obs(
            arm_qpos=arm_qpos,
            arm_qvel=arm_qvel,
            ee_pos=ee_pos,
            ee_mat=ee_mat,
            last_action=action,
            grasp_positions=grasp_positions,
            obj_keypoints=obj_keypoints,
            goal_keypoints=goal_keypoints,
            entity_mask=self._entity_mask,
            xp=jnp,
        )
        return obs, reward, metrics

    def reset(self, rng: Any) -> Any:
        jax = self._jax
        jnp = self._jnp
        mjx = self._mjx
        rng_base, rng_x, rng_y = jax.random.split(rng, 3)
        base_state = self._base_env.reset(rng_base)

        # Sample cube start in narrow central patch, resting flat on the table.
        spawn_x = jax.random.uniform(
            rng_x,
            shape=(),
            minval=self.task_config.spawn_x_range[0],
            maxval=self.task_config.spawn_x_range[1],
        )
        spawn_y = jax.random.uniform(
            rng_y,
            shape=(),
            minval=self.task_config.spawn_y_range[0],
            maxval=self.task_config.spawn_y_range[1],
        )
        obj_pos = jnp.array([spawn_x, spawn_y, self._obj_init_z], dtype=jnp.float32)
        obj_quat = jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32)

        # Target pose: 10 cm straight ahead (+x), same height and orientation.
        goal_pos = obj_pos + jnp.array(
            [self.task_config.push_distance, 0.0, 0.0], dtype=jnp.float32
        )
        goal_mat = jnp.eye(3, dtype=jnp.float32)

        # Update free-joint qpos/qvel and mocap visual target, then forward kinematics.
        qpos = base_state.data.qpos.at[
            self._obj_qpos_adr : self._obj_qpos_adr + 7
        ].set(jnp.concatenate([obj_pos, obj_quat]))
        qvel = base_state.data.qvel.at[
            self._obj_dof_adr : self._obj_dof_adr + 6
        ].set(jnp.zeros((6,), dtype=jnp.float32))

        replace_kwargs = {"qpos": qpos, "qvel": qvel}
        if self._target_mocap_id is not None:
            mocap_pos = base_state.data.mocap_pos.at[self._target_mocap_id].set(goal_pos)
            mocap_quat = base_state.data.mocap_quat.at[self._target_mocap_id].set(obj_quat)
            replace_kwargs["mocap_pos"] = mocap_pos
            replace_kwargs["mocap_quat"] = mocap_quat

        data = mjx.forward(self.mjx_model, base_state.data.replace(**replace_kwargs))

        zero_action = jnp.zeros((PANDA_ACTION_DIM,), dtype=jnp.float32)
        obs, _, metrics = self._compute_obs_and_reward(
            data=data,
            goal_pos=goal_pos,
            goal_mat=goal_mat,
            action=zero_action,
        )

        # Preserve all base_state.info keys so base_env.step() never breaks.
        info = dict(base_state.info)
        if "target_pos" in info:
            info["target_pos"] = goal_pos
        if "target_mat" in info:
            info["target_mat"] = goal_mat
        info["ma_goal_pos"] = goal_pos
        info["ma_goal_mat"] = goal_mat
        info["ma_last_action"] = zero_action

        return base_state.replace(
            data=data,
            obs=obs,
            reward=jnp.zeros((), dtype=jnp.float32),
            done=jnp.zeros((), dtype=jnp.float32),
            metrics=metrics,
            info=info,
        )

    def step(self, state: Any, action: Any) -> Any:
        next_base = self._base_env.step(state, action)
        goal_pos = state.info["ma_goal_pos"]
        goal_mat = state.info["ma_goal_mat"]

        obs, reward, metrics = self._compute_obs_and_reward(
            data=next_base.data,
            goal_pos=goal_pos,
            goal_mat=goal_mat,
            action=action,
        )

        info = dict(next_base.info)
        if "target_pos" in info:
            info["target_pos"] = goal_pos
        if "target_mat" in info:
            info["target_mat"] = goal_mat
        info["ma_goal_pos"] = goal_pos
        info["ma_goal_mat"] = goal_mat
        info["ma_last_action"] = action

        return next_base.replace(
            obs=obs,
            reward=reward,
            done=next_base.done,
            metrics=metrics,
            info=info,
        )
