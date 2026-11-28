"""Task #16: PickPlaceCube6DoF (★★★★, M=1).

Pick up a cube placed at a randomized table position and yaw, and carry it to a
randomized 3D aerial target position and 3D orientation under the strictly
frozen Method A reward function and unified 155-D observation space.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import jax
import jax.numpy as jnp
from mujoco import mjx
from mujoco_playground._src import mjx_env
import numpy as np

from curriculum_learning.env_base import (
    find_free_object_body,
    find_target_mocap_id,
)
from curriculum_learning.rewards import quat_to_mat
from curriculum_learning.tasks.custom_panda_base import (
    MethodACustomPandaEnv,
    euler_xyz_to_quat,
    yaw_to_quat,
)


@dataclass(frozen=True)
class PickPlaceCube6DoFConfig:
    """Task geometry and randomization parameters (reward stays strictly frozen)."""

    episode_length: int = 500
    spawn_x_range: Tuple[float, float] = (0.40, 0.58)
    spawn_y_range: Tuple[float, float] = (-0.15, 0.15)
    spawn_z: float = 0.03
    goal_x_range: Tuple[float, float] = (0.40, 0.58)
    goal_y_range: Tuple[float, float] = (-0.15, 0.15)
    goal_z_range: Tuple[float, float] = (0.15, 0.35)
    goal_roll_pitch_limit: float = float(np.pi / 4.0)
    spawn_yaw_limit: float = float(np.pi / 2.0)
    goal_yaw_limit: float = float(np.pi / 2.0)
    action_scale: float = 0.04
    impl: str = "auto"
    naconmax: int = 24 * 1024
    naccdmax: int = 24 * 1024
    njmax: int = 128


class PickPlaceCube6DoF(MethodACustomPandaEnv):
    """Task #16 (★★★★, M=1): 6-DoF cube pick-and-place to 3D position + orientation."""

    task_name = "PickPlaceCube6DoF"
    skill_family = "prehensile_pick_place"
    num_entities = 1
    est_difficulty = 4

    def __init__(
        self,
        task_config: Optional[PickPlaceCube6DoFConfig] = None,
        impl: str = "auto",
        naconmax: Optional[int] = None,
        naccdmax: Optional[int] = None,
    ):
        cfg = task_config or PickPlaceCube6DoFConfig()
        effective_impl = (
            cfg.impl if (impl == "auto" and cfg.impl != "auto") else impl
        )
        self.task_config = cfg

        xml_file = (
            mjx_env.ROOT_PATH
            / "manipulation"
            / "franka_emika_panda"
            / "xmls"
            / "mjx_single_cube.xml"
        )
        super().__init__(
            xml_string=xml_file.read_text(),
            keyframe_name="home",
            xml_path=xml_file.as_posix(),
            episode_length=cfg.episode_length,
            action_scale=cfg.action_scale,
            impl=effective_impl,
            naconmax=(cfg.naconmax if naconmax is None else int(naconmax)),
            naccdmax=(cfg.naccdmax if naccdmax is None else int(naccdmax)),
            njmax=cfg.njmax,
        )

        self._obj_body_id, self._obj_qpos_adr, self._obj_dof_adr = (
            find_free_object_body(self._mj_model, preferred_names=("box",))
        )
        self._target_mocap_id = find_target_mocap_id(
            self._mj_model, candidates=("mocap_target",)
        )

    def _sample_task_reset(
        self, rng: jax.Array, base_data: mjx.Data
    ) -> Tuple[mjx.Data, jax.Array]:
        cfg = self.task_config
        (
            rng_sx,
            rng_sy,
            rng_syaw,
            rng_gx,
            rng_gy,
            rng_gz,
            rng_roll,
            rng_pitch,
            rng_gyaw,
        ) = jax.random.split(rng, 9)

        # Spawn cube resting on table with randomized x, y, and yaw.
        spawn_x = jax.random.uniform(
            rng_sx, (), minval=cfg.spawn_x_range[0], maxval=cfg.spawn_x_range[1]
        )
        spawn_y = jax.random.uniform(
            rng_sy, (), minval=cfg.spawn_y_range[0], maxval=cfg.spawn_y_range[1]
        )
        spawn_yaw = jax.random.uniform(
            rng_syaw, (), minval=-cfg.spawn_yaw_limit, maxval=cfg.spawn_yaw_limit
        )
        obj_pos = jnp.array([spawn_x, spawn_y, cfg.spawn_z], dtype=jnp.float32)
        obj_quat = yaw_to_quat(spawn_yaw)

        # Sample 3D aerial goal position + reachable 3D wrist orientation.
        goal_x = jax.random.uniform(
            rng_gx, (), minval=cfg.goal_x_range[0], maxval=cfg.goal_x_range[1]
        )
        goal_y = jax.random.uniform(
            rng_gy, (), minval=cfg.goal_y_range[0], maxval=cfg.goal_y_range[1]
        )
        goal_z = jax.random.uniform(
            rng_gz, (), minval=cfg.goal_z_range[0], maxval=cfg.goal_z_range[1]
        )
        goal_pos = jnp.array([goal_x, goal_y, goal_z], dtype=jnp.float32)

        goal_roll = jax.random.uniform(
            rng_roll,
            (),
            minval=-cfg.goal_roll_pitch_limit,
            maxval=cfg.goal_roll_pitch_limit,
        )
        goal_pitch = jax.random.uniform(
            rng_pitch,
            (),
            minval=-cfg.goal_roll_pitch_limit,
            maxval=cfg.goal_roll_pitch_limit,
        )
        goal_yaw = jax.random.uniform(
            rng_gyaw,
            (),
            minval=-cfg.goal_yaw_limit,
            maxval=cfg.goal_yaw_limit,
        )
        goal_quat = euler_xyz_to_quat(goal_roll, goal_pitch, goal_yaw)
        goal_mat = quat_to_mat(goal_quat, xp=jnp)

        qpos = base_data.qpos.at[
            self._obj_qpos_adr : self._obj_qpos_adr + 7
        ].set(jnp.concatenate([obj_pos, obj_quat]))
        qvel = base_data.qvel.at[
            self._obj_dof_adr : self._obj_dof_adr + 6
        ].set(jnp.zeros((6,), dtype=jnp.float32))

        replace_kwargs = {"qpos": qpos, "qvel": qvel}
        if self._target_mocap_id is not None:
            replace_kwargs["mocap_pos"] = base_data.mocap_pos.at[
                self._target_mocap_id
            ].set(goal_pos)
            replace_kwargs["mocap_quat"] = base_data.mocap_quat.at[
                self._target_mocap_id
            ].set(goal_quat)

        data = base_data.replace(**replace_kwargs)
        goal_keypoints = self._pack_single_entity_keypoints(goal_pos, goal_mat)
        return data, goal_keypoints

    def _extract_entities(self, data: mjx.Data) -> Tuple[jax.Array, jax.Array]:
        obj_pos = data.xpos[self._obj_body_id]
        obj_mat = data.xmat[self._obj_body_id]
        return (
            self._pack_single_entity_pos(obj_pos),
            self._pack_single_entity_keypoints(obj_pos, obj_mat),
        )

    def _check_out_of_bounds(self, data: mjx.Data) -> jax.Array:
        box_pos = data.xpos[self._obj_body_id]
        return jnp.any(jnp.abs(box_pos) > 1.0) | (box_pos[2] < 0.0)
