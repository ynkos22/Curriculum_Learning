"""Task #39: SortTwoCubes (★★★, M=2).

Multi-object sorting task: move `box_a` (green) from the near-left region to
far-left Pad A and `box_b` (blue) from the near-right region to far-right Pad B
under the strictly frozen Method A reward and unified 155-D observation space
(`entity_mask = [1.0, 1.0, 0.0]`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import jax
import jax.numpy as jnp
from mujoco import mjx

from curriculum_learning.env_base import (
    find_free_object_body,
    find_target_mocap_id,
)
from curriculum_learning.rewards import (
    METHOD_A_CONFIG,
    NUM_KEYPOINTS,
    pose_to_keypoints,
)
from curriculum_learning.tasks.custom_panda_base import MethodACustomPandaEnv
from curriculum_learning.tasks.stack_two_cubes import STACK_TWO_CUBES_XML


@dataclass(frozen=True)
class SortTwoCubesConfig:
    """Task geometry and randomization parameters (reward stays strictly frozen)."""

    episode_length: int = 200
    box_a_spawn_center: Tuple[float, float] = (0.40, -0.09)
    box_b_spawn_center: Tuple[float, float] = (0.40, 0.09)
    goal_a_center: Tuple[float, float] = (0.58, -0.14)
    goal_b_center: Tuple[float, float] = (0.58, 0.14)
    jitter_xy: Tuple[float, float] = (0.03, 0.03)
    cube_half_height: float = 0.03
    action_scale: float = 0.04
    impl: str = "auto"
    naconmax: int = 24 * 1024
    naccdmax: int = 24 * 1024
    njmax: int = 128


class SortTwoCubes(MethodACustomPandaEnv):
    """Task #39 (★★★, M=2): Move two cubes to their respective target pads."""

    task_name = "SortTwoCubes"
    skill_family = "multi_object_compositional"
    num_entities = 2
    est_difficulty = 3

    def __init__(
        self,
        task_config: Optional[SortTwoCubesConfig] = None,
        impl: str = "auto",
        naconmax: Optional[int] = None,
        naccdmax: Optional[int] = None,
    ):
        cfg = task_config or SortTwoCubesConfig()
        effective_impl = (
            cfg.impl if (impl == "auto" and cfg.impl != "auto") else impl
        )
        self.task_config = cfg

        super().__init__(
            xml_string=STACK_TWO_CUBES_XML,
            keyframe_name="home",
            xml_path="<custom:sort_two_cubes>",
            episode_length=cfg.episode_length,
            action_scale=cfg.action_scale,
            impl=effective_impl,
            naconmax=(cfg.naconmax if naconmax is None else int(naconmax)),
            naccdmax=(cfg.naccdmax if naccdmax is None else int(naccdmax)),
            njmax=cfg.njmax,
        )

        self._box_a_body_id, self._box_a_qpos_adr, self._box_a_dof_adr = (
            find_free_object_body(self._mj_model, preferred_names=("box_a",))
        )
        self._box_b_body_id, self._box_b_qpos_adr, self._box_b_dof_adr = (
            find_free_object_body(self._mj_model, preferred_names=("box_b",))
        )
        self._mocap_a_id = find_target_mocap_id(
            self._mj_model, candidates=("mocap_target_a",)
        )
        self._mocap_b_id = find_target_mocap_id(
            self._mj_model, candidates=("mocap_target_b",)
        )

    def _sample_task_reset(
        self, rng: jax.Array, base_data: mjx.Data
    ) -> Tuple[mjx.Data, jax.Array]:
        cfg = self.task_config
        rng_sa, rng_sb, rng_ga, rng_gb = jax.random.split(rng, 4)

        jx, jy = cfg.jitter_xy
        z = cfg.cube_half_height
        lo = jnp.array([-jx, -jy], dtype=jnp.float32)
        hi = jnp.array([jx, jy], dtype=jnp.float32)

        def _jitter(key: jax.Array, center: Tuple[float, float]) -> jax.Array:
            delta = jax.random.uniform(key, (2,), minval=lo, maxval=hi)
            return jnp.array([center[0] + delta[0], center[1] + delta[1], z], dtype=jnp.float32)

        box_a_pos = _jitter(rng_sa, cfg.box_a_spawn_center)
        box_b_pos = _jitter(rng_sb, cfg.box_b_spawn_center)
        goal_a_pos = _jitter(rng_ga, cfg.goal_a_center)
        goal_b_pos = _jitter(rng_gb, cfg.goal_b_center)

        identity_quat = jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
        identity_mat = jnp.eye(3, dtype=jnp.float32)

        qpos = base_data.qpos.at[
            self._box_a_qpos_adr : self._box_a_qpos_adr + 7
        ].set(jnp.concatenate([box_a_pos, identity_quat]))
        qpos = qpos.at[
            self._box_b_qpos_adr : self._box_b_qpos_adr + 7
        ].set(jnp.concatenate([box_b_pos, identity_quat]))

        zeros6 = jnp.zeros((6,), dtype=jnp.float32)
        qvel = base_data.qvel.at[
            self._box_a_dof_adr : self._box_a_dof_adr + 6
        ].set(zeros6)
        qvel = qvel.at[
            self._box_b_dof_adr : self._box_b_dof_adr + 6
        ].set(zeros6)

        mocap_pos = base_data.mocap_pos
        mocap_quat = base_data.mocap_quat
        if self._mocap_a_id is not None:
            mocap_pos = mocap_pos.at[self._mocap_a_id].set(goal_a_pos)
            mocap_quat = mocap_quat.at[self._mocap_a_id].set(identity_quat)
        if self._mocap_b_id is not None:
            mocap_pos = mocap_pos.at[self._mocap_b_id].set(goal_b_pos)
            mocap_quat = mocap_quat.at[self._mocap_b_id].set(identity_quat)

        data = base_data.replace(
            qpos=qpos,
            qvel=qvel,
            mocap_pos=mocap_pos,
            mocap_quat=mocap_quat,
        )

        goal_kp_a = pose_to_keypoints(goal_a_pos, identity_mat, self._local_kp, xp=jnp)
        goal_kp_b = pose_to_keypoints(goal_b_pos, identity_mat, self._local_kp, xp=jnp)
        goal_keypoints = (
            jnp.zeros(
                (METHOD_A_CONFIG.max_entities, NUM_KEYPOINTS, 3),
                dtype=jnp.float32,
            )
            .at[0]
            .set(goal_kp_a)
            .at[1]
            .set(goal_kp_b)
        )
        return data, goal_keypoints

    def _extract_entities(self, data: mjx.Data) -> Tuple[jax.Array, jax.Array]:
        pos_a = data.xpos[self._box_a_body_id]
        mat_a = data.xmat[self._box_a_body_id]
        pos_b = data.xpos[self._box_b_body_id]
        mat_b = data.xmat[self._box_b_body_id]

        kp_a = pose_to_keypoints(pos_a, mat_a, self._local_kp, xp=jnp)
        kp_b = pose_to_keypoints(pos_b, mat_b, self._local_kp, xp=jnp)

        grasp_positions = (
            jnp.zeros((METHOD_A_CONFIG.max_entities, 3), dtype=jnp.float32)
            .at[0]
            .set(pos_a)
            .at[1]
            .set(pos_b)
        )
        obj_keypoints = (
            jnp.zeros(
                (METHOD_A_CONFIG.max_entities, NUM_KEYPOINTS, 3),
                dtype=jnp.float32,
            )
            .at[0]
            .set(kp_a)
            .at[1]
            .set(kp_b)
        )
        return grasp_positions, obj_keypoints

    def _check_out_of_bounds(self, data: mjx.Data) -> jax.Array:
        pos_a = data.xpos[self._box_a_body_id]
        pos_b = data.xpos[self._box_b_body_id]
        oob_a = jnp.any(jnp.abs(pos_a) > 1.0) | (pos_a[2] < 0.0)
        oob_b = jnp.any(jnp.abs(pos_b) > 1.0) | (pos_b[2] < 0.0)
        return oob_a | oob_b
