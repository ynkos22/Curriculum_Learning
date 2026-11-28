"""Task #42: StackTwoCubes (★★★★, M=2).

Compositional multi-object stacking task: move `box_a` (green) to a randomized
table pad `(gx, gy, 0.03)` and stack `box_b` (blue) directly on top of it at
`(gx, gy, 0.09)` under the strictly frozen Method A reward function and unified
155-D observation space (`entity_mask = [1.0, 1.0, 0.0]`).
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


STACK_TWO_CUBES_XML = """\
<mujoco model="panda stack two cubes">
  <include file="mjx_scene.xml"/>

  <worldbody>
    <body name="box_a" pos="0.48 -0.09 0.03">
      <freejoint name="box_a_joint"/>
      <geom type="box" name="box_a" size="0.02 0.02 0.03" condim="3"
       friction="1 .03 .003" rgba="0.1 0.85 0.2 1" contype="3" conaffinity="3" solref="0.01 1"/>
    </body>
    <body name="box_b" pos="0.48 0.09 0.03">
      <freejoint name="box_b_joint"/>
      <geom type="box" name="box_b" size="0.02 0.02 0.03" condim="3"
       friction="1 .03 .003" rgba="0.15 0.45 0.95 1" contype="3" conaffinity="3" solref="0.01 1"/>
    </body>
    <body mocap="true" name="mocap_target_a">
      <geom type="box" size="0.02 0.02 0.03" rgba="0.1 0.85 0.2 0.25" contype="0" conaffinity="0"/>
    </body>
    <body mocap="true" name="mocap_target_b">
      <geom type="box" size="0.02 0.02 0.03" rgba="0.15 0.45 0.95 0.25" contype="0" conaffinity="0"/>
    </body>
  </worldbody>

  <keyframe>
    <key name="home"
      qpos="0 0.3 0 -1.57079 0 2.0 -0.7853 0.04 0.04 0.48 -0.09 0.03 1 0 0 0 0.48 0.09 0.03 1 0 0 0"
      ctrl="0 0.3 0 -1.57079 0 2.0 -0.7853 0.04"/>
  </keyframe>
</mujoco>
"""


@dataclass(frozen=True)
class StackTwoCubesConfig:
    """Task geometry and randomization parameters (reward stays strictly frozen)."""

    episode_length: int = 200
    box_a_center: Tuple[float, float] = (0.48, -0.09)
    box_b_center: Tuple[float, float] = (0.48, 0.09)
    spawn_jitter_xy: Tuple[float, float] = (0.04, 0.03)
    goal_pad_center: Tuple[float, float] = (0.52, 0.0)
    goal_pad_jitter_xy: Tuple[float, float] = (0.03, 0.03)
    cube_half_height: float = 0.03
    action_scale: float = 0.04
    impl: str = "auto"
    naconmax: int = 24 * 1024
    naccdmax: int = 24 * 1024
    njmax: int = 128


class StackTwoCubes(MethodACustomPandaEnv):
    """Task #42 (★★★★, M=2): Stack `box_b` on top of `box_a` at a target pad."""

    task_name = "StackTwoCubes"
    skill_family = "multi_object_compositional"
    num_entities = 2
    est_difficulty = 4

    def __init__(
        self,
        task_config: Optional[StackTwoCubesConfig] = None,
        impl: str = "auto",
        naconmax: Optional[int] = None,
        naccdmax: Optional[int] = None,
    ):
        cfg = task_config or StackTwoCubesConfig()
        effective_impl = (
            cfg.impl if (impl == "auto" and cfg.impl != "auto") else impl
        )
        self.task_config = cfg

        super().__init__(
            xml_string=STACK_TWO_CUBES_XML,
            keyframe_name="home",
            xml_path="<custom:stack_two_cubes>",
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
        rng_a, rng_b, rng_g = jax.random.split(rng, 3)

        jx, jy = cfg.spawn_jitter_xy
        z_bottom = cfg.cube_half_height
        z_top = 3.0 * cfg.cube_half_height  # 0.09 m (stacked directly on box_a)

        # Non-overlapping spawn on opposite sides of y=0.
        da = jax.random.uniform(
            rng_a,
            (2,),
            minval=jnp.array([-jx, -jy], dtype=jnp.float32),
            maxval=jnp.array([jx, jy], dtype=jnp.float32),
        )
        db = jax.random.uniform(
            rng_b,
            (2,),
            minval=jnp.array([-jx, -jy], dtype=jnp.float32),
            maxval=jnp.array([jx, jy], dtype=jnp.float32),
        )
        box_a_pos = jnp.array(
            [cfg.box_a_center[0] + da[0], cfg.box_a_center[1] + da[1], z_bottom],
            dtype=jnp.float32,
        )
        box_b_pos = jnp.array(
            [cfg.box_b_center[0] + db[0], cfg.box_b_center[1] + db[1], z_bottom],
            dtype=jnp.float32,
        )
        identity_quat = jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
        identity_mat = jnp.eye(3, dtype=jnp.float32)

        # Target stacking pad (gx, gy): box_a at z=0.03, box_b stacked at z=0.09.
        gjx, gjy = cfg.goal_pad_jitter_xy
        dg = jax.random.uniform(
            rng_g,
            (2,),
            minval=jnp.array([-gjx, -gjy], dtype=jnp.float32),
            maxval=jnp.array([gjx, gjy], dtype=jnp.float32),
        )
        gx = cfg.goal_pad_center[0] + dg[0]
        gy = cfg.goal_pad_center[1] + dg[1]
        goal_a_pos = jnp.array([gx, gy, z_bottom], dtype=jnp.float32)
        goal_b_pos = jnp.array([gx, gy, z_top], dtype=jnp.float32)

        # Write both cubes' free joints and zero their velocities.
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

        goal_kp_a = pose_to_keypoints(
            goal_a_pos, identity_mat, self._local_kp, xp=jnp
        )
        goal_kp_b = pose_to_keypoints(
            goal_b_pos, identity_mat, self._local_kp, xp=jnp
        )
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
