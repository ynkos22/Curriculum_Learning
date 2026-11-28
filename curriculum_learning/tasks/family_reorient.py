"""Family 2: Toppling, Flipping & Surface Reorientation (Tasks #9-#13, M=1).

Implements all 5 tasks in the ``toppling_reorientation`` skill family from
``Curriculum_Learning/TASKS.md``:

- #9 ``KnockDownBlock`` (★): Tip a tall standing block down onto a flat pose.
- #10 ``TipBlockUpright`` (★★): Stand a lying rectangular block vertically upright.
- #11 ``RotateHeavyBlockInPlace`` (★★★): Pivot a heavy (non-liftable) block 105°-150° in place.
- #12 ``FlipSlab180`` (★★★★): Flip a wide flat slab completely upside down (180° pitch).
- #13 ``ReorientLBlockOnTable`` (★★★★): Tip and rotate an asymmetric welded L-block onto a stable target face.

All tasks inherit ``MethodACustomPandaEnv`` and share the strictly frozen
Method A reward function and unified 155-D observation space.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import jax
import jax.numpy as jnp
from mujoco import mjx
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


_PANDA_HOME_QPOS = "0 0.3 0 -1.57079 0 2.0 -0.7853 0.04 0.04"
_PANDA_HOME_CTRL = "0 0.3 0 -1.57079 0 2.0 -0.7853 0.04"
_PITCH_90_QUAT_STR = "0.7071068 0 0.7071068 0"


class _SingleFreeObjectReorientEnv(MethodACustomPandaEnv):
    """Shared Method A base for single-object toppling/reorientation tasks."""

    skill_family = "toppling_reorientation"
    num_entities = 1

    def _init_single_free_body(self, body_name: str) -> None:
        self._obj_body_id, self._obj_qpos_adr, self._obj_dof_adr = (
            find_free_object_body(self._mj_model, preferred_names=(body_name,))
        )
        self._target_mocap_id = find_target_mocap_id(
            self._mj_model, candidates=("mocap_target",)
        )

    def _write_free_body_and_mocap(
        self,
        base_data: mjx.Data,
        obj_pos: jax.Array,
        obj_quat: jax.Array,
        goal_pos: jax.Array,
        goal_quat: jax.Array,
    ) -> mjx.Data:
        qpos = base_data.qpos.at[
            self._obj_qpos_adr : self._obj_qpos_adr + 7
        ].set(jnp.concatenate([obj_pos, obj_quat]))
        qvel = base_data.qvel.at[
            self._obj_dof_adr : self._obj_dof_adr + 6
        ].set(jnp.zeros((6,), dtype=jnp.float32))

        replace_kwargs: Dict[str, Any] = {"qpos": qpos, "qvel": qvel}
        if self._target_mocap_id is not None:
            replace_kwargs["mocap_pos"] = base_data.mocap_pos.at[
                self._target_mocap_id
            ].set(goal_pos)
            replace_kwargs["mocap_quat"] = base_data.mocap_quat.at[
                self._target_mocap_id
            ].set(goal_quat)
        return base_data.replace(**replace_kwargs)

    def _extract_entities(self, data: mjx.Data) -> Tuple[jax.Array, jax.Array]:
        obj_pos = data.xpos[self._obj_body_id]
        obj_mat = data.xmat[self._obj_body_id]
        return (
            self._pack_single_entity_pos(obj_pos),
            self._pack_single_entity_keypoints(obj_pos, obj_mat),
        )

    def _check_out_of_bounds(self, data: mjx.Data) -> jax.Array:
        obj_pos = data.xpos[self._obj_body_id]
        return jnp.any(jnp.abs(obj_pos) > 1.0) | (obj_pos[2] < -0.02)


# =============================================================================
# Task #9: KnockDownBlock (★)
# =============================================================================

_KNOCK_DOWN_BLOCK_XML = f"""<mujoco model="panda knock down block">
  <include file="mjx_scene.xml"/>

  <worldbody>
    <body name="block" pos="0.45 0.0 0.06">
      <freejoint name="block_joint"/>
      <geom name="block" type="box" size="0.02 0.02 0.06" mass="0.12"
            condim="3" friction="0.7 0.02 0.002" rgba="0.85 0.25 0.20 1"
            contype="3" conaffinity="3" solref="0.01 1"/>
      <geom name="block_top_cap" type="box" density="0" pos="0 0 0.056" size="0.0205 0.0205 0.0045"
            rgba="0.98 0.85 0.15 1" contype="0" conaffinity="0"/>
    </body>
    <body mocap="true" name="mocap_target" pos="0.53 0.0 0.02" quat="{_PITCH_90_QUAT_STR}">
      <geom type="box" size="0.02 0.02 0.06" rgba="0.85 0.25 0.20 0.25"
            contype="0" conaffinity="0"/>
      <geom type="box" pos="0 0 0.056" size="0.0205 0.0205 0.0045"
            rgba="0.98 0.85 0.15 0.35" contype="0" conaffinity="0"/>
    </body>
  </worldbody>

  <keyframe>
    <key name="home"
      qpos="{_PANDA_HOME_QPOS} 0.45 0.0 0.06 1 0 0 0"
      ctrl="{_PANDA_HOME_CTRL}"/>
  </keyframe>
</mujoco>
"""


@dataclass(frozen=True)
class KnockDownBlockConfig:
    """Task geometry and randomization parameters (reward stays strictly frozen)."""

    episode_length: int = 500
    spawn_x_range: Tuple[float, float] = (0.42, 0.50)
    spawn_y_range: Tuple[float, float] = (-0.08, 0.08)
    standing_z: float = 0.06
    flat_z: float = 0.02
    tip_forward_offset: float = 0.08  # Natural hinge-tip center shift: 0.02 + 0.06
    action_scale: float = 0.04
    impl: str = "auto"
    naconmax: int = 24 * 1024
    naccdmax: int = 24 * 1024
    njmax: int = 128


class KnockDownBlock(_SingleFreeObjectReorientEnv):
    """Task #9 (★, M=1): Tip a tall standing rectangular block onto a flat target pose."""

    task_name = "KnockDownBlock"
    est_difficulty = 1

    def __init__(
        self,
        task_config: Optional[KnockDownBlockConfig] = None,
        impl: str = "auto",
        naconmax: Optional[int] = None,
        naccdmax: Optional[int] = None,
    ):
        cfg = task_config or KnockDownBlockConfig()
        effective_impl = (
            cfg.impl if (impl == "auto" and cfg.impl != "auto") else impl
        )
        self.task_config = cfg
        super().__init__(
            xml_string=_KNOCK_DOWN_BLOCK_XML,
            keyframe_name="home",
            xml_path="<custom:knock_down_block>",
            episode_length=cfg.episode_length,
            action_scale=cfg.action_scale,
            impl=effective_impl,
            naconmax=(cfg.naconmax if naconmax is None else int(naconmax)),
            naccdmax=(cfg.naccdmax if naccdmax is None else int(naccdmax)),
            njmax=cfg.njmax,
        )
        self._init_single_free_body("block")

    def _sample_task_reset(
        self, rng: jax.Array, base_data: mjx.Data
    ) -> Tuple[mjx.Data, jax.Array]:
        cfg = self.task_config
        rng_sx, rng_sy = jax.random.split(rng, 2)

        sx = jax.random.uniform(
            rng_sx, (), minval=cfg.spawn_x_range[0], maxval=cfg.spawn_x_range[1]
        )
        sy = jax.random.uniform(
            rng_sy, (), minval=cfg.spawn_y_range[0], maxval=cfg.spawn_y_range[1]
        )

        obj_pos = jnp.array([sx, sy, cfg.standing_z], dtype=jnp.float32)
        obj_quat = jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32)

        # Target: pitched +90 deg about Y so local +Z lies flat along +X.
        goal_pos = jnp.array(
            [sx + cfg.tip_forward_offset, sy, cfg.flat_z], dtype=jnp.float32
        )
        goal_quat = euler_xyz_to_quat(0.0, float(np.pi / 2.0), 0.0)
        goal_mat = quat_to_mat(goal_quat, xp=jnp)

        data = self._write_free_body_and_mocap(
            base_data, obj_pos, obj_quat, goal_pos, goal_quat
        )
        goal_keypoints = self._pack_single_entity_keypoints(goal_pos, goal_mat)
        return data, goal_keypoints


# =============================================================================
# Task #10: TipBlockUpright (★★)
# =============================================================================

_TIP_BLOCK_UPRIGHT_XML = f"""<mujoco model="panda tip block upright">
  <include file="mjx_scene.xml"/>

  <worldbody>
    <body name="block" pos="0.46 0.0 0.02" quat="{_PITCH_90_QUAT_STR}">
      <freejoint name="block_joint"/>
      <geom name="block" type="box" size="0.02 0.02 0.055" mass="0.11"
            condim="3" friction="0.8 0.02 0.002" rgba="0.18 0.72 0.45 1"
            contype="3" conaffinity="3" solref="0.01 1"/>
      <geom name="block_top_cap" type="box" density="0" pos="0 0 0.051" size="0.0205 0.0205 0.0045"
            rgba="0.98 0.85 0.15 1" contype="0" conaffinity="0"/>
    </body>
    <body mocap="true" name="mocap_target" pos="0.46 0.0 0.055">
      <geom type="box" size="0.02 0.02 0.055" rgba="0.18 0.72 0.45 0.25"
            contype="0" conaffinity="0"/>
      <geom type="box" pos="0 0 0.051" size="0.0205 0.0205 0.0045"
            rgba="0.98 0.85 0.15 0.35" contype="0" conaffinity="0"/>
    </body>
  </worldbody>

  <keyframe>
    <key name="home"
      qpos="{_PANDA_HOME_QPOS} 0.46 0.0 0.02 {_PITCH_90_QUAT_STR}"
      ctrl="{_PANDA_HOME_CTRL}"/>
  </keyframe>
</mujoco>
"""


@dataclass(frozen=True)
class TipBlockUprightConfig:
    """Task geometry and randomization parameters (reward stays strictly frozen)."""

    episode_length: int = 500
    spawn_x_range: Tuple[float, float] = (0.42, 0.50)
    spawn_y_range: Tuple[float, float] = (-0.08, 0.08)
    goal_xy_jitter: float = 0.02
    # Lying with its capped (+z local) end toward +x, the block stands cap-up by lifting
    # the capped end and pivoting about the bottom edge of its -x end, which lands the
    # upright block's center 0.055 - 0.02 = 0.035 m behind the lying center.
    pivot_back_offset: float = 0.035
    flat_z: float = 0.02
    upright_z: float = 0.055
    action_scale: float = 0.04
    impl: str = "auto"
    naconmax: int = 24 * 1024
    naccdmax: int = 24 * 1024
    njmax: int = 128


class TipBlockUpright(_SingleFreeObjectReorientEnv):
    """Task #10 (★★, M=1): Stand a lying rectangular block vertically upright."""

    task_name = "TipBlockUpright"
    est_difficulty = 2

    def __init__(
        self,
        task_config: Optional[TipBlockUprightConfig] = None,
        impl: str = "auto",
        naconmax: Optional[int] = None,
        naccdmax: Optional[int] = None,
    ):
        cfg = task_config or TipBlockUprightConfig()
        effective_impl = (
            cfg.impl if (impl == "auto" and cfg.impl != "auto") else impl
        )
        self.task_config = cfg
        super().__init__(
            xml_string=_TIP_BLOCK_UPRIGHT_XML,
            keyframe_name="home",
            xml_path="<custom:tip_block_upright>",
            episode_length=cfg.episode_length,
            action_scale=cfg.action_scale,
            impl=effective_impl,
            naconmax=(cfg.naconmax if naconmax is None else int(naconmax)),
            naccdmax=(cfg.naccdmax if naccdmax is None else int(naccdmax)),
            njmax=cfg.njmax,
        )
        self._init_single_free_body("block")

    def _sample_task_reset(
        self, rng: jax.Array, base_data: mjx.Data
    ) -> Tuple[mjx.Data, jax.Array]:
        cfg = self.task_config
        rng_sx, rng_sy, rng_dx, rng_dy = jax.random.split(rng, 4)

        sx = jax.random.uniform(
            rng_sx, (), minval=cfg.spawn_x_range[0], maxval=cfg.spawn_x_range[1]
        )
        sy = jax.random.uniform(
            rng_sy, (), minval=cfg.spawn_y_range[0], maxval=cfg.spawn_y_range[1]
        )
        dx = jax.random.uniform(
            rng_dx, (), minval=-cfg.goal_xy_jitter, maxval=cfg.goal_xy_jitter
        )
        dy = jax.random.uniform(
            rng_dy, (), minval=-cfg.goal_xy_jitter, maxval=cfg.goal_xy_jitter
        )

        # Spawn flat on table (pitched +90 deg about Y).
        obj_pos = jnp.array([sx, sy, cfg.flat_z], dtype=jnp.float32)
        obj_quat = euler_xyz_to_quat(0.0, float(np.pi / 2.0), 0.0)

        # Target: standing vertically upright (identity quat, z = 0.055) at the natural
        # end-pivot footprint (plus a small random jitter).
        goal_pos = jnp.array(
            [sx - cfg.pivot_back_offset + dx, sy + dy, cfg.upright_z],
            dtype=jnp.float32,
        )
        goal_quat = jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
        goal_mat = jnp.eye(3, dtype=jnp.float32)

        data = self._write_free_body_and_mocap(
            base_data, obj_pos, obj_quat, goal_pos, goal_quat
        )
        goal_keypoints = self._pack_single_entity_keypoints(goal_pos, goal_mat)
        return data, goal_keypoints


# =============================================================================
# Task #11: RotateHeavyBlockInPlace (★★★)
# =============================================================================

_HEAVY_BLOCK_NOSE_OFFSET_X = 0.05

# Heavy 1.5 kg block with a 12 cm x 8.5 cm footprint: both horizontal widths exceed the
# Panda's 8.0 cm maximum finger-pad gap, so it cannot be pinched/lifted from above and
# must be pivoted in place with side pushes. It is only 3 cm tall (the Panda hand
# capsule sits ~4 cm above the fingertips and would otherwise foul a 5 cm block) and
# stands on a central 3.6 cm-diameter foot (plate bottom 4 mm above the table). A plate
# resting on four corner contacts has a huge friction radius of gyration, so a single
# side push swings it about its far end and drags the centre ~9 cm per radian; with a
# central foot a single fingertip push on one end pivots it almost purely about its
# centre ("in place"), so a 90-135 deg turn is one ~20-40 step sweep.
_HEAVY_BLOCK_NOSE_OFFSET_X = 0.05
_HEAVY_HALF_Z = 0.015
_HEAVY_FOOT_H = 0.004
_HEAVY_CENTER_Z = _HEAVY_HALF_Z + _HEAVY_FOOT_H

_ROTATE_HEAVY_BLOCK_XML = f"""<mujoco model="panda rotate heavy block in place">
  <include file="mjx_scene.xml"/>

  <worldbody>
    <body name="heavy_block" pos="0.46 0.0 {_HEAVY_CENTER_Z}">
      <freejoint name="heavy_block_joint"/>
      <geom name="heavy_block" type="box" size="0.06 0.0425 {_HEAVY_HALF_Z}" mass="1.5"
            condim="3" friction="1.0 0.02 0.002" rgba="0.32 0.36 0.44 1"
            contype="3" conaffinity="3" solref="0.01 1"/>
      <geom name="heavy_block_foot" type="cylinder" size="0.018 {_HEAVY_FOOT_H / 2}"
            pos="0 0 {-(_HEAVY_HALF_Z + _HEAVY_FOOT_H / 2)}" mass="0.001"
            condim="3" friction="1.0 0.02 0.002" rgba="0.2 0.2 0.25 1"
            contype="3" conaffinity="3" solref="0.01 1"/>
      <geom name="heavy_block_nose_mark" type="box" pos="0.048 0 {_HEAVY_HALF_Z + 0.0002}"
            size="0.010 0.030 0.0006" density="0" rgba="0.98 0.65 0.12 1"
            contype="0" conaffinity="0"/>
      <!-- Nose tracking site provides full Method A sensitivity to in-place yaw rotation -->
      <site name="heavy_block_nose" pos="{_HEAVY_BLOCK_NOSE_OFFSET_X} 0 0"
            size="0.008" rgba="0.98 0.65 0.12 0.5"/>
    </body>
    <body mocap="true" name="mocap_target" pos="0.46 0.0 {_HEAVY_CENTER_Z}">
      <geom type="box" size="0.06 0.0425 {_HEAVY_HALF_Z}" rgba="0.32 0.36 0.44 0.22"
            contype="0" conaffinity="0"/>
      <geom type="box" pos="0.048 0 {_HEAVY_HALF_Z + 0.0002}" size="0.010 0.030 0.0006"
            rgba="0.98 0.65 0.12 0.40" contype="0" conaffinity="0"/>
    </body>
  </worldbody>

  <keyframe>
    <key name="home"
      qpos="{_PANDA_HOME_QPOS} 0.46 0.0 {_HEAVY_CENTER_Z} 1 0 0 0"
      ctrl="{_PANDA_HOME_CTRL}"/>
  </keyframe>
</mujoco>
"""


@dataclass(frozen=True)
class RotateHeavyBlockInPlaceConfig:
    """Task geometry and randomization parameters (reward stays strictly frozen)."""

    episode_length: int = 500
    spawn_x_range: Tuple[float, float] = (0.42, 0.50)
    spawn_y_range: Tuple[float, float] = (-0.06, 0.06)
    spawn_yaw_limit: float = float(np.pi / 4.0)
    # 105°-150° pivot inside [90°, 150°] ensures pure translation without rotation
    # cannot cross Method A's 3 cm keypoint threshold.
    yaw_delta_range: Tuple[float, float] = (
        float(np.deg2rad(105.0)),
        float(np.deg2rad(150.0)),
    )
    block_half_height: float = _HEAVY_CENTER_Z  # body-centre height (foot + half plate)
    action_scale: float = 0.04
    impl: str = "auto"
    naconmax: int = 24 * 1024
    naccdmax: int = 24 * 1024
    njmax: int = 128


class RotateHeavyBlockInPlace(_SingleFreeObjectReorientEnv):
    """Task #11 (★★★, M=1): Pivot a heavy 1.5 kg, non-graspable block 105°–150° in place.

    Entity keypoints are anchored at the block's body-attached nose site
    (``pos=(0.05, 0, 0)``) so pure in-place yaw rotation produces clear,
    un-cheatable keypoint displacement (> 7 cm at reset) under the frozen
    Method A reward while the block's center stays strictly in place.
    """

    task_name = "RotateHeavyBlockInPlace"
    est_difficulty = 3

    def __init__(
        self,
        task_config: Optional[RotateHeavyBlockInPlaceConfig] = None,
        impl: str = "auto",
        naconmax: Optional[int] = None,
        naccdmax: Optional[int] = None,
    ):
        cfg = task_config or RotateHeavyBlockInPlaceConfig()
        effective_impl = (
            cfg.impl if (impl == "auto" and cfg.impl != "auto") else impl
        )
        self.task_config = cfg
        super().__init__(
            xml_string=_ROTATE_HEAVY_BLOCK_XML,
            keyframe_name="home",
            xml_path="<custom:rotate_heavy_block_in_place>",
            episode_length=cfg.episode_length,
            action_scale=cfg.action_scale,
            impl=effective_impl,
            naconmax=(cfg.naconmax if naconmax is None else int(naconmax)),
            naccdmax=(cfg.naccdmax if naccdmax is None else int(naccdmax)),
            njmax=cfg.njmax,
        )
        self._init_single_free_body("heavy_block")
        self._nose_site_id = int(self._mj_model.site("heavy_block_nose").id)
        self._nose_local_offset = jnp.array(
            [_HEAVY_BLOCK_NOSE_OFFSET_X, 0.0, 0.0], dtype=jnp.float32
        )

    def _sample_task_reset(
        self, rng: jax.Array, base_data: mjx.Data
    ) -> Tuple[mjx.Data, jax.Array]:
        cfg = self.task_config
        rng_sx, rng_sy, rng_syaw, rng_delta, rng_sign = jax.random.split(rng, 5)

        sx = jax.random.uniform(
            rng_sx, (), minval=cfg.spawn_x_range[0], maxval=cfg.spawn_x_range[1]
        )
        sy = jax.random.uniform(
            rng_sy, (), minval=cfg.spawn_y_range[0], maxval=cfg.spawn_y_range[1]
        )
        syaw = jax.random.uniform(
            rng_syaw,
            (),
            minval=-cfg.spawn_yaw_limit,
            maxval=cfg.spawn_yaw_limit,
        )
        delta_mag = jax.random.uniform(
            rng_delta,
            (),
            minval=cfg.yaw_delta_range[0],
            maxval=cfg.yaw_delta_range[1],
        )
        sign = jnp.where(jax.random.uniform(rng_sign, ()) < 0.5, -1.0, 1.0)
        gyaw = syaw + sign * delta_mag

        center_pos = jnp.array(
            [sx, sy, cfg.block_half_height], dtype=jnp.float32
        )
        obj_quat = yaw_to_quat(syaw)
        goal_quat = yaw_to_quat(gyaw)
        goal_mat = quat_to_mat(goal_quat, xp=jnp)
        goal_nose_pos = center_pos + goal_mat @ self._nose_local_offset

        data = self._write_free_body_and_mocap(
            base_data, center_pos, obj_quat, center_pos, goal_quat
        )
        goal_keypoints = self._pack_single_entity_keypoints(
            goal_nose_pos, goal_mat
        )
        return data, goal_keypoints

    def _extract_entities(self, data: mjx.Data) -> Tuple[jax.Array, jax.Array]:
        nose_pos = data.site_xpos[self._nose_site_id]
        obj_mat = data.xmat[self._obj_body_id]
        return (
            self._pack_single_entity_pos(nose_pos),
            self._pack_single_entity_keypoints(nose_pos, obj_mat),
        )


# =============================================================================
# Task #12: FlipSlab180 (★★★★)
# =============================================================================

# Slab: 10 cm (x) x 6 cm (y) x 2.4 cm (z). The 6 cm width fits between the Panda finger
# pads (max gap 8 cm), so the slab can be pinched across y from above; it is flipped
# end-over-end about its y axis (180 deg pitch), e.g. by raising the -x end until the
# slab stands on its +x edge and tipping it over. That natural tumble moves the center
# +x by length + thickness = 0.124 m, which is where the goal is placed.
_FLIP_SLAB_XML = f"""<mujoco model="panda flip slab 180">
  <include file="mjx_scene.xml"/>

  <worldbody>
    <body name="slab" pos="0.44 0.0 0.012">
      <freejoint name="slab_joint"/>
      <geom name="slab" type="box" size="0.05 0.03 0.012" mass="0.15"
            condim="3" friction="0.7 0.02 0.002" rgba="0.22 0.45 0.85 1"
            contype="3" conaffinity="3" solref="0.01 1"/>
      <!-- High-contrast top face marker + asymmetric +x stripe so the flip state is unmistakable -->
      <geom name="slab_top_face" type="box" pos="0 0 0.0122" size="0.048 0.028 0.0005"
            density="0" rgba="0.98 0.82 0.15 1" contype="0" conaffinity="0"/>
      <geom name="slab_top_stripe" type="box" pos="0.036 0 0.0128" size="0.008 0.026 0.0005"
            density="0" rgba="0.85 0.15 0.15 1" contype="0" conaffinity="0"/>
    </body>
    <body mocap="true" name="mocap_target" pos="0.564 0.0 0.012" quat="0 0 1 0">
      <geom type="box" size="0.05 0.03 0.012" rgba="0.22 0.45 0.85 0.25"
            contype="0" conaffinity="0"/>
      <geom type="box" pos="0 0 0.0122" size="0.048 0.028 0.0005"
            rgba="0.98 0.82 0.15 0.35" contype="0" conaffinity="0"/>
      <geom type="box" pos="0.036 0 0.0128" size="0.008 0.026 0.0005"
            rgba="0.85 0.15 0.15 0.35" contype="0" conaffinity="0"/>
    </body>
  </worldbody>

  <keyframe>
    <key name="home"
      qpos="{_PANDA_HOME_QPOS} 0.44 0.0 0.012 1 0 0 0"
      ctrl="{_PANDA_HOME_CTRL}"/>
  </keyframe>
</mujoco>
"""


@dataclass(frozen=True)
class FlipSlab180Config:
    """Task geometry and randomization parameters (reward stays strictly frozen)."""

    episode_length: int = 500
    spawn_x_range: Tuple[float, float] = (0.40, 0.48)
    spawn_y_range: Tuple[float, float] = (-0.10, 0.10)
    goal_xy_jitter: float = 0.015
    flip_x_shift: float = 0.124  # Natural end-over-end tumble shift: 2 * 0.05 + 2 * 0.012
    slab_half_height: float = 0.012
    action_scale: float = 0.04
    impl: str = "auto"
    naconmax: int = 24 * 1024
    naccdmax: int = 24 * 1024
    njmax: int = 128


class FlipSlab180(_SingleFreeObjectReorientEnv):
    """Task #12 (★★★★, M=1): Flip a wide flat rectangular slab 180° upside down.

    The target is the 180° pitch (about the slab's y axis); the box-symmetric 180° roll
    pose differs by a 180° yaw and is not accepted (the red top stripe disambiguates it).
    """

    task_name = "FlipSlab180"
    est_difficulty = 4

    def __init__(
        self,
        task_config: Optional[FlipSlab180Config] = None,
        impl: str = "auto",
        naconmax: Optional[int] = None,
        naccdmax: Optional[int] = None,
    ):
        cfg = task_config or FlipSlab180Config()
        effective_impl = (
            cfg.impl if (impl == "auto" and cfg.impl != "auto") else impl
        )
        self.task_config = cfg
        super().__init__(
            xml_string=_FLIP_SLAB_XML,
            keyframe_name="home",
            xml_path="<custom:flip_slab_180>",
            episode_length=cfg.episode_length,
            action_scale=cfg.action_scale,
            impl=effective_impl,
            naconmax=(cfg.naconmax if naconmax is None else int(naconmax)),
            naccdmax=(cfg.naccdmax if naccdmax is None else int(naccdmax)),
            njmax=cfg.njmax,
        )
        self._init_single_free_body("slab")

    def _sample_task_reset(
        self, rng: jax.Array, base_data: mjx.Data
    ) -> Tuple[mjx.Data, jax.Array]:
        cfg = self.task_config
        rng_sx, rng_sy, rng_dx, rng_dy = jax.random.split(rng, 4)

        sx = jax.random.uniform(
            rng_sx, (), minval=cfg.spawn_x_range[0], maxval=cfg.spawn_x_range[1]
        )
        sy = jax.random.uniform(
            rng_sy, (), minval=cfg.spawn_y_range[0], maxval=cfg.spawn_y_range[1]
        )
        dx = jax.random.uniform(
            rng_dx, (), minval=-cfg.goal_xy_jitter, maxval=cfg.goal_xy_jitter
        )
        dy = jax.random.uniform(
            rng_dy, (), minval=-cfg.goal_xy_jitter, maxval=cfg.goal_xy_jitter
        )

        obj_pos = jnp.array([sx, sy, cfg.slab_half_height], dtype=jnp.float32)
        obj_quat = jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32)

        # Upside down via a 180 deg pitch about y, landed one end-over-end tumble
        # further along +x (away from the robot base).
        goal_pos = jnp.array(
            [sx + cfg.flip_x_shift + dx, sy + dy, cfg.slab_half_height],
            dtype=jnp.float32,
        )
        goal_quat = jnp.array([0.0, 0.0, 1.0, 0.0], dtype=jnp.float32)
        goal_mat = quat_to_mat(goal_quat, xp=jnp)

        data = self._write_free_body_and_mocap(
            base_data, obj_pos, obj_quat, goal_pos, goal_quat
        )
        goal_keypoints = self._pack_single_entity_keypoints(goal_pos, goal_mat)
        return data, goal_keypoints


# =============================================================================
# Task #13: ReorientLBlockOnTable (★★★★)
# =============================================================================

# Asymmetric L-block (2 welded box geoms in one freejoint body):
#   - arm1: pos="0 0 0" size="0.045 0.018 0.018" (x in [-0.045, 0.045], y in [-0.018, 0.018])
#   - arm2: pos="0.027 0.030 0" size="0.018 0.030 0.018" (x in [0.009, 0.045], y in [0.0, 0.060])
# Resting flat at z = 0.018.
# Target orientation: pitched +90 deg about Y + randomized world yaw.
#   Under R_y(+pi/2), both arms end flush at x_local = +0.045 -> z_rel = -0.045,
#   forming a wide 7.8 cm x 3.6 cm flat support footprint resting stably on the
#   table at body_z = 0.045 with CoM well inside the support polygon.
_REORIENT_LBLOCK_XML = f"""<mujoco model="panda reorient l-block on table">
  <include file="mjx_scene.xml"/>

  <worldbody>
    <body name="l_block" pos="0.45 -0.02 0.018">
      <freejoint name="l_block_joint"/>
      <geom name="l_arm1" type="box" pos="0 0 0" size="0.045 0.018 0.018"
            mass="0.09" condim="3" friction="0.75 0.02 0.002"
            rgba="0.62 0.25 0.85 1" contype="3" conaffinity="3" solref="0.01 1"/>
      <geom name="l_arm2" type="box" pos="0.027 0.030 0" size="0.018 0.030 0.018"
            mass="0.06" condim="3" friction="0.75 0.02 0.002"
            rgba="0.80 0.35 0.95 1" contype="3" conaffinity="3" solref="0.01 1"/>
    </body>
    <body mocap="true" name="mocap_target" pos="0.50 0.02 0.045" quat="{_PITCH_90_QUAT_STR}">
      <geom type="box" pos="0 0 0" size="0.045 0.018 0.018"
            rgba="0.62 0.25 0.85 0.25" contype="0" conaffinity="0"/>
      <geom type="box" pos="0.027 0.030 0" size="0.018 0.030 0.018"
            rgba="0.80 0.35 0.95 0.25" contype="0" conaffinity="0"/>
    </body>
  </worldbody>

  <keyframe>
    <key name="home"
      qpos="{_PANDA_HOME_QPOS} 0.45 -0.02 0.018 1 0 0 0"
      ctrl="{_PANDA_HOME_CTRL}"/>
  </keyframe>
</mujoco>
"""


@dataclass(frozen=True)
class ReorientLBlockOnTableConfig:
    """Task geometry and randomization parameters (reward stays strictly frozen)."""

    episode_length: int = 500
    spawn_x_range: Tuple[float, float] = (0.40, 0.50)
    spawn_y_range: Tuple[float, float] = (-0.08, 0.06)
    spawn_yaw_limit: float = float(np.pi / 4.0)
    goal_x_range: Tuple[float, float] = (0.42, 0.54)
    goal_y_range: Tuple[float, float] = (-0.08, 0.08)
    goal_yaw_limit: float = float(np.pi / 3.0)
    flat_z: float = 0.018
    tipped_z: float = 0.045
    action_scale: float = 0.04
    impl: str = "auto"
    naconmax: int = 24 * 1024
    naccdmax: int = 24 * 1024
    njmax: int = 128


class ReorientLBlockOnTable(_SingleFreeObjectReorientEnv):
    """Task #13 (★★★★, M=1): Tip and rotate an asymmetric L-block onto a target face."""

    task_name = "ReorientLBlockOnTable"
    est_difficulty = 4

    def __init__(
        self,
        task_config: Optional[ReorientLBlockOnTableConfig] = None,
        impl: str = "auto",
        naconmax: Optional[int] = None,
        naccdmax: Optional[int] = None,
    ):
        cfg = task_config or ReorientLBlockOnTableConfig()
        effective_impl = (
            cfg.impl if (impl == "auto" and cfg.impl != "auto") else impl
        )
        self.task_config = cfg
        super().__init__(
            xml_string=_REORIENT_LBLOCK_XML,
            keyframe_name="home",
            xml_path="<custom:reorient_l_block_on_table>",
            episode_length=cfg.episode_length,
            action_scale=cfg.action_scale,
            impl=effective_impl,
            naconmax=(cfg.naconmax if naconmax is None else int(naconmax)),
            naccdmax=(cfg.naccdmax if naccdmax is None else int(naccdmax)),
            njmax=cfg.njmax,
        )
        self._init_single_free_body("l_block")

    def _sample_task_reset(
        self, rng: jax.Array, base_data: mjx.Data
    ) -> Tuple[mjx.Data, jax.Array]:
        cfg = self.task_config
        rng_sx, rng_sy, rng_syaw, rng_gx, rng_gy, rng_gyaw = jax.random.split(
            rng, 6
        )

        sx = jax.random.uniform(
            rng_sx, (), minval=cfg.spawn_x_range[0], maxval=cfg.spawn_x_range[1]
        )
        sy = jax.random.uniform(
            rng_sy, (), minval=cfg.spawn_y_range[0], maxval=cfg.spawn_y_range[1]
        )
        syaw = jax.random.uniform(
            rng_syaw,
            (),
            minval=-cfg.spawn_yaw_limit,
            maxval=cfg.spawn_yaw_limit,
        )

        gx = jax.random.uniform(
            rng_gx, (), minval=cfg.goal_x_range[0], maxval=cfg.goal_x_range[1]
        )
        gy = jax.random.uniform(
            rng_gy, (), minval=cfg.goal_y_range[0], maxval=cfg.goal_y_range[1]
        )
        gyaw = jax.random.uniform(
            rng_gyaw,
            (),
            minval=-cfg.goal_yaw_limit,
            maxval=cfg.goal_yaw_limit,
        )

        # Ensure at least 4 cm xy offset on top of the 90 deg tip + z lift so
        # init_kp is always comfortably > 0.04 m.
        spawn_xy = jnp.array([sx, sy], dtype=jnp.float32)
        goal_xy_raw = jnp.array([gx, gy], dtype=jnp.float32)
        delta = goal_xy_raw - spawn_xy
        dist = jnp.sqrt(jnp.sum(delta * delta) + 1e-12)
        fallback_xy = jnp.array(
            [jnp.where(sx < 0.46, sx + 0.05, sx - 0.05), sy], dtype=jnp.float32
        )
        goal_xy = jnp.where(dist < 0.04, fallback_xy, goal_xy_raw)

        obj_pos = jnp.array([sx, sy, cfg.flat_z], dtype=jnp.float32)
        obj_quat = yaw_to_quat(syaw)

        # Tipped +90 deg pitch about local Y, then world yaw about Z:
        # rests stably on the combined x_local=+0.045 face of arm1+arm2 at z=0.045.
        goal_pos = jnp.array(
            [goal_xy[0], goal_xy[1], cfg.tipped_z], dtype=jnp.float32
        )
        goal_quat = euler_xyz_to_quat(0.0, float(np.pi / 2.0), gyaw)
        goal_mat = quat_to_mat(goal_quat, xp=jnp)

        data = self._write_free_body_and_mocap(
            base_data, obj_pos, obj_quat, goal_pos, goal_quat
        )
        goal_keypoints = self._pack_single_entity_keypoints(goal_pos, goal_mat)
        return data, goal_keypoints


# =============================================================================
# Family Registry & Metadata Exports
# =============================================================================

FAMILY_TASKS: Dict[str, type] = {
    "KnockDownBlock": KnockDownBlock,
    "TipBlockUpright": TipBlockUpright,
    "RotateHeavyBlockInPlace": RotateHeavyBlockInPlace,
    "FlipSlab180": FlipSlab180,
    "ReorientLBlockOnTable": ReorientLBlockOnTable,
}

FAMILY_METADATA: Dict[str, Dict[str, Any]] = {
    "KnockDownBlock": {
        "task_id": 9,
        "task_name": "KnockDownBlock",
        "skill_family": "toppling_reorientation",
        "num_entities": 1,
        "est_difficulty": 1,
        "stars": "★",
        "description": "Tip a tall standing rectangular block down onto a target flat pose on the table.",
    },
    "TipBlockUpright": {
        "task_id": 10,
        "task_name": "TipBlockUpright",
        "skill_family": "toppling_reorientation",
        "num_entities": 1,
        "est_difficulty": 2,
        "stars": "★★",
        "description": "Stand a lying rectangular block vertically onto its narrow end at the target pose.",
    },
    "RotateHeavyBlockInPlace": {
        "task_id": 11,
        "task_name": "RotateHeavyBlockInPlace",
        "skill_family": "toppling_reorientation",
        "num_entities": 1,
        "est_difficulty": 3,
        "stars": "★★★",
        "description": "Pivot a heavy (non-liftable) block 90°–180° in place using side pushes.",
    },
    "FlipSlab180": {
        "task_id": 12,
        "task_name": "FlipSlab180",
        "skill_family": "toppling_reorientation",
        "num_entities": 1,
        "est_difficulty": 4,
        "stars": "★★★★",
        "description": "Flip a wide, flat rectangular slab completely upside down (180° roll/pitch) onto the target pose.",
    },
    "ReorientLBlockOnTable": {
        "task_id": 13,
        "task_name": "ReorientLBlockOnTable",
        "skill_family": "toppling_reorientation",
        "num_entities": 1,
        "est_difficulty": 4,
        "stars": "★★★★",
        "description": "Tip and rotate an asymmetric L-shaped block (2 welded boxes) onto a specified target face and yaw.",
    },
}

__all__ = [
    "FAMILY_METADATA",
    "FAMILY_TASKS",
    "FlipSlab180",
    "FlipSlab180Config",
    "KnockDownBlock",
    "KnockDownBlockConfig",
    "ReorientLBlockOnTable",
    "ReorientLBlockOnTableConfig",
    "RotateHeavyBlockInPlace",
    "RotateHeavyBlockInPlaceConfig",
    "TipBlockUpright",
    "TipBlockUprightConfig",
]
