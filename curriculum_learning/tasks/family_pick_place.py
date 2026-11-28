"""Family 3: Prehensile Pick, Lift & 3D / 6-DoF Placement (Tasks #14-#15, #17-#22).

Note: Task #16 (`PickPlaceCube6DoF`) lives in `pick_place_cube_6dof.py`.
All tasks in this module belong to `skill_family = "prehensile_pick_place"`,
have `num_entities = 1`, inherit `MethodACustomPandaEnv`, and use the strictly
frozen Method A keypoint reward and unified 155-D observation space.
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


# ---------------------------------------------------------------------------
# MuJoCo XML scene definitions (MJX-native primitives only)
# ---------------------------------------------------------------------------

_LIFT_CUBE_STRAIGHT_XML = """\
<mujoco model="panda lift cube straight">
  <include file="mjx_scene.xml"/>

  <worldbody>
    <body name="box" pos="0.47 0.0 0.03">
      <freejoint name="box_joint"/>
      <geom type="box" name="box" size="0.02 0.02 0.03" condim="3"
            friction="1.0 0.03 0.003" rgba="0.10 0.85 0.20 1"
            contype="3" conaffinity="3" solref="0.01 1"/>
    </body>
    <body mocap="true" name="mocap_target" pos="0.47 0.0 0.23">
      <geom type="box" size="0.02 0.02 0.03" rgba="0.10 0.85 0.20 0.25"
            contype="0" conaffinity="0"/>
    </body>
  </worldbody>

  <keyframe>
    <key name="home"
      qpos="0 0.3 0 -1.57079 0 2.0 -0.7853 0.04 0.04 0.47 0.0 0.03 1 0 0 0"
      ctrl="0 0.3 0 -1.57079 0 2.0 -0.7853 0.04"/>
  </keyframe>
</mujoco>
"""

_PICK_PLACE_CUBE_XML = """\
<mujoco model="panda pick place cube">
  <include file="mjx_scene.xml"/>

  <worldbody>
    <body name="box" pos="0.47 0.0 0.03">
      <freejoint name="box_joint"/>
      <geom type="box" name="box" size="0.02 0.02 0.03" condim="3"
            friction="1.0 0.03 0.003" rgba="0.15 0.65 0.90 1"
            contype="3" conaffinity="3" solref="0.01 1"/>
    </body>
    <body mocap="true" name="mocap_target" pos="0.47 0.0 0.22">
      <geom type="box" size="0.02 0.02 0.03" rgba="0.15 0.65 0.90 0.25"
            contype="0" conaffinity="0"/>
    </body>
  </worldbody>

  <keyframe>
    <key name="home"
      qpos="0 0.3 0 -1.57079 0 2.0 -0.7853 0.04 0.04 0.47 0.0 0.03 1 0 0 0"
      ctrl="0 0.3 0 -1.57079 0 2.0 -0.7853 0.04"/>
  </keyframe>
</mujoco>
"""

_PICK_PLACE_CYLINDER_XML = """\
<mujoco model="panda pick place cylinder">
  <include file="mjx_scene.xml"/>

  <worldbody>
    <!-- Smooth upright cylinder (radius 0.022 m, height 0.070 m) as a true cylinder collision
         geom. The 4.4 cm diameter fits the 8 cm Panda gripper opening. -->
    <body name="cylinder_obj" pos="0.48 0.0 0.035">
      <freejoint name="cylinder_joint"/>
      <geom type="cylinder" name="cylinder_geom" size="0.022 0.035" mass="0.10"
            condim="3" friction="0.8 0.02 0.002" rgba="0.95 0.50 0.12 1"
            contype="3" conaffinity="3" solref="0.01 1"/>
    </body>
    <body mocap="true" name="mocap_target" pos="0.48 0.0 0.22">
      <geom type="cylinder" size="0.022 0.035" rgba="0.95 0.50 0.12 0.25"
            contype="0" conaffinity="0"/>
    </body>
  </worldbody>

  <keyframe>
    <key name="home"
      qpos="0 0.3 0 -1.57079 0 2.0 -0.7853 0.04 0.04 0.48 0.0 0.035 1 0 0 0"
      ctrl="0 0.3 0 -1.57079 0 2.0 -0.7853 0.04"/>
  </keyframe>
</mujoco>
"""

_PICK_PLACE_THIN_STICK_XML = """\
<mujoco model="panda pick place thin stick">
  <include file="mjx_scene.xml"/>

  <worldbody>
    <body name="thin_stick" pos="0.48 0.0 0.009">
      <freejoint name="thin_stick_joint"/>
      <geom type="box" name="thin_stick_geom" size="0.06 0.009 0.009" mass="0.06"
            condim="3" friction="1.0 0.03 0.003" rgba="0.95 0.78 0.12 1"
            contype="3" conaffinity="3" solref="0.01 1"/>
    </body>
    <body mocap="true" name="mocap_target" pos="0.48 0.0 0.20">
      <geom type="box" size="0.06 0.009 0.009" rgba="0.95 0.78 0.12 0.25"
            contype="0" conaffinity="0"/>
    </body>
  </worldbody>

  <keyframe>
    <key name="home"
      qpos="0 0.3 0 -1.57079 0 2.0 -0.7853 0.04 0.04 0.48 0.0 0.009 1 0 0 0"
      ctrl="0 0.3 0 -1.57079 0 2.0 -0.7853 0.04"/>
  </keyframe>
</mujoco>
"""

_PICK_PLACE_SLIPPERY_CUBE_XML = """\
<mujoco model="panda pick place slippery cube">
  <include file="mjx_scene.xml"/>

  <worldbody>
    <!-- priority="1" makes this geom's low friction govern ALL of its contacts (finger
         pads and table). Without it MuJoCo/MJX take the per-pair max friction, so the
         default friction=1 finger pads would silently cancel the "slippery" property. -->
    <body name="slippery_cube" pos="0.48 0.0 0.03">
      <freejoint name="slippery_cube_joint"/>
      <geom type="box" name="slippery_cube_geom" size="0.022 0.022 0.03"
            mass="0.20" condim="3" friction="0.45 0.005 0.001" priority="1"
            rgba="0.45 0.82 0.96 1" contype="3" conaffinity="3" solref="0.01 1"/>
    </body>
    <body mocap="true" name="mocap_target" pos="0.48 0.0 0.20">
      <geom type="box" size="0.022 0.022 0.03" rgba="0.45 0.82 0.96 0.25"
            contype="0" conaffinity="0"/>
    </body>
  </worldbody>

  <keyframe>
    <key name="home"
      qpos="0 0.3 0 -1.57079 0 2.0 -0.7853 0.04 0.04 0.48 0.0 0.03 1 0 0 0"
      ctrl="0 0.3 0 -1.57079 0 2.0 -0.7853 0.04"/>
  </keyframe>
</mujoco>
"""

_PICK_PLACE_LBLOCK_XML = """\
<mujoco model="panda pick place l-block">
  <include file="mjx_scene.xml"/>

  <worldbody>
    <body name="l_block" pos="0.47 0.0 0.02">
      <freejoint name="l_block_joint"/>
      <!-- Lighter main stem and heavier side wing (3x) produce an off-centre CoM at local
           (0.018, 0.018). Pinching the stem far from the CoM lets the block swing out of the
           grasp; a full-width pinch across local y near the CoM (6.4 cm span) holds it. -->
      <geom type="box" name="l_main" pos="0 0 0" size="0.04 0.016 0.02"
            mass="0.03" condim="3" friction="1.0 0.03 0.003"
            rgba="0.62 0.28 0.88 1" contype="3" conaffinity="3" solref="0.01 1"/>
      <geom type="box" name="l_side" pos="0.024 0.024 0" size="0.016 0.024 0.02"
            mass="0.09" condim="3" friction="1.0 0.03 0.003"
            rgba="0.38 0.14 0.62 1" contype="3" conaffinity="3" solref="0.01 1"/>
    </body>
    <body mocap="true" name="mocap_target" pos="0.47 0.0 0.22">
      <geom type="box" pos="0 0 0" size="0.04 0.016 0.02"
            rgba="0.62 0.28 0.88 0.25" contype="0" conaffinity="0"/>
      <geom type="box" pos="0.024 0.024 0" size="0.016 0.024 0.02"
            rgba="0.38 0.14 0.62 0.25" contype="0" conaffinity="0"/>
    </body>
  </worldbody>

  <keyframe>
    <key name="home"
      qpos="0 0.3 0 -1.57079 0 2.0 -0.7853 0.04 0.04 0.47 0.0 0.02 1 0 0 0"
      ctrl="0 0.3 0 -1.57079 0 2.0 -0.7853 0.04"/>
  </keyframe>
</mujoco>
"""

_PICK_OVER_BARRIER_XML = """\
<mujoco model="panda pick over barrier">
  <include file="mjx_scene.xml"/>

  <worldbody>
    <!-- Static 11 cm tall central dividing wall spanning x in [0.30, 0.70] so the cube
         (spawn/goal x in [0.42, 0.54]) cannot simply be pushed around either wall end. -->
    <body name="barrier_wall" pos="0.50 0.0 0.055">
      <geom type="box" name="barrier_geom" size="0.20 0.012 0.055"
            rgba="0.42 0.36 0.32 1" contype="2" conaffinity="3" solref="0.01 1"/>
    </body>

    <body name="box" pos="0.48 -0.125 0.03">
      <freejoint name="box_joint"/>
      <geom type="box" name="box" size="0.02 0.02 0.03" condim="3"
            friction="1.0 0.03 0.003" rgba="0.15 0.80 0.25 1"
            contype="3" conaffinity="3" solref="0.01 1"/>
    </body>
    <body mocap="true" name="mocap_target" pos="0.48 0.125 0.03">
      <geom type="box" size="0.02 0.02 0.03" rgba="0.15 0.80 0.25 0.25"
            contype="0" conaffinity="0"/>
    </body>
  </worldbody>

  <keyframe>
    <key name="home"
      qpos="0 0.20 0 -1.65 0 1.95 -0.7853 0.04 0.04 0.48 -0.125 0.03 1 0 0 0"
      ctrl="0 0.20 0 -1.65 0 1.95 -0.7853 0.04"/>
  </keyframe>
</mujoco>
"""

_PICK_UNDER_OVERHANG_XML = """\
<mujoco model="panda pick under overhang">
  <include file="mjx_scene.xml"/>

  <worldbody>
    <!-- Static tabletop shelf/overhang: open toward -x, 12.5 cm vertical clearance underneath,
         top surface at z = 0.145 so a 6 cm tall cube rests stably on top at z = 0.175. -->
    <body name="overhang_shelf" pos="0.60 0.0 0.0">
      <geom type="box" name="cab_left" pos="0.0 -0.15 0.0625" size="0.10 0.01 0.0625"
            rgba="0.42 0.32 0.23 1" contype="2" conaffinity="3" solref="0.01 1"/>
      <geom type="box" name="cab_right" pos="0.0 0.15 0.0625" size="0.10 0.01 0.0625"
            rgba="0.42 0.32 0.23 1" contype="2" conaffinity="3" solref="0.01 1"/>
      <geom type="box" name="cab_back" pos="0.09 0.0 0.0625" size="0.01 0.14 0.0625"
            rgba="0.38 0.29 0.21 1" contype="2" conaffinity="3" solref="0.01 1"/>
      <geom type="box" name="shelf_top" pos="0.0 0.0 0.135" size="0.10 0.16 0.010"
            rgba="0.50 0.39 0.28 1" contype="2" conaffinity="3" solref="0.01 1"/>
    </body>

    <body name="box" pos="0.58 0.0 0.03">
      <freejoint name="box_joint"/>
      <geom type="box" name="box" size="0.02 0.02 0.03" condim="3"
            friction="1.0 0.03 0.003" rgba="0.90 0.22 0.22 1"
            contype="3" conaffinity="3" solref="0.01 1"/>
    </body>
    <body mocap="true" name="mocap_target" pos="0.58 0.0 0.175">
      <geom type="box" size="0.02 0.02 0.03" rgba="0.90 0.22 0.22 0.25"
            contype="0" conaffinity="0"/>
    </body>
  </worldbody>

  <keyframe>
    <!-- Retracted home pose clear of the overhang shelf front edge at x = 0.50 -->
    <key name="home"
      qpos="0 0.10 0 -1.90 0 2.0 -0.7853 0.04 0.04 0.58 0.0 0.03 1 0 0 0"
      ctrl="0 0.10 0 -1.90 0 2.0 -0.7853 0.04"/>
  </keyframe>
</mujoco>
"""


# ---------------------------------------------------------------------------
# Shared helper base for single free-object pick-and-place tasks
# ---------------------------------------------------------------------------

class _SingleObjectPickPlaceBase(MethodACustomPandaEnv):
    """Shared Method A boilerplate for single free-body pick-and-place tasks."""

    skill_family = "prehensile_pick_place"
    num_entities = 1

    def _init_single_object(
        self,
        *,
        xml_string: str,
        xml_path: str,
        cfg: Any,
        impl: str,
        naconmax: Optional[int],
        naccdmax: Optional[int],
        preferred_body_names: Tuple[str, ...],
    ) -> None:
        effective_impl = (
            cfg.impl if (impl == "auto" and cfg.impl != "auto") else impl
        )
        self.task_config = cfg

        super().__init__(
            xml_string=xml_string,
            keyframe_name="home",
            xml_path=xml_path,
            episode_length=cfg.episode_length,
            action_scale=cfg.action_scale,
            impl=effective_impl,
            naconmax=(cfg.naconmax if naconmax is None else int(naconmax)),
            naccdmax=(cfg.naccdmax if naccdmax is None else int(naccdmax)),
            njmax=cfg.njmax,
        )

        self._obj_body_id, self._obj_qpos_adr, self._obj_dof_adr = (
            find_free_object_body(
                self._mj_model, preferred_names=preferred_body_names
            )
        )
        self._target_mocap_id = find_target_mocap_id(
            self._mj_model, candidates=("mocap_target",)
        )

    def _apply_object_and_goal(
        self,
        base_data: mjx.Data,
        obj_pos: jax.Array,
        obj_quat: jax.Array,
        goal_pos: jax.Array,
        goal_quat: jax.Array,
    ) -> Tuple[mjx.Data, jax.Array]:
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

        data = base_data.replace(**replace_kwargs)
        goal_mat = quat_to_mat(goal_quat, xp=jnp)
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
        obj_pos = data.xpos[self._obj_body_id]
        return jnp.any(jnp.abs(obj_pos) > 1.0) | (obj_pos[2] < 0.0)


# ---------------------------------------------------------------------------
# Task #14: LiftCubeStraight (★, M=1)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LiftCubeStraightConfig:
    """Task #14 geometry and randomization parameters."""

    episode_length: int = 500
    spawn_x_range: Tuple[float, float] = (0.44, 0.50)
    spawn_y_range: Tuple[float, float] = (-0.04, 0.04)
    spawn_z: float = 0.03
    goal_z_range: Tuple[float, float] = (0.18, 0.28)
    action_scale: float = 0.04
    impl: str = "auto"
    naconmax: int = 24 * 1024
    naccdmax: int = 24 * 1024
    njmax: int = 128


class LiftCubeStraight(_SingleObjectPickPlaceBase):
    """Task #14 (★, M=1): Lift a cube straight upward to a hover target."""

    task_name = "LiftCubeStraight"
    est_difficulty = 1

    def __init__(
        self,
        task_config: Optional[LiftCubeStraightConfig] = None,
        impl: str = "auto",
        naconmax: Optional[int] = None,
        naccdmax: Optional[int] = None,
    ):
        self._init_single_object(
            xml_string=_LIFT_CUBE_STRAIGHT_XML,
            xml_path="<custom:lift_cube_straight>",
            cfg=task_config or LiftCubeStraightConfig(),
            impl=impl,
            naconmax=naconmax,
            naccdmax=naccdmax,
            preferred_body_names=("box",),
        )

    def _sample_task_reset(
        self, rng: jax.Array, base_data: mjx.Data
    ) -> Tuple[mjx.Data, jax.Array]:
        cfg = self.task_config
        rng_sx, rng_sy, rng_gz = jax.random.split(rng, 3)

        spawn_x = jax.random.uniform(
            rng_sx, (), minval=cfg.spawn_x_range[0], maxval=cfg.spawn_x_range[1]
        )
        spawn_y = jax.random.uniform(
            rng_sy, (), minval=cfg.spawn_y_range[0], maxval=cfg.spawn_y_range[1]
        )
        goal_z = jax.random.uniform(
            rng_gz, (), minval=cfg.goal_z_range[0], maxval=cfg.goal_z_range[1]
        )

        obj_pos = jnp.array([spawn_x, spawn_y, cfg.spawn_z], dtype=jnp.float32)
        goal_pos = jnp.array([spawn_x, spawn_y, goal_z], dtype=jnp.float32)
        identity_quat = jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
        return self._apply_object_and_goal(
            base_data, obj_pos, identity_quat, goal_pos, identity_quat
        )


# ---------------------------------------------------------------------------
# Task #15: PickPlaceCube (★★, M=1)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PickPlaceCubeConfig:
    """Task #15 geometry and randomization parameters."""

    episode_length: int = 500
    spawn_x_range: Tuple[float, float] = (0.38, 0.56)
    spawn_y_range: Tuple[float, float] = (-0.16, 0.16)
    spawn_z: float = 0.03
    spawn_yaw_limit: float = float(np.pi / 4.0)
    goal_x_range: Tuple[float, float] = (0.38, 0.56)
    goal_y_range: Tuple[float, float] = (-0.16, 0.16)
    goal_z_range: Tuple[float, float] = (0.14, 0.30)
    action_scale: float = 0.04
    impl: str = "auto"
    naconmax: int = 24 * 1024
    naccdmax: int = 24 * 1024
    njmax: int = 128


class PickPlaceCube(_SingleObjectPickPlaceBase):
    """Task #15 (★★, M=1): Pick a cube from a wide spawn and move to a 3D target."""

    task_name = "PickPlaceCube"
    est_difficulty = 2

    def __init__(
        self,
        task_config: Optional[PickPlaceCubeConfig] = None,
        impl: str = "auto",
        naconmax: Optional[int] = None,
        naccdmax: Optional[int] = None,
    ):
        self._init_single_object(
            xml_string=_PICK_PLACE_CUBE_XML,
            xml_path="<custom:pick_place_cube>",
            cfg=task_config or PickPlaceCubeConfig(),
            impl=impl,
            naconmax=naconmax,
            naccdmax=naccdmax,
            preferred_body_names=("box",),
        )

    def _sample_task_reset(
        self, rng: jax.Array, base_data: mjx.Data
    ) -> Tuple[mjx.Data, jax.Array]:
        cfg = self.task_config
        rng_sx, rng_sy, rng_syaw, rng_gx, rng_gy, rng_gz = jax.random.split(rng, 6)

        spawn_x = jax.random.uniform(
            rng_sx, (), minval=cfg.spawn_x_range[0], maxval=cfg.spawn_x_range[1]
        )
        spawn_y = jax.random.uniform(
            rng_sy, (), minval=cfg.spawn_y_range[0], maxval=cfg.spawn_y_range[1]
        )
        spawn_yaw = jax.random.uniform(
            rng_syaw, (), minval=-cfg.spawn_yaw_limit, maxval=cfg.spawn_yaw_limit
        )
        goal_x = jax.random.uniform(
            rng_gx, (), minval=cfg.goal_x_range[0], maxval=cfg.goal_x_range[1]
        )
        goal_y = jax.random.uniform(
            rng_gy, (), minval=cfg.goal_y_range[0], maxval=cfg.goal_y_range[1]
        )
        goal_z = jax.random.uniform(
            rng_gz, (), minval=cfg.goal_z_range[0], maxval=cfg.goal_z_range[1]
        )

        obj_pos = jnp.array([spawn_x, spawn_y, cfg.spawn_z], dtype=jnp.float32)
        obj_quat = yaw_to_quat(spawn_yaw)
        goal_pos = jnp.array([goal_x, goal_y, goal_z], dtype=jnp.float32)
        # Upright target matching initial yaw so this task focuses on 3D translation.
        goal_quat = obj_quat
        return self._apply_object_and_goal(
            base_data, obj_pos, obj_quat, goal_pos, goal_quat
        )


# ---------------------------------------------------------------------------
# Task #17: PickPlaceCylinder (★★★, M=1)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PickPlaceCylinderConfig:
    """Task #17 geometry and randomization parameters."""

    episode_length: int = 500
    spawn_x_range: Tuple[float, float] = (0.40, 0.56)
    spawn_y_range: Tuple[float, float] = (-0.14, 0.14)
    spawn_z: float = 0.035
    spawn_yaw_limit: float = float(np.pi / 4.0)
    goal_x_range: Tuple[float, float] = (0.40, 0.56)
    goal_y_range: Tuple[float, float] = (-0.14, 0.14)
    goal_z_range: Tuple[float, float] = (0.15, 0.30)
    goal_tilt_limit: float = float(np.deg2rad(25.0))
    goal_yaw_limit: float = float(np.pi / 4.0)
    action_scale: float = 0.04
    impl: str = "auto"
    naconmax: int = 24 * 1024
    naccdmax: int = 24 * 1024
    njmax: int = 128


class PickPlaceCylinder(_SingleObjectPickPlaceBase):
    """Task #17 (★★★, M=1): Grasp a smooth upright cylinder and place at 3D target."""

    task_name = "PickPlaceCylinder"
    est_difficulty = 3

    def __init__(
        self,
        task_config: Optional[PickPlaceCylinderConfig] = None,
        impl: str = "auto",
        naconmax: Optional[int] = None,
        naccdmax: Optional[int] = None,
    ):
        self._init_single_object(
            xml_string=_PICK_PLACE_CYLINDER_XML,
            xml_path="<custom:pick_place_cylinder>",
            cfg=task_config or PickPlaceCylinderConfig(),
            impl=impl,
            naconmax=naconmax,
            naccdmax=naccdmax,
            preferred_body_names=("cylinder_obj",),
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

        spawn_x = jax.random.uniform(
            rng_sx, (), minval=cfg.spawn_x_range[0], maxval=cfg.spawn_x_range[1]
        )
        spawn_y = jax.random.uniform(
            rng_sy, (), minval=cfg.spawn_y_range[0], maxval=cfg.spawn_y_range[1]
        )
        spawn_yaw = jax.random.uniform(
            rng_syaw, (), minval=-cfg.spawn_yaw_limit, maxval=cfg.spawn_yaw_limit
        )
        goal_x = jax.random.uniform(
            rng_gx, (), minval=cfg.goal_x_range[0], maxval=cfg.goal_x_range[1]
        )
        goal_y = jax.random.uniform(
            rng_gy, (), minval=cfg.goal_y_range[0], maxval=cfg.goal_y_range[1]
        )
        goal_z = jax.random.uniform(
            rng_gz, (), minval=cfg.goal_z_range[0], maxval=cfg.goal_z_range[1]
        )
        goal_roll = jax.random.uniform(
            rng_roll, (), minval=-cfg.goal_tilt_limit, maxval=cfg.goal_tilt_limit
        )
        goal_pitch = jax.random.uniform(
            rng_pitch, (), minval=-cfg.goal_tilt_limit, maxval=cfg.goal_tilt_limit
        )
        goal_yaw = jax.random.uniform(
            rng_gyaw, (), minval=-cfg.goal_yaw_limit, maxval=cfg.goal_yaw_limit
        )

        obj_pos = jnp.array([spawn_x, spawn_y, cfg.spawn_z], dtype=jnp.float32)
        obj_quat = yaw_to_quat(spawn_yaw)
        goal_pos = jnp.array([goal_x, goal_y, goal_z], dtype=jnp.float32)
        goal_quat = euler_xyz_to_quat(goal_roll, goal_pitch, goal_yaw)
        return self._apply_object_and_goal(
            base_data, obj_pos, obj_quat, goal_pos, goal_quat
        )


# ---------------------------------------------------------------------------
# Task #18: PickPlaceThinStick (★★★, M=1)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PickPlaceThinStickConfig:
    """Task #18 geometry and randomization parameters."""

    episode_length: int = 500
    spawn_x_range: Tuple[float, float] = (0.40, 0.56)
    spawn_y_range: Tuple[float, float] = (-0.14, 0.14)
    spawn_z: float = 0.009
    spawn_yaw_limit: float = float(np.deg2rad(60.0))
    goal_x_range: Tuple[float, float] = (0.40, 0.56)
    goal_y_range: Tuple[float, float] = (-0.14, 0.14)
    goal_z_range: Tuple[float, float] = (0.14, 0.28)
    goal_yaw_limit: float = float(np.deg2rad(60.0))
    action_scale: float = 0.04
    impl: str = "auto"
    naconmax: int = 24 * 1024
    naccdmax: int = 24 * 1024
    njmax: int = 128


class PickPlaceThinStick(_SingleObjectPickPlaceBase):
    """Task #18 (★★★, M=1): Pinch a thin rod flush on the table and place in 3D."""

    task_name = "PickPlaceThinStick"
    est_difficulty = 3

    def __init__(
        self,
        task_config: Optional[PickPlaceThinStickConfig] = None,
        impl: str = "auto",
        naconmax: Optional[int] = None,
        naccdmax: Optional[int] = None,
    ):
        self._init_single_object(
            xml_string=_PICK_PLACE_THIN_STICK_XML,
            xml_path="<custom:pick_place_thin_stick>",
            cfg=task_config or PickPlaceThinStickConfig(),
            impl=impl,
            naconmax=naconmax,
            naccdmax=naccdmax,
            preferred_body_names=("thin_stick",),
        )

    def _sample_task_reset(
        self, rng: jax.Array, base_data: mjx.Data
    ) -> Tuple[mjx.Data, jax.Array]:
        cfg = self.task_config
        rng_sx, rng_sy, rng_syaw, rng_gx, rng_gy, rng_gz, rng_gyaw = (
            jax.random.split(rng, 7)
        )

        spawn_x = jax.random.uniform(
            rng_sx, (), minval=cfg.spawn_x_range[0], maxval=cfg.spawn_x_range[1]
        )
        spawn_y = jax.random.uniform(
            rng_sy, (), minval=cfg.spawn_y_range[0], maxval=cfg.spawn_y_range[1]
        )
        spawn_yaw = jax.random.uniform(
            rng_syaw, (), minval=-cfg.spawn_yaw_limit, maxval=cfg.spawn_yaw_limit
        )
        goal_x = jax.random.uniform(
            rng_gx, (), minval=cfg.goal_x_range[0], maxval=cfg.goal_x_range[1]
        )
        goal_y = jax.random.uniform(
            rng_gy, (), minval=cfg.goal_y_range[0], maxval=cfg.goal_y_range[1]
        )
        goal_z = jax.random.uniform(
            rng_gz, (), minval=cfg.goal_z_range[0], maxval=cfg.goal_z_range[1]
        )
        goal_yaw = jax.random.uniform(
            rng_gyaw, (), minval=-cfg.goal_yaw_limit, maxval=cfg.goal_yaw_limit
        )

        obj_pos = jnp.array([spawn_x, spawn_y, cfg.spawn_z], dtype=jnp.float32)
        obj_quat = yaw_to_quat(spawn_yaw)
        goal_pos = jnp.array([goal_x, goal_y, goal_z], dtype=jnp.float32)
        goal_quat = yaw_to_quat(goal_yaw)
        return self._apply_object_and_goal(
            base_data, obj_pos, obj_quat, goal_pos, goal_quat
        )


# ---------------------------------------------------------------------------
# Task #19: PickPlaceSlipperyCube (★★★, M=1)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PickPlaceSlipperyCubeConfig:
    """Task #19 geometry and randomization parameters."""

    episode_length: int = 500
    spawn_x_range: Tuple[float, float] = (0.40, 0.56)
    spawn_y_range: Tuple[float, float] = (-0.14, 0.14)
    spawn_z: float = 0.03
    spawn_yaw_limit: float = float(np.pi / 4.0)
    goal_x_range: Tuple[float, float] = (0.40, 0.56)
    goal_y_range: Tuple[float, float] = (-0.14, 0.14)
    goal_z_range: Tuple[float, float] = (0.14, 0.28)
    goal_yaw_limit: float = float(np.pi / 4.0)
    action_scale: float = 0.04
    impl: str = "auto"
    naconmax: int = 24 * 1024
    naccdmax: int = 24 * 1024
    njmax: int = 128


class PickPlaceSlipperyCube(_SingleObjectPickPlaceBase):
    """Task #19 (★★★, M=1): Pick and place a low-friction, heavier cube."""

    task_name = "PickPlaceSlipperyCube"
    est_difficulty = 3

    def __init__(
        self,
        task_config: Optional[PickPlaceSlipperyCubeConfig] = None,
        impl: str = "auto",
        naconmax: Optional[int] = None,
        naccdmax: Optional[int] = None,
    ):
        self._init_single_object(
            xml_string=_PICK_PLACE_SLIPPERY_CUBE_XML,
            xml_path="<custom:pick_place_slippery_cube>",
            cfg=task_config or PickPlaceSlipperyCubeConfig(),
            impl=impl,
            naconmax=naconmax,
            naccdmax=naccdmax,
            preferred_body_names=("slippery_cube",),
        )

    def _sample_task_reset(
        self, rng: jax.Array, base_data: mjx.Data
    ) -> Tuple[mjx.Data, jax.Array]:
        cfg = self.task_config
        rng_sx, rng_sy, rng_syaw, rng_gx, rng_gy, rng_gz, rng_gyaw = (
            jax.random.split(rng, 7)
        )

        spawn_x = jax.random.uniform(
            rng_sx, (), minval=cfg.spawn_x_range[0], maxval=cfg.spawn_x_range[1]
        )
        spawn_y = jax.random.uniform(
            rng_sy, (), minval=cfg.spawn_y_range[0], maxval=cfg.spawn_y_range[1]
        )
        spawn_yaw = jax.random.uniform(
            rng_syaw, (), minval=-cfg.spawn_yaw_limit, maxval=cfg.spawn_yaw_limit
        )
        goal_x = jax.random.uniform(
            rng_gx, (), minval=cfg.goal_x_range[0], maxval=cfg.goal_x_range[1]
        )
        goal_y = jax.random.uniform(
            rng_gy, (), minval=cfg.goal_y_range[0], maxval=cfg.goal_y_range[1]
        )
        goal_z = jax.random.uniform(
            rng_gz, (), minval=cfg.goal_z_range[0], maxval=cfg.goal_z_range[1]
        )
        goal_yaw = jax.random.uniform(
            rng_gyaw, (), minval=-cfg.goal_yaw_limit, maxval=cfg.goal_yaw_limit
        )

        obj_pos = jnp.array([spawn_x, spawn_y, cfg.spawn_z], dtype=jnp.float32)
        obj_quat = yaw_to_quat(spawn_yaw)
        goal_pos = jnp.array([goal_x, goal_y, goal_z], dtype=jnp.float32)
        goal_quat = yaw_to_quat(goal_yaw)
        return self._apply_object_and_goal(
            base_data, obj_pos, obj_quat, goal_pos, goal_quat
        )


# ---------------------------------------------------------------------------
# Task #20: PickPlaceLBlock (★★★★, M=1)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PickPlaceLBlockConfig:
    """Task #20 geometry and randomization parameters."""

    episode_length: int = 500
    spawn_x_range: Tuple[float, float] = (0.40, 0.54)
    spawn_y_range: Tuple[float, float] = (-0.14, 0.12)
    spawn_z: float = 0.02
    spawn_yaw_limit: float = float(np.deg2rad(60.0))
    goal_x_range: Tuple[float, float] = (0.40, 0.54)
    goal_y_range: Tuple[float, float] = (-0.14, 0.14)
    goal_z_range: Tuple[float, float] = (0.15, 0.30)
    goal_roll_pitch_limit: float = float(np.deg2rad(30.0))
    goal_yaw_limit: float = float(np.deg2rad(60.0))
    action_scale: float = 0.04
    impl: str = "auto"
    naconmax: int = 24 * 1024
    naccdmax: int = 24 * 1024
    njmax: int = 128


class PickPlaceLBlock(_SingleObjectPickPlaceBase):
    """Task #20 (★★★★, M=1): Grasp an off-CoM L-block and place at 6-DoF target."""

    task_name = "PickPlaceLBlock"
    est_difficulty = 4

    def __init__(
        self,
        task_config: Optional[PickPlaceLBlockConfig] = None,
        impl: str = "auto",
        naconmax: Optional[int] = None,
        naccdmax: Optional[int] = None,
    ):
        self._init_single_object(
            xml_string=_PICK_PLACE_LBLOCK_XML,
            xml_path="<custom:pick_place_lblock>",
            cfg=task_config or PickPlaceLBlockConfig(),
            impl=impl,
            naconmax=naconmax,
            naccdmax=naccdmax,
            preferred_body_names=("l_block",),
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

        spawn_x = jax.random.uniform(
            rng_sx, (), minval=cfg.spawn_x_range[0], maxval=cfg.spawn_x_range[1]
        )
        spawn_y = jax.random.uniform(
            rng_sy, (), minval=cfg.spawn_y_range[0], maxval=cfg.spawn_y_range[1]
        )
        spawn_yaw = jax.random.uniform(
            rng_syaw, (), minval=-cfg.spawn_yaw_limit, maxval=cfg.spawn_yaw_limit
        )
        goal_x = jax.random.uniform(
            rng_gx, (), minval=cfg.goal_x_range[0], maxval=cfg.goal_x_range[1]
        )
        goal_y = jax.random.uniform(
            rng_gy, (), minval=cfg.goal_y_range[0], maxval=cfg.goal_y_range[1]
        )
        goal_z = jax.random.uniform(
            rng_gz, (), minval=cfg.goal_z_range[0], maxval=cfg.goal_z_range[1]
        )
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
            rng_gyaw, (), minval=-cfg.goal_yaw_limit, maxval=cfg.goal_yaw_limit
        )

        obj_pos = jnp.array([spawn_x, spawn_y, cfg.spawn_z], dtype=jnp.float32)
        obj_quat = yaw_to_quat(spawn_yaw)
        goal_pos = jnp.array([goal_x, goal_y, goal_z], dtype=jnp.float32)
        goal_quat = euler_xyz_to_quat(goal_roll, goal_pitch, goal_yaw)
        return self._apply_object_and_goal(
            base_data, obj_pos, obj_quat, goal_pos, goal_quat
        )


# ---------------------------------------------------------------------------
# Task #21: PickOverBarrier (★★★, M=1)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PickOverBarrierConfig:
    """Task #21 geometry and randomization parameters."""

    episode_length: int = 500
    spawn_x_range: Tuple[float, float] = (0.42, 0.54)
    spawn_y_range: Tuple[float, float] = (-0.16, -0.09)
    spawn_z: float = 0.03
    spawn_yaw_limit: float = float(np.deg2rad(20.0))
    goal_x_range: Tuple[float, float] = (0.42, 0.54)
    goal_y_range: Tuple[float, float] = (0.09, 0.16)
    goal_z: float = 0.03
    action_scale: float = 0.04
    impl: str = "auto"
    naconmax: int = 24 * 1024
    naccdmax: int = 24 * 1024
    njmax: int = 128


class PickOverBarrier(_SingleObjectPickPlaceBase):
    """Task #21 (★★★, M=1): Lift a cube over a central tabletop barrier to the far side."""

    task_name = "PickOverBarrier"
    est_difficulty = 3

    def __init__(
        self,
        task_config: Optional[PickOverBarrierConfig] = None,
        impl: str = "auto",
        naconmax: Optional[int] = None,
        naccdmax: Optional[int] = None,
    ):
        self._init_single_object(
            xml_string=_PICK_OVER_BARRIER_XML,
            xml_path="<custom:pick_over_barrier>",
            cfg=task_config or PickOverBarrierConfig(),
            impl=impl,
            naconmax=naconmax,
            naccdmax=naccdmax,
            preferred_body_names=("box",),
        )

    def _sample_task_reset(
        self, rng: jax.Array, base_data: mjx.Data
    ) -> Tuple[mjx.Data, jax.Array]:
        cfg = self.task_config
        rng_sx, rng_sy, rng_syaw, rng_gx, rng_gy = jax.random.split(rng, 5)

        spawn_x = jax.random.uniform(
            rng_sx, (), minval=cfg.spawn_x_range[0], maxval=cfg.spawn_x_range[1]
        )
        spawn_y = jax.random.uniform(
            rng_sy, (), minval=cfg.spawn_y_range[0], maxval=cfg.spawn_y_range[1]
        )
        spawn_yaw = jax.random.uniform(
            rng_syaw, (), minval=-cfg.spawn_yaw_limit, maxval=cfg.spawn_yaw_limit
        )
        goal_x = jax.random.uniform(
            rng_gx, (), minval=cfg.goal_x_range[0], maxval=cfg.goal_x_range[1]
        )
        goal_y = jax.random.uniform(
            rng_gy, (), minval=cfg.goal_y_range[0], maxval=cfg.goal_y_range[1]
        )

        obj_pos = jnp.array([spawn_x, spawn_y, cfg.spawn_z], dtype=jnp.float32)
        obj_quat = yaw_to_quat(spawn_yaw)
        goal_pos = jnp.array([goal_x, goal_y, cfg.goal_z], dtype=jnp.float32)
        identity_quat = jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
        return self._apply_object_and_goal(
            base_data, obj_pos, obj_quat, goal_pos, identity_quat
        )


# ---------------------------------------------------------------------------
# Task #22: PickUnderOverhang (★★★★, M=1)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PickUnderOverhangConfig:
    """Task #22 geometry and randomization parameters."""

    episode_length: int = 500
    spawn_x_range: Tuple[float, float] = (0.56, 0.60)
    spawn_y_range: Tuple[float, float] = (-0.06, 0.06)
    spawn_z: float = 0.03
    goal_x_range: Tuple[float, float] = (0.56, 0.60)
    goal_y_range: Tuple[float, float] = (-0.06, 0.06)
    goal_z: float = 0.175
    action_scale: float = 0.04
    impl: str = "auto"
    naconmax: int = 24 * 1024
    naccdmax: int = 24 * 1024
    njmax: int = 128


class PickUnderOverhang(_SingleObjectPickPlaceBase):
    """Task #22 (★★★★, M=1): Extract a cube from under a shelf and place it on top."""

    task_name = "PickUnderOverhang"
    est_difficulty = 4

    def __init__(
        self,
        task_config: Optional[PickUnderOverhangConfig] = None,
        impl: str = "auto",
        naconmax: Optional[int] = None,
        naccdmax: Optional[int] = None,
    ):
        self._init_single_object(
            xml_string=_PICK_UNDER_OVERHANG_XML,
            xml_path="<custom:pick_under_overhang>",
            cfg=task_config or PickUnderOverhangConfig(),
            impl=impl,
            naconmax=naconmax,
            naccdmax=naccdmax,
            preferred_body_names=("box",),
        )

    def _sample_task_reset(
        self, rng: jax.Array, base_data: mjx.Data
    ) -> Tuple[mjx.Data, jax.Array]:
        cfg = self.task_config
        rng_sx, rng_sy, rng_gx, rng_gy = jax.random.split(rng, 4)

        spawn_x = jax.random.uniform(
            rng_sx, (), minval=cfg.spawn_x_range[0], maxval=cfg.spawn_x_range[1]
        )
        spawn_y = jax.random.uniform(
            rng_sy, (), minval=cfg.spawn_y_range[0], maxval=cfg.spawn_y_range[1]
        )
        goal_x = jax.random.uniform(
            rng_gx, (), minval=cfg.goal_x_range[0], maxval=cfg.goal_x_range[1]
        )
        goal_y = jax.random.uniform(
            rng_gy, (), minval=cfg.goal_y_range[0], maxval=cfg.goal_y_range[1]
        )

        obj_pos = jnp.array([spawn_x, spawn_y, cfg.spawn_z], dtype=jnp.float32)
        goal_pos = jnp.array([goal_x, goal_y, cfg.goal_z], dtype=jnp.float32)
        identity_quat = jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
        return self._apply_object_and_goal(
            base_data, obj_pos, identity_quat, goal_pos, identity_quat
        )


# ---------------------------------------------------------------------------
# Family Registry & Metadata Exports
# ---------------------------------------------------------------------------

FAMILY_TASKS: Dict[str, type] = {
    "LiftCubeStraight": LiftCubeStraight,
    "PickPlaceCube": PickPlaceCube,
    "PickPlaceCylinder": PickPlaceCylinder,
    "PickPlaceThinStick": PickPlaceThinStick,
    "PickPlaceSlipperyCube": PickPlaceSlipperyCube,
    "PickPlaceLBlock": PickPlaceLBlock,
    "PickOverBarrier": PickOverBarrier,
    "PickUnderOverhang": PickUnderOverhang,
}

FAMILY_METADATA: Dict[str, Dict[str, Any]] = {
    "LiftCubeStraight": {
        "task_id": 14,
        "task_name": "LiftCubeStraight",
        "skill_family": "prehensile_pick_place",
        "num_entities": 1,
        "est_difficulty": 1,
        "stars": "★",
        "description": "Grasp a cube in a narrow central zone and lift it straight upward to a hover target.",
    },
    "PickPlaceCube": {
        "task_id": 15,
        "task_name": "PickPlaceCube",
        "skill_family": "prehensile_pick_place",
        "num_entities": 1,
        "est_difficulty": 2,
        "stars": "★★",
        "description": "Grasp a cube from a wide workspace spawn and move it to a 3D aerial target position.",
    },
    "PickPlaceCylinder": {
        "task_id": 17,
        "task_name": "PickPlaceCylinder",
        "skill_family": "prehensile_pick_place",
        "num_entities": 1,
        "est_difficulty": 3,
        "stars": "★★★",
        "description": "Grasp a smooth upright cylinder and place it at a 3D aerial target pose with slight tilt.",
    },
    "PickPlaceThinStick": {
        "task_id": 18,
        "task_name": "PickPlaceThinStick",
        "skill_family": "prehensile_pick_place",
        "num_entities": 1,
        "est_difficulty": 3,
        "stars": "★★★",
        "description": "Pinch a thin horizontal rod lying flush on the table and place it at a 3D target pose.",
    },
    "PickPlaceSlipperyCube": {
        "task_id": 19,
        "task_name": "PickPlaceSlipperyCube",
        "skill_family": "prehensile_pick_place",
        "num_entities": 1,
        "est_difficulty": 3,
        "stars": "★★★",
        "description": "Pick and place a low-friction, heavier cube requiring a centered grasp and smooth acceleration.",
    },
    "PickPlaceLBlock": {
        "task_id": 20,
        "task_name": "PickPlaceLBlock",
        "skill_family": "prehensile_pick_place",
        "num_entities": 1,
        "est_difficulty": 4,
        "stars": "★★★★",
        "description": "Grasp an off-center-of-mass L-block and place it at a 6-DoF aerial target pose.",
    },
    "PickOverBarrier": {
        "task_id": 21,
        "task_name": "PickOverBarrier",
        "skill_family": "prehensile_pick_place",
        "num_entities": 1,
        "est_difficulty": 3,
        "stars": "★★★",
        "description": "Lift a cube cleanly over a central 11 cm tabletop wall barrier and place it on the far side.",
    },
    "PickUnderOverhang": {
        "task_id": 22,
        "task_name": "PickUnderOverhang",
        "skill_family": "prehensile_pick_place",
        "num_entities": 1,
        "est_difficulty": 4,
        "stars": "★★★★",
        "description": "Reach horizontally under a fixed tabletop shelf overhang to extract a cube and place it on top of the shelf.",
    },
}

__all__ = [
    "FAMILY_METADATA",
    "FAMILY_TASKS",
    "LiftCubeStraight",
    "LiftCubeStraightConfig",
    "PickOverBarrier",
    "PickOverBarrierConfig",
    "PickPlaceCube",
    "PickPlaceCubeConfig",
    "PickPlaceCylinder",
    "PickPlaceCylinderConfig",
    "PickPlaceLBlock",
    "PickPlaceLBlockConfig",
    "PickPlaceSlipperyCube",
    "PickPlaceSlipperyCubeConfig",
    "PickPlaceThinStick",
    "PickPlaceThinStickConfig",
    "PickUnderOverhang",
    "PickUnderOverhangConfig",
]
