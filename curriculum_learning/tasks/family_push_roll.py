"""Family 1: Non-Prehensile Pushing, Sliding & Rolling (Tasks #2-#8, M=1).

Implements all remaining tasks in the ``non_prehensile_push`` skill family
from ``Curriculum_Learning/TASKS.md`` (Task #1 ``PushCubeShort`` lives in
``push_cube_short.py``):

- #2 ``PushCubeWide`` (★★): Wide-workspace 2D + yaw cube pushing.
- #3 ``PushFlatDisc`` (★★): Low-profile puck sliding (hard to pinch).
- #4 ``PushLongBarPose`` (★★★): Long rectangular bar 2D + yaw pivot pushing.
- #5 ``PushCubeAroundWall`` (★★★): Pushing a cube around a dividing tabletop wall.
- #6 ``PushCubeThroughMaze`` (★★★★): Navigating a cube through a 2-turn corridor.
- #7 ``RollCylinderToZone`` (★★★): Gently rolling a lying cylinder to a target zone.
- #8 ``RollSphereIntoPocket`` (★★★★): Nudging a sphere into a 4-curb recessed pocket.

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
    yaw_to_quat,
)


_PANDA_HOME_QPOS = "0 0.3 0 -1.57079 0 2.0 -0.7853 0.04 0.04"
_PANDA_HOME_CTRL = "0 0.3 0 -1.57079 0 2.0 -0.7853 0.04"


def _enforce_min_xy_displacement(
    spawn_xy: jax.Array,
    goal_xy: jax.Array,
    min_disp: float,
    workspace_center: Tuple[float, float],
    fallback_disp: float,
) -> jax.Array:
    """Push ``goal_xy`` away from ``spawn_xy`` if closer than ``min_disp`` meters.

    Moves along the direction from ``spawn_xy`` toward ``workspace_center`` (or
    along ``+y`` when ``spawn_xy`` is already at the center) so the adjusted
    goal always remains inside the reachable workspace without dynamic loops.
    """
    delta = goal_xy - spawn_xy
    dist = jnp.sqrt(jnp.sum(delta * delta) + 1e-12)

    center = jnp.asarray(workspace_center, dtype=jnp.float32)
    to_center = center - spawn_xy
    to_center_norm = jnp.sqrt(jnp.sum(to_center * to_center) + 1e-12)
    safe_dir = jnp.where(
        to_center_norm > 0.02,
        to_center / to_center_norm,
        jnp.array([0.0, 1.0], dtype=jnp.float32),
    )
    adjusted = spawn_xy + jnp.asarray(fallback_disp, dtype=jnp.float32) * safe_dir
    return jnp.where(dist < min_disp, adjusted, goal_xy)


class _SingleFreeObjectPushEnv(MethodACustomPandaEnv):
    """Shared Method A base for single-object tabletop push/roll tasks."""

    skill_family = "non_prehensile_push"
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
# Task #2: PushCubeWide (★★)
# =============================================================================

_PUSH_CUBE_WIDE_XML = f"""<mujoco model="panda push cube wide">
  <include file="mjx_scene.xml"/>

  <worldbody>
    <body name="box" pos="0.44 0.0 0.03">
      <freejoint name="box_joint"/>
      <geom name="box" type="box" size="0.02 0.02 0.03" condim="3"
            friction="0.6 0.02 0.002" rgba="0.1 0.85 0.2 1"
            contype="3" conaffinity="3" solref="0.01 1"/>
      <geom name="box_front" type="box" density="0" pos="0.015 0 0.026" size="0.005 0.012 0.005"
            rgba="0.95 0.95 0.2 1" contype="0" conaffinity="0"/>
    </body>
    <body mocap="true" name="mocap_target" pos="0.56 0.0 0.03">
      <geom type="box" size="0.02 0.02 0.03" rgba="0.1 0.85 0.2 0.25"
            contype="0" conaffinity="0"/>
      <geom type="box" pos="0.015 0 0.026" size="0.005 0.012 0.005"
            rgba="0.95 0.95 0.2 0.35" contype="0" conaffinity="0"/>
    </body>
  </worldbody>

  <keyframe>
    <key name="home"
      qpos="{_PANDA_HOME_QPOS} 0.44 0.0 0.03 1 0 0 0"
      ctrl="{_PANDA_HOME_CTRL}"/>
  </keyframe>
</mujoco>
"""


@dataclass(frozen=True)
class PushCubeWideConfig:
    """Task geometry and randomization parameters (reward stays strictly frozen)."""

    episode_length: int = 200
    spawn_x_range: Tuple[float, float] = (0.35, 0.52)
    spawn_y_range: Tuple[float, float] = (-0.16, 0.16)
    goal_x_range: Tuple[float, float] = (0.35, 0.58)
    goal_y_range: Tuple[float, float] = (-0.18, 0.18)
    min_displacement: float = 0.12
    yaw_limit: float = float(np.pi / 2.0)
    cube_half_height: float = 0.03
    action_scale: float = 0.04
    impl: str = "auto"
    naconmax: int = 24 * 1024
    naccdmax: int = 24 * 1024
    njmax: int = 128


class PushCubeWide(_SingleFreeObjectPushEnv):
    """Task #2 (★★, M=1): Push a cube from wide workspace spawn to random 2D + yaw."""

    task_name = "PushCubeWide"
    est_difficulty = 2

    def __init__(
        self,
        task_config: Optional[PushCubeWideConfig] = None,
        impl: str = "auto",
        naconmax: Optional[int] = None,
        naccdmax: Optional[int] = None,
    ):
        cfg = task_config or PushCubeWideConfig()
        effective_impl = (
            cfg.impl if (impl == "auto" and cfg.impl != "auto") else impl
        )
        self.task_config = cfg
        super().__init__(
            xml_string=_PUSH_CUBE_WIDE_XML,
            keyframe_name="home",
            xml_path="<custom:push_cube_wide>",
            episode_length=cfg.episode_length,
            action_scale=cfg.action_scale,
            impl=effective_impl,
            naconmax=(cfg.naconmax if naconmax is None else int(naconmax)),
            naccdmax=(cfg.naccdmax if naccdmax is None else int(naccdmax)),
            njmax=cfg.njmax,
        )
        self._init_single_free_body("box")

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
            rng_syaw, (), minval=-cfg.yaw_limit, maxval=cfg.yaw_limit
        )
        spawn_xy = jnp.array([sx, sy], dtype=jnp.float32)

        gx = jax.random.uniform(
            rng_gx, (), minval=cfg.goal_x_range[0], maxval=cfg.goal_x_range[1]
        )
        gy = jax.random.uniform(
            rng_gy, (), minval=cfg.goal_y_range[0], maxval=cfg.goal_y_range[1]
        )
        gyaw = jax.random.uniform(
            rng_gyaw, (), minval=-cfg.yaw_limit, maxval=cfg.yaw_limit
        )
        goal_xy = _enforce_min_xy_displacement(
            spawn_xy=spawn_xy,
            goal_xy=jnp.array([gx, gy], dtype=jnp.float32),
            min_disp=cfg.min_displacement,
            workspace_center=(0.465, 0.0),
            fallback_disp=max(cfg.min_displacement + 0.02, 0.14),
        )

        obj_pos = jnp.array(
            [spawn_xy[0], spawn_xy[1], cfg.cube_half_height], dtype=jnp.float32
        )
        obj_quat = yaw_to_quat(syaw)
        goal_pos = jnp.array(
            [goal_xy[0], goal_xy[1], cfg.cube_half_height], dtype=jnp.float32
        )
        goal_quat = yaw_to_quat(gyaw)
        goal_mat = quat_to_mat(goal_quat, xp=jnp)

        data = self._write_free_body_and_mocap(
            base_data, obj_pos, obj_quat, goal_pos, goal_quat
        )
        goal_keypoints = self._pack_single_entity_keypoints(goal_pos, goal_mat)
        return data, goal_keypoints


# =============================================================================
# Task #3: PushFlatDisc (★★)
# =============================================================================

# Real cylinder puck: radius 4.3 cm (8.6 cm diameter > the Panda's 8.0 cm maximum
# finger-pad gap, so the 1.6 cm-tall puck cannot be pinched across and must be slid).
_DISC_RADIUS = 0.043
_DISC_HALF_HEIGHT = 0.008

_PUSH_FLAT_DISC_XML = f"""<mujoco model="panda push flat disc">
  <include file="mjx_scene.xml"/>

  <worldbody>
    <body name="disc" pos="0.43 0.0 {_DISC_HALF_HEIGHT}">
      <freejoint name="disc_joint"/>
      <geom name="disc" type="cylinder" size="{_DISC_RADIUS} {_DISC_HALF_HEIGHT}" mass="0.08"
            condim="3" friction="0.45 0.015 0.002" rgba="0.90 0.45 0.12 1"
            contype="3" conaffinity="3" solref="0.01 1"/>
    </body>
    <body mocap="true" name="mocap_target" pos="0.57 0.0 {_DISC_HALF_HEIGHT}">
      <geom type="cylinder" size="{_DISC_RADIUS} {_DISC_HALF_HEIGHT}" rgba="0.90 0.45 0.12 0.25"
            contype="0" conaffinity="0"/>
    </body>
  </worldbody>

  <keyframe>
    <key name="home"
      qpos="{_PANDA_HOME_QPOS} 0.43 0.0 0.008 1 0 0 0"
      ctrl="{_PANDA_HOME_CTRL}"/>
  </keyframe>
</mujoco>
"""


@dataclass(frozen=True)
class PushFlatDiscConfig:
    """Task geometry and randomization parameters (reward stays strictly frozen)."""

    episode_length: int = 200
    spawn_x_range: Tuple[float, float] = (0.36, 0.50)
    spawn_y_range: Tuple[float, float] = (-0.14, 0.14)
    goal_x_range: Tuple[float, float] = (0.36, 0.58)
    goal_y_range: Tuple[float, float] = (-0.16, 0.16)
    min_displacement: float = 0.12
    disc_half_height: float = 0.008
    action_scale: float = 0.04
    impl: str = "auto"
    naconmax: int = 24 * 1024
    naccdmax: int = 24 * 1024
    njmax: int = 128


class PushFlatDisc(_SingleFreeObjectPushEnv):
    """Task #3 (★★, M=1): Slide a thin low-profile puck across the table to a 2D pose.

    Note on axial symmetry (zero reward modification):
        The round puck is symmetric about its vertical axis, so its spin angle is
        geometrically meaningless and spins freely under point pushes. Like the roll
        tasks, this task tracks the puck with a non-rotating frame ``(pos, eye3)`` in
        both ``_extract_entities`` and ``_sample_task_reset``.
    """

    task_name = "PushFlatDisc"
    est_difficulty = 2

    def __init__(
        self,
        task_config: Optional[PushFlatDiscConfig] = None,
        impl: str = "auto",
        naconmax: Optional[int] = None,
        naccdmax: Optional[int] = None,
    ):
        cfg = task_config or PushFlatDiscConfig()
        effective_impl = (
            cfg.impl if (impl == "auto" and cfg.impl != "auto") else impl
        )
        self.task_config = cfg
        super().__init__(
            xml_string=_PUSH_FLAT_DISC_XML,
            keyframe_name="home",
            xml_path="<custom:push_flat_disc>",
            episode_length=cfg.episode_length,
            action_scale=cfg.action_scale,
            impl=effective_impl,
            naconmax=(cfg.naconmax if naconmax is None else int(naconmax)),
            naccdmax=(cfg.naccdmax if naccdmax is None else int(naccdmax)),
            njmax=cfg.njmax,
        )
        self._init_single_free_body("disc")

    def _sample_task_reset(
        self, rng: jax.Array, base_data: mjx.Data
    ) -> Tuple[mjx.Data, jax.Array]:
        cfg = self.task_config
        rng_sx, rng_sy, rng_gx, rng_gy = jax.random.split(rng, 4)

        sx = jax.random.uniform(
            rng_sx, (), minval=cfg.spawn_x_range[0], maxval=cfg.spawn_x_range[1]
        )
        sy = jax.random.uniform(
            rng_sy, (), minval=cfg.spawn_y_range[0], maxval=cfg.spawn_y_range[1]
        )
        spawn_xy = jnp.array([sx, sy], dtype=jnp.float32)

        gx = jax.random.uniform(
            rng_gx, (), minval=cfg.goal_x_range[0], maxval=cfg.goal_x_range[1]
        )
        gy = jax.random.uniform(
            rng_gy, (), minval=cfg.goal_y_range[0], maxval=cfg.goal_y_range[1]
        )
        goal_xy = _enforce_min_xy_displacement(
            spawn_xy=spawn_xy,
            goal_xy=jnp.array([gx, gy], dtype=jnp.float32),
            min_disp=cfg.min_displacement,
            workspace_center=(0.47, 0.0),
            fallback_disp=max(cfg.min_displacement + 0.02, 0.14),
        )

        identity_quat = jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
        identity_mat = jnp.eye(3, dtype=jnp.float32)
        obj_pos = jnp.array(
            [spawn_xy[0], spawn_xy[1], cfg.disc_half_height], dtype=jnp.float32
        )
        goal_pos = jnp.array(
            [goal_xy[0], goal_xy[1], cfg.disc_half_height], dtype=jnp.float32
        )

        data = self._write_free_body_and_mocap(
            base_data, obj_pos, identity_quat, goal_pos, identity_quat
        )
        # Non-rotating tracking frame (goal_pos, eye3) due to axial symmetry.
        goal_keypoints = self._pack_single_entity_keypoints(
            goal_pos, identity_mat
        )
        return data, goal_keypoints

    def _extract_entities(self, data: mjx.Data) -> Tuple[jax.Array, jax.Array]:
        obj_pos = data.xpos[self._obj_body_id]
        identity_mat = jnp.eye(3, dtype=jnp.float32)
        return (
            self._pack_single_entity_pos(obj_pos),
            self._pack_single_entity_keypoints(obj_pos, identity_mat),
        )


# =============================================================================
# Task #4: PushLongBarPose (★★★)
# =============================================================================

_PUSH_LONG_BAR_XML = f"""<mujoco model="panda push long bar pose">
  <include file="mjx_scene.xml"/>

  <worldbody>
    <body name="bar" pos="0.44 0.0 0.018">
      <freejoint name="bar_joint"/>
      <geom name="bar" type="box" size="0.08 0.018 0.018" mass="0.18"
            condim="3" friction="0.55 0.02 0.002" rgba="0.20 0.50 0.90 1"
            contype="3" conaffinity="3" solref="0.01 1"/>
      <geom name="bar_tip" type="box" density="0" pos="0.068 0 0.0182" size="0.010 0.014 0.0006"
            rgba="0.98 0.88 0.20 1" contype="0" conaffinity="0"/>
    </body>
    <body mocap="true" name="mocap_target" pos="0.54 0.06 0.018">
      <geom type="box" size="0.08 0.018 0.018" rgba="0.20 0.50 0.90 0.25"
            contype="0" conaffinity="0"/>
      <geom type="box" pos="0.068 0 0.0182" size="0.010 0.014 0.0006"
            rgba="0.98 0.88 0.20 0.35" contype="0" conaffinity="0"/>
    </body>
  </worldbody>

  <keyframe>
    <key name="home"
      qpos="{_PANDA_HOME_QPOS} 0.44 0.0 0.018 1 0 0 0"
      ctrl="{_PANDA_HOME_CTRL}"/>
  </keyframe>
</mujoco>
"""


@dataclass(frozen=True)
class PushLongBarPoseConfig:
    """Task geometry and randomization parameters (reward stays strictly frozen)."""

    episode_length: int = 200
    spawn_x_range: Tuple[float, float] = (0.38, 0.50)
    spawn_y_range: Tuple[float, float] = (-0.12, 0.12)
    goal_x_range: Tuple[float, float] = (0.38, 0.56)
    goal_y_range: Tuple[float, float] = (-0.14, 0.14)
    min_displacement: float = 0.12
    min_yaw_delta: float = float(np.pi / 6.0)  # 30 deg minimum yaw change
    yaw_limit: float = float(np.pi / 2.0)
    bar_half_height: float = 0.018
    action_scale: float = 0.04
    impl: str = "auto"
    naconmax: int = 24 * 1024
    naccdmax: int = 24 * 1024
    njmax: int = 128


class PushLongBarPose(_SingleFreeObjectPushEnv):
    """Task #4 (★★★, M=1): Push a long rectangular bar to a 2D position + yaw pose."""

    task_name = "PushLongBarPose"
    est_difficulty = 3

    def __init__(
        self,
        task_config: Optional[PushLongBarPoseConfig] = None,
        impl: str = "auto",
        naconmax: Optional[int] = None,
        naccdmax: Optional[int] = None,
    ):
        cfg = task_config or PushLongBarPoseConfig()
        effective_impl = (
            cfg.impl if (impl == "auto" and cfg.impl != "auto") else impl
        )
        self.task_config = cfg
        super().__init__(
            xml_string=_PUSH_LONG_BAR_XML,
            keyframe_name="home",
            xml_path="<custom:push_long_bar_pose>",
            episode_length=cfg.episode_length,
            action_scale=cfg.action_scale,
            impl=effective_impl,
            naconmax=(cfg.naconmax if naconmax is None else int(naconmax)),
            naccdmax=(cfg.naccdmax if naccdmax is None else int(naccdmax)),
            njmax=cfg.njmax,
        )
        self._init_single_free_body("bar")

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
            rng_syaw, (), minval=-cfg.yaw_limit, maxval=cfg.yaw_limit
        )
        spawn_xy = jnp.array([sx, sy], dtype=jnp.float32)

        gx = jax.random.uniform(
            rng_gx, (), minval=cfg.goal_x_range[0], maxval=cfg.goal_x_range[1]
        )
        gy = jax.random.uniform(
            rng_gy, (), minval=cfg.goal_y_range[0], maxval=cfg.goal_y_range[1]
        )
        gyaw_raw = jax.random.uniform(
            rng_gyaw, (), minval=-cfg.yaw_limit, maxval=cfg.yaw_limit
        )

        # Guarantee at least min_yaw_delta rotation within [-yaw_limit, yaw_limit]
        # AND min_displacement translation so init_kp > 0.04 m and off-center
        # pivot pushing is always exercised.
        fallback_gyaw = jnp.where(
            syaw >= 0.0,
            syaw - jnp.asarray(np.pi / 3.0, dtype=jnp.float32),
            syaw + jnp.asarray(np.pi / 3.0, dtype=jnp.float32),
        )
        gyaw = jnp.where(
            jnp.abs(gyaw_raw - syaw) < cfg.min_yaw_delta,
            fallback_gyaw,
            gyaw_raw,
        )
        goal_xy = _enforce_min_xy_displacement(
            spawn_xy=spawn_xy,
            goal_xy=jnp.array([gx, gy], dtype=jnp.float32),
            min_disp=cfg.min_displacement,
            workspace_center=(0.47, 0.0),
            fallback_disp=max(cfg.min_displacement + 0.01, 0.13),
        )

        obj_pos = jnp.array(
            [spawn_xy[0], spawn_xy[1], cfg.bar_half_height], dtype=jnp.float32
        )
        obj_quat = yaw_to_quat(syaw)
        goal_pos = jnp.array(
            [goal_xy[0], goal_xy[1], cfg.bar_half_height], dtype=jnp.float32
        )
        goal_quat = yaw_to_quat(gyaw)
        goal_mat = quat_to_mat(goal_quat, xp=jnp)

        data = self._write_free_body_and_mocap(
            base_data, obj_pos, obj_quat, goal_pos, goal_quat
        )
        goal_keypoints = self._pack_single_entity_keypoints(goal_pos, goal_mat)
        return data, goal_keypoints


# =============================================================================
# Task #5: PushCubeAroundWall (★★★)
# =============================================================================

_PUSH_CUBE_AROUND_WALL_XML = f"""<mujoco model="panda push cube around wall">
  <include file="mjx_scene.xml"/>

  <worldbody>
    <!-- Solid tabletop dividing wall along x at y=0 (x in [0.37, 0.55], z in [0, 0.08]) -->
    <body name="dividing_wall" pos="0.46 0.0 0.04">
      <geom name="wall_geom" type="box" size="0.09 0.012 0.04"
            rgba="0.45 0.36 0.28 1" contype="2" conaffinity="3" solref="0.01 1"/>
    </body>

    <body name="box" pos="0.45 -0.11 0.03">
      <freejoint name="box_joint"/>
      <geom name="box" type="box" size="0.02 0.02 0.03" condim="3"
            friction="0.6 0.02 0.002" rgba="0.1 0.85 0.2 1"
            contype="3" conaffinity="3" solref="0.01 1"/>
    </body>
    <body mocap="true" name="mocap_target" pos="0.45 0.11 0.03">
      <geom type="box" size="0.02 0.02 0.03" rgba="0.1 0.85 0.2 0.25"
            contype="0" conaffinity="0"/>
    </body>
  </worldbody>

  <keyframe>
    <key name="home"
      qpos="{_PANDA_HOME_QPOS} 0.45 -0.11 0.03 1 0 0 0"
      ctrl="{_PANDA_HOME_CTRL}"/>
  </keyframe>
</mujoco>
"""


@dataclass(frozen=True)
class PushCubeAroundWallConfig:
    """Task geometry and randomization parameters (reward stays strictly frozen)."""

    episode_length: int = 200
    spawn_x_range: Tuple[float, float] = (0.40, 0.50)
    spawn_y_range: Tuple[float, float] = (-0.14, -0.09)
    goal_x_range: Tuple[float, float] = (0.40, 0.50)
    goal_y_range: Tuple[float, float] = (0.09, 0.14)
    cube_half_height: float = 0.03
    action_scale: float = 0.04
    impl: str = "auto"
    naconmax: int = 24 * 1024
    naccdmax: int = 24 * 1024
    njmax: int = 128


class PushCubeAroundWall(_SingleFreeObjectPushEnv):
    """Task #5 (★★★, M=1): Push a cube around a fixed dividing wall to the far side."""

    task_name = "PushCubeAroundWall"
    est_difficulty = 3

    def __init__(
        self,
        task_config: Optional[PushCubeAroundWallConfig] = None,
        impl: str = "auto",
        naconmax: Optional[int] = None,
        naccdmax: Optional[int] = None,
    ):
        cfg = task_config or PushCubeAroundWallConfig()
        effective_impl = (
            cfg.impl if (impl == "auto" and cfg.impl != "auto") else impl
        )
        self.task_config = cfg
        super().__init__(
            xml_string=_PUSH_CUBE_AROUND_WALL_XML,
            keyframe_name="home",
            xml_path="<custom:push_cube_around_wall>",
            episode_length=cfg.episode_length,
            action_scale=cfg.action_scale,
            impl=effective_impl,
            naconmax=(cfg.naconmax if naconmax is None else int(naconmax)),
            naccdmax=(cfg.naccdmax if naccdmax is None else int(naccdmax)),
            njmax=cfg.njmax,
        )
        self._init_single_free_body("box")

    def _sample_task_reset(
        self, rng: jax.Array, base_data: mjx.Data
    ) -> Tuple[mjx.Data, jax.Array]:
        cfg = self.task_config
        rng_sx, rng_sy, rng_gx, rng_gy = jax.random.split(rng, 4)

        sx = jax.random.uniform(
            rng_sx, (), minval=cfg.spawn_x_range[0], maxval=cfg.spawn_x_range[1]
        )
        sy = jax.random.uniform(
            rng_sy, (), minval=cfg.spawn_y_range[0], maxval=cfg.spawn_y_range[1]
        )
        gx = jax.random.uniform(
            rng_gx, (), minval=cfg.goal_x_range[0], maxval=cfg.goal_x_range[1]
        )
        gy = jax.random.uniform(
            rng_gy, (), minval=cfg.goal_y_range[0], maxval=cfg.goal_y_range[1]
        )

        identity_quat = jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
        identity_mat = jnp.eye(3, dtype=jnp.float32)
        obj_pos = jnp.array([sx, sy, cfg.cube_half_height], dtype=jnp.float32)
        goal_pos = jnp.array([gx, gy, cfg.cube_half_height], dtype=jnp.float32)

        data = self._write_free_body_and_mocap(
            base_data, obj_pos, identity_quat, goal_pos, identity_quat
        )
        goal_keypoints = self._pack_single_entity_keypoints(
            goal_pos, identity_mat
        )
        return data, goal_keypoints


# =============================================================================
# Task #6: PushCubeThroughMaze (★★★★)
# =============================================================================

# 2-turn S-corridor layout (all clear widths >= 0.12 m so gripper + 4 cm cube pass freely):
#   - Outer side rails at x = 0.29 and x = 0.68 plus end caps at y = +-0.20 fully enclose
#     the maze (inner span x in [0.30, 0.67], y in [-0.19, 0.19]), so there is no exterior
#     detour: the only push route is the S-corridor.
#   - Staggered Wall 1 at y = -0.07, x in [0.30, 0.51] -> 0.16 m right opening at x in [0.51, 0.67].
#   - Staggered Wall 2 at y = +0.07, x in [0.43, 0.67] -> 0.13 m left opening at x in [0.30, 0.43].
#   - Middle lane between y = -0.06 and y = +0.06 -> 0.12 m corridor width.
#   The wider right opening leaves room for the gripper on the +x side of the cube when
#   it turns from the right opening into the middle lane.
_PUSH_CUBE_MAZE_XML = f"""<mujoco model="panda push cube through maze">
  <include file="mjx_scene.xml"/>

  <worldbody>
    <body name="maze_walls" pos="0 0 0">
      <geom name="maze_outer_near" type="box" pos="0.29 0.0 0.035" size="0.010 0.20 0.035"
            rgba="0.40 0.34 0.28 1" contype="2" conaffinity="3" solref="0.01 1"/>
      <geom name="maze_outer_far" type="box" pos="0.68 0.0 0.035" size="0.010 0.20 0.035"
            rgba="0.40 0.34 0.28 1" contype="2" conaffinity="3" solref="0.01 1"/>
      <geom name="maze_end_cap_neg" type="box" pos="0.485 -0.20 0.035" size="0.205 0.010 0.035"
            rgba="0.40 0.34 0.28 1" contype="2" conaffinity="3" solref="0.01 1"/>
      <geom name="maze_end_cap_pos" type="box" pos="0.485 0.20 0.035" size="0.205 0.010 0.035"
            rgba="0.40 0.34 0.28 1" contype="2" conaffinity="3" solref="0.01 1"/>
      <geom name="maze_baffle_1" type="box" pos="0.405 -0.07 0.035" size="0.105 0.010 0.035"
            rgba="0.52 0.42 0.32 1" contype="2" conaffinity="3" solref="0.01 1"/>
      <geom name="maze_baffle_2" type="box" pos="0.55 0.07 0.035" size="0.120 0.010 0.035"
            rgba="0.52 0.42 0.32 1" contype="2" conaffinity="3" solref="0.01 1"/>
    </body>

    <body name="box" pos="0.46 -0.135 0.03">
      <freejoint name="box_joint"/>
      <geom name="box" type="box" size="0.02 0.02 0.03" condim="3"
            friction="0.6 0.02 0.002" rgba="0.1 0.85 0.2 1"
            contype="3" conaffinity="3" solref="0.01 1"/>
    </body>
    <body mocap="true" name="mocap_target" pos="0.365 0.135 0.03">
      <geom type="box" size="0.02 0.02 0.03" rgba="0.1 0.85 0.2 0.25"
            contype="0" conaffinity="0"/>
    </body>
  </worldbody>

  <keyframe>
    <key name="home"
      qpos="{_PANDA_HOME_QPOS} 0.46 -0.135 0.03 1 0 0 0"
      ctrl="{_PANDA_HOME_CTRL}"/>
  </keyframe>
</mujoco>
"""


@dataclass(frozen=True)
class PushCubeThroughMazeConfig:
    """Task geometry and randomization parameters (reward stays strictly frozen)."""

    # Frozen 200-step episode horizon (same as every task). Spawn sits just left of
    # the Wall 1 opening and the goal just past the Wall 2 opening, so the S-route
    # (+x, +y through the right opening, -x along the middle lane, +y through the left
    # opening) is ~0.6 m of pushing while the straight line is blocked by Wall 1.
    episode_length: int = 200
    spawn_x_range: Tuple[float, float] = (0.43, 0.49)
    spawn_y_range: Tuple[float, float] = (-0.15, -0.12)
    goal_x_range: Tuple[float, float] = (0.335, 0.395)
    goal_y_range: Tuple[float, float] = (0.12, 0.15)
    cube_half_height: float = 0.03
    action_scale: float = 0.04
    impl: str = "auto"
    naconmax: int = 24 * 1024
    naccdmax: int = 24 * 1024
    njmax: int = 128


class PushCubeThroughMaze(_SingleFreeObjectPushEnv):
    """Task #6 (★★★★, M=1): Navigate a cube through a 2-turn staggered corridor."""

    task_name = "PushCubeThroughMaze"
    est_difficulty = 4

    def __init__(
        self,
        task_config: Optional[PushCubeThroughMazeConfig] = None,
        impl: str = "auto",
        naconmax: Optional[int] = None,
        naccdmax: Optional[int] = None,
    ):
        cfg = task_config or PushCubeThroughMazeConfig()
        effective_impl = (
            cfg.impl if (impl == "auto" and cfg.impl != "auto") else impl
        )
        self.task_config = cfg
        super().__init__(
            xml_string=_PUSH_CUBE_MAZE_XML,
            keyframe_name="home",
            xml_path="<custom:push_cube_through_maze>",
            episode_length=cfg.episode_length,
            action_scale=cfg.action_scale,
            impl=effective_impl,
            naconmax=(cfg.naconmax if naconmax is None else int(naconmax)),
            naccdmax=(cfg.naccdmax if naccdmax is None else int(naccdmax)),
            njmax=cfg.njmax,
        )
        self._init_single_free_body("box")

    def _sample_task_reset(
        self, rng: jax.Array, base_data: mjx.Data
    ) -> Tuple[mjx.Data, jax.Array]:
        cfg = self.task_config
        rng_sx, rng_sy, rng_gx, rng_gy = jax.random.split(rng, 4)

        sx = jax.random.uniform(
            rng_sx, (), minval=cfg.spawn_x_range[0], maxval=cfg.spawn_x_range[1]
        )
        sy = jax.random.uniform(
            rng_sy, (), minval=cfg.spawn_y_range[0], maxval=cfg.spawn_y_range[1]
        )
        gx = jax.random.uniform(
            rng_gx, (), minval=cfg.goal_x_range[0], maxval=cfg.goal_x_range[1]
        )
        gy = jax.random.uniform(
            rng_gy, (), minval=cfg.goal_y_range[0], maxval=cfg.goal_y_range[1]
        )

        identity_quat = jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
        identity_mat = jnp.eye(3, dtype=jnp.float32)
        obj_pos = jnp.array([sx, sy, cfg.cube_half_height], dtype=jnp.float32)
        goal_pos = jnp.array([gx, gy, cfg.cube_half_height], dtype=jnp.float32)

        data = self._write_free_body_and_mocap(
            base_data, obj_pos, identity_quat, goal_pos, identity_quat
        )
        goal_keypoints = self._pack_single_entity_keypoints(
            goal_pos, identity_mat
        )
        return data, goal_keypoints


# =============================================================================
# Task #7: RollCylinderToZone (★★★)
# =============================================================================

_ROLL_CYLINDER_XML = f"""<mujoco model="panda roll cylinder to zone">
  <include file="mjx_scene.xml"/>

  <worldbody>
    <!-- Smooth cylinder lying horizontally (axis along Y) so it rolls cleanly along X.
         Rolling friction 0.002 makes a released roller coast ~10 cm from 0.3 m/s and
         then settle (rather than coasting indefinitely). -->
    <body name="cylinder" pos="0.37 0.0 0.025">
      <freejoint name="cylinder_joint"/>
      <geom name="cylinder" type="cylinder" size="0.025 0.04" euler="1.5708 0 0"
            mass="0.10" condim="6" friction="0.7 0.005 0.002"
            rgba="0.15 0.65 0.90 1" contype="3" conaffinity="3" solref="0.01 1"/>
    </body>
    <body mocap="true" name="mocap_target" pos="0.56 0.0 0.025">
      <geom type="cylinder" size="0.025 0.04" euler="1.5708 0 0"
            rgba="0.15 0.65 0.90 0.25" contype="0" conaffinity="0"/>
    </body>
  </worldbody>

  <keyframe>
    <key name="home"
      qpos="{_PANDA_HOME_QPOS} 0.37 0.0 0.025 1 0 0 0"
      ctrl="{_PANDA_HOME_CTRL}"/>
  </keyframe>
</mujoco>
"""


@dataclass(frozen=True)
class RollCylinderToZoneConfig:
    """Task geometry and randomization parameters (reward stays strictly frozen)."""

    episode_length: int = 200
    spawn_x_range: Tuple[float, float] = (0.34, 0.40)
    spawn_y_range: Tuple[float, float] = (-0.08, 0.08)
    roll_distance_range: Tuple[float, float] = (0.16, 0.22)
    goal_y_jitter: float = 0.02
    cylinder_radius: float = 0.025
    action_scale: float = 0.04
    impl: str = "auto"
    naconmax: int = 24 * 1024
    naccdmax: int = 24 * 1024
    njmax: int = 128


class RollCylinderToZone(_SingleFreeObjectPushEnv):
    """Task #7 (★★★, M=1): Gently roll a lying cylinder so it settles at a target zone.

    Note on rotational symmetry (zero reward modification):
        As an axisymmetric cylinder of radius 2.5 cm rolls 16–22 cm, its roll
        angle around its cylinder axis turns ~360°–500° depending on micro-slip.
        Evaluating body-fixed keypoints using ``data.xmat`` would penalize this
        unobservable roll phase even when the cylinder is centered at the goal.
        To respect pure geometric roll symmetry under the frozen Method A reward,
        this task uses a non-rotating translational tracking frame ``(pos, eye3)``
        for both ``_extract_entities`` and ``_sample_task_reset``.
    """

    task_name = "RollCylinderToZone"
    est_difficulty = 3

    def __init__(
        self,
        task_config: Optional[RollCylinderToZoneConfig] = None,
        impl: str = "auto",
        naconmax: Optional[int] = None,
        naccdmax: Optional[int] = None,
    ):
        cfg = task_config or RollCylinderToZoneConfig()
        effective_impl = (
            cfg.impl if (impl == "auto" and cfg.impl != "auto") else impl
        )
        self.task_config = cfg
        super().__init__(
            xml_string=_ROLL_CYLINDER_XML,
            keyframe_name="home",
            xml_path="<custom:roll_cylinder_to_zone>",
            episode_length=cfg.episode_length,
            action_scale=cfg.action_scale,
            impl=effective_impl,
            naconmax=(cfg.naconmax if naconmax is None else int(naconmax)),
            naccdmax=(cfg.naccdmax if naccdmax is None else int(naccdmax)),
            njmax=cfg.njmax,
        )
        self._init_single_free_body("cylinder")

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
            rng_dx,
            (),
            minval=cfg.roll_distance_range[0],
            maxval=cfg.roll_distance_range[1],
        )
        dy = jax.random.uniform(
            rng_dy, (), minval=-cfg.goal_y_jitter, maxval=cfg.goal_y_jitter
        )

        identity_quat = jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
        identity_mat = jnp.eye(3, dtype=jnp.float32)
        obj_pos = jnp.array([sx, sy, cfg.cylinder_radius], dtype=jnp.float32)
        goal_pos = jnp.array(
            [sx + dx, sy + dy, cfg.cylinder_radius], dtype=jnp.float32
        )

        data = self._write_free_body_and_mocap(
            base_data, obj_pos, identity_quat, goal_pos, identity_quat
        )
        # Non-rotating tracking frame (goal_pos, eye3) due to roll-axis symmetry.
        goal_keypoints = self._pack_single_entity_keypoints(
            goal_pos, identity_mat
        )
        return data, goal_keypoints

    def _extract_entities(self, data: mjx.Data) -> Tuple[jax.Array, jax.Array]:
        obj_pos = data.xpos[self._obj_body_id]
        identity_mat = jnp.eye(3, dtype=jnp.float32)
        return (
            self._pack_single_entity_pos(obj_pos),
            self._pack_single_entity_keypoints(obj_pos, identity_mat),
        )


# =============================================================================
# Task #8: RollSphereIntoPocket (★★★★)
# =============================================================================

# Shallow recessed pocket centered at (0.56, 0.0) formed by 4 low rounded curb rails:
#   - Rail radius 0.006 m (height 0.012 m), centered at +-0.040 m -> 0.068 m clear opening.
#   - A resting sphere (radius 0.024 m) touching a rail has its center 0.024 m inside the
#     rail axis, so it settles anywhere within +-0.016 m of the pocket center (worst-case
#     corner distance 0.0226 m < 0.03 m success tolerance): every settled-inside state
#     counts as solved, while a sphere perched on/outside a rail does not.
_POCKET_RAIL = 0.040
_ROLL_SPHERE_POCKET_XML = f"""<mujoco model="panda roll sphere into pocket">
  <include file="mjx_scene.xml"/>

  <worldbody>
    <body name="pocket_curbs" pos="0.56 0.0 0.0">
      <geom name="curb_near" type="capsule" fromto="-{_POCKET_RAIL} -{_POCKET_RAIL} 0.006 -{_POCKET_RAIL} {_POCKET_RAIL} 0.006"
            size="0.006" rgba="0.45 0.36 0.28 1" contype="2" conaffinity="3" solref="0.01 1"/>
      <geom name="curb_far" type="capsule" fromto="{_POCKET_RAIL} -{_POCKET_RAIL} 0.006 {_POCKET_RAIL} {_POCKET_RAIL} 0.006"
            size="0.006" rgba="0.45 0.36 0.28 1" contype="2" conaffinity="3" solref="0.01 1"/>
      <geom name="curb_left" type="capsule" fromto="-{_POCKET_RAIL} -{_POCKET_RAIL} 0.006 {_POCKET_RAIL} -{_POCKET_RAIL} 0.006"
            size="0.006" rgba="0.45 0.36 0.28 1" contype="2" conaffinity="3" solref="0.01 1"/>
      <geom name="curb_right" type="capsule" fromto="-{_POCKET_RAIL} {_POCKET_RAIL} 0.006 {_POCKET_RAIL} {_POCKET_RAIL} 0.006"
            size="0.006" rgba="0.45 0.36 0.28 1" contype="2" conaffinity="3" solref="0.01 1"/>
    </body>

    <body name="sphere" pos="0.37 0.0 0.024">
      <freejoint name="sphere_joint"/>
      <geom name="sphere" type="sphere" size="0.024" mass="0.08"
            condim="6" friction="0.6 0.005 0.002"
            rgba="0.90 0.20 0.25 1" contype="3" conaffinity="3" solref="0.01 1"/>
    </body>
    <body mocap="true" name="mocap_target" pos="0.56 0.0 0.024">
      <geom type="sphere" size="0.024" rgba="0.90 0.20 0.25 0.25"
            contype="0" conaffinity="0"/>
    </body>
  </worldbody>

  <keyframe>
    <key name="home"
      qpos="{_PANDA_HOME_QPOS} 0.37 0.0 0.024 1 0 0 0"
      ctrl="{_PANDA_HOME_CTRL}"/>
  </keyframe>
</mujoco>
"""


@dataclass(frozen=True)
class RollSphereIntoPocketConfig:
    """Task geometry and randomization parameters (reward stays strictly frozen)."""

    episode_length: int = 200
    spawn_x_range: Tuple[float, float] = (0.34, 0.40)
    spawn_y_range: Tuple[float, float] = (-0.08, 0.08)
    pocket_center_xy: Tuple[float, float] = (0.56, 0.0)
    sphere_radius: float = 0.024
    action_scale: float = 0.04
    impl: str = "auto"
    naconmax: int = 24 * 1024
    naccdmax: int = 24 * 1024
    njmax: int = 128


class RollSphereIntoPocket(_SingleFreeObjectPushEnv):
    """Task #8 (★★★★, M=1): Nudge a sphere into a shallow 4-curb recessed pocket.

    Note on spherical symmetry (zero reward modification):
        A homogeneous sphere is SO(3)-symmetric; its roll orientation after
        rolling 16–22 cm into the pocket is arbitrary and physically irrelevant.
        To respect spherical symmetry under the frozen Method A reward, this task
        uses a non-rotating translational tracking frame ``(pos, eye3)`` in both
        ``_extract_entities`` and ``_sample_task_reset``.
    """

    task_name = "RollSphereIntoPocket"
    est_difficulty = 4

    def __init__(
        self,
        task_config: Optional[RollSphereIntoPocketConfig] = None,
        impl: str = "auto",
        naconmax: Optional[int] = None,
        naccdmax: Optional[int] = None,
    ):
        cfg = task_config or RollSphereIntoPocketConfig()
        effective_impl = (
            cfg.impl if (impl == "auto" and cfg.impl != "auto") else impl
        )
        self.task_config = cfg
        super().__init__(
            xml_string=_ROLL_SPHERE_POCKET_XML,
            keyframe_name="home",
            xml_path="<custom:roll_sphere_into_pocket>",
            episode_length=cfg.episode_length,
            action_scale=cfg.action_scale,
            impl=effective_impl,
            naconmax=(cfg.naconmax if naconmax is None else int(naconmax)),
            naccdmax=(cfg.naccdmax if naccdmax is None else int(naccdmax)),
            njmax=cfg.njmax,
        )
        self._init_single_free_body("sphere")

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

        identity_quat = jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
        identity_mat = jnp.eye(3, dtype=jnp.float32)
        obj_pos = jnp.array([sx, sy, cfg.sphere_radius], dtype=jnp.float32)
        goal_pos = jnp.array(
            [
                cfg.pocket_center_xy[0],
                cfg.pocket_center_xy[1],
                cfg.sphere_radius,
            ],
            dtype=jnp.float32,
        )

        data = self._write_free_body_and_mocap(
            base_data, obj_pos, identity_quat, goal_pos, identity_quat
        )
        # Non-rotating tracking frame (goal_pos, eye3) due to spherical symmetry.
        goal_keypoints = self._pack_single_entity_keypoints(
            goal_pos, identity_mat
        )
        return data, goal_keypoints

    def _extract_entities(self, data: mjx.Data) -> Tuple[jax.Array, jax.Array]:
        obj_pos = data.xpos[self._obj_body_id]
        identity_mat = jnp.eye(3, dtype=jnp.float32)
        return (
            self._pack_single_entity_pos(obj_pos),
            self._pack_single_entity_keypoints(obj_pos, identity_mat),
        )


# =============================================================================
# Family Registry & Metadata Exports
# =============================================================================

FAMILY_TASKS: Dict[str, type] = {
    "PushCubeWide": PushCubeWide,
    "PushFlatDisc": PushFlatDisc,
    "PushLongBarPose": PushLongBarPose,
    "PushCubeAroundWall": PushCubeAroundWall,
    "PushCubeThroughMaze": PushCubeThroughMaze,
    "RollCylinderToZone": RollCylinderToZone,
    "RollSphereIntoPocket": RollSphereIntoPocket,
}

FAMILY_METADATA: Dict[str, Dict[str, Any]] = {
    "PushCubeWide": {
        "task_id": 2,
        "task_name": "PushCubeWide",
        "skill_family": "non_prehensile_push",
        "num_entities": 1,
        "est_difficulty": 2,
        "stars": "★★",
        "description": "Push a cube from a random workspace spawn to a random 2D position + yaw.",
    },
    "PushFlatDisc": {
        "task_id": 3,
        "task_name": "PushFlatDisc",
        "skill_family": "non_prehensile_push",
        "num_entities": 1,
        "est_difficulty": 2,
        "stars": "★★",
        "description": "Slide a thin, low-profile puck (hard to pinch) across the table to a target pose.",
    },
    "PushLongBarPose": {
        "task_id": 4,
        "task_name": "PushLongBarPose",
        "skill_family": "non_prehensile_push",
        "num_entities": 1,
        "est_difficulty": 3,
        "stars": "★★★",
        "description": "Push a long rectangular bar to a target 2D position + yaw (requires off-center pivot pushing).",
    },
    "PushCubeAroundWall": {
        "task_id": 5,
        "task_name": "PushCubeAroundWall",
        "skill_family": "non_prehensile_push",
        "num_entities": 1,
        "est_difficulty": 3,
        "stars": "★★★",
        "description": "Push a cube around a fixed dividing wall to reach a goal on the opposite side.",
    },
    "PushCubeThroughMaze": {
        "task_id": 6,
        "task_name": "PushCubeThroughMaze",
        "skill_family": "non_prehensile_push",
        "num_entities": 1,
        "est_difficulty": 4,
        "stars": "★★★★",
        "description": "Navigate a cube through a 2-turn corridor formed by staggered static walls.",
    },
    "RollCylinderToZone": {
        "task_id": 7,
        "task_name": "RollCylinderToZone",
        "skill_family": "non_prehensile_push",
        "num_entities": 1,
        "est_difficulty": 3,
        "stars": "★★★",
        "description": "Gently roll a lying cylinder so it settles at a target pose without overshooting.",
    },
    "RollSphereIntoPocket": {
        "task_id": 8,
        "task_name": "RollSphereIntoPocket",
        "skill_family": "non_prehensile_push",
        "num_entities": 1,
        "est_difficulty": 4,
        "stars": "★★★★",
        "description": "Nudge a sphere into a shallow recessed pocket (4 low curb rails) so it stays settled inside.",
    },
}

__all__ = [
    "FAMILY_METADATA",
    "FAMILY_TASKS",
    "PushCubeAroundWall",
    "PushCubeAroundWallConfig",
    "PushCubeThroughMaze",
    "PushCubeThroughMazeConfig",
    "PushCubeWide",
    "PushCubeWideConfig",
    "PushFlatDisc",
    "PushFlatDiscConfig",
    "PushLongBarPose",
    "PushLongBarPoseConfig",
    "RollCylinderToZone",
    "RollCylinderToZoneConfig",
    "RollSphereIntoPocket",
    "RollSphereIntoPocketConfig",
]
