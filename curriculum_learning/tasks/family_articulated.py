"""Family 5: Articulated Mechanisms — Buttons, Sliders, Levers, Hinges & Dials.

Implements the 7 remaining tasks in Family 5 (`articulated_mechanisms`, M=1):
- #31 PressButton (★)
- #32 CloseDrawer (★)
- #33 SlideSwitchLinear (★★)
- #34 ToggleLever (★★)
- #36 LiftHingedLid (★★★)
- #37 OpenHingedDoor (★★★★)
- #38 TurnRotaryDial (★★★★)

(Task #35 `OpenDrawer` lives in `curriculum_learning.tasks.open_drawer`.)

Every task uses solid tabletop housings (`contype="2" conaffinity="1"`) and
moving articulated links (`contype="2" conaffinity="1"`), so housing and moving
links never jam each other while the Panda arm/hand (`contype="0" conaffinity="3"`)
collides solidly with both, and all tasks share the strictly frozen Method A
reward and unified 155-D observation vector.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import jax
import jax.numpy as jnp
from mujoco import mjx

from curriculum_learning.env_base import find_target_mocap_id
from curriculum_learning.rewards import quat_to_mat
from curriculum_learning.tasks.custom_panda_base import MethodACustomPandaEnv


# ---------------------------------------------------------------------------
# Kinematics helpers for articulated hinge mechanisms
# ---------------------------------------------------------------------------


def _axis_angle_to_quat(axis: jax.Array, angle: jax.Array) -> jax.Array:
    """Convert unit rotation `axis` (3,) and scalar `angle` (rad) to MuJoCo [w, x, y, z]."""
    half = 0.5 * jnp.asarray(angle, dtype=jnp.float32)
    u = jnp.asarray(axis, dtype=jnp.float32)
    u = u / jnp.sqrt(jnp.sum(u * u) + 1e-12)
    s = jnp.sin(half)
    c = jnp.cos(half)
    return jnp.array([c, u[0] * s, u[1] * s, u[2] * s], dtype=jnp.float32)


def _hinge_target_pose(
    pivot_world: jax.Array,
    site_local: jax.Array,
    axis: jax.Array,
    angle: jax.Array,
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Compute exact world `(site_pos, body_mat, body_quat)` for a hinge at `angle`."""
    quat = _axis_angle_to_quat(axis, angle)
    mat = quat_to_mat(quat, xp=jnp)
    pos = pivot_world + mat @ site_local
    return pos, mat, quat


# ---------------------------------------------------------------------------
# Task #31: PressButton (★, M=1)
# ---------------------------------------------------------------------------

_PRESS_BUTTON_XML = """<mujoco model="panda press button">
  <include file="mjx_scene.xml"/>

  <worldbody>
    <camera name="side" pos="0.50 1.25 0.50" xyaxes="-0.99 0.14 0.00 0.00 0.00 1.00"/>

    <!-- Solid tabletop button housing resting on the table (z in [0.00, 0.045]) -->
    <body name="button_housing" pos="0.50 0.0 0.04">
      <geom name="btn_base" type="box" pos="0 0 -0.03" size="0.085 0.085 0.01"
            rgba="0.35 0.36 0.40 1" contype="2" conaffinity="1" solref="0.01 1"/>
      <geom name="btn_wall_front" type="box" pos="-0.062 0 -0.0075" size="0.015 0.077 0.0125"
            rgba="0.28 0.29 0.33 1" contype="2" conaffinity="1" solref="0.01 1"/>
      <geom name="btn_wall_back" type="box" pos="0.062 0 -0.0075" size="0.015 0.077 0.0125"
            rgba="0.28 0.29 0.33 1" contype="2" conaffinity="1" solref="0.01 1"/>
      <geom name="btn_wall_left" type="box" pos="0 -0.062 -0.0075" size="0.047 0.015 0.0125"
            rgba="0.28 0.29 0.33 1" contype="2" conaffinity="1" solref="0.01 1"/>
      <geom name="btn_wall_right" type="box" pos="0 0.062 -0.0075" size="0.047 0.015 0.0125"
            rgba="0.28 0.29 0.33 1" contype="2" conaffinity="1" solref="0.01 1"/>
    </body>

    <!-- Prismatic green button cap (starts at z=0.10, travels 6 cm down along -z).
         A weak counterbalance spring (k=1 N/m, springref=-0.313 m) cancels the cap's
         gravity load (0.035 kg * 9.81 = 0.343 N) at mid-travel (residual <= 0.03 N), so
         joint friction alone holds the cap at ANY depth: it neither sinks on its own
         (no self-solving) nor pops back up once pressed (stays pressed, TASKS.md #31). -->
    <body name="button_cap" pos="0.50 0.0 0.10">
      <joint name="button_slide" type="slide" axis="0 0 -1" range="0.0 0.06"
             limited="true" damping="1.5" frictionloss="0.6" armature="0.05"
             stiffness="1.0" springref="-0.313"/>
      <geom name="button_plunger" type="box" pos="0 0 -0.02" size="0.020 0.020 0.008"
            rgba="0.22 0.24 0.26 1" contype="2" conaffinity="1" solref="0.01 1" mass="0.01"/>
      <geom name="button_top" type="box" pos="0 0 0" size="0.035 0.035 0.015"
            condim="3" friction="1.0 0.03 0.003" rgba="0.1 0.85 0.2 1"
            contype="2" conaffinity="1" solref="0.01 1" mass="0.025"/>
      <site name="button_site" pos="0 0 0" size="0.012" rgba="0.1 0.9 0.2 0.5"/>
    </body>

    <!-- Visual target marker showing depressed button cap target pose -->
    <body mocap="true" name="mocap_target" pos="0.50 0.0 0.048">
      <geom type="box" size="0.035 0.035 0.015" rgba="1 0.1 0.1 0.35"
            contype="0" conaffinity="0"/>
    </body>
  </worldbody>

  <keyframe>
    <key name="home"
      qpos="0 0.15 0 -1.85 0 2.0 -0.7853 0.04 0.04 0.0"
      ctrl="0 0.15 0 -1.85 0 2.0 -0.7853 0.04"/>
  </keyframe>
</mujoco>
"""


@dataclass(frozen=True)
class PressButtonConfig:
    """Task geometry and randomization parameters for PressButton."""

    episode_length: int = 200
    target_depth_range: Tuple[float, float] = (0.047, 0.058)
    arm_perturb_deg: float = 10.0
    action_scale: float = 0.04
    impl: str = "auto"
    naconmax: int = 24 * 1024
    naccdmax: int = 24 * 1024
    njmax: int = 128


class PressButton(MethodACustomPandaEnv):
    """Task #31 (★, M=1): Push a prismatic button straight down to its depressed target pose."""

    task_name = "PressButton"
    skill_family = "articulated_mechanisms"
    num_entities = 1
    est_difficulty = 1

    def __init__(
        self,
        task_config: Optional[PressButtonConfig] = None,
        impl: str = "auto",
        naconmax: Optional[int] = None,
        naccdmax: Optional[int] = None,
    ):
        cfg = task_config or PressButtonConfig()
        effective_impl = (
            cfg.impl if (impl == "auto" and cfg.impl != "auto") else impl
        )
        self.task_config = cfg

        super().__init__(
            xml_string=_PRESS_BUTTON_XML,
            keyframe_name="home",
            xml_path="<press_button_xml>",
            episode_length=cfg.episode_length,
            action_scale=cfg.action_scale,
            impl=effective_impl,
            naconmax=(cfg.naconmax if naconmax is None else int(naconmax)),
            naccdmax=(cfg.naccdmax if naccdmax is None else int(naccdmax)),
            njmax=cfg.njmax,
        )

        self._button_body_id = int(self._mj_model.body("button_cap").id)
        self._button_site_id = int(self._mj_model.site("button_site").id)
        self._button_qpos_adr = int(
            self._mj_model.jnt_qposadr[self._mj_model.joint("button_slide").id]
        )
        self._target_mocap_id = find_target_mocap_id(
            self._mj_model, candidates=("mocap_target",)
        )
        self._unpressed_pos = jnp.array([0.50, 0.0, 0.10], dtype=jnp.float32)

    def _sample_task_reset(
        self, rng: jax.Array, base_data: mjx.Data
    ) -> Tuple[mjx.Data, jax.Array]:
        cfg = self.task_config
        rng_depth, rng_arm = jax.random.split(rng, 2)

        target_depth = jax.random.uniform(
            rng_depth,
            (),
            minval=cfg.target_depth_range[0],
            maxval=cfg.target_depth_range[1],
        )
        target_pos = self._unpressed_pos + jnp.array(
            [0.0, 0.0, -target_depth], dtype=jnp.float32
        )
        target_quat = jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
        target_mat = jnp.eye(3, dtype=jnp.float32)

        eps = jnp.deg2rad(jnp.asarray(cfg.arm_perturb_deg, dtype=jnp.float32))
        perturb_arm = jax.random.uniform(
            rng_arm, (7,), minval=-eps, maxval=eps, dtype=jnp.float32
        )
        qpos = base_data.qpos.at[:7].set(self._init_q[:7] + perturb_arm)
        qpos = qpos.at[self._button_qpos_adr].set(0.0)
        ctrl = base_data.ctrl.at[:7].set(self._init_ctrl[:7] + perturb_arm)
        ctrl = jnp.clip(ctrl, self._lowers, self._uppers)

        replace_kwargs = {"qpos": qpos, "ctrl": ctrl}
        if self._target_mocap_id is not None:
            replace_kwargs["mocap_pos"] = base_data.mocap_pos.at[
                self._target_mocap_id
            ].set(target_pos)
            replace_kwargs["mocap_quat"] = base_data.mocap_quat.at[
                self._target_mocap_id
            ].set(target_quat)

        data = base_data.replace(**replace_kwargs)
        goal_keypoints = self._pack_single_entity_keypoints(target_pos, target_mat)
        return data, goal_keypoints

    def _extract_entities(self, data: mjx.Data) -> Tuple[jax.Array, jax.Array]:
        pos = data.site_xpos[self._button_site_id]
        mat = data.xmat[self._button_body_id]
        return (
            self._pack_single_entity_pos(pos),
            self._pack_single_entity_keypoints(pos, mat),
        )

    def _check_out_of_bounds(self, data: mjx.Data) -> jax.Array:
        pos = data.site_xpos[self._button_site_id]
        return jnp.any(jnp.abs(pos) > 1.2) | (pos[2] < 0.0)


# ---------------------------------------------------------------------------
# Task #32: CloseDrawer (★, M=1)
# ---------------------------------------------------------------------------

_CLOSE_DRAWER_XML = """<mujoco model="panda close drawer">
  <include file="mjx_scene.xml"/>

  <worldbody>
    <camera name="side" pos="0.50 1.25 0.50" xyaxes="-0.99 0.14 0.00 0.00 0.00 1.00"/>

    <!-- Enclosed static cabinet housing resting on the table (z in [0.00, 0.24]) -->
    <body name="cabinet_housing" pos="0.75 0 0.12">
      <geom name="cab_bottom" type="box" pos="0 0 -0.11" size="0.15 0.18 0.01"
            rgba="0.45 0.36 0.28 1" contype="2" conaffinity="1" solref="0.01 1"/>
      <geom name="cab_top" type="box" pos="0 0 0.11" size="0.15 0.18 0.01"
            rgba="0.45 0.36 0.28 1" contype="2" conaffinity="1" solref="0.01 1"/>
      <geom name="cab_left" type="box" pos="0 -0.17 0" size="0.15 0.01 0.10"
            rgba="0.40 0.32 0.25 1" contype="2" conaffinity="1" solref="0.01 1"/>
      <geom name="cab_right" type="box" pos="0 0.17 0" size="0.15 0.01 0.10"
            rgba="0.40 0.32 0.25 1" contype="2" conaffinity="1" solref="0.01 1"/>
      <geom name="cab_back" type="box" pos="0.14 0 0" size="0.01 0.18 0.10"
            rgba="0.38 0.30 0.23 1" contype="2" conaffinity="1" solref="0.01 1"/>
    </body>

    <!-- Sliding drawer body + standoff front handle facing -x toward the Panda arm -->
    <body name="drawer" pos="0.60 0 0.12">
      <joint name="drawer_slide" type="slide" axis="1 0 0" range="-0.26 0.0"
             limited="true" damping="2.0" frictionloss="0.4"/>
      <geom name="drawer_front" type="box" pos="0.01 0 0" size="0.01 0.155 0.095"
            rgba="0.65 0.55 0.44 1" contype="2" conaffinity="1" solref="0.01 1" mass="0.3"/>
      <geom name="drawer_bottom" type="box" pos="0.13 0 -0.085" size="0.12 0.15 0.01"
            rgba="0.58 0.48 0.38 1" contype="2" conaffinity="1" solref="0.01 1" mass="0.2"/>
      <geom name="drawer_left" type="box" pos="0.13 -0.145 -0.01" size="0.12 0.008 0.075"
            rgba="0.58 0.48 0.38 1" contype="2" conaffinity="1" solref="0.01 1" mass="0.1"/>
      <geom name="drawer_right" type="box" pos="0.13 0.145 -0.01" size="0.12 0.008 0.075"
            rgba="0.58 0.48 0.38 1" contype="2" conaffinity="1" solref="0.01 1" mass="0.1"/>
      <geom name="drawer_back" type="box" pos="0.245 0 -0.01" size="0.008 0.15 0.075"
            rgba="0.58 0.48 0.38 1" contype="2" conaffinity="1" solref="0.01 1" mass="0.1"/>

      <!-- Standoff posts + green handle bar at local x = -0.05 (world x = 0.55 when closed) -->
      <geom name="handle_post_l" type="box" pos="-0.025 -0.055 0" size="0.025 0.008 0.008"
            rgba="0.25 0.25 0.25 1" contype="2" conaffinity="1" solref="0.01 1" mass="0.02"/>
      <geom name="handle_post_r" type="box" pos="-0.025 0.055 0" size="0.025 0.008 0.008"
            rgba="0.25 0.25 0.25 1" contype="2" conaffinity="1" solref="0.01 1" mass="0.02"/>
      <geom name="drawer_handle" type="box" pos="-0.05 0 0" size="0.01 0.068 0.01"
            condim="3" friction="1.2 0.03 0.003" rgba="0.1 0.85 0.2 1"
            contype="2" conaffinity="1" solref="0.01 1" mass="0.05"/>
      <site name="drawer_handle_site" pos="-0.05 0 0" size="0.012" rgba="0.1 0.9 0.2 0.5"/>
    </body>

    <!-- Visual target marker showing closed drawer handle pose -->
    <body mocap="true" name="mocap_target" pos="0.55 0 0.12">
      <geom type="box" size="0.01 0.068 0.01" rgba="1 0.1 0.1 0.35"
            contype="0" conaffinity="0"/>
    </body>
  </worldbody>

  <!-- Raised/retracted home (EE ~ (0.47, 0, 0.45), gripper pointing down) in FRONT of the
       0.24 m cabinet: the shared (0.60, 0, 0.34) home sits directly above the cabinet top,
       so +/-10 deg arm jitter started ~6% of episodes with fingers 1-2 cm inside it. -->
  <keyframe>
    <key name="home"
      qpos="0 -0.30 0 -2.10 0 1.80 -0.7853 0.04 0.04 -0.18"
      ctrl="0 -0.30 0 -2.10 0 1.80 -0.7853 0.04"/>
  </keyframe>
</mujoco>
"""


@dataclass(frozen=True)
class CloseDrawerConfig:
    """Task geometry and randomization parameters for CloseDrawer."""

    episode_length: int = 200
    init_open_range: Tuple[float, float] = (-0.22, -0.14)
    arm_perturb_deg: float = 10.0
    action_scale: float = 0.04
    impl: str = "auto"
    naconmax: int = 24 * 1024
    naccdmax: int = 24 * 1024
    njmax: int = 128


class CloseDrawer(MethodACustomPandaEnv):
    """Task #32 (★, M=1): Push an already-open prismatic drawer cleanly shut."""

    task_name = "CloseDrawer"
    skill_family = "articulated_mechanisms"
    num_entities = 1
    est_difficulty = 1

    def __init__(
        self,
        task_config: Optional[CloseDrawerConfig] = None,
        impl: str = "auto",
        naconmax: Optional[int] = None,
        naccdmax: Optional[int] = None,
    ):
        cfg = task_config or CloseDrawerConfig()
        effective_impl = (
            cfg.impl if (impl == "auto" and cfg.impl != "auto") else impl
        )
        self.task_config = cfg

        super().__init__(
            xml_string=_CLOSE_DRAWER_XML,
            keyframe_name="home",
            xml_path="<close_drawer_tabletop_xml>",
            episode_length=cfg.episode_length,
            action_scale=cfg.action_scale,
            impl=effective_impl,
            naconmax=(cfg.naconmax if naconmax is None else int(naconmax)),
            naccdmax=(cfg.naccdmax if naccdmax is None else int(naccdmax)),
            njmax=cfg.njmax,
        )

        self._drawer_body_id = int(self._mj_model.body("drawer").id)
        self._handle_site_id = int(self._mj_model.site("drawer_handle_site").id)
        self._drawer_qpos_adr = int(
            self._mj_model.jnt_qposadr[self._mj_model.joint("drawer_slide").id]
        )
        self._target_mocap_id = find_target_mocap_id(
            self._mj_model, candidates=("mocap_target",)
        )
        self._closed_handle_pos = jnp.array([0.55, 0.0, 0.12], dtype=jnp.float32)

    def _sample_task_reset(
        self, rng: jax.Array, base_data: mjx.Data
    ) -> Tuple[mjx.Data, jax.Array]:
        cfg = self.task_config
        rng_open, rng_arm = jax.random.split(rng, 2)

        init_q = jax.random.uniform(
            rng_open,
            (),
            minval=cfg.init_open_range[0],
            maxval=cfg.init_open_range[1],
        )
        target_handle_pos = self._closed_handle_pos
        target_quat = jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
        target_mat = jnp.eye(3, dtype=jnp.float32)

        eps = jnp.deg2rad(jnp.asarray(cfg.arm_perturb_deg, dtype=jnp.float32))
        perturb_arm = jax.random.uniform(
            rng_arm, (7,), minval=-eps, maxval=eps, dtype=jnp.float32
        )
        qpos = base_data.qpos.at[:7].set(self._init_q[:7] + perturb_arm)
        qpos = qpos.at[self._drawer_qpos_adr].set(init_q)
        ctrl = base_data.ctrl.at[:7].set(self._init_ctrl[:7] + perturb_arm)
        ctrl = jnp.clip(ctrl, self._lowers, self._uppers)

        replace_kwargs = {"qpos": qpos, "ctrl": ctrl}
        if self._target_mocap_id is not None:
            replace_kwargs["mocap_pos"] = base_data.mocap_pos.at[
                self._target_mocap_id
            ].set(target_handle_pos)
            replace_kwargs["mocap_quat"] = base_data.mocap_quat.at[
                self._target_mocap_id
            ].set(target_quat)

        data = base_data.replace(**replace_kwargs)
        goal_keypoints = self._pack_single_entity_keypoints(
            target_handle_pos, target_mat
        )
        return data, goal_keypoints

    def _extract_entities(self, data: mjx.Data) -> Tuple[jax.Array, jax.Array]:
        handle_pos = data.site_xpos[self._handle_site_id]
        handle_mat = data.xmat[self._drawer_body_id]
        return (
            self._pack_single_entity_pos(handle_pos),
            self._pack_single_entity_keypoints(handle_pos, handle_mat),
        )

    def _check_out_of_bounds(self, data: mjx.Data) -> jax.Array:
        handle_pos = data.site_xpos[self._handle_site_id]
        return jnp.any(jnp.abs(handle_pos) > 1.2) | (handle_pos[2] < 0.0)


# ---------------------------------------------------------------------------
# Task #33: SlideSwitchLinear (★★, M=1)
# ---------------------------------------------------------------------------

_SLIDE_SWITCH_XML = """<mujoco model="panda slide switch linear">
  <include file="mjx_scene.xml"/>

  <worldbody>
    <camera name="side" pos="0.50 1.25 0.50" xyaxes="-0.99 0.14 0.00 0.00 0.00 1.00"/>

    <!-- Solid linear track housing resting on the table (z in [0.00, 0.05]) -->
    <body name="track_base" pos="0.50 0.0 0.02">
      <geom name="track_plate" type="box" pos="0 0 -0.01" size="0.055 0.165 0.01"
            rgba="0.34 0.35 0.39 1" contype="2" conaffinity="1" solref="0.01 1"/>
      <geom name="track_rail_front" type="box" pos="-0.036 0 0.01" size="0.014 0.155 0.01"
            rgba="0.26 0.27 0.31 1" contype="2" conaffinity="1" solref="0.01 1"/>
      <geom name="track_rail_back" type="box" pos="0.036 0 0.01" size="0.014 0.155 0.01"
            rgba="0.26 0.27 0.31 1" contype="2" conaffinity="1" solref="0.01 1"/>
      <geom name="track_end_neg" type="box" pos="0 -0.15 0.015" size="0.050 0.015 0.015"
            rgba="0.22 0.23 0.27 1" contype="2" conaffinity="1" solref="0.01 1"/>
      <geom name="track_end_pos" type="box" pos="0 0.15 0.015" size="0.050 0.015 0.015"
            rgba="0.22 0.23 0.27 1" contype="2" conaffinity="1" solref="0.01 1"/>
    </body>

    <!-- Sliding green knob along y-axis -->
    <body name="slider_knob" pos="0.50 0.0 0.055">
      <joint name="slider_slide" type="slide" axis="0 1 0" range="-0.115 0.115"
             limited="true" damping="1.5" frictionloss="0.3"/>
      <geom name="knob_stem" type="box" pos="0 0 -0.02" size="0.014 0.014 0.012"
            rgba="0.22 0.22 0.24 1" contype="2" conaffinity="1" solref="0.01 1" mass="0.03"/>
      <geom name="knob_cap" type="box" pos="0 0 0.012" size="0.022 0.018 0.022"
            condim="3" friction="1.2 0.03 0.003" rgba="0.1 0.85 0.2 1"
            contype="2" conaffinity="1" solref="0.01 1" mass="0.07"/>
      <site name="knob_site" pos="0 0 0.012" size="0.012" rgba="0.1 0.9 0.2 0.5"/>
    </body>

    <!-- Visual target marker showing target knob position along track -->
    <body mocap="true" name="mocap_target" pos="0.50 0.09 0.067">
      <geom type="box" size="0.022 0.018 0.022" rgba="1 0.1 0.1 0.35"
            contype="0" conaffinity="0"/>
    </body>
  </worldbody>

  <keyframe>
    <key name="home"
      qpos="0 0.15 0 -1.85 0 2.0 -0.7853 0.04 0.04 -0.09"
      ctrl="0 0.15 0 -1.85 0 2.0 -0.7853 0.04"/>
  </keyframe>
</mujoco>
"""


@dataclass(frozen=True)
class SlideSwitchLinearConfig:
    """Task geometry and randomization parameters for SlideSwitchLinear."""

    episode_length: int = 200
    init_y_range: Tuple[float, float] = (-0.11, -0.07)
    target_y_range: Tuple[float, float] = (0.06, 0.11)
    arm_perturb_deg: float = 10.0
    action_scale: float = 0.04
    impl: str = "auto"
    naconmax: int = 24 * 1024
    naccdmax: int = 24 * 1024
    njmax: int = 128


class SlideSwitchLinear(MethodACustomPandaEnv):
    """Task #33 (★★, M=1): Move a sliding knob along a linear track to a target position."""

    task_name = "SlideSwitchLinear"
    skill_family = "articulated_mechanisms"
    num_entities = 1
    est_difficulty = 2

    def __init__(
        self,
        task_config: Optional[SlideSwitchLinearConfig] = None,
        impl: str = "auto",
        naconmax: Optional[int] = None,
        naccdmax: Optional[int] = None,
    ):
        cfg = task_config or SlideSwitchLinearConfig()
        effective_impl = (
            cfg.impl if (impl == "auto" and cfg.impl != "auto") else impl
        )
        self.task_config = cfg

        super().__init__(
            xml_string=_SLIDE_SWITCH_XML,
            keyframe_name="home",
            xml_path="<slide_switch_linear_xml>",
            episode_length=cfg.episode_length,
            action_scale=cfg.action_scale,
            impl=effective_impl,
            naconmax=(cfg.naconmax if naconmax is None else int(naconmax)),
            naccdmax=(cfg.naccdmax if naccdmax is None else int(naccdmax)),
            njmax=cfg.njmax,
        )

        self._knob_body_id = int(self._mj_model.body("slider_knob").id)
        self._knob_site_id = int(self._mj_model.site("knob_site").id)
        self._slider_qpos_adr = int(
            self._mj_model.jnt_qposadr[self._mj_model.joint("slider_slide").id]
        )
        self._target_mocap_id = find_target_mocap_id(
            self._mj_model, candidates=("mocap_target",)
        )
        self._zero_knob_pos = jnp.array([0.50, 0.0, 0.067], dtype=jnp.float32)

    def _sample_task_reset(
        self, rng: jax.Array, base_data: mjx.Data
    ) -> Tuple[mjx.Data, jax.Array]:
        cfg = self.task_config
        rng_init, rng_tgt, rng_arm = jax.random.split(rng, 3)

        init_y = jax.random.uniform(
            rng_init, (), minval=cfg.init_y_range[0], maxval=cfg.init_y_range[1]
        )
        target_y = jax.random.uniform(
            rng_tgt, (), minval=cfg.target_y_range[0], maxval=cfg.target_y_range[1]
        )
        target_pos = self._zero_knob_pos + jnp.array(
            [0.0, target_y, 0.0], dtype=jnp.float32
        )
        target_quat = jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
        target_mat = jnp.eye(3, dtype=jnp.float32)

        eps = jnp.deg2rad(jnp.asarray(cfg.arm_perturb_deg, dtype=jnp.float32))
        perturb_arm = jax.random.uniform(
            rng_arm, (7,), minval=-eps, maxval=eps, dtype=jnp.float32
        )
        qpos = base_data.qpos.at[:7].set(self._init_q[:7] + perturb_arm)
        qpos = qpos.at[self._slider_qpos_adr].set(init_y)
        ctrl = base_data.ctrl.at[:7].set(self._init_ctrl[:7] + perturb_arm)
        ctrl = jnp.clip(ctrl, self._lowers, self._uppers)

        replace_kwargs = {"qpos": qpos, "ctrl": ctrl}
        if self._target_mocap_id is not None:
            replace_kwargs["mocap_pos"] = base_data.mocap_pos.at[
                self._target_mocap_id
            ].set(target_pos)
            replace_kwargs["mocap_quat"] = base_data.mocap_quat.at[
                self._target_mocap_id
            ].set(target_quat)

        data = base_data.replace(**replace_kwargs)
        goal_keypoints = self._pack_single_entity_keypoints(target_pos, target_mat)
        return data, goal_keypoints

    def _extract_entities(self, data: mjx.Data) -> Tuple[jax.Array, jax.Array]:
        pos = data.site_xpos[self._knob_site_id]
        mat = data.xmat[self._knob_body_id]
        return (
            self._pack_single_entity_pos(pos),
            self._pack_single_entity_keypoints(pos, mat),
        )

    def _check_out_of_bounds(self, data: mjx.Data) -> jax.Array:
        pos = data.site_xpos[self._knob_site_id]
        return jnp.any(jnp.abs(pos) > 1.2) | (pos[2] < 0.0)


# ---------------------------------------------------------------------------
# Task #34: ToggleLever (★★, M=1)
# ---------------------------------------------------------------------------

_TOGGLE_LEVER_XML = """<mujoco model="panda toggle lever">
  <include file="mjx_scene.xml"/>

  <worldbody>
    <camera name="side" pos="0.50 1.25 0.50" xyaxes="-0.99 0.14 0.00 0.00 0.00 1.00"/>

    <!-- Solid pedestal base supporting the lever hinge at (0.52, 0.0, 0.07) -->
    <body name="lever_base" pos="0.52 0.0 0.04">
      <geom name="base_plate" type="box" pos="0 0 -0.03" size="0.10 0.08 0.01"
            rgba="0.35 0.36 0.40 1" contype="2" conaffinity="1" solref="0.01 1"/>
      <geom name="cheek_left" type="box" pos="0 -0.032 0.015" size="0.055 0.012 0.035"
            rgba="0.28 0.29 0.33 1" contype="2" conaffinity="1" solref="0.01 1"/>
      <geom name="cheek_right" type="box" pos="0 0.032 0.015" size="0.055 0.012 0.035"
            rgba="0.28 0.29 0.33 1" contype="2" conaffinity="1" solref="0.01 1"/>
      <geom name="pivot_axle" type="capsule" fromto="0 -0.044 0.03 0 0.044 0.03" size="0.011"
            rgba="0.20 0.20 0.22 1" contype="2" conaffinity="1" solref="0.01 1"/>
    </body>

    <!-- Hinged lever arm (origin at hinge pivot, length 0.14 m with green ball handle).
         A torsional counterbalance spring (k = m*g*r*sin(45deg)/45deg = 0.0865 Nm/rad,
         springref=0) cancels the inverted-pendulum gravity torque exactly at +/-45 deg,
         so friction alone keeps the lever at its start / toggled pose (no creep). -->
    <body name="lever_arm" pos="0.52 0.0 0.07">
      <joint name="lever_hinge" type="hinge" pos="0 0 0" axis="0 1 0" range="-0.95 0.95"
             limited="true" damping="1.2" frictionloss="0.3" armature="0.002"
             stiffness="0.0865" springref="0.0"/>
      <geom name="lever_rod" type="capsule" fromto="0 0 0 0 0 0.14" size="0.011"
            rgba="0.55 0.57 0.60 1" contype="2" conaffinity="1" solref="0.01 1" mass="0.04"/>
      <geom name="lever_knob" type="sphere" pos="0 0 0.14" size="0.026"
            condim="3" friction="1.2 0.03 0.003" rgba="0.1 0.85 0.2 1"
            contype="2" conaffinity="1" solref="0.01 1" mass="0.05"/>
      <site name="lever_handle_site" pos="0 0 0.14" size="0.012" rgba="0.1 0.9 0.2 0.5"/>
    </body>

    <!-- Visual target marker showing target lever ball position (+45 deg) -->
    <body mocap="true" name="mocap_target" pos="0.619 0.0 0.169">
      <geom type="sphere" size="0.026" rgba="1 0.1 0.1 0.35"
            contype="0" conaffinity="0"/>
    </body>
  </worldbody>

  <keyframe>
    <key name="home"
      qpos="0 0.15 0 -1.85 0 2.0 -0.7853 0.04 0.04 -0.785"
      ctrl="0 0.15 0 -1.85 0 2.0 -0.7853 0.04"/>
  </keyframe>
</mujoco>
"""


@dataclass(frozen=True)
class ToggleLeverConfig:
    """Task geometry and randomization parameters for ToggleLever."""

    episode_length: int = 200
    init_angle_range: Tuple[float, float] = (-0.82, -0.75)
    target_angle_range: Tuple[float, float] = (0.75, 0.82)
    arm_perturb_deg: float = 10.0
    action_scale: float = 0.04
    impl: str = "auto"
    naconmax: int = 24 * 1024
    naccdmax: int = 24 * 1024
    njmax: int = 128


class ToggleLever(MethodACustomPandaEnv):
    """Task #34 (★★, M=1): Swing a hinged lever arm from -45 deg to +45 deg."""

    task_name = "ToggleLever"
    skill_family = "articulated_mechanisms"
    num_entities = 1
    est_difficulty = 2

    def __init__(
        self,
        task_config: Optional[ToggleLeverConfig] = None,
        impl: str = "auto",
        naconmax: Optional[int] = None,
        naccdmax: Optional[int] = None,
    ):
        cfg = task_config or ToggleLeverConfig()
        effective_impl = (
            cfg.impl if (impl == "auto" and cfg.impl != "auto") else impl
        )
        self.task_config = cfg

        super().__init__(
            xml_string=_TOGGLE_LEVER_XML,
            keyframe_name="home",
            xml_path="<toggle_lever_xml>",
            episode_length=cfg.episode_length,
            action_scale=cfg.action_scale,
            impl=effective_impl,
            naconmax=(cfg.naconmax if naconmax is None else int(naconmax)),
            naccdmax=(cfg.naccdmax if naccdmax is None else int(naccdmax)),
            njmax=cfg.njmax,
        )

        self._lever_body_id = int(self._mj_model.body("lever_arm").id)
        self._handle_site_id = int(self._mj_model.site("lever_handle_site").id)
        self._lever_qpos_adr = int(
            self._mj_model.jnt_qposadr[self._mj_model.joint("lever_hinge").id]
        )
        self._target_mocap_id = find_target_mocap_id(
            self._mj_model, candidates=("mocap_target",)
        )
        self._pivot_world = jnp.array([0.52, 0.0, 0.07], dtype=jnp.float32)
        self._site_local = jnp.array([0.0, 0.0, 0.14], dtype=jnp.float32)
        self._hinge_axis = jnp.array([0.0, 1.0, 0.0], dtype=jnp.float32)

    def _sample_task_reset(
        self, rng: jax.Array, base_data: mjx.Data
    ) -> Tuple[mjx.Data, jax.Array]:
        cfg = self.task_config
        rng_init, rng_tgt, rng_arm = jax.random.split(rng, 3)

        init_angle = jax.random.uniform(
            rng_init, (), minval=cfg.init_angle_range[0], maxval=cfg.init_angle_range[1]
        )
        target_angle = jax.random.uniform(
            rng_tgt,
            (),
            minval=cfg.target_angle_range[0],
            maxval=cfg.target_angle_range[1],
        )
        target_pos, target_mat, target_quat = _hinge_target_pose(
            self._pivot_world, self._site_local, self._hinge_axis, target_angle
        )

        eps = jnp.deg2rad(jnp.asarray(cfg.arm_perturb_deg, dtype=jnp.float32))
        perturb_arm = jax.random.uniform(
            rng_arm, (7,), minval=-eps, maxval=eps, dtype=jnp.float32
        )
        qpos = base_data.qpos.at[:7].set(self._init_q[:7] + perturb_arm)
        qpos = qpos.at[self._lever_qpos_adr].set(init_angle)
        ctrl = base_data.ctrl.at[:7].set(self._init_ctrl[:7] + perturb_arm)
        ctrl = jnp.clip(ctrl, self._lowers, self._uppers)

        replace_kwargs = {"qpos": qpos, "ctrl": ctrl}
        if self._target_mocap_id is not None:
            replace_kwargs["mocap_pos"] = base_data.mocap_pos.at[
                self._target_mocap_id
            ].set(target_pos)
            replace_kwargs["mocap_quat"] = base_data.mocap_quat.at[
                self._target_mocap_id
            ].set(target_quat)

        data = base_data.replace(**replace_kwargs)
        goal_keypoints = self._pack_single_entity_keypoints(target_pos, target_mat)
        return data, goal_keypoints

    def _extract_entities(self, data: mjx.Data) -> Tuple[jax.Array, jax.Array]:
        pos = data.site_xpos[self._handle_site_id]
        mat = data.xmat[self._lever_body_id]
        return (
            self._pack_single_entity_pos(pos),
            self._pack_single_entity_keypoints(pos, mat),
        )

    def _check_out_of_bounds(self, data: mjx.Data) -> jax.Array:
        pos = data.site_xpos[self._handle_site_id]
        return jnp.any(jnp.abs(pos) > 1.2) | (pos[2] < 0.0)


# ---------------------------------------------------------------------------
# Task #36: LiftHingedLid (★★★, M=1)
# ---------------------------------------------------------------------------

_LIFT_HINGED_LID_XML = """<mujoco model="panda lift hinged lid">
  <include file="mjx_scene.xml"/>

  <worldbody>
    <camera name="side" pos="0.50 1.25 0.50" xyaxes="-0.99 0.14 0.00 0.00 0.00 1.00"/>

    <!-- Solid open-top box resting on the table (x in [0.45, 0.65], y in [-0.10, 0.10], z in [0.00, 0.12]) -->
    <body name="lid_box" pos="0.55 0.0 0.06">
      <geom name="box_bottom" type="box" pos="0 0 -0.05" size="0.10 0.10 0.01"
            rgba="0.45 0.36 0.28 1" contype="2" conaffinity="1" solref="0.01 1"/>
      <geom name="box_front" type="box" pos="-0.09 0 0.01" size="0.01 0.10 0.05"
            rgba="0.42 0.34 0.26 1" contype="2" conaffinity="1" solref="0.01 1"/>
      <geom name="box_back" type="box" pos="0.09 0 0.01" size="0.01 0.10 0.05"
            rgba="0.42 0.34 0.26 1" contype="2" conaffinity="1" solref="0.01 1"/>
      <geom name="box_left" type="box" pos="0 -0.09 0.01" size="0.08 0.01 0.05"
            rgba="0.40 0.32 0.25 1" contype="2" conaffinity="1" solref="0.01 1"/>
      <geom name="box_right" type="box" pos="0 0.09 0.01" size="0.08 0.01 0.05"
            rgba="0.40 0.32 0.25 1" contype="2" conaffinity="1" solref="0.01 1"/>
    </body>

    <!-- Horizontally hinged lid at back edge (0.65, 0.0, 0.12), swings 0 -> 2.0 rad around +y -->
    <body name="box_lid" pos="0.65 0.0 0.12">
      <!-- Friction hinge (0.4 Nm > max 0.12 Nm gravity torque) holds the lid wherever it is
           left; armature damps MuJoCo's soft-friction creep past 90 deg (~1 cm -> ~0.2 cm
           over a 200-step episode) so the flipped-open goal pose is held. -->
      <joint name="lid_hinge" type="hinge" pos="0 0 0" axis="0 1 0" range="0.0 2.0"
             limited="true" damping="1.5" frictionloss="0.4" armature="0.01"/>
      <geom name="lid_plate" type="box" pos="-0.10 0 0.008" size="0.10 0.10 0.008"
            rgba="0.64 0.54 0.42 1" contype="2" conaffinity="1" solref="0.01 1" mass="0.08"/>
      <!-- Protruding front green lip/handle facing -x so Panda can hook underneath or pinch -->
      <geom name="lid_lip" type="box" pos="-0.22 0 0.014" size="0.022 0.065 0.010"
            condim="3" friction="1.2 0.03 0.003" rgba="0.1 0.85 0.2 1"
            contype="2" conaffinity="1" solref="0.01 1" mass="0.03"/>
      <site name="lid_handle_site" pos="-0.22 0 0.014" size="0.012" rgba="0.1 0.9 0.2 0.5"/>
    </body>

    <!-- Visual target marker showing target lid lip pose flipped past 90 deg -->
    <body mocap="true" name="mocap_target" pos="0.69 0.0 0.33">
      <geom type="box" size="0.022 0.065 0.010" rgba="1 0.1 0.1 0.35"
            contype="0" conaffinity="0"/>
    </body>
  </worldbody>

  <keyframe>
    <key name="home"
      qpos="0 0.15 0 -1.85 0 2.0 -0.7853 0.04 0.04 0.0"
      ctrl="0 0.15 0 -1.85 0 2.0 -0.7853 0.04"/>
  </keyframe>
</mujoco>
"""


@dataclass(frozen=True)
class LiftHingedLidConfig:
    """Task geometry and randomization parameters for LiftHingedLid."""

    episode_length: int = 200
    target_angle_range: Tuple[float, float] = (1.60, 1.85)
    arm_perturb_deg: float = 10.0
    action_scale: float = 0.04
    impl: str = "auto"
    naconmax: int = 24 * 1024
    naccdmax: int = 24 * 1024
    njmax: int = 128


class LiftHingedLid(MethodACustomPandaEnv):
    """Task #36 (★★★, M=1): Hook the front lip of a horizontally hinged lid and flip it open past 90 deg."""

    task_name = "LiftHingedLid"
    skill_family = "articulated_mechanisms"
    num_entities = 1
    est_difficulty = 3

    def __init__(
        self,
        task_config: Optional[LiftHingedLidConfig] = None,
        impl: str = "auto",
        naconmax: Optional[int] = None,
        naccdmax: Optional[int] = None,
    ):
        cfg = task_config or LiftHingedLidConfig()
        effective_impl = (
            cfg.impl if (impl == "auto" and cfg.impl != "auto") else impl
        )
        self.task_config = cfg

        super().__init__(
            xml_string=_LIFT_HINGED_LID_XML,
            keyframe_name="home",
            xml_path="<lift_hinged_lid_xml>",
            episode_length=cfg.episode_length,
            action_scale=cfg.action_scale,
            impl=effective_impl,
            naconmax=(cfg.naconmax if naconmax is None else int(naconmax)),
            naccdmax=(cfg.naccdmax if naccdmax is None else int(naccdmax)),
            njmax=cfg.njmax,
        )

        self._lid_body_id = int(self._mj_model.body("box_lid").id)
        self._handle_site_id = int(self._mj_model.site("lid_handle_site").id)
        self._lid_qpos_adr = int(
            self._mj_model.jnt_qposadr[self._mj_model.joint("lid_hinge").id]
        )
        self._target_mocap_id = find_target_mocap_id(
            self._mj_model, candidates=("mocap_target",)
        )
        self._pivot_world = jnp.array([0.65, 0.0, 0.12], dtype=jnp.float32)
        self._site_local = jnp.array([-0.22, 0.0, 0.014], dtype=jnp.float32)
        self._hinge_axis = jnp.array([0.0, 1.0, 0.0], dtype=jnp.float32)

    def _sample_task_reset(
        self, rng: jax.Array, base_data: mjx.Data
    ) -> Tuple[mjx.Data, jax.Array]:
        cfg = self.task_config
        rng_ang, rng_arm = jax.random.split(rng, 2)

        target_angle = jax.random.uniform(
            rng_ang,
            (),
            minval=cfg.target_angle_range[0],
            maxval=cfg.target_angle_range[1],
        )
        target_pos, target_mat, target_quat = _hinge_target_pose(
            self._pivot_world, self._site_local, self._hinge_axis, target_angle
        )

        eps = jnp.deg2rad(jnp.asarray(cfg.arm_perturb_deg, dtype=jnp.float32))
        perturb_arm = jax.random.uniform(
            rng_arm, (7,), minval=-eps, maxval=eps, dtype=jnp.float32
        )
        qpos = base_data.qpos.at[:7].set(self._init_q[:7] + perturb_arm)
        qpos = qpos.at[self._lid_qpos_adr].set(0.0)
        ctrl = base_data.ctrl.at[:7].set(self._init_ctrl[:7] + perturb_arm)
        ctrl = jnp.clip(ctrl, self._lowers, self._uppers)

        replace_kwargs = {"qpos": qpos, "ctrl": ctrl}
        if self._target_mocap_id is not None:
            replace_kwargs["mocap_pos"] = base_data.mocap_pos.at[
                self._target_mocap_id
            ].set(target_pos)
            replace_kwargs["mocap_quat"] = base_data.mocap_quat.at[
                self._target_mocap_id
            ].set(target_quat)

        data = base_data.replace(**replace_kwargs)
        goal_keypoints = self._pack_single_entity_keypoints(target_pos, target_mat)
        return data, goal_keypoints

    def _extract_entities(self, data: mjx.Data) -> Tuple[jax.Array, jax.Array]:
        pos = data.site_xpos[self._handle_site_id]
        mat = data.xmat[self._lid_body_id]
        return (
            self._pack_single_entity_pos(pos),
            self._pack_single_entity_keypoints(pos, mat),
        )

    def _check_out_of_bounds(self, data: mjx.Data) -> jax.Array:
        pos = data.site_xpos[self._handle_site_id]
        return jnp.any(jnp.abs(pos) > 1.2) | (pos[2] < 0.0)


# ---------------------------------------------------------------------------
# Task #37: OpenHingedDoor (★★★★, M=1)
# ---------------------------------------------------------------------------

_OPEN_HINGED_DOOR_XML = """<mujoco model="panda open hinged door">
  <include file="mjx_scene.xml"/>

  <worldbody>
    <camera name="side" pos="0.50 1.25 0.50" xyaxes="-0.99 0.14 0.00 0.00 0.00 1.00"/>

    <!-- Solid enclosed tabletop cabinet (x in [0.58, 0.86], y in [-0.15, 0.15], z in [0.00, 0.26]) -->
    <body name="door_cabinet" pos="0.72 0.0 0.13">
      <geom name="cab_bottom" type="box" pos="0 0 -0.12" size="0.14 0.15 0.01"
            rgba="0.45 0.36 0.28 1" contype="2" conaffinity="1" solref="0.01 1"/>
      <geom name="cab_top" type="box" pos="0 0 0.12" size="0.14 0.15 0.01"
            rgba="0.45 0.36 0.28 1" contype="2" conaffinity="1" solref="0.01 1"/>
      <geom name="cab_left" type="box" pos="0 -0.14 0" size="0.14 0.01 0.11"
            rgba="0.40 0.32 0.25 1" contype="2" conaffinity="1" solref="0.01 1"/>
      <geom name="cab_right" type="box" pos="0 0.14 0" size="0.14 0.01 0.11"
            rgba="0.40 0.32 0.25 1" contype="2" conaffinity="1" solref="0.01 1"/>
      <geom name="cab_back" type="box" pos="0.13 0 0" size="0.01 0.15 0.11"
            rgba="0.38 0.30 0.23 1" contype="2" conaffinity="1" solref="0.01 1"/>
    </body>

    <!-- Vertically hinged front door at right edge (0.58, 0.14, 0.13); axis="0 0 -1" swings outward toward -x -->
    <body name="cabinet_door" pos="0.58 0.14 0.13">
      <joint name="door_hinge" type="hinge" pos="0 0 0" axis="0 0 -1" range="0.0 1.85"
             limited="true" damping="1.8" frictionloss="0.4"/>
      <geom name="door_panel" type="box" pos="-0.01 -0.14 0" size="0.01 0.14 0.115"
            rgba="0.65 0.55 0.44 1" contype="2" conaffinity="1" solref="0.01 1" mass="0.30"/>
      <!-- Standoff posts + vertical green handle bar on left side of door -->
      <geom name="door_post_top" type="box" pos="-0.035 -0.23 0.042" size="0.025 0.008 0.008"
            rgba="0.25 0.25 0.25 1" contype="2" conaffinity="1" solref="0.01 1" mass="0.02"/>
      <geom name="door_post_bot" type="box" pos="-0.035 -0.23 -0.042" size="0.025 0.008 0.008"
            rgba="0.25 0.25 0.25 1" contype="2" conaffinity="1" solref="0.01 1" mass="0.02"/>
      <geom name="door_handle" type="box" pos="-0.06 -0.23 0" size="0.01 0.01 0.055"
            condim="3" friction="1.2 0.03 0.003" rgba="0.1 0.85 0.2 1"
            contype="2" conaffinity="1" solref="0.01 1" mass="0.05"/>
      <site name="door_handle_site" pos="-0.06 -0.23 0" size="0.012" rgba="0.1 0.9 0.2 0.5"/>
    </body>

    <!-- Visual target marker showing target handle pose along the swung arc -->
    <body mocap="true" name="mocap_target" pos="0.35 0.15 0.13">
      <geom type="box" size="0.01 0.01 0.055" rgba="1 0.1 0.1 0.35"
            contype="0" conaffinity="0"/>
    </body>
  </worldbody>

  <!-- Raised/retracted home (EE ~ (0.47, 0, 0.45), gripper pointing down) in FRONT of the
       0.26 m cabinet: the shared (0.60, 0, 0.34) home sits directly above the cabinet/door
       edge, so +/-10 deg arm jitter started ~14% of episodes with fingers inside it. -->
  <keyframe>
    <key name="home"
      qpos="0 -0.30 0 -2.10 0 1.80 -0.7853 0.04 0.04 0.0"
      ctrl="0 -0.30 0 -2.10 0 1.80 -0.7853 0.04"/>
  </keyframe>
</mujoco>
"""


@dataclass(frozen=True)
class OpenHingedDoorConfig:
    """Task geometry and randomization parameters for OpenHingedDoor."""

    episode_length: int = 200
    target_angle_range: Tuple[float, float] = (1.15, 1.55)
    arm_perturb_deg: float = 10.0
    action_scale: float = 0.04
    impl: str = "auto"
    naconmax: int = 24 * 1024
    naccdmax: int = 24 * 1024
    njmax: int = 128


class OpenHingedDoor(MethodACustomPandaEnv):
    """Task #37 (★★★★, M=1): Grasp a handle and swing a vertically hinged cabinet door open."""

    task_name = "OpenHingedDoor"
    skill_family = "articulated_mechanisms"
    num_entities = 1
    est_difficulty = 4

    def __init__(
        self,
        task_config: Optional[OpenHingedDoorConfig] = None,
        impl: str = "auto",
        naconmax: Optional[int] = None,
        naccdmax: Optional[int] = None,
    ):
        cfg = task_config or OpenHingedDoorConfig()
        effective_impl = (
            cfg.impl if (impl == "auto" and cfg.impl != "auto") else impl
        )
        self.task_config = cfg

        super().__init__(
            xml_string=_OPEN_HINGED_DOOR_XML,
            keyframe_name="home",
            xml_path="<open_hinged_door_xml>",
            episode_length=cfg.episode_length,
            action_scale=cfg.action_scale,
            impl=effective_impl,
            naconmax=(cfg.naconmax if naconmax is None else int(naconmax)),
            naccdmax=(cfg.naccdmax if naccdmax is None else int(naccdmax)),
            njmax=cfg.njmax,
        )

        self._door_body_id = int(self._mj_model.body("cabinet_door").id)
        self._handle_site_id = int(self._mj_model.site("door_handle_site").id)
        self._door_qpos_adr = int(
            self._mj_model.jnt_qposadr[self._mj_model.joint("door_hinge").id]
        )
        self._target_mocap_id = find_target_mocap_id(
            self._mj_model, candidates=("mocap_target",)
        )
        self._pivot_world = jnp.array([0.58, 0.14, 0.13], dtype=jnp.float32)
        self._site_local = jnp.array([-0.06, -0.23, 0.0], dtype=jnp.float32)
        self._hinge_axis = jnp.array([0.0, 0.0, -1.0], dtype=jnp.float32)

    def _sample_task_reset(
        self, rng: jax.Array, base_data: mjx.Data
    ) -> Tuple[mjx.Data, jax.Array]:
        cfg = self.task_config
        rng_ang, rng_arm = jax.random.split(rng, 2)

        target_angle = jax.random.uniform(
            rng_ang,
            (),
            minval=cfg.target_angle_range[0],
            maxval=cfg.target_angle_range[1],
        )
        target_pos, target_mat, target_quat = _hinge_target_pose(
            self._pivot_world, self._site_local, self._hinge_axis, target_angle
        )

        eps = jnp.deg2rad(jnp.asarray(cfg.arm_perturb_deg, dtype=jnp.float32))
        perturb_arm = jax.random.uniform(
            rng_arm, (7,), minval=-eps, maxval=eps, dtype=jnp.float32
        )
        qpos = base_data.qpos.at[:7].set(self._init_q[:7] + perturb_arm)
        qpos = qpos.at[self._door_qpos_adr].set(0.0)
        ctrl = base_data.ctrl.at[:7].set(self._init_ctrl[:7] + perturb_arm)
        ctrl = jnp.clip(ctrl, self._lowers, self._uppers)

        replace_kwargs = {"qpos": qpos, "ctrl": ctrl}
        if self._target_mocap_id is not None:
            replace_kwargs["mocap_pos"] = base_data.mocap_pos.at[
                self._target_mocap_id
            ].set(target_pos)
            replace_kwargs["mocap_quat"] = base_data.mocap_quat.at[
                self._target_mocap_id
            ].set(target_quat)

        data = base_data.replace(**replace_kwargs)
        goal_keypoints = self._pack_single_entity_keypoints(target_pos, target_mat)
        return data, goal_keypoints

    def _extract_entities(self, data: mjx.Data) -> Tuple[jax.Array, jax.Array]:
        pos = data.site_xpos[self._handle_site_id]
        mat = data.xmat[self._door_body_id]
        return (
            self._pack_single_entity_pos(pos),
            self._pack_single_entity_keypoints(pos, mat),
        )

    def _check_out_of_bounds(self, data: mjx.Data) -> jax.Array:
        pos = data.site_xpos[self._handle_site_id]
        return jnp.any(jnp.abs(pos) > 1.2) | (pos[2] < 0.0)


# ---------------------------------------------------------------------------
# Task #38: TurnRotaryDial (★★★★, M=1)
# ---------------------------------------------------------------------------

_TURN_ROTARY_DIAL_XML = """<mujoco model="panda turn rotary dial">
  <include file="mjx_scene.xml"/>

  <worldbody>
    <camera name="side" pos="0.50 1.25 0.50" xyaxes="-0.99 0.14 0.00 0.00 0.00 1.00"/>

    <!-- Solid cylindrical dial pedestal resting on the table (z in [0.00, 0.05]).
         NOTE: cylinder-vs-box (Panda fingertip pads) collisions need the box-cylinder MJX
         collision support registered by the shared base; stock MJX (impl="jax") lacks it. -->
    <body name="dial_base" pos="0.50 0.0 0.025">
      <geom name="dial_pedestal" type="cylinder" size="0.060 0.025"
            rgba="0.34 0.35 0.39 1" contype="2" conaffinity="1" solref="0.01 1"/>
      <geom name="dial_zero_tick" type="box" pos="0.050 0 0.027" size="0.008 0.003 0.002"
            rgba="0.9 0.9 0.9 1" contype="0" conaffinity="0"/>
    </body>

    <!-- Graspable cylindrical rotary knob on a vertical hinge at (0.50, 0.0, 0.075): a
         4.4 cm-diameter cylinder hub topped by a 9 cm x 1.8 cm grip fin, both well inside
         the Panda's 8 cm gripper opening. -->
    <body name="dial_knob" pos="0.50 0.0 0.075">
      <joint name="dial_hinge" type="hinge" pos="0 0 0" axis="0 0 1" range="-3.14159 3.14159"
             limited="true" damping="0.8" frictionloss="0.15"/>
      <geom name="knob_hub" type="cylinder" pos="0 0 -0.008" size="0.022 0.022"
            condim="3" friction="1.2 0.03 0.003"
            rgba="0.24 0.25 0.28 1" contype="2" conaffinity="1" solref="0.01 1" mass="0.05"/>
      <geom name="knob_fin" type="box" pos="0 0 0.015" size="0.045 0.009 0.020"
            condim="3" friction="1.2 0.03 0.003" rgba="0.1 0.85 0.2 1"
            contype="2" conaffinity="1" solref="0.01 1" mass="0.06"/>
      <geom name="knob_indicator" type="box" pos="0.04 0 0.036" size="0.008 0.005 0.002"
            rgba="1.0 0.85 0.1 1" contype="0" conaffinity="0"/>
      <!-- Center grasp site for the reach term; rim site 0.06 m off-axis for keypoint tracking
           (larger lever arm => tighter angular success tolerance, ~+/-22 deg at 3 cm). -->
      <site name="dial_center_site" pos="0 0 0.015" size="0.010" rgba="0.1 0.9 0.2 0.5"/>
      <site name="dial_rim_site" pos="0.06 0 0.015" size="0.008" rgba="1.0 0.85 0.1 0.6"/>
    </body>

    <!-- Visual target marker showing target grip-fin orientation + indicator tab -->
    <body mocap="true" name="mocap_target" pos="0.50 0.0 0.09">
      <geom type="box" size="0.045 0.009 0.020" rgba="1 0.1 0.1 0.30"
            contype="0" conaffinity="0"/>
      <geom type="box" pos="0.04 0 0.022" size="0.008 0.005 0.002" rgba="1 0.2 0.2 0.65"
            contype="0" conaffinity="0"/>
    </body>
  </worldbody>

  <keyframe>
    <key name="home"
      qpos="0 0.15 0 -1.85 0 2.0 -0.7853 0.04 0.04 0.0"
      ctrl="0 0.15 0 -1.85 0 2.0 -0.7853 0.04"/>
  </keyframe>
</mujoco>
"""


@dataclass(frozen=True)
class TurnRotaryDialConfig:
    """Task geometry and randomization parameters for TurnRotaryDial."""

    episode_length: int = 200
    # Clockwise (viewed from above) 90-150 deg turn, per TASKS.md #38. Clockwise keeps the
    # required Panda joint-7 travel inside its +/-2.90 rad limit when grasping from the
    # home wrist orientation (q7 = -0.785 -> up to +1.83).
    target_angle_range: Tuple[float, float] = (-2.618, -1.571)
    arm_perturb_deg: float = 10.0
    action_scale: float = 0.04
    impl: str = "auto"
    naconmax: int = 24 * 1024
    naccdmax: int = 24 * 1024
    njmax: int = 128


class TurnRotaryDial(MethodACustomPandaEnv):
    """Task #38 (★★★★, M=1): Grasp a finned rotary knob on a vertical hinge and turn it 90-150 deg clockwise."""

    task_name = "TurnRotaryDial"
    skill_family = "articulated_mechanisms"
    num_entities = 1
    est_difficulty = 4

    def __init__(
        self,
        task_config: Optional[TurnRotaryDialConfig] = None,
        impl: str = "auto",
        naconmax: Optional[int] = None,
        naccdmax: Optional[int] = None,
    ):
        cfg = task_config or TurnRotaryDialConfig()
        effective_impl = (
            cfg.impl if (impl == "auto" and cfg.impl != "auto") else impl
        )
        self.task_config = cfg

        super().__init__(
            xml_string=_TURN_ROTARY_DIAL_XML,
            keyframe_name="home",
            xml_path="<turn_rotary_dial_xml>",
            episode_length=cfg.episode_length,
            action_scale=cfg.action_scale,
            impl=effective_impl,
            naconmax=(cfg.naconmax if naconmax is None else int(naconmax)),
            naccdmax=(cfg.naccdmax if naccdmax is None else int(naccdmax)),
            njmax=cfg.njmax,
        )

        self._knob_body_id = int(self._mj_model.body("dial_knob").id)
        self._center_site_id = int(self._mj_model.site("dial_center_site").id)
        self._rim_site_id = int(self._mj_model.site("dial_rim_site").id)
        self._dial_qpos_adr = int(
            self._mj_model.jnt_qposadr[self._mj_model.joint("dial_hinge").id]
        )
        self._target_mocap_id = find_target_mocap_id(
            self._mj_model, candidates=("mocap_target",)
        )
        self._pivot_world = jnp.array([0.50, 0.0, 0.075], dtype=jnp.float32)
        self._rim_site_local = jnp.array([0.06, 0.0, 0.015], dtype=jnp.float32)
        self._bar_center_world = jnp.array([0.50, 0.0, 0.09], dtype=jnp.float32)
        self._hinge_axis = jnp.array([0.0, 0.0, 1.0], dtype=jnp.float32)

    def _sample_task_reset(
        self, rng: jax.Array, base_data: mjx.Data
    ) -> Tuple[mjx.Data, jax.Array]:
        cfg = self.task_config
        rng_ang, rng_arm = jax.random.split(rng, 2)

        target_angle = jax.random.uniform(
            rng_ang,
            (),
            minval=cfg.target_angle_range[0],
            maxval=cfg.target_angle_range[1],
        )
        target_rim_pos, target_mat, target_quat = _hinge_target_pose(
            self._pivot_world, self._rim_site_local, self._hinge_axis, target_angle
        )

        eps = jnp.deg2rad(jnp.asarray(cfg.arm_perturb_deg, dtype=jnp.float32))
        perturb_arm = jax.random.uniform(
            rng_arm, (7,), minval=-eps, maxval=eps, dtype=jnp.float32
        )
        qpos = base_data.qpos.at[:7].set(self._init_q[:7] + perturb_arm)
        qpos = qpos.at[self._dial_qpos_adr].set(0.0)
        ctrl = base_data.ctrl.at[:7].set(self._init_ctrl[:7] + perturb_arm)
        ctrl = jnp.clip(ctrl, self._lowers, self._uppers)

        replace_kwargs = {"qpos": qpos, "ctrl": ctrl}
        if self._target_mocap_id is not None:
            replace_kwargs["mocap_pos"] = base_data.mocap_pos.at[
                self._target_mocap_id
            ].set(self._bar_center_world)
            replace_kwargs["mocap_quat"] = base_data.mocap_quat.at[
                self._target_mocap_id
            ].set(target_quat)

        data = base_data.replace(**replace_kwargs)
        goal_keypoints = self._pack_single_entity_keypoints(
            target_rim_pos, target_mat
        )
        return data, goal_keypoints

    def _extract_entities(self, data: mjx.Data) -> Tuple[jax.Array, jax.Array]:
        grasp_pos = data.site_xpos[self._center_site_id]
        rim_pos = data.site_xpos[self._rim_site_id]
        knob_mat = data.xmat[self._knob_body_id]
        return (
            self._pack_single_entity_pos(grasp_pos),
            self._pack_single_entity_keypoints(rim_pos, knob_mat),
        )

    def _check_out_of_bounds(self, data: mjx.Data) -> jax.Array:
        pos = data.site_xpos[self._rim_site_id]
        return jnp.any(jnp.abs(pos) > 1.2) | (pos[2] < 0.0)


# ---------------------------------------------------------------------------
# Family Registry & Metadata
# ---------------------------------------------------------------------------

FAMILY_TASKS: Dict[str, type] = {
    "PressButton": PressButton,
    "CloseDrawer": CloseDrawer,
    "SlideSwitchLinear": SlideSwitchLinear,
    "ToggleLever": ToggleLever,
    "LiftHingedLid": LiftHingedLid,
    "OpenHingedDoor": OpenHingedDoor,
    "TurnRotaryDial": TurnRotaryDial,
}

FAMILY_METADATA: Dict[str, Dict[str, Any]] = {
    "PressButton": {
        "task_id": 31,
        "task_name": "PressButton",
        "skill_family": "articulated_mechanisms",
        "num_entities": 1,
        "est_difficulty": 1,
        "stars": "★",
        "description": "Push a prismatic button straight down to its depressed target pose (with friction so it stays pressed).",
    },
    "CloseDrawer": {
        "task_id": 32,
        "task_name": "CloseDrawer",
        "skill_family": "articulated_mechanisms",
        "num_entities": 1,
        "est_difficulty": 1,
        "stars": "★",
        "description": "Push an already-open prismatic cabinet drawer cleanly shut.",
    },
    "SlideSwitchLinear": {
        "task_id": 33,
        "task_name": "SlideSwitchLinear",
        "skill_family": "articulated_mechanisms",
        "num_entities": 1,
        "est_difficulty": 2,
        "stars": "★★",
        "description": "Move a sliding knob along a linear track to a target position on the opposite end.",
    },
    "ToggleLever": {
        "task_id": 34,
        "task_name": "ToggleLever",
        "skill_family": "articulated_mechanisms",
        "num_entities": 1,
        "est_difficulty": 2,
        "stars": "★★",
        "description": "Swing a hinged lever arm from -45 deg to +45 deg.",
    },
    "LiftHingedLid": {
        "task_id": 36,
        "task_name": "LiftHingedLid",
        "skill_family": "articulated_mechanisms",
        "num_entities": 1,
        "est_difficulty": 3,
        "stars": "★★★",
        "description": "Hook the front lip of a horizontally hinged box lid and flip it open past 90 deg.",
    },
    "OpenHingedDoor": {
        "task_id": 37,
        "task_name": "OpenHingedDoor",
        "skill_family": "articulated_mechanisms",
        "num_entities": 1,
        "est_difficulty": 4,
        "stars": "★★★★",
        "description": "Grasp a handle and swing a vertically hinged cabinet door open along its curved arc.",
    },
    "TurnRotaryDial": {
        "task_id": 38,
        "task_name": "TurnRotaryDial",
        "skill_family": "articulated_mechanisms",
        "num_entities": 1,
        "est_difficulty": 4,
        "stars": "★★★★",
        "description": "Grasp a round finned rotary knob on a vertical hinge and turn it 90-150 deg (clockwise) to the target angle.",
    },
}

__all__ = [
    "CloseDrawer",
    "CloseDrawerConfig",
    "FAMILY_METADATA",
    "FAMILY_TASKS",
    "LiftHingedLid",
    "LiftHingedLidConfig",
    "OpenHingedDoor",
    "OpenHingedDoorConfig",
    "PressButton",
    "PressButtonConfig",
    "SlideSwitchLinear",
    "SlideSwitchLinearConfig",
    "ToggleLever",
    "ToggleLeverConfig",
    "TurnRotaryDial",
    "TurnRotaryDialConfig",
]
