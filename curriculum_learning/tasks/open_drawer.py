"""Task #35: OpenDrawer (★★★, M=1).

Grasp/hook the front handle of a physically solid, enclosed tabletop drawer
cabinet and pull the prismatic drawer open along -x to a randomized target
distance under the strictly frozen Method A reward and unified 155-D obs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import jax
import jax.numpy as jnp
from mujoco import mjx

from curriculum_learning.env_base import find_target_mocap_id
from curriculum_learning.tasks.custom_panda_base import MethodACustomPandaEnv


_OPEN_DRAWER_XML = """<mujoco model="panda tabletop drawer">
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

    <!-- Visual target marker showing where the handle should be pulled to -->
    <body mocap="true" name="mocap_target" pos="0.40 0 0.12">
      <geom type="box" size="0.01 0.068 0.01" rgba="1 0.1 0.1 0.35"
            contype="0" conaffinity="0"/>
    </body>
  </worldbody>

  <!-- Home joint2 decreased 0.15 -> -0.05 (raises/retracts the hand ~12 cm): with 0.15 the
       finger pads hovered ~1 cm over cab_top / drawer_front so +/-10 deg jitter started
       ~5% of episodes with fingers up to 2.8 mm inside. -->
  <keyframe>
    <key name="home"
      qpos="0 -0.05 0 -1.85 0 2.0 -0.7853 0.04 0.04 0.0"
      ctrl="0 -0.05 0 -1.85 0 2.0 -0.7853 0.04"/>
  </keyframe>
</mujoco>
"""


@dataclass(frozen=True)
class OpenDrawerConfig:
    """Task geometry and randomization parameters (reward stays strictly frozen)."""

    episode_length: int = 500
    pull_distance_range: Tuple[float, float] = (0.14, 0.22)  # Pull 14–22 cm along -x
    arm_perturb_deg: float = 10.0
    action_scale: float = 0.04
    impl: str = "auto"
    naconmax: int = 24 * 1024
    naccdmax: int = 24 * 1024
    njmax: int = 128


class OpenDrawer(MethodACustomPandaEnv):
    """Task #35 (★★★, M=1): Pull a solid tabletop drawer open by its front handle."""

    task_name = "OpenDrawer"
    skill_family = "articulated_mechanisms"
    num_entities = 1
    est_difficulty = 3

    def __init__(
        self,
        task_config: Optional[OpenDrawerConfig] = None,
        impl: str = "auto",
        naconmax: Optional[int] = None,
        naccdmax: Optional[int] = None,
    ):
        cfg = task_config or OpenDrawerConfig()
        effective_impl = (
            cfg.impl if (impl == "auto" and cfg.impl != "auto") else impl
        )
        self.task_config = cfg

        super().__init__(
            xml_string=_OPEN_DRAWER_XML,
            keyframe_name="home",
            xml_path="<open_drawer_tabletop_xml>",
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
        # Closed handle site world position: drawer body (0.60, 0, 0.12) + local (-0.05, 0, 0)
        self._closed_handle_pos = jnp.array([0.55, 0.0, 0.12], dtype=jnp.float32)

    def _sample_task_reset(
        self, rng: jax.Array, base_data: mjx.Data
    ) -> Tuple[mjx.Data, jax.Array]:
        cfg = self.task_config
        rng_pull, rng_arm = jax.random.split(rng, 2)

        # Target handle position pulled open by pull_dist along -x.
        pull_dist = jax.random.uniform(
            rng_pull,
            (),
            minval=cfg.pull_distance_range[0],
            maxval=cfg.pull_distance_range[1],
        )
        target_handle_pos = self._closed_handle_pos + jnp.array(
            [-pull_dist, 0.0, 0.0], dtype=jnp.float32
        )
        target_quat = jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
        target_mat = jnp.eye(3, dtype=jnp.float32)

        # Light arm jitter around collision-free home pose above the table.
        eps = jnp.deg2rad(jnp.asarray(cfg.arm_perturb_deg, dtype=jnp.float32))
        perturb_arm = jax.random.uniform(
            rng_arm, (7,), minval=-eps, maxval=eps, dtype=jnp.float32
        )
        qpos = base_data.qpos.at[:7].set(self._init_q[:7] + perturb_arm)
        qpos = qpos.at[self._drawer_qpos_adr].set(0.0)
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
