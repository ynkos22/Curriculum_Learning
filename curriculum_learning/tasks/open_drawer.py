"""Task #35: OpenDrawer (★★★, M=1).

Grasp a prismatic cabinet/drawer handle and pull it open along -x to a
randomized target opening distance under the strictly frozen Method A reward
function and unified 155-D observation space.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import jax
import jax.numpy as jnp
import mujoco
from mujoco import mjx
from mujoco_playground._src import mjx_env

from curriculum_learning.env_base import find_target_mocap_id
from curriculum_learning.tasks.custom_panda_base import MethodACustomPandaEnv


@dataclass(frozen=True)
class OpenDrawerConfig:
    """Task geometry and randomization parameters (reward stays strictly frozen)."""

    episode_length: int = 150
    target_x_range: Tuple[float, float] = (0.22, 0.35)
    target_y: float = 0.0
    target_z: float = 0.5
    arm_perturb_deg: float = 30.0
    action_scale: float = 0.04
    impl: str = "auto"
    naconmax: int = 12 * 2048
    njmax: int = 96


def _enable_hand_capsule_cabinet_collision(mj_model: mujoco.MjModel) -> None:
    """Match DeepMind's PandaOpenCabinet physics so hand palm collides with cabinet."""
    mj_model.geom("hand_capsule").conaffinity = 3


class OpenDrawer(MethodACustomPandaEnv):
    """Task #35 (★★★, M=1): Pull an articulated drawer handle open along -x."""

    task_name = "OpenDrawer"
    skill_family = "articulated_mechanisms"
    num_entities = 1
    est_difficulty = 3

    def __init__(
        self,
        task_config: Optional[OpenDrawerConfig] = None,
        impl: str = "auto",
    ):
        cfg = task_config or OpenDrawerConfig()
        effective_impl = (
            cfg.impl if (impl == "auto" and cfg.impl != "auto") else impl
        )
        self.task_config = cfg

        xml_file = (
            mjx_env.ROOT_PATH
            / "manipulation"
            / "franka_emika_panda"
            / "xmls"
            / "mjx_cabinet.xml"
        )
        super().__init__(
            xml_string=xml_file.read_text(),
            keyframe_name="upright",
            xml_path=xml_file.as_posix(),
            episode_length=cfg.episode_length,
            action_scale=cfg.action_scale,
            impl=effective_impl,
            naconmax=cfg.naconmax,
            njmax=cfg.njmax,
            mj_model_hook=_enable_hand_capsule_cabinet_collision,
        )

        self._handle_body_id = int(self._mj_model.body("handle").id)
        self._target_mocap_id = find_target_mocap_id(
            self._mj_model, candidates=("mocap_target",)
        )

    def _sample_task_reset(
        self, rng: jax.Array, base_data: mjx.Data
    ) -> Tuple[mjx.Data, jax.Array]:
        cfg = self.task_config
        rng_target, rng_arm = jax.random.split(rng, 2)

        # Randomized open target along -x (closed handle rests at x = 0.50).
        target_x = jax.random.uniform(
            rng_target,
            (),
            minval=cfg.target_x_range[0],
            maxval=cfg.target_x_range[1],
        )
        target_pos = jnp.array(
            [target_x, cfg.target_y, cfg.target_z], dtype=jnp.float32
        )
        target_quat = jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
        target_mat = jnp.eye(3, dtype=jnp.float32)

        # Arm perturbation around 'upright' keyframe (matching PandaOpenCabinet),
        # starting cleanly in front of the closed drawer handle with zero collision.
        eps = jnp.deg2rad(jnp.asarray(cfg.arm_perturb_deg, dtype=jnp.float32))
        perturb_mins = jnp.array(
            [-eps, -eps, -eps, -2.0 * eps, -eps, 0.0, -eps], dtype=jnp.float32
        )
        perturb_maxs = jnp.array(
            [eps, eps, eps, 0.0, eps, 2.0 * eps, eps], dtype=jnp.float32
        )
        perturb_arm = jax.random.uniform(
            rng_arm,
            (7,),
            minval=perturb_mins,
            maxval=perturb_maxs,
            dtype=jnp.float32,
        )

        qpos = base_data.qpos.at[:7].set(self._init_q[:7] + perturb_arm)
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
        goal_keypoints = self._pack_single_entity_keypoints(
            target_pos, target_mat
        )
        return data, goal_keypoints

    def _extract_entities(self, data: mjx.Data) -> Tuple[jax.Array, jax.Array]:
        handle_pos = data.xpos[self._handle_body_id]
        handle_mat = data.xmat[self._handle_body_id]
        return (
            self._pack_single_entity_pos(handle_pos),
            self._pack_single_entity_keypoints(handle_pos, handle_mat),
        )

    def _check_out_of_bounds(self, data: mjx.Data) -> jax.Array:
        handle_pos = data.xpos[self._handle_body_id]
        return jnp.any(jnp.abs(handle_pos) > 1.0) | (handle_pos[2] < 0.0)
