"""Reusable MJX base class for custom-XML Method A Franka Emika Panda tasks.

Every task inheriting from `MethodACustomPandaEnv` shares:
- Identical Franka Panda XML assets via `mujoco_playground`'s `panda.get_assets()`.
- Identical delta-position control (`ctrl = clip(ctrl + action * action_scale)`).
- Strictly frozen Method A Multi-Entity Keypoint Reward (`compute_method_a_reward`).
- Strictly frozen unified 155-D observation vector (`build_unified_obs`).
- Portable `impl="auto"` backend resolution (`"warp"` on GPU, `"jax"` on CPU).
- Full `mujoco_playground.wrapper.wrap_for_brax_training` compatibility.
- Cylinder<->box contacts on the JAX backend (`curriculum_learning.mjx_collision_ext`).
"""

from __future__ import annotations

import abc
from typing import Any, Callable, Dict, Optional, Tuple
import xml.etree.ElementTree as ET

import jax
import jax.numpy as jnp
from ml_collections import config_dict
import mujoco
from mujoco import mjx
from mujoco_playground._src import mjx_env
from mujoco_playground._src.manipulation.franka_emika_panda import panda
import numpy as np

from curriculum_learning import mjx_collision_ext
from curriculum_learning.env_base import (
    find_gripper_site_id,
    find_panda_arm_indices,
)

# MJX's JAX backend lacks a (CYLINDER, BOX) collider (Warp has one natively);
# register ours before any mjx.put_model so cylinder scenes run on both backends.
mjx_collision_ext.register()
from curriculum_learning.rewards import (
    LOCAL_KEYPOINTS,
    METHOD_A_CONFIG,
    NUM_KEYPOINTS,
    PANDA_ACTION_DIM,
    UNIFIED_OBS_DIM,
    build_unified_obs,
    compute_method_a_reward,
    pose_to_keypoints,
)


_ARM_COLLISION_CAPSULES = (
    # (body_name, geom_name, fromto, radius)
    ("link4", "link4_col", (0.0, 0.0, -0.04, 0.0, 0.0, 0.04), 0.052),
    ("link5", "link5_col", (0.0, 0.055, -0.24, 0.0, 0.055, -0.02), 0.048),
    ("link6", "link6_col", (0.0, 0.0, 0.0, 0.088, 0.0, 0.0), 0.045),
    ("link7", "link7_col", (0.0, 0.0, 0.02, 0.0, 0.0, 0.10), 0.042),
)


def _inject_arm_collision_capsules(assets: Dict[str, bytes]) -> Dict[str, bytes]:
    """Return Panda assets with lightweight non-self-colliding arm capsules on link4-7.

    Because every robot collision geom uses `contype=0, conaffinity=3`, robot links
    never self-collide (`(0 & 3) == 0`) while colliding solidly with the floor
    (`contype=1`) and all scene objects/obstacles/cabinets (`contype=2` or `3`).
    """
    patched = dict(assets)
    if "mjx_panda.xml" not in patched:
        return patched
    root = ET.fromstring(patched["mjx_panda.xml"].decode("utf-8"))
    for body_name, geom_name, fromto, radius in _ARM_COLLISION_CAPSULES:
        body = root.find(f".//body[@name='{body_name}']")
        if body is not None and body.find(f"geom[@name='{geom_name}']") is None:
            ET.SubElement(
                body,
                "geom",
                {
                    "name": geom_name,
                    "type": "capsule",
                    "fromto": " ".join(str(v) for v in fromto),
                    "size": str(radius),
                    "contype": "0",
                    "conaffinity": "3",
                    "group": "3",
                    "rgba": "0.8 0.2 0.2 0.25",
                },
            )
    patched["mjx_panda.xml"] = ET.tostring(root, encoding="utf-8")
    return patched


def _patch_panda_assets(
    assets: Dict[str, bytes],
    *,
    max_contact_points: int = 32,
    solver_iterations: int = 12,
    ls_iterations: int = 16,
) -> Dict[str, bytes]:
    """Patch Panda XML assets with arm capsules, multi-object contact budget, and solver limits.

    1. Injects non-self-colliding arm capsules on `link4`–`link7` in `mjx_panda.xml`.
    2. Raises `max_contact_points` in `mjx_scene.xml` (from DeepMind's single-cube default
       of 12 to `max_contact_points`, default 32) so M=2 and M=3 multi-object scenes never
       silently drop finger or object-on-object contacts.
    3. Raises constraint solver `iterations` and `ls_iterations` in `mjx_scene.xml` so
       multi-contact grasping converges cleanly instead of slipping or overflowing.
    """
    patched = _inject_arm_collision_capsules(assets)
    if "mjx_scene.xml" in patched:
        scene_root = ET.fromstring(patched["mjx_scene.xml"].decode("utf-8"))

        opt_el = scene_root.find("option")
        if opt_el is None:
            opt_el = ET.SubElement(scene_root, "option")
        opt_el.set("iterations", str(int(solver_iterations)))
        opt_el.set("ls_iterations", str(int(ls_iterations)))

        custom_el = scene_root.find("custom")
        if custom_el is None:
            custom_el = ET.SubElement(scene_root, "custom")
        max_cp_el = custom_el.find("numeric[@name='max_contact_points']")
        if max_cp_el is None:
            max_cp_el = ET.SubElement(
                custom_el, "numeric", {"name": "max_contact_points"}
            )
        max_cp_el.set("data", str(int(max_contact_points)))

        patched["mjx_scene.xml"] = ET.tostring(scene_root, encoding="utf-8")
    return patched


def _enable_hand_capsule_collisions(mj_model: mujoco.MjModel) -> None:
    """Ensure the Panda hand palm capsule collides with scene objects/obstacles."""
    gid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, "hand_capsule")
    if gid >= 0:
        mj_model.geom_contype[gid] = 0
        mj_model.geom_conaffinity[gid] = 3


def resolve_impl(impl: str = "auto") -> str:
    """Resolve MJX implementation: 'warp' on GPU, 'jax' otherwise."""
    if impl == "auto":
        return "warp" if jax.default_backend() == "gpu" else "jax"
    return impl


def yaw_to_quat(yaw: Any) -> jax.Array:
    """Convert a scalar yaw angle (radians, around +Z) to MuJoCo [w, x, y, z]."""
    half = 0.5 * jnp.asarray(yaw, dtype=jnp.float32)
    zeros = jnp.zeros_like(half)
    return jnp.stack([jnp.cos(half), zeros, zeros, jnp.sin(half)], axis=-1)


def euler_xyz_to_quat(roll: Any, pitch: Any, yaw: Any) -> jax.Array:
    """Convert intrinsic/extrinsic XYZ Euler angles (radians) to MuJoCo [w, x, y, z]."""
    r = 0.5 * jnp.asarray(roll, dtype=jnp.float32)
    p = 0.5 * jnp.asarray(pitch, dtype=jnp.float32)
    y = 0.5 * jnp.asarray(yaw, dtype=jnp.float32)

    cr, sr = jnp.cos(r), jnp.sin(r)
    cp, sp = jnp.cos(p), jnp.sin(p)
    cy, sy = jnp.cos(y), jnp.sin(y)

    w = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy

    q = jnp.stack([w, qx, qy, qz], axis=-1).astype(jnp.float32)
    return q / jnp.sqrt(jnp.sum(q * q, axis=-1, keepdims=True) + 1e-12)


class MethodACustomPandaEnv(mjx_env.MjxEnv, abc.ABC):
    """Base `MjxEnv` for custom-XML Method A Franka Emika Panda tasks."""

    task_name: str = ""
    skill_family: str = ""
    num_entities: int = 1
    est_difficulty: int = 1

    def __init__(
        self,
        xml_string: str,
        keyframe_name: str = "home",
        *,
        xml_path: str = "<custom_xml>",
        ctrl_dt: float = 0.02,
        sim_dt: float = 0.005,
        episode_length: int = 500,
        action_repeat: int = 1,
        action_scale: float = 0.04,
        impl: str = "auto",
        naconmax: int = 24 * 1024,
        naccdmax: Optional[int] = None,
        njmax: int = 128,
        max_contact_points: int = 32,
        solver_iterations: int = 12,
        ls_iterations: int = 16,
        mj_model_hook: Optional[Callable[[mujoco.MjModel], None]] = None,
    ):
        resolved_impl = resolve_impl(impl)
        resolved_naccdmax = int(naconmax) if naccdmax is None else int(naccdmax)
        cfg = config_dict.create(
            ctrl_dt=float(ctrl_dt),
            sim_dt=float(sim_dt),
            episode_length=int(episode_length),
            action_repeat=int(action_repeat),
            action_scale=float(action_scale),
            impl=resolved_impl,
            naconmax=int(naconmax),
            naccdmax=resolved_naccdmax,
            njmax=int(njmax),
            max_contact_points=int(max_contact_points),
            solver_iterations=int(solver_iterations),
            ls_iterations=int(ls_iterations),
        )
        super().__init__(cfg)

        self._xml_path = str(xml_path)
        mjx_env.ensure_menagerie_exists()
        self._model_assets = _patch_panda_assets(
            panda.get_assets(),
            max_contact_points=max_contact_points,
            solver_iterations=solver_iterations,
            ls_iterations=ls_iterations,
        )
        mj_model = mujoco.MjModel.from_xml_string(
            xml_string, assets=self._model_assets
        )
        mj_model.opt.timestep = self.sim_dt
        mj_model.opt.iterations = int(solver_iterations)
        mj_model.opt.ls_iterations = int(ls_iterations)
        _enable_hand_capsule_collisions(mj_model)
        if mj_model_hook is not None:
            mj_model_hook(mj_model)

        self._mj_model = mj_model
        mjx_model = mjx.put_model(mj_model, impl=resolved_impl)
        # Silence MuJoCo Warp solver/linesearch overflow stdout spam so Colab logs stay clean.
        if resolved_impl == "warp":
            opt_impl = getattr(mjx_model.opt, "_impl", None)
            if opt_impl is not None and hasattr(opt_impl, "warn_overflow"):
                mjx_model = mjx_model.replace(
                    opt=mjx_model.opt.replace(
                        _impl=opt_impl.replace(warn_overflow=0)
                    )
                )
        self._mjx_model = mjx_model
        self._action_scale = float(action_scale)
        self._naconmax = int(naconmax)
        self._naccdmax = resolved_naccdmax
        self._njmax = int(njmax)

        # Introspect Franka Panda proprioceptive indices & TCP site.
        self._gripper_site_id = find_gripper_site_id(mj_model)
        arm_qpos_idx, arm_qvel_idx = find_panda_arm_indices(mj_model)
        self._arm_qpos_idx = jnp.asarray(arm_qpos_idx, dtype=jnp.int32)
        self._arm_qvel_idx = jnp.asarray(arm_qvel_idx, dtype=jnp.int32)

        # Load initial keyframe and actuator limits.
        key = mj_model.keyframe(keyframe_name)
        self._init_q = jnp.asarray(key.qpos, dtype=jnp.float32)
        self._init_ctrl = jnp.asarray(key.ctrl, dtype=jnp.float32)
        lowers, uppers = mj_model.actuator_ctrlrange.T
        self._lowers = jnp.asarray(lowers, dtype=jnp.float32)
        self._uppers = jnp.asarray(uppers, dtype=jnp.float32)

        # Frozen Method A keypoint geometry & active entity slot mask.
        if not (1 <= self.num_entities <= METHOD_A_CONFIG.max_entities):
            raise ValueError(
                f"num_entities must be in [1, {METHOD_A_CONFIG.max_entities}], "
                f"got {self.num_entities}."
            )
        self._local_kp = jnp.asarray(LOCAL_KEYPOINTS, dtype=jnp.float32)
        mask = np.zeros((METHOD_A_CONFIG.max_entities,), dtype=np.float32)
        mask[: self.num_entities] = 1.0
        self._entity_mask = jnp.asarray(mask, dtype=jnp.float32)

    @property
    def xml_path(self) -> str:
        return self._xml_path

    @property
    def action_size(self) -> int:
        return int(self._mjx_model.nu)

    @property
    def observation_size(self) -> int:
        return UNIFIED_OBS_DIM

    @property
    def mj_model(self) -> mujoco.MjModel:
        return self._mj_model

    @property
    def mjx_model(self) -> mjx.Model:
        return self._mjx_model

    @property
    def backend(self) -> str:
        return "mjx"

    def _make_base_data(self) -> mjx.Data:
        """Create a fresh MJX Data initialized at the task keyframe."""
        kwargs: Dict[str, Any] = {
            "qpos": self._init_q,
            "qvel": jnp.zeros((self._mjx_model.nv,), dtype=jnp.float32),
            "ctrl": self._init_ctrl,
            "impl": self._mjx_model.impl.value,
            "naconmax": self._naconmax,
            "njmax": self._njmax,
        }
        if self._naccdmax is not None:
            kwargs["naccdmax"] = self._naccdmax
        return mjx_env.make_data(self._mj_model, **kwargs)

    def _pack_single_entity_keypoints(
        self, pos: jax.Array, mat: jax.Array
    ) -> jax.Array:
        """Pack one entity's keypoints into slot 0 of shape (M_max, K, 3)."""
        kp_0 = pose_to_keypoints(pos, mat, self._local_kp, xp=jnp)
        return (
            jnp.zeros(
                (METHOD_A_CONFIG.max_entities, NUM_KEYPOINTS, 3),
                dtype=jnp.float32,
            )
            .at[0]
            .set(kp_0)
        )

    def _pack_single_entity_pos(self, pos: jax.Array) -> jax.Array:
        """Pack one entity's grasp position into slot 0 of shape (M_max, 3)."""
        return (
            jnp.zeros((METHOD_A_CONFIG.max_entities, 3), dtype=jnp.float32)
            .at[0]
            .set(pos)
        )

    @abc.abstractmethod
    def _sample_task_reset(
        self, rng: jax.Array, base_data: mjx.Data
    ) -> Tuple[mjx.Data, jax.Array]:
        """Sample initial task state and goals.

        Returns:
            (updated_data, goal_keypoints) where `goal_keypoints` has shape
            `(METHOD_A_CONFIG.max_entities, NUM_KEYPOINTS, 3)` and dtype float32.
        """

    @abc.abstractmethod
    def _extract_entities(self, data: mjx.Data) -> Tuple[jax.Array, jax.Array]:
        """Extract current `(grasp_positions, obj_keypoints)` from MJX data.

        Returns:
            grasp_positions: shape `(M_max, 3)`, float32.
            obj_keypoints: shape `(M_max, NUM_KEYPOINTS, 3)`, float32.
        """

    @abc.abstractmethod
    def _check_out_of_bounds(self, data: mjx.Data) -> jax.Array:
        """Return a boolean scalar JAX array indicating an out-of-bounds state."""

    def _compute_obs_and_reward(
        self,
        data: mjx.Data,
        goal_keypoints: jax.Array,
        action: jax.Array,
    ) -> Tuple[jax.Array, jax.Array, Dict[str, jax.Array]]:
        arm_qpos = data.qpos[self._arm_qpos_idx]
        arm_qvel = data.qvel[self._arm_qvel_idx]
        ee_pos = data.site_xpos[self._gripper_site_id]
        ee_mat = data.site_xmat[self._gripper_site_id]

        grasp_positions, obj_keypoints = self._extract_entities(data)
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
        return jnp.asarray(obs, dtype=jnp.float32), reward, metrics

    def reset(self, rng: jax.Array) -> mjx_env.State:
        base_data = self._make_base_data()
        data, goal_keypoints = self._sample_task_reset(rng, base_data)
        data = mjx.forward(self._mjx_model, data)

        goal_keypoints = jnp.asarray(goal_keypoints, dtype=jnp.float32)
        zero_action = jnp.zeros((PANDA_ACTION_DIM,), dtype=jnp.float32)
        obs, _, metrics = self._compute_obs_and_reward(
            data=data,
            goal_keypoints=goal_keypoints,
            action=zero_action,
        )

        info: Dict[str, Any] = {
            "ma_goal_keypoints": goal_keypoints,
            "ma_last_action": zero_action,
        }
        return mjx_env.State(
            data=data,
            obs=obs,
            reward=jnp.zeros((), dtype=jnp.float32),
            done=jnp.zeros((), dtype=jnp.float32),
            metrics=metrics,
            info=info,
        )

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        action = jnp.asarray(action, dtype=jnp.float32)
        delta = action * self._action_scale
        ctrl = jnp.clip(state.data.ctrl + delta, self._lowers, self._uppers)
        data = mjx_env.step(self._mjx_model, state.data, ctrl, self.n_substeps)

        goal_keypoints = state.info["ma_goal_keypoints"]
        obs, reward, metrics = self._compute_obs_and_reward(
            data=data,
            goal_keypoints=goal_keypoints,
            action=action,
        )

        oob = self._check_out_of_bounds(data)
        has_nan = jnp.any(jnp.isnan(data.qpos)) | jnp.any(jnp.isnan(data.qvel))
        done = jnp.asarray(oob | has_nan, dtype=jnp.float32)

        info = dict(state.info)
        info["ma_goal_keypoints"] = goal_keypoints
        info["ma_last_action"] = action

        return state.replace(
            data=data,
            obs=obs,
            reward=jnp.asarray(reward, dtype=jnp.float32),
            done=done,
            metrics=metrics,
            info=info,
        )
