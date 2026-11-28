"""Family 7: Multi-Stage Mechanical & Interdependent Tasks (M=2).

Implements Tasks #45-#50 (`multi_stage_interdependent`, M=2). In every task
Entity 1 is the *prerequisite* (blocker, lid, drawer, gate, latch bolt) and
Entity 2 is the *main* object (cube or door):

- #45 ClearBlockerAndPushCube   (★★★)
- #46 RemoveLidAndExtractCube   (★★★★)
- #47 OpenDrawerAndPlaceCube    (★★★★)
- #48 OpenDrawerAndRetrieveCube (★★★★)
- #49 LiftGateAndPushCube       (★★★★)
- #50 SlideLatchAndOpenDoor     (★★★★★)

Design rules (shared with the rest of the 50-task bank):
- Strictly frozen Method A reward + unified 155-D observation from
  `MethodACustomPandaEnv` (no per-task reward terms, stage bonuses or gating).
- Interdependence is enforced purely by MuJoCo contact physics: while Entity 1
  sits in its start pose, Entity 2's goal pose is physically occupied, enclosed
  or locked. Light joint friction (`frictionloss`), damping and joint stops keep
  Entity 1 in its solved pose while the robot works on Entity 2.
- Primitive geoms only; free / slide / hinge joints only; K=4 keypoints/entity.
- Collision bits: static scenery and articulated links use `contype=2,
  conaffinity=1` (they never jam each other, the joint does the work), free
  objects use `contype=3, conaffinity=3`, and the Panda collision geoms use
  `contype=0, conaffinity=3`, so the arm collides solidly with everything (no
  ghosting). Task #50 adds collision bit 4 between the latch bolt
  (`contype=6`) and the door strike tab (`conaffinity=5`) so the engaged bolt
  physically blocks the door.
- Static scenery geoms live directly in `<worldbody>` (body 0), so objects
  resting on boxes/cabinets never register as robot/object contacts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import jax
import jax.numpy as jnp
from mujoco import mjx

from curriculum_learning.env_base import find_target_mocap_id
from curriculum_learning.rewards import (
    METHOD_A_CONFIG,
    NUM_KEYPOINTS,
    pose_to_keypoints,
    quat_to_mat,
)
from curriculum_learning.tasks.custom_panda_base import MethodACustomPandaEnv


_SKILL_FAMILY = "multi_stage_interdependent"

# Shared collision-free Panda home pose (gripper TCP at ~(0.60, 0.00, 0.34)).
_HOME_ARM_QPOS = "0 0.15 0 -1.85 0 2.0 -0.7853 0.04 0.04"
_HOME_CTRL = "0 0.15 0 -1.85 0 2.0 -0.7853 0.04"
# Retracted, higher home (TCP at ~(0.465, 0.00, 0.29)) for the tall door cabinet so
# that +/-10 deg arm jitter can never touch the 26 cm cabinet top.
_HOME_ARM_QPOS_HIGH = "0 -0.2 0 -2.4 0 2.2 -0.7853 0.04 0.04"
_HOME_CTRL_HIGH = "0 -0.2 0 -2.4 0 2.2 -0.7853 0.04"

_IDENTITY_QUAT = (1.0, 0.0, 0.0, 0.0)


# ---------------------------------------------------------------------------
# Kinematics helpers
# ---------------------------------------------------------------------------


def _axis_angle_to_quat(axis: jax.Array, angle: jax.Array) -> jax.Array:
    """Convert unit rotation `axis` (3,) and scalar `angle` (rad) to MuJoCo [w, x, y, z]."""
    half = 0.5 * jnp.asarray(angle, dtype=jnp.float32)
    u = jnp.asarray(axis, dtype=jnp.float32)
    u = u / jnp.sqrt(jnp.sum(u * u) + 1e-12)
    s = jnp.sin(half)
    return jnp.array([jnp.cos(half), u[0] * s, u[1] * s, u[2] * s], dtype=jnp.float32)


def _hinge_target_pose(
    pivot_world: jax.Array,
    site_local: jax.Array,
    axis: jax.Array,
    angle: jax.Array,
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Exact world `(site_pos, body_mat, body_quat)` of a hinged body at `angle`.

    Assumes the hinged body frame sits on the hinge pivot with identity
    orientation at joint angle 0 (true for every hinge in this module).
    """
    quat = _axis_angle_to_quat(axis, angle)
    mat = quat_to_mat(quat, xp=jnp)
    pos = pivot_world + mat @ site_local
    return pos, mat, quat


# ---------------------------------------------------------------------------
# Shared M=2 base class
# ---------------------------------------------------------------------------


class _MultiStageBase(MethodACustomPandaEnv):
    """Shared plumbing for the M=2 multi-stage tasks (reward/obs stay frozen)."""

    skill_family = _SKILL_FAMILY
    num_entities = 2

    _XML: str = ""
    _XML_PATH: str = "<multi_stage_xml>"
    _CONFIG_CLS: Any = None

    def __init__(
        self,
        task_config: Optional[Any] = None,
        impl: str = "auto",
        naconmax: Optional[int] = None,
        naccdmax: Optional[int] = None,
    ):
        cfg = task_config or self._CONFIG_CLS()
        effective_impl = (
            cfg.impl if (impl == "auto" and cfg.impl != "auto") else impl
        )
        self.task_config = cfg

        super().__init__(
            xml_string=self._XML,
            keyframe_name="home",
            xml_path=self._XML_PATH,
            episode_length=cfg.episode_length,
            action_scale=cfg.action_scale,
            impl=effective_impl,
            naconmax=(cfg.naconmax if naconmax is None else int(naconmax)),
            naccdmax=(cfg.naccdmax if naccdmax is None else int(naccdmax)),
            njmax=cfg.njmax,
        )
        self._mocap_e1_id = find_target_mocap_id(
            self._mj_model, candidates=("mocap_target_e1",)
        )
        self._mocap_e2_id = find_target_mocap_id(
            self._mj_model, candidates=("mocap_target_e2",)
        )
        self._setup_task()

    # -- model introspection helpers ------------------------------------------------

    def _body_id(self, name: str) -> int:
        return int(self._mj_model.body(name).id)

    def _site_id(self, name: str) -> int:
        return int(self._mj_model.site(name).id)

    def _joint_qpos_adr(self, name: str) -> int:
        return int(self._mj_model.jnt_qposadr[self._mj_model.joint(name).id])

    def _setup_task(self) -> None:  # pragma: no cover - overridden by every task
        raise NotImplementedError

    # -- reset helpers --------------------------------------------------------------

    def _jitter_arm(
        self, rng: jax.Array, base_data: mjx.Data
    ) -> Tuple[jax.Array, jax.Array]:
        """Light uniform joint jitter around the collision-free home pose."""
        eps = jnp.deg2rad(
            jnp.asarray(self.task_config.arm_perturb_deg, dtype=jnp.float32)
        )
        perturb = jax.random.uniform(rng, (7,), minval=-eps, maxval=eps, dtype=jnp.float32)
        qpos = base_data.qpos.at[:7].set(self._init_q[:7] + perturb)
        ctrl = base_data.ctrl.at[:7].set(self._init_ctrl[:7] + perturb)
        ctrl = jnp.clip(ctrl, self._lowers, self._uppers)
        return qpos, ctrl

    @staticmethod
    def _set_free_pose(qpos: jax.Array, qpos_adr: int, pos: jax.Array) -> jax.Array:
        pose = jnp.concatenate(
            [jnp.asarray(pos, dtype=jnp.float32), jnp.asarray(_IDENTITY_QUAT, dtype=jnp.float32)]
        )
        return qpos.at[qpos_adr : qpos_adr + 7].set(pose)

    @staticmethod
    def _uniform_xy(
        rng: jax.Array, center: Tuple[float, float], jitter: Tuple[float, float]
    ) -> jax.Array:
        lo = jnp.array([center[0] - jitter[0], center[1] - jitter[1]], dtype=jnp.float32)
        hi = jnp.array([center[0] + jitter[0], center[1] + jitter[1]], dtype=jnp.float32)
        return jax.random.uniform(rng, (2,), minval=lo, maxval=hi)

    def _finish_reset(
        self,
        base_data: mjx.Data,
        qpos: jax.Array,
        ctrl: jax.Array,
        goal_e1: Tuple[jax.Array, jax.Array, jax.Array],
        goal_e2: Tuple[jax.Array, jax.Array, jax.Array],
    ) -> Tuple[mjx.Data, jax.Array]:
        """Write qpos/ctrl + goal mocap markers and pack the (M_max, K, 3) goal keypoints.

        `goal_e*` are `(kp_origin_pos, body_mat, body_quat)` tuples in world frame.
        """
        mocap_pos = base_data.mocap_pos
        mocap_quat = base_data.mocap_quat
        for mocap_id, (pos, _, quat) in (
            (self._mocap_e1_id, goal_e1),
            (self._mocap_e2_id, goal_e2),
        ):
            if mocap_id is not None:
                mocap_pos = mocap_pos.at[mocap_id].set(pos)
                mocap_quat = mocap_quat.at[mocap_id].set(quat)

        data = base_data.replace(
            qpos=qpos,
            qvel=jnp.zeros_like(base_data.qvel),
            ctrl=ctrl,
            mocap_pos=mocap_pos,
            mocap_quat=mocap_quat,
        )
        goal_keypoints = self._pack_two(
            pose_to_keypoints(goal_e1[0], goal_e1[1], self._local_kp, xp=jnp),
            pose_to_keypoints(goal_e2[0], goal_e2[1], self._local_kp, xp=jnp),
        )
        return data, goal_keypoints

    # -- entity packing -------------------------------------------------------------

    @staticmethod
    def _pack_two(a: jax.Array, b: jax.Array) -> jax.Array:
        out = jnp.zeros((METHOD_A_CONFIG.max_entities,) + a.shape, dtype=jnp.float32)
        return out.at[0].set(a).at[1].set(b)

    def _entity_frames(
        self, data: mjx.Data
    ) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        """Return `(grasp_1, kp_pos_1, kp_mat_1, grasp_2, kp_pos_2, kp_mat_2)`."""
        raise NotImplementedError  # pragma: no cover

    def _extract_entities(self, data: mjx.Data) -> Tuple[jax.Array, jax.Array]:
        g1, p1, m1, g2, p2, m2 = self._entity_frames(data)
        grasp_positions = self._pack_two(g1, g2)
        obj_keypoints = self._pack_two(
            pose_to_keypoints(p1, m1, self._local_kp, xp=jnp),
            pose_to_keypoints(p2, m2, self._local_kp, xp=jnp),
        )
        return grasp_positions, obj_keypoints

    def _check_out_of_bounds(self, data: mjx.Data) -> jax.Array:
        _, p1, _, _, p2, _ = self._entity_frames(data)
        pts = jnp.stack([p1, p2], axis=0)
        return jnp.any(jnp.abs(pts) > 1.2) | jnp.any(pts[:, 2] < -0.05)


# ---------------------------------------------------------------------------
# Task #45: ClearBlockerAndPushCube (★★★, M=2)
# ---------------------------------------------------------------------------
#
# A 2.5 cm-high railed lane runs along +x and dead-ends at an end wall. A heavy
# orange blocking bar sits across the lane end directly ON the cube's target
# spot (bar x in [0.57, 0.62] overlaps cube target x in [0.60, 0.64]); pushing
# the cube into the bar only jams the bar against the end wall (cube center
# <= 0.575, i.e. >= 4.5 cm from target), and stacking the cube on the bar is
# >= 4 cm too high. The rails stop at x=0.56, leaving side openings so the bar
# can be pushed or carried sideways out of the lane onto a side zone (Entity 1), after
# which the cube is pushed down the lane to the end-wall target (Entity 2).

_CLEAR_BLOCKER_XML = f"""<mujoco model="panda clear blocker and push cube">
  <include file="mjx_scene.xml"/>

  <worldbody>
    <camera name="side" pos="0.50 1.25 0.50" xyaxes="-0.99 0.14 0.00 0.00 0.00 1.00"/>

    <!-- Static lane: approach rails (x in [0.34, 0.56]) + 1.8 cm end wall (x in [0.645, 0.665]) -->
    <geom name="rail_left" type="box" pos="0.45 -0.06 0.0125" size="0.11 0.01 0.0125"
          rgba="0.40 0.40 0.45 1" contype="2" conaffinity="1" solref="0.01 1"/>
    <geom name="rail_right" type="box" pos="0.45 0.06 0.0125" size="0.11 0.01 0.0125"
          rgba="0.40 0.40 0.45 1" contype="2" conaffinity="1" solref="0.01 1"/>
    <geom name="end_wall" type="box" pos="0.655 0 0.009" size="0.01 0.07 0.009"
          rgba="0.32 0.32 0.37 1" contype="2" conaffinity="1" solref="0.01 1"/>

    <!-- Entity 1: blocking bar (5 x 9 x 4 cm) across the lane end, on the cube target -->
    <body name="blocker" pos="0.595 0 0.0205">
      <freejoint name="blocker_joint"/>
      <geom name="blocker_geom" type="box" size="0.025 0.045 0.02" mass="0.15" condim="3"
            friction="1 .03 .003" rgba="0.95 0.55 0.1 1" contype="3" conaffinity="3" solref="0.01 1"/>
      <site name="blocker_site" pos="0 0 0" size="0.01" rgba="0.95 0.55 0.1 0.5"/>
    </body>

    <!-- Entity 2: cube to push down the lane -->
    <body name="cube" pos="0.42 0 0.0205">
      <freejoint name="cube_joint"/>
      <geom name="cube_geom" type="box" size="0.02 0.02 0.02" condim="3"
            friction="1 .03 .003" rgba="0.15 0.45 0.95 1" contype="3" conaffinity="3" solref="0.01 1"/>
      <site name="cube_site" pos="0 0 0" size="0.01" rgba="0.15 0.45 0.95 0.5"/>
    </body>

    <body mocap="true" name="mocap_target_e1" pos="0.60 -0.18 0.02">
      <geom type="box" size="0.025 0.045 0.02" rgba="0.95 0.55 0.1 0.25" contype="0" conaffinity="0"/>
    </body>
    <body mocap="true" name="mocap_target_e2" pos="0.62 0 0.02">
      <geom type="box" size="0.02 0.02 0.02" rgba="0.15 0.45 0.95 0.25" contype="0" conaffinity="0"/>
    </body>
  </worldbody>

  <keyframe>
    <key name="home"
      qpos="{_HOME_ARM_QPOS} 0.595 0 0.0205 1 0 0 0 0.42 0 0.0205 1 0 0 0"
      ctrl="{_HOME_CTRL}"/>
  </keyframe>
</mujoco>
"""


@dataclass(frozen=True)
class ClearBlockerAndPushCubeConfig:
    """Geometry and randomization for ClearBlockerAndPushCube (reward stays frozen)."""

    episode_length: int = 200
    blocker_start: Tuple[float, float, float] = (0.595, 0.0, 0.0205)
    blocker_goal_x: float = 0.60
    blocker_goal_abs_y: float = 0.18          # side zone left OR right of the lane
    blocker_goal_jitter_xy: Tuple[float, float] = (0.01, 0.015)
    blocker_half_height: float = 0.02
    cube_spawn_center: Tuple[float, float] = (0.42, 0.0)
    cube_spawn_jitter_xy: Tuple[float, float] = (0.02, 0.01)
    cube_goal: Tuple[float, float, float] = (0.62, 0.0, 0.02)
    cube_half_height: float = 0.02
    arm_perturb_deg: float = 10.0
    action_scale: float = 0.04
    impl: str = "auto"
    naconmax: int = 24 * 1024
    naccdmax: int = 24 * 1024
    njmax: int = 128


class ClearBlockerAndPushCube(_MultiStageBase):
    """Task #45 (★★★, M=2): Clear the blocking bar to a side zone, then push the cube to the lane end."""

    task_name = "ClearBlockerAndPushCube"
    est_difficulty = 3

    _XML = _CLEAR_BLOCKER_XML
    _XML_PATH = "<custom:clear_blocker_and_push_cube>"
    _CONFIG_CLS = ClearBlockerAndPushCubeConfig

    def _setup_task(self) -> None:
        self._blocker_body_id = self._body_id("blocker")
        self._cube_body_id = self._body_id("cube")
        self._blocker_qpos_adr = self._joint_qpos_adr("blocker_joint")
        self._cube_qpos_adr = self._joint_qpos_adr("cube_joint")

    def _sample_task_reset(
        self, rng: jax.Array, base_data: mjx.Data
    ) -> Tuple[mjx.Data, jax.Array]:
        cfg = self.task_config
        rng_cube, rng_goal, rng_side, rng_arm = jax.random.split(rng, 4)

        cube_xy = self._uniform_xy(rng_cube, cfg.cube_spawn_center, cfg.cube_spawn_jitter_xy)
        cube_pos = jnp.array([cube_xy[0], cube_xy[1], cfg.cube_half_height + 5e-4])
        blocker_pos = jnp.asarray(cfg.blocker_start, dtype=jnp.float32)

        side = jnp.where(jax.random.uniform(rng_side, ()) < 0.5, -1.0, 1.0)
        goal_xy = self._uniform_xy(rng_goal, (0.0, 0.0), cfg.blocker_goal_jitter_xy)
        blocker_goal = jnp.array(
            [
                cfg.blocker_goal_x + goal_xy[0],
                side * cfg.blocker_goal_abs_y + goal_xy[1],
                cfg.blocker_half_height,
            ],
            dtype=jnp.float32,
        )
        cube_goal = jnp.asarray(cfg.cube_goal, dtype=jnp.float32)

        qpos, ctrl = self._jitter_arm(rng_arm, base_data)
        qpos = self._set_free_pose(qpos, self._blocker_qpos_adr, blocker_pos)
        qpos = self._set_free_pose(qpos, self._cube_qpos_adr, cube_pos)

        eye = jnp.eye(3, dtype=jnp.float32)
        quat = jnp.asarray(_IDENTITY_QUAT, dtype=jnp.float32)
        return self._finish_reset(
            base_data, qpos, ctrl, (blocker_goal, eye, quat), (cube_goal, eye, quat)
        )

    def _entity_frames(self, data: mjx.Data):
        pb = data.xpos[self._blocker_body_id]
        pc = data.xpos[self._cube_body_id]
        return (
            pb, pb, data.xmat[self._blocker_body_id],
            pc, pc, data.xmat[self._cube_body_id],
        )


# ---------------------------------------------------------------------------
# Task #46: RemoveLidAndExtractCube (★★★★, M=2)
# ---------------------------------------------------------------------------
#
# Static open-top box (inner 12 x 12 cm, walls 4.6 cm high) holds a 4 cm cube.
# A flat 15 x 15 cm lid (with a 3 cm graspable knob) rests on the wall tops and
# fully covers the opening, so the cube is enclosed until the lid is lifted /
# slid off and placed on Pad A (Entity 1); the cube is then extracted onto
# Pad B (Entity 2).

_REMOVE_LID_XML = f"""<mujoco model="panda remove lid and extract cube">
  <include file="mjx_scene.xml"/>

  <worldbody>
    <camera name="side" pos="0.50 1.25 0.50" xyaxes="-0.99 0.14 0.00 0.00 0.00 1.00"/>

    <!-- Static open-top box centered at (0.58, 0): inner x/y in [-0.06, 0.06], z in [0, 0.046] -->
    <geom name="box_front" type="box" pos="0.515 0 0.023" size="0.005 0.07 0.023"
          rgba="0.45 0.36 0.28 1" contype="2" conaffinity="1" solref="0.01 1"/>
    <geom name="box_back" type="box" pos="0.645 0 0.023" size="0.005 0.07 0.023"
          rgba="0.45 0.36 0.28 1" contype="2" conaffinity="1" solref="0.01 1"/>
    <geom name="box_left" type="box" pos="0.58 -0.065 0.023" size="0.06 0.005 0.023"
          rgba="0.40 0.32 0.25 1" contype="2" conaffinity="1" solref="0.01 1"/>
    <geom name="box_right" type="box" pos="0.58 0.065 0.023" size="0.06 0.005 0.023"
          rgba="0.40 0.32 0.25 1" contype="2" conaffinity="1" solref="0.01 1"/>

    <!-- Entity 1: flat lid resting on the box walls + graspable knob on top -->
    <body name="lid" pos="0.58 0 0.0525">
      <freejoint name="lid_joint"/>
      <geom name="lid_slab" type="box" size="0.075 0.075 0.006" mass="0.12" condim="3"
            friction="1 .03 .003" rgba="0.95 0.55 0.1 1" contype="3" conaffinity="3" solref="0.01 1"/>
      <geom name="lid_knob" type="box" pos="0 0 0.021" size="0.015 0.015 0.015" mass="0.02" condim="3"
            friction="1.2 .03 .003" rgba="0.85 0.45 0.05 1" contype="3" conaffinity="3" solref="0.01 1"/>
      <site name="lid_site" pos="0 0 0" size="0.01" rgba="0.95 0.55 0.1 0.5"/>
      <site name="lid_grasp_site" pos="0 0 0.021" size="0.01" rgba="0.95 0.55 0.1 0.5"/>
    </body>

    <!-- Entity 2: cube inside the box -->
    <body name="cube" pos="0.58 0 0.0205">
      <freejoint name="cube_joint"/>
      <geom name="cube_geom" type="box" size="0.02 0.02 0.02" condim="3"
            friction="1 .03 .003" rgba="0.15 0.45 0.95 1" contype="3" conaffinity="3" solref="0.01 1"/>
      <site name="cube_site" pos="0 0 0" size="0.01" rgba="0.15 0.45 0.95 0.5"/>
    </body>

    <body mocap="true" name="mocap_target_e1" pos="0.42 -0.20 0.006">
      <geom type="box" size="0.075 0.075 0.006" rgba="0.95 0.55 0.1 0.25" contype="0" conaffinity="0"/>
    </body>
    <body mocap="true" name="mocap_target_e2" pos="0.45 0.17 0.02">
      <geom type="box" size="0.02 0.02 0.02" rgba="0.15 0.45 0.95 0.25" contype="0" conaffinity="0"/>
    </body>
  </worldbody>

  <keyframe>
    <key name="home"
      qpos="{_HOME_ARM_QPOS} 0.58 0 0.0525 1 0 0 0 0.58 0 0.0205 1 0 0 0"
      ctrl="{_HOME_CTRL}"/>
  </keyframe>
</mujoco>
"""


@dataclass(frozen=True)
class RemoveLidAndExtractCubeConfig:
    """Geometry and randomization for RemoveLidAndExtractCube (reward stays frozen)."""

    episode_length: int = 200
    lid_start: Tuple[float, float, float] = (0.58, 0.0, 0.0525)
    lid_goal_center: Tuple[float, float] = (0.42, -0.20)   # Pad A
    lid_goal_jitter_xy: Tuple[float, float] = (0.02, 0.02)
    lid_half_thickness: float = 0.006
    cube_spawn_center: Tuple[float, float] = (0.58, 0.0)   # inside the box
    cube_spawn_jitter_xy: Tuple[float, float] = (0.008, 0.008)
    cube_goal_center: Tuple[float, float] = (0.45, 0.17)   # Pad B
    cube_goal_jitter_xy: Tuple[float, float] = (0.02, 0.02)
    cube_half_height: float = 0.02
    arm_perturb_deg: float = 10.0
    action_scale: float = 0.04
    impl: str = "auto"
    naconmax: int = 24 * 1024
    naccdmax: int = 24 * 1024
    njmax: int = 128


class RemoveLidAndExtractCube(_MultiStageBase):
    """Task #46 (★★★★, M=2): Lift the lid off the box onto Pad A, then extract the cube onto Pad B."""

    task_name = "RemoveLidAndExtractCube"
    est_difficulty = 4

    _XML = _REMOVE_LID_XML
    _XML_PATH = "<custom:remove_lid_and_extract_cube>"
    _CONFIG_CLS = RemoveLidAndExtractCubeConfig

    def _setup_task(self) -> None:
        self._lid_body_id = self._body_id("lid")
        self._lid_grasp_site_id = self._site_id("lid_grasp_site")
        self._cube_body_id = self._body_id("cube")
        self._lid_qpos_adr = self._joint_qpos_adr("lid_joint")
        self._cube_qpos_adr = self._joint_qpos_adr("cube_joint")

    def _sample_task_reset(
        self, rng: jax.Array, base_data: mjx.Data
    ) -> Tuple[mjx.Data, jax.Array]:
        cfg = self.task_config
        rng_cube, rng_lg, rng_cg, rng_arm = jax.random.split(rng, 4)

        cube_xy = self._uniform_xy(rng_cube, cfg.cube_spawn_center, cfg.cube_spawn_jitter_xy)
        cube_pos = jnp.array([cube_xy[0], cube_xy[1], cfg.cube_half_height + 5e-4])
        lid_pos = jnp.asarray(cfg.lid_start, dtype=jnp.float32)

        lid_goal_xy = self._uniform_xy(rng_lg, cfg.lid_goal_center, cfg.lid_goal_jitter_xy)
        lid_goal = jnp.array([lid_goal_xy[0], lid_goal_xy[1], cfg.lid_half_thickness])
        cube_goal_xy = self._uniform_xy(rng_cg, cfg.cube_goal_center, cfg.cube_goal_jitter_xy)
        cube_goal = jnp.array([cube_goal_xy[0], cube_goal_xy[1], cfg.cube_half_height])

        qpos, ctrl = self._jitter_arm(rng_arm, base_data)
        qpos = self._set_free_pose(qpos, self._lid_qpos_adr, lid_pos)
        qpos = self._set_free_pose(qpos, self._cube_qpos_adr, cube_pos)

        eye = jnp.eye(3, dtype=jnp.float32)
        quat = jnp.asarray(_IDENTITY_QUAT, dtype=jnp.float32)
        return self._finish_reset(
            base_data, qpos, ctrl, (lid_goal, eye, quat), (cube_goal, eye, quat)
        )

    def _entity_frames(self, data: mjx.Data):
        pc = data.xpos[self._cube_body_id]
        return (
            data.site_xpos[self._lid_grasp_site_id],
            data.xpos[self._lid_body_id],
            data.xmat[self._lid_body_id],
            pc, pc, data.xmat[self._cube_body_id],
        )


# ---------------------------------------------------------------------------
# Tasks #47 / #48: low enclosed drawer cabinet shared by both drawer tasks
# ---------------------------------------------------------------------------
#
# Static cabinet: x in [0.64, 0.95], y in [-0.18, 0.18], z in [0, 0.12]
# (top slab z in [0.11, 0.12]). Sliding drawer tray (front panel x in
# [0.64, 0.66] when closed, z in [0.005, 0.105]; floor top at z=0.055; 5 cm
# walls up to z=0.105) slides along -x on a prismatic joint (range [-0.27, 0]).
# When closed, the tray interior is enclosed by the front panel, the tray walls
# and the cabinet top slab (5 mm gap), so nothing can be placed in / taken out.
# The raised tray floor puts the in-drawer cube height (z=0.075) 5.5 cm above a
# tabletop cube, so the in-drawer goal can never be satisfied by a cube resting
# on the table in front of a closed drawer.

_DRAWER_X0 = 0.64            # cabinet front plane / closed drawer body x
_DRAWER_BODY_Z = 0.06
_DRAWER_HANDLE_LOCAL = (-0.08, 0.0, 0.02)
_DRAWER_CUBE_Z = 0.075       # cube center height when resting on the tray floor


def _drawer_cube_xml(model_name: str, cube_pos: Tuple[float, float, float]) -> str:
    cx, cy, cz = cube_pos
    return f"""<mujoco model="{model_name}">
  <include file="mjx_scene.xml"/>

  <worldbody>
    <camera name="side" pos="0.50 1.25 0.50" xyaxes="-0.99 0.14 0.00 0.00 0.00 1.00"/>

    <!-- Static enclosed cabinet housing (x in [0.64, 0.95], z in [0, 0.12]) -->
    <geom name="cab_top" type="box" pos="0.795 0 0.115" size="0.155 0.18 0.005"
          rgba="0.45 0.36 0.28 1" contype="2" conaffinity="1" solref="0.01 1"/>
    <geom name="cab_left" type="box" pos="0.795 -0.17 0.055" size="0.155 0.01 0.055"
          rgba="0.40 0.32 0.25 1" contype="2" conaffinity="1" solref="0.01 1"/>
    <geom name="cab_right" type="box" pos="0.795 0.17 0.055" size="0.155 0.01 0.055"
          rgba="0.40 0.32 0.25 1" contype="2" conaffinity="1" solref="0.01 1"/>
    <geom name="cab_back" type="box" pos="0.94 0 0.055" size="0.01 0.16 0.055"
          rgba="0.38 0.30 0.23 1" contype="2" conaffinity="1" solref="0.01 1"/>

    <!-- Entity 1: sliding drawer tray + standoff green handle facing the robot (-x) -->
    <body name="drawer" pos="{_DRAWER_X0} 0 {_DRAWER_BODY_Z}">
      <joint name="drawer_slide" type="slide" axis="1 0 0" range="-0.27 0.0"
             limited="true" damping="2.0" frictionloss="1.0"/>
      <geom name="drawer_front" type="box" pos="0.01 0 -0.005" size="0.01 0.155 0.05"
            rgba="0.65 0.55 0.44 1" contype="2" conaffinity="1" solref="0.01 1" mass="0.3"/>
      <geom name="drawer_floor" type="box" pos="0.145 0 -0.01" size="0.125 0.15 0.005"
            rgba="0.58 0.48 0.38 1" contype="2" conaffinity="1" solref="0.01 1" mass="0.2"/>
      <geom name="drawer_left" type="box" pos="0.145 -0.145 0.02" size="0.125 0.008 0.025"
            rgba="0.58 0.48 0.38 1" contype="2" conaffinity="1" solref="0.01 1" mass="0.1"/>
      <geom name="drawer_right" type="box" pos="0.145 0.145 0.02" size="0.125 0.008 0.025"
            rgba="0.58 0.48 0.38 1" contype="2" conaffinity="1" solref="0.01 1" mass="0.1"/>
      <geom name="drawer_back" type="box" pos="0.27 0 0.02" size="0.008 0.15 0.025"
            rgba="0.58 0.48 0.38 1" contype="2" conaffinity="1" solref="0.01 1" mass="0.1"/>
      <!-- Standoff posts + green handle bar 8 cm in front of the drawer face (6 cm finger clearance) -->
      <geom name="handle_post_l" type="box" pos="-0.04 -0.055 0.02" size="0.04 0.008 0.008"
            rgba="0.25 0.25 0.25 1" contype="2" conaffinity="1" solref="0.01 1" mass="0.02"/>
      <geom name="handle_post_r" type="box" pos="-0.04 0.055 0.02" size="0.04 0.008 0.008"
            rgba="0.25 0.25 0.25 1" contype="2" conaffinity="1" solref="0.01 1" mass="0.02"/>
      <geom name="drawer_handle" type="box" pos="-0.08 0 0.02" size="0.01 0.068 0.01"
            condim="3" friction="1.2 0.03 0.003" rgba="0.1 0.85 0.2 1"
            contype="2" conaffinity="1" solref="0.01 1" mass="0.05"/>
      <site name="drawer_handle_site" pos="-0.08 0 0.02" size="0.012" rgba="0.1 0.9 0.2 0.5"/>
    </body>

    <!-- Entity 2: cube -->
    <body name="cube" pos="{cx} {cy} {cz}">
      <freejoint name="cube_joint"/>
      <geom name="cube_geom" type="box" size="0.02 0.02 0.02" condim="3"
            friction="1 .03 .003" rgba="0.15 0.45 0.95 1" contype="3" conaffinity="3" solref="0.01 1"/>
      <site name="cube_site" pos="0 0 0" size="0.01" rgba="0.15 0.45 0.95 0.5"/>
    </body>

    <body mocap="true" name="mocap_target_e1" pos="0.40 0 0.08">
      <geom type="box" size="0.01 0.068 0.01" rgba="1 0.1 0.1 0.35" contype="0" conaffinity="0"/>
    </body>
    <body mocap="true" name="mocap_target_e2" pos="0.57 0 0.075">
      <geom type="box" size="0.02 0.02 0.02" rgba="0.15 0.45 0.95 0.25" contype="0" conaffinity="0"/>
    </body>
  </worldbody>

  <keyframe>
    <key name="home"
      qpos="{_HOME_ARM_QPOS} 0.0 {cx} {cy} {cz} 1 0 0 0"
      ctrl="{_HOME_CTRL}"/>
  </keyframe>
</mujoco>
"""


_OPEN_DRAWER_PLACE_XML = _drawer_cube_xml(
    "panda open drawer and place cube", (0.50, -0.24, 0.0205)
)
_OPEN_DRAWER_RETRIEVE_XML = _drawer_cube_xml(
    "panda open drawer and retrieve cube", (_DRAWER_X0 + 0.085, 0.0, _DRAWER_CUBE_Z + 5e-4)
)


class _DrawerCubeBase(_MultiStageBase):
    """Shared entity plumbing for the two drawer + cube tasks."""

    def _setup_task(self) -> None:
        self._drawer_body_id = self._body_id("drawer")
        self._handle_site_id = self._site_id("drawer_handle_site")
        self._drawer_qpos_adr = self._joint_qpos_adr("drawer_slide")
        self._cube_body_id = self._body_id("cube")
        self._cube_qpos_adr = self._joint_qpos_adr("cube_joint")
        self._closed_handle_pos = jnp.array(
            [
                _DRAWER_X0 + _DRAWER_HANDLE_LOCAL[0],
                _DRAWER_HANDLE_LOCAL[1],
                _DRAWER_BODY_Z + _DRAWER_HANDLE_LOCAL[2],
            ],
            dtype=jnp.float32,
        )

    def _drawer_goal(self, pull_dist: jax.Array):
        pos = self._closed_handle_pos + jnp.array([-1.0, 0.0, 0.0], dtype=jnp.float32) * pull_dist
        return (
            pos,
            jnp.eye(3, dtype=jnp.float32),
            jnp.asarray(_IDENTITY_QUAT, dtype=jnp.float32),
        )

    def _entity_frames(self, data: mjx.Data):
        ph = data.site_xpos[self._handle_site_id]
        pc = data.xpos[self._cube_body_id]
        return (
            ph, ph, data.xmat[self._drawer_body_id],
            pc, pc, data.xmat[self._cube_body_id],
        )


@dataclass(frozen=True)
class OpenDrawerAndPlaceCubeConfig:
    """Geometry and randomization for OpenDrawerAndPlaceCube (reward stays frozen)."""

    episode_length: int = 200
    pull_distance_range: Tuple[float, float] = (0.14, 0.17)
    cube_spawn_center: Tuple[float, float] = (0.50, -0.24)  # tabletop, clear of the drawer path
    cube_spawn_jitter_xy: Tuple[float, float] = (0.02, 0.02)
    cube_goal_local_x: float = 0.085                        # tray-frame x of the in-drawer goal
    cube_goal_jitter_y: float = 0.04
    cube_half_height: float = 0.02
    arm_perturb_deg: float = 10.0
    action_scale: float = 0.04
    impl: str = "auto"
    naconmax: int = 24 * 1024
    naccdmax: int = 24 * 1024
    njmax: int = 128


class OpenDrawerAndPlaceCube(_DrawerCubeBase):
    """Task #47 (★★★★, M=2): Pull the closed drawer open, then place the tabletop cube inside it."""

    task_name = "OpenDrawerAndPlaceCube"
    est_difficulty = 4

    _XML = _OPEN_DRAWER_PLACE_XML
    _XML_PATH = "<custom:open_drawer_and_place_cube>"
    _CONFIG_CLS = OpenDrawerAndPlaceCubeConfig

    def _sample_task_reset(
        self, rng: jax.Array, base_data: mjx.Data
    ) -> Tuple[mjx.Data, jax.Array]:
        cfg = self.task_config
        rng_pull, rng_cube, rng_gy, rng_arm = jax.random.split(rng, 4)

        pull = jax.random.uniform(
            rng_pull, (), minval=cfg.pull_distance_range[0], maxval=cfg.pull_distance_range[1]
        )
        cube_xy = self._uniform_xy(rng_cube, cfg.cube_spawn_center, cfg.cube_spawn_jitter_xy)
        cube_pos = jnp.array([cube_xy[0], cube_xy[1], cfg.cube_half_height + 5e-4])

        goal_y = jax.random.uniform(
            rng_gy, (), minval=-cfg.cube_goal_jitter_y, maxval=cfg.cube_goal_jitter_y
        )
        cube_goal = jnp.array(
            [_DRAWER_X0 + cfg.cube_goal_local_x - pull, goal_y, _DRAWER_CUBE_Z],
            dtype=jnp.float32,
        )

        qpos, ctrl = self._jitter_arm(rng_arm, base_data)
        qpos = qpos.at[self._drawer_qpos_adr].set(0.0)
        qpos = self._set_free_pose(qpos, self._cube_qpos_adr, cube_pos)

        return self._finish_reset(
            base_data,
            qpos,
            ctrl,
            self._drawer_goal(pull),
            (cube_goal, jnp.eye(3, dtype=jnp.float32), jnp.asarray(_IDENTITY_QUAT, dtype=jnp.float32)),
        )


@dataclass(frozen=True)
class OpenDrawerAndRetrieveCubeConfig:
    """Geometry and randomization for OpenDrawerAndRetrieveCube (reward stays frozen)."""

    episode_length: int = 200
    pull_distance_range: Tuple[float, float] = (0.14, 0.17)
    cube_spawn_local_x: float = 0.085                       # tray-frame x of the in-drawer cube
    cube_spawn_jitter_xy: Tuple[float, float] = (0.01, 0.04)
    cube_goal_center: Tuple[float, float] = (0.50, -0.24)   # tabletop pad
    cube_goal_jitter_xy: Tuple[float, float] = (0.02, 0.02)
    cube_half_height: float = 0.02
    arm_perturb_deg: float = 10.0
    action_scale: float = 0.04
    impl: str = "auto"
    naconmax: int = 24 * 1024
    naccdmax: int = 24 * 1024
    njmax: int = 128


class OpenDrawerAndRetrieveCube(_DrawerCubeBase):
    """Task #48 (★★★★, M=2): Pull the closed drawer open, then extract the cube onto a tabletop pad."""

    task_name = "OpenDrawerAndRetrieveCube"
    est_difficulty = 4

    _XML = _OPEN_DRAWER_RETRIEVE_XML
    _XML_PATH = "<custom:open_drawer_and_retrieve_cube>"
    _CONFIG_CLS = OpenDrawerAndRetrieveCubeConfig

    def _sample_task_reset(
        self, rng: jax.Array, base_data: mjx.Data
    ) -> Tuple[mjx.Data, jax.Array]:
        cfg = self.task_config
        rng_pull, rng_cube, rng_goal, rng_arm = jax.random.split(rng, 4)

        pull = jax.random.uniform(
            rng_pull, (), minval=cfg.pull_distance_range[0], maxval=cfg.pull_distance_range[1]
        )
        cube_xy = self._uniform_xy(
            rng_cube, (_DRAWER_X0 + cfg.cube_spawn_local_x, 0.0), cfg.cube_spawn_jitter_xy
        )
        cube_pos = jnp.array([cube_xy[0], cube_xy[1], _DRAWER_CUBE_Z + 5e-4])
        goal_xy = self._uniform_xy(rng_goal, cfg.cube_goal_center, cfg.cube_goal_jitter_xy)
        cube_goal = jnp.array([goal_xy[0], goal_xy[1], cfg.cube_half_height])

        qpos, ctrl = self._jitter_arm(rng_arm, base_data)
        qpos = qpos.at[self._drawer_qpos_adr].set(0.0)
        qpos = self._set_free_pose(qpos, self._cube_qpos_adr, cube_pos)

        return self._finish_reset(
            base_data,
            qpos,
            ctrl,
            self._drawer_goal(pull),
            (cube_goal, jnp.eye(3, dtype=jnp.float32), jnp.asarray(_IDENTITY_QUAT, dtype=jnp.float32)),
        )


# ---------------------------------------------------------------------------
# Task #49: LiftGateAndPushCube (★★★★, M=2)
# ---------------------------------------------------------------------------
#
# Railed lane along +x (rails x in [0.34, 0.595]) ending at an end wall. A
# boom-barrier gate (4 x 18 x 6 cm bar, 0.15 kg) is hinged about the +x axis at
# (0.62, -0.08, 0.035) on the lane's left side. Lowered (joint angle 0, held on
# the lower stop by gravity) the bar lies across the lane end at z in
# [0.005, 0.065], directly ON the cube's goal spot: the cube cannot occupy the
# goal (overlap), cannot wedge under the bar, and resting beside / on top of it
# is >= 4 cm off-goal. A horizontal push on the bar is parallel to the hinge
# axis, so the cube can never shove the gate open. The robot must swing the bar
# up past 90 deg (Entity 1; goal 100-106 deg, upper stop 112 deg; frictionloss
# 0.05 Nm vs. <= 0.05 Nm gravity torque holds it anywhere in [68, 112] deg) and
# then push the cube to the lane end (Entity 2). The bar is 4 cm thick along x
# (graspable with the default finger axis); pinching it near the tip lets it
# pivot inside the fingers while the hand follows the hinge arc.

_GATE_PIVOT = (0.62, -0.08, 0.035)
_GATE_SITE_LOCAL = (0.0, 0.15, 0.0)
_GATE_AXIS = (1.0, 0.0, 0.0)

_LIFT_GATE_XML = f"""<mujoco model="panda lift gate and push cube">
  <include file="mjx_scene.xml"/>

  <worldbody>
    <camera name="side" pos="0.50 1.25 0.50" xyaxes="-0.99 0.14 0.00 0.00 0.00 1.00"/>

    <!-- Static lane: approach rails (x in [0.34, 0.595]) + end wall + gate hinge post -->
    <geom name="rail_left" type="box" pos="0.4675 -0.06 0.0125" size="0.1275 0.01 0.0125"
          rgba="0.40 0.40 0.45 1" contype="2" conaffinity="1" solref="0.01 1"/>
    <geom name="rail_right" type="box" pos="0.4675 0.06 0.0125" size="0.1275 0.01 0.0125"
          rgba="0.40 0.40 0.45 1" contype="2" conaffinity="1" solref="0.01 1"/>
    <geom name="end_wall" type="box" pos="0.655 0 0.0125" size="0.01 0.07 0.0125"
          rgba="0.32 0.32 0.37 1" contype="2" conaffinity="1" solref="0.01 1"/>
    <geom name="gate_post" type="box" pos="{_GATE_PIVOT[0]} -0.095 0.04" size="0.03 0.012 0.04"
          rgba="0.30 0.30 0.34 1" contype="2" conaffinity="1" solref="0.01 1"/>

    <!-- Entity 1: hinged boom gate (lowered across the lane end at angle 0) -->
    <body name="gate" pos="{_GATE_PIVOT[0]} {_GATE_PIVOT[1]} {_GATE_PIVOT[2]}">
      <joint name="gate_hinge" type="hinge" pos="0 0 0" axis="1 0 0" range="0.0 1.95"
             limited="true" damping="0.05" frictionloss="0.05" armature="0.001"/>
      <geom name="gate_bar" type="box" pos="0 0.09 0" size="0.02 0.09 0.03" mass="0.15"
            condim="3" friction="1.2 0.03 0.003" rgba="0.95 0.55 0.1 1"
            contype="2" conaffinity="1" solref="0.01 1"/>
      <site name="gate_site" pos="{_GATE_SITE_LOCAL[0]} {_GATE_SITE_LOCAL[1]} {_GATE_SITE_LOCAL[2]}"
            size="0.012" rgba="0.95 0.55 0.1 0.5"/>
    </body>

    <!-- Entity 2: cube to push down the lane -->
    <body name="cube" pos="0.42 0 0.0205">
      <freejoint name="cube_joint"/>
      <geom name="cube_geom" type="box" size="0.02 0.02 0.02" condim="3"
            friction="1 .03 .003" rgba="0.15 0.45 0.95 1" contype="3" conaffinity="3" solref="0.01 1"/>
      <site name="cube_site" pos="0 0 0" size="0.01" rgba="0.15 0.45 0.95 0.5"/>
    </body>

    <body mocap="true" name="mocap_target_e1" pos="0.62 -0.09 0.19">
      <geom type="sphere" size="0.015" rgba="1 0.1 0.1 0.35" contype="0" conaffinity="0"/>
    </body>
    <body mocap="true" name="mocap_target_e2" pos="0.62 0 0.02">
      <geom type="box" size="0.02 0.02 0.02" rgba="0.15 0.45 0.95 0.25" contype="0" conaffinity="0"/>
    </body>
  </worldbody>

  <keyframe>
    <key name="home"
      qpos="{_HOME_ARM_QPOS} 0.0 0.42 0 0.0205 1 0 0 0"
      ctrl="{_HOME_CTRL}"/>
  </keyframe>
</mujoco>
"""


@dataclass(frozen=True)
class LiftGateAndPushCubeConfig:
    """Geometry and randomization for LiftGateAndPushCube (reward stays frozen)."""

    episode_length: int = 200
    gate_goal_angle_range: Tuple[float, float] = (1.75, 1.85)   # 100-106 deg (past vertical)
    cube_spawn_center: Tuple[float, float] = (0.42, 0.0)
    cube_spawn_jitter_xy: Tuple[float, float] = (0.02, 0.01)
    cube_goal: Tuple[float, float, float] = (0.62, 0.0, 0.02)   # under the lowered gate bar
    cube_half_height: float = 0.02
    arm_perturb_deg: float = 10.0
    action_scale: float = 0.04
    impl: str = "auto"
    naconmax: int = 24 * 1024
    naccdmax: int = 24 * 1024
    njmax: int = 128


class LiftGateAndPushCube(_MultiStageBase):
    """Task #49 (★★★★, M=2): Swing the hinged gate up past 90 deg, then push the cube to the lane end."""

    task_name = "LiftGateAndPushCube"
    est_difficulty = 4

    _XML = _LIFT_GATE_XML
    _XML_PATH = "<custom:lift_gate_and_push_cube>"
    _CONFIG_CLS = LiftGateAndPushCubeConfig

    def _setup_task(self) -> None:
        self._gate_body_id = self._body_id("gate")
        self._gate_site_id = self._site_id("gate_site")
        self._gate_qpos_adr = self._joint_qpos_adr("gate_hinge")
        self._cube_body_id = self._body_id("cube")
        self._cube_qpos_adr = self._joint_qpos_adr("cube_joint")
        self._gate_pivot = jnp.asarray(_GATE_PIVOT, dtype=jnp.float32)
        self._gate_site_local = jnp.asarray(_GATE_SITE_LOCAL, dtype=jnp.float32)
        self._gate_axis = jnp.asarray(_GATE_AXIS, dtype=jnp.float32)

    def _sample_task_reset(
        self, rng: jax.Array, base_data: mjx.Data
    ) -> Tuple[mjx.Data, jax.Array]:
        cfg = self.task_config
        rng_ang, rng_cube, rng_arm = jax.random.split(rng, 3)

        angle = jax.random.uniform(
            rng_ang, (), minval=cfg.gate_goal_angle_range[0], maxval=cfg.gate_goal_angle_range[1]
        )
        gate_goal = _hinge_target_pose(
            self._gate_pivot, self._gate_site_local, self._gate_axis, angle
        )
        cube_xy = self._uniform_xy(rng_cube, cfg.cube_spawn_center, cfg.cube_spawn_jitter_xy)
        cube_pos = jnp.array([cube_xy[0], cube_xy[1], cfg.cube_half_height + 5e-4])
        cube_goal = jnp.asarray(cfg.cube_goal, dtype=jnp.float32)

        qpos, ctrl = self._jitter_arm(rng_arm, base_data)
        qpos = qpos.at[self._gate_qpos_adr].set(0.0)
        qpos = self._set_free_pose(qpos, self._cube_qpos_adr, cube_pos)

        return self._finish_reset(
            base_data,
            qpos,
            ctrl,
            gate_goal,
            (cube_goal, jnp.eye(3, dtype=jnp.float32), jnp.asarray(_IDENTITY_QUAT, dtype=jnp.float32)),
        )

    def _entity_frames(self, data: mjx.Data):
        pg = data.site_xpos[self._gate_site_id]
        pc = data.xpos[self._cube_body_id]
        return (
            pg, pg, data.xmat[self._gate_body_id],
            pc, pc, data.xmat[self._cube_body_id],
        )


# ---------------------------------------------------------------------------
# Task #50: SlideLatchAndOpenDoor (★★★★★, M=2)
# ---------------------------------------------------------------------------
#
# Solid enclosed cabinet with a vertically hinged front door (hinge on the
# right edge, swings outward toward -x, as in #37 OpenHingedDoor). A strike tab
# protrudes from the door front at its free (left) edge. A sliding bolt
# (prismatic along y, range [-0.065, 0]) is mounted in front of the cabinet:
# engaged (q=0) the bolt bar sits 5 mm in front of the strike tab with 2.5 cm
# of y-overlap, so the door is blocked after ~1 deg of travel (pure contact via
# collision bit 4: bolt contype=6, tab conaffinity=5). The bolt carries a
# forward arm + vertical knob (grasp site ~11 cm in front of the door so the
# hand capsule clears the door). Sliding the bolt 5-6 cm toward -y (Entity 1)
# frees the door, which is then swung open by its handle (Entity 2).

_DOOR_PIVOT = (0.58, 0.14, 0.13)
_DOOR_HANDLE_LOCAL = (-0.085, -0.23, 0.0)
_DOOR_AXIS = (0.0, 0.0, -1.0)
_BOLT_BODY_POS = (0.525, -0.15, 0.05)
_BOLT_SITE_LOCAL = (-0.09, 0.0, 0.03)

_SLIDE_LATCH_XML = f"""<mujoco model="panda slide latch and open door">
  <include file="mjx_scene.xml"/>

  <worldbody>
    <camera name="side" pos="0.50 1.25 0.50" xyaxes="-0.99 0.14 0.00 0.00 0.00 1.00"/>

    <!-- Solid enclosed tabletop cabinet (x in [0.58, 0.86], y in [-0.15, 0.15], z in [0.00, 0.26]) -->
    <geom name="cab_bottom" type="box" pos="0.72 0 0.01" size="0.14 0.15 0.01"
          rgba="0.45 0.36 0.28 1" contype="2" conaffinity="1" solref="0.01 1"/>
    <geom name="cab_top" type="box" pos="0.72 0 0.25" size="0.14 0.15 0.01"
          rgba="0.45 0.36 0.28 1" contype="2" conaffinity="1" solref="0.01 1"/>
    <geom name="cab_left" type="box" pos="0.72 -0.14 0.13" size="0.14 0.01 0.11"
          rgba="0.40 0.32 0.25 1" contype="2" conaffinity="1" solref="0.01 1"/>
    <geom name="cab_right" type="box" pos="0.72 0.14 0.13" size="0.14 0.01 0.11"
          rgba="0.40 0.32 0.25 1" contype="2" conaffinity="1" solref="0.01 1"/>
    <geom name="cab_back" type="box" pos="0.85 0 0.13" size="0.01 0.15 0.11"
          rgba="0.38 0.30 0.23 1" contype="2" conaffinity="1" solref="0.01 1"/>
    <!-- Static bolt keeper the retracted bolt slides into (left of the door) -->
    <geom name="bolt_keeper" type="box" pos="0.525 -0.26 0.05" size="0.018 0.012 0.018"
          rgba="0.30 0.30 0.34 1" contype="2" conaffinity="1" solref="0.01 1"/>

    <!-- Entity 2: vertically hinged door (axis 0 0 -1 swings outward toward -x) -->
    <body name="cabinet_door" pos="{_DOOR_PIVOT[0]} {_DOOR_PIVOT[1]} {_DOOR_PIVOT[2]}">
      <joint name="door_hinge" type="hinge" pos="0 0 0" axis="0 0 -1" range="0.0 1.85"
             limited="true" damping="1.8" frictionloss="0.4"/>
      <geom name="door_panel" type="box" pos="-0.01 -0.14 0" size="0.01 0.14 0.115"
            rgba="0.65 0.55 0.44 1" contype="2" conaffinity="1" solref="0.01 1" mass="0.30"/>
      <!-- Strike tab at the free edge (collision bit 4 so the engaged bolt blocks it) -->
      <geom name="door_tab" type="box" pos="-0.03 -0.255 -0.08" size="0.01 0.02 0.015"
            rgba="0.75 0.75 0.80 1" contype="2" conaffinity="5" solref="0.01 1" mass="0.02"/>
      <geom name="door_post_top" type="box" pos="-0.0525 -0.23 0.042" size="0.0325 0.008 0.008"
            rgba="0.25 0.25 0.25 1" contype="2" conaffinity="1" solref="0.01 1" mass="0.02"/>
      <geom name="door_post_bot" type="box" pos="-0.0525 -0.23 -0.042" size="0.0325 0.008 0.008"
            rgba="0.25 0.25 0.25 1" contype="2" conaffinity="1" solref="0.01 1" mass="0.02"/>
      <geom name="door_handle" type="box" pos="-0.085 -0.23 0" size="0.01 0.01 0.055"
            condim="3" friction="1.2 0.03 0.003" rgba="0.1 0.85 0.2 1"
            contype="2" conaffinity="1" solref="0.01 1" mass="0.05"/>
      <site name="door_handle_site" pos="{_DOOR_HANDLE_LOCAL[0]} {_DOOR_HANDLE_LOCAL[1]} {_DOOR_HANDLE_LOCAL[2]}"
            size="0.012" rgba="0.1 0.9 0.2 0.5"/>
    </body>

    <!-- Entity 1: sliding locking bolt (engaged at q=0, retracts toward -y) -->
    <body name="latch_bolt" pos="{_BOLT_BODY_POS[0]} {_BOLT_BODY_POS[1]} {_BOLT_BODY_POS[2]}">
      <joint name="bolt_slide" type="slide" axis="0 1 0" range="-0.065 0.0"
             limited="true" damping="2.0" frictionloss="0.5"/>
      <geom name="bolt_bar" type="box" pos="0 0 0" size="0.01 0.04 0.01"
            rgba="0.85 0.75 0.15 1" contype="6" conaffinity="1" solref="0.01 1" mass="0.05"/>
      <geom name="bolt_arm" type="box" pos="-0.045 0 0" size="0.035 0.008 0.008"
            rgba="0.85 0.75 0.15 1" contype="2" conaffinity="1" solref="0.01 1" mass="0.02"/>
      <geom name="bolt_knob" type="box" pos="-0.09 0 0.02" size="0.012 0.012 0.025"
            condim="3" friction="1.2 0.03 0.003" rgba="0.95 0.55 0.1 1"
            contype="2" conaffinity="1" solref="0.01 1" mass="0.02"/>
      <site name="bolt_site" pos="{_BOLT_SITE_LOCAL[0]} {_BOLT_SITE_LOCAL[1]} {_BOLT_SITE_LOCAL[2]}"
            size="0.01" rgba="0.95 0.55 0.1 0.5"/>
    </body>

    <body mocap="true" name="mocap_target_e1" pos="0.435 -0.21 0.08">
      <geom type="box" size="0.012 0.012 0.025" rgba="1 0.1 0.1 0.35" contype="0" conaffinity="0"/>
    </body>
    <body mocap="true" name="mocap_target_e2" pos="0.35 0.15 0.13">
      <geom type="box" size="0.01 0.01 0.055" rgba="1 0.1 0.1 0.35" contype="0" conaffinity="0"/>
    </body>
  </worldbody>

  <keyframe>
    <key name="home"
      qpos="{_HOME_ARM_QPOS_HIGH} 0.0 0.0"
      ctrl="{_HOME_CTRL_HIGH}"/>
  </keyframe>
</mujoco>
"""


@dataclass(frozen=True)
class SlideLatchAndOpenDoorConfig:
    """Geometry and randomization for SlideLatchAndOpenDoor (reward stays frozen)."""

    episode_length: int = 200
    bolt_goal_range: Tuple[float, float] = (-0.06, -0.05)     # retracted bolt slide position (m)
    door_goal_angle_range: Tuple[float, float] = (1.15, 1.55)
    arm_perturb_deg: float = 10.0
    action_scale: float = 0.04
    impl: str = "auto"
    naconmax: int = 24 * 1024
    naccdmax: int = 24 * 1024
    njmax: int = 128


class SlideLatchAndOpenDoor(_MultiStageBase):
    """Task #50 (★★★★★, M=2): Slide the locking bolt out of the door tab, then swing the door open."""

    task_name = "SlideLatchAndOpenDoor"
    est_difficulty = 5

    _XML = _SLIDE_LATCH_XML
    _XML_PATH = "<custom:slide_latch_and_open_door>"
    _CONFIG_CLS = SlideLatchAndOpenDoorConfig

    def _setup_task(self) -> None:
        self._bolt_body_id = self._body_id("latch_bolt")
        self._bolt_site_id = self._site_id("bolt_site")
        self._bolt_qpos_adr = self._joint_qpos_adr("bolt_slide")
        self._door_body_id = self._body_id("cabinet_door")
        self._door_site_id = self._site_id("door_handle_site")
        self._door_qpos_adr = self._joint_qpos_adr("door_hinge")
        self._bolt_site_closed = jnp.asarray(_BOLT_BODY_POS, dtype=jnp.float32) + jnp.asarray(
            _BOLT_SITE_LOCAL, dtype=jnp.float32
        )
        self._door_pivot = jnp.asarray(_DOOR_PIVOT, dtype=jnp.float32)
        self._door_site_local = jnp.asarray(_DOOR_HANDLE_LOCAL, dtype=jnp.float32)
        self._door_axis = jnp.asarray(_DOOR_AXIS, dtype=jnp.float32)

    def _sample_task_reset(
        self, rng: jax.Array, base_data: mjx.Data
    ) -> Tuple[mjx.Data, jax.Array]:
        cfg = self.task_config
        rng_bolt, rng_door, rng_arm = jax.random.split(rng, 3)

        bolt_q = jax.random.uniform(
            rng_bolt, (), minval=cfg.bolt_goal_range[0], maxval=cfg.bolt_goal_range[1]
        )
        bolt_goal = (
            self._bolt_site_closed + jnp.array([0.0, 1.0, 0.0], dtype=jnp.float32) * bolt_q,
            jnp.eye(3, dtype=jnp.float32),
            jnp.asarray(_IDENTITY_QUAT, dtype=jnp.float32),
        )
        door_angle = jax.random.uniform(
            rng_door, (), minval=cfg.door_goal_angle_range[0], maxval=cfg.door_goal_angle_range[1]
        )
        door_goal = _hinge_target_pose(
            self._door_pivot, self._door_site_local, self._door_axis, door_angle
        )

        qpos, ctrl = self._jitter_arm(rng_arm, base_data)
        qpos = qpos.at[self._door_qpos_adr].set(0.0)
        qpos = qpos.at[self._bolt_qpos_adr].set(0.0)

        return self._finish_reset(base_data, qpos, ctrl, bolt_goal, door_goal)

    def _entity_frames(self, data: mjx.Data):
        pb = data.site_xpos[self._bolt_site_id]
        pd = data.site_xpos[self._door_site_id]
        return (
            pb, pb, data.xmat[self._bolt_body_id],
            pd, pd, data.xmat[self._door_body_id],
        )


# ---------------------------------------------------------------------------
# Family registry
# ---------------------------------------------------------------------------

FAMILY_TASKS: Dict[str, type] = {
    "ClearBlockerAndPushCube": ClearBlockerAndPushCube,
    "RemoveLidAndExtractCube": RemoveLidAndExtractCube,
    "OpenDrawerAndPlaceCube": OpenDrawerAndPlaceCube,
    "OpenDrawerAndRetrieveCube": OpenDrawerAndRetrieveCube,
    "LiftGateAndPushCube": LiftGateAndPushCube,
    "SlideLatchAndOpenDoor": SlideLatchAndOpenDoor,
}

FAMILY_METADATA: Dict[str, Dict[str, Any]] = {
    "ClearBlockerAndPushCube": {
        "task_id": 45,
        "task_name": "ClearBlockerAndPushCube",
        "skill_family": _SKILL_FAMILY,
        "num_entities": 2,
        "est_difficulty": 3,
        "stars": "★★★",
        "description": "Push a blocking bar sitting on the lane-end target out of the lane onto a side zone (Entity 1), then push the cube down the lane to the far target (Entity 2).",
    },
    "RemoveLidAndExtractCube": {
        "task_id": 46,
        "task_name": "RemoveLidAndExtractCube",
        "skill_family": _SKILL_FAMILY,
        "num_entities": 2,
        "est_difficulty": 4,
        "stars": "★★★★",
        "description": "Lift a flat knobbed lid off an open-top box onto Pad A (Entity 1), then extract the enclosed cube onto Pad B (Entity 2).",
    },
    "OpenDrawerAndPlaceCube": {
        "task_id": 47,
        "task_name": "OpenDrawerAndPlaceCube",
        "skill_family": _SKILL_FAMILY,
        "num_entities": 2,
        "est_difficulty": 4,
        "stars": "★★★★",
        "description": "Pull a closed drawer open (Entity 1), then pick a tabletop cube and place it inside the open drawer tray (Entity 2).",
    },
    "OpenDrawerAndRetrieveCube": {
        "task_id": 48,
        "task_name": "OpenDrawerAndRetrieveCube",
        "skill_family": _SKILL_FAMILY,
        "num_entities": 2,
        "est_difficulty": 4,
        "stars": "★★★★",
        "description": "Pull a closed drawer open (Entity 1), then extract the cube enclosed inside it and place it on a tabletop pad (Entity 2).",
    },
    "LiftGateAndPushCube": {
        "task_id": 49,
        "task_name": "LiftGateAndPushCube",
        "skill_family": _SKILL_FAMILY,
        "num_entities": 2,
        "est_difficulty": 4,
        "stars": "★★★★",
        "description": "Swing a hinged boom gate up past 90 deg where it stays propped by friction and a joint stop (Entity 1), then push the cube past it to the lane-end goal (Entity 2).",
    },
    "SlideLatchAndOpenDoor": {
        "task_id": 50,
        "task_name": "SlideLatchAndOpenDoor",
        "skill_family": _SKILL_FAMILY,
        "num_entities": 2,
        "est_difficulty": 5,
        "stars": "★★★★★",
        "description": "Slide a locking bolt sideways out from in front of the door's strike tab (Entity 1), unblocking the hinged cabinet door so it can be swung open (Entity 2).",
    },
}

__all__ = [
    "ClearBlockerAndPushCube",
    "ClearBlockerAndPushCubeConfig",
    "FAMILY_METADATA",
    "FAMILY_TASKS",
    "LiftGateAndPushCube",
    "LiftGateAndPushCubeConfig",
    "OpenDrawerAndPlaceCube",
    "OpenDrawerAndPlaceCubeConfig",
    "OpenDrawerAndRetrieveCube",
    "OpenDrawerAndRetrieveCubeConfig",
    "RemoveLidAndExtractCube",
    "RemoveLidAndExtractCubeConfig",
    "SlideLatchAndOpenDoor",
    "SlideLatchAndOpenDoorConfig",
]
