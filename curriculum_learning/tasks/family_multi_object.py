"""Family 6: Multi-Object Relational & Compositional Manipulation (Tasks #40, #41, #43, #44).

Note: Task #39 (`SortTwoCubes`) lives in `sort_two_cubes.py` and Task #42
(`StackTwoCubes`) lives in `stack_two_cubes.py`.

All tasks in this module belong to `skill_family = "multi_object_compositional"`,
inherit `MethodACustomPandaEnv`, and use the strictly frozen Method A keypoint
reward and unified 155-D observation space with `M in {2, 3}` active entity
slots (entity order == slot order == goal order). Every scene uses box geoms
only (box-box / box-plane / box-capsule pairs are all natively supported by the
MJX JAX and Warp collision backends) plus one free joint per entity, and every
goal configuration is simultaneously valid and statically stable.

Panda gripper note: at the shared `home` keyframe the fingers close along
world +x, so every object exposes a <= 5 cm graspable width along world x at
its spawn and goal yaw (identity orientation everywhere).

- #40 ``SwapTwoCubes`` (★★★★, M=2): Cube A starts on Pad B, Cube B on Pad A; swap.
- #41 ``SweepThreePucks`` (★★★★, M=3): 3 scattered pucks into a 3-slot goal cluster.
- #43 ``StackThreeCubes`` (★★★★★, M=3): A on the base pad, B on A, C on B.
- #44 ``BuildArchBridge`` (★★★★★, M=3): two pillars on base spots + beam across both.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
from mujoco import mjx

from curriculum_learning.env_base import find_free_object_body
from curriculum_learning.rewards import (
    METHOD_A_CONFIG,
    NUM_KEYPOINTS,
    pose_to_keypoints,
    quat_to_mat,
)
from curriculum_learning.tasks.custom_panda_base import MethodACustomPandaEnv


_PANDA_HOME_QPOS = "0 0.3 0 -1.57079 0 2.0 -0.7853 0.04 0.04"
_PANDA_HOME_CTRL = "0 0.3 0 -1.57079 0 2.0 -0.7853 0.04"

# Shared physical material for all free objects (matches Sort/StackTwoCubes).
_OBJ_CONTACT = 'condim="3" contype="3" conaffinity="3" solref="0.01 1"'

_GREEN = "0.10 0.85 0.20"
_BLUE = "0.15 0.45 0.95"
_ORANGE = "0.95 0.55 0.10"


def _free_box_body(
    name: str,
    pos: Tuple[float, float, float],
    half: Tuple[float, float, float],
    rgb: str,
    *,
    friction: str = "1 .03 .003",
    mass: Optional[float] = None,
) -> str:
    mass_attr = f' mass="{mass}"' if mass is not None else ""
    return (
        f'    <body name="{name}" pos="{pos[0]} {pos[1]} {pos[2]}">\n'
        f'      <freejoint name="{name}_joint"/>\n'
        f'      <geom type="box" name="{name}" size="{half[0]} {half[1]} {half[2]}"{mass_attr}\n'
        f'            friction="{friction}" rgba="{rgb} 1" {_OBJ_CONTACT}/>\n'
        f"    </body>\n"
    )


def _ghost_box_mocap(
    name: str,
    pos: Tuple[float, float, float],
    half: Tuple[float, float, float],
    rgb: str,
) -> str:
    return (
        f'    <body mocap="true" name="{name}" pos="{pos[0]} {pos[1]} {pos[2]}">\n'
        f'      <geom type="box" size="{half[0]} {half[1]} {half[2]}" rgba="{rgb} 0.25"\n'
        f'            contype="0" conaffinity="0"/>\n'
        f"    </body>\n"
    )


def _scene_xml(
    model_name: str,
    bodies: Sequence[Tuple[str, Tuple[float, float, float], Tuple[float, float, float], str, Dict[str, Any]]],
    ghosts: Sequence[Tuple[str, Tuple[float, float, float], Tuple[float, float, float], str]],
) -> str:
    body_xml = "".join(
        _free_box_body(name, pos, half, rgb, **kw) for name, pos, half, rgb, kw in bodies
    )
    ghost_xml = "".join(
        _ghost_box_mocap(name, pos, half, rgb) for name, pos, half, rgb in ghosts
    )
    obj_qpos = " ".join(
        f"{pos[0]} {pos[1]} {pos[2]} 1 0 0 0" for _, pos, _, _, _ in bodies
    )
    return (
        f'<mujoco model="{model_name}">\n'
        f'  <include file="mjx_scene.xml"/>\n\n'
        f"  <worldbody>\n{body_xml}{ghost_xml}  </worldbody>\n\n"
        f"  <keyframe>\n"
        f'    <key name="home"\n'
        f'      qpos="{_PANDA_HOME_QPOS} {obj_qpos}"\n'
        f'      ctrl="{_PANDA_HOME_CTRL}"/>\n'
        f"  </keyframe>\n"
        f"</mujoco>\n"
    )


# ---------------------------------------------------------------------------
# Object geometry (half-extents, meters)
# ---------------------------------------------------------------------------

_SWAP_CUBE_HALF = (0.02, 0.02, 0.035)    # 4x4x7 cm blocks (tall: devalues the B-on-A stack trap).
_PUCK_HALF = (0.025, 0.025, 0.012)       # Low-profile 5x5x2.4 cm square pucks.
_STACK_CUBE_HALF = (0.025, 0.025, 0.025)  # 5 cm cubes -> 15 cm tower.
_PILLAR_HALF = (0.02, 0.02, 0.04)        # 4x4x8 cm upright pillars.
_BEAM_HALF = (0.02, 0.10, 0.015)         # 4 x 20 x 3 cm beam, long axis along world y.


# ---------------------------------------------------------------------------
# MuJoCo XML scene definitions (MJX-native box primitives only)
# ---------------------------------------------------------------------------

_SWAP_TWO_CUBES_XML = _scene_xml(
    "panda swap two cubes",
    bodies=[
        ("box_a", (0.62, 0.0, 0.035), _SWAP_CUBE_HALF, _GREEN, {}),
        ("box_b", (0.50, 0.0, 0.035), _SWAP_CUBE_HALF, _BLUE, {}),
    ],
    ghosts=[
        ("mocap_target_a", (0.50, 0.0, 0.035), _SWAP_CUBE_HALF, _GREEN),
        ("mocap_target_b", (0.62, 0.0, 0.035), _SWAP_CUBE_HALF, _BLUE),
    ],
)

_PUCK_KW = {"friction": "0.8 .02 .002", "mass": 0.05}
_SWEEP_THREE_PUCKS_XML = _scene_xml(
    "panda sweep three pucks",
    bodies=[
        ("puck_a", (0.60, -0.15, 0.012), _PUCK_HALF, _GREEN, _PUCK_KW),
        ("puck_b", (0.60, 0.15, 0.012), _PUCK_HALF, _BLUE, _PUCK_KW),
        ("puck_c", (0.45, 0.0, 0.012), _PUCK_HALF, _ORANGE, _PUCK_KW),
    ],
    ghosts=[
        ("mocap_target_a", (0.62, -0.045, 0.012), _PUCK_HALF, _GREEN),
        ("mocap_target_b", (0.62, 0.045, 0.012), _PUCK_HALF, _BLUE),
        ("mocap_target_c", (0.54, 0.0, 0.012), _PUCK_HALF, _ORANGE),
    ],
)

_STACK_THREE_CUBES_XML = _scene_xml(
    "panda stack three cubes",
    bodies=[
        ("box_a", (0.58, -0.12, 0.025), _STACK_CUBE_HALF, _GREEN, {}),
        ("box_b", (0.58, 0.12, 0.025), _STACK_CUBE_HALF, _BLUE, {}),
        ("box_c", (0.44, -0.10, 0.025), _STACK_CUBE_HALF, _ORANGE, {}),
    ],
    ghosts=[
        ("mocap_target_a", (0.56, 0.0, 0.025), _STACK_CUBE_HALF, _GREEN),
        ("mocap_target_b", (0.56, 0.0, 0.075), _STACK_CUBE_HALF, _BLUE),
        ("mocap_target_c", (0.56, 0.0, 0.125), _STACK_CUBE_HALF, _ORANGE),
    ],
)

_BUILD_ARCH_BRIDGE_XML = _scene_xml(
    "panda build arch bridge",
    bodies=[
        ("pillar_a", (0.58, -0.16, 0.04), _PILLAR_HALF, _GREEN, {}),
        ("pillar_b", (0.58, 0.16, 0.04), _PILLAR_HALF, _BLUE, {}),
        ("beam", (0.46, 0.0, 0.015), _BEAM_HALF, _ORANGE, {"mass": 0.15}),
    ],
    ghosts=[
        ("mocap_target_a", (0.58, -0.06, 0.04), _PILLAR_HALF, _GREEN),
        ("mocap_target_b", (0.58, 0.06, 0.04), _PILLAR_HALF, _BLUE),
        ("mocap_target_c", (0.58, 0.0, 0.095), _BEAM_HALF, _ORANGE),
    ],
)


# ---------------------------------------------------------------------------
# Shared helper base for M-entity free-body tasks
# ---------------------------------------------------------------------------

def _uniform_xy(
    key: jax.Array,
    center: Tuple[float, float],
    jitter: Tuple[float, float],
) -> jax.Array:
    """Sample (x, y) uniformly in `center +- jitter`."""
    lo = jnp.array([center[0] - jitter[0], center[1] - jitter[1]], dtype=jnp.float32)
    hi = jnp.array([center[0] + jitter[0], center[1] + jitter[1]], dtype=jnp.float32)
    return jax.random.uniform(key, (2,), minval=lo, maxval=hi)


def _xyz(xy: jax.Array, z: float) -> jax.Array:
    return jnp.array([xy[0], xy[1], z], dtype=jnp.float32)


class _MultiFreeBodyBase(MethodACustomPandaEnv):
    """Shared Method A boilerplate for M free-body entities with mocap goal ghosts.

    Subclasses set `_BODY_NAMES` / `_MOCAP_NAMES` (slot order) and implement
    `_sample_task_reset` by calling `_apply_entities_and_goals`.
    """

    skill_family = "multi_object_compositional"
    _BODY_NAMES: Tuple[str, ...] = ()
    _MOCAP_NAMES: Tuple[str, ...] = ()

    def _init_multi(
        self,
        *,
        xml_string: str,
        xml_path: str,
        cfg: Any,
        impl: str,
        naconmax: Optional[int],
        naccdmax: Optional[int],
    ) -> None:
        if len(self._BODY_NAMES) != self.num_entities:
            raise ValueError("len(_BODY_NAMES) must equal num_entities.")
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

        body_ids, qpos_adrs, dof_adrs = [], [], []
        for name in self._BODY_NAMES:
            body_id, qpos_adr, dof_adr = find_free_object_body(
                self._mj_model, preferred_names=(name,)
            )
            if self._mj_model.body(body_id).name != name:
                raise ValueError(f"Free body '{name}' not found in task XML.")
            body_ids.append(body_id)
            qpos_adrs.append(qpos_adr)
            dof_adrs.append(dof_adr)
        self._ent_body_ids = tuple(body_ids)
        self._ent_qpos_adrs = tuple(qpos_adrs)
        self._ent_dof_adrs = tuple(dof_adrs)
        self._ent_body_ids_arr = jnp.asarray(body_ids, dtype=jnp.int32)

        mocap_ids = []
        for name in self._MOCAP_NAMES:
            bid = self._mj_model.body(name).id
            mid = int(self._mj_model.body_mocapid[bid])
            if mid < 0:
                raise ValueError(f"Body '{name}' is not a mocap body.")
            mocap_ids.append(mid)
        self._ent_mocap_ids = tuple(mocap_ids)

    def _apply_entities_and_goals(
        self,
        base_data: mjx.Data,
        obj_pos: Sequence[jax.Array],
        goal_pos: Sequence[jax.Array],
    ) -> Tuple[mjx.Data, jax.Array]:
        """Write identity-orientation entity poses + goal ghosts; return goal keypoints."""
        identity_quat = jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
        identity_mat = quat_to_mat(identity_quat, xp=jnp)
        zeros6 = jnp.zeros((6,), dtype=jnp.float32)

        qpos = base_data.qpos
        qvel = base_data.qvel
        for adr, dadr, pos in zip(self._ent_qpos_adrs, self._ent_dof_adrs, obj_pos):
            qpos = qpos.at[adr : adr + 7].set(jnp.concatenate([pos, identity_quat]))
            qvel = qvel.at[dadr : dadr + 6].set(zeros6)

        mocap_pos = base_data.mocap_pos
        mocap_quat = base_data.mocap_quat
        for mid, gpos in zip(self._ent_mocap_ids, goal_pos):
            mocap_pos = mocap_pos.at[mid].set(gpos)
            mocap_quat = mocap_quat.at[mid].set(identity_quat)

        data = base_data.replace(
            qpos=qpos, qvel=qvel, mocap_pos=mocap_pos, mocap_quat=mocap_quat
        )

        goal_keypoints = jnp.zeros(
            (METHOD_A_CONFIG.max_entities, NUM_KEYPOINTS, 3), dtype=jnp.float32
        )
        for i, gpos in enumerate(goal_pos):
            goal_keypoints = goal_keypoints.at[i].set(
                pose_to_keypoints(gpos, identity_mat, self._local_kp, xp=jnp)
            )
        return data, goal_keypoints

    def _extract_entities(self, data: mjx.Data) -> Tuple[jax.Array, jax.Array]:
        grasp_positions = jnp.zeros(
            (METHOD_A_CONFIG.max_entities, 3), dtype=jnp.float32
        )
        obj_keypoints = jnp.zeros(
            (METHOD_A_CONFIG.max_entities, NUM_KEYPOINTS, 3), dtype=jnp.float32
        )
        for i, bid in enumerate(self._ent_body_ids):
            pos = data.xpos[bid]
            mat = data.xmat[bid]
            grasp_positions = grasp_positions.at[i].set(pos)
            obj_keypoints = obj_keypoints.at[i].set(
                pose_to_keypoints(pos, mat, self._local_kp, xp=jnp)
            )
        return grasp_positions, obj_keypoints

    def _check_out_of_bounds(self, data: mjx.Data) -> jax.Array:
        pos = data.xpos[self._ent_body_ids_arr]  # (M, 3)
        return jnp.any(jnp.abs(pos) > 1.0) | jnp.any(pos[:, 2] < 0.0)


# =============================================================================
# Task #40: SwapTwoCubes (★★★★, M=2)
# =============================================================================

@dataclass(frozen=True)
class SwapTwoCubesConfig:
    """Task geometry and randomization parameters (reward stays strictly frozen).

    Pad A (green ghost, near, x=0.50) and Pad B (blue ghost, far, x=0.62) lie on a
    line along world x (the home finger-closing axis). Cube A (green, 4x4x7 cm)
    starts on Pad B and Cube B (blue) on Pad A, so both goals are occupied at reset.
    Free table beside each pad (along y) allows staging one cube finger-safely,
    e.g. B -> 6 cm beside Pad B, A -> Pad A, B -> Pad B (monotone reward). With
    7 cm tall cubes the "B stacked on A at Pad B" trap (6 cm-tall cubes: kp 0.06 m)
    sits at 0.07 m, scoring below staging B 6 cm beside Pad B.
    """

    episode_length: int = 500
    pad_a_center: Tuple[float, float] = (0.50, 0.0)
    pad_b_center: Tuple[float, float] = (0.62, 0.0)
    pad_jitter_xy: Tuple[float, float] = (0.015, 0.03)
    # Cube start offset relative to the occupied pad (cube sits on the pad).
    on_pad_jitter_xy: Tuple[float, float] = (0.008, 0.008)
    cube_half_height: float = _SWAP_CUBE_HALF[2]
    action_scale: float = 0.04
    impl: str = "auto"
    naconmax: int = 24 * 1024
    naccdmax: int = 24 * 1024
    njmax: int = 128


class SwapTwoCubes(_MultiFreeBodyBase):
    """Task #40 (★★★★, M=2): Swap two cubes that start on each other's pads."""

    task_name = "SwapTwoCubes"
    num_entities = 2
    est_difficulty = 4
    _BODY_NAMES = ("box_a", "box_b")
    _MOCAP_NAMES = ("mocap_target_a", "mocap_target_b")

    def __init__(
        self,
        task_config: Optional[SwapTwoCubesConfig] = None,
        impl: str = "auto",
        naconmax: Optional[int] = None,
        naccdmax: Optional[int] = None,
    ):
        self._init_multi(
            xml_string=_SWAP_TWO_CUBES_XML,
            xml_path="<custom:swap_two_cubes>",
            cfg=task_config or SwapTwoCubesConfig(),
            impl=impl,
            naconmax=naconmax,
            naccdmax=naccdmax,
        )

    def _sample_task_reset(
        self, rng: jax.Array, base_data: mjx.Data
    ) -> Tuple[mjx.Data, jax.Array]:
        cfg = self.task_config
        k_pa, k_pb, k_ca, k_cb = jax.random.split(rng, 4)
        z = cfg.cube_half_height

        pad_a = _uniform_xy(k_pa, cfg.pad_a_center, cfg.pad_jitter_xy)
        pad_b = _uniform_xy(k_pb, cfg.pad_b_center, cfg.pad_jitter_xy)
        # Cube A rests on Pad B and Cube B rests on Pad A (small on-pad offset).
        box_a = _uniform_xy(k_ca, (0.0, 0.0), cfg.on_pad_jitter_xy) + pad_b
        box_b = _uniform_xy(k_cb, (0.0, 0.0), cfg.on_pad_jitter_xy) + pad_a

        return self._apply_entities_and_goals(
            base_data,
            obj_pos=(_xyz(box_a, z), _xyz(box_b, z)),
            goal_pos=(_xyz(pad_a, z), _xyz(pad_b, z)),
        )


# =============================================================================
# Task #41: SweepThreePucks (★★★★, M=3)
# =============================================================================

@dataclass(frozen=True)
class SweepThreePucksConfig:
    """Task geometry and randomization parameters (reward stays strictly frozen).

    Three low-profile 5x5x2.4 cm square pucks spawn in three disjoint regions
    around the goal zone (left / right / near-center, ~10-12 cm from their slots) and must be swept into a triangular 3-slot
    goal cluster: A -> far-left slot, B -> far-right slot, C -> near-center slot.
    Slot centers are 9 cm apart (4 cm clearance between 5 cm pucks), and each
    puck's straight-line path to its slot never crosses another slot, so the
    three targets are simultaneously valid and order-agnostic.
    """

    episode_length: int = 500
    spawn_a_center: Tuple[float, float] = (0.60, -0.15)
    spawn_b_center: Tuple[float, float] = (0.60, 0.15)
    spawn_c_center: Tuple[float, float] = (0.45, 0.0)
    spawn_a_jitter_xy: Tuple[float, float] = (0.025, 0.025)
    spawn_b_jitter_xy: Tuple[float, float] = (0.025, 0.025)
    spawn_c_jitter_xy: Tuple[float, float] = (0.02, 0.03)
    goal_zone_center: Tuple[float, float] = (0.58, 0.0)
    goal_zone_jitter_xy: Tuple[float, float] = (0.015, 0.02)
    # Slot offsets relative to the goal-zone center (A, B, C).
    slot_offsets: Tuple[Tuple[float, float], ...] = (
        (0.04, -0.045),
        (0.04, 0.045),
        (-0.04, 0.0),
    )
    puck_half_height: float = _PUCK_HALF[2]
    action_scale: float = 0.04
    impl: str = "auto"
    naconmax: int = 24 * 1024
    naccdmax: int = 24 * 1024
    njmax: int = 128


class SweepThreePucks(_MultiFreeBodyBase):
    """Task #41 (★★★★, M=3): Sweep 3 scattered pucks into a 3-slot goal cluster."""

    task_name = "SweepThreePucks"
    num_entities = 3
    est_difficulty = 4
    _BODY_NAMES = ("puck_a", "puck_b", "puck_c")
    _MOCAP_NAMES = ("mocap_target_a", "mocap_target_b", "mocap_target_c")

    def __init__(
        self,
        task_config: Optional[SweepThreePucksConfig] = None,
        impl: str = "auto",
        naconmax: Optional[int] = None,
        naccdmax: Optional[int] = None,
    ):
        self._init_multi(
            xml_string=_SWEEP_THREE_PUCKS_XML,
            xml_path="<custom:sweep_three_pucks>",
            cfg=task_config or SweepThreePucksConfig(),
            impl=impl,
            naconmax=naconmax,
            naccdmax=naccdmax,
        )

    def _sample_task_reset(
        self, rng: jax.Array, base_data: mjx.Data
    ) -> Tuple[mjx.Data, jax.Array]:
        cfg = self.task_config
        k_a, k_b, k_c, k_g = jax.random.split(rng, 4)
        z = cfg.puck_half_height

        spawns = (
            _uniform_xy(k_a, cfg.spawn_a_center, cfg.spawn_a_jitter_xy),
            _uniform_xy(k_b, cfg.spawn_b_center, cfg.spawn_b_jitter_xy),
            _uniform_xy(k_c, cfg.spawn_c_center, cfg.spawn_c_jitter_xy),
        )
        zone = _uniform_xy(k_g, cfg.goal_zone_center, cfg.goal_zone_jitter_xy)
        goals = tuple(
            zone + jnp.asarray(off, dtype=jnp.float32) for off in cfg.slot_offsets
        )
        return self._apply_entities_and_goals(
            base_data,
            obj_pos=tuple(_xyz(s, z) for s in spawns),
            goal_pos=tuple(_xyz(g, z) for g in goals),
        )


# =============================================================================
# Task #43: StackThreeCubes (★★★★★, M=3)
# =============================================================================

@dataclass(frozen=True)
class StackThreeCubesConfig:
    """Task geometry and randomization parameters (reward stays strictly frozen).

    Three 5 cm cubes spawn ~11-14 cm from the pad (A right of it, B left, C
    front-right, kept out of the tower's finger-closing x-band); the goal
    tower stands on a randomized base pad: A at z=0.025, B at z=0.075, C at
    z=0.125 (15 cm tall, perfectly aligned -> statically stable).
    """

    episode_length: int = 500
    box_a_center: Tuple[float, float] = (0.58, -0.12)
    box_b_center: Tuple[float, float] = (0.58, 0.12)
    box_c_center: Tuple[float, float] = (0.44, -0.10)
    spawn_jitter_xy: Tuple[float, float] = (0.015, 0.015)
    goal_pad_center: Tuple[float, float] = (0.56, 0.0)
    goal_pad_jitter_xy: Tuple[float, float] = (0.015, 0.015)
    cube_half_size: float = _STACK_CUBE_HALF[2]
    action_scale: float = 0.04
    impl: str = "auto"
    naconmax: int = 24 * 1024
    naccdmax: int = 24 * 1024
    njmax: int = 128


class StackThreeCubes(_MultiFreeBodyBase):
    """Task #43 (★★★★★, M=3): Build a 3-cube tower (A base, B middle, C top)."""

    task_name = "StackThreeCubes"
    num_entities = 3
    est_difficulty = 5
    _BODY_NAMES = ("box_a", "box_b", "box_c")
    _MOCAP_NAMES = ("mocap_target_a", "mocap_target_b", "mocap_target_c")

    def __init__(
        self,
        task_config: Optional[StackThreeCubesConfig] = None,
        impl: str = "auto",
        naconmax: Optional[int] = None,
        naccdmax: Optional[int] = None,
    ):
        self._init_multi(
            xml_string=_STACK_THREE_CUBES_XML,
            xml_path="<custom:stack_three_cubes>",
            cfg=task_config or StackThreeCubesConfig(),
            impl=impl,
            naconmax=naconmax,
            naccdmax=naccdmax,
        )

    def _sample_task_reset(
        self, rng: jax.Array, base_data: mjx.Data
    ) -> Tuple[mjx.Data, jax.Array]:
        cfg = self.task_config
        k_a, k_b, k_c, k_g = jax.random.split(rng, 4)
        h = cfg.cube_half_size

        spawns = (
            _uniform_xy(k_a, cfg.box_a_center, cfg.spawn_jitter_xy),
            _uniform_xy(k_b, cfg.box_b_center, cfg.spawn_jitter_xy),
            _uniform_xy(k_c, cfg.box_c_center, cfg.spawn_jitter_xy),
        )
        pad = _uniform_xy(k_g, cfg.goal_pad_center, cfg.goal_pad_jitter_xy)
        return self._apply_entities_and_goals(
            base_data,
            obj_pos=tuple(_xyz(s, h) for s in spawns),
            goal_pos=(_xyz(pad, h), _xyz(pad, 3.0 * h), _xyz(pad, 5.0 * h)),
        )


# =============================================================================
# Task #44: BuildArchBridge (★★★★★, M=3)
# =============================================================================

@dataclass(frozen=True)
class BuildArchBridgeConfig:
    """Task geometry and randomization parameters (reward stays strictly frozen).

    Two upright 4x4x8 cm pillars spawn 10 cm outboard (along y) of their spots and a
    4x20x3 cm beam (long axis along world y, graspable across its 4 cm x-width
    at the home wrist yaw) lies flat on the near table. Goal: pillar A on the
    left base spot `(cx, cy - 0.06)`, pillar B on the right spot `(cx, cy + 0.06)`
    (8 cm clear span between inner faces), and the beam resting horizontally
    across both pillar tops at `(cx, cy, 0.095)` with 2 cm of overhang past each
    pillar's outer face. The beam CoM lies midway between two 4x4 cm supports,
    so the bridged configuration is statically stable.
    """

    episode_length: int = 500
    pillar_a_center: Tuple[float, float] = (0.58, -0.16)
    pillar_b_center: Tuple[float, float] = (0.58, 0.16)
    pillar_jitter_xy: Tuple[float, float] = (0.02, 0.02)
    beam_center: Tuple[float, float] = (0.46, 0.0)
    beam_jitter_xy: Tuple[float, float] = (0.015, 0.02)
    arch_center: Tuple[float, float] = (0.58, 0.0)
    arch_jitter_xy: Tuple[float, float] = (0.015, 0.015)
    pillar_spacing_half: float = 0.06
    pillar_half_height: float = _PILLAR_HALF[2]
    beam_half_height: float = _BEAM_HALF[2]
    action_scale: float = 0.04
    impl: str = "auto"
    naconmax: int = 24 * 1024
    naccdmax: int = 24 * 1024
    njmax: int = 128


class BuildArchBridge(_MultiFreeBodyBase):
    """Task #44 (★★★★★, M=3): Two pillars on base spots + a beam bridging both."""

    task_name = "BuildArchBridge"
    num_entities = 3
    est_difficulty = 5
    _BODY_NAMES = ("pillar_a", "pillar_b", "beam")
    _MOCAP_NAMES = ("mocap_target_a", "mocap_target_b", "mocap_target_c")

    def __init__(
        self,
        task_config: Optional[BuildArchBridgeConfig] = None,
        impl: str = "auto",
        naconmax: Optional[int] = None,
        naccdmax: Optional[int] = None,
    ):
        self._init_multi(
            xml_string=_BUILD_ARCH_BRIDGE_XML,
            xml_path="<custom:build_arch_bridge>",
            cfg=task_config or BuildArchBridgeConfig(),
            impl=impl,
            naconmax=naconmax,
            naccdmax=naccdmax,
        )

    def _sample_task_reset(
        self, rng: jax.Array, base_data: mjx.Data
    ) -> Tuple[mjx.Data, jax.Array]:
        cfg = self.task_config
        k_a, k_b, k_beam, k_g = jax.random.split(rng, 4)
        ph = cfg.pillar_half_height
        bh = cfg.beam_half_height

        pillar_a = _uniform_xy(k_a, cfg.pillar_a_center, cfg.pillar_jitter_xy)
        pillar_b = _uniform_xy(k_b, cfg.pillar_b_center, cfg.pillar_jitter_xy)
        beam = _uniform_xy(k_beam, cfg.beam_center, cfg.beam_jitter_xy)

        arch = _uniform_xy(k_g, cfg.arch_center, cfg.arch_jitter_xy)
        dy = jnp.array([0.0, cfg.pillar_spacing_half], dtype=jnp.float32)
        goal_a = _xyz(arch - dy, ph)
        goal_b = _xyz(arch + dy, ph)
        goal_beam = _xyz(arch, 2.0 * ph + bh)

        return self._apply_entities_and_goals(
            base_data,
            obj_pos=(_xyz(pillar_a, ph), _xyz(pillar_b, ph), _xyz(beam, bh)),
            goal_pos=(goal_a, goal_b, goal_beam),
        )


# ---------------------------------------------------------------------------
# Family registry & metadata
# ---------------------------------------------------------------------------

FAMILY_TASKS: Dict[str, type] = {
    "SwapTwoCubes": SwapTwoCubes,
    "SweepThreePucks": SweepThreePucks,
    "StackThreeCubes": StackThreeCubes,
    "BuildArchBridge": BuildArchBridge,
}

FAMILY_METADATA: Dict[str, Dict[str, Any]] = {
    "SwapTwoCubes": {
        "task_id": 40,
        "task_name": "SwapTwoCubes",
        "skill_family": "multi_object_compositional",
        "num_entities": 2,
        "est_difficulty": 4,
        "stars": "★★★★",
        "description": "Cube A starts on Pad B and Cube B starts on Pad A; swap their positions cleanly (requires staging one cube).",
    },
    "SweepThreePucks": {
        "task_id": 41,
        "task_name": "SweepThreePucks",
        "skill_family": "multi_object_compositional",
        "num_entities": 3,
        "est_difficulty": 4,
        "stars": "★★★★",
        "description": "Move 3 scattered low-profile pucks into 3 target slots clustered inside a goal zone.",
    },
    "StackThreeCubes": {
        "task_id": 43,
        "task_name": "StackThreeCubes",
        "skill_family": "multi_object_compositional",
        "num_entities": 3,
        "est_difficulty": 5,
        "stars": "★★★★★",
        "description": "Build a 3-cube vertical tower on a target pad (A base, B middle, C top).",
    },
    "BuildArchBridge": {
        "task_id": 44,
        "task_name": "BuildArchBridge",
        "skill_family": "multi_object_compositional",
        "num_entities": 3,
        "est_difficulty": 5,
        "stars": "★★★★★",
        "description": "Place two pillar blocks at left/right base spots and lay a long bridge beam horizontally across both pillars.",
    },
}

__all__ = [
    "BuildArchBridge",
    "BuildArchBridgeConfig",
    "FAMILY_METADATA",
    "FAMILY_TASKS",
    "StackThreeCubes",
    "StackThreeCubesConfig",
    "SwapTwoCubes",
    "SwapTwoCubesConfig",
    "SweepThreePucks",
    "SweepThreePucksConfig",
]
