"""Registry-wide physics & interface tests for every task in the 50-task Method A bank.

Parametrized over `curriculum_learning.tasks.TASK_REGISTRY`, so it automatically covers
every task wired into the registry. Each task is constructed once (`impl="jax"`) and
JIT-compiled exactly once (a fused `vmap(reset)` + 5 zero-action `vmap(step)` rollout
over a small seed batch); all per-task tests share that module-scoped bundle, and
pytest groups tests by task so only one compiled task is alive at a time.

Useful knobs for local CPU runs:
    pytest tests/test_all_50_tasks.py -k PressButton          # single task
    CL_TEST_TASKS=PressButton,CloseDrawer pytest tests/test_all_50_tasks.py
    CL_TEST_NUM_SEEDS=8 pytest tests/test_all_50_tasks.py      # default 4 seeds
"""

from __future__ import annotations

import collections
import os
import re
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

import jax
import jax.numpy as jnp
import mujoco
from mujoco_playground._src import mjx_env

from curriculum_learning.rewards import (
    ENTITY_SLOT_OBS_DIM,
    METHOD_A_CONFIG,
    NUM_KEYPOINTS,
    PANDA_ACTION_DIM,
    PROPRIO_OBS_DIM,
    UNIFIED_OBS_DIM,
)
from curriculum_learning.tasks import TASK_METADATA, TASK_REGISTRY, make_task
from curriculum_learning.tasks.custom_panda_base import MethodACustomPandaEnv

REPO_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_NUM_TASKS = 50
NUM_SEEDS = int(os.environ.get("CL_TEST_NUM_SEEDS", "4"))
NUM_SCAN_SEEDS = int(os.environ.get("CL_TEST_NUM_SCAN_SEEDS", "64"))
NUM_ZERO_STEPS = 5
MIN_INIT_KP_DIST = 0.04  # metres: no task may start (near-)solved
MAX_PENETRATION = 0.005  # metres: deepest allowed contact penetration at reset/home
ARM_CAPSULES = ("link4_col", "link5_col", "link6_col", "link7_col", "hand_capsule")
REQUIRED_METADATA_KEYS = (
    "task_id",
    "task_name",
    "skill_family",
    "num_entities",
    "est_difficulty",
    "stars",
    "description",
)
# Family sizes from TASKS.md (8 push/roll, 5 reorient, 9 pick-place, 8 precision,
# 8 articulated, 6 multi-object, 6 multi-stage).
EXPECTED_FAMILY_SIZES = sorted([8, 5, 9, 8, 8, 6, 6])
ALLOWED_SCENE_GEOM_TYPES = {
    int(mujoco.mjtGeom.mjGEOM_PLANE),  # floor
    int(mujoco.mjtGeom.mjGEOM_SPHERE),
    int(mujoco.mjtGeom.mjGEOM_CAPSULE),
    int(mujoco.mjtGeom.mjGEOM_CYLINDER),
    int(mujoco.mjtGeom.mjGEOM_BOX),
}
ALLOWED_SCENE_JOINT_TYPES = {
    int(mujoco.mjtJoint.mjJNT_FREE),
    int(mujoco.mjtJoint.mjJNT_SLIDE),
    int(mujoco.mjtJoint.mjJNT_HINGE),
}


def _selected_task_names() -> List[str]:
    names = sorted(
        TASK_REGISTRY, key=lambda n: (TASK_METADATA.get(n, {}).get("task_id", 999), n)
    )
    only = os.environ.get("CL_TEST_TASKS", "").strip()
    if only:
        wanted = {t.strip() for t in only.split(",") if t.strip()}
        names = [n for n in names if n in wanted]
    return names


TASK_NAMES = _selected_task_names()


def _parse_tasks_md() -> Dict[str, Dict[str, Any]]:
    """Parse `| 31 | `PressButton` | 1 | `★` | ... |` rows from TASKS.md."""
    rows: Dict[str, Dict[str, Any]] = {}
    path = REPO_ROOT / "TASKS.md"
    if not path.is_file():
        return rows
    pat = re.compile(r"^\|\s*(\d+)\s*\|\s*`([A-Za-z0-9_]+)`\s*\|\s*(\d)\s*\|\s*`(★+)`\s*\|")
    for line in path.read_text(encoding="utf-8").splitlines():
        m = pat.match(line.strip())
        if m:
            rows[m.group(2)] = {
                "task_id": int(m.group(1)),
                "num_entities": int(m.group(3)),
                "stars": m.group(4),
            }
    return rows


# ---------------------------------------------------------------------------
# Registry-level tests (cheap; no physics)
# ---------------------------------------------------------------------------


def test_registry_has_all_50_tasks():
    assert len(TASK_REGISTRY) == EXPECTED_NUM_TASKS, (
        f"TASK_REGISTRY has {len(TASK_REGISTRY)} tasks, expected {EXPECTED_NUM_TASKS}"
    )
    assert len(TASK_METADATA) == EXPECTED_NUM_TASKS
    assert set(TASK_REGISTRY) == set(TASK_METADATA)
    ids = sorted(int(meta["task_id"]) for meta in TASK_METADATA.values())
    assert ids == list(range(1, EXPECTED_NUM_TASKS + 1)), "task_ids must be exactly 1..50"
    family_sizes = collections.Counter(m["skill_family"] for m in TASK_METADATA.values())
    assert sorted(family_sizes.values()) == EXPECTED_FAMILY_SIZES, dict(family_sizes)


def test_registry_metadata_well_formed():
    assert set(TASK_REGISTRY) == set(TASK_METADATA), (
        f"registry-only: {sorted(set(TASK_REGISTRY) - set(TASK_METADATA))}, "
        f"metadata-only: {sorted(set(TASK_METADATA) - set(TASK_REGISTRY))}"
    )
    ids = [int(meta["task_id"]) for meta in TASK_METADATA.values()]
    assert len(ids) == len(set(ids)), "duplicate task_id values"
    spec = _parse_tasks_md()
    for name, meta in TASK_METADATA.items():
        missing = [k for k in REQUIRED_METADATA_KEYS if k not in meta]
        assert not missing, f"{name} metadata missing keys {missing}"
        assert meta["task_name"] == name
        assert 1 <= int(meta["task_id"]) <= EXPECTED_NUM_TASKS
        assert int(meta["num_entities"]) in (1, 2, 3)
        assert 1 <= int(meta["est_difficulty"]) <= 5
        assert meta["stars"] == "★" * int(meta["est_difficulty"]), name
        assert isinstance(meta["description"], str) and meta["description"].strip()
        cls = TASK_REGISTRY[name]
        # PushCubeShort (pilot #1) predates MethodACustomPandaEnv; physics-level invariants
        # (capsules, contact budget, solver iterations) are checked per task below.
        assert issubclass(cls, mjx_env.MjxEnv), f"{name} must be an mjx_env.MjxEnv"
        if name != "PushCubeShort":
            assert issubclass(cls, MethodACustomPandaEnv), (
                f"{name} must inherit MethodACustomPandaEnv"
            )
        assert cls.task_name == name
        assert int(cls.num_entities) == int(meta["num_entities"]), name
        assert cls.skill_family == meta["skill_family"], name
        assert int(cls.est_difficulty) == int(meta["est_difficulty"]), name
        if name in spec:
            assert int(meta["task_id"]) == spec[name]["task_id"], f"{name} task_id != TASKS.md"
            assert int(meta["num_entities"]) == spec[name]["num_entities"], f"{name} M != TASKS.md"
            assert meta["stars"] == spec[name]["stars"], f"{name} stars != TASKS.md"
        elif spec:
            pytest.fail(f"{name} is not listed in TASKS.md")


# ---------------------------------------------------------------------------
# Per-task bundle: construct once, JIT once
# ---------------------------------------------------------------------------


def _robot_body_ids(m: mujoco.MjModel) -> set:
    root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "link0")
    assert root >= 0, "Panda base body 'link0' not found"
    return {b for b in range(m.nbody) if int(m.body_rootid[b]) == root}


def _contacts(m: mujoco.MjModel, d: mujoco.MjData, robot: set) -> List[Dict[str, Any]]:
    out = []
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
        out.append(
            {
                "geoms": (
                    mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom1) or f"geom{c.geom1}",
                    mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom2) or f"geom{c.geom2}",
                ),
                "dist": float(c.dist),
                "robot": (b1 in robot) or (b2 in robot),
            }
        )
    return out


class _TaskBundle:
    def __init__(self, name: str):
        self.name = name
        self.env = make_task(name, impl="jax")
        self.m = self.env.mj_model
        self.robot = _robot_body_ids(self.m)

        env = self.env
        zero = jnp.zeros((env.action_size,), dtype=jnp.float32)

        def rollout(keys):
            s0 = jax.vmap(env.reset)(keys)

            def body(s, _):
                s = jax.vmap(env.step, in_axes=(0, None))(s, zero)
                return s, (s.reward, s.done)

            s5, (rewards, dones) = jax.lax.scan(body, s0, None, length=NUM_ZERO_STEPS)
            return {
                "obs0": s0.obs,
                "qpos0": s0.data.qpos,
                "mocap_pos0": s0.data.mocap_pos,
                "mocap_quat0": s0.data.mocap_quat,
                "kp0": s0.metrics["keypoint_dist"],
                "success0": s0.metrics["success"],
                "reward0": s0.reward,
                "obs5": s5.obs,
                "qpos5": s5.data.qpos,
                "qvel5": s5.data.qvel,
                "rewards": rewards,
                "dones": dones,
            }

        keys = jax.random.split(jax.random.PRNGKey(0), NUM_SEEDS)
        out = jax.jit(rollout)(keys)
        self.out = {k: np.asarray(v) for k, v in out.items()}

        # Cheap wide reset scan: `reset` == `_sample_task_reset` + `mjx.forward`, so the
        # sampled qpos/mocap can be contact-checked on CPU MuJoCo for many seeds without
        # compiling any physics (only RNG + array updates are jitted here).
        uses_base_reset = isinstance(env, MethodACustomPandaEnv) and (
            type(env).reset is MethodACustomPandaEnv.reset
        )
        if uses_base_reset:
            base = env._make_base_data()

            def sample(key):
                data, _ = env._sample_task_reset(key, base)
                return data.qpos, data.mocap_pos, data.mocap_quat

        else:  # e.g. pilot PushCubeShort: fall back to the (forward-only) full reset

            def sample(key):
                data = env.reset(key).data
                return data.qpos, data.mocap_pos, data.mocap_quat

        scan_keys = jax.random.split(jax.random.PRNGKey(12345), NUM_SCAN_SEEDS)
        qpos, mpos, mquat = jax.jit(jax.vmap(sample))(scan_keys)
        self.scan = {
            "qpos": np.asarray(qpos),
            "mocap_pos": np.asarray(mpos),
            "mocap_quat": np.asarray(mquat),
        }
        jax.clear_caches()


@pytest.fixture(scope="module", params=TASK_NAMES, ids=TASK_NAMES)
def bundle(request) -> _TaskBundle:
    return _TaskBundle(request.param)


# ---------------------------------------------------------------------------
# Per-task tests
# ---------------------------------------------------------------------------


def test_interface_and_patched_physics(bundle: _TaskBundle):
    env, m = bundle.env, bundle.m
    assert env.observation_size == UNIFIED_OBS_DIM == 155
    assert env.action_size == PANDA_ACTION_DIM == 8
    assert bundle.out["obs0"].shape == (NUM_SEEDS, 155)
    assert int(m.opt.iterations) == 12, "opt.iterations != 12"
    assert int(m.opt.ls_iterations) == 16, "opt.ls_iterations != 16"
    num_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_NUMERIC, "max_contact_points")
    assert num_id >= 0, "missing max_contact_points numeric"
    assert int(m.numeric_data[int(m.numeric_adr[num_id])]) == 32
    for cname in ARM_CAPSULES:
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, cname)
        assert gid >= 0, f"missing arm collision geom {cname}"
        assert int(m.geom_contype[gid]) == 0 and int(m.geom_conaffinity[gid]) == 3, cname
    assert abs(env.dt - 0.02) < 1e-9 and abs(env.sim_dt - 0.005) < 1e-9
    assert 1 <= int(env.num_entities) <= METHOD_A_CONFIG.max_entities
    assert float(np.sum(np.asarray(env._entity_mask))) == float(env.num_entities)


def test_scene_uses_primitive_geoms_and_standard_joints(bundle: _TaskBundle):
    m, robot = bundle.m, bundle.robot
    for g in range(m.ngeom):
        if int(m.geom_bodyid[g]) in robot:
            continue
        collides = int(m.geom_contype[g]) != 0 or int(m.geom_conaffinity[g]) != 0
        if collides:
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}"
            assert int(m.geom_type[g]) in ALLOWED_SCENE_GEOM_TYPES, (
                f"non-primitive colliding scene geom {name} (type {int(m.geom_type[g])})"
            )
    for j in range(m.njnt):
        if int(m.jnt_bodyid[j]) in robot:
            continue
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or f"joint{j}"
        assert int(m.jnt_type[j]) in ALLOWED_SCENE_JOINT_TYPES, f"disallowed joint type on {name}"


def test_home_keyframe_has_no_robot_contacts(bundle: _TaskBundle):
    m = bundle.m
    key_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "home")
    assert key_id >= 0, "missing 'home' keyframe"
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, key_id)
    mujoco.mj_forward(m, d)
    contacts = _contacts(m, d, bundle.robot)
    robot_contacts = [c for c in contacts if c["robot"]]
    assert not robot_contacts, f"robot contacts at home keyframe: {robot_contacts}"
    deep = [c for c in contacts if c["dist"] < -MAX_PENETRATION]
    assert not deep, f"interpenetrating contacts at home keyframe: {deep}"


def _check_reset_contacts(bundle: _TaskBundle, qpos, mocap_pos, mocap_quat, label: str):
    m = bundle.m
    failures = []
    for i in range(qpos.shape[0]):
        d = mujoco.MjData(m)
        d.qpos[:] = qpos[i]
        if m.nmocap:
            d.mocap_pos[:] = mocap_pos[i]
            d.mocap_quat[:] = mocap_quat[i]
        mujoco.mj_forward(m, d)
        contacts = _contacts(m, d, bundle.robot)
        robot_contacts = [c for c in contacts if c["robot"]]
        deep = [c for c in contacts if c["dist"] < -MAX_PENETRATION]
        if robot_contacts or deep:
            failures.append((i, robot_contacts + deep))
    assert not failures, (
        f"{label}: {len(failures)}/{qpos.shape[0]} resets start with robot contacts or "
        f"interpenetration, e.g. {failures[:3]}"
    )


def test_reset_has_no_robot_contacts_or_interpenetration(bundle: _TaskBundle):
    out = bundle.out
    _check_reset_contacts(
        bundle, out["qpos0"], out["mocap_pos0"], out["mocap_quat0"], "MJX reset"
    )
    scan = bundle.scan
    _check_reset_contacts(
        bundle, scan["qpos"], scan["mocap_pos"], scan["mocap_quat"],
        f"{NUM_SCAN_SEEDS}-seed reset scan",
    )


def test_all_collision_pairs_supported_by_mjx(bundle: _TaskBundle):
    """Every geom pair MJX would collide must have an MJX collision function.

    Stock MJX (impl="jax") has no e.g. (cylinder, box) function, and the Panda fingertip
    pads are boxes, so an unsupported pair means a knob/handle the gripper cannot touch (or,
    depending on the MuJoCo version, a `put_model` failure). Pairs are enumerated with MJX's
    own filter (contype/conaffinity, weld/parent filtering, <exclude>, explicit <pair>) and
    checked against the EFFECTIVE collision table at test time: `curriculum_learning.tasks`
    is imported at module load, so any extra pairs registered by the shared base class
    (e.g. box-cylinder support) are honoured; the stock table is never hard-coded.
    """
    from mujoco.mjx._src import collision_driver
    from mujoco.mjx._src.types import GeomType

    m = bundle.m
    bad = set()
    for g1, g2, _ in collision_driver.geom_pairs(m):
        t1, t2 = GeomType(int(m.geom_type[g1])), GeomType(int(m.geom_type[g2]))
        if not (
            collision_driver.has_collision_fn(t1, t2)
            or collision_driver.has_collision_fn(t2, t1)
        ):
            n1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g1) or f"geom{g1}"
            n2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g2) or f"geom{g2}"
            bad.add((n1, t1.name, n2, t2.name))
    assert not bad, f"unsupported MJX collision pairs: {sorted(bad)[:10]}"


def test_reset_never_starts_solved(bundle: _TaskBundle):
    out, env = bundle.out, bundle.env
    kp0 = out["kp0"]
    assert np.all(kp0 > MIN_INIT_KP_DIST), f"initial keypoint distance too small: {kp0}"
    assert np.all(out["success0"] == 0.0)
    # Design rule 2 (TASKS.md): every active entity's goal is distinct from its start.
    for e in range(int(env.num_entities)):
        base = PROPRIO_OBS_DIM + e * ENTITY_SLOT_OBS_DIM
        off = base + 1 + 3 + NUM_KEYPOINTS * 3  # goal_kp_rel_obj block
        rel = out["obs0"][:, off : off + NUM_KEYPOINTS * 3].reshape(NUM_SEEDS, NUM_KEYPOINTS, 3)
        per_entity = np.linalg.norm(rel, axis=-1).mean(axis=-1)
        assert np.all(per_entity > METHOD_A_CONFIG.success_tol), (
            f"entity {e} starts solved: kp dist {per_entity}"
        )


def test_obs_entity_slots_masked(bundle: _TaskBundle):
    out, env = bundle.out, bundle.env
    M = int(env.num_entities)
    for e in range(METHOD_A_CONFIG.max_entities):
        base = PROPRIO_OBS_DIM + e * ENTITY_SLOT_OBS_DIM
        slot = out["obs0"][:, base : base + ENTITY_SLOT_OBS_DIM]
        if e < M:
            assert np.all(slot[:, 0] == 1.0), f"active slot {e} mask != 1"
        else:
            assert np.all(slot == 0.0), f"inactive slot {e} not zeroed"


def test_finite_after_zero_action_steps(bundle: _TaskBundle):
    out = bundle.out
    assert out["obs5"].shape == (NUM_SEEDS, 155)
    for key in ("obs0", "obs5", "qpos0", "qpos5", "qvel5", "rewards", "kp0"):
        assert np.all(np.isfinite(out[key])), f"non-finite values in {key}"
    assert np.all(out["dones"] == 0.0), f"episode terminated under zero action: {out['dones']}"
    # Reward is bounded by alpha + beta (+ zero action penalty here).
    assert np.all(out["rewards"] <= METHOD_A_CONFIG.alpha + METHOD_A_CONFIG.beta + 1e-5)
    assert np.all(out["rewards"] >= -1e-5)
