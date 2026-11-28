"""Regression tests for the MJX JAX (CYLINDER, BOX) collider (mjx_collision_ext)."""

from __future__ import annotations

import jax
import jax.numpy as jp
import mujoco
from mujoco import mjx
import numpy as np
import pytest

import curriculum_learning.tasks  # noqa: F401  (registers the collider on import)
from curriculum_learning import mjx_collision_ext

R, H = 0.03, 0.05
BOX = np.array([0.04, 0.025, 0.06])

PAIR_XML = f"""<mujoco><option gravity="0 0 0"/><worldbody>
<body name="c"><freejoint/><geom type="cylinder" size="{R} {H}"/></body>
<body name="b" pos="0 0 0.2"><freejoint/><geom type="box" size="{BOX[0]} {BOX[1]} {BOX[2]}"/></body>
</worldbody></mujoco>"""

SCENE_XML = """<mujoco><option timestep="0.005" iterations="12" ls_iterations="16"/>
<custom><numeric name="max_contact_points" data="32"/></custom>
<worldbody><geom type="plane" size="2 2 0.1"/>{body}</worldbody></mujoco>"""

SCENES = {
    # cylinder lying on its side on a box platform (spurious rolling regression)
    "cyl_lying_on_box": """
      <body pos="0.5 0 0.05"><geom type="box" size="0.15 0.15 0.05"/></body>
      <body pos="0.5 0 0.131" quat="0.7071068 0.7071068 0 0"><freejoint/>
        <geom type="cylinder" size="0.03 0.06" mass="0.1"/></body>""",
    # cylinder standing on its cap on a box platform
    "cyl_upright_on_box": """
      <body pos="0.5 0 0.05"><geom type="box" size="0.15 0.15 0.05"/></body>
      <body pos="0.5 0 0.151"><freejoint/>
        <geom type="cylinder" size="0.03 0.05" mass="0.1"/></body>""",
    # box bar balanced across a lying cylinder ridge
    "bar_on_cyl_fulcrum": """
      <body pos="0.5 0 0.02" quat="0.7071068 0.7071068 0 0"><geom type="cylinder" size="0.02 0.08"/></body>
      <body pos="0.5 0 0.0525"><freejoint/>
        <geom type="box" size="0.15 0.02 0.0125" mass="0.2"/></body>""",
}


def _true_depth(cp, cmat, bp, bmat, dirs):
  """Exact penetration depth via support functions, minimised over directions."""
  na = dirs @ cmat[:, 2]
  h_cyl = dirs @ cp + R * np.sqrt(np.maximum(0.0, 1.0 - na**2)) + H * np.abs(na)
  h_box = -(dirs @ bp) + np.abs(dirs @ bmat) @ BOX
  return float((h_cyl + h_box).min())


def test_registered_and_put_model_succeeds():
  assert mjx_collision_ext.is_registered()
  m = mujoco.MjModel.from_xml_string(PAIR_XML)
  mjx.put_model(m, impl="jax")  # stock MJX raises NotImplementedError here


def test_depth_matches_analytic_ground_truth():
  m = mujoco.MjModel.from_xml_string(PAIR_XML)
  d = mujoco.MjData(m)
  mx = mjx.put_model(m, impl="jax")
  fwd = jax.jit(lambda q: mjx.forward(mx, mjx.make_data(mx, impl="jax").replace(qpos=q)))
  g = np.random.default_rng(1).normal(size=(100_000, 3))
  dirs = g / np.linalg.norm(g, axis=1, keepdims=True)
  rng = np.random.default_rng(0)
  errs, missed = [], 0
  while len(errs) < 60:
    q = np.zeros(m.nq)
    for s in (3, 10):
      qq = rng.normal(size=4)
      q[s:s + 4] = qq / np.linalg.norm(qq)
    q[7:10] = rng.uniform(-0.09, 0.09, size=3)
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)
    td = _true_depth(d.geom_xpos[0], d.geom_xmat[0].reshape(3, 3),
                     d.geom_xpos[1], d.geom_xmat[1].reshape(3, 3), dirs)
    if not 5e-4 <= td <= 6e-3:
      continue
    ours = -float(np.asarray(fwd(jp.asarray(q))._impl.contact.dist).min())
    missed += ours <= 0.0
    errs.append(abs(ours - td))
  errs = np.array(errs)
  assert missed == 0
  assert np.median(errs) < 0.5e-3
  assert np.percentile(errs, 95) < 1.5e-3


@pytest.mark.parametrize("name", sorted(SCENES))
def test_resting_scenes_match_cpu_mujoco(name):
  m = mujoco.MjModel.from_xml_string(SCENE_XML.format(body=SCENES[name]))
  d = mujoco.MjData(m)
  mujoco.mj_forward(m, d)
  mx = mjx.put_model(m, impl="jax")
  dx = mjx.make_data(mx, impl="jax").replace(qpos=jp.asarray(d.qpos))
  run = jax.jit(lambda x: jax.lax.fori_loop(0, 200, lambda i, y: mjx.step(mx, y), x))
  dx = run(dx)  # 1.0 s
  for _ in range(200):
    mujoco.mj_step(m, d)
  q_jx = np.asarray(dx.qpos[:7])
  assert np.isfinite(q_jx).all()
  assert np.linalg.norm(q_jx[:3] - d.qpos[:3]) < 5e-3            # within 5 mm of CPU
  cos = abs(float(np.dot(q_jx[3:7], d.qpos[3:7])))
  assert np.degrees(2 * np.arccos(min(1.0, cos))) < 5.0           # within 5 deg of CPU
