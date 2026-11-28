"""Extra MJX (JAX backend) collision function: cylinder <-> box.

Stock ``mujoco.mjx`` (JAX implementation) has no collision function for the
``(CYLINDER, BOX)`` geom pair, and ``mjx.put_model(..., impl="jax")`` raises
``NotImplementedError`` for any model in which such a pair can collide. The
Warp backend (``mujoco_warp``, used on Colab GPUs) supports the pair natively
(GJK/EPA + face clipping), so without this module the same scenes could not run
in local CPU tests.

Approach: the cylinder is represented as an N-gon prism (``PRISM_SIDES``) and
routed through MJX's own separating-axis convex collider
(``collision_convex._convex_convex``, the code path MJX uses for box<->mesh),
which returns a clipped multi-point contact manifold (4 points). The prism's
vertex radius is chosen so the vertex and face radii straddle the true radius
(max radial error ~ r * 1% for N=16, i.e. ~0.3 mm for r = 3 cm).

Validation against an analytic support-function ground truth (random shallow
penetrations, 0.5-6 mm): median depth error 0.14 mm, p99 0.81 mm, no missed
contacts (CPU MuJoCo's own libccd path: median 0.09 mm, p99 2.6 mm). Resting /
balancing / pinching scenes match CPU MuJoCo trajectories to within a few mm
over 2 s. See ``tests/test_mjx_collision_ext.py``.

Cylinders against planes, spheres, capsules and cylinders keep MJX's native
colliders; only the missing pair is added. Call :func:`register` once before
``mjx.put_model`` -- it is idempotent and runs automatically on import of
``curriculum_learning.tasks.custom_panda_base``.
"""

from __future__ import annotations

import jax
from jax import numpy as jp
import numpy as np
from mujoco.mjx._src import collision_convex
from mujoco.mjx._src import collision_driver
from mujoco.mjx._src import math
from mujoco.mjx._src import mesh as mjx_mesh
from mujoco.mjx._src.collision_types import ConvexInfo, GeomInfo
from mujoco.mjx._src.types import GeomType

PRISM_SIDES = 16
CYLINDER_BOX_NCON = 4


def _unit_prism(n: int = PRISM_SIDES):
  """Unit N-gon prism: radius ~1, half-height 1, MJX-style padded faces."""
  theta = 2.0 * np.pi * (np.arange(n) + 0.5) / n
  rv = 2.0 / (1.0 + np.cos(np.pi / n))  # mean of vertex & face radius == 1
  ring = np.stack([rv * np.cos(theta), rv * np.sin(theta)], axis=1)
  vert = np.concatenate([
      np.concatenate([ring, -np.ones((n, 1))], axis=1),  # 0..n-1   bottom ring
      np.concatenate([ring, np.ones((n, 1))], axis=1),   # n..2n-1  top ring
  ])
  faces = [list(range(n - 1, -1, -1)), list(range(n, 2 * n))]  # CCW caps
  for i in range(n):
    j = (i + 1) % n
    quad = [i, j, n + j, n + i]  # CCW seen from outside
    faces.append(quad + [quad[-1]] * (n - 4))  # pad to n verts like MJX meshes
  face = np.array(faces)
  face_normal = mjx_mesh._get_face_norm(vert, face)
  edge, edge_face_normal = mjx_mesh._get_edge_normals(face, face_normal)
  return vert, face, face_normal, edge, edge_face_normal


_PRISM = _unit_prism()


def _prism_info(info: GeomInfo) -> ConvexInfo:
  """Batched ConvexInfo for cylinder geoms (size = [radius, half_height, _])."""
  vert, face, face_normal, edge, edge_face_normal = _PRISM
  scale = jp.stack([info.size[:, 0], info.size[:, 0], info.size[:, 1]], axis=1)
  v = jp.asarray(vert)[None] * scale[:, None, :]
  f = jp.asarray(vert[face])[None] * scale[:, None, None, :]
  # Side/cap face normals are invariant to the (r, r, h) scaling.
  return ConvexInfo(
      info.pos, info.mat, info.size, v, f,
      jp.asarray(face_normal), jp.asarray(edge), jp.asarray(edge_face_normal),
  )


def cylinder_box(m, d, key, geom):
  """MJX collision-driver function for (CYLINDER, BOX) geom pairs."""
  del key
  g1, g2 = geom.T
  cy = _prism_info(GeomInfo(d.geom_xpos[g1], d.geom_xmat[g1], m.geom_size[g1]))
  bx = mjx_mesh.box(GeomInfo(d.geom_xpos[g2], d.geom_xmat[g2], m.geom_size[g2]))
  ax_cy = jax.tree_util.tree_map(lambda x: None, cy).replace(
      pos=0, mat=0, size=0, vert=0, face=0)
  ax_bx = jax.tree_util.tree_map(lambda x: None, bx).replace(
      pos=0, mat=0, size=0, vert=0, face=0)
  dist, pos, n = jax.vmap(
      collision_convex._convex_convex, in_axes=(ax_cy, ax_bx))(cy, bx)
  frame = jax.vmap(jax.vmap(math.make_frame))(n)
  return jax.tree_util.tree_map(jp.concatenate, (dist, pos, frame))


cylinder_box.ncon = CYLINDER_BOX_NCON


def register() -> None:
  """Adds the (CYLINDER, BOX) pair to MJX's JAX collision table (idempotent)."""
  collision_driver._COLLISION_FUNC[(GeomType.CYLINDER, GeomType.BOX)] = cylinder_box


def is_registered() -> bool:
  return collision_driver.has_collision_fn(GeomType.CYLINDER, GeomType.BOX)


__all__ = [
    "CYLINDER_BOX_NCON", "PRISM_SIDES", "cylinder_box", "is_registered", "register",
]
