"""Family 4: Precision Placement, Balancing & Contact-Rich Insertion (Tasks #23-#30).

All 8 tasks belong to skill family `"precision_insertion"` with `num_entities = 1`
and share the strictly frozen Method A Multi-Entity Keypoint Reward and unified
155-D observation vector via `MethodACustomPandaEnv`:

- #23 `DropCubeInBin` (★★): Pick a cube and drop/place it inside a wide open-top bin.
- #24 `ExtractCubeFromTightBin` (★★★): Reach into a narrow, deep open-top box and
  extract the cube onto a tabletop target pad.
- #25 `PlaceCubeOnPedestal` (★★★): Set a cube stably on top of a narrow elevated
  pedestal pillar.
- #26 `InsertBlockLooseSlot` (★★★): Insert an upright rectangular block vertically
  into a forgiving-clearance rectangular slot (~12 mm clearance/side).
- #27 `InsertBlockTightSlot` (★★★★): Insert an upright rectangular block vertically
  into a tight-clearance rectangular slot (~4 mm clearance/side).
- #28 `BalanceBarOnFulcrum` (★★★★★): Place a long rectangular bar horizontally
  centered across a narrow flat-top ridge fulcrum so it balances stably.
- #29 `ThreadRingOnPeg` (★★★★★): Grasp a hollow square ring (4 welded boxes) and
  thread it down onto a vertical cylindrical peg.
- #30 `InsertPegHorizontal` (★★★★★): Grasp a horizontal peg and slide it sideways
  along +y into a horizontal square collar mounted on a static stand.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass
import math
from typing import Any, Dict, Optional, Tuple

import jax
import jax.numpy as jnp
from mujoco import mjx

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


# ---------------------------------------------------------------------------
# Task #23: DropCubeInBin (★★, M=1)
# ---------------------------------------------------------------------------

_DROP_CUBE_IN_BIN_XML = f"""\
<mujoco model="panda drop cube in bin">
  <include file="mjx_scene.xml"/>

  <worldbody>
    <camera name="side" pos="0.50 1.25 0.50" xyaxes="-0.99 0.14 0.00 0.00 0.00 1.00"/>

    <!-- Movable cube spawning on the left -->
    <body name="box" pos="0.46 -0.13 0.03">
      <freejoint name="box_joint"/>
      <geom type="box" name="box" size="0.02 0.02 0.03" condim="3"
            friction="1 .03 .003" rgba="0.1 0.85 0.2 1"
            contype="3" conaffinity="3" solref="0.01 1"/>
    </body>

    <!-- Wide open-top static bin on the right: inner 0.14 x 0.14 m, wall height 0.07 m -->
    <body name="bin" pos="0.50 0.12 0">
      <geom name="bin_front" type="box" pos="-0.076 0 0.035" size="0.006 0.082 0.035"
            rgba="0.52 0.44 0.36 1" contype="2" conaffinity="3" solref="0.01 1"/>
      <geom name="bin_back" type="box" pos="0.076 0 0.035" size="0.006 0.082 0.035"
            rgba="0.52 0.44 0.36 1" contype="2" conaffinity="3" solref="0.01 1"/>
      <geom name="bin_left" type="box" pos="0 -0.076 0.035" size="0.070 0.006 0.035"
            rgba="0.48 0.40 0.32 1" contype="2" conaffinity="3" solref="0.01 1"/>
      <geom name="bin_right" type="box" pos="0 0.076 0.035" size="0.070 0.006 0.035"
            rgba="0.48 0.40 0.32 1" contype="2" conaffinity="3" solref="0.01 1"/>
    </body>

    <!-- Translucent target marker inside the bin -->
    <body mocap="true" name="mocap_target" pos="0.50 0.12 0.03">
      <geom type="box" size="0.02 0.02 0.03" rgba="0.1 0.85 0.2 0.28"
            contype="0" conaffinity="0"/>
    </body>
  </worldbody>

  <keyframe>
    <key name="home"
      qpos="{_PANDA_HOME_QPOS} 0.46 -0.13 0.03 1 0 0 0"
      ctrl="{_PANDA_HOME_CTRL}"/>
  </keyframe>
</mujoco>
"""


# ---------------------------------------------------------------------------
# Task #24: ExtractCubeFromTightBin (★★★, M=1)
# ---------------------------------------------------------------------------

_EXTRACT_CUBE_FROM_TIGHT_BIN_XML = f"""\
<mujoco model="panda extract cube from tight bin">
  <include file="mjx_scene.xml"/>

  <worldbody>
    <camera name="side" pos="0.50 1.25 0.50" xyaxes="-0.99 0.14 0.00 0.00 0.00 1.00"/>

    <!-- Movable cube spawning inside the tight open-top box -->
    <body name="box" pos="0.48 -0.10 0.03">
      <freejoint name="box_joint"/>
      <geom type="box" name="box" size="0.02 0.02 0.03" condim="3"
            friction="1 .03 .003" rgba="0.15 0.65 0.95 1"
            contype="3" conaffinity="3" solref="0.01 1"/>
    </body>

    <!-- Narrow, deep open-top static box: inner 0.095 x 0.095 m, wall height 0.075 m.
         Inner half-width 0.0475 m vs. cube half-width 0.02 m + spawn jitter <= 0.006 m leaves
         >= 21.5 mm per side, just enough for a 15.2 mm Panda finger pad (+6 mm slack) to slide
         down beside the cube. Fully opened fingers span 0.11 m > 0.095 m, so the gripper must
         be partially closed to enter without jamming on the rim. -->
    <body name="tight_bin" pos="0.48 -0.10 0">
      <geom name="tbin_front" type="box" pos="-0.0525 0 0.0375" size="0.005 0.0575 0.0375"
            rgba="0.46 0.38 0.32 1" contype="2" conaffinity="3" solref="0.01 1"/>
      <geom name="tbin_back" type="box" pos="0.0525 0 0.0375" size="0.005 0.0575 0.0375"
            rgba="0.46 0.38 0.32 1" contype="2" conaffinity="3" solref="0.01 1"/>
      <geom name="tbin_left" type="box" pos="0 -0.0525 0.0375" size="0.0475 0.005 0.0375"
            rgba="0.42 0.34 0.28 1" contype="2" conaffinity="3" solref="0.01 1"/>
      <geom name="tbin_right" type="box" pos="0 0.0525 0.0375" size="0.0475 0.005 0.0375"
            rgba="0.42 0.34 0.28 1" contype="2" conaffinity="3" solref="0.01 1"/>
    </body>

    <!-- Visual-only tabletop target pad outside the bin -->
    <geom name="target_pad" type="box" pos="0.48 0.12 0.0005" size="0.06 0.06 0.0005"
          rgba="0.15 0.65 0.95 0.22" contype="0" conaffinity="0"/>

    <!-- Translucent target marker on the tabletop pad -->
    <body mocap="true" name="mocap_target" pos="0.48 0.12 0.03">
      <geom type="box" size="0.02 0.02 0.03" rgba="0.15 0.65 0.95 0.28"
            contype="0" conaffinity="0"/>
    </body>
  </worldbody>

  <keyframe>
    <key name="home"
      qpos="{_PANDA_HOME_QPOS} 0.48 -0.10 0.03 1 0 0 0"
      ctrl="{_PANDA_HOME_CTRL}"/>
  </keyframe>
</mujoco>
"""


# ---------------------------------------------------------------------------
# Task #25: PlaceCubeOnPedestal (★★★, M=1)
# ---------------------------------------------------------------------------

_PLACE_CUBE_ON_PEDESTAL_XML = f"""\
<mujoco model="panda place cube on pedestal">
  <include file="mjx_scene.xml"/>

  <worldbody>
    <camera name="side" pos="0.50 1.25 0.50" xyaxes="-0.99 0.14 0.00 0.00 0.00 1.00"/>

    <!-- Movable cube spawning on the table -->
    <body name="box" pos="0.44 -0.12 0.03">
      <freejoint name="box_joint"/>
      <geom type="box" name="box" size="0.02 0.02 0.03" condim="3"
            friction="1 .03 .003" rgba="0.95 0.55 0.15 1"
            contype="3" conaffinity="3" solref="0.01 1"/>
    </body>

    <!-- Narrow elevated static pedestal pillar (top surface at z = 0.10) -->
    <body name="pedestal" pos="0.50 0.10 0.05">
      <geom name="pedestal_pillar" type="box" pos="0 0 0" size="0.028 0.028 0.05"
            condim="3" friction="1 .03 .003" rgba="0.45 0.45 0.50 1"
            contype="2" conaffinity="3" solref="0.01 1"/>
    </body>

    <!-- Translucent target marker resting on top of pedestal (z = 0.13) -->
    <body mocap="true" name="mocap_target" pos="0.50 0.10 0.13">
      <geom type="box" size="0.02 0.02 0.03" rgba="0.95 0.55 0.15 0.28"
            contype="0" conaffinity="0"/>
    </body>
  </worldbody>

  <keyframe>
    <key name="home"
      qpos="{_PANDA_HOME_QPOS} 0.44 -0.12 0.03 1 0 0 0"
      ctrl="{_PANDA_HOME_CTRL}"/>
  </keyframe>
</mujoco>
"""


# ---------------------------------------------------------------------------
# Task #26: InsertBlockLooseSlot (★★★, M=1)
# ---------------------------------------------------------------------------

_INSERT_BLOCK_LOOSE_SLOT_XML = f"""\
<mujoco model="panda insert block loose slot">
  <include file="mjx_scene.xml"/>

  <worldbody>
    <camera name="side" pos="0.50 1.25 0.50" xyaxes="-0.99 0.14 0.00 0.00 0.00 1.00"/>

    <!-- Standing rectangular block on the left (0.044 x 0.032 x 0.080 m) -->
    <body name="block" pos="0.46 -0.12 0.04">
      <freejoint name="block_joint"/>
      <geom type="box" name="block" size="0.022 0.016 0.04" condim="3"
            friction="1 .03 .003" rgba="0.20 0.80 0.35 1"
            contype="3" conaffinity="3" solref="0.01 1"/>
    </body>

    <!-- Forgiving-clearance rectangular slot: inner 0.068 x 0.056 m (~12 mm/side), height 0.055 m -->
    <body name="loose_slot" pos="0.50 0.10 0">
      <geom name="lslot_front" type="box" pos="-0.041 0 0.0275" size="0.007 0.042 0.0275"
            rgba="0.50 0.45 0.40 1" contype="2" conaffinity="3" solref="0.01 1"/>
      <geom name="lslot_back" type="box" pos="0.041 0 0.0275" size="0.007 0.042 0.0275"
            rgba="0.50 0.45 0.40 1" contype="2" conaffinity="3" solref="0.01 1"/>
      <geom name="lslot_left" type="box" pos="0 -0.035 0.0275" size="0.034 0.007 0.0275"
            rgba="0.45 0.40 0.35 1" contype="2" conaffinity="3" solref="0.01 1"/>
      <geom name="lslot_right" type="box" pos="0 0.035 0.0275" size="0.034 0.007 0.0275"
            rgba="0.45 0.40 0.35 1" contype="2" conaffinity="3" solref="0.01 1"/>
    </body>

    <!-- Translucent target marker vertically seated inside loose slot -->
    <body mocap="true" name="mocap_target" pos="0.50 0.10 0.04">
      <geom type="box" size="0.022 0.016 0.04" rgba="0.20 0.80 0.35 0.28"
            contype="0" conaffinity="0"/>
    </body>
  </worldbody>

  <keyframe>
    <key name="home"
      qpos="{_PANDA_HOME_QPOS} 0.46 -0.12 0.04 1 0 0 0"
      ctrl="{_PANDA_HOME_CTRL}"/>
  </keyframe>
</mujoco>
"""


# ---------------------------------------------------------------------------
# Task #27: InsertBlockTightSlot (★★★★, M=1)
# ---------------------------------------------------------------------------

_INSERT_BLOCK_TIGHT_SLOT_XML = f"""\
<mujoco model="panda insert block tight slot">
  <include file="mjx_scene.xml"/>

  <worldbody>
    <camera name="side" pos="0.50 1.25 0.50" xyaxes="-0.99 0.14 0.00 0.00 0.00 1.00"/>

    <!-- Standing rectangular block on the left (0.044 x 0.032 x 0.080 m) -->
    <body name="block" pos="0.46 -0.12 0.04">
      <freejoint name="block_joint"/>
      <geom type="box" name="block" size="0.022 0.016 0.04" condim="3"
            friction="1 .03 .003" rgba="0.85 0.25 0.30 1"
            contype="3" conaffinity="3" solref="0.01 1"/>
    </body>

    <!-- Tight-clearance rectangular slot: inner 0.052 x 0.040 m (~4 mm/side), height 0.055 m -->
    <body name="tight_slot" pos="0.50 0.10 0">
      <geom name="tslot_front" type="box" pos="-0.033 0 0.0275" size="0.007 0.034 0.0275"
            rgba="0.42 0.42 0.48 1" contype="2" conaffinity="3" solref="0.01 1"/>
      <geom name="tslot_back" type="box" pos="0.033 0 0.0275" size="0.007 0.034 0.0275"
            rgba="0.42 0.42 0.48 1" contype="2" conaffinity="3" solref="0.01 1"/>
      <geom name="tslot_left" type="box" pos="0 -0.027 0.0275" size="0.026 0.007 0.0275"
            rgba="0.38 0.38 0.44 1" contype="2" conaffinity="3" solref="0.01 1"/>
      <geom name="tslot_right" type="box" pos="0 0.027 0.0275" size="0.026 0.007 0.0275"
            rgba="0.38 0.38 0.44 1" contype="2" conaffinity="3" solref="0.01 1"/>
    </body>

    <!-- Translucent target marker vertically seated inside tight slot -->
    <body mocap="true" name="mocap_target" pos="0.50 0.10 0.04">
      <geom type="box" size="0.022 0.016 0.04" rgba="0.85 0.25 0.30 0.28"
            contype="0" conaffinity="0"/>
    </body>
  </worldbody>

  <keyframe>
    <key name="home"
      qpos="{_PANDA_HOME_QPOS} 0.46 -0.12 0.04 1 0 0 0"
      ctrl="{_PANDA_HOME_CTRL}"/>
  </keyframe>
</mujoco>
"""


# ---------------------------------------------------------------------------
# Task #28: BalanceBarOnFulcrum (★★★★★, M=1)
# ---------------------------------------------------------------------------

_BALANCE_BAR_ON_FULCRUM_XML = f"""\
<mujoco model="panda balance bar on fulcrum">
  <include file="mjx_scene.xml"/>

  <worldbody>
    <camera name="side" pos="0.50 1.25 0.50" xyaxes="-0.99 0.14 0.00 0.00 0.00 1.00"/>

    <!-- Long rectangular bar spawning on the left (0.170 x 0.032 x 0.028 m) -->
    <body name="bar" pos="0.46 -0.14 0.014">
      <freejoint name="bar_joint"/>
      <geom type="box" name="bar" size="0.085 0.016 0.014" condim="3"
            friction="1.2 .03 .003" rgba="0.90 0.72 0.15 1"
            contype="3" conaffinity="3" solref="0.01 1"/>
    </body>

    <!-- Narrow flat-top static ridge fulcrum on the right (top at z = 0.050) -->
    <body name="fulcrum" pos="0.50 0.10 0.025">
      <geom name="fulcrum_ridge" type="box" pos="0 0 0" size="0.009 0.04 0.025"
            condim="3" friction="1.2 .03 .003" rgba="0.38 0.40 0.46 1"
            contype="2" conaffinity="3" solref="0.01 1"/>
    </body>

    <!-- Translucent target marker centered horizontally across the ridge (z = 0.064) -->
    <body mocap="true" name="mocap_target" pos="0.50 0.10 0.064">
      <geom type="box" size="0.085 0.016 0.014" rgba="0.90 0.72 0.15 0.28"
            contype="0" conaffinity="0"/>
    </body>
  </worldbody>

  <keyframe>
    <key name="home"
      qpos="{_PANDA_HOME_QPOS} 0.46 -0.14 0.014 1 0 0 0"
      ctrl="{_PANDA_HOME_CTRL}"/>
  </keyframe>
</mujoco>
"""


# ---------------------------------------------------------------------------
# Task #29: ThreadRingOnPeg (★★★★★, M=1)
# ---------------------------------------------------------------------------

_THREAD_RING_ON_PEG_XML = f"""\
<mujoco model="panda thread ring on peg">
  <include file="mjx_scene.xml"/>

  <worldbody>
    <camera name="side" pos="0.50 1.25 0.50" xyaxes="-0.99 0.14 0.00 0.00 0.00 1.00"/>

    <!-- Hollow square ring (4 welded box geoms): inner opening 0.046 x 0.046 m, bar thickness 0.012 m.
         Light (density 300 -> ~20 g) so a single-bar pinch 2.9 cm off the CoM holds it level
         instead of letting it swing ~50 deg about the pinch axis (MuJoCo soft-contact creep). -->
    <body name="ring" pos="0.46 -0.13 0.012">
      <freejoint name="ring_joint"/>
      <geom name="ring_front" type="box" density="300" pos="-0.029 0 0" size="0.006 0.035 0.012"
            condim="3" friction="1 .03 .003" rgba="0.65 0.25 0.90 1"
            contype="3" conaffinity="3" solref="0.01 1"/>
      <geom name="ring_back" type="box" density="300" pos="0.029 0 0" size="0.006 0.035 0.012"
            condim="3" friction="1 .03 .003" rgba="0.65 0.25 0.90 1"
            contype="3" conaffinity="3" solref="0.01 1"/>
      <geom name="ring_left" type="box" density="300" pos="0 -0.029 0" size="0.023 0.006 0.012"
            condim="3" friction="1 .03 .003" rgba="0.60 0.22 0.85 1"
            contype="3" conaffinity="3" solref="0.01 1"/>
      <geom name="ring_right" type="box" density="300" pos="0 0.029 0" size="0.023 0.006 0.012"
            condim="3" friction="1 .03 .003" rgba="0.60 0.22 0.85 1"
            contype="3" conaffinity="3" solref="0.01 1"/>
    </body>

    <!-- Vertical static cylindrical peg: radius 0.014 m (diameter 2.8 cm), height 0.085 m.
         Ring inner half-width 0.023 m vs. peg radius 0.014 m gives 9 mm radial clearance. The peg
         is short enough that the ring can be held already threaded around the peg top while the
         palm capsule (which spans the ring centre during a bar pinch) stays above it; on release
         the ring slides down the peg to its base. (A taller peg leaves almost no such window.) -->
    <body name="peg" pos="0.50 0.11 0.0425">
      <geom name="peg_cyl" type="cylinder" pos="0 0 0" size="0.014 0.0425"
            condim="3" friction="0.6 .02 .002" rgba="0.45 0.48 0.54 1"
            contype="2" conaffinity="3" solref="0.01 1"/>
    </body>

    <!-- Translucent target marker threaded down onto peg base (z = 0.012) -->
    <body mocap="true" name="mocap_target" pos="0.50 0.11 0.012">
      <geom type="box" pos="-0.029 0 0" size="0.006 0.035 0.012"
            rgba="0.65 0.25 0.90 0.28" contype="0" conaffinity="0"/>
      <geom type="box" pos="0.029 0 0" size="0.006 0.035 0.012"
            rgba="0.65 0.25 0.90 0.28" contype="0" conaffinity="0"/>
      <geom type="box" pos="0 -0.029 0" size="0.023 0.006 0.012"
            rgba="0.65 0.25 0.90 0.28" contype="0" conaffinity="0"/>
      <geom type="box" pos="0 0.029 0" size="0.023 0.006 0.012"
            rgba="0.65 0.25 0.90 0.28" contype="0" conaffinity="0"/>
    </body>
  </worldbody>

  <keyframe>
    <key name="home"
      qpos="{_PANDA_HOME_QPOS} 0.46 -0.13 0.012 1 0 0 0"
      ctrl="{_PANDA_HOME_CTRL}"/>
  </keyframe>
</mujoco>
"""


# ---------------------------------------------------------------------------
# Task #30: InsertPegHorizontal (★★★★★, M=1)
# ---------------------------------------------------------------------------

_SQRT2_HALF = f"{math.sqrt(0.5):.8f}"

_INSERT_PEG_HORIZONTAL_XML = f"""\
<mujoco model="panda insert peg horizontal">
  <include file="mjx_scene.xml"/>

  <worldbody>
    <camera name="side" pos="0.50 1.25 0.50" xyaxes="-0.99 0.14 0.00 0.00 0.00 1.00"/>

    <!-- Horizontal square peg (length 0.140 m along local x, 0.024 x 0.024 m cross-section).
         Grasped near its centre it stays level (an end grasp lets it droop about the pinch axis). -->
    <body name="peg" pos="0.45 -0.13 0.012" quat="{_SQRT2_HALF} 0 0 {_SQRT2_HALF}">
      <freejoint name="peg_joint"/>
      <geom type="box" name="peg" size="0.07 0.012 0.012" condim="3"
            friction="1 .03 .003" rgba="0.15 0.82 0.78 1"
            contype="3" conaffinity="3" solref="0.01 1"/>
    </body>

    <!-- Horizontal hollow square collar mounted on a static stand at centre (0.50, 0.12, 0.08):
         opening along the y-axis, inner 0.040 x 0.040 m (x in [0.48, 0.52], z in [0.060, 0.100]),
         depth 0.040 m along y (y in [0.10, 0.14]). Peg 0.024 m square -> 8 mm clearance per side. -->
    <body name="collar_stand" pos="0.50 0.12 0">
      <geom name="collar_leg" type="box" pos="0 0 0.024" size="0.020 0.018 0.024"
            rgba="0.38 0.40 0.44 1" contype="2" conaffinity="3" solref="0.01 1"/>
      <geom name="collar_bottom" type="box" pos="0 0 0.054" size="0.032 0.020 0.006"
            rgba="0.48 0.50 0.55 1" contype="2" conaffinity="3" solref="0.01 1"/>
      <geom name="collar_top" type="box" pos="0 0 0.106" size="0.032 0.020 0.006"
            rgba="0.48 0.50 0.55 1" contype="2" conaffinity="3" solref="0.01 1"/>
      <geom name="collar_front" type="box" pos="-0.026 0 0.08" size="0.006 0.020 0.020"
            rgba="0.44 0.46 0.52 1" contype="2" conaffinity="3" solref="0.01 1"/>
      <geom name="collar_back" type="box" pos="0.026 0 0.08" size="0.006 0.020 0.020"
            rgba="0.44 0.46 0.52 1" contype="2" conaffinity="3" solref="0.01 1"/>
    </body>

    <!-- Low static rest block (top at z = 0.060, flush with the collar floor) under the peg's
         trailing half: when seated, the peg CoM (y = 0.07) lies outside the collar, so without this
         rest the released peg would tip out of the collar and the goal pose would not be stable. -->
    <body name="peg_rest" pos="0.50 0.03 0.03">
      <geom name="peg_rest_block" type="box" size="0.020 0.012 0.030"
            rgba="0.38 0.40 0.44 1" contype="2" conaffinity="3" solref="0.01 1"/>
    </body>

    <!-- Translucent target marker: peg pushed fully through the collar (leading end flush with the
         far mouth at y = 0.14) and resting on the collar floor (z = 0.060 + 0.012). The peg centre
         (y = 0.07) then sits 3 cm before the near mouth, so a centred grasp keeps the palm capsule
         clear of the collar top plate during the whole insertion. -->
    <body mocap="true" name="mocap_target" pos="0.50 0.07 0.072" quat="{_SQRT2_HALF} 0 0 {_SQRT2_HALF}">
      <geom type="box" size="0.07 0.012 0.012" rgba="0.15 0.82 0.78 0.28"
            contype="0" conaffinity="0"/>
    </body>
  </worldbody>

  <keyframe>
    <key name="home"
      qpos="{_PANDA_HOME_QPOS} 0.45 -0.13 0.012 {_SQRT2_HALF} 0 0 {_SQRT2_HALF}"
      ctrl="{_PANDA_HOME_CTRL}"/>
  </keyframe>
</mujoco>
"""


# ---------------------------------------------------------------------------
# Shared Single-Entity Precision Base Class
# ---------------------------------------------------------------------------

class _SingleFreeObjectPrecisionEnv(MethodACustomPandaEnv, abc.ABC):
    """Shared Method A single-free-object base for Family 4 precision tasks."""

    skill_family = "precision_insertion"
    num_entities = 1

    def __init__(
        self,
        *,
        xml_string: str,
        xml_path: str,
        preferred_body_names: Tuple[str, ...],
        cfg: Any,
        impl: str = "auto",
        naconmax: Optional[int] = None,
        naccdmax: Optional[int] = None,
    ):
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

        self._obj_body_id, self._obj_qpos_adr, self._obj_dof_adr = (
            find_free_object_body(
                self._mj_model, preferred_names=preferred_body_names
            )
        )
        self._target_mocap_id = find_target_mocap_id(
            self._mj_model, candidates=("mocap_target",)
        )

    @abc.abstractmethod
    def _sample_object_and_goal(
        self, rng: jax.Array
    ) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Return `(obj_pos, obj_quat, goal_pos, goal_quat)` for a fresh episode."""

    def _sample_task_reset(
        self, rng: jax.Array, base_data: mjx.Data
    ) -> Tuple[mjx.Data, jax.Array]:
        obj_pos, obj_quat, goal_pos, goal_quat = self._sample_object_and_goal(rng)
        goal_mat = quat_to_mat(goal_quat, xp=jnp)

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

        data = base_data.replace(**replace_kwargs)
        goal_keypoints = self._pack_single_entity_keypoints(goal_pos, goal_mat)
        return data, goal_keypoints

    def _extract_entities(self, data: mjx.Data) -> Tuple[jax.Array, jax.Array]:
        obj_pos = data.xpos[self._obj_body_id]
        obj_mat = data.xmat[self._obj_body_id]
        return (
            self._pack_single_entity_pos(obj_pos),
            self._pack_single_entity_keypoints(obj_pos, obj_mat),
        )

    def _check_out_of_bounds(self, data: mjx.Data) -> jax.Array:
        obj_pos = data.xpos[self._obj_body_id]
        return jnp.any(jnp.abs(obj_pos) > 1.0) | (obj_pos[2] < 0.0)


# ---------------------------------------------------------------------------
# Task Configs & Environments
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DropCubeInBinConfig:
    """Task #23 geometry and randomization parameters."""

    episode_length: int = 500
    spawn_x_range: Tuple[float, float] = (0.42, 0.50)
    spawn_y_range: Tuple[float, float] = (-0.16, -0.10)
    cube_half_height: float = 0.03
    goal_center_xy: Tuple[float, float] = (0.50, 0.12)
    goal_jitter_xy: Tuple[float, float] = (0.03, 0.03)
    action_scale: float = 0.04
    impl: str = "auto"
    naconmax: int = 24 * 1024
    naccdmax: int = 24 * 1024
    njmax: int = 128


class DropCubeInBin(_SingleFreeObjectPrecisionEnv):
    """Task #23 (★★, M=1): Pick up a cube and set it inside a wide open-top bin."""

    task_name = "DropCubeInBin"
    est_difficulty = 2

    def __init__(
        self,
        task_config: Optional[DropCubeInBinConfig] = None,
        impl: str = "auto",
        naconmax: Optional[int] = None,
        naccdmax: Optional[int] = None,
    ):
        super().__init__(
            xml_string=_DROP_CUBE_IN_BIN_XML,
            xml_path="<custom:drop_cube_in_bin>",
            preferred_body_names=("box",),
            cfg=task_config or DropCubeInBinConfig(),
            impl=impl,
            naconmax=naconmax,
            naccdmax=naccdmax,
        )

    def _sample_object_and_goal(
        self, rng: jax.Array
    ) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        cfg = self.task_config
        rng_sx, rng_sy, rng_gx, rng_gy = jax.random.split(rng, 4)

        sx = jax.random.uniform(
            rng_sx, (), minval=cfg.spawn_x_range[0], maxval=cfg.spawn_x_range[1]
        )
        sy = jax.random.uniform(
            rng_sy, (), minval=cfg.spawn_y_range[0], maxval=cfg.spawn_y_range[1]
        )
        gx = cfg.goal_center_xy[0] + jax.random.uniform(
            rng_gx, (), minval=-cfg.goal_jitter_xy[0], maxval=cfg.goal_jitter_xy[0]
        )
        gy = cfg.goal_center_xy[1] + jax.random.uniform(
            rng_gy, (), minval=-cfg.goal_jitter_xy[1], maxval=cfg.goal_jitter_xy[1]
        )

        z = cfg.cube_half_height
        identity_quat = jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
        obj_pos = jnp.array([sx, sy, z], dtype=jnp.float32)
        goal_pos = jnp.array([gx, gy, z], dtype=jnp.float32)
        return obj_pos, identity_quat, goal_pos, identity_quat


@dataclass(frozen=True)
class ExtractCubeFromTightBinConfig:
    """Task #24 geometry and randomization parameters."""

    episode_length: int = 500
    bin_center_xy: Tuple[float, float] = (0.48, -0.10)
    spawn_jitter_xy: Tuple[float, float] = (0.006, 0.006)
    cube_half_height: float = 0.03
    goal_center_xy: Tuple[float, float] = (0.48, 0.12)
    goal_jitter_xy: Tuple[float, float] = (0.03, 0.03)
    action_scale: float = 0.04
    impl: str = "auto"
    naconmax: int = 24 * 1024
    naccdmax: int = 24 * 1024
    njmax: int = 128


class ExtractCubeFromTightBin(_SingleFreeObjectPrecisionEnv):
    """Task #24 (★★★, M=1): Extract a cube from a narrow deep box onto a table pad."""

    task_name = "ExtractCubeFromTightBin"
    est_difficulty = 3

    def __init__(
        self,
        task_config: Optional[ExtractCubeFromTightBinConfig] = None,
        impl: str = "auto",
        naconmax: Optional[int] = None,
        naccdmax: Optional[int] = None,
    ):
        super().__init__(
            xml_string=_EXTRACT_CUBE_FROM_TIGHT_BIN_XML,
            xml_path="<custom:extract_cube_from_tight_bin>",
            preferred_body_names=("box",),
            cfg=task_config or ExtractCubeFromTightBinConfig(),
            impl=impl,
            naconmax=naconmax,
            naccdmax=naccdmax,
        )

    def _sample_object_and_goal(
        self, rng: jax.Array
    ) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        cfg = self.task_config
        rng_sx, rng_sy, rng_gx, rng_gy = jax.random.split(rng, 4)

        sx = cfg.bin_center_xy[0] + jax.random.uniform(
            rng_sx, (), minval=-cfg.spawn_jitter_xy[0], maxval=cfg.spawn_jitter_xy[0]
        )
        sy = cfg.bin_center_xy[1] + jax.random.uniform(
            rng_sy, (), minval=-cfg.spawn_jitter_xy[1], maxval=cfg.spawn_jitter_xy[1]
        )
        gx = cfg.goal_center_xy[0] + jax.random.uniform(
            rng_gx, (), minval=-cfg.goal_jitter_xy[0], maxval=cfg.goal_jitter_xy[0]
        )
        gy = cfg.goal_center_xy[1] + jax.random.uniform(
            rng_gy, (), minval=-cfg.goal_jitter_xy[1], maxval=cfg.goal_jitter_xy[1]
        )

        z = cfg.cube_half_height
        identity_quat = jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
        obj_pos = jnp.array([sx, sy, z], dtype=jnp.float32)
        goal_pos = jnp.array([gx, gy, z], dtype=jnp.float32)
        return obj_pos, identity_quat, goal_pos, identity_quat


@dataclass(frozen=True)
class PlaceCubeOnPedestalConfig:
    """Task #25 geometry and randomization parameters."""

    episode_length: int = 500
    spawn_x_range: Tuple[float, float] = (0.41, 0.47)
    spawn_y_range: Tuple[float, float] = (-0.15, -0.09)
    cube_half_height: float = 0.03
    goal_pos: Tuple[float, float, float] = (0.50, 0.10, 0.13)
    action_scale: float = 0.04
    impl: str = "auto"
    naconmax: int = 24 * 1024
    naccdmax: int = 24 * 1024
    njmax: int = 128


class PlaceCubeOnPedestal(_SingleFreeObjectPrecisionEnv):
    """Task #25 (★★★, M=1): Set a cube stably on top of a narrow elevated pillar."""

    task_name = "PlaceCubeOnPedestal"
    est_difficulty = 3

    def __init__(
        self,
        task_config: Optional[PlaceCubeOnPedestalConfig] = None,
        impl: str = "auto",
        naconmax: Optional[int] = None,
        naccdmax: Optional[int] = None,
    ):
        super().__init__(
            xml_string=_PLACE_CUBE_ON_PEDESTAL_XML,
            xml_path="<custom:place_cube_on_pedestal>",
            preferred_body_names=("box",),
            cfg=task_config or PlaceCubeOnPedestalConfig(),
            impl=impl,
            naconmax=naconmax,
            naccdmax=naccdmax,
        )

    def _sample_object_and_goal(
        self, rng: jax.Array
    ) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        cfg = self.task_config
        rng_sx, rng_sy = jax.random.split(rng, 2)

        sx = jax.random.uniform(
            rng_sx, (), minval=cfg.spawn_x_range[0], maxval=cfg.spawn_x_range[1]
        )
        sy = jax.random.uniform(
            rng_sy, (), minval=cfg.spawn_y_range[0], maxval=cfg.spawn_y_range[1]
        )

        identity_quat = jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
        obj_pos = jnp.array([sx, sy, cfg.cube_half_height], dtype=jnp.float32)
        goal_pos = jnp.array(cfg.goal_pos, dtype=jnp.float32)
        return obj_pos, identity_quat, goal_pos, identity_quat


@dataclass(frozen=True)
class InsertBlockLooseSlotConfig:
    """Task #26 geometry and randomization parameters."""

    episode_length: int = 500
    spawn_x_range: Tuple[float, float] = (0.43, 0.49)
    spawn_y_range: Tuple[float, float] = (-0.15, -0.09)
    spawn_yaw_limit: float = 0.25
    block_half_height: float = 0.04
    goal_pos: Tuple[float, float, float] = (0.50, 0.10, 0.04)
    action_scale: float = 0.04
    impl: str = "auto"
    naconmax: int = 24 * 1024
    naccdmax: int = 24 * 1024
    njmax: int = 128


class InsertBlockLooseSlot(_SingleFreeObjectPrecisionEnv):
    """Task #26 (★★★, M=1): Insert a rectangular block vertically into a loose slot."""

    task_name = "InsertBlockLooseSlot"
    est_difficulty = 3

    def __init__(
        self,
        task_config: Optional[InsertBlockLooseSlotConfig] = None,
        impl: str = "auto",
        naconmax: Optional[int] = None,
        naccdmax: Optional[int] = None,
    ):
        super().__init__(
            xml_string=_INSERT_BLOCK_LOOSE_SLOT_XML,
            xml_path="<custom:insert_block_loose_slot>",
            preferred_body_names=("block",),
            cfg=task_config or InsertBlockLooseSlotConfig(),
            impl=impl,
            naconmax=naconmax,
            naccdmax=naccdmax,
        )

    def _sample_object_and_goal(
        self, rng: jax.Array
    ) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        cfg = self.task_config
        rng_sx, rng_sy, rng_yaw = jax.random.split(rng, 3)

        sx = jax.random.uniform(
            rng_sx, (), minval=cfg.spawn_x_range[0], maxval=cfg.spawn_x_range[1]
        )
        sy = jax.random.uniform(
            rng_sy, (), minval=cfg.spawn_y_range[0], maxval=cfg.spawn_y_range[1]
        )
        syaw = jax.random.uniform(
            rng_yaw, (), minval=-cfg.spawn_yaw_limit, maxval=cfg.spawn_yaw_limit
        )

        obj_pos = jnp.array([sx, sy, cfg.block_half_height], dtype=jnp.float32)
        obj_quat = yaw_to_quat(syaw)
        goal_pos = jnp.array(cfg.goal_pos, dtype=jnp.float32)
        goal_quat = jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
        return obj_pos, obj_quat, goal_pos, goal_quat


@dataclass(frozen=True)
class InsertBlockTightSlotConfig:
    """Task #27 geometry and randomization parameters."""

    episode_length: int = 500
    spawn_x_range: Tuple[float, float] = (0.43, 0.49)
    spawn_y_range: Tuple[float, float] = (-0.15, -0.09)
    spawn_yaw_limit: float = 0.25
    block_half_height: float = 0.04
    goal_pos: Tuple[float, float, float] = (0.50, 0.10, 0.04)
    action_scale: float = 0.04
    impl: str = "auto"
    naconmax: int = 24 * 1024
    naccdmax: int = 24 * 1024
    njmax: int = 128


class InsertBlockTightSlot(_SingleFreeObjectPrecisionEnv):
    """Task #27 (★★★★, M=1): Insert a rectangular block vertically into a tight slot."""

    task_name = "InsertBlockTightSlot"
    est_difficulty = 4

    def __init__(
        self,
        task_config: Optional[InsertBlockTightSlotConfig] = None,
        impl: str = "auto",
        naconmax: Optional[int] = None,
        naccdmax: Optional[int] = None,
    ):
        super().__init__(
            xml_string=_INSERT_BLOCK_TIGHT_SLOT_XML,
            xml_path="<custom:insert_block_tight_slot>",
            preferred_body_names=("block",),
            cfg=task_config or InsertBlockTightSlotConfig(),
            impl=impl,
            naconmax=naconmax,
            naccdmax=naccdmax,
        )

    def _sample_object_and_goal(
        self, rng: jax.Array
    ) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        cfg = self.task_config
        rng_sx, rng_sy, rng_yaw = jax.random.split(rng, 3)

        sx = jax.random.uniform(
            rng_sx, (), minval=cfg.spawn_x_range[0], maxval=cfg.spawn_x_range[1]
        )
        sy = jax.random.uniform(
            rng_sy, (), minval=cfg.spawn_y_range[0], maxval=cfg.spawn_y_range[1]
        )
        syaw = jax.random.uniform(
            rng_yaw, (), minval=-cfg.spawn_yaw_limit, maxval=cfg.spawn_yaw_limit
        )

        obj_pos = jnp.array([sx, sy, cfg.block_half_height], dtype=jnp.float32)
        obj_quat = yaw_to_quat(syaw)
        goal_pos = jnp.array(cfg.goal_pos, dtype=jnp.float32)
        goal_quat = jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
        return obj_pos, obj_quat, goal_pos, goal_quat


@dataclass(frozen=True)
class BalanceBarOnFulcrumConfig:
    """Task #28 geometry and randomization parameters."""

    episode_length: int = 500
    spawn_x_range: Tuple[float, float] = (0.43, 0.49)
    spawn_y_range: Tuple[float, float] = (-0.16, -0.12)
    spawn_yaw_limit: float = 0.20
    bar_half_height: float = 0.014
    goal_pos: Tuple[float, float, float] = (0.50, 0.10, 0.064)
    action_scale: float = 0.04
    impl: str = "auto"
    naconmax: int = 24 * 1024
    naccdmax: int = 24 * 1024
    njmax: int = 128


class BalanceBarOnFulcrum(_SingleFreeObjectPrecisionEnv):
    """Task #28 (★★★★★, M=1): Balance a long rectangular bar across a narrow ridge."""

    task_name = "BalanceBarOnFulcrum"
    est_difficulty = 5

    def __init__(
        self,
        task_config: Optional[BalanceBarOnFulcrumConfig] = None,
        impl: str = "auto",
        naconmax: Optional[int] = None,
        naccdmax: Optional[int] = None,
    ):
        super().__init__(
            xml_string=_BALANCE_BAR_ON_FULCRUM_XML,
            xml_path="<custom:balance_bar_on_fulcrum>",
            preferred_body_names=("bar",),
            cfg=task_config or BalanceBarOnFulcrumConfig(),
            impl=impl,
            naconmax=naconmax,
            naccdmax=naccdmax,
        )

    def _sample_object_and_goal(
        self, rng: jax.Array
    ) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        cfg = self.task_config
        rng_sx, rng_sy, rng_yaw = jax.random.split(rng, 3)

        sx = jax.random.uniform(
            rng_sx, (), minval=cfg.spawn_x_range[0], maxval=cfg.spawn_x_range[1]
        )
        sy = jax.random.uniform(
            rng_sy, (), minval=cfg.spawn_y_range[0], maxval=cfg.spawn_y_range[1]
        )
        syaw = jax.random.uniform(
            rng_yaw, (), minval=-cfg.spawn_yaw_limit, maxval=cfg.spawn_yaw_limit
        )

        obj_pos = jnp.array([sx, sy, cfg.bar_half_height], dtype=jnp.float32)
        obj_quat = yaw_to_quat(syaw)
        goal_pos = jnp.array(cfg.goal_pos, dtype=jnp.float32)
        goal_quat = jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
        return obj_pos, obj_quat, goal_pos, goal_quat


@dataclass(frozen=True)
class ThreadRingOnPegConfig:
    """Task #29 geometry and randomization parameters."""

    episode_length: int = 500
    spawn_x_range: Tuple[float, float] = (0.43, 0.49)
    spawn_y_range: Tuple[float, float] = (-0.15, -0.11)
    spawn_yaw_limit: float = 0.25
    ring_half_height: float = 0.012
    goal_pos: Tuple[float, float, float] = (0.50, 0.11, 0.012)
    action_scale: float = 0.04
    impl: str = "auto"
    naconmax: int = 24 * 1024
    naccdmax: int = 24 * 1024
    njmax: int = 128


class ThreadRingOnPeg(_SingleFreeObjectPrecisionEnv):
    """Task #29 (★★★★★, M=1): Thread a hollow square ring down onto a vertical peg."""

    task_name = "ThreadRingOnPeg"
    est_difficulty = 5

    def __init__(
        self,
        task_config: Optional[ThreadRingOnPegConfig] = None,
        impl: str = "auto",
        naconmax: Optional[int] = None,
        naccdmax: Optional[int] = None,
    ):
        super().__init__(
            xml_string=_THREAD_RING_ON_PEG_XML,
            xml_path="<custom:thread_ring_on_peg>",
            preferred_body_names=("ring",),
            cfg=task_config or ThreadRingOnPegConfig(),
            impl=impl,
            naconmax=naconmax,
            naccdmax=naccdmax,
        )

    def _sample_object_and_goal(
        self, rng: jax.Array
    ) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        cfg = self.task_config
        rng_sx, rng_sy, rng_yaw = jax.random.split(rng, 3)

        sx = jax.random.uniform(
            rng_sx, (), minval=cfg.spawn_x_range[0], maxval=cfg.spawn_x_range[1]
        )
        sy = jax.random.uniform(
            rng_sy, (), minval=cfg.spawn_y_range[0], maxval=cfg.spawn_y_range[1]
        )
        syaw = jax.random.uniform(
            rng_yaw, (), minval=-cfg.spawn_yaw_limit, maxval=cfg.spawn_yaw_limit
        )

        obj_pos = jnp.array([sx, sy, cfg.ring_half_height], dtype=jnp.float32)
        obj_quat = yaw_to_quat(syaw)
        goal_pos = jnp.array(cfg.goal_pos, dtype=jnp.float32)
        goal_quat = jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
        return obj_pos, obj_quat, goal_pos, goal_quat


@dataclass(frozen=True)
class InsertPegHorizontalConfig:
    """Task #30 geometry and randomization parameters."""

    episode_length: int = 500
    spawn_x_range: Tuple[float, float] = (0.43, 0.48)
    spawn_y_range: Tuple[float, float] = (-0.15, -0.11)
    spawn_yaw_jitter: float = 0.20
    peg_half_height: float = 0.012
    goal_pos: Tuple[float, float, float] = (0.50, 0.07, 0.072)  # through collar, on collar floor
    goal_yaw: float = float(math.pi / 2.0)  # Aligns local +x peg axis with world +y collar opening
    action_scale: float = 0.04
    impl: str = "auto"
    naconmax: int = 24 * 1024
    naccdmax: int = 24 * 1024
    njmax: int = 128


class InsertPegHorizontal(_SingleFreeObjectPrecisionEnv):
    """Task #30 (★★★★★, M=1): Slide a horizontal peg sideways into a mounted collar."""

    task_name = "InsertPegHorizontal"
    est_difficulty = 5

    def __init__(
        self,
        task_config: Optional[InsertPegHorizontalConfig] = None,
        impl: str = "auto",
        naconmax: Optional[int] = None,
        naccdmax: Optional[int] = None,
    ):
        super().__init__(
            xml_string=_INSERT_PEG_HORIZONTAL_XML,
            xml_path="<custom:insert_peg_horizontal>",
            preferred_body_names=("peg",),
            cfg=task_config or InsertPegHorizontalConfig(),
            impl=impl,
            naconmax=naconmax,
            naccdmax=naccdmax,
        )

    def _sample_object_and_goal(
        self, rng: jax.Array
    ) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        cfg = self.task_config
        rng_sx, rng_sy, rng_yaw = jax.random.split(rng, 3)

        sx = jax.random.uniform(
            rng_sx, (), minval=cfg.spawn_x_range[0], maxval=cfg.spawn_x_range[1]
        )
        sy = jax.random.uniform(
            rng_sy, (), minval=cfg.spawn_y_range[0], maxval=cfg.spawn_y_range[1]
        )
        syaw = cfg.goal_yaw + jax.random.uniform(
            rng_yaw, (), minval=-cfg.spawn_yaw_jitter, maxval=cfg.spawn_yaw_jitter
        )

        obj_pos = jnp.array([sx, sy, cfg.peg_half_height], dtype=jnp.float32)
        obj_quat = yaw_to_quat(syaw)
        goal_pos = jnp.array(cfg.goal_pos, dtype=jnp.float32)
        goal_quat = yaw_to_quat(cfg.goal_yaw)
        return obj_pos, obj_quat, goal_pos, goal_quat


# ---------------------------------------------------------------------------
# Family Registry & Metadata Exports
# ---------------------------------------------------------------------------

FAMILY_TASKS: Dict[str, type] = {
    "DropCubeInBin": DropCubeInBin,
    "ExtractCubeFromTightBin": ExtractCubeFromTightBin,
    "PlaceCubeOnPedestal": PlaceCubeOnPedestal,
    "InsertBlockLooseSlot": InsertBlockLooseSlot,
    "InsertBlockTightSlot": InsertBlockTightSlot,
    "BalanceBarOnFulcrum": BalanceBarOnFulcrum,
    "ThreadRingOnPeg": ThreadRingOnPeg,
    "InsertPegHorizontal": InsertPegHorizontal,
}

FAMILY_METADATA: Dict[str, Dict[str, Any]] = {
    "DropCubeInBin": {
        "task_id": 23,
        "task_name": "DropCubeInBin",
        "skill_family": "precision_insertion",
        "num_entities": 1,
        "est_difficulty": 2,
        "stars": "★★",
        "description": "Pick up a cube and set it inside a wide open-top bin.",
    },
    "ExtractCubeFromTightBin": {
        "task_id": 24,
        "task_name": "ExtractCubeFromTightBin",
        "skill_family": "precision_insertion",
        "num_entities": 1,
        "est_difficulty": 3,
        "stars": "★★★",
        "description": "Reach into a narrow, deep open-top box without jamming and place the cube on a table pad.",
    },
    "PlaceCubeOnPedestal": {
        "task_id": 25,
        "task_name": "PlaceCubeOnPedestal",
        "skill_family": "precision_insertion",
        "num_entities": 1,
        "est_difficulty": 3,
        "stars": "★★★",
        "description": "Set a cube stably on top of a narrow elevated pillar without knocking it off upon release.",
    },
    "InsertBlockLooseSlot": {
        "task_id": 26,
        "task_name": "InsertBlockLooseSlot",
        "skill_family": "precision_insertion",
        "num_entities": 1,
        "est_difficulty": 3,
        "stars": "★★★",
        "description": "Insert a rectangular block vertically into a forgiving-clearance rectangular slot (4 static walls).",
    },
    "InsertBlockTightSlot": {
        "task_id": 27,
        "task_name": "InsertBlockTightSlot",
        "skill_family": "precision_insertion",
        "num_entities": 1,
        "est_difficulty": 4,
        "stars": "★★★★",
        "description": "High-precision vertical insertion of a block into a tight-clearance slot.",
    },
    "BalanceBarOnFulcrum": {
        "task_id": 28,
        "task_name": "BalanceBarOnFulcrum",
        "skill_family": "precision_insertion",
        "num_entities": 1,
        "est_difficulty": 5,
        "stars": "★★★★★",
        "description": "Place a long rectangular bar horizontally centered across a narrow ridge so it balances stably.",
    },
    "ThreadRingOnPeg": {
        "task_id": 29,
        "task_name": "ThreadRingOnPeg",
        "skill_family": "precision_insertion",
        "num_entities": 1,
        "est_difficulty": 5,
        "stars": "★★★★★",
        "description": "Grasp a hollow square ring (4 welded boxes) and thread it down onto a vertical cylindrical peg.",
    },
    "InsertPegHorizontal": {
        "task_id": 30,
        "task_name": "InsertPegHorizontal",
        "skill_family": "precision_insertion",
        "num_entities": 1,
        "est_difficulty": 5,
        "stars": "★★★★★",
        "description": "Grasp a horizontal peg and slide it sideways into a horizontal square collar mounted on a stand.",
    },
}

__all__ = [
    "BalanceBarOnFulcrum",
    "BalanceBarOnFulcrumConfig",
    "DropCubeInBin",
    "DropCubeInBinConfig",
    "ExtractCubeFromTightBin",
    "ExtractCubeFromTightBinConfig",
    "FAMILY_METADATA",
    "FAMILY_TASKS",
    "InsertBlockLooseSlot",
    "InsertBlockLooseSlotConfig",
    "InsertBlockTightSlot",
    "InsertBlockTightSlotConfig",
    "InsertPegHorizontal",
    "InsertPegHorizontalConfig",
    "PlaceCubeOnPedestal",
    "PlaceCubeOnPedestalConfig",
    "ThreadRingOnPeg",
    "ThreadRingOnPegConfig",
]
