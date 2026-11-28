# 50-Task Franka Emika Panda Manipulation Bank (Method A)

This task bank is designed to study whether **pretraining task difficulty improves models' generalizable skills** using a **Franka Emika Panda** arm in **MuJoCo MJX / `mujoco_playground`**.

## Controlled Reward Function (Method A: Multi-Entity Keypoint Average)

To keep **reward function design strictly controlled** (not a confounding variable across tasks), every task in this bank uses the **exact same frozen reward function** with fixed constants $(\alpha, \beta, \gamma, k_1, k_2)$ and zero per-task reward weights or stage hints.

Each task defines $M \in \{1, 2, 3\}$ active movable target entities (free rigid objects and/or articulated moving links). Each entity $i$ exposes:
- a grasp/contact site $p_i \in \mathbb{R}^3$,
- $K$ body-attached keypoints $X_i \in \mathbb{R}^{K \times 3}$, and
- target keypoints $G_i \in \mathbb{R}^{K \times 3}$.

Let $d_{\text{kp}}(X_i, G_i) = \frac{1}{K}\sum_{k=1}^{K} \|X_{i,k} - G_{i,k}\|_2$ be the mean keypoint distance in meters, and let $\mathcal{U} = \{i \mid d_{\text{kp}}(X_i, G_i) \ge \epsilon\}$ be the set of currently unsolved entities (falling back to all entities once all are solved).

$$r_t = \alpha \Big(1 - \tanh\big(k_1 \cdot \min_{i \in \mathcal{U}} \|p_{\text{ee}} - p_i\|_2\big)\Big) + \frac{\beta}{M} \sum_{i=1}^{M} \Big(1 - \tanh\big(k_2 \cdot d_{\text{kp}}(X_i, G_i)\big)\Big) - \gamma \|a_t\|_2^2$$

### Uniform Success Criterion
Every task uses the exact same binary evaluation criterion:

$$\text{success}_t = \mathbb{I}\Big[\max_{i \in \{1,\dots,M\}} d_{\text{kp}}(X_i, G_i) < \epsilon\Big]$$

### Design Rules for Method A Compatibility
1. **No $M = 0$ special cases:** Every task has $M \in \{1, 2, 3\}$ physical manipulated entities.
2. **Simultaneously valid final poses:** Every entity's goal pose $G_i$ is distinct from its start pose and physically achievable at the end of the episode (so solving a prerequisite entity monotonically increases the mean keypoint reward).
3. **MJX-native primitive geometry:** All custom scenes use primitive MuJoCo geoms (`box`, `cylinder`, `capsule`, `sphere`) and standard joints (`free`, `slide`, `hinge`) for fast GPU parallelization on Google Colab Pro.
4. **Empirical difficulty measurement:** Star ratings (`★`–`★★★★★`) below are initial estimates to be replaced by empirical difficulty scores (e.g., single-task PPO steps to 80% success / learning-curve AUC).

---

## Task Bank (50 Tasks Across 7 Skill Families)

### 1. Non-Prehensile Pushing, Sliding & Rolling (8 tasks)
| # | Task Name | $M$ | Est. Diff | Description |
|---|-----------|-----|-----------|-------------|
| 1 | `PushCubeShort` | 1 | `★` | Push a cube 10 cm straight ahead on a flat table to a target pose. |
| 2 | `PushCubeWide` | 1 | `★★` | Push a cube from a random workspace spawn to a random 2D position + yaw. |
| 3 | `PushFlatDisc` | 1 | `★★` | Slide a thin, low-profile puck (hard to pinch) across the table to a target pose. |
| 4 | `PushLongBarPose` | 1 | `★★★` | Push a long rectangular bar to a target 2D position + yaw (requires off-center pivot pushing). |
| 5 | `PushCubeAroundWall` | 1 | `★★★` | Push a cube around a fixed dividing wall to reach a goal on the opposite side. |
| 6 | `PushCubeThroughMaze` | 1 | `★★★★` | Navigate a cube through a 2-turn corridor formed by staggered static walls. |
| 7 | `RollCylinderToZone` | 1 | `★★★` | Gently roll a lying cylinder so it settles at a target pose without overshooting. |
| 8 | `RollSphereIntoPocket` | 1 | `★★★★` | Nudge a sphere into a shallow recessed pocket (4 low curb rails) so it stays settled inside. |

### 2. Toppling, Flipping & Surface Reorientation (5 tasks)
| # | Task Name | $M$ | Est. Diff | Description |
|---|-----------|-----|-----------|-------------|
| 9 | `KnockDownBlock` | 1 | `★` | Tip a tall standing rectangular block down onto a target flat pose on the table. |
| 10 | `TipBlockUpright` | 1 | `★★` | Stand a lying rectangular block vertically onto its narrow end at the target pose. |
| 11 | `RotateHeavyBlockInPlace` | 1 | `★★★` | Pivot a heavy (non-liftable) block 90°–180° in place using side pushes. |
| 12 | `FlipSlab180` | 1 | `★★★★` | Flip a wide, flat rectangular slab completely upside down (180° roll/pitch) onto the target pose. |
| 13 | `ReorientLBlockOnTable` | 1 | `★★★★` | Tip and rotate an asymmetric L-shaped block (2 welded boxes) onto a specified target face and yaw. |

### 3. Prehensile Pick, Lift & 3D / 6-DoF Placement (9 tasks)
| # | Task Name | $M$ | Est. Diff | Description |
|---|-----------|-----|-----------|-------------|
| 14 | `LiftCubeStraight` | 1 | `★` | Grasp a cube in a narrow central zone and lift it straight upward to a hover target. |
| 15 | `PickPlaceCube` | 1 | `★★` | Grasp a cube from a wide spawn and move it to a 3D target position. |
| 16 | `PickPlaceCube6DoF` | 1 | `★★★★` | Grasp a cube and match full 3D position + arbitrary 3D orientation. |
| 17 | `PickPlaceCylinder` | 1 | `★★★` | Grasp an upright or lying smooth cylinder and place it at a 3D target pose. |
| 18 | `PickPlaceThinStick` | 1 | `★★★` | Pinch a thin rod lying flush on the table (tight vertical clearance) and place it at a target pose. |
| 19 | `PickPlaceSlipperyCube` | 1 | `★★★` | Pick and place a low-friction, heavier cube (requires centered grasp and smooth acceleration). |
| 20 | `PickPlaceLBlock` | 1 | `★★★★` | Grasp an off-center-of-mass L-block and place it in a target 6-DoF pose. |
| 21 | `PickOverBarrier` | 1 | `★★★` | Lift a cube cleanly over a central tabletop wall and place it on the far side. |
| 22 | `PickUnderOverhang` | 1 | `★★★★` | Reach horizontally under a fixed tabletop shelf/overhang to extract a cube and place it on top of the shelf. |

### 4. Precision Placement, Balancing & Contact-Rich Insertion (8 tasks)
| # | Task Name | $M$ | Est. Diff | Description |
|---|-----------|-----|-----------|-------------|
| 23 | `DropCubeInBin` | 1 | `★★` | Pick up a cube and set it inside a wide open-top bin. |
| 24 | `ExtractCubeFromTightBin` | 1 | `★★★` | Reach into a narrow, deep open-top box without jamming and place the cube on a table pad. |
| 25 | `PlaceCubeOnPedestal` | 1 | `★★★` | Set a cube stably on top of a narrow elevated pillar without knocking it off upon release. |
| 26 | `InsertBlockLooseSlot` | 1 | `★★★` | Insert a rectangular block vertically into a forgiving-clearance rectangular slot (4 static walls). |
| 27 | `InsertBlockTightSlot` | 1 | `★★★★` | High-precision vertical insertion of a block into a tight-clearance slot. |
| 28 | `BalanceBarOnFulcrum` | 1 | `★★★★★` | Place a long rectangular bar horizontally centered across a narrow cylindrical ridge so it balances stably. |
| 29 | `ThreadRingOnPeg` | 1 | `★★★★★` | Grasp a hollow square ring (4 welded boxes) and thread it down onto a vertical cylindrical peg. |
| 30 | `InsertPegHorizontal` | 1 | `★★★★★` | Grasp a horizontal peg and slide it sideways into a horizontal square collar mounted on a stand. |

### 5. Articulated Mechanisms — Buttons, Sliders, Levers, Hinges & Dials (8 tasks)
| # | Task Name | $M$ | Est. Diff | Description |
|---|-----------|-----|-----------|-------------|
| 31 | `PressButton` | 1 | `★` | Push a prismatic button straight down to its depressed target pose (with friction/detent so it stays pressed). |
| 32 | `CloseDrawer` | 1 | `★` | Push an already-open prismatic drawer cleanly shut. |
| 33 | `SlideSwitchLinear` | 1 | `★★` | Move a small sliding knob along a linear track to a target position. |
| 34 | `ToggleLever` | 1 | `★★` | Swing a hinged lever arm from -45° to +45°. |
| 35 | `OpenDrawer` | 1 | `★★★` | Grasp/hook a drawer handle and pull a prismatic drawer fully open. |
| 36 | `LiftHingedLid` | 1 | `★★★` | Hook the front lip of a horizontally hinged box lid and flip it open past 90°. |
| 37 | `OpenHingedDoor` | 1 | `★★★★` | Grasp a handle and swing a vertically hinged cabinet door open along its curved arc. |
| 38 | `TurnRotaryDial` | 1 | `★★★★` | Grasp a cylindrical knob on a hinge joint and rotate it 90°–150° to the target angle. |

### 6. Multi-Object Relational & Compositional Manipulation (6 tasks)
| # | Task Name | $M$ | Est. Diff | Description |
|---|-----------|-----|-----------|-------------|
| 39 | `SortTwoCubes` | 2 | `★★★` | Move Cube A to Pad A and Cube B to Pad B. |
| 40 | `SwapTwoCubes` | 2 | `★★★★` | Cube A starts on Pad B and Cube B starts on Pad A; swap their positions cleanly. |
| 41 | `SweepThreePucks` | 3 | `★★★★` | Move 3 scattered pucks into 3 target positions clustered inside a goal zone. |
| 42 | `StackTwoCubes` | 2 | `★★★★` | Place Cube A on the base target and stack Cube B stably on top of Cube A. |
| 43 | `StackThreeCubes` | 3 | `★★★★★` | Build a 3-cube vertical tower (A base, B middle, C top). |
| 44 | `BuildArchBridge` | 3 | `★★★★★` | Place two pillar blocks at left/right base spots and lay a long bridge beam horizontally across both pillars. |

### 7. Multi-Stage Mechanical & Interdependent Tasks (6 tasks)
*(All use pure MuJoCo contact physics with light joint friction/detents so Entity 1 remains in its solved pose while the robot moves Entity 2.)*

| # | Task Name | $M$ | Est. Diff | Description |
|---|-----------|-----|-----------|-------------|
| 45 | `ClearBlockerAndPushCube` | 2 | `★★★` | Move a blocking bar out of a lane onto a side zone (`Entity 1`), then push the cube through to the far target (`Entity 2`). |
| 46 | `RemoveLidAndExtractCube` | 2 | `★★★★` | Lift a flat lid off a box onto Pad A (`Entity 1`), then extract the cube inside onto Pad B (`Entity 2`). |
| 47 | `OpenDrawerAndPlaceCube` | 2 | `★★★★` | Pull a closed drawer open (`Entity 1`), then pick a tabletop cube and place it inside the open drawer (`Entity 2`). |
| 48 | `OpenDrawerAndRetrieveCube` | 2 | `★★★★` | Pull a closed drawer open (`Entity 1`), then extract the cube inside and place it on a tabletop pad (`Entity 2`). |
| 49 | `LiftGateAndPushCube` | 2 | `★★★★` | Swing a hinged barrier gate up past 90° (`Entity 1`, stays propped via friction/stop), then push a cube past it to the far goal (`Entity 2`). |
| 50 | `SlideLatchAndOpenDoor` | 2 | `★★★★★` | Slide a physical locking bolt sideways out of a door tab (`Entity 1`), unblocking the hinged cabinet door so it can be swung open (`Entity 2`). |
