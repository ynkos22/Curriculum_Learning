# Phase 1 Difficulty Calibration Report

- **Calibrated Tasks:** 50 (16 solvable at $S_{\text{final}} \ge 60\%$)
- **Budget Steps:** `N/A` | **Episode Length:** `500`
- **Hardware / Backend:** `N/A` (`impl=auto`, `git=N/A`)

## Empirical Task Rankings

| Rank | Task | Skill Family | $M$ | Seeds | $D_{\text{AUC}}$ (mean ± std) | $T_{50}$ | $T_{80}$ | $S_{\text{final}}$ | Final Err (cm) | Solvable |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| 1 | `PressButton` | articulated_mechanisms | 1 | 3 | 0.096 ± 0.037 | 3.19M | 3.19M | 99.8% | 0.51 | Yes |
| 2 | `ToggleLever` | articulated_mechanisms | 1 | 3 | 0.114 ± 0.031 | 3.19M | 4.26M | 99.7% | 1.52 | Yes |
| 3 | `OpenDrawer` | articulated_mechanisms | 1 | 3 | 0.164 ± 0.031 | 7.45M | 9.58M | 99.0% | 0.75 | Yes |
| 4 | `CloseDrawer` | articulated_mechanisms | 1 | 3 | 0.188 ± 0.123 | 4.26M | 11.71M | 98.6% | 0.64 | Yes |
| 5 | `OpenHingedDoor` | articulated_mechanisms | 1 | 3 | 0.223 ± 0.028 | 7.45M | 9.58M | 97.9% | 0.98 | Yes |
| 6 | `SlideSwitchLinear` | articulated_mechanisms | 1 | 3 | 0.232 ± 0.129 | 4.26M | 10.65M | 97.4% | 0.68 | Yes |
| 7 | `LiftHingedLid` | articulated_mechanisms | 1 | 3 | 0.279 ± 0.083 | 9.58M | 13.84M | 97.9% | 0.61 | Yes |
| 8 | `SlideLatchAndOpenDoor` | multi_stage_interdependent | 2 | 3 | 0.377 ± 0.127 | 17.04M | 20.23M | 97.9% | 1.46 | Yes |
| 9 | `RollSphereIntoPocket` | non_prehensile_push | 1 | 3 | 0.417 ± 0.059 | 14.91M | 19.17M | 88.5% | 1.64 | Yes |
| 10 | `TurnRotaryDial` | articulated_mechanisms | 1 | 3 | 0.446 ± 0.113 | 10.65M | 19.17M | 77.4% | 2.84 | Yes |
| 11 | `KnockDownBlock` | toppling_reorientation | 1 | 3 | 0.527 ± 0.342 | 7.99M | 13.84M | 63.5% | 4.71 | Yes |
| 12 | `PushFlatDisc` | non_prehensile_push | 1 | 3 | 0.557 ± 0.112 | 21.30M | 31.95M | 83.3% | 2.28 | Yes |
| 13 | `RollCylinderToZone` | non_prehensile_push | 1 | 3 | 0.644 ± 0.171 | 29.82M | 20.23M | 67.0% | 2.70 | Yes |
| 14 | `PickPlaceCube` | prehensile_pick_place | 1 | 3 | 0.761 ± 0.023 | 29.82M | 40.47M | 72.4% | 2.29 | Yes |
| 15 | `FlipSlab180` | toppling_reorientation | 1 | 3 | 0.777 ± 0.315 | 10.65M | 14.91M | 26.2% | 3.68 | No |
| 16 | `RotateHeavyBlockInPlace` | toppling_reorientation | 1 | 3 | 0.779 ± 0.059 | 31.95M | -- | 30.2% | 4.21 | No |
| 17 | `PickPlaceLBlock` | prehensile_pick_place | 1 | 3 | 0.792 ± 0.076 | 35.14M | -- | 55.2% | 3.58 | No |
| 18 | `PickPlaceThinStick` | prehensile_pick_place | 1 | 3 | 0.833 ± 0.103 | 30.88M | -- | 62.3% | 3.32 | Yes |
| 19 | `PushLongBarPose` | non_prehensile_push | 1 | 3 | 0.848 ± 0.042 | 35.14M | 40.47M | 50.3% | 3.94 | No |
| 20 | `PickPlaceCube6DoF` | prehensile_pick_place | 1 | 3 | 0.859 ± 0.136 | 29.82M | -- | 35.1% | 10.50 | No |
| 21 | `PickPlaceCylinder` | prehensile_pick_place | 1 | 3 | 0.867 ± 0.043 | 31.95M | 38.34M | 84.0% | 10.83 | Yes |
| 22 | `ThreadRingOnPeg` | precision_insertion | 1 | 3 | 0.869 ± 0.097 | 34.08M | -- | 41.7% | 4.25 | No |
| 23 | `PickPlaceSlipperyCube` | prehensile_pick_place | 1 | 3 | 0.894 ± 0.072 | 35.68M | -- | 42.2% | 5.41 | No |
| 24 | `LiftGateAndPushCube` | multi_stage_interdependent | 2 | 3 | 0.915 ± 0.090 | 36.21M | -- | 21.7% | 9.86 | No |
| 25 | `PushCubeWide` | non_prehensile_push | 1 | 3 | 0.922 ± 0.057 | 38.34M | -- | 38.5% | 3.74 | No |
| 26 | `PushCubeShort` | non_prehensile_push | 1 | 3 | 0.983 ± 0.023 | 38.34M | -- | 31.4% | 5.21 | No |
| 27 | `InsertBlockLooseSlot` | precision_insertion | 1 | 3 | 0.992 ± 0.006 | -- | -- | 0.5% | 15.46 | No |
| 28 | `BalanceBarOnFulcrum` | precision_insertion | 1 | 3 | 0.997 ± 0.003 | -- | -- | 1.0% | 5.05 | No |
| 29 | `ReorientLBlockOnTable` | toppling_reorientation | 1 | 3 | 0.997 ± 0.002 | -- | -- | 3.6% | 4.41 | No |
| 30 | `PushCubeAroundWall` | non_prehensile_push | 1 | 3 | 0.998 ± 0.002 | -- | -- | 0.9% | 12.83 | No |
| 31 | `PushCubeThroughMaze` | non_prehensile_push | 1 | 3 | 0.999 ± 0.001 | -- | -- | 0.5% | 10.80 | No |
| 32 | `ClearBlockerAndPushCube` | multi_stage_interdependent | 2 | 3 | 0.999 ± 0.001 | -- | -- | 0.7% | 17.56 | No |
| 33 | `SortTwoCubes` | multi_object_compositional | 2 | 3 | 1.000 ± 0.000 | -- | -- | 0.3% | 12.73 | No |
| 34 | `RemoveLidAndExtractCube` | multi_stage_interdependent | 2 | 3 | 1.000 ± 0.000 | -- | -- | 0.0% | 17.15 | No |
| 35 | `BuildArchBridge` | multi_object_compositional | 3 | 3 | 1.000 ± 0.000 | -- | -- | 0.0% | 12.22 | No |
| 36 | `DropCubeInBin` | precision_insertion | 1 | 3 | 1.000 ± 0.000 | -- | -- | 0.0% | 12.46 | No |
| 37 | `ExtractCubeFromTightBin` | precision_insertion | 1 | 3 | 1.000 ± 0.000 | -- | -- | 0.0% | 19.87 | No |
| 38 | `InsertBlockTightSlot` | precision_insertion | 1 | 3 | 1.000 ± 0.000 | -- | -- | 0.0% | 13.47 | No |
| 39 | `InsertPegHorizontal` | precision_insertion | 1 | 3 | 1.000 ± 0.000 | -- | -- | 0.0% | 7.58 | No |
| 40 | `LiftCubeStraight` | prehensile_pick_place | 1 | 3 | 1.000 ± 0.000 | -- | -- | 0.2% | 18.01 | No |
| 41 | `OpenDrawerAndPlaceCube` | multi_stage_interdependent | 2 | 3 | 1.000 ± 0.000 | -- | -- | 0.0% | 19.77 | No |
| 42 | `OpenDrawerAndRetrieveCube` | multi_stage_interdependent | 2 | 3 | 1.000 ± 0.000 | -- | -- | 0.0% | 18.88 | No |
| 43 | `PickOverBarrier` | prehensile_pick_place | 1 | 3 | 1.000 ± 0.000 | -- | -- | 0.0% | 18.46 | No |
| 44 | `PickUnderOverhang` | prehensile_pick_place | 1 | 3 | 1.000 ± 0.000 | -- | -- | 0.0% | 15.38 | No |
| 45 | `PlaceCubeOnPedestal` | precision_insertion | 1 | 3 | 1.000 ± 0.000 | -- | -- | 0.0% | 13.94 | No |
| 46 | `StackThreeCubes` | multi_object_compositional | 3 | 3 | 1.000 ± 0.000 | -- | -- | 0.0% | 19.35 | No |
| 47 | `StackTwoCubes` | multi_object_compositional | 2 | 3 | 1.000 ± 0.000 | -- | -- | 0.0% | 11.94 | No |
| 48 | `SwapTwoCubes` | multi_object_compositional | 2 | 3 | 1.000 ± 0.000 | -- | -- | 0.0% | 16.97 | No |
| 49 | `SweepThreePucks` | multi_object_compositional | 3 | 3 | 1.000 ± 0.000 | -- | -- | 0.0% | 12.67 | No |
| 50 | `TipBlockUpright` | toppling_reorientation | 1 | 3 | 1.000 ± 0.000 | -- | -- | 0.0% | 6.48 | No |

## Generated Figures
- `fig1_difficulty_spectrum.png` / `.pdf` — Ranked task difficulty bars colored by skill family
- `fig2_learning_curves.png` / `.pdf` — Sustained success $S(t)$ and keypoint error curves
- `fig3_difficulty_vs_mastery.png` / `.pdf` — Difficulty $D_{\text{AUC}}$ vs. asymptotic mastery $S_{\text{final}}$
- `fig4_difficulty_by_family.png` / `.pdf` — Difficulty spread within each skill family
- `table_rankings.tex` — Publication-ready LaTeX `booktabs` table
