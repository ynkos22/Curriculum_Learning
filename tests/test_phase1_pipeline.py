"""Integration and unit tests for Phase 1 calibration logging, sweep, and pilot tasks."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest

from curriculum_learning.logging_utils import (
    HISTORY_COLUMNS,
    ExperimentLogger,
    compute_calibration_summary,
    is_run_complete,
    rebuild_phase1_tables,
)
from curriculum_learning.tasks import TASK_METADATA, TASK_REGISTRY


class TestPhase1Pipeline(unittest.TestCase):
    def test_all_four_pilot_tasks_registered(self):
        expected = {"PushCubeShort", "PickPlaceCube6DoF", "OpenDrawer", "SortTwoCubes", "StackTwoCubes"}
        self.assertTrue(expected.issubset(set(TASK_REGISTRY.keys())))
        for name in expected:
            self.assertIn(name, TASK_METADATA)
            meta = TASK_METADATA[name]
            self.assertIn("skill_family", meta)
            self.assertIn("num_entities", meta)
        self.assertEqual(TASK_METADATA["SortTwoCubes"]["num_entities"], 2)
        self.assertEqual(TASK_METADATA["StackTwoCubes"]["num_entities"], 2)

    def test_calibration_summary_and_early_stop_imputation(self):
        # Early-stopped at 4M / 10M steps with sustained 100% success
        history = [
            {"step": 0, "episode_success_rate": 0.0, "any_step_success_rate": 0.0, "mean_final_kp_dist_m": 0.15, "eval_reward": 30.0},
            {"step": 1_000_000, "episode_success_rate": 0.55, "any_step_success_rate": 0.70, "mean_final_kp_dist_m": 0.04, "eval_reward": 80.0},
            {"step": 2_000_000, "episode_success_rate": 0.85, "any_step_success_rate": 0.90, "mean_final_kp_dist_m": 0.02, "eval_reward": 110.0},
            {"step": 3_000_000, "episode_success_rate": 0.96, "any_step_success_rate": 0.98, "mean_final_kp_dist_m": 0.015, "eval_reward": 125.0},
            {"step": 4_000_000, "episode_success_rate": 0.98, "any_step_success_rate": 1.00, "mean_final_kp_dist_m": 0.012, "eval_reward": 130.0},
        ]
        summary = compute_calibration_summary(history, budget_steps=10_000_000, status="early_stopped")
        self.assertEqual(summary["T_50"], 1_000_000.0)
        self.assertEqual(summary["T_80"], 2_000_000.0)
        self.assertGreater(summary["S_final"], 0.90)
        # Because plateau [4M, 10M] is imputed at 0.98, D_auc must be low (< 0.20)
        self.assertLess(summary["D_auc"], 0.20)

    def test_experiment_logger_and_table_rebuilding(self):
        with tempfile.TemporaryDirectory() as tmp:
            phase_dir = Path(tmp) / "phase1_calibration"
            for task_name, d_auc, s_final in [
                ("PushCubeShort", 0.12, 0.98),
                ("StackTwoCubes", 0.68, 0.72),
            ]:
                for seed in (0, 1):
                    run_dir = phase_dir / task_name / f"seed_{seed}"
                    logger = ExperimentLogger(run_dir)
                    logger.write_config({"task_name": task_name, "seed": seed})
                    logger.append_history({col: 0.0 for col in HISTORY_COLUMNS})
                    self.assertFalse(is_run_complete(run_dir))
                    logger.write_summary({
                        "task_name": task_name,
                        "skill_family": TASK_METADATA[task_name]["skill_family"],
                        "num_entities": TASK_METADATA[task_name]["num_entities"],
                        "seed": seed,
                        "status": "completed",
                        "budget_steps": 10_000_000,
                        "actual_steps_trained": 10_000_000,
                        "wall_time_sec": 120.0,
                        "D_auc": d_auc + seed * 0.02,
                        "T_50": 1_000_000.0,
                        "T_80": 2_000_000.0 if s_final >= 0.8 else None,
                        "S_final": s_final,
                        "S_max": s_final,
                        "final_any_step_success": s_final,
                        "final_kp_dist_m": 0.02,
                        "final_eval_reward": 100.0,
                    })
                    self.assertTrue(is_run_complete(run_dir))

            summary_csv, rankings_csv = rebuild_phase1_tables(phase_dir)
            self.assertTrue(summary_csv.is_file())
            self.assertTrue(rankings_csv.is_file())

            with open(rankings_csv, "r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)
            # Sorted ascending by D_auc_mean (PushCubeShort easier than StackTwoCubes)
            self.assertEqual(rows[0]["task_name"], "PushCubeShort")
            self.assertEqual(rows[1]["task_name"], "StackTwoCubes")

            # Verify presentation & paper asset generator exports all charts and tables
            from scripts.generate_report_assets import generate_report_assets
            from curriculum_learning.train_baseline import save_rollout_filmstrip
            import numpy as np

            report_dir = Path(tmp) / "report_out"
            generate_report_assets(phase_dir, report_dir)
            for fname in [
                "fig1_difficulty_spectrum.png",
                "fig1_difficulty_spectrum.pdf",
                "fig2_learning_curves.png",
                "fig3_difficulty_vs_mastery.png",
                "fig4_difficulty_by_family.png",
                "table_rankings.md",
                "table_rankings.tex",
                "report_summary.md",
            ]:
                self.assertTrue((report_dir / fname).is_file(), f"Missing report asset {fname}")

            dummy_frames = [np.zeros((32, 32, 3), dtype=np.uint8) for _ in range(10)]
            strip_path = save_rollout_filmstrip(dummy_frames, report_dir / "strip.png", title="Test")
            self.assertTrue(strip_path.is_file())

    def test_pilot_notebook_json_valid(self):
        nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "02_hard_tasks_pilot.ipynb"
        with open(nb_path, "r", encoding="utf-8") as f:
            nb = json.load(f)
        self.assertIn("cells", nb)
        self.assertGreaterEqual(len(nb["cells"]), 6)

    def test_arm_collision_capsules_and_solid_open_drawer(self):
        import mujoco
        from curriculum_learning.tasks import make_task

        for name in ("OpenDrawer", "PickPlaceCube6DoF", "SortTwoCubes", "StackTwoCubes"):
            env = make_task(name, impl="jax")
            m = env.mj_model
            for cname in ("link4_col", "link5_col", "link6_col", "link7_col", "hand_capsule"):
                gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, cname)
                self.assertGreaterEqual(gid, 0, f"{name} missing {cname}")
                self.assertEqual(int(m.geom_contype[gid]), 0)
                self.assertEqual(int(m.geom_conaffinity[gid]), 3)

            d = mujoco.MjData(m)
            d.qpos[:] = m.key_qpos[0]
            mujoco.mj_forward(m, d)
            non_floor_contacts = [
                c
                for c in range(d.ncon)
                if m.geom_bodyid[d.contact[c].geom1] != 0
                and m.geom_bodyid[d.contact[c].geom2] != 0
            ]
            self.assertEqual(
                len(non_floor_contacts),
                0,
                f"{name} had unexpected non-floor contacts at home keyframe",
            )

        # Verify OpenDrawer slides smoothly along -x without housing collision
        drawer_env = make_task("OpenDrawer", impl="jax")
        m = drawer_env.mj_model
        d = mujoco.MjData(m)
        d.qpos[:] = m.key_qpos[0]
        drawer_qadr = int(m.jnt_qposadr[m.joint("drawer_slide").id])
        handle_sid = int(m.site("drawer_handle_site").id)
        d.qpos[drawer_qadr] = -0.20
        mujoco.mj_forward(m, d)
        self.assertAlmostEqual(float(d.site_xpos[handle_sid][0]), 0.35, places=3)


if __name__ == "__main__":
    unittest.main()
