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

    def test_sweep_notebook_json_valid(self):
        nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "03_phase1_50task_sweep.ipynb"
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

    def test_pilot_v4_contact_budget_solver_and_defaults(self):
        import inspect
        import mujoco
        from curriculum_learning.tasks import make_task
        from curriculum_learning.train_baseline import render_rollout_frames, train_baseline
        from scripts.run_calibration_sweep import build_arg_parser

        # Verify patched mjx_scene.xml contact cap (32) and solver iterations (12/16)
        for name in ("OpenDrawer", "PickPlaceCube6DoF", "SortTwoCubes", "StackTwoCubes"):
            env = make_task(name, impl="jax", naconmax=49152, naccdmax=49152)
            m = env.mj_model
            self.assertEqual(int(m.opt.iterations), 12, f"{name} opt.iterations != 12")
            self.assertEqual(int(m.opt.ls_iterations), 16, f"{name} opt.ls_iterations != 16")
            num_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_NUMERIC, "max_contact_points")
            self.assertGreaterEqual(num_id, 0, f"{name} missing max_contact_points numeric")
            adr = int(m.numeric_adr[num_id])
            self.assertEqual(int(m.numeric_data[adr]), 32, f"{name} max_contact_points != 32")
            self.assertEqual(env._naconmax, 49152)
            self.assertEqual(env._naccdmax, 49152)

        # Verify frozen Pilot v6 PPO, Method A & video rendering defaults
        from curriculum_learning.rewards import METHOD_A_CONFIG

        self.assertAlmostEqual(METHOD_A_CONFIG.alpha, 0.08)
        self.assertAlmostEqual(METHOD_A_CONFIG.beta, 0.92)
        self.assertAlmostEqual(METHOD_A_CONFIG.k_reach, 3.5)
        self.assertAlmostEqual(METHOD_A_CONFIG.gamma, 0.0005)
        sig = inspect.signature(train_baseline)
        self.assertEqual(sig.parameters["num_timesteps"].default, 40_000_000)
        self.assertEqual(sig.parameters["num_evals"].default, 40)
        self.assertAlmostEqual(sig.parameters["learning_rate"].default, 4e-4)
        self.assertAlmostEqual(sig.parameters["entropy_cost"].default, 5e-3)
        self.assertEqual(sig.parameters["num_updates_per_batch"].default, 6)
        self.assertEqual(sig.parameters["unroll_length"].default, 10)
        self.assertEqual(sig.parameters["video_width"].default, 320)
        self.assertEqual(sig.parameters["video_height"].default, 240)
        self.assertEqual(sig.parameters["video_stride"].default, 2)
        self.assertIn("render_stride", inspect.signature(render_rollout_frames).parameters)

        args = build_arg_parser().parse_args([])
        self.assertEqual(args.budget_steps, 40_000_000)
        self.assertEqual(args.num_evals, 40)
        self.assertAlmostEqual(args.learning_rate, 4e-4)
        self.assertAlmostEqual(args.entropy_cost, 5e-3)
        self.assertEqual(args.num_updates_per_batch, 6)
        self.assertEqual(args.unroll_length, 10)

        # Verify best_params.pkl atomic persistence
        with tempfile.TemporaryDirectory() as tmp:
            logger = ExperimentLogger(Path(tmp) / "run")
            best_path = logger.save_best_params({"w": [1.0, 2.0]})
            self.assertEqual(best_path.name, "best_params.pkl")
            self.assertTrue(best_path.is_file())


if __name__ == "__main__":
    unittest.main()
