"""Local unit & MuJoCo physics verification for Method A reward, obs, and utils."""

from __future__ import annotations

import json
import math
from pathlib import Path
import unittest

import mujoco
import numpy as np

from curriculum_learning.env_base import (
    find_free_object_body,
    find_gripper_site_id,
    find_target_mocap_id,
)
from curriculum_learning.rewards import (
    LOCAL_KEYPOINTS,
    METHOD_A_CONFIG,
    NUM_KEYPOINTS,
    PANDA_ACTION_DIM,
    UNIFIED_OBS_DIM,
    build_unified_obs,
    compute_entity_keypoint_dists,
    compute_method_a_reward,
    pose_to_keypoints,
    quat_to_mat,
)
from curriculum_learning.train_baseline import compute_difficulty_summary


class TestMethodARewardAndObs(unittest.TestCase):
    def test_pose_to_keypoints_translation_and_rotation(self):
        pos = np.array([0.5, 0.0, 0.02], dtype=np.float32)
        # 90-degree rotation around Z axis
        quat = np.array([math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)], dtype=np.float32)
        mat = quat_to_mat(quat)
        kp = pose_to_keypoints(pos, mat)

        self.assertEqual(kp.shape, (NUM_KEYPOINTS, 3))
        s = METHOD_A_CONFIG.keypoint_scale
        np.testing.assert_allclose(kp[0], pos, atol=1e-5)
        np.testing.assert_allclose(kp[1], pos + np.array([0.0, s, 0.0]), atol=1e-5)
        np.testing.assert_allclose(kp[2], pos + np.array([-s, 0.0, 0.0]), atol=1e-5)
        np.testing.assert_allclose(kp[3], pos + np.array([0.0, 0.0, s]), atol=1e-5)

    def test_single_entity_monotonic_reward_and_success(self):
        ee_pos = np.array([0.45, 0.0, 0.10], dtype=np.float32)
        goal_pos = np.array([0.55, 0.0, 0.02], dtype=np.float32)
        eye = np.eye(3, dtype=np.float32)
        mask = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        action = np.zeros((PANDA_ACTION_DIM,), dtype=np.float32)

        def eval_at(obj_x: float):
            obj_pos = np.array([obj_x, 0.0, 0.02], dtype=np.float32)
            grasp = np.zeros((3, 3), dtype=np.float32)
            grasp[0] = obj_pos
            obj_kp = np.zeros((3, NUM_KEYPOINTS, 3), dtype=np.float32)
            goal_kp = np.zeros((3, NUM_KEYPOINTS, 3), dtype=np.float32)
            obj_kp[0] = pose_to_keypoints(obj_pos, eye)
            goal_kp[0] = pose_to_keypoints(goal_pos, eye)
            return compute_method_a_reward(ee_pos, grasp, obj_kp, goal_kp, mask, action)

        r_far, m_far = eval_at(0.45)   # 10 cm away
        r_mid, m_mid = eval_at(0.50)   # 5 cm away
        r_done, m_done = eval_at(0.55) # 0 cm away (solved)

        self.assertGreater(float(r_mid), float(r_far))
        self.assertGreater(float(r_done), float(r_mid))
        self.assertAlmostEqual(float(m_far["keypoint_dist"]), 0.10, places=4)
        self.assertEqual(float(m_far["success"]), 0.0)
        self.assertEqual(float(m_done["success"]), 1.0)

    def test_multi_entity_unsolved_targeting_and_padding_invariance(self):
        # Entity 0 is already solved (near ee); Entity 1 is unsolved (farther); Entity 2 is padded noise.
        ee_pos = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        eye = np.eye(3, dtype=np.float32)
        mask = np.array([1.0, 1.0, 0.0], dtype=np.float32)
        action = np.zeros((PANDA_ACTION_DIM,), dtype=np.float32)

        grasp = np.array(
            [
                [0.01, 0.0, 0.0],   # Solved entity 0
                [0.30, 0.0, 0.0],   # Unsolved entity 1
                [99.0, 99.0, 99.0], # Inactive slot 2 (must be ignored!)
            ],
            dtype=np.float32,
        )
        obj_kp = np.zeros((3, NUM_KEYPOINTS, 3), dtype=np.float32)
        goal_kp = np.zeros((3, NUM_KEYPOINTS, 3), dtype=np.float32)
        obj_kp[0] = pose_to_keypoints(np.array([0.01, 0.0, 0.0], dtype=np.float32), eye)
        goal_kp[0] = pose_to_keypoints(np.array([0.01, 0.0, 0.0], dtype=np.float32), eye)
        obj_kp[1] = pose_to_keypoints(np.array([0.30, 0.0, 0.0], dtype=np.float32), eye)
        goal_kp[1] = pose_to_keypoints(np.array([0.50, 0.0, 0.0], dtype=np.float32), eye)
        obj_kp[2] = 42.0  # Arbitrary garbage in padded slot

        reward_a, metrics_a = compute_method_a_reward(ee_pos, grasp, obj_kp, goal_kp, mask, action)

        # Changing padded slot 2 must have zero effect on reward or metrics.
        obj_kp[2] = -123.0
        reward_b, metrics_b = compute_method_a_reward(ee_pos, grasp, obj_kp, goal_kp, mask, action)

        self.assertAlmostEqual(float(reward_a), float(reward_b), places=6)
        # Reach distance must target unsolved entity 1 (0.30 m), NOT solved entity 0 (0.01 m).
        self.assertAlmostEqual(float(metrics_a["min_ee_dist"]), 0.30, places=4)
        self.assertAlmostEqual(float(metrics_a["keypoint_dist"]), 0.20, places=4)
        self.assertEqual(float(metrics_a["success"]), 0.0)

    def test_multi_entity_zero_reward_cliff_on_solving_entity(self):
        """Crossing success_tol on Entity 0 must strictly INCREASE reward on M=2 and M=3."""
        eye = np.eye(3, dtype=np.float32)
        action = np.zeros((PANDA_ACTION_DIM,), dtype=np.float32)
        ee_near_0 = np.array([0.0, 0.0, 0.02], dtype=np.float32)

        for num_entities in (2, 3):
            mask = np.array(
                [1.0 if i < num_entities else 0.0 for i in range(3)],
                dtype=np.float32,
            )
            goal_kp = np.zeros((3, NUM_KEYPOINTS, 3), dtype=np.float32)
            goal_kp[0] = pose_to_keypoints(np.array([0.0, 0.0, 0.0], dtype=np.float32), eye)
            goal_kp[1] = pose_to_keypoints(np.array([0.55, 0.0, 0.0], dtype=np.float32), eye)
            goal_kp[2] = pose_to_keypoints(np.array([0.0, 0.55, 0.0], dtype=np.float32), eye)

            def _eval(d0: float, ee: np.ndarray):
                pos0 = np.array([d0, 0.0, 0.0], dtype=np.float32)
                pos1 = np.array([0.35, 0.0, 0.0], dtype=np.float32)
                pos2 = np.array([0.0, 0.35, 0.0], dtype=np.float32)
                grasp = np.stack([pos0, pos1, pos2], axis=0)
                obj_kp = np.stack(
                    [
                        pose_to_keypoints(pos0, eye),
                        pose_to_keypoints(pos1, eye),
                        pose_to_keypoints(pos2, eye),
                    ],
                    axis=0,
                )
                return compute_method_a_reward(ee, grasp, obj_kp, goal_kp, mask, action)

            # Just before solving Entity 0 (3.1 cm) vs just after solving Entity 0 (2.9 cm)
            r_before, m_before = _eval(0.031, ee_near_0)
            r_after, m_after = _eval(0.029, ee_near_0)
            self.assertGreater(
                float(m_after["reach_reward"]),
                float(m_before["reach_reward"]),
                f"M={num_entities}: reach_reward dropped at success_tol cliff!",
            )
            self.assertGreater(
                float(r_after),
                float(r_before),
                f"M={num_entities}: total reward dropped at success_tol cliff!",
            )

            # Once Entity 0 is solved, moving gripper away from Entity 0 toward Entity 1 must strictly increase reward
            ee_near_1 = np.array([0.33, 0.0, 0.02], dtype=np.float32)
            r_move_to_1, _ = _eval(0.020, ee_near_1)
            r_stay_at_0, _ = _eval(0.020, ee_near_0)
            self.assertGreater(
                float(r_move_to_1),
                float(r_stay_at_0),
                f"M={num_entities}: moving to unsolved Entity 1 did not increase reward!",
            )

            # Even a 1.5 cm first step from 30 cm away with non-zero action must beat staying frozen (no action-penalty moat)
            ee_step_1 = np.array([0.015, 0.0, 0.02], dtype=np.float32)
            pos0 = np.array([0.020, 0.0, 0.0], dtype=np.float32)
            pos1 = np.array([0.320, 0.0, 0.0], dtype=np.float32)
            pos2 = np.array([0.0, 0.350, 0.0], dtype=np.float32)
            grasp = np.stack([pos0, pos1, pos2], axis=0)
            obj_kp = np.stack(
                [pose_to_keypoints(pos0, eye), pose_to_keypoints(pos1, eye), pose_to_keypoints(pos2, eye)],
                axis=0,
            )
            r_frozen, _ = compute_method_a_reward(
                ee_near_0, grasp, obj_kp, goal_kp, mask, np.zeros((PANDA_ACTION_DIM,), dtype=np.float32)
            )
            r_first_step, _ = compute_method_a_reward(
                ee_step_1, grasp, obj_kp, goal_kp, mask, np.full((PANDA_ACTION_DIM,), 0.5, dtype=np.float32)
            )
            self.assertGreater(
                float(r_first_step),
                float(r_frozen),
                f"M={num_entities}: first 1.5 cm step toward Entity 1 lost to action penalty!",
            )

    def test_unified_obs_shape_and_zero_masking(self):
        mask = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        obs = build_unified_obs(
            arm_qpos=np.zeros(9, dtype=np.float32),
            arm_qvel=np.zeros(9, dtype=np.float32),
            ee_pos=np.array([0.3, 0.0, 0.2], dtype=np.float32),
            ee_mat=np.eye(3, dtype=np.float32).reshape(9),
            last_action=np.zeros(PANDA_ACTION_DIM, dtype=np.float32),
            grasp_positions=np.ones((3, 3), dtype=np.float32),
            obj_keypoints=np.ones((3, NUM_KEYPOINTS, 3), dtype=np.float32),
            goal_keypoints=np.ones((3, NUM_KEYPOINTS, 3), dtype=np.float32) * 2.0,
            entity_mask=mask,
        )
        self.assertEqual(obs.shape, (UNIFIED_OBS_DIM,))
        self.assertEqual(UNIFIED_OBS_DIM, 155)
        # Slots 1 and 2 (last 80 floats) must be identically zero when masked out.
        np.testing.assert_array_equal(obs[-80:], np.zeros(80, dtype=np.float32))

    def test_mujoco_physics_introspection_and_keypoints(self):
        xml = """
        <mujoco>
          <worldbody>
            <geom type="plane" size="2 2 0.1"/>
            <body name="ee" pos="0.45 0 0.15">
              <site name="gripper" pos="0 0 0" size="0.01"/>
            </body>
            <body name="box" pos="0.48 0 0.02">
              <freejoint/>
              <geom type="box" size="0.02 0.02 0.02" mass="0.05"/>
            </body>
            <body name="mocap_target" mocap="true" pos="0.58 0 0.02">
              <geom type="box" size="0.02 0.02 0.02" contype="0" conaffinity="0"/>
            </body>
          </worldbody>
        </mujoco>
        """
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)

        site_id = find_gripper_site_id(model)
        body_id, qpos_adr, dof_adr = find_free_object_body(model)
        mocap_id = find_target_mocap_id(model)

        self.assertGreaterEqual(site_id, 0)
        self.assertEqual(qpos_adr, 0)
        self.assertEqual(dof_adr, 0)
        self.assertEqual(mocap_id, 0)

        obj_kp = pose_to_keypoints(data.xpos[body_id], data.xmat[body_id])
        goal_kp = pose_to_keypoints(data.mocap_pos[mocap_id], np.eye(3, dtype=np.float32))
        dists = compute_entity_keypoint_dists(obj_kp[None, ...], goal_kp[None, ...])
        self.assertAlmostEqual(float(dists[0]), 0.10, places=4)

    def test_difficulty_summary_and_notebook_json_valid(self):
        history = [
            {"steps": 0, "eval_success_sum": 0.0},
            {"steps": 1_000_000, "eval_success_sum": 75.0},   # 50%
            {"steps": 2_000_000, "eval_success_sum": 120.0},  # 80%
            {"steps": 3_000_000, "eval_success_sum": 135.0},  # 90%
        ]
        summary = compute_difficulty_summary(history, episode_length=150)
        self.assertEqual(summary["steps_to_50pct"], 1_000_000.0)
        self.assertEqual(summary["steps_to_80pct"], 2_000_000.0)
        self.assertGreater(summary["success_auc"], 0.5)

        nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "01_baseline_push_cube_short.ipynb"
        with open(nb_path, "r", encoding="utf-8") as f:
            nb = json.load(f)
        self.assertIn("cells", nb)
        self.assertGreaterEqual(len(nb["cells"]), 5)


if __name__ == "__main__":
    unittest.main()
