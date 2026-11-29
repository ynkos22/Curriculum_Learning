"""Unit and end-to-end tests for `scripts/analyze_phase2_transfer.py`."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List

import numpy as np
import pytest

from curriculum_learning.phase2_splits import (
    HELD_OUT_ALL,
    HELD_OUT_LEARNABLE,
    HELD_OUT_ULTRA_HARD,
)
from curriculum_learning.tasks import TASK_METADATA
from scripts.analyze_phase2_transfer import (
    HORIZONS,
    analyze_phase2_transfer,
    bootstrap_ci,
    evaluate_at_horizon,
    family_transfer_tag,
    is_in_family,
    paired_sign_flip_pvalue,
)

CONDITIONS = ["easy", "medium", "hard", "uniform", "curriculum"]


def _write_history_csv(
    path: Path,
    steps: List[int],
    success_rates: List[float],
    kp_dists: List[float],
    rewards: List[float],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "step",
        "elapsed_sec",
        "eval_reward",
        "episode_success_rate",
        "any_step_success_rate",
        "step_success_frac",
        "mean_final_kp_dist_m",
        "median_final_kp_dist_m",
        "mean_final_ee_dist_m",
    ]
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for i, (st, sr, kp, rw) in enumerate(zip(steps, success_rates, kp_dists, rewards)):
            writer.writerow(
                {
                    "step": st,
                    "elapsed_sec": float(i * 10.0),
                    "eval_reward": rw,
                    "episode_success_rate": sr,
                    "any_step_success_rate": min(1.0, sr + 0.1),
                    "step_success_frac": sr * 0.7,
                    "mean_final_kp_dist_m": kp,
                    "median_final_kp_dist_m": kp * 0.9,
                    "mean_final_ee_dist_m": 0.15,
                }
            )


def _make_synthetic_curve(
    steps: List[int],
    midpoint: float,
    ceiling: float,
    s0: float = 0.0,
    early_stop: bool = False,
) -> tuple[List[int], List[float], List[float], List[float]]:
    out_steps: List[int] = []
    out_succ: List[float] = []
    out_kp: List[float] = []
    out_rw: List[float] = []
    for st in steps:
        if st == 0:
            sr = s0
        else:
            frac = 1.0 / (1.0 + np.exp(-8.0 * (st - midpoint) / 40_000_000.0))
            sr = float(np.clip(s0 + (ceiling - s0) * frac, 0.0, 1.0))
        kp = float(max(0.005, 0.18 * (1.0 - 0.85 * sr)))
        rw = float(100.0 + 300.0 * sr)
        out_steps.append(st)
        out_succ.append(sr)
        out_kp.append(kp)
        out_rw.append(rw)
        if early_stop and sr >= 0.96 and st >= 10_000_000:
            break
    return out_steps, out_succ, out_kp, out_rw


def _build_synthetic_workspace(tmp_path: Path) -> tuple[Path, Path, Path]:
    phase1_dir = tmp_path / "phase1_scratch"
    transfer_dir = tmp_path / "phase2_transfer"
    zeroshot_csv = tmp_path / "zero_shot_results.csv"

    steps = list(range(0, 40_000_001, 2_000_000))
    learnable_set = set(HELD_OUT_LEARNABLE)

    # 1. Phase 1 scratch runs (14 tasks x 2 seeds)
    for t_idx, task in enumerate(HELD_OUT_ALL):
        is_learnable = task in learnable_set
        for seed in (0, 1):
            if is_learnable:
                midpoint = 18_000_000.0 + 1_000_000.0 * (t_idx % 4) + 500_000.0 * seed
                ceiling = 0.85
            else:
                midpoint = 38_000_000.0
                ceiling = 0.05
            st, sr, kp, rw = _make_synthetic_curve(
                steps, midpoint=midpoint, ceiling=ceiling, s0=0.0, early_stop=False
            )
            _write_history_csv(phase1_dir / task / f"seed_{seed}" / "history.csv", st, sr, kp, rw)

    # 2. Phase 2 transfer runs (5 conditions x 2 seeds x 14 tasks)
    # Faster learning than scratch across all conditions, strongest for curriculum & hard
    cond_speedup_shift = {
        "easy": 4_000_000.0,
        "medium": 6_000_000.0,
        "hard": 10_000_000.0,
        "uniform": 7_000_000.0,
        "curriculum": 12_000_000.0,
    }
    cond_uh_ceiling = {
        "easy": 0.12,
        "medium": 0.22,
        "hard": 0.55,
        "uniform": 0.35,
        "curriculum": 0.68,
    }

    for cond in CONDITIONS:
        for seed in (0, 1):
            for t_idx, task in enumerate(HELD_OUT_ALL):
                is_learnable = task in learnable_set
                in_fam_bonus = 2_000_000.0 if is_in_family(cond, task) else 0.0
                if is_learnable:
                    midpoint = max(
                        2_000_000.0,
                        18_000_000.0
                        + 1_000_000.0 * (t_idx % 4)
                        - cond_speedup_shift[cond]
                        - in_fam_bonus
                        + 300_000.0 * seed,
                    )
                    ceiling = 0.98
                    s0 = 0.15 if is_in_family(cond, task) else 0.05
                    early_stop = cond == "curriculum" and task == "OpenDrawer"
                else:
                    midpoint = 20_000_000.0 - 0.5 * cond_speedup_shift[cond] + 500_000.0 * seed
                    ceiling = cond_uh_ceiling[cond]
                    s0 = 0.02
                    early_stop = False

                st, sr, kp, rw = _make_synthetic_curve(
                    steps, midpoint=midpoint, ceiling=ceiling, s0=s0, early_stop=early_stop
                )
                _write_history_csv(
                    transfer_dir / cond / f"seed_{seed}" / task / "history.csv",
                    st,
                    sr,
                    kp,
                    rw,
                )

    # 3. Synthetic zero_shot_results.csv across ckpt_40M, ckpt_80M, ckpt_120M
    with open(zeroshot_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "condition",
                "seed",
                "checkpoint",
                "task_name",
                "episode_success_rate",
                "mean_final_kp_dist_m",
            ],
        )
        writer.writeheader()
        for cond_idx, cond in enumerate(CONDITIONS):
            for ckpt_idx, ckpt in enumerate(["ckpt_40M", "ckpt_80M", "ckpt_120M"]):
                for task in HELD_OUT_ALL:
                    base_s = 0.03 + 0.04 * ckpt_idx + 0.02 * cond_idx
                    if is_in_family(cond, task):
                        base_s += 0.08
                    s_val = float(np.clip(base_s, 0.0, 1.0))
                    kp_val = float(max(0.02, 0.16 - 0.02 * ckpt_idx - 0.05 * s_val))
                    writer.writerow(
                        {
                            "condition": cond,
                            "seed": 0,
                            "checkpoint": ckpt,
                            "task_name": task,
                            "episode_success_rate": s_val,
                            "mean_final_kp_dist_m": kp_val,
                        }
                    )

    return phase1_dir, transfer_dir, zeroshot_csv


def test_evaluate_at_horizon_zero_and_plateau_imputation() -> None:
    # Run that early-stops at 10M with S=1.0
    rows = [
        {"step": 0, "episode_success_rate": 0.2, "mean_final_kp_dist_m": 0.15, "eval_reward": 120.0},
        {"step": 5_000_000, "episode_success_rate": 0.6, "mean_final_kp_dist_m": 0.05, "eval_reward": 260.0},
        {"step": 10_000_000, "episode_success_rate": 1.0, "mean_final_kp_dist_m": 0.01, "eval_reward": 400.0},
    ]

    m0 = evaluate_at_horizon(rows, 0)
    assert m0["S_final"] == pytest.approx(0.2)
    assert m0["D_auc"] == pytest.approx(0.8)
    assert m0["final_kp"] == pytest.approx(0.15)
    assert m0["T_50"] is None

    # At 40M with plateau imputation (S=1.0 from 10M to 40M):
    # Area on [0, 5M] = 0.5*(0.2+0.6)*5M = 2.0M
    # Area on [5M, 10M] = 0.5*(0.6+1.0)*5M = 4.0M
    # Area on [10M, 40M] = 1.0 * 30M = 30.0M -> total = 36.0M -> D_auc = 1 - 36/40 = 0.10
    m40 = evaluate_at_horizon(rows, 40_000_000)
    assert m40["D_auc"] == pytest.approx(0.10, abs=1e-6)
    assert m40["T_50"] == 5_000_000
    assert m40["final_kp"] == pytest.approx(0.01)

    # Without early-stop mastery (last S < 0.95), no plateau imputation beyond 10M
    rows_low = [
        {"step": 0, "episode_success_rate": 0.0, "mean_final_kp_dist_m": 0.18, "eval_reward": 100.0},
        {"step": 10_000_000, "episode_success_rate": 0.4, "mean_final_kp_dist_m": 0.09, "eval_reward": 200.0},
    ]
    m40_low = evaluate_at_horizon(rows_low, 40_000_000)
    # Area on [0, 10M] = 2.0M -> D_auc = 1 - 2/40 = 0.95
    assert m40_low["D_auc"] == pytest.approx(0.95, abs=1e-6)


def test_family_transfer_tagging() -> None:
    # easy pool contains articulated_mechanisms, NOT prehensile_pick_place
    assert TASK_METADATA["OpenDrawer"]["skill_family"] == "articulated_mechanisms"
    assert TASK_METADATA["PickPlaceThinStick"]["skill_family"] == "prehensile_pick_place"
    assert family_transfer_tag("easy", "OpenDrawer") == "in_family"
    assert family_transfer_tag("easy", "PickPlaceThinStick") == "cross_family"
    assert family_transfer_tag("scratch", "OpenDrawer") == "scratch"

    # hard pool contains prehensile_pick_place, NOT articulated_mechanisms
    assert family_transfer_tag("hard", "PickPlaceThinStick") == "in_family"
    assert family_transfer_tag("hard", "OpenDrawer") == "cross_family"


def test_pure_numpy_statistics() -> None:
    vals = [0.1, 0.2, 0.3, 0.4, 0.5]
    m1, lo1, hi1 = bootstrap_ci(vals, n_resamples=1000, seed=0)
    m2, lo2, hi2 = bootstrap_ci(vals, n_resamples=1000, seed=0)
    assert m1 == pytest.approx(0.3)
    assert lo1 is not None and hi1 is not None and lo1 < m1 < hi1
    assert (m1, lo1, hi1) == (m2, lo2, hi2)

    # All 10 positive diffs -> exact two-sided p = 2 / 2^10 = 1/512 < 0.01
    p_sig = paired_sign_flip_pvalue([0.15] * 10, seed=0)
    assert p_sig is not None and p_sig < 0.01
    assert paired_sign_flip_pvalue([0.0] * 8, seed=0) == pytest.approx(1.0)


def test_analyze_phase2_transfer_end_to_end(tmp_path: Path) -> None:
    phase1_dir, transfer_dir, zeroshot_csv = _build_synthetic_workspace(tmp_path)
    out_dir = tmp_path / "reports_phase2"

    result = analyze_phase2_transfer(
        phase1_dir=phase1_dir,
        transfer_dir=transfer_dir,
        out_dir=out_dir,
        zeroshot_csv=zeroshot_csv,
    )

    # 1. Required CSV and table files exist and are non-empty
    for fname in (
        "transfer_summary_by_horizon.csv",
        "table_phase2_transfer.md",
        "table_phase2_transfer.tex",
    ):
        fpath = out_dir / fname
        assert fpath.is_file(), f"Missing {fname}"
        assert fpath.stat().st_size > 0, f"Empty {fname}"

    # 2. All 4 publication figures exist in both .png and .pdf and are non-empty
    for stem in (
        "fig5_transfer_by_horizon",
        "fig6_cross_family_heatmap",
        "fig7_ultra_hard_unlock",
        "fig8_zeroshot_scaling",
    ):
        for ext in (".png", ".pdf"):
            fpath = out_dir / f"{stem}{ext}"
            assert fpath.is_file(), f"Missing {fpath.name}"
            assert fpath.stat().st_size > 1000, f"Figure {fpath.name} unexpectedly small"

    # 3. Verify cross-family vs in-family tags inside per_task_records
    rec_lookup: Dict[tuple[str, str, int], Dict] = {
        (r["condition"], r["task_name"], int(r["horizon_steps"])): r
        for r in result["per_task_records"]
    }
    assert rec_lookup[("easy", "OpenDrawer", 40_000_000)]["family_transfer"] == "in_family"
    assert rec_lookup[("easy", "PickPlaceThinStick", 40_000_000)]["family_transfer"] == "cross_family"
    assert rec_lookup[("easy", "LiftCubeStraight", 40_000_000)]["family_transfer"] == "cross_family"

    # 4. Verify delta_D_auc > 0 when pretrained learns faster than scratch
    for cond in CONDITIONS:
        summary_40m = [
            r
            for r in result["summary_rows"]
            if r["condition"] == cond
            and r["subset"] == "all_14"
            and int(r["horizon_steps"]) == 40_000_000
        ]
        assert len(summary_40m) == 1
        assert summary_40m[0]["delta_D_auc_mean"] > 0.0
        assert summary_40m[0]["p_vs_scratch_D_auc"] is not None
        assert 0.0 <= summary_40m[0]["p_vs_scratch_D_auc"] <= 1.0

    # 5. Verify pairwise comparisons include hard_vs_easy and curriculum_vs_uniform
    comp_names = {c["comparison"] for c in result["pairwise_comparisons"]}
    assert "hard_vs_easy" in comp_names
    assert "curriculum_vs_uniform" in comp_names
    for cond in CONDITIONS:
        assert f"{cond}_vs_scratch" in comp_names


def test_analyze_phase2_transfer_without_zeroshot_csv(tmp_path: Path) -> None:
    phase1_dir, transfer_dir, _ = _build_synthetic_workspace(tmp_path)
    out_dir = tmp_path / "reports_no_zeroshot"

    analyze_phase2_transfer(
        phase1_dir=phase1_dir,
        transfer_dir=transfer_dir,
        out_dir=out_dir,
        zeroshot_csv=None,
    )

    assert (out_dir / "fig8_zeroshot_scaling.png").is_file()
    assert (out_dir / "fig8_zeroshot_scaling.pdf").is_file()
    assert (out_dir / "fig8_zeroshot_scaling.png").stat().st_size > 1000
