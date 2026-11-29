"""CPU end-to-end tests for Phase 2 transfer fine-tuning and zero-shot evaluation."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import pytest

from curriculum_learning.eval_transfer import ZERO_SHOT_CSV_COLUMNS, run_zero_shot_eval
from curriculum_learning.train_baseline import train_baseline
from curriculum_learning.train_multitask import train_multitask


@pytest.fixture(scope="module")
def pretrained_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Run a tiny CPU multi-task pretraining job once to produce best_params.pkl."""
    root = tmp_path_factory.mktemp("phase2_pretrain")
    seed_dir = root / "easy" / "seed_0"
    train_multitask(
        condition="easy",
        seed=0,
        impl="jax",
        total_timesteps=16,
        total_envs=4,
        episode_length=4,
        unroll_length=4,
        num_minibatches=2,
        num_updates_per_batch=1,
        num_evals=1,
        eval_num_episodes=2,
        sustained_steps=2,
        tasks_override=["PressButton", "ToggleLever"],
        snapshot_steps=(),
        output_dir=str(seed_dir),
    )
    assert (seed_dir / "best_params.pkl").is_file()
    return root


def test_finetune_from_multitask_checkpoint_cpu(
    pretrained_root: Path,
    tmp_path: Path,
) -> None:
    """Fine-tune OpenDrawer starting from a multi-task pretrained checkpoint on CPU."""
    best_ckpt = pretrained_root / "easy" / "seed_0" / "best_params.pkl"
    assert best_ckpt.is_file()

    ft_dir = tmp_path / "finetune" / "easy" / "seed_0" / "OpenDrawer"
    train_baseline(
        task_name="OpenDrawer",
        impl="jax",
        num_timesteps=16,
        num_envs=4,
        batch_size=2,
        num_minibatches=2,
        num_updates_per_batch=1,
        unroll_length=4,
        episode_length=4,
        num_evals=1,
        eval_num_episodes=2,
        sustained_steps=2,
        restore_params_path=str(best_ckpt),
        restore_value_fn=False,
        source_condition="easy",
        pretrain_seed=0,
        output_dir=str(ft_dir),
    )

    summary_path = ft_dir / "summary.json"
    config_path = ft_dir / "config.json"
    assert summary_path.is_file()
    assert config_path.is_file()

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    config = json.loads(config_path.read_text(encoding="utf-8"))

    assert summary["source_condition"] == "easy"
    assert summary["pretrain_seed"] == 0
    assert summary["restore_params_path"] == str(best_ckpt)
    assert summary["restore_value_fn"] is False

    assert config["source_condition"] == "easy"
    assert config["pretrain_seed"] == 0
    assert config["restore_params_path"] == str(best_ckpt)
    assert config["restore_value_fn"] is False

    for metric_key in ("D_auc", "S_final", "S_max", "final_eval_reward"):
        val = summary[metric_key]
        assert isinstance(val, (int, float))
        assert math.isfinite(val), f"Non-finite metric {metric_key}={val}"


def test_zero_shot_eval_cpu(
    pretrained_root: Path,
    tmp_path: Path,
) -> None:
    """Evaluate a saved multi-task checkpoint zero-shot across two held-out tasks."""
    out_csv = tmp_path / "zero_shot_results.csv"
    rows = run_zero_shot_eval(
        pretrain_dir=pretrained_root,
        output_csv=out_csv,
        conditions=("easy",),
        seeds=(0,),
        tasks=["OpenDrawer", "SlideSwitchLinear"],
        ckpt_names=("best_params.pkl",),
        eval_num_episodes=2,
        episode_length=4,
        sustained_steps=2,
        impl="jax",
    )

    assert len(rows) == 2
    assert out_csv.is_file()

    with open(out_csv, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == ZERO_SHOT_CSV_COLUMNS
        csv_rows = list(reader)

    assert len(csv_rows) == 2
    assert {r["task_name"] for r in csv_rows} == {"OpenDrawer", "SlideSwitchLinear"}

    numeric_cols = (
        "episode_success_rate",
        "any_step_success_rate",
        "eval_reward",
        "mean_final_kp_dist_m",
        "mean_final_ee_dist_m",
    )
    for row in csv_rows:
        assert row["condition"] == "easy"
        assert int(row["pretrain_seed"]) == 0
        assert row["ckpt_name"] == "best_params.pkl"
        assert row["tier"] == "learnable"
        for col in numeric_cols:
            val = float(row[col])
            assert math.isfinite(val), f"Non-finite CSV value {col}={row[col]}"
