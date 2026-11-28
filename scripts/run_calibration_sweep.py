"""Sharded CLI sweep runner for Phase 1 Difficulty Calibration.

Designed for parallel Colab Pro notebooks sharing a Google Drive `--runs_dir`
and optional persistent `--jax_cache_dir`.

Examples:
    python scripts/run_calibration_sweep.py \
        --tasks all \
        --seeds 0 1 2 \
        --shard 0/3 \
        --runs_dir /content/drive/MyDrive/cur_lear/phase1_calibration \
        --jax_cache_dir /content/drive/MyDrive/cur_lear/jax_cache \
        --render_seed0

    python scripts/run_calibration_sweep.py \
        --tasks PushCubeShort,LiftCube \
        --seeds 0 \
        --budget_steps 5000000
"""

from __future__ import annotations

import argparse
import gc
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import List, Optional, Tuple

# Ensure project root is importable when executed directly as a script.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from curriculum_learning.logging_utils import is_run_complete, rebuild_phase1_tables
from curriculum_learning.tasks import TASK_REGISTRY
from curriculum_learning.train_baseline import train_baseline


def _parse_tasks(tasks_arg: str) -> List[str]:
    all_tasks = sorted(TASK_REGISTRY.keys())
    if tasks_arg.strip().lower() == "all":
        return all_tasks

    requested = [t.strip() for t in tasks_arg.split(",") if t.strip()]
    if not requested:
        raise ValueError("--tasks must be 'all' or a comma-separated list of task names.")

    unknown = [t for t in requested if t not in TASK_REGISTRY]
    if unknown:
        available = ", ".join(all_tasks)
        raise KeyError(
            f"Unknown task(s): {', '.join(unknown)}. Available tasks: {available}"
        )
    return requested


def _parse_seeds(seeds_args: List[str]) -> List[int]:
    seeds: List[int] = []
    for token in seeds_args:
        for part in token.split(","):
            part = part.strip()
            if part:
                seeds.append(int(part))
    if not seeds:
        raise ValueError("--seeds must specify at least one integer seed.")
    return seeds


def _parse_shard(shard_arg: Optional[str]) -> Optional[Tuple[int, int]]:
    if shard_arg is None:
        return None
    parts = shard_arg.strip().split("/")
    if len(parts) != 2:
        raise ValueError(
            f"Invalid --shard '{shard_arg}'. Expected format 'idx/total', e.g. '0/3'."
        )
    shard_idx, num_shards = int(parts[0]), int(parts[1])
    if num_shards <= 0 or not (0 <= shard_idx < num_shards):
        raise ValueError(
            f"Invalid --shard '{shard_arg}'. Must satisfy 0 <= idx < total and total > 0."
        )
    return shard_idx, num_shards


def _apply_shard(tasks: List[str], shard: Optional[Tuple[int, int]]) -> List[str]:
    if shard is None:
        return list(tasks)
    shard_idx, num_shards = shard
    # Strided slicing balances tasks evenly across shards.
    return list(tasks[shard_idx::num_shards])


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Phase 1 empirical difficulty calibration sweep across tasks & seeds."
    )
    parser.add_argument(
        "--tasks",
        type=str,
        default="all",
        help="Comma-separated task names or 'all' (default: all).",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=str,
        default=["0"],
        help="Seeds to run (space- or comma-separated, e.g. --seeds 0 1 2).",
    )
    parser.add_argument(
        "--shard",
        type=str,
        default=None,
        help="Optional deterministic shard 'idx/total', e.g. '0/3'.",
    )
    parser.add_argument(
        "--runs_dir",
        type=str,
        default="runs/phase1_calibration",
        help="Root directory for calibration outputs and aggregated CSV tables.",
    )
    parser.add_argument(
        "--budget_steps",
        type=int,
        default=40_000_000,
        help="Total environment steps budget per (task, seed) run.",
    )
    parser.add_argument(
        "--num_envs",
        type=int,
        default=512,
        help="Number of parallel PPO environments (512 for T4, 2048 for L4, 4096 for A100).",
    )
    parser.add_argument(
        "--episode_length",
        type=int,
        default=200,
        help="Episode horizon length.",
    )
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--discounting", type=float, default=0.99)
    parser.add_argument("--entropy_cost", type=float, default=3e-3)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--num_minibatches", type=int, default=8)
    parser.add_argument("--num_updates_per_batch", type=int, default=4)
    parser.add_argument("--unroll_length", type=int, default=20)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument(
        "--num_evals",
        type=int,
        default=40,
        help="Number of evaluation checkpoints per run.",
    )
    parser.add_argument(
        "--impl",
        type=str,
        default="auto",
        help="MJX backend implementation ('auto', 'warp', 'jax').",
    )
    parser.add_argument(
        "--jax_cache_dir",
        type=str,
        default=None,
        help="Optional persistent JAX XLA compilation cache directory.",
    )
    parser.add_argument(
        "--eval_num_episodes",
        type=int,
        default=64,
        help="Number of parallel deterministic evaluation episodes per checkpoint.",
    )
    parser.add_argument(
        "--sustained_steps",
        type=int,
        default=5,
        help="Number of consecutive final steps required for episode success.",
    )
    parser.add_argument(
        "--early_stop_threshold",
        type=float,
        default=0.95,
        help="Early stop when episode_success_rate >= threshold (< 0 disables).",
    )
    parser.add_argument(
        "--early_stop_consecutive",
        type=int,
        default=3,
        help="Consecutive evals meeting early_stop_threshold before stopping.",
    )
    parser.add_argument(
        "--render_seed0",
        action="store_true",
        help="Render and save rollout.mp4 for seed 0 runs.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run even if summary.json already exists.",
    )
    parser.add_argument(
        "--no_isolate",
        action="store_true",
        help="Run all jobs in-process instead of spawning a fresh subprocess per job (not recommended on 15 GB T4).",
    )
    return parser


def _run_job_subprocess(args: argparse.Namespace, task_name: str, seed: int, run_dir: Path) -> None:
    """Run one (task, seed) job in a fresh Python subprocess so CUDA/Warp VRAM resets to 0 MB."""
    cmd = [
        sys.executable,
        "-m",
        "curriculum_learning.train_baseline",
        "--task",
        task_name,
        "--num_timesteps",
        str(args.budget_steps),
        "--num_envs",
        str(args.num_envs),
        "--episode_length",
        str(args.episode_length),
        "--num_evals",
        str(args.num_evals),
        "--learning_rate",
        str(args.learning_rate),
        "--batch_size",
        str(args.batch_size),
        "--num_minibatches",
        str(args.num_minibatches),
        "--num_updates_per_batch",
        str(args.num_updates_per_batch),
        "--unroll_length",
        str(args.unroll_length),
        "--discounting",
        str(args.discounting),
        "--entropy_cost",
        str(args.entropy_cost),
        "--max_grad_norm",
        str(args.max_grad_norm),
        "--seed",
        str(seed),
        "--output_dir",
        str(run_dir),
        "--phase_dir",
        str(args.runs_dir),
        "--impl",
        str(args.impl),
        "--eval_num_episodes",
        str(args.eval_num_episodes),
        "--sustained_steps",
        str(args.sustained_steps),
        "--early_stop_threshold",
        str(args.early_stop_threshold),
        "--early_stop_consecutive",
        str(args.early_stop_consecutive),
    ]
    if args.jax_cache_dir:
        cmd.extend(["--jax_cache_dir", str(args.jax_cache_dir)])
    if args.render_seed0 and seed == 0:
        cmd.append("--save_video")

    env = os.environ.copy()
    env.setdefault("MUJOCO_GL", "egl")
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    existing_pp = env.get("PYTHONPATH", "")
    root_str = str(_PROJECT_ROOT)
    if root_str not in existing_pp.split(os.pathsep):
        env["PYTHONPATH"] = f"{root_str}{os.pathsep}{existing_pp}" if existing_pp else root_str

    proc = subprocess.run(cmd, env=env, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Subprocess exited with code {proc.returncode}")


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    all_selected_tasks = _parse_tasks(args.tasks)
    shard = _parse_shard(args.shard)
    tasks = _apply_shard(all_selected_tasks, shard)
    seeds = _parse_seeds(args.seeds)

    runs_dir = Path(args.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)

    early_stop_threshold: Optional[float] = (
        None if args.early_stop_threshold < 0.0 else float(args.early_stop_threshold)
    )

    total_jobs = len(tasks) * len(seeds)
    print(
        f"=== Phase 1 Calibration Sweep ===\n"
        f"runs_dir     : {runs_dir}\n"
        f"shard        : {args.shard or 'none (all)'}\n"
        f"tasks ({len(tasks):>2d})   : {', '.join(tasks)}\n"
        f"seeds        : {seeds}\n"
        f"total jobs   : {total_jobs}\n"
        f"budget_steps : {args.budget_steps:,d} | num_envs={args.num_envs} | "
        f"ep_len={args.episode_length} | num_evals={args.num_evals} | impl={args.impl}\n",
        flush=True,
    )

    completed_count = 0
    skipped_count = 0
    failed_jobs: List[Tuple[str, int, str]] = []
    sweep_start = time.time()

    job_idx = 0
    for task_name in tasks:
        ran_any_seed_for_task = False
        for seed in seeds:
            job_idx += 1
            run_dir = runs_dir / task_name / f"seed_{seed}"

            if not args.force and is_run_complete(run_dir):
                skipped_count += 1
                print(
                    f"[{job_idx}/{total_jobs}] [SKIP] {task_name} seed={seed} "
                    f"(summary.json exists at {run_dir})",
                    flush=True,
                )
                continue

            print(
                f"\n[{job_idx}/{total_jobs}] [START] {task_name} seed={seed} -> {run_dir}",
                flush=True,
            )
            job_start = time.time()
            try:
                if not args.no_isolate:
                    _run_job_subprocess(args, task_name, seed, run_dir)
                else:
                    train_baseline(
                        task_name=task_name,
                        num_timesteps=args.budget_steps,
                        num_envs=args.num_envs,
                        episode_length=args.episode_length,
                        num_evals=args.num_evals,
                        learning_rate=args.learning_rate,
                        batch_size=args.batch_size,
                        num_minibatches=args.num_minibatches,
                        num_updates_per_batch=args.num_updates_per_batch,
                        unroll_length=args.unroll_length,
                        discounting=args.discounting,
                        entropy_cost=args.entropy_cost,
                        max_grad_norm=(None if args.max_grad_norm <= 0.0 else args.max_grad_norm),
                        seed=seed,
                        output_dir=str(run_dir),
                        impl=args.impl,
                        eval_num_episodes=args.eval_num_episodes,
                        sustained_steps=args.sustained_steps,
                        early_stop_threshold=early_stop_threshold,
                        early_stop_consecutive=args.early_stop_consecutive,
                        jax_cache_dir=args.jax_cache_dir,
                        save_video=bool(args.render_seed0 and seed == 0),
                        phase_dir=str(runs_dir),
                    )
                completed_count += 1
                ran_any_seed_for_task = True
                elapsed_job = time.time() - job_start
                print(
                    f"[{job_idx}/{total_jobs}] [DONE] {task_name} seed={seed} "
                    f"in {elapsed_job:.1f}s",
                    flush=True,
                )
            except KeyboardInterrupt:
                print("\n[ABORT] Interrupted by user.", flush=True)
                rebuild_phase1_tables(runs_dir)
                return 130
            except Exception as exc:
                failed_jobs.append((task_name, seed, str(exc)))
                print(
                    f"[{job_idx}/{total_jobs}] [FAIL] {task_name} seed={seed}: {exc}",
                    flush=True,
                )
                traceback.print_exc()

        # Free in-memory compiled executables between distinct tasks to prevent RAM growth.
        if ran_any_seed_for_task:
            try:
                import jax

                jax.clear_caches()
            except Exception:
                pass
            gc.collect()

    summary_csv, rankings_csv = rebuild_phase1_tables(runs_dir)
    total_elapsed = time.time() - sweep_start
    print(
        f"\n=== Sweep Finished in {total_elapsed:.1f}s ===\n"
        f"completed={completed_count} | skipped={skipped_count} | failed={len(failed_jobs)}\n"
        f"summary_csv  : {summary_csv}\n"
        f"rankings_csv : {rankings_csv}",
        flush=True,
    )
    if failed_jobs:
        print("Failed jobs:")
        for t_name, s, err in failed_jobs:
            print(f"  - {t_name} seed={s}: {err}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
