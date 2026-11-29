"""Phase 2 Transfer Evaluation: Zero-Shot Rollouts & Fine-Tuning Sweep Runner.

Evaluates pretrained multi-task checkpoints (`easy`, `medium`, `hard`, `uniform`,
`curriculum`) on the strictly unseen Phase 2 held-out task suite (`HELD_OUT_ALL`):
  - `--mode zeroshot`: Compiles a single JIT evaluator per held-out task and
    sweeps all existing `(condition, seed, ckpt_name)` checkpoints into a CSV.
  - `--mode finetune`: Launches isolated subprocess fine-tuning runs via
    `curriculum_learning.train_baseline --restore_params_path ...` with shard
    support, crash-safe resume (`is_run_complete`), and 1 automatic retry.
"""

from __future__ import annotations

import argparse
import csv
import io
import os
import pickle
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from curriculum_learning.logging_utils import is_run_complete
from curriculum_learning.phase2_splits import (
    HELD_OUT_ALL,
    HELD_OUT_LEARNABLE,
    HELD_OUT_ULTRA_HARD,
    PRETRAIN_POOLS,
)
from curriculum_learning.tasks import TASK_METADATA
from curriculum_learning.train_baseline import (
    _build_jit_evaluator,
    _ensure_brax_jax_compat,
    _make_task_safe,
)

ZERO_SHOT_CSV_COLUMNS: List[str] = [
    "condition",
    "pretrain_seed",
    "ckpt_name",
    "task_name",
    "skill_family",
    "tier",
    "episode_success_rate",
    "any_step_success_rate",
    "eval_reward",
    "mean_final_kp_dist_m",
    "mean_final_ee_dist_m",
]

DEFAULT_CONDITIONS: Tuple[str, ...] = (
    "easy",
    "medium",
    "hard",
    "uniform",
    "curriculum",
)

DEFAULT_CKPT_NAMES: Tuple[str, ...] = (
    "best_params.pkl",
    "params.pkl",
    "ckpt_40M.pkl",
    "ckpt_80M.pkl",
    "ckpt_120M.pkl",
)


def _task_tier(task_name: str) -> str:
    if task_name in HELD_OUT_LEARNABLE:
        return "learnable"
    if task_name in HELD_OUT_ULTRA_HARD:
        return "ultra_hard"
    return "other"


def _atomic_write_csv(
    path: Path,
    columns: Sequence[str],
    rows: Sequence[Dict[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(columns), extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({c: ("" if row.get(c) is None else row.get(c)) for c in columns})
    text = buf.getvalue()

    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
            f.flush()
        os.replace(str(tmp_path), str(path))
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _parse_shard(shard: str) -> Tuple[int, int]:
    parts = shard.strip().split("/")
    if len(parts) != 2:
        raise ValueError(f"Invalid shard spec '{shard}'; expected '<index>/<total>' (e.g. '0/2').")
    idx = int(parts[0])
    total = int(parts[1])
    if total <= 0 or idx < 0 or idx >= total:
        raise ValueError(f"Invalid shard spec '{shard}'; require 0 <= index < total.")
    return idx, total


def run_zero_shot_eval(
    pretrain_dir: Path | str,
    output_csv: Path | str,
    conditions: Sequence[str] = DEFAULT_CONDITIONS,
    seeds: Sequence[int] = (0, 1, 2),
    tasks: Optional[Sequence[str]] = None,
    ckpt_names: Sequence[str] = DEFAULT_CKPT_NAMES,
    eval_num_episodes: int = 64,
    episode_length: int = 500,
    sustained_steps: int = 5,
    impl: str = "auto",
) -> List[Dict[str, Any]]:
    """Evaluate pretrained checkpoints zero-shot across held-out tasks.

    Compiles `_build_jit_evaluator` once per held-out task, then evaluates every
    existing `(condition, seed, ckpt_name)` checkpoint on that task.
    """
    import jax
    import jax.numpy as jnp

    _ensure_brax_jax_compat()

    if impl != "jax":
        try:
            import warp as wp  # type: ignore

            wp.init()
        except Exception:
            pass

    from brax.training.acme import running_statistics
    from brax.training.agents.ppo import networks as ppo_networks

    pretrain_root = Path(pretrain_dir)
    out_csv_path = Path(output_csv)
    eval_tasks = list(HELD_OUT_ALL if tasks is None else tasks)

    # Discover all existing checkpoints up front.
    checkpoints: List[Tuple[str, int, str, Path]] = []
    for cond in conditions:
        for seed in seeds:
            seed_dir = pretrain_root / str(cond) / f"seed_{int(seed)}"
            for ckpt_name in ckpt_names:
                ckpt_path = seed_dir / ckpt_name
                if ckpt_path.is_file():
                    checkpoints.append((str(cond), int(seed), str(ckpt_name), ckpt_path))

    results: List[Dict[str, Any]] = []
    if not checkpoints:
        print(
            f"[ZeroShot] No checkpoints found under {pretrain_root}; writing empty CSV to {out_csv_path}.",
            flush=True,
        )
        _atomic_write_csv(out_csv_path, ZERO_SHOT_CSV_COLUMNS, results)
        return results

    # Load each checkpoint once onto host/device as a JAX pytree.
    loaded_ckpts: List[Tuple[str, int, str, Any]] = []
    for cond, seed, ckpt_name, ckpt_path in checkpoints:
        with open(ckpt_path, "rb") as f:
            raw_params = pickle.load(f)
        jax_params = jax.tree_util.tree_map(jnp.asarray, raw_params)
        loaded_ckpts.append((cond, seed, ckpt_name, jax_params))

    ppo_network = ppo_networks.make_ppo_networks(
        155,
        8,
        preprocess_observations_fn=running_statistics.normalize,
        policy_hidden_layer_sizes=(256, 256, 256),
        value_hidden_layer_sizes=(256, 256, 256),
    )
    make_inference_fn = ppo_networks.make_inference_fn(ppo_network)

    eval_naconmax = max(4 * 1024, 32 * int(eval_num_episodes))
    eval_rng = jax.random.PRNGKey(42)

    for task_idx, task_name in enumerate(eval_tasks, start=1):
        t0 = time.time()
        skill_family = str(TASK_METADATA.get(task_name, {}).get("skill_family", "unknown"))
        tier = _task_tier(task_name)

        eval_env = _make_task_safe(
            task_name,
            impl=impl,
            naconmax=eval_naconmax,
            naccdmax=eval_naconmax,
        )
        jit_eval_fn = _build_jit_evaluator(
            env=eval_env,
            make_inference_fn=make_inference_fn,
            num_episodes=int(eval_num_episodes),
            episode_length=int(episode_length),
            sustained_steps=int(sustained_steps),
        )

        for cond, seed, ckpt_name, jax_params in loaded_ckpts:
            raw_metrics = jax.block_until_ready(jit_eval_fn(jax_params, eval_rng))
            row: Dict[str, Any] = {
                "condition": cond,
                "pretrain_seed": int(seed),
                "ckpt_name": ckpt_name,
                "task_name": task_name,
                "skill_family": skill_family,
                "tier": tier,
                "episode_success_rate": float(raw_metrics["episode_success_rate"]),
                "any_step_success_rate": float(raw_metrics["any_step_success_rate"]),
                "eval_reward": float(raw_metrics["eval_reward"]),
                "mean_final_kp_dist_m": float(raw_metrics["mean_final_kp_dist_m"]),
                "mean_final_ee_dist_m": float(raw_metrics["mean_final_ee_dist_m"]),
            }
            results.append(row)

        # Persist incrementally after each task so progress survives interruptions.
        _atomic_write_csv(out_csv_path, ZERO_SHOT_CSV_COLUMNS, results)
        print(
            f"[ZeroShot {task_idx}/{len(eval_tasks)}] {task_name} ({tier}) "
            f"evaluated {len(loaded_ckpts)} ckpts in {time.time() - t0:.1f}s",
            flush=True,
        )

    return results


def run_finetune_sweep(
    pretrain_dir: Path | str,
    output_dir: Path | str,
    conditions: Sequence[str] = DEFAULT_CONDITIONS,
    seeds: Sequence[int] = (0, 1, 2),
    tasks: Optional[Sequence[str]] = None,
    ckpt_name: str = "best_params.pkl",
    num_timesteps: int = 40_000_000,
    num_envs: int = 2048,
    episode_length: int = 500,
    num_evals: int = 40,
    shard: Optional[str] = None,
    restore_value_fn: bool = False,
    force: bool = False,
    jax_cache_dir: Optional[str] = None,
    impl: str = "auto",
) -> Dict[str, Any]:
    """Run transfer fine-tuning sweep in isolated OS subprocesses."""
    pretrain_root = Path(pretrain_dir)
    out_root = Path(output_dir)
    eval_tasks = list(HELD_OUT_ALL if tasks is None else tasks)

    jobs: List[Tuple[str, int, str, Path]] = []
    for cond in conditions:
        for seed in seeds:
            ckpt_path = pretrain_root / str(cond) / f"seed_{int(seed)}" / str(ckpt_name)
            if not ckpt_path.is_file():
                continue
            for task_name in eval_tasks:
                jobs.append((str(cond), int(seed), str(task_name), ckpt_path))

    if shard is not None:
        shard_idx, num_shards = _parse_shard(shard)
        jobs = [job for i, job in enumerate(jobs) if i % num_shards == shard_idx]

    completed: List[str] = []
    skipped: List[str] = []
    failed: List[str] = []

    print(
        f"[FinetuneSweep] {len(jobs)} jobs scheduled "
        f"(shard={shard or 'all'}, ckpt={ckpt_name}, steps={num_timesteps:,d})",
        flush=True,
    )

    for idx, (cond, seed, task_name, ckpt_path) in enumerate(jobs, start=1):
        job_id = f"{cond}/seed_{seed}/{task_name}"
        run_dir = out_root / cond / f"seed_{seed}" / task_name

        if not force and is_run_complete(run_dir):
            print(f"[{idx}/{len(jobs)}] SKIP (already complete): {job_id}", flush=True)
            skipped.append(job_id)
            continue

        cmd: List[str] = [
            sys.executable,
            "-m",
            "curriculum_learning.train_baseline",
            "--task",
            task_name,
            "--num_timesteps",
            str(int(num_timesteps)),
            "--num_envs",
            str(int(num_envs)),
            "--episode_length",
            str(int(episode_length)),
            "--num_evals",
            str(int(num_evals)),
            "--seed",
            str(int(seed)),
            "--impl",
            str(impl),
            "--restore_params_path",
            str(ckpt_path),
            "--source_condition",
            cond,
            "--pretrain_seed",
            str(int(seed)),
            "--output_dir",
            str(run_dir),
        ]
        if restore_value_fn:
            cmd.append("--restore_value_fn")
        if jax_cache_dir is not None:
            cmd.extend(["--jax_cache_dir", str(jax_cache_dir)])

        success = False
        for attempt in (1, 2):
            print(
                f"[{idx}/{len(jobs)}] RUN (attempt {attempt}/2): {job_id}",
                flush=True,
            )
            proc = subprocess.run(cmd)
            if proc.returncode == 0:
                success = True
                break
            print(
                f"[WARN] {job_id} exited with code {proc.returncode} on attempt {attempt}/2.",
                flush=True,
            )

        if success:
            completed.append(job_id)
        else:
            failed.append(job_id)

    summary = {
        "total_jobs": len(jobs),
        "completed": completed,
        "skipped": skipped,
        "failed": failed,
    }
    print(
        f"[FinetuneSweep] Done: completed={len(completed)}, "
        f"skipped={len(skipped)}, failed={len(failed)}",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 2 zero-shot evaluation and transfer fine-tuning sweep."
    )
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["zeroshot", "finetune"],
        help="Evaluation mode: 'zeroshot' or 'finetune'.",
    )
    parser.add_argument(
        "--pretrain_dir",
        type=str,
        required=True,
        help="Root directory containing <condition>/seed_<seed>/<ckpt_name>.",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default="runs/phase2_zeroshot/zero_shot_results.csv",
        help="Output CSV path for --mode zeroshot.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="runs/phase2_finetune",
        help="Output root directory for --mode finetune.",
    )
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=list(DEFAULT_CONDITIONS),
        choices=sorted(PRETRAIN_POOLS.keys()),
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--tasks", nargs="+", default=None)
    parser.add_argument("--ckpt_names", nargs="+", default=list(DEFAULT_CKPT_NAMES))
    parser.add_argument("--ckpt_name", type=str, default="best_params.pkl")
    parser.add_argument("--eval_num_episodes", type=int, default=64)
    parser.add_argument("--episode_length", type=int, default=500)
    parser.add_argument("--sustained_steps", type=int, default=5)
    parser.add_argument("--num_timesteps", type=int, default=40_000_000)
    parser.add_argument("--num_envs", type=int, default=2048)
    parser.add_argument("--num_evals", type=int, default=40)
    parser.add_argument("--shard", type=str, default=None)
    parser.add_argument("--restore_value_fn", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--jax_cache_dir", type=str, default=None)
    parser.add_argument("--impl", type=str, default="auto", choices=["auto", "jax", "warp"])
    args = parser.parse_args()

    if args.mode == "zeroshot":
        run_zero_shot_eval(
            pretrain_dir=args.pretrain_dir,
            output_csv=args.output_csv,
            conditions=args.conditions,
            seeds=args.seeds,
            tasks=args.tasks,
            ckpt_names=args.ckpt_names,
            eval_num_episodes=args.eval_num_episodes,
            episode_length=args.episode_length,
            sustained_steps=args.sustained_steps,
            impl=args.impl,
        )
    else:
        run_finetune_sweep(
            pretrain_dir=args.pretrain_dir,
            output_dir=args.output_dir,
            conditions=args.conditions,
            seeds=args.seeds,
            tasks=args.tasks,
            ckpt_name=args.ckpt_name,
            num_timesteps=args.num_timesteps,
            num_envs=args.num_envs,
            episode_length=args.episode_length,
            num_evals=args.num_evals,
            shard=args.shard,
            restore_value_fn=args.restore_value_fn,
            force=args.force,
            jax_cache_dir=args.jax_cache_dir,
            impl=args.impl,
        )


if __name__ == "__main__":
    main()
