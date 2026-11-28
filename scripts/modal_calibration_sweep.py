"""Parallel Modal GPU sweep runner for Phase 1 50-Task Difficulty Calibration.

Runs the exact same frozen Method A + Brax PPO setup as Colab Notebooks 03
(`NUM_ENVS=2048` on L4, `H=500`, `B=40M`, `impl="warp"`, `320x240` stride-2 videos)
with each `(task, seed)` isolated in its own L4 container and persisted to a
Modal Volume (`curriculum-learning-phase1`).

Examples:
    # Run Shards 0 and 1 (26 tasks, Pass 1 seed 0) in parallel across L4 GPUs:
    modal run scripts/modal_calibration_sweep.py --shards 0,1 --seeds 0

    # Download completed results to local runs/phase1_calibration_final:
    modal volume get curriculum-learning-phase1 phase1_calibration_final runs/
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import modal

REPO_ROOT = Path(__file__).resolve().parent.parent

app = modal.App("curriculum-learning-phase1-sweep")

vol = modal.Volume.from_name("curriculum-learning-phase1", create_if_missing=True)
VOL_MOUNT = "/vol/runs"
PHASE_SUBDIR = "phase1_calibration_final"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libegl1", "libgl1", "libgles2", "libosmesa6", "ffmpeg")
    .pip_install(
        "jax[cuda12]",
        "mujoco>=3.2.0,<4.0.0",
        "mujoco-mjx>=3.2.0,<4.0.0",
        "playground>=0.0.4,<1.0.0",
        "flax>=0.12",
        "brax",
        "mediapy",
        "matplotlib",
        "pandas",
    )
    .env(
        {
            "MUJOCO_GL": "egl",
            "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
            "PYTHONPATH": "/root/project",
        }
    )
    # Bake mujoco_menagerie into the image once so containers start with 0s clone overhead.
    .run_commands(
        "python -c 'from mujoco_playground._src import mjx_env; mjx_env.ensure_menagerie_exists()'"
    )
    .add_local_dir(
        str(REPO_ROOT / "curriculum_learning"),
        remote_path="/root/project/curriculum_learning",
    )
    .add_local_dir(
        str(REPO_ROOT / "scripts"),
        remote_path="/root/project/scripts",
    )
)


@app.function(
    image=image,
    gpu="L4",
    volumes={VOL_MOUNT: vol},
    timeout=3600,
    max_containers=10,
)
def run_single_job(
    task_name: str,
    seed: int,
    budget_steps: int = 40_000_000,
    episode_length: int = 500,
    num_envs: int = 2048,
    num_evals: int = 40,
    render_seed0: bool = True,
    force: bool = False,
) -> Dict[str, Any]:
    """Run one isolated (task_name, seed) calibration job on an L4 GPU."""
    import json
    import os
    import subprocess
    import sys
    import time

    from curriculum_learning.logging_utils import is_run_complete

    vol.reload()
    phase_dir = Path(VOL_MOUNT) / PHASE_SUBDIR
    run_dir = phase_dir / task_name / f"seed_{seed}"
    jax_cache_dir = Path(VOL_MOUNT) / "_jax_cache_l4"
    phase_dir.mkdir(parents=True, exist_ok=True)
    jax_cache_dir.mkdir(parents=True, exist_ok=True)

    if not force and is_run_complete(run_dir):
        print(f"[SKIP] {task_name} seed={seed} already complete at {run_dir}", flush=True)
        return {"task_name": task_name, "seed": seed, "status": "skipped"}

    t0 = time.time()
    print(
        f"[START] {task_name} seed={seed} | B={budget_steps:,d} | H={episode_length} | "
        f"num_envs={num_envs}",
        flush=True,
    )
    # Run in a fresh OS subprocess so CUDA/Warp mempools reset to 0 MB between reused container jobs.
    cmd = [
        sys.executable,
        "-m",
        "curriculum_learning.train_baseline",
        "--task",
        task_name,
        "--num_timesteps",
        str(budget_steps),
        "--num_envs",
        str(num_envs),
        "--episode_length",
        str(episode_length),
        "--num_evals",
        str(num_evals),
        "--learning_rate",
        "4e-4",
        "--batch_size",
        "512",
        "--num_minibatches",
        "8",
        "--num_updates_per_batch",
        "6",
        "--unroll_length",
        "10",
        "--discounting",
        "0.99",
        "--entropy_cost",
        "5e-3",
        "--max_grad_norm",
        "1.0",
        "--seed",
        str(seed),
        "--output_dir",
        str(run_dir),
        "--impl",
        "auto",
        "--eval_num_episodes",
        "64",
        "--sustained_steps",
        "5",
        "--early_stop_threshold",
        "0.95",
        "--early_stop_consecutive",
        "3",
        "--jax_cache_dir",
        str(jax_cache_dir),
    ]
    if render_seed0 and seed == 0:
        cmd.append("--save_video")

    env = os.environ.copy()
    env["MUJOCO_GL"] = "egl"
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    env["PYTHONPATH"] = "/root/project"

    proc = subprocess.run(cmd, env=env, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Subprocess exited with code {proc.returncode}")

    vol.commit()
    elapsed = time.time() - t0
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    print(
        f"[DONE] {task_name} seed={seed} in {elapsed:.1f}s | "
        f"status={summary['status']} | S_final={summary['S_final']:.1%} | "
        f"D_auc={summary['D_auc']:.3f}",
        flush=True,
    )
    return {
        "task_name": task_name,
        "seed": seed,
        "status": summary["status"],
        "S_final": summary["S_final"],
        "D_auc": summary["D_auc"],
        "elapsed_sec": elapsed,
    }


@app.function(
    image=image,
    volumes={VOL_MOUNT: vol},
    timeout=300,
)
def rebuild_tables_on_volume() -> str:
    """Rebuild master summary.csv & task_rankings.csv on the Modal Volume."""
    from curriculum_learning.logging_utils import rebuild_phase1_tables

    vol.reload()
    phase_dir = Path(VOL_MOUNT) / PHASE_SUBDIR
    summary_csv, rankings_csv = rebuild_phase1_tables(phase_dir)
    vol.commit()
    return rankings_csv.read_text(encoding="utf-8")


@app.local_entrypoint()
def main(
    shards: str = "0,1",
    num_shards: int = 4,
    seeds: str = "0",
    budget_steps: int = 40_000_000,
    episode_length: int = 500,
    num_envs: int = 2048,
    num_evals: int = 40,
    render_seed0: bool = True,
    force: bool = False,
) -> None:
    """Fan out selected shard(s) across parallel Modal L4 containers."""
    import sys

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from curriculum_learning.tasks import TASK_REGISTRY

    all_tasks = sorted(TASK_REGISTRY.keys())
    shard_indices = [int(s.strip()) for s in shards.split(",") if s.strip()]
    seed_list = [int(s.strip()) for s in seeds.replace(",", " ").split() if s.strip()]

    selected_tasks: List[str] = []
    for idx in shard_indices:
        selected_tasks.extend(all_tasks[idx::num_shards])

    jobs: List[Tuple[str, int, int, int, int, int, bool, bool]] = [
        (t, s, budget_steps, episode_length, num_envs, num_evals, render_seed0, force)
        for t in selected_tasks
        for s in seed_list
    ]
    print(
        f"=== Modal Phase 1 Sweep ===\n"
        f"Shards   : {shard_indices} / {num_shards} ({len(selected_tasks)} tasks)\n"
        f"Seeds    : {seed_list} -> {len(jobs)} total L4 jobs (up to 10 concurrent)\n"
        f"Tasks    : {', '.join(selected_tasks)}\n",
        flush=True,
    )

    results = list(run_single_job.starmap(jobs, return_exceptions=True))

    failed = []
    for (task_name, seed, *_), res in zip(jobs, results):
        if isinstance(res, Exception):
            failed.append((task_name, seed, str(res)))
            print(f"[FAIL] {task_name} seed={seed}: {res}", flush=True)

    rankings_text = rebuild_tables_on_volume.remote()
    print("\n=== Updated task_rankings.csv on Modal Volume ===")
    print(rankings_text)
    if failed:
        print(f"\n[WARN] {len(failed)} job(s) failed (rerun to resume):")
        for t, s, err in failed:
            print(f"  - {t} seed={s}: {err}")
