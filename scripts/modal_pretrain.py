"""Parallel Modal GPU runner for Phase 2 Multi-Task Pretraining.

Runs matched-compute multi-task Brax PPO pretraining (`120M` total env steps,
`2304` parallel envs across K=6 tasks, `H=500`, `impl="warp"`) with each
`(condition, seed)` isolated in a fresh subprocess on its own Modal L4 container
and persisted to Modal Volume `curriculum-learning-phase1` under
`/vol/runs/phase2_pretrain/<condition>/seed_<seed>/`.

Examples:
    # Pilot seed=0 across all 6 conditions (6 parallel L4 jobs, ~$2, ~25 min):
    modal run --detach scripts/modal_pretrain.py --conditions easy,medium,hard,ultra_hard,uniform,curriculum --seeds 0

    # Full 3-seed pretraining across all 6 conditions (18 jobs, ~$6, ~50 min):
    modal run --detach scripts/modal_pretrain.py --conditions easy,medium,hard,ultra_hard,uniform,curriculum --seeds 0,1,2

    # Download pretrained checkpoints locally:
    modal volume get --force curriculum-learning-phase1 phase2_pretrain runs/
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import modal

REPO_ROOT = Path(__file__).resolve().parent.parent

app = modal.App("curriculum-learning-phase2-pretrain")

vol = modal.Volume.from_name("curriculum-learning-phase1", create_if_missing=True)
VOL_MOUNT = "/vol/runs"
PHASE_SUBDIR = "phase2_pretrain"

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
    timeout=7200,
    max_containers=10,
)
def run_pretrain_job(
    condition: str,
    seed: int,
    total_timesteps: int = 120_000_000,
    total_envs: int = 2304,
    episode_length: int = 500,
    num_evals: int = 24,
    force: bool = False,
) -> Dict[str, Any]:
    """Run one isolated (condition, seed) multi-task pretraining job on an L4 GPU."""
    import json
    import os
    import subprocess
    import sys
    import time

    from curriculum_learning.logging_utils import is_run_complete

    vol.reload()
    phase_dir = Path(VOL_MOUNT) / PHASE_SUBDIR
    run_dir = phase_dir / condition / f"seed_{seed}"
    jax_cache_dir = Path("/tmp/jax_cache_l4")
    phase_dir.mkdir(parents=True, exist_ok=True)
    jax_cache_dir.mkdir(parents=True, exist_ok=True)

    if not force and is_run_complete(run_dir):
        print(f"[SKIP] {condition} seed={seed} already complete at {run_dir}", flush=True)
        return {"condition": condition, "seed": seed, "status": "skipped"}

    t0 = time.time()
    print(
        f"[START] {condition} seed={seed} | B={total_timesteps:,d} | "
        f"total_envs={total_envs} | H={episode_length}",
        flush=True,
    )
    cmd = [
        sys.executable,
        "-m",
        "curriculum_learning.train_multitask",
        "--condition",
        condition,
        "--seed",
        str(seed),
        "--total_timesteps",
        str(total_timesteps),
        "--total_envs",
        str(total_envs),
        "--episode_length",
        str(episode_length),
        "--num_evals",
        str(num_evals),
        "--impl",
        "auto",
        "--output_dir",
        str(run_dir),
        "--jax_cache_dir",
        str(jax_cache_dir),
    ]
    env = os.environ.copy()
    env["MUJOCO_GL"] = "egl"
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    env["PYTHONPATH"] = "/root/project"

    # Retry once in a fresh subprocess in case of a transient Warp CUDA stream init error.
    max_attempts = 2
    for attempt in range(1, max_attempts + 1):
        proc = subprocess.run(cmd, env=env, check=False)
        if proc.returncode == 0:
            break
        if attempt < max_attempts:
            print(
                f"[RETRY {attempt}/{max_attempts - 1}] {condition} seed={seed} "
                f"exited with code {proc.returncode}; retrying in fresh subprocess...",
                flush=True,
            )
        else:
            raise RuntimeError(f"Subprocess exited with code {proc.returncode}")

    vol.commit()
    elapsed = time.time() - t0
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    print(
        f"[DONE] {condition} seed={seed} in {elapsed:.1f}s | "
        f"best_succ={summary['best_mean_success_rate']:.1%} | "
        f"final_succ={summary['final_mean_success_rate']:.1%}",
        flush=True,
    )
    return summary


@app.local_entrypoint()
def main(
    conditions: str = "easy,medium,hard,ultra_hard,uniform,curriculum",
    seeds: str = "0,1,2",
    total_timesteps: int = 120_000_000,
    total_envs: int = 2304,
    episode_length: int = 500,
    num_evals: int = 24,
    force: bool = False,
) -> None:
    """Fan out Phase 2 pretraining jobs across parallel Modal L4 containers."""
    cond_list = [c.strip() for c in conditions.split(",") if c.strip()]
    seed_list = [int(s.strip()) for s in seeds.replace(",", " ").split() if s.strip()]

    jobs: List[Tuple[str, int, int, int, int, int, bool]] = [
        (c, s, total_timesteps, total_envs, episode_length, num_evals, force)
        for c in cond_list
        for s in seed_list
    ]
    print(
        f"=== Modal Phase 2 Multi-Task Pretraining ===\n"
        f"Conditions : {cond_list}\n"
        f"Seeds      : {seed_list} -> {len(jobs)} total L4 jobs (up to 10 concurrent)\n"
        f"Budget     : {total_timesteps:,d} steps | total_envs={total_envs} | H={episode_length}\n",
        flush=True,
    )

    results = list(run_pretrain_job.starmap(jobs, return_exceptions=True))
    failed = []
    for (c, s, *_), res in zip(jobs, results):
        if isinstance(res, Exception):
            failed.append((c, s, str(res)))
            print(f"[FAIL] {c} seed={s}: {res}", flush=True)

    print("\n=== Phase 2 Pretraining Complete ===")
    if failed:
        print(f"[WARN] {len(failed)} job(s) failed (rerun to resume):")
        for c, s, err in failed:
            print(f"  - {c} seed={s}: {err}")
