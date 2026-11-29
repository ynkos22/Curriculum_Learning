"""Parallel Modal GPU runner for Phase 2 Transfer Evaluation (Zero-Shot & Fine-Tuning).

Evaluates Phase 2 pretrained multi-task checkpoints stored in Modal Volume
`curriculum-learning-phase1` under `/vol/runs/phase2_pretrain/<condition>/seed_<seed>/`
on the strictly unseen 14-task Held-Out Evaluation Suite (`HELD_OUT_ALL`):
  - Stage 1 (`--mode zeroshot`): deterministic zero-shot rollouts across all
    pretrained conditions, seeds, and checkpoint snapshots on 1 L4 GPU ->
    `/vol/runs/phase2_transfer/zero_shot_results.csv`.
  - Stage 2 (`--mode finetune`): parallel 40M-step PPO fine-tuning jobs across
    `(condition, seed, task)` on up to 10 concurrent L4 containers ->
    `/vol/runs/phase2_transfer/<condition>/seed_<seed>/<task_name>/`.

Examples:
    # Stage 1: Zero-shot evaluation across all conditions & seeds:
    modal run --detach scripts/modal_eval_transfer.py --mode zeroshot

    # Stage 2: Fine-tune seed=0 on all 14 held-out tasks (70 L4 jobs):
    modal run --detach scripts/modal_eval_transfer.py --mode finetune --seeds 0 --tasks all

    # Stage 2: Full 3-seed fine-tuning on learnable held-out tasks:
    modal run --detach scripts/modal_eval_transfer.py --mode finetune --seeds 0,1,2 --tasks learnable

    # Download transfer results locally:
    modal volume get --force curriculum-learning-phase1 phase2_transfer runs/
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple, Union

import modal

REPO_ROOT = Path(__file__).resolve().parent.parent

app = modal.App("curriculum-learning-phase2-eval")

vol = modal.Volume.from_name("curriculum-learning-phase1", create_if_missing=True)
VOL_MOUNT = "/vol/runs"
PRETRAIN_SUBDIR = "phase2_pretrain"
TRANSFER_SUBDIR = "phase2_transfer"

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
    timeout=3600,
)
def run_zeroshot_on_modal(
    conditions: Union[str, Sequence[str]],
    seeds: Union[str, Sequence[int]],
    ckpt_names: Union[str, Sequence[str]],
    eval_num_episodes: int = 64,
    episode_length: int = 500,
) -> str:
    """Run Stage 1 zero-shot evaluation in a fresh subprocess on 1 L4 GPU."""
    import os
    import subprocess
    import sys
    import time

    vol.reload()
    pretrain_dir = Path(VOL_MOUNT) / PRETRAIN_SUBDIR
    transfer_dir = Path(VOL_MOUNT) / TRANSFER_SUBDIR
    output_csv = transfer_dir / "zero_shot_results.csv"
    transfer_dir.mkdir(parents=True, exist_ok=True)

    cond_list = (
        [c.strip() for c in conditions.split(",") if c.strip()]
        if isinstance(conditions, str)
        else [str(c).strip() for c in conditions if str(c).strip()]
    )
    seed_list = (
        [s.strip() for s in seeds.replace(",", " ").split() if s.strip()]
        if isinstance(seeds, str)
        else [str(s) for s in seeds]
    )
    ckpt_list = (
        [c.strip() for c in ckpt_names.split(",") if c.strip()]
        if isinstance(ckpt_names, str)
        else [str(c).strip() for c in ckpt_names if str(c).strip()]
    )

    t0 = time.time()
    print(
        f"[START] Zero-shot eval | conditions={cond_list} | seeds={seed_list} | "
        f"ckpts={ckpt_list} | episodes={eval_num_episodes} | H={episode_length}",
        flush=True,
    )
    cmd = [
        sys.executable,
        "-m",
        "curriculum_learning.eval_transfer",
        "--mode",
        "zeroshot",
        "--pretrain_dir",
        str(pretrain_dir),
        "--output_csv",
        str(output_csv),
        "--conditions",
        *cond_list,
        "--seeds",
        *seed_list,
        "--ckpt_names",
        *ckpt_list,
        "--eval_num_episodes",
        str(eval_num_episodes),
        "--episode_length",
        str(episode_length),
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
                f"[RETRY {attempt}/{max_attempts - 1}] Zero-shot eval exited with code "
                f"{proc.returncode}; retrying in fresh subprocess...",
                flush=True,
            )
        else:
            raise RuntimeError(f"Zero-shot eval subprocess exited with code {proc.returncode}")

    vol.commit()
    elapsed = time.time() - t0
    csv_text = output_csv.read_text(encoding="utf-8") if output_csv.is_file() else ""
    num_rows = max(0, len(csv_text.strip().splitlines()) - 1)
    print(
        f"[DONE] Zero-shot eval in {elapsed:.1f}s | rows={num_rows} | saved={output_csv}",
        flush=True,
    )
    return csv_text


@app.function(
    image=image,
    gpu="L4",
    volumes={VOL_MOUNT: vol},
    timeout=3600,
    max_containers=10,
)
def run_single_finetune_job(
    condition: str,
    seed: int,
    task_name: str,
    ckpt_name: str = "best_params.pkl",
    num_timesteps: int = 40_000_000,
    num_envs: int = 2048,
    episode_length: int = 500,
    num_evals: int = 40,
    restore_value_fn: bool = False,
    force: bool = False,
) -> Dict[str, Any]:
    """Run one isolated (condition, seed, task_name) fine-tuning job on an L4 GPU."""
    import json
    import os
    import subprocess
    import sys
    import time

    from curriculum_learning.logging_utils import is_run_complete

    vol.reload()
    ckpt_path = Path(VOL_MOUNT) / PRETRAIN_SUBDIR / condition / f"seed_{seed}" / ckpt_name
    run_dir = Path(VOL_MOUNT) / TRANSFER_SUBDIR / condition / f"seed_{seed}" / task_name
    jax_cache_dir = Path("/tmp/jax_cache_l4")
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    jax_cache_dir.mkdir(parents=True, exist_ok=True)

    if not force and is_run_complete(run_dir):
        print(
            f"[SKIP] {condition} seed={seed} task={task_name} already complete at {run_dir}",
            flush=True,
        )
        return {
            "condition": condition,
            "seed": seed,
            "task": task_name,
            "status": "skipped",
        }

    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Pretrained checkpoint not found for {condition} seed={seed}: {ckpt_path}"
        )

    t0 = time.time()
    print(
        f"[START] {condition} seed={seed} task={task_name} | ckpt={ckpt_name} | "
        f"B={num_timesteps:,d} | envs={num_envs} | H={episode_length} | "
        f"restore_value_fn={restore_value_fn}",
        flush=True,
    )
    cmd = [
        sys.executable,
        "-m",
        "curriculum_learning.train_baseline",
        "--task",
        task_name,
        "--seed",
        str(seed),
        "--num_timesteps",
        str(num_timesteps),
        "--num_envs",
        str(num_envs),
        "--episode_length",
        str(episode_length),
        "--num_evals",
        str(num_evals),
        "--impl",
        "auto",
        "--restore_params_path",
        str(ckpt_path),
        "--source_condition",
        condition,
        "--pretrain_seed",
        str(seed),
        "--output_dir",
        str(run_dir),
        "--jax_cache_dir",
        str(jax_cache_dir),
    ]
    if restore_value_fn:
        cmd.append("--restore_value_fn")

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
                f"[RETRY {attempt}/{max_attempts - 1}] {condition} seed={seed} task={task_name} "
                f"exited with code {proc.returncode}; retrying in fresh subprocess...",
                flush=True,
            )
        else:
            raise RuntimeError(f"Subprocess exited with code {proc.returncode}")

    vol.commit()
    elapsed = time.time() - t0
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    s_max = summary.get("S_max", summary.get("max_success_frac", 0.0))
    s_final = summary.get("S_final", summary.get("final_success_frac", 0.0))
    d_auc = summary.get("D_auc", 0.0)
    print(
        f"[DONE] {condition} seed={seed} task={task_name} in {elapsed:.1f}s | "
        f"S_max={s_max:.1%} | S_final={s_final:.1%} | D_auc={d_auc:.3f}",
        flush=True,
    )
    return summary


def _resolve_tasks(tasks: str) -> List[str]:
    """Resolve task selector ('all', 'learnable', 'ultra_hard', or comma-separated names)."""
    from curriculum_learning.phase2_splits import (
        HELD_OUT_ALL,
        HELD_OUT_LEARNABLE,
        HELD_OUT_ULTRA_HARD,
    )

    key = tasks.strip().lower()
    if key == "all":
        return list(HELD_OUT_ALL)
    if key == "learnable":
        return list(HELD_OUT_LEARNABLE)
    if key == "ultra_hard":
        return list(HELD_OUT_ULTRA_HARD)
    return [t.strip() for t in tasks.split(",") if t.strip()]


@app.local_entrypoint()
def main(
    mode: str = "zeroshot",
    conditions: str = "easy,medium,hard,uniform,curriculum",
    seeds: str = "0,1,2",
    tasks: str = "all",
    ckpt_name: str = "best_params.pkl",
    num_timesteps: int = 40_000_000,
    num_envs: int = 2048,
    episode_length: int = 500,
    num_evals: int = 40,
    restore_value_fn: bool = False,
    force: bool = False,
) -> None:
    """Run Phase 2 zero-shot evaluation or fan out fine-tuning jobs on Modal L4 GPUs."""
    cond_list = [c.strip() for c in conditions.split(",") if c.strip()]
    seed_list = [int(s.strip()) for s in seeds.replace(",", " ").split() if s.strip()]
    mode_norm = mode.strip().lower()

    if mode_norm == "zeroshot":
        ckpt_list = [c.strip() for c in ckpt_name.split(",") if c.strip()]
        print(
            f"=== Modal Phase 2 Stage 1: Zero-Shot Transfer Eval ===\n"
            f"Conditions  : {cond_list}\n"
            f"Seeds       : {seed_list}\n"
            f"Checkpoints : {ckpt_list}\n"
            f"Horizon     : H={episode_length}\n",
            flush=True,
        )
        csv_text = run_zeroshot_on_modal.remote(
            conditions=cond_list,
            seeds=seed_list,
            ckpt_names=ckpt_list,
            eval_num_episodes=64,
            episode_length=episode_length,
        )
        local_csv = REPO_ROOT / "runs" / TRANSFER_SUBDIR / "zero_shot_results.csv"
        local_csv.parent.mkdir(parents=True, exist_ok=True)
        local_csv.write_text(csv_text, encoding="utf-8")
        num_rows = max(0, len(csv_text.strip().splitlines()) - 1)
        print(
            f"\n=== Zero-Shot Eval Complete ({num_rows} rows) ===\n"
            f"Saved local copy to: {local_csv}",
            flush=True,
        )
        return

    if mode_norm == "finetune":
        task_list = _resolve_tasks(tasks)
        jobs: List[Tuple[str, int, str, str, int, int, int, int, bool, bool]] = [
            (
                c,
                s,
                t,
                ckpt_name,
                num_timesteps,
                num_envs,
                episode_length,
                num_evals,
                restore_value_fn,
                force,
            )
            for c in cond_list
            for s in seed_list
            for t in task_list
        ]
        print(
            f"=== Modal Phase 2 Stage 2: Fine-Tuning Transfer Eval ===\n"
            f"Conditions       : {cond_list}\n"
            f"Seeds            : {seed_list}\n"
            f"Tasks ({len(task_list):2d})       : {task_list}\n"
            f"Total L4 Jobs    : {len(jobs)} (up to 10 concurrent)\n"
            f"Checkpoint       : {ckpt_name} | restore_value_fn={restore_value_fn}\n"
            f"Budget           : {num_timesteps:,d} steps | num_envs={num_envs} | H={episode_length}\n",
            flush=True,
        )

        results = list(run_single_finetune_job.starmap(jobs, return_exceptions=True))
        failed = []
        for (c, s, t, *_), res in zip(jobs, results):
            if isinstance(res, Exception):
                failed.append((c, s, t, str(res)))
                print(f"[FAIL] {c} seed={s} task={t}: {res}", flush=True)

        print("\n=== Phase 2 Fine-Tuning Complete ===")
        if failed:
            print(f"[WARN] {len(failed)} job(s) failed (rerun to resume):")
            for c, s, t, err in failed:
                print(f"  - {c} seed={s} task={t}: {err}")
        return

    raise ValueError(f"Unknown mode '{mode}'. Expected 'zeroshot' or 'finetune'.")
