"""Modal L4 runner for Hero Task Multi-Horizon (0/5M/10M/20M/40M) Snapshots & Rollouts.

Runs 3 representative Held-Out tasks (Easy: SlideSwitchLinear, Medium: PushFlatDisc,
Hard: ThreadRingOnPeg) across all 6 conditions (hard, medium, easy, uniform,
curriculum, scratch) for seed=0, saving checkpoints at 0M, 5M, 10M, 20M, and 40M
steps AND rendering rollout videos + keyframe strips for every horizon!

Usage:
    modal run --detach scripts/modal_hero_snapshots.py
    modal volume get --force curriculum-learning-phase1 phase2_hero_snapshots runs/
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import modal

REPO_ROOT = Path(__file__).resolve().parent.parent

app = modal.App("curriculum-learning-hero-snapshots")

vol = modal.Volume.from_name("curriculum-learning-phase1", create_if_missing=True)
VOL_MOUNT = "/vol/runs"

HERO_TASKS = [
    "SlideSwitchLinear",  # Easy Held-Out (D_auc=0.232, articulated_mechanisms)
    "PushFlatDisc",       # Medium Held-Out (D_auc=0.557, non_prehensile_push)
    "ThreadRingOnPeg",    # Hard Held-Out (D_auc=0.869, precision_insertion)
]
CONDITIONS = ["hard", "medium", "easy", "uniform", "curriculum", "scratch"]
SNAPSHOT_STEPS = [0, 5_000_000, 10_000_000, 20_000_000, 40_000_000]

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
)


@app.function(
    image=image,
    gpu="L4",
    volumes={VOL_MOUNT: vol},
    timeout=3600,
    max_containers=10,
)
def run_hero_job(
    task_name: str,
    condition: str,
    seed: int = 0,
    force: bool = False,
) -> Dict[str, Any]:
    """Train one (task, condition) with 0/5M/10M/20M/40M snapshots, then render all 5."""
    import json
    import os
    import pickle
    import subprocess
    import sys
    import time

    from curriculum_learning.logging_utils import is_run_complete

    vol.reload()
    run_dir = Path(VOL_MOUNT) / "phase2_hero_snapshots" / task_name / condition / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    jax_cache_dir = Path("/tmp/jax_cache_hero")
    jax_cache_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    if force or not is_run_complete(run_dir):
        cmd = [
            sys.executable,
            "-m",
            "curriculum_learning.train_baseline",
            "--task",
            task_name,
            "--num_timesteps",
            "40000000",
            "--num_envs",
            "2048",
            "--episode_length",
            "500",
            "--num_evals",
            "40",
            "--seed",
            str(seed),
            "--impl",
            "auto",
            "--output_dir",
            str(run_dir),
            "--jax_cache_dir",
            str(jax_cache_dir),
            "--snapshot_steps",
            *[str(s) for s in SNAPSHOT_STEPS],
        ]
        if condition != "scratch":
            ckpt_path = Path(VOL_MOUNT) / "phase2_pretrain" / condition / f"seed_{seed}" / "best_params.pkl"
            if not ckpt_path.is_file():
                raise FileNotFoundError(f"Missing pretrained checkpoint: {ckpt_path}")
            cmd.extend([
                "--restore_params_path",
                str(ckpt_path),
                "--source_condition",
                condition,
                "--pretrain_seed",
                str(seed),
            ])

        env = os.environ.copy()
        env["MUJOCO_GL"] = "egl"
        env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        env["PYTHONPATH"] = "/root/project"

        for attempt in (1, 2):
            proc = subprocess.run(cmd, env=env, check=False)
            if proc.returncode == 0:
                break
            if attempt == 2:
                raise RuntimeError(f"Training subprocess exited with code {proc.returncode}")
            print(f"[RETRY] {task_name}/{condition} attempt 1 failed; retrying...", flush=True)
        vol.commit()

    # Render all 5 horizon snapshots in a clean subprocess (impl="jax" avoids Warp stream issues).
    render_script = """
import os, pickle, sys
os.environ["MUJOCO_GL"] = "egl"
from pathlib import Path
import mediapy as media
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks
from curriculum_learning.train_baseline import (
    _ensure_brax_jax_compat,
    _make_task_safe,
    render_rollout_frames,
    save_rollout_filmstrip,
)

run_dir = Path(sys.argv[1])
task_name = sys.argv[2]
condition = sys.argv[3]
seed = int(sys.argv[4])

_ensure_brax_jax_compat()
env = _make_task_safe(task_name, impl="jax")
ppo_net = ppo_networks.make_ppo_networks(
    int(env.observation_size),
    int(env.action_size),
    preprocess_observations_fn=running_statistics.normalize,
    policy_hidden_layer_sizes=(256, 256, 256),
    value_hidden_layer_sizes=(256, 256, 256),
)
make_policy = ppo_networks.make_inference_fn(ppo_net)

for m in [0, 5, 10, 20, 40]:
    ckpt = run_dir / f"ckpt_{m}M.pkl"
    if not ckpt.is_file():
        continue
    with open(ckpt, "rb") as f:
        params = pickle.load(f)
    frames, st = render_rollout_frames(
        env,
        make_policy,
        params,
        episode_length=500,
        seed=seed + 1000,
        height=240,
        width=320,
        render_stride=2,
    )
    media.write_video(str(run_dir / f"rollout_{m}M.mp4"), frames, fps=25)
    save_rollout_filmstrip(
        frames,
        run_dir / f"keyframes_{m}M.png",
        num_keyframes=5,
        title=f"{condition} -> {task_name} @ {m}M (succ={int(st['final_success'])}, kp={st['final_keypoint_dist_m']*100:.1f}cm)",
    )
print("Rendered all 5 horizons cleanly!", flush=True)
"""
    env = os.environ.copy()
    env["MUJOCO_GL"] = "egl"
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    env["PYTHONPATH"] = "/root/project"
    proc = subprocess.run(
        [sys.executable, "-c", render_script, str(run_dir), task_name, condition, str(seed)],
        env=env,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Render subprocess exited with code {proc.returncode}")

    vol.commit()
    elapsed = time.time() - t0
    s = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    print(f"[DONE] {task_name} / {condition} in {elapsed:.1f}s | S_final={s['S_final']:.1%} | D_auc={s['D_auc']:.3f}", flush=True)
    return {"task_name": task_name, "condition": condition, "S_final": s["S_final"], "D_auc": s["D_auc"]}


@app.local_entrypoint()
def main(seed: int = 0, force: bool = False) -> None:
    jobs: List[Tuple[str, str, int, bool]] = [
        (t, c, seed, force) for t in HERO_TASKS for c in CONDITIONS
    ]
    print(
        f"=== Hero Task Multi-Horizon Snapshots (0/5M/10M/20M/40M) ===\n"
        f"Tasks      : {HERO_TASKS}\n"
        f"Conditions : {CONDITIONS} ({len(jobs)} total L4 jobs)\n",
        flush=True,
    )
    results = list(run_hero_job.starmap(jobs, return_exceptions=True))
    failed = []
    for (t, c, *_), res in zip(jobs, results):
        if isinstance(res, Exception):
            failed.append((t, c, str(res)))
            print(f"[FAIL] {t}/{c}: {res}", flush=True)
    print(f"\nHero snapshots complete! Failed: {len(failed)}")
