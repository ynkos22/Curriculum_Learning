"""Parallel Modal L4 renderer for Phase 2 seed=0 rollout videos & keyframe strips.

Renders both fine-tuned (`phase2_transfer/<cond>/seed_0/<task>/best_params.pkl`)
and zero-shot (`phase2_pretrain/<cond>/seed_0/best_params.pkl`) rollouts across
all 14 Held-Out tasks and 5 conditions, saving `rollout.mp4` + `rollout_keyframes.png`
(and `zeroshot_rollout.mp4` + `zeroshot_keyframes.png`) onto Modal Volume
`curriculum-learning-phase1` under `/vol/runs/phase2_transfer/`.

Usage:
    modal run scripts/modal_render_phase2_rollouts.py --seed 0
    modal volume get --force curriculum-learning-phase1 phase2_transfer runs/
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import modal

REPO_ROOT = Path(__file__).resolve().parent.parent

app = modal.App("curriculum-learning-phase2-render")

vol = modal.Volume.from_name("curriculum-learning-phase1", create_if_missing=True)
VOL_MOUNT = "/vol/runs"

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
    timeout=1800,
    max_containers=10,
)
def render_task_rollouts(
    task_name: str,
    conditions: List[str],
    seed: int = 0,
    episode_length: int = 500,
    include_zeroshot: bool = True,
) -> Dict[str, Any]:
    """Render all conditions for one held-out task (compiles env once)."""
    import os
    import pickle
    import time

    os.environ["MUJOCO_GL"] = "egl"
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

    import mediapy as media
    from brax.training.acme import running_statistics
    from brax.training.agents.ppo import networks as ppo_networks

    from curriculum_learning.train_baseline import (
        _ensure_brax_jax_compat,
        _make_task_safe,
        render_rollout_frames,
        save_rollout_filmstrip,
    )

    _ensure_brax_jax_compat()
    vol.reload()

    t0 = time.time()
    # Use impl="auto" (resolves to "warp" on Modal L4 GPU) so rendered rollouts
    # match the exact physics backend used during training and evaluation.
    try:
        import warp as wp  # type: ignore

        wp.init()
    except Exception:
        pass
    env = _make_task_safe(task_name, impl="auto", naconmax=4096, naccdmax=4096)
    ppo_net = ppo_networks.make_ppo_networks(
        observation_size=int(env.observation_size),
        action_size=int(env.action_size),
        preprocess_observations_fn=running_statistics.normalize,
        policy_hidden_layer_sizes=(256, 256, 256),
        value_hidden_layer_sizes=(256, 256, 256),
    )
    make_policy = ppo_networks.make_inference_fn(ppo_net)

    rendered = 0
    for cond in conditions:
        ft_dir = Path(VOL_MOUNT) / "phase2_transfer" / cond / f"seed_{seed}" / task_name
        ft_ckpt = ft_dir / "best_params.pkl"
        if ft_ckpt.is_file():
            with open(ft_ckpt, "rb") as f:
                params = pickle.load(f)
            frames, stats = render_rollout_frames(
                env=env,
                make_inference_fn=make_policy,
                params=params,
                episode_length=episode_length,
                seed=seed + 1000,
                height=240,
                width=320,
                render_stride=2,
            )
            media.write_video(str(ft_dir / "rollout.mp4"), frames, fps=25)
            save_rollout_filmstrip(
                frames,
                ft_dir / "rollout_keyframes.png",
                num_keyframes=5,
                title=f"{cond} -> {task_name} (s{seed}, FT, succ={int(stats['final_success'])}, kp={stats['final_keypoint_dist_m']*100:.1f}cm)",
            )
            rendered += 1

        if include_zeroshot:
            zs_ckpt = Path(VOL_MOUNT) / "phase2_pretrain" / cond / f"seed_{seed}" / "best_params.pkl"
            if zs_ckpt.is_file():
                ft_dir.mkdir(parents=True, exist_ok=True)
                with open(zs_ckpt, "rb") as f:
                    zs_params = pickle.load(f)
                zs_frames, zs_stats = render_rollout_frames(
                    env=env,
                    make_inference_fn=make_policy,
                    params=zs_params,
                    episode_length=episode_length,
                    seed=seed + 1000,
                    height=240,
                    width=320,
                    render_stride=2,
                )
                media.write_video(str(ft_dir / "zeroshot_rollout.mp4"), zs_frames, fps=25)
                save_rollout_filmstrip(
                    zs_frames,
                    ft_dir / "zeroshot_keyframes.png",
                    num_keyframes=5,
                    title=f"{cond} -> {task_name} (s{seed}, 0-Shot, succ={int(zs_stats['final_success'])}, kp={zs_stats['final_keypoint_dist_m']*100:.1f}cm)",
                )
                rendered += 1

    vol.commit()
    elapsed = time.time() - t0
    print(f"[DONE] {task_name}: rendered {rendered} videos+strips in {elapsed:.1f}s", flush=True)
    return {"task_name": task_name, "rendered": rendered, "elapsed_sec": elapsed}


@app.local_entrypoint()
def main(
    seed: int = 0,
    conditions: str = "easy,medium,hard,uniform,curriculum",
    tasks: str = "all",
    include_zeroshot: bool = True,
) -> None:
    import sys

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from curriculum_learning.phase2_splits import HELD_OUT_ALL

    cond_list = [c.strip() for c in conditions.split(",") if c.strip()]
    task_list = (
        list(HELD_OUT_ALL)
        if tasks.strip().lower() == "all"
        else [t.strip() for t in tasks.split(",") if t.strip()]
    )
    jobs = [(t, cond_list, seed, 500, include_zeroshot) for t in task_list]
    print(
        f"=== Rendering Phase 2 Rollouts (seed={seed}) ===\n"
        f"Tasks      : {len(task_list)} task(s): {task_list}\n"
        f"Conditions : {cond_list} (include_zeroshot={include_zeroshot})\n",
        flush=True,
    )
    results = list(render_task_rollouts.starmap(jobs, return_exceptions=True))
    total = 0
    failed = []
    for (t, *_), res in zip(jobs, results):
        if isinstance(res, Exception):
            failed.append((t, str(res)))
            print(f"[FAIL] {t}: {res}", flush=True)
        else:
            total += res["rendered"]
    print(f"\nRendered {total} rollout videos + keyframe strips! Failed: {len(failed)}")
