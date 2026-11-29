"""Baseline Brax PPO trainer and empirical difficulty evaluator for Method A tasks.

Intended to run on GPU (e.g., Google Colab Pro L4/A100/T4) with MuJoCo MJX.

Example:
    python -m curriculum_learning.train_baseline \
        --task PushCubeShort \
        --num_timesteps 10000000 \
        --num_envs 1024 \
        --seed 0 \
        --phase_dir runs/phase1_calibration
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import pickle
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from curriculum_learning.logging_utils import (
    ExperimentLogger,
    compute_calibration_summary,
    rebuild_phase1_tables,
)


class _EarlyStopTriggered(Exception):
    """Internal control-flow signal raised inside `policy_params_fn` on mastery."""


def compute_difficulty_summary(
    history: List[Dict[str, Any]],
    episode_length: int = 150,
    budget_steps: Optional[int] = None,
    status: str = "completed",
) -> Dict[str, Any]:
    """Compute standardized empirical difficulty metrics from eval history.

    Supports both:
    - The Phase 1 calibration history schema (`step`, `episode_success_rate`),
      delegating directly to `compute_calibration_summary`.
    - Legacy eval history dicts (`steps`, `eval_success_sum`), converting them
      into the Phase 1 schema while also exposing legacy summary keys.
    """
    if not history:
        b_steps = int(budget_steps) if budget_steps is not None else 0
        cal = compute_calibration_summary([], budget_steps=b_steps, status=status)
        return {
            **cal,
            "final_success_frac": 0.0,
            "max_success_frac": 0.0,
            "steps_to_50pct": None,
            "steps_to_80pct": None,
            "success_auc": 0.0,
        }

    # Normalize legacy history rows if needed.
    if "episode_success_rate" in history[0] and "step" in history[0]:
        norm_history = history
    else:
        norm_history = []
        denom = float(max(episode_length, 1))
        for row in history:
            succ_frac = float(row.get("eval_success_sum", 0.0)) / denom
            norm_history.append(
                {
                    "step": int(row.get("steps", row.get("step", 0))),
                    "elapsed_sec": float(row.get("elapsed_sec", 0.0)),
                    "eval_reward": float(row.get("eval_reward", 0.0)),
                    "episode_success_rate": float(np.clip(succ_frac, 0.0, 1.0)),
                    "any_step_success_rate": float(np.clip(succ_frac, 0.0, 1.0)),
                    "step_success_frac": float(np.clip(succ_frac, 0.0, 1.0)),
                    "mean_final_kp_dist_m": (
                        float(row["eval_keypoint_dist_sum"]) / denom
                        if "eval_keypoint_dist_sum" in row
                        else None
                    ),
                    "median_final_kp_dist_m": None,
                    "mean_final_ee_dist_m": None,
                }
            )

    inferred_budget = (
        int(budget_steps)
        if budget_steps is not None
        else int(max(float(r["step"]) for r in norm_history))
    )
    cal = compute_calibration_summary(
        norm_history,
        budget_steps=inferred_budget,
        status=status,
    )
    return {
        **cal,
        # Backward-compatible aliases
        "final_success_frac": cal["S_final"],
        "max_success_frac": cal["S_max"],
        "steps_to_50pct": cal["T_50"],
        "steps_to_80pct": cal["T_80"],
        "success_auc": float(1.0 - cal["D_auc"]),
    }


def _build_jit_evaluator(
    env: Any,
    make_inference_fn: Callable[..., Any],
    num_episodes: int = 64,
    episode_length: int = 150,
    sustained_steps: int = 5,
) -> Callable[[Any, Any], Dict[str, Any]]:
    """Build a single-compile JIT deterministic parallel rollout evaluator."""
    import jax
    import jax.numpy as jnp

    vmap_reset = jax.vmap(env.reset)
    vmap_step = jax.vmap(env.step)
    sustained_k = max(1, min(int(sustained_steps), int(episode_length)))
    last10_k = max(1, min(10, int(episode_length)))

    @jax.jit
    def _eval_fn(params: Any, rng: Any) -> Dict[str, Any]:
        inference_fn = make_inference_fn(params, deterministic=True)
        vmap_act = jax.vmap(inference_fn)

        rng, reset_rng = jax.random.split(rng)
        reset_keys = jax.random.split(reset_rng, num_episodes)
        init_state = vmap_reset(reset_keys)

        def _scan_step(carry: Tuple[Any, Any], _: Any):
            state, step_rng = carry
            step_rng, act_rng = jax.random.split(step_rng)
            act_keys = jax.random.split(act_rng, num_episodes)
            action, _ = vmap_act(state.obs, act_keys)
            next_state = vmap_step(state, action)

            step_reward = jnp.asarray(next_state.reward, dtype=jnp.float32)
            step_success = (
                jnp.asarray(next_state.metrics["success"], dtype=jnp.float32) > 0.5
            )
            kp_dist = jnp.asarray(
                next_state.metrics["keypoint_dist"], dtype=jnp.float32
            )
            if "min_ee_dist" in next_state.metrics:
                ee_dist = jnp.asarray(
                    next_state.metrics["min_ee_dist"], dtype=jnp.float32
                )
            else:
                ee_dist = jnp.zeros((num_episodes,), dtype=jnp.float32)
            return (next_state, step_rng), (step_reward, step_success, kp_dist, ee_dist)

        _, (rewards, successes, kp_dists, ee_dists) = jax.lax.scan(
            _scan_step,
            (init_state, rng),
            None,
            length=int(episode_length),
        )

        ep_rewards = jnp.sum(rewards, axis=0)
        ep_sustained = jnp.all(successes[-sustained_k:, :], axis=0).astype(jnp.float32)
        ep_last10_frac = jnp.mean(
            successes[-last10_k:, :].astype(jnp.float32), axis=0
        )
        ep_any = jnp.any(successes, axis=0).astype(jnp.float32)
        step_succ_frac = jnp.mean(successes.astype(jnp.float32))
        final_step_succ = successes[-1, :].astype(jnp.float32)

        final_kp = kp_dists[-1, :]
        final_ee = ee_dists[-1, :]

        return {
            "eval_reward": jnp.mean(ep_rewards),
            "episode_success_rate": jnp.mean(ep_sustained),
            "any_step_success_rate": jnp.mean(ep_any),
            "step_success_frac": step_succ_frac,
            "mean_final_kp_dist_m": jnp.mean(final_kp),
            "median_final_kp_dist_m": jnp.median(final_kp),
            "mean_final_ee_dist_m": jnp.mean(final_ee),
            "final_step_success_rate": jnp.mean(final_step_succ),
            "sustained_last10_success_rate": jnp.mean(ep_last10_frac),
        }

    return _eval_fn


def evaluate_policy_rollouts(
    env: Any,
    make_inference_fn: Any,
    params: Any,
    num_episodes: int = 64,
    episode_length: int = 150,
    seed: int = 42,
    sustained_steps: int = 5,
) -> Dict[str, float]:
    """Run clean parallel deterministic evaluation rollouts on GPU/CPU."""
    import jax

    jit_eval = _build_jit_evaluator(
        env=env,
        make_inference_fn=make_inference_fn,
        num_episodes=num_episodes,
        episode_length=episode_length,
        sustained_steps=sustained_steps,
    )
    raw = jit_eval(params, jax.random.PRNGKey(seed))
    vals = {k: float(v) for k, v in raw.items()}

    return {
        "num_episodes": int(num_episodes),
        "sustained_steps": int(sustained_steps),
        # Phase 1 calibration metric names
        "eval_reward": vals["eval_reward"],
        "episode_success_rate": vals["episode_success_rate"],
        "any_step_success_rate": vals["any_step_success_rate"],
        "step_success_frac": vals["step_success_frac"],
        "mean_final_kp_dist_m": vals["mean_final_kp_dist_m"],
        "median_final_kp_dist_m": vals["median_final_kp_dist_m"],
        "mean_final_ee_dist_m": vals["mean_final_ee_dist_m"],
        # Backward-compatible metric names
        "mean_episode_reward": vals["eval_reward"],
        "final_step_success_rate": vals["final_step_success_rate"],
        "sustained_last10_success_rate": vals["sustained_last10_success_rate"],
        "mean_final_keypoint_dist_m": vals["mean_final_kp_dist_m"],
    }


def save_rollout_filmstrip(
    frames: Any,
    out_path: Path,
    num_keyframes: int = 5,
    title: Optional[str] = None,
) -> Path:
    """Save an evenly spaced horizontal keyframe strip PNG for static slides/papers."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frame_list = list(frames)
    if not frame_list:
        raise ValueError("Cannot save filmstrip from empty frame sequence.")
    n = len(frame_list)
    k = min(num_keyframes, n)
    indices = np.linspace(0, n - 1, num=k, dtype=int)

    fig, axes = plt.subplots(1, k, figsize=(3.0 * k, 2.8))
    if k == 1:
        axes = [axes]
    for ax, idx in zip(axes, indices):
        ax.imshow(frame_list[int(idx)])
        pct = int(round(100.0 * idx / max(n - 1, 1)))
        ax.set_title(f"t = {pct}%", fontsize=9)
        ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=11, y=1.02)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def render_rollout_frames(
    env: Any,
    make_inference_fn: Any,
    params: Any,
    episode_length: int = 150,
    seed: int = 0,
    camera: Optional[str] = None,
    height: int = 480,
    width: int = 640,
    render_stride: int = 1,
) -> Tuple[List[np.ndarray], Dict[str, float]]:
    """Roll out one deterministic episode and render RGB frames."""
    import jax

    inference_fn = make_inference_fn(params, deterministic=True)
    jit_reset = jax.jit(env.reset)
    jit_step = jax.jit(env.step)
    jit_act = jax.jit(inference_fn)

    rng = jax.random.PRNGKey(seed)
    state = jit_reset(rng)
    trajectory = [state]
    total_reward = 0.0

    for _ in range(episode_length):
        rng, act_rng = jax.random.split(rng)
        action, _ = jit_act(state.obs, act_rng)
        state = jit_step(state, action)
        trajectory.append(state)
        total_reward += float(state.reward)

    stride = max(1, int(render_stride))
    render_traj = trajectory[::stride]
    if render_traj[-1] is not trajectory[-1]:
        render_traj.append(trajectory[-1])

    render_kwargs: Dict[str, Any] = {"height": height, "width": width}
    if camera is not None:
        render_kwargs["camera"] = camera
    frames = env.render(render_traj, **render_kwargs)
    stats = {
        "episode_reward": total_reward,
        "final_success": float(state.metrics["success"]),
        "final_keypoint_dist_m": float(state.metrics["keypoint_dist"]),
        "render_stride": stride,
    }
    return frames, stats


def _ensure_brax_jax_compat() -> None:
    """Restore removed JAX >= 0.11 shims needed by Brax 0.14 and older Colab Flax."""
    import jax
    import jax.numpy as jnp

    # 1. jax.core.get_opaque_trace_state (removed in JAX 0.11; used by Flax < 0.12)
    try:
        getattr(jax.core, "get_opaque_trace_state")
    except AttributeError:
        try:
            import jax.extend.core as _jex_core

            if hasattr(_jex_core, "get_opaque_trace_state"):
                jax.core.get_opaque_trace_state = _jex_core.get_opaque_trace_state
        except Exception:
            pass

    # 2. jax.device_put_replicated (removed in JAX 0.11; used by Brax 0.14 PPO)
    try:
        getattr(jax, "device_put_replicated")
        return
    except AttributeError:
        pass

    def _device_put_replicated(x: Any, devices: Any) -> Any:
        dev_list = list(devices)
        mesh = jax.sharding.Mesh(np.asarray(dev_list), ("_brax_rep",))
        sharding = jax.sharding.NamedSharding(
            mesh, jax.sharding.PartitionSpec("_brax_rep")
        )

        def _rep_leaf(leaf: Any) -> Any:
            arr = jnp.asarray(leaf)
            stacked = jnp.broadcast_to(arr, (len(dev_list),) + arr.shape)
            return jax.device_put(stacked, sharding)

        return jax.tree_util.tree_map(_rep_leaf, x)

    jax.device_put_replicated = _device_put_replicated


def _make_task_safe(
    task_name: str,
    impl: str = "auto",
    naconmax: Optional[int] = None,
    naccdmax: Optional[int] = None,
) -> Any:
    """Instantiate a task passing `impl` and optional Warp contact budgets when supported."""
    from curriculum_learning.tasks import make_task

    extra_kwargs: Dict[str, Any] = {}
    if naconmax is not None:
        extra_kwargs["naconmax"] = int(naconmax)
    if naccdmax is not None:
        extra_kwargs["naccdmax"] = int(naccdmax)

    if extra_kwargs:
        try:
            return make_task(task_name, impl=impl, **extra_kwargs)
        except TypeError as exc:
            msg = str(exc)
            if "naconmax" not in msg and "naccdmax" not in msg and "unexpected keyword" not in msg:
                raise

    try:
        return make_task(task_name, impl=impl)
    except TypeError as exc:
        msg = str(exc)
        if "impl" in msg or "unexpected keyword" in msg:
            return make_task(task_name)
        raise


def _extract_task_metadata(task_name: str, env: Any) -> Tuple[str, int]:
    """Extract `(skill_family, num_entities)` from a task env or registry metadata."""
    skill_family: Optional[str] = None
    num_entities: Optional[int] = None

    for obj in (
        env,
        getattr(env, "task_config", None),
        getattr(env, "spec", None),
        getattr(env, "config", None),
    ):
        if obj is None:
            continue
        if skill_family is None and getattr(obj, "skill_family", None):
            skill_family = str(getattr(obj, "skill_family"))
        if num_entities is None and getattr(obj, "num_entities", None) is not None:
            num_entities = int(getattr(obj, "num_entities"))

    if skill_family is None or num_entities is None:
        try:
            import curriculum_learning.tasks as tasks_mod

            for meta_attr in ("TASK_METADATA", "TASK_SPECS"):
                meta_map = getattr(tasks_mod, meta_attr, None)
                if isinstance(meta_map, dict) and task_name in meta_map:
                    entry = meta_map[task_name]
                    if isinstance(entry, dict):
                        if skill_family is None and entry.get("skill_family"):
                            skill_family = str(entry["skill_family"])
                        if num_entities is None and entry.get("num_entities") is not None:
                            num_entities = int(entry["num_entities"])
                    else:
                        if skill_family is None and getattr(entry, "skill_family", None):
                            skill_family = str(getattr(entry, "skill_family"))
                        if (
                            num_entities is None
                            and getattr(entry, "num_entities", None) is not None
                        ):
                            num_entities = int(getattr(entry, "num_entities"))
        except Exception:
            pass

    if num_entities is None and hasattr(env, "_entity_mask"):
        try:
            num_entities = max(
                1, int(round(float(np.sum(np.asarray(env._entity_mask)))))
            )
        except Exception:
            num_entities = None

    return skill_family or "unknown", int(num_entities) if num_entities is not None else 1


def train_baseline(
    task_name: str = "PushCubeShort",
    num_timesteps: int = 40_000_000,
    num_envs: int = 512,
    episode_length: int = 500,
    num_evals: int = 40,
    learning_rate: float = 4e-4,
    batch_size: int = 512,
    num_minibatches: int = 8,
    num_updates_per_batch: int = 6,
    unroll_length: int = 10,
    discounting: float = 0.99,
    entropy_cost: float = 5e-3,
    max_grad_norm: Optional[float] = 1.0,
    seed: int = 0,
    output_dir: Optional[str] = None,
    impl: str = "auto",
    eval_num_episodes: int = 64,
    sustained_steps: int = 5,
    early_stop_threshold: Optional[float] = 0.95,
    early_stop_consecutive: int = 3,
    jax_cache_dir: Optional[str] = None,
    save_video: bool = False,
    video_width: int = 320,
    video_height: int = 240,
    video_stride: int = 2,
    phase_dir: Optional[str] = None,
    restore_params_path: Optional[str] = None,
    restore_value_fn: bool = False,
    source_condition: Optional[str] = None,
    pretrain_seed: Optional[int] = None,
    snapshot_steps: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Train a baseline Brax PPO policy on a Method A task and evaluate it."""
    import jax

    if jax_cache_dir is not None:
        cache_path = Path(jax_cache_dir)
        cache_path.mkdir(parents=True, exist_ok=True)
        jax.config.update("jax_compilation_cache_dir", str(cache_path))

    _ensure_brax_jax_compat()

    from brax.training.agents.ppo import networks as ppo_networks
    from brax.training.agents.ppo import train as ppo
    from mujoco_playground import wrapper

    # Scale Warp global contact buffers with parallel world count (>=24 contacts/env for M=2,3).
    train_naconmax = max(24 * 1024, 24 * int(num_envs))
    eval_naconmax = max(4 * 1024, 32 * int(eval_num_episodes))

    env = _make_task_safe(
        task_name, impl=impl, naconmax=train_naconmax, naccdmax=train_naconmax
    )
    eval_env = _make_task_safe(
        task_name, impl=impl, naconmax=eval_naconmax, naccdmax=eval_naconmax
    )

    skill_family, num_entities = _extract_task_metadata(task_name, eval_env)

    # Resolve output directory (`phase_dir` auto-layout if `output_dir` omitted).
    resolved_run_dir: Optional[Path] = None
    if output_dir is not None:
        resolved_run_dir = Path(output_dir)
    elif phase_dir is not None:
        resolved_run_dir = Path(phase_dir) / task_name / f"seed_{seed}"

    logger: Optional[ExperimentLogger] = None
    if resolved_run_dir is not None:
        logger = ExperimentLogger(resolved_run_dir)
        logger.reset_history()
        config_payload: Dict[str, Any] = {
            "task_name": task_name,
            "skill_family": skill_family,
            "num_entities": num_entities,
            "seed": int(seed),
            "num_timesteps": int(num_timesteps),
            "num_envs": int(num_envs),
            "episode_length": int(episode_length),
            "num_evals": int(num_evals),
            "learning_rate": float(learning_rate),
            "max_grad_norm": float(max_grad_norm) if max_grad_norm is not None else None,
            "batch_size": int(batch_size),
            "num_minibatches": int(num_minibatches),
            "num_updates_per_batch": int(num_updates_per_batch),
            "unroll_length": int(unroll_length),
            "discounting": float(discounting),
            "entropy_cost": float(entropy_cost),
            "impl": str(impl),
            "eval_num_episodes": int(eval_num_episodes),
            "sustained_steps": int(sustained_steps),
            "early_stop_threshold": early_stop_threshold,
            "early_stop_consecutive": int(early_stop_consecutive),
            "jax_cache_dir": jax_cache_dir,
            "save_video": bool(save_video),
            "phase_dir": phase_dir,
        }
        if restore_params_path is not None:
            config_payload["restore_params_path"] = str(restore_params_path)
            config_payload["restore_value_fn"] = bool(restore_value_fn)
        if source_condition is not None:
            config_payload["source_condition"] = str(source_condition)
        if pretrain_seed is not None:
            config_payload["pretrain_seed"] = int(pretrain_seed)
        logger.write_config(config_payload)

    loaded_params: Any = None
    if restore_params_path is not None:
        ckpt_path = Path(restore_params_path)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"restore_params_path not found: {ckpt_path}")
        with open(ckpt_path, "rb") as f:
            loaded_params = pickle.load(f)
        if not (isinstance(loaded_params, tuple) and len(loaded_params) == 3):
            raise ValueError(
                f"Expected pickled 3-tuple (normalizer, policy, value) in {ckpt_path}, "
                f"got {type(loaded_params).__name__}"
            )

    network_factory = functools.partial(
        ppo_networks.make_ppo_networks,
        policy_hidden_layer_sizes=(256, 256, 256),
        value_hidden_layer_sizes=(256, 256, 256),
    )

    history: List[Dict[str, Any]] = []
    start_time = time.time()
    eval_rng = jax.random.PRNGKey(int(seed) + 1000)

    jit_eval_fn: Optional[Callable[[Any, Any], Dict[str, Any]]] = None
    consecutive_solved = 0
    latest_make_policy: Any = None
    latest_params: Any = None
    best_params: Any = None
    best_score: Tuple[float, float] = (-1.0, -float("inf"))
    best_step: int = 0
    pending_snapshots: List[int] = sorted(int(s) for s in (snapshot_steps or ()))

    def _save_snapshot(step_val: int, p_obj: Any) -> None:
        if logger is None:
            return
        name = (
            f"ckpt_{step_val // 1_000_000}M.pkl"
            if (step_val == 0 or step_val % 1_000_000 == 0)
            else f"ckpt_{step_val}.pkl"
        )
        dst = logger.run_dir / name
        tmp = dst.with_suffix(".pkl.tmp")
        with open(tmp, "wb") as f:
            pickle.dump(jax.device_get(p_obj), f)
        os.replace(tmp, dst)

    def policy_params_fn(
        current_step: int,
        make_policy: Callable[..., Any],
        params: Any,
    ) -> None:
        nonlocal jit_eval_fn, consecutive_solved, latest_make_policy, latest_params
        nonlocal best_params, best_score, best_step
        latest_make_policy = make_policy
        latest_params = params

        if jit_eval_fn is None:
            jit_eval_fn = _build_jit_evaluator(
                env=eval_env,
                make_inference_fn=make_policy,
                num_episodes=eval_num_episodes,
                episode_length=episode_length,
                sustained_steps=sustained_steps,
            )

        raw_metrics = jit_eval_fn(params, eval_rng)
        elapsed = time.time() - start_time

        row: Dict[str, Any] = {
            "step": int(current_step),
            "elapsed_sec": float(elapsed),
            "eval_reward": float(raw_metrics["eval_reward"]),
            "episode_success_rate": float(raw_metrics["episode_success_rate"]),
            "any_step_success_rate": float(raw_metrics["any_step_success_rate"]),
            "step_success_frac": float(raw_metrics["step_success_frac"]),
            "mean_final_kp_dist_m": float(raw_metrics["mean_final_kp_dist_m"]),
            "median_final_kp_dist_m": float(raw_metrics["median_final_kp_dist_m"]),
            "mean_final_ee_dist_m": float(raw_metrics["mean_final_ee_dist_m"]),
        }
        history.append(row)
        if logger is not None:
            logger.append_history(row)

        score = (row["episode_success_rate"], row["eval_reward"])
        if score > best_score:
            best_score = score
            best_step = int(current_step)
            best_params = jax.device_get(params)

        while pending_snapshots and int(current_step) >= pending_snapshots[0]:
            snap = pending_snapshots.pop(0)
            _save_snapshot(snap, params)

        print(
            f"[{elapsed:6.1f}s] {task_name} s{seed} step={int(current_step):>9,d} | "
            f"rew={row['eval_reward']:7.2f} | "
            f"ep_succ={row['episode_success_rate']:5.1%} | "
            f"any={row['any_step_success_rate']:5.1%} | "
            f"kp={row['mean_final_kp_dist_m']*100:5.2f}cm | "
            f"ee={row['mean_final_ee_dist_m']*100:5.2f}cm",
            flush=True,
        )

        if early_stop_threshold is not None:
            if row["episode_success_rate"] >= float(early_stop_threshold):
                consecutive_solved += 1
            else:
                consecutive_solved = 0
            if consecutive_solved >= int(early_stop_consecutive):
                print(
                    f"[EarlyStop] {task_name} seed={seed} sustained "
                    f"episode_success_rate >= {float(early_stop_threshold):.1%} "
                    f"for {consecutive_solved} consecutive evals at step={int(current_step):,d}.",
                    flush=True,
                )
                raise _EarlyStopTriggered()

    restore_kwargs: Dict[str, Any] = {}
    if loaded_params is not None:
        restore_kwargs["restore_params"] = loaded_params
        restore_kwargs["restore_value_fn"] = bool(restore_value_fn)

    status = "completed"
    try:
        make_inference_fn, params, final_metrics = ppo.train(
            environment=env,
            eval_env=None,
            wrap_env_fn=wrapper.wrap_for_brax_training,
            num_timesteps=num_timesteps,
            num_evals=num_evals,
            run_evals=False,
            reward_scaling=1.0,
            episode_length=episode_length,
            normalize_observations=True,
            action_repeat=1,
            unroll_length=unroll_length,
            num_minibatches=num_minibatches,
            num_updates_per_batch=num_updates_per_batch,
            discounting=discounting,
            learning_rate=learning_rate,
            entropy_cost=entropy_cost,
            max_grad_norm=max_grad_norm,
            num_envs=num_envs,
            batch_size=batch_size,
            network_factory=network_factory,
            policy_params_fn=policy_params_fn,
            seed=seed,
            **restore_kwargs,
        )
    except _EarlyStopTriggered:
        make_inference_fn = latest_make_policy
        params = latest_params
        final_metrics = {}
        status = "early_stopped"

    calibration_summary = compute_calibration_summary(
        history=history,
        budget_steps=num_timesteps,
        status=status,
    )
    summary_payload: Dict[str, Any] = {
        "task_name": task_name,
        "skill_family": skill_family,
        "num_entities": num_entities,
        "seed": int(seed),
        "best_step": int(best_step),
        "best_success_rate": float(best_score[0]) if best_params is not None else 0.0,
        **calibration_summary,
    }
    if restore_params_path is not None:
        summary_payload["restore_params_path"] = str(restore_params_path)
        summary_payload["restore_value_fn"] = bool(restore_value_fn)
    if source_condition is not None:
        summary_payload["source_condition"] = str(source_condition)
    if pretrain_seed is not None:
        summary_payload["pretrain_seed"] = int(pretrain_seed)

    # Final deterministic evaluation (reuses compiled evaluator if available).
    if jit_eval_fn is not None and params is not None:
        final_raw = jit_eval_fn(params, eval_rng)
        final_vals = {k: float(v) for k, v in final_raw.items()}
        eval_summary: Dict[str, Any] = {
            "num_episodes": int(eval_num_episodes),
            "sustained_steps": int(sustained_steps),
            "eval_reward": final_vals["eval_reward"],
            "episode_success_rate": final_vals["episode_success_rate"],
            "any_step_success_rate": final_vals["any_step_success_rate"],
            "step_success_frac": final_vals["step_success_frac"],
            "mean_final_kp_dist_m": final_vals["mean_final_kp_dist_m"],
            "median_final_kp_dist_m": final_vals["median_final_kp_dist_m"],
            "mean_final_ee_dist_m": final_vals["mean_final_ee_dist_m"],
            "mean_episode_reward": final_vals["eval_reward"],
            "final_step_success_rate": final_vals["final_step_success_rate"],
            "sustained_last10_success_rate": final_vals["sustained_last10_success_rate"],
            "mean_final_keypoint_dist_m": final_vals["mean_final_kp_dist_m"],
        }
    else:
        eval_summary = evaluate_policy_rollouts(
            env=eval_env,
            make_inference_fn=make_inference_fn,
            params=params,
            num_episodes=eval_num_episodes,
            episode_length=episode_length,
            seed=int(seed) + 1000,
            sustained_steps=sustained_steps,
        )

    difficulty_summary = compute_difficulty_summary(
        history=history,
        episode_length=episode_length,
        budget_steps=num_timesteps,
        status=status,
    )

    result = {
        "task_name": task_name,
        "skill_family": skill_family,
        "num_entities": num_entities,
        "seed": int(seed),
        "status": status,
        "num_timesteps": int(num_timesteps),
        "num_envs": int(num_envs),
        "episode_length": int(episode_length),
        "summary": summary_payload,
        "difficulty_summary": difficulty_summary,
        "eval_summary": eval_summary,
        "history": history,
    }

    if logger is not None:
        # Fill any remaining snapshots (e.g., if early-stopped before 20M/40M).
        if params is not None:
            while pending_snapshots:
                _save_snapshot(pending_snapshots.pop(0), params)
        logger.save_params(params)
        if best_params is not None:
            logger.save_best_params(best_params)
        logger.write_summary(summary_payload)
        print(f"Saved calibration artifacts to {logger.run_dir}", flush=True)

        if save_video:
            try:
                import mediapy as media

                render_params = best_params if best_params is not None else params
                frames, video_stats = render_rollout_frames(
                    env=eval_env,
                    make_inference_fn=make_inference_fn,
                    params=render_params,
                    episode_length=episode_length,
                    seed=int(seed),
                    height=video_height,
                    width=video_width,
                    render_stride=video_stride,
                )
                stride = max(1, int(video_stride))
                fps = max(1, int(round(30.0 / stride)))
                try:
                    dt = float(eval_env.dt)
                    if dt > 0:
                        fps = max(1, int(round(1.0 / (dt * stride))))
                except Exception:
                    fps = max(1, int(round(30.0 / stride)))
                video_path = logger.run_dir / "rollout.mp4"
                media.write_video(str(video_path), frames, fps=fps)
                filmstrip_path = logger.run_dir / "rollout_keyframes.png"
                save_rollout_filmstrip(
                    frames,
                    filmstrip_path,
                    title=f"{task_name} (seed {seed}, best@{best_step/1e6:.1f}M)",
                )
                print(
                    f"Saved rollout video ({video_width}x{video_height}@{fps}fps, stride={stride}) "
                    f"& keyframe strip to {logger.run_dir} "
                    f"(reward={video_stats['episode_reward']:.2f}, "
                    f"final_success={video_stats['final_success']:.0f})",
                    flush=True,
                )
            except Exception as exc:
                print(
                    f"[WARN] Failed to render/save rollout video for "
                    f"{task_name} seed={seed}: {exc}",
                    flush=True,
                )

    if phase_dir is not None:
        rebuild_phase1_tables(Path(phase_dir))

    return {
        "result": result,
        "env": eval_env,
        "make_inference_fn": make_inference_fn,
        "params": params,
        "final_metrics": final_metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train baseline PPO on a Method A task.")
    parser.add_argument("--task", type=str, default="PushCubeShort")
    parser.add_argument("--num_timesteps", type=int, default=40_000_000)
    parser.add_argument("--num_envs", type=int, default=512)
    parser.add_argument("--episode_length", type=int, default=500)
    parser.add_argument("--num_evals", type=int, default=40)
    parser.add_argument("--learning_rate", type=float, default=4e-4)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--num_minibatches", type=int, default=8)
    parser.add_argument("--num_updates_per_batch", type=int, default=6)
    parser.add_argument("--unroll_length", type=int, default=10)
    parser.add_argument("--discounting", type=float, default=0.99)
    parser.add_argument("--entropy_cost", type=float, default=5e-3)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--phase_dir", type=str, default=None)
    parser.add_argument("--impl", type=str, default="auto")
    parser.add_argument("--eval_num_episodes", type=int, default=64)
    parser.add_argument("--sustained_steps", type=int, default=5)
    parser.add_argument("--early_stop_threshold", type=float, default=0.95)
    parser.add_argument("--early_stop_consecutive", type=int, default=3)
    parser.add_argument("--jax_cache_dir", type=str, default=None)
    parser.add_argument("--save_video", action="store_true")
    parser.add_argument("--restore_params_path", type=str, default=None)
    parser.add_argument("--restore_value_fn", action="store_true")
    parser.add_argument("--source_condition", type=str, default=None)
    parser.add_argument("--pretrain_seed", type=int, default=None)
    parser.add_argument("--snapshot_steps", type=int, nargs="*", default=None)
    args = parser.parse_args()

    output_dir = args.output_dir
    if output_dir is None and args.phase_dir is None:
        output_dir = f"runs/{args.task.lower()}"

    early_stop_threshold: Optional[float] = (
        None if args.early_stop_threshold < 0.0 else args.early_stop_threshold
    )

    out = train_baseline(
        task_name=args.task,
        num_timesteps=args.num_timesteps,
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
        seed=args.seed,
        output_dir=output_dir,
        impl=args.impl,
        eval_num_episodes=args.eval_num_episodes,
        sustained_steps=args.sustained_steps,
        early_stop_threshold=early_stop_threshold,
        early_stop_consecutive=args.early_stop_consecutive,
        jax_cache_dir=args.jax_cache_dir,
        save_video=args.save_video,
        phase_dir=args.phase_dir,
        restore_params_path=args.restore_params_path,
        restore_value_fn=args.restore_value_fn,
        source_condition=args.source_condition,
        pretrain_seed=args.pretrain_seed,
        snapshot_steps=args.snapshot_steps,
    )
    print("\n=== Post-Training Evaluation ===")
    print(json.dumps(out["result"]["eval_summary"], indent=2))
    print("\n=== Calibration Summary ===")
    print(json.dumps(out["result"]["summary"], indent=2))


if __name__ == "__main__":
    main()
