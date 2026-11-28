"""Baseline Brax PPO trainer and empirical difficulty evaluator for Method A tasks.

Intended to run on GPU (e.g., Google Colab Pro L4/A100/T4) with MuJoCo MJX.

Example:
    python -m curriculum_learning.train_baseline \
        --task PushCubeShort \
        --num_timesteps 5000000 \
        --num_envs 1024 \
        --seed 0 \
        --output_dir runs/push_cube_short
"""

from __future__ import annotations

import argparse
import functools
import json
import pickle
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def compute_difficulty_summary(
    history: List[Dict[str, float]],
    episode_length: int,
) -> Dict[str, Optional[float]]:
    """Compute standardized empirical difficulty metrics from eval history.

    Brax's EvalWrapper logs `eval/episode_success` as the sum of binary success
    across the episode, so dividing by `episode_length` gives the fraction of
    episode steps spent in the solved state.
    """
    if not history:
        return {
            "final_success_frac": 0.0,
            "max_success_frac": 0.0,
            "steps_to_50pct": None,
            "steps_to_80pct": None,
            "success_auc": 0.0,
        }

    steps = np.array([row["steps"] for row in history], dtype=np.float64)
    succ_frac = np.array(
        [row["eval_success_sum"] / float(episode_length) for row in history],
        dtype=np.float64,
    )

    def _first_step_above(threshold: float) -> Optional[float]:
        hits = np.where(succ_frac >= threshold)[0]
        return float(steps[hits[0]]) if len(hits) > 0 else None

    if len(steps) > 1 and steps[-1] > steps[0]:
        auc = float(np.trapezoid(succ_frac, steps) / (steps[-1] - steps[0]))
    else:
        auc = float(succ_frac[-1])

    return {
        "final_success_frac": float(np.mean(succ_frac[-3:])),
        "max_success_frac": float(np.max(succ_frac)),
        "steps_to_50pct": _first_step_above(0.50),
        "steps_to_80pct": _first_step_above(0.80),
        "success_auc": auc,
    }


def evaluate_policy_rollouts(
    env: Any,
    make_inference_fn: Any,
    params: Any,
    num_episodes: int = 64,
    episode_length: int = 150,
    seed: int = 42,
) -> Dict[str, float]:
    """Run clean parallel deterministic evaluation rollouts on GPU."""
    import jax
    import jax.numpy as jnp

    inference_fn = make_inference_fn(params, deterministic=True)
    jit_reset = jax.jit(jax.vmap(env.reset))
    jit_step = jax.jit(jax.vmap(env.step))
    jit_act = jax.jit(jax.vmap(inference_fn))

    rng = jax.random.PRNGKey(seed)
    reset_keys = jax.random.split(rng, num_episodes)
    state = jit_reset(reset_keys)

    total_reward = jnp.zeros((num_episodes,), dtype=jnp.float32)
    any_success = jnp.zeros((num_episodes,), dtype=jnp.float32)
    last_10_success = jnp.zeros((num_episodes,), dtype=jnp.float32)

    for step_idx in range(episode_length):
        rng, act_rng = jax.random.split(rng)
        act_keys = jax.random.split(act_rng, num_episodes)
        action, _ = jit_act(state.obs, act_keys)
        state = jit_step(state, action)

        step_success = state.metrics["success"]
        total_reward = total_reward + state.reward
        any_success = jnp.maximum(any_success, step_success)
        if step_idx >= episode_length - 10:
            last_10_success = last_10_success + step_success / 10.0

    final_success = state.metrics["success"]
    final_kp_dist = state.metrics["keypoint_dist"]

    return {
        "num_episodes": int(num_episodes),
        "mean_episode_reward": float(jnp.mean(total_reward)),
        "final_step_success_rate": float(jnp.mean(final_success)),
        "sustained_last10_success_rate": float(jnp.mean(last_10_success)),
        "any_step_success_rate": float(jnp.mean(any_success)),
        "mean_final_keypoint_dist_m": float(jnp.mean(final_kp_dist)),
    }


def render_rollout_frames(
    env: Any,
    make_inference_fn: Any,
    params: Any,
    episode_length: int = 150,
    seed: int = 0,
    camera: Optional[str] = None,
    height: int = 480,
    width: int = 640,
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

    render_kwargs: Dict[str, Any] = {"height": height, "width": width}
    if camera is not None:
        render_kwargs["camera"] = camera
    frames = env.render(trajectory, **render_kwargs)
    stats = {
        "episode_reward": total_reward,
        "final_success": float(state.metrics["success"]),
        "final_keypoint_dist_m": float(state.metrics["keypoint_dist"]),
    }
    return frames, stats


def _ensure_brax_jax_compat() -> None:
    """Restore jax.device_put_replicated shim for Brax 0.14 on JAX >= 0.11."""
    import jax
    import jax.numpy as jnp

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


def train_baseline(
    task_name: str = "PushCubeShort",
    num_timesteps: int = 5_000_000,
    num_envs: int = 1024,
    episode_length: int = 150,
    num_evals: int = 20,
    learning_rate: float = 3e-4,
    batch_size: int = 512,
    num_minibatches: int = 8,
    num_updates_per_batch: int = 8,
    unroll_length: int = 10,
    discounting: float = 0.97,
    entropy_cost: float = 1e-2,
    seed: int = 0,
    output_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Train a baseline Brax PPO policy on a Method A task and evaluate it."""
    _ensure_brax_jax_compat()

    from brax.training.agents.ppo import networks as ppo_networks
    from brax.training.agents.ppo import train as ppo
    from mujoco_playground import wrapper

    from curriculum_learning.tasks import make_task

    env = make_task(task_name)
    eval_env = make_task(task_name)

    network_factory = functools.partial(
        ppo_networks.make_ppo_networks,
        policy_hidden_layer_sizes=(256, 256, 256),
        value_hidden_layer_sizes=(256, 256, 256),
    )

    history: List[Dict[str, float]] = []
    start_time = time.time()

    def progress_fn(num_steps: int, metrics: Dict[str, Any]) -> None:
        elapsed = time.time() - start_time
        row = {
            "steps": int(num_steps),
            "elapsed_sec": float(elapsed),
            "eval_reward": float(metrics.get("eval/episode_reward", 0.0)),
            "eval_success_sum": float(metrics.get("eval/episode_success", 0.0)),
            "eval_keypoint_dist_sum": float(
                metrics.get("eval/episode_keypoint_dist", 0.0)
            ),
        }
        history.append(row)
        succ_frac = row["eval_success_sum"] / float(episode_length)
        mean_kp = row["eval_keypoint_dist_sum"] / float(episode_length)
        print(
            f"[{elapsed:6.1f}s] step={num_steps:>9,d} | "
            f"reward={row['eval_reward']:7.2f} | "
            f"succ_frac={succ_frac:5.2%} | "
            f"mean_kp={mean_kp*100:5.2f} cm"
        )

    make_inference_fn, params, final_metrics = ppo.train(
        environment=env,
        eval_env=eval_env,
        wrap_env_fn=wrapper.wrap_for_brax_training,
        num_timesteps=num_timesteps,
        num_evals=num_evals,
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
        num_envs=num_envs,
        batch_size=batch_size,
        network_factory=network_factory,
        progress_fn=progress_fn,
        seed=seed,
    )

    difficulty_summary = compute_difficulty_summary(history, episode_length)
    eval_summary = evaluate_policy_rollouts(
        env=eval_env,
        make_inference_fn=make_inference_fn,
        params=params,
        num_episodes=64,
        episode_length=episode_length,
        seed=seed + 1000,
    )

    result = {
        "task_name": task_name,
        "seed": seed,
        "num_timesteps": num_timesteps,
        "num_envs": num_envs,
        "episode_length": episode_length,
        "difficulty_summary": difficulty_summary,
        "eval_summary": eval_summary,
        "history": history,
    }

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        with open(out_path / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        with open(out_path / "params.pkl", "wb") as f:
            pickle.dump(params, f)
        print(f"Saved metrics and checkpoint to {out_path}")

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
    parser.add_argument("--num_timesteps", type=int, default=5_000_000)
    parser.add_argument("--num_envs", type=int, default=1024)
    parser.add_argument("--episode_length", type=int, default=150)
    parser.add_argument("--num_evals", type=int, default=20)
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output_dir", type=str, default="runs/push_cube_short")
    args = parser.parse_args()

    out = train_baseline(
        task_name=args.task,
        num_timesteps=args.num_timesteps,
        num_envs=args.num_envs,
        episode_length=args.episode_length,
        num_evals=args.num_evals,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        seed=args.seed,
        output_dir=args.output_dir,
    )
    print("\n=== Post-Training Evaluation ===")
    print(json.dumps(out["result"]["eval_summary"], indent=2))
    print("\n=== Empirical Difficulty Summary ===")
    print(json.dumps(out["result"]["difficulty_summary"], indent=2))


if __name__ == "__main__":
    main()
