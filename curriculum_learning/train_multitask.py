"""Multi-Task Brax PPO Pretraining Trainer for Phase 2.

Trains a single shared policy/value network (`(256, 256, 256)` MLPs + shared
`RunningStatisticsState` obs normalizer, 155-D unified obs, 8-D Panda action)
simultaneously across a pool of K=6 MuJoCo MJX manipulation tasks using Brax's
exact `ppo_networks.make_ppo_networks` and `ppo_losses.compute_ppo_loss`.

Checkpoints (`params.pkl`, `best_params.pkl`, `ckpt_*M.pkl`) use the exact Brax
tuple `(normalizer_params, policy_params, value_params)` so they load directly
into `train_baseline.py` / `eval_transfer.py` for zero-shot or fine-tuning eval.

Supports both static pools (`easy`, `medium`, `hard`, `ultra_hard`, `uniform`)
and staged replay curricula (`curriculum`: Easy -> Medium -> Hard) under
strictly matched total environment steps and batch sizes.
"""

from __future__ import annotations

import argparse
import csv
import functools
import json
import os
import pickle
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from curriculum_learning.phase2_splits import (
    CURRICULUM_STAGES,
    PRETRAIN_POOLS,
    get_pretrain_tasks,
    validate_splits,
)
from curriculum_learning.train_baseline import (
    _build_jit_evaluator,
    _ensure_brax_jax_compat,
    _make_task_safe,
)


def _allocate_envs_for_weights(
    weights: Dict[str, float],
    total_envs: int,
    alignment: int = 32,
) -> Dict[str, int]:
    """Allocate integer parallel env counts summing to `total_envs`."""
    if total_envs <= 0:
        raise ValueError(f"total_envs must be positive, got {total_envs}")
    tasks = list(weights.keys())
    raw = {t: max(1, int(round(weights[t] * total_envs))) for t in tasks}

    # Snap to `alignment` when total_envs is large enough (GPU runs), else exact.
    if total_envs >= alignment * len(tasks):
        counts = {
            t: max(alignment, int(round((weights[t] * total_envs) / alignment)) * alignment)
            for t in tasks
        }
        diff = total_envs - sum(counts.values())
        # Adjust the largest-weight tasks by `alignment` steps until exact match.
        order = sorted(tasks, key=lambda t: weights[t], reverse=True)
        idx = 0
        while diff != 0:
            t = order[idx % len(order)]
            step = alignment if diff > 0 else -alignment
            if counts[t] + step >= alignment:
                counts[t] += step
                diff -= step
            idx += 1
        return counts

    # Small CPU smoke-test path
    diff = total_envs - sum(raw.values())
    order = sorted(tasks, key=lambda t: weights[t], reverse=True)
    idx = 0
    while diff != 0:
        t = order[idx % len(order)]
        step = 1 if diff > 0 else -1
        if raw[t] + step >= 1:
            raw[t] += step
            diff -= step
        idx += 1
    return raw


def _build_stage_schedule(
    condition: str,
    tasks: Sequence[str],
    total_timesteps: int,
) -> List[Tuple[int, Dict[str, float]]]:
    """Return list of `(stage_end_step, {task_name: weight})` tuples."""
    if condition == "curriculum":
        n_stages = len(CURRICULUM_STAGES)
        stages = []
        for i, stage_weights in enumerate(CURRICULUM_STAGES):
            end_step = (
                total_timesteps
                if i == n_stages - 1
                else int(round(total_timesteps * (i + 1) / n_stages))
            )
            stages.append((end_step, dict(stage_weights)))
        return stages

    # Static simultaneous multi-task pool: equal weight across all K tasks.
    equal_w = 1.0 / len(tasks)
    return [(total_timesteps, {t: equal_w for t in tasks})]


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _save_pickle_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
    os.replace(tmp, path)


def train_multitask(
    condition: str = "easy",
    seed: int = 0,
    total_timesteps: int = 120_000_000,
    total_envs: int = 2304,
    episode_length: int = 500,
    unroll_length: int = 10,
    num_minibatches: int = 8,
    num_updates_per_batch: int = 6,
    learning_rate: float = 4e-4,
    entropy_cost: float = 5e-3,
    discounting: float = 0.99,
    gae_lambda: float = 0.95,
    clipping_epsilon: float = 0.3,
    max_grad_norm: float = 1.0,
    num_evals: int = 24,
    eval_num_episodes: int = 32,
    sustained_steps: int = 5,
    impl: str = "auto",
    output_dir: Optional[str] = None,
    jax_cache_dir: Optional[str] = None,
    tasks_override: Optional[Sequence[str]] = None,
    snapshot_steps: Optional[Sequence[int]] = (40_000_000, 80_000_000, 120_000_000),
) -> Dict[str, Any]:
    """Run matched-compute simultaneous multi-task Brax PPO pretraining."""
    import jax
    import jax.numpy as jnp
    import optax

    if jax_cache_dir is not None:
        cache_path = Path(jax_cache_dir)
        cache_path.mkdir(parents=True, exist_ok=True)
        jax.config.update("jax_compilation_cache_dir", str(cache_path))

    _ensure_brax_jax_compat()

    # Explicitly initialize Warp before building multiple MJX scenes to avoid
    # lazy-init `Warp error: unknown stream` inside XLA FFI CUDA graph capture.
    if impl != "jax":
        try:
            import warp as wp  # type: ignore

            wp.init()
        except Exception:
            pass

    from brax.training import types as brax_types
    from brax.training.acme import running_statistics, specs
    from brax.training.agents.ppo import losses as ppo_losses
    from brax.training.agents.ppo import networks as ppo_networks
    from mujoco_playground import wrapper

    if tasks_override is not None:
        pool_tasks = list(tasks_override)
    else:
        validate_splits()
        pool_tasks = get_pretrain_tasks(condition)

    if total_envs % num_minibatches != 0:
        raise ValueError(
            f"total_envs ({total_envs}) must be divisible by num_minibatches ({num_minibatches})."
        )

    stages = _build_stage_schedule(condition, pool_tasks, total_timesteps)

    out_path: Optional[Path] = Path(output_dir) if output_dir is not None else None
    history_csv_path: Optional[Path] = None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)
        history_csv_path = out_path / "history.csv"
        if history_csv_path.exists():
            history_csv_path.unlink()
        _atomic_write_json(
            out_path / "config.json",
            {
                "condition": condition,
                "tasks": pool_tasks,
                "stages": [{"end_step": s, "weights": w} for s, w in stages],
                "seed": int(seed),
                "total_timesteps": int(total_timesteps),
                "total_envs": int(total_envs),
                "episode_length": int(episode_length),
                "unroll_length": int(unroll_length),
                "num_minibatches": int(num_minibatches),
                "num_updates_per_batch": int(num_updates_per_batch),
                "learning_rate": float(learning_rate),
                "entropy_cost": float(entropy_cost),
                "discounting": float(discounting),
                "gae_lambda": float(gae_lambda),
                "clipping_epsilon": float(clipping_epsilon),
                "max_grad_norm": float(max_grad_norm),
                "num_evals": int(num_evals),
                "eval_num_episodes": int(eval_num_episodes),
                "sustained_steps": int(sustained_steps),
                "impl": str(impl),
            },
        )

    # Probe obs/action dimensions from first task.
    eval_naconmax = max(4 * 1024, 32 * int(eval_num_episodes))
    eval_envs: Dict[str, Any] = {
        t: _make_task_safe(t, impl=impl, naconmax=eval_naconmax, naccdmax=eval_naconmax)
        for t in pool_tasks
    }
    first_env = eval_envs[pool_tasks[0]]
    obs_size = int(first_env.observation_size)
    action_size = int(first_env.action_size)

    # Build exact same Brax PPO networks & optimizer as train_baseline.py.
    ppo_network = ppo_networks.make_ppo_networks(
        observation_size=obs_size,
        action_size=action_size,
        preprocess_observations_fn=running_statistics.normalize,
        policy_hidden_layer_sizes=(256, 256, 256),
        value_hidden_layer_sizes=(256, 256, 256),
    )
    make_policy = ppo_networks.make_inference_fn(ppo_network)

    optimizer = optax.chain(
        optax.clip_by_global_norm(max_grad_norm),
        optax.adam(learning_rate=learning_rate),
    )

    key = jax.random.PRNGKey(int(seed))
    key, init_policy_key, init_value_key = jax.random.split(key, 3)

    normalizer_params = running_statistics.init_state(
        specs.Array((obs_size,), jnp.float32)
    )
    net_params = ppo_losses.PPONetworkParams(
        policy=ppo_network.policy_network.init(init_policy_key),
        value=ppo_network.value_network.init(init_value_key),
    )
    opt_state = optimizer.init(net_params)

    loss_fn = functools.partial(
        ppo_losses.compute_ppo_loss,
        ppo_network=ppo_network,
        entropy_cost=entropy_cost,
        discounting=discounting,
        reward_scaling=1.0,
        gae_lambda=gae_lambda,
        clipping_epsilon=clipping_epsilon,
        normalize_advantage=True,
    )
    grad_fn = jax.value_and_grad(loss_fn, has_aux=True)

    @jax.jit
    def ppo_update_step(
        net_params_in: Any,
        opt_state_in: Any,
        normalizer_params_in: Any,
        transitions_bt: Any,
        rng_in: jax.Array,
    ) -> Tuple[Any, Any, Any, Dict[str, jax.Array]]:
        """Update shared normalizer and run `num_updates_per_batch` PPO epochs."""
        # Update shared obs normalizer with the combined multi-task batch [B, T, D].
        new_norm = running_statistics.update(
            normalizer_params_in,
            transitions_bt.observation,
        )

        def epoch_step(carry, _):
            p, os_, r = carry
            r, perm_key, mb_key = jax.random.split(r, 3)
            perm = jax.random.permutation(perm_key, total_envs)
            shuffled = jax.tree_util.tree_map(lambda x: x[perm], transitions_bt)
            # Reshape [B, T, ...] -> [num_minibatches, B // num_minibatches, T, ...]
            mb_data = jax.tree_util.tree_map(
                lambda x: jnp.reshape(x, (num_minibatches, -1) + x.shape[1:]),
                shuffled,
            )
            mb_keys = jax.random.split(mb_key, num_minibatches)

            def mb_step(mb_carry, xs):
                p_mb, os_mb = mb_carry
                batch_mb, key_mb = xs
                (loss, metrics), grads = grad_fn(p_mb, new_norm, batch_mb, key_mb)
                updates, os_next = optimizer.update(grads, os_mb, p_mb)
                p_next = optax.apply_updates(p_mb, updates)
                return (p_next, os_next), metrics

            (p_out, os_out), mb_metrics = jax.lax.scan(
                mb_step, (p, os_), (mb_data, mb_keys)
            )
            return (p_out, os_out, r), mb_metrics

        (final_p, final_os, _), all_metrics = jax.lax.scan(
            epoch_step,
            (net_params_in, opt_state_in, rng_in),
            None,
            length=num_updates_per_batch,
        )
        mean_metrics = jax.tree_util.tree_map(jnp.mean, all_metrics)
        return final_p, final_os, new_norm, mean_metrics

    def _build_task_rollout_fn(task_name: str, n_envs: int):
        naconmax = max(8 * 1024, 24 * int(n_envs))
        raw_env = _make_task_safe(
            task_name, impl=impl, naconmax=naconmax, naccdmax=naconmax
        )
        wrapped_env = wrapper.wrap_for_brax_training(
            raw_env,
            episode_length=episode_length,
            action_repeat=1,
        )
        # wrap_for_brax_training already includes VmapWrapper (batched reset/step).
        vmap_reset = jax.jit(wrapped_env.reset)
        vmap_step = wrapped_env.step

        @jax.jit
        def rollout_unroll(
            env_state: Any,
            policy_params_tuple: Any,
            rng_in: jax.Array,
        ) -> Tuple[Any, Any]:
            policy_fn = make_policy(policy_params_tuple, deterministic=False)

            def one_step(carry, _):
                st, r = carry
                r, act_key = jax.random.split(r)
                act_keys = jax.random.split(act_key, n_envs)
                actions, policy_extras = jax.vmap(policy_fn)(st.obs, act_keys)
                next_st = vmap_step(st, actions)
                trunc = next_st.info.get(
                    "truncation", jnp.zeros_like(next_st.done)
                )
                transition = brax_types.Transition(
                    observation=st.obs,
                    action=actions,
                    reward=next_st.reward,
                    discount=1.0 - next_st.done,
                    next_observation=next_st.obs,
                    extras={
                        "policy_extras": policy_extras,
                        "state_extras": {"truncation": trunc},
                    },
                )
                return (next_st, r), transition

            (final_st, _), traj_tb = jax.lax.scan(
                one_step, (env_state, rng_in), None, length=unroll_length
            )
            # Transpose [T, B, ...] -> [B, T, ...] as expected by compute_ppo_loss.
            traj_bt = jax.tree_util.tree_map(lambda x: jnp.swapaxes(x, 0, 1), traj_tb)
            return final_st, traj_bt

        return vmap_reset, rollout_unroll

    # Build deterministic JIT evaluators once for all 6 tasks in the pool.
    eval_fns: Dict[str, Any] = {
        t: _build_jit_evaluator(
            env=eval_envs[t],
            make_inference_fn=make_policy,
            num_episodes=eval_num_episodes,
            episode_length=episode_length,
            sustained_steps=sustained_steps,
        )
        for t in pool_tasks
    }
    eval_rng = jax.random.PRNGKey(int(seed) + 1000)

    history: List[Dict[str, Any]] = []
    history_fields = [
        "step",
        "stage",
        "elapsed_sec",
        "mean_success_rate",
        "mean_eval_reward",
        "mean_kp_dist_m",
    ] + [f"succ_{t}" for t in pool_tasks]

    best_params: Any = None
    best_score: Tuple[float, float] = (-1.0, -float("inf"))
    best_step: int = 0
    start_time = time.time()

    def run_eval(step_now: int, stage_idx: int) -> Dict[str, Any]:
        nonlocal best_params, best_score, best_step
        params_tuple = (normalizer_params, net_params.policy, net_params.value)
        per_task_succ: Dict[str, float] = {}
        per_task_rew: List[float] = []
        per_task_kp: List[float] = []
        for t in pool_tasks:
            m = jax.block_until_ready(eval_fns[t](params_tuple, eval_rng))
            per_task_succ[t] = float(m["episode_success_rate"])
            per_task_rew.append(float(m["eval_reward"]))
            per_task_kp.append(float(m["mean_final_kp_dist_m"]))

        mean_succ = sum(per_task_succ.values()) / len(pool_tasks)
        mean_rew = sum(per_task_rew) / len(pool_tasks)
        mean_kp = sum(per_task_kp) / len(pool_tasks)
        elapsed = time.time() - start_time

        row: Dict[str, Any] = {
            "step": int(step_now),
            "stage": int(stage_idx),
            "elapsed_sec": float(elapsed),
            "mean_success_rate": float(mean_succ),
            "mean_eval_reward": float(mean_rew),
            "mean_kp_dist_m": float(mean_kp),
        }
        for t in pool_tasks:
            row[f"succ_{t}"] = float(per_task_succ[t])

        history.append(row)
        if history_csv_path is not None:
            write_header = not history_csv_path.exists()
            with open(history_csv_path, "a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=history_fields)
                if write_header:
                    w.writeheader()
                w.writerow(row)

        score = (mean_succ, mean_rew)
        if score > best_score:
            best_score = score
            best_step = int(step_now)
            best_params = jax.device_get(params_tuple)
            if out_path is not None:
                _save_pickle_atomic(out_path / "best_params.pkl", best_params)

        per_str = " ".join(f"{t[:10]}={per_task_succ[t]:.0%}" for t in pool_tasks)
        print(
            f"[{elapsed:6.1f}s] {condition} s{seed} stg={stage_idx} step={step_now:>10,d} | "
            f"mean_succ={mean_succ:5.1%} | rew={mean_rew:6.1f} | kp={mean_kp*100:5.2f}cm | {per_str}",
            flush=True,
        )
        return row

    steps_per_iter = int(total_envs) * int(unroll_length)
    eval_interval = max(steps_per_iter, int(total_timesteps // max(1, num_evals)))
    next_eval_step = eval_interval
    pending_snapshots = sorted(int(s) for s in (snapshot_steps or ()) if 0 < int(s) <= total_timesteps)
    saved_snapshots: List[int] = []

    current_step = 0
    run_eval(0, 0)

    for stage_idx, (stage_end_step, stage_weights) in enumerate(stages):
        alloc = _allocate_envs_for_weights(stage_weights, total_envs)
        print(
            f"[Stage {stage_idx}] target_end={stage_end_step:,d} | env_alloc={alloc}",
            flush=True,
        )

        # Build & reset active task environments for this stage.
        task_rollouts: List[Tuple[str, Any, Any]] = []
        for t, n_e in alloc.items():
            vmap_reset, rollout_fn = _build_task_rollout_fn(t, n_e)
            key, reset_key = jax.random.split(key)
            reset_keys = jax.random.split(reset_key, n_e)
            st = vmap_reset(reset_keys)
            task_rollouts.append((t, st, rollout_fn))

        while current_step < stage_end_step:
            policy_tuple = (normalizer_params, net_params.policy, net_params.value)
            trajs = []
            new_task_rollouts = []
            for t, st, rollout_fn in task_rollouts:
                key, roll_key = jax.random.split(key)
                next_st, traj_bt = rollout_fn(st, policy_tuple, roll_key)
                trajs.append(traj_bt)
                new_task_rollouts.append((t, next_st, rollout_fn))
            task_rollouts = new_task_rollouts

            # Concatenate all active task rollouts along the batch axis [total_envs, T, ...].
            combined_traj = jax.tree_util.tree_map(
                lambda *xs: jnp.concatenate(xs, axis=0), *trajs
            )

            key, upd_key = jax.random.split(key)
            net_params, opt_state, normalizer_params, _ = ppo_update_step(
                net_params, opt_state, normalizer_params, combined_traj, upd_key
            )
            current_step += steps_per_iter

            # Save any scheduled step snapshots.
            while pending_snapshots and current_step >= pending_snapshots[0]:
                snap = pending_snapshots.pop(0)
                if out_path is not None:
                    snap_m = snap // 1_000_000
                    snap_name = f"ckpt_{snap_m}M.pkl" if snap >= 1_000_000 else f"ckpt_{snap}.pkl"
                    snap_params = jax.device_get(
                        (normalizer_params, net_params.policy, net_params.value)
                    )
                    _save_pickle_atomic(out_path / snap_name, snap_params)
                    saved_snapshots.append(snap)

            if current_step >= next_eval_step and current_step < total_timesteps:
                run_eval(current_step, stage_idx)
                while next_eval_step <= current_step:
                    next_eval_step += eval_interval

        # Release stage rollout states before next stage to free GPU memory.
        del task_rollouts

    # Final evaluation & checkpoint save.
    final_row = run_eval(current_step, len(stages) - 1)
    final_params = jax.device_get((normalizer_params, net_params.policy, net_params.value))
    if out_path is not None:
        _save_pickle_atomic(out_path / "params.pkl", final_params)

    summary = {
        "condition": condition,
        "tasks": pool_tasks,
        "seed": int(seed),
        "status": "completed",
        "budget_steps": int(total_timesteps),
        "actual_steps": int(current_step),
        "total_envs": int(total_envs),
        "n_evals": len(history),
        "total_elapsed_sec": float(time.time() - start_time),
        "best_step": int(best_step),
        "best_mean_success_rate": float(best_score[0]),
        "final_mean_success_rate": float(final_row["mean_success_rate"]),
        "final_mean_eval_reward": float(final_row["mean_eval_reward"]),
        "final_mean_kp_dist_m": float(final_row["mean_kp_dist_m"]),
        "final_per_task_success": {t: float(final_row[f"succ_{t}"]) for t in pool_tasks},
        "saved_snapshots": saved_snapshots,
    }
    if out_path is not None:
        _atomic_write_json(out_path / "summary.json", summary)

    print("\n=== Pretraining Summary ===")
    print(json.dumps(summary, indent=2), flush=True)
    return {"params": final_params, "best_params": best_params, "summary": summary, "history": history}


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 Multi-Task PPO Pretraining.")
    parser.add_argument(
        "--condition",
        type=str,
        required=True,
        choices=sorted(PRETRAIN_POOLS.keys()),
        help="Pretraining difficulty condition.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--total_timesteps", type=int, default=120_000_000)
    parser.add_argument("--total_envs", type=int, default=2304)
    parser.add_argument("--episode_length", type=int, default=500)
    parser.add_argument("--unroll_length", type=int, default=10)
    parser.add_argument("--num_minibatches", type=int, default=8)
    parser.add_argument("--num_updates_per_batch", type=int, default=6)
    parser.add_argument("--learning_rate", type=float, default=4e-4)
    parser.add_argument("--entropy_cost", type=float, default=5e-3)
    parser.add_argument("--discounting", type=float, default=0.99)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--num_evals", type=int, default=24)
    parser.add_argument("--eval_num_episodes", type=int, default=32)
    parser.add_argument("--impl", type=str, default="auto", choices=["auto", "jax", "warp"])
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--jax_cache_dir", type=str, default=None)
    args = parser.parse_args()

    train_multitask(
        condition=args.condition,
        seed=args.seed,
        total_timesteps=args.total_timesteps,
        total_envs=args.total_envs,
        episode_length=args.episode_length,
        unroll_length=args.unroll_length,
        num_minibatches=args.num_minibatches,
        num_updates_per_batch=args.num_updates_per_batch,
        learning_rate=args.learning_rate,
        entropy_cost=args.entropy_cost,
        discounting=args.discounting,
        max_grad_norm=args.max_grad_norm,
        num_evals=args.num_evals,
        eval_num_episodes=args.eval_num_episodes,
        impl=args.impl,
        output_dir=args.output_dir,
        jax_cache_dir=args.jax_cache_dir,
    )


if __name__ == "__main__":
    main()
