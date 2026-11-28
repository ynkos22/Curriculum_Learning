"""Smoke tests for Phase 2 multi-task Brax PPO pretraining trainer."""

import json
import pickle

import jax
import jax.numpy as jnp

from curriculum_learning.train_multitask import (
    _allocate_envs_for_weights,
    _build_stage_schedule,
    train_multitask,
)


def test_env_allocation_sums_exactly():
    # Static 6-task allocation on GPU
    w6 = {f"t{i}": 1.0 / 6.0 for i in range(6)}
    alloc6 = _allocate_envs_for_weights(w6, 2304, alignment=32)
    assert sum(alloc6.values()) == 2304
    assert all(v == 384 for v in alloc6.values())

    # Curriculum stage 2 & 3 allocations
    stages = _build_stage_schedule("curriculum", [], 120_000_000)
    for _, sw in stages:
        alloc = _allocate_envs_for_weights(sw, 2304, alignment=32)
        assert sum(alloc.values()) == 2304
        assert all(v % 32 == 0 and v >= 32 for v in alloc.values())


def test_multitask_smoke_cpu(tmp_path):
    """End-to-end 2-iteration CPU smoke test verifying checkpoint compatibility."""
    out_dir = tmp_path / "easy_smoke"
    res = train_multitask(
        condition="easy",
        seed=0,
        total_timesteps=32,
        total_envs=4,
        episode_length=4,
        unroll_length=4,
        num_minibatches=2,
        num_updates_per_batch=1,
        num_evals=1,
        eval_num_episodes=2,
        sustained_steps=2,
        impl="jax",
        output_dir=str(out_dir),
        tasks_override=["PressButton", "ToggleLever"],
        snapshot_steps=(16,),
    )
    assert res["summary"]["status"] == "completed"
    assert (out_dir / "summary.json").exists()
    assert (out_dir / "config.json").exists()
    assert (out_dir / "history.csv").exists()
    assert (out_dir / "params.pkl").exists()
    assert (out_dir / "best_params.pkl").exists()
    assert (out_dir / "ckpt_16.pkl").exists()

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["actual_steps"] == 32

    # Verify saved checkpoint is exact 3-tuple (normalizer, policy, value) and runs inference.
    with open(out_dir / "params.pkl", "rb") as f:
        loaded_params = pickle.load(f)
    assert isinstance(loaded_params, tuple) and len(loaded_params) == 3

    from brax.training.acme import running_statistics
    from brax.training.agents.ppo import networks as ppo_networks

    ppo_net = ppo_networks.make_ppo_networks(
        observation_size=155,
        action_size=8,
        preprocess_observations_fn=running_statistics.normalize,
        policy_hidden_layer_sizes=(256, 256, 256),
        value_hidden_layer_sizes=(256, 256, 256),
    )
    policy_fn = ppo_networks.make_inference_fn(ppo_net)(loaded_params, deterministic=True)
    act, _ = policy_fn(jnp.zeros((155,), dtype=jnp.float32), jax.random.PRNGKey(0))
    assert act.shape == (8,)
    assert bool(jnp.all(jnp.isfinite(act)))
