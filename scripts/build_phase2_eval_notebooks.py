"""Generate pre-configured Colab Pro notebooks for Phase 2 Transfer Evaluation.

Produces three zero-edit notebooks (just `Runtime -> Run all`):
  - notebooks/05_phase2_zeroshot_eval.ipynb    (Stage 1: zero-shot eval across all checkpoints)
  - notebooks/06_phase2_finetune_shard0.ipynb  (Stage 2: 40M-step fine-tuning, SHARD="0/2")
  - notebooks/06_phase2_finetune_shard1.ipynb  (Stage 2: 40M-step fine-tuning, SHARD="1/2")
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

REPO = Path(__file__).resolve().parent.parent

FILES_TO_BUNDLE = [
    "curriculum_learning/__init__.py",
    "curriculum_learning/rewards.py",
    "curriculum_learning/env_base.py",
    "curriculum_learning/mjx_collision_ext.py",
    "curriculum_learning/logging_utils.py",
    "curriculum_learning/train_baseline.py",
    "curriculum_learning/phase2_splits.py",
    "curriculum_learning/train_multitask.py",
    "curriculum_learning/eval_transfer.py",
    "scripts/analyze_phase2_transfer.py",
    "curriculum_learning/tasks/__init__.py",
    "curriculum_learning/tasks/custom_panda_base.py",
    "curriculum_learning/tasks/push_cube_short.py",
    "curriculum_learning/tasks/pick_place_cube_6dof.py",
    "curriculum_learning/tasks/open_drawer.py",
    "curriculum_learning/tasks/sort_two_cubes.py",
    "curriculum_learning/tasks/stack_two_cubes.py",
    "curriculum_learning/tasks/family_push_roll.py",
    "curriculum_learning/tasks/family_reorient.py",
    "curriculum_learning/tasks/family_pick_place.py",
    "curriculum_learning/tasks/family_precision.py",
    "curriculum_learning/tasks/family_articulated.py",
    "curriculum_learning/tasks/family_multi_object.py",
    "curriculum_learning/tasks/family_multi_stage.py",
]


def _code_cell(src: str) -> Dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in src.rstrip("\n").splitlines()],
    }


def _md_cell(src: str) -> Dict[str, Any]:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in src.rstrip("\n").splitlines()],
    }


def _shared_install_cell() -> str:
    return '''# 1. Configure EGL headless rendering BEFORE importing mujoco, verify GPU, and install MJX packages
import os
os.environ["MUJOCO_GL"] = "egl"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

!nvidia-smi

import importlib.util
if importlib.util.find_spec("jax") is None:
    %pip install -q "jax[cuda12]"

# Pin playground<1.0 & mujoco<4.0 for the MJX/Brax backend
%pip install -q "mujoco>=3.2.0,<4.0.0" "mujoco-mjx>=3.2.0,<4.0.0" "playground>=0.0.4,<1.0.0" "flax>=0.12" brax mediapy matplotlib pandas

import jax
import mujoco
import mujoco_playground
import brax

print("JAX version:", jax.__version__, "| Devices:", jax.devices())
print("MuJoCo version:", mujoco.__version__)
print("mujoco_playground & brax ready!")
'''


def _shared_bootstrap_cell(bundle: Dict[str, str]) -> str:
    return f'''# 2. Mount Google Drive, bootstrap Curriculum_Learning package, and download mujoco_menagerie
import os
import sys
from pathlib import Path

from google.colab import drive
drive.mount("/content/drive")

PRETRAIN_DIR = Path("/content/drive/MyDrive/Curriculum_Learning_Runs/phase2_pretrain")
TRANSFER_DIR = Path("/content/drive/MyDrive/Curriculum_Learning_Runs/phase2_transfer")
TRANSFER_DIR.mkdir(parents=True, exist_ok=True)
print("Reading Phase 2 pretrained checkpoints from:", PRETRAIN_DIR)
print("Saving Phase 2 transfer outputs to:", TRANSFER_DIR)

REPO_DIR = Path("/content/Curriculum_Learning")
_EMBEDDED_FILES = {json.dumps(bundle, indent=2)}
for rel_path, content in _EMBEDDED_FILES.items():
    dst = REPO_DIR / rel_path
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(content, encoding="utf-8")

for mod_name in [m for m in list(sys.modules) if m == "curriculum_learning" or m.startswith("curriculum_learning.")]:
    del sys.modules[mod_name]

if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from mujoco_playground._src import mjx_env
mjx_env.ensure_menagerie_exists()

from curriculum_learning.phase2_splits import HELD_OUT_ALL, PRETRAIN_POOLS, validate_splits
validate_splits()
print("Bootstrapped Curriculum_Learning at:", REPO_DIR)
print("Validated Phase 2 pools:", list(PRETRAIN_POOLS.keys()))
print(f"Held-out evaluation suite: {{len(HELD_OUT_ALL)}} tasks")
'''


def _notebook_shell(cells: list[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "L4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }


def build_zeroshot_notebook(bundle: Dict[str, str]) -> Dict[str, Any]:
    md_intro = """# Phase 2 Transfer Evaluation — Stage 1: Zero-Shot Evaluation

Pre-configured Colab Pro notebook (**zero edits needed — just `Runtime → Run all`**).
Evaluates all available Phase 2 pretrained checkpoints in Google Drive (`Curriculum_Learning_Runs/phase2_pretrain`) zero-shot on all **14 strictly unseen Held-Out tasks** (`HELD_OUT_ALL`):
- **Checkpoints:** Evaluates `best_params.pkl`, `ckpt_40M.pkl`, `ckpt_80M.pkl`, and `ckpt_120M.pkl` across available `(condition, seed)` runs
- **Rollouts:** `64` deterministic parallel episodes per `(checkpoint, task)` (`H = 500`)
- **Output:** Saves `/content/drive/MyDrive/Curriculum_Learning_Runs/phase2_transfer/zero_shot_results.csv` and plots a condition-level zero-shot summary
"""

    cell3_config = '''# 3. Inspect available pretrained checkpoints and configure Stage 1 zero-shot evaluation
CONDITIONS = ["easy", "medium", "hard", "uniform", "curriculum"]
SEEDS = [0, 1, 2]
CKPT_NAMES = ["best_params.pkl", "ckpt_40M.pkl", "ckpt_80M.pkl", "ckpt_120M.pkl"]
EVAL_NUM_EPISODES = 64
EPISODE_LENGTH = 500
OUTPUT_CSV = TRANSFER_DIR / "zero_shot_results.csv"

available = []
for cond in CONDITIONS:
    for seed in SEEDS:
        run_dir = PRETRAIN_DIR / cond / f"seed_{seed}"
        present = [c for c in CKPT_NAMES if (run_dir / c).is_file()]
        if present:
            available.append((cond, seed, present))

print(f"Found {len(available)} pretrained (condition, seed) directories with checkpoints:")
for cond, seed, present in available:
    print(f"  - {cond:12s} seed={seed}: {present}")
if not available:
    print("[WARN] No pretrained checkpoints found under", PRETRAIN_DIR)
'''

    cell4_run = '''# 4. Run Stage 1 zero-shot evaluation in a fresh OS subprocess
import os
import subprocess
import sys
import time

env = os.environ.copy()
env["MUJOCO_GL"] = "egl"
env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
env["PYTHONPATH"] = str(REPO_DIR)

cmd = [
    sys.executable, "-m", "curriculum_learning.eval_transfer",
    "--mode", "zeroshot",
    "--pretrain_dir", str(PRETRAIN_DIR),
    "--output_csv", str(OUTPUT_CSV),
    "--conditions", ",".join(CONDITIONS),
    "--seeds", ",".join(str(s) for s in SEEDS),
    "--ckpt_names", ",".join(CKPT_NAMES),
    "--eval_num_episodes", str(EVAL_NUM_EPISODES),
    "--episode_length", str(EPISODE_LENGTH),
]

print("Running:", " ".join(cmd), flush=True)
t0 = time.time()
for attempt in (1, 2):
    proc = subprocess.run(cmd, env=env, check=False)
    if proc.returncode == 0:
        break
    if attempt == 1:
        print(f"[RETRY] Zero-shot eval exited with code {proc.returncode}; retrying in fresh subprocess...", flush=True)
    else:
        raise RuntimeError(f"Zero-shot eval failed after 2 attempts (code {proc.returncode})")

print(f"[DONE] Zero-shot evaluation finished in {(time.time() - t0)/60:.1f}m -> {OUTPUT_CSV}", flush=True)
'''

    cell5_plot = '''# 5. Summary table & zero-shot transfer plots
import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display

if not OUTPUT_CSV.is_file():
    raise FileNotFoundError(f"Expected zero-shot CSV not found at {OUTPUT_CSV}")

df = pd.read_csv(OUTPUT_CSV)
print(f"Loaded {len(df)} zero-shot evaluation rows from {OUTPUT_CSV}")
display(df.head(10))

# Normalize column names safely across possible eval_transfer schemas
cond_col = "condition" if "condition" in df.columns else "source_condition"
ckpt_col = "ckpt_name" if "ckpt_name" in df.columns else ("checkpoint" if "checkpoint" in df.columns else None)
succ_col = "episode_success_rate" if "episode_success_rate" in df.columns else "success_rate"
kp_col = "mean_final_kp_dist_m" if "mean_final_kp_dist_m" in df.columns else ("kp_dist_m" if "kp_dist_m" in df.columns else None)

group_cols = [c for c in [cond_col, ckpt_col] if c is not None]
agg_dict = {succ_col: ["mean", "std"]}
if kp_col is not None:
    agg_dict[kp_col] = ["mean", "std"]

summary_df = df.groupby(group_cols, as_index=False).agg(agg_dict)
display(summary_df)

plot_df = df[df[ckpt_col] == "best_params.pkl"] if (ckpt_col and "best_params.pkl" in set(df[ckpt_col])) else df
cond_order = [c for c in CONDITIONS if c in set(plot_df[cond_col])]
cond_means = plot_df.groupby(cond_col)[succ_col].mean().reindex(cond_order) * 100.0

n_axes = 2 if kp_col is not None else 1
fig, axes = plt.subplots(1, n_axes, figsize=(7 * n_axes, 5))
if n_axes == 1:
    axes = [axes]

axes[0].bar(cond_order, cond_means.values, color="#4C72B0", alpha=0.85)
axes[0].set_title("Zero-Shot Mean Success Rate on Held-Out Tasks (best_params.pkl)")
axes[0].set_xlabel("Pretraining Condition")
axes[0].set_ylabel("Mean Success Rate (%)")
axes[0].set_ylim(0, max(10.0, float(cond_means.max()) * 1.25) if len(cond_means) else 100.0)
axes[0].grid(True, axis="y", alpha=0.3)

if kp_col is not None:
    kp_means = plot_df.groupby(cond_col)[kp_col].mean().reindex(cond_order) * 100.0
    axes[1].bar(cond_order, kp_means.values, color="#DD8452", alpha=0.85)
    axes[1].set_title("Zero-Shot Mean Final Keypoint Error (lower is better)")
    axes[1].set_xlabel("Pretraining Condition")
    axes[1].set_ylabel("Mean Final Keypoint Distance (cm)")
    axes[1].grid(True, axis="y", alpha=0.3)

plt.tight_layout()
plt.show()
'''

    return _notebook_shell(
        [
            _md_cell(md_intro),
            _code_cell(_shared_install_cell()),
            _code_cell(_shared_bootstrap_cell(bundle)),
            _code_cell(cell3_config),
            _code_cell(cell4_run),
            _code_cell(cell5_plot),
        ]
    )


def build_finetune_notebook(
    shard_idx: int,
    num_shards: int,
    bundle: Dict[str, str],
    seeds: List[int] | None = None,
) -> Dict[str, Any]:
    seed_list = seeds if seeds is not None else [0, 1, 2]
    shard_str = f"{shard_idx}/{num_shards}"
    zeroshot_note = (
        "\n- **Includes Stage 1 Zero-Shot Eval:** Automatically runs all available checkpoints across all 14 held-out tasks (~5–10 min) before fine-tuning if `zero_shot_results.csv` does not yet exist."
        if shard_idx == 0
        else ""
    )
    md_intro = f"""# Phase 2 Transfer Evaluation — Overnight Runner (Shard `{shard_str}`)

Pre-configured Colab Pro notebook (**zero edits needed — just `Runtime → Run all`**).
Runs shard **`{shard_str}`** of Phase 2 PPO transfer evaluation from pretrained checkpoints (`best_params.pkl`, policy weights + obs normalizer with `restore_value_fn=False`) across all 14 strictly unseen Held-Out tasks:{zeroshot_note}
- **Budget:** `40M` env steps per `(condition, seed, task)` (`H = 500`, `num_evals = 40`, `num_envs = 2048` on L4/A100, `512` on T4) — yields exact `0 / 5M / 10M / 20M / 40M` transfer horizons in one pass
- **Resumable:** Automatically skips any run already completed in Google Drive (`Curriculum_Learning_Runs/phase2_transfer/<condition>/seed_<seed>/<task_name>/summary.json`)
- **CUDA-safe:** Runs each job in a fresh OS subprocess with local `/tmp/jax_cache_phase2_ft` so Warp/CUDA VRAM resets cleanly between tasks
"""

    run_zeroshot_default = "True" if shard_idx == 0 else "False"
    cell3_config = f'''# 3. Pre-configured Phase 2 evaluation settings (Shard {shard_str})
import subprocess
from curriculum_learning.phase2_splits import HELD_OUT_ALL

SHARD = "{shard_str}"
RUN_ZEROSHOT_FIRST = {run_zeroshot_default}  # Shard 0/2 runs Stage 1 zero-shot eval first (auto-skips if CSV exists)
CONDITIONS = ["easy", "medium", "hard", "uniform", "curriculum"]
SEEDS = {seed_list}
TASKS = list(HELD_OUT_ALL)
CKPT_NAME = "best_params.pkl"
ZEROSHOT_CKPTS = ["best_params.pkl", "params.pkl", "ckpt_40M.pkl", "ckpt_80M.pkl", "ckpt_120M.pkl"]
NUM_TIMESTEPS = 40_000_000
EPISODE_LENGTH = 500
NUM_EVALS = 40
RESTORE_VALUE_FN = False
FORCE_RERUN = False

# Auto-detect GPU VRAM (2048 envs on L4/A100, 512 on T4)
gpu_name = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
).strip()
if "T4" in gpu_name:
    NUM_ENVS = 512
else:
    NUM_ENVS = 2048

shard_idx, num_shards = (int(x) for x in SHARD.split("/"))
all_jobs = [
    (cond, seed, task)
    for seed in SEEDS
    for cond in CONDITIONS
    for task in TASKS
]
shard_jobs = [job for i, job in enumerate(all_jobs) if i % num_shards == shard_idx]

print(
    f"GPU: {{gpu_name}} | SHARD={{SHARD}} | NUM_ENVS={{NUM_ENVS}} | "
    f"Jobs in this shard: {{len(shard_jobs)}} / {{len(all_jobs)}}"
)
'''

    cell4_run = '''# 4. Run assigned shard fine-tuning jobs in isolated OS subprocesses (auto-skips completed runs)
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from curriculum_learning.logging_utils import is_run_complete

JAX_CACHE_DIR = Path("/tmp/jax_cache_phase2_ft")
JAX_CACHE_DIR.mkdir(parents=True, exist_ok=True)

env = os.environ.copy()
env["MUJOCO_GL"] = "egl"
env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
env["PYTHONPATH"] = str(REPO_DIR)

# Optional Stage 1 Zero-Shot Eval (enabled on Shard 0/2; auto-skips if CSV already exists)
ZEROSHOT_CSV = TRANSFER_DIR / "zero_shot_results.csv"
if RUN_ZEROSHOT_FIRST:
    if not FORCE_RERUN and ZEROSHOT_CSV.is_file() and ZEROSHOT_CSV.stat().st_size > 0:
        print(f"[SKIP] Zero-shot eval already complete at {ZEROSHOT_CSV}", flush=True)
    else:
        print("\\n" + "=" * 70)
        print("[START] Stage 1 Zero-Shot Evaluation ->", ZEROSHOT_CSV)
        print("=" * 70, flush=True)
        zs_cmd = [
            sys.executable, "-m", "curriculum_learning.eval_transfer",
            "--mode", "zeroshot",
            "--pretrain_dir", str(PRETRAIN_DIR),
            "--output_csv", str(ZEROSHOT_CSV),
            "--conditions", ",".join(CONDITIONS),
            "--seeds", ",".join(str(s) for s in SEEDS),
            "--ckpt_names", ",".join(ZEROSHOT_CKPTS),
            "--eval_num_episodes", "64",
            "--episode_length", str(EPISODE_LENGTH),
        ]
        zs_t0 = time.time()
        for zs_attempt in (1, 2):
            zs_proc = subprocess.run(zs_cmd, env=env, check=False)
            if zs_proc.returncode == 0:
                print(f"[DONE] Zero-shot eval finished in {(time.time() - zs_t0)/60:.1f}m", flush=True)
                break
            if zs_attempt == 1:
                print(f"[RETRY] Zero-shot eval exited with code {zs_proc.returncode}; retrying...", flush=True)
            else:
                print(f"[WARN] Zero-shot eval failed after 2 attempts; continuing to fine-tuning.", flush=True)

completed_now = 0
skipped = 0
missing_ckpts = 0
failed = []

for idx, (cond, seed, task_name) in enumerate(shard_jobs, 1):
    ckpt_path = PRETRAIN_DIR / cond / f"seed_{seed}" / CKPT_NAME
    run_dir = TRANSFER_DIR / cond / f"seed_{seed}" / task_name

    if not FORCE_RERUN and is_run_complete(run_dir):
        s = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        s_max = s.get("S_max", s.get("max_success_frac", 0.0))
        d_auc = s.get("D_auc", 0.0)
        print(
            f"[{idx}/{len(shard_jobs)}] [SKIP] {cond} seed={seed} {task_name} "
            f"(S_max={s_max:.1%}, D_auc={d_auc:.3f})"
        )
        skipped += 1
        continue

    if not ckpt_path.is_file():
        print(f"[{idx}/{len(shard_jobs)}] [MISSING CKPT] {ckpt_path} — skipping for now")
        missing_ckpts += 1
        continue

    run_dir.parent.mkdir(parents=True, exist_ok=True)
    print(f"\\n{'='*70}")
    print(f"[{idx}/{len(shard_jobs)}] [START] {cond} seed={seed} {task_name} -> {run_dir}")
    print(f"{'='*70}", flush=True)

    cmd = [
        sys.executable, "-m", "curriculum_learning.train_baseline",
        "--task", task_name,
        "--seed", str(seed),
        "--num_timesteps", str(NUM_TIMESTEPS),
        "--num_envs", str(NUM_ENVS),
        "--episode_length", str(EPISODE_LENGTH),
        "--num_evals", str(NUM_EVALS),
        "--impl", "auto",
        "--restore_params_path", str(ckpt_path),
        "--source_condition", cond,
        "--pretrain_seed", str(seed),
        "--output_dir", str(run_dir),
        "--jax_cache_dir", str(JAX_CACHE_DIR),
    ]
    if RESTORE_VALUE_FN:
        cmd.append("--restore_value_fn")

    t0 = time.time()
    for attempt in (1, 2):
        proc = subprocess.run(cmd, env=env, check=False)
        if proc.returncode == 0:
            break
        if attempt == 1:
            print(
                f"[RETRY] {cond} seed={seed} {task_name} exited with code {proc.returncode}; "
                "retrying in fresh subprocess...",
                flush=True,
            )
        else:
            print(
                f"[FAIL] {cond} seed={seed} {task_name} failed after 2 attempts (code {proc.returncode})",
                flush=True,
            )
            failed.append((cond, seed, task_name, proc.returncode))
    else:
        continue

    elapsed = time.time() - t0
    s = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    s_max = s.get("S_max", s.get("max_success_frac", 0.0))
    s_final = s.get("S_final", s.get("final_success_frac", 0.0))
    d_auc = s.get("D_auc", 0.0)
    completed_now += 1
    print(
        f"[{idx}/{len(shard_jobs)}] [DONE] {cond} seed={seed} {task_name} in {elapsed/60:.1f}m | "
        f"S_max={s_max:.1%} | S_final={s_final:.1%} | D_auc={d_auc:.3f}",
        flush=True,
    )

print(
    f"\\nShard {SHARD} summary: completed_now={completed_now}, skipped={skipped}, "
    f"missing_ckpts={missing_ckpts}, failed={len(failed)}"
)
if failed:
    for item in failed:
        print("  FAILED:", item)
'''

    cell5_plot = '''# 5. Summary table & fine-tuning transfer overview for this shard
import json
import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display

rows = []
for cond, seed, task_name in shard_jobs:
    sum_path = TRANSFER_DIR / cond / f"seed_{seed}" / task_name / "summary.json"
    if sum_path.is_file():
        s = json.loads(sum_path.read_text(encoding="utf-8"))
        rows.append({
            "condition": cond,
            "seed": seed,
            "task": task_name,
            "S_max": float(s.get("S_max", s.get("max_success_frac", 0.0))),
            "S_final": float(s.get("S_final", s.get("final_success_frac", 0.0))),
            "D_auc": float(s.get("D_auc", 0.0)),
            "T_50": s.get("T_50"),
        })

if not rows:
    print("No completed fine-tuning summaries found for this shard yet.")
else:
    df = pd.DataFrame(rows)
    print(f"Completed runs in shard {SHARD}: {len(df)} / {len(shard_jobs)}")
    cond_summary = (
        df.groupby("condition", as_index=False)[["S_max", "S_final", "D_auc"]]
        .mean()
    )
    display(cond_summary)

    cond_order = [c for c in CONDITIONS if c in set(cond_summary["condition"])]
    cond_summary = cond_summary.set_index("condition").reindex(cond_order)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].bar(cond_order, cond_summary["S_max"] * 100.0, color="#4C72B0", alpha=0.85)
    axes[0].set_title(f"Fine-Tuning Mean S_max (Shard {SHARD})")
    axes[0].set_xlabel("Pretraining Condition")
    axes[0].set_ylabel("Mean Max Success (%)")
    axes[0].set_ylim(0, 105)
    axes[0].grid(True, axis="y", alpha=0.3)

    axes[1].bar(cond_order, 1.0 - cond_summary["D_auc"], color="#55A868", alpha=0.85)
    axes[1].set_title(f"Fine-Tuning Mean Success AUC (1 - D_auc, Shard {SHARD})")
    axes[1].set_xlabel("Pretraining Condition")
    axes[1].set_ylabel("Mean Success AUC (higher is better)")
    axes[1].set_ylim(0, 1.05)
    axes[1].grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    plt.show()
'''

    return _notebook_shell(
        [
            _md_cell(md_intro),
            _code_cell(_shared_install_cell()),
            _code_cell(_shared_bootstrap_cell(bundle)),
            _code_cell(cell3_config),
            _code_cell(cell4_run),
            _code_cell(cell5_plot),
        ]
    )


def main() -> None:
    missing = [rel for rel in FILES_TO_BUNDLE if not (REPO / rel).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing files to bundle: {missing}")
    bundle = {rel: (REPO / rel).read_text(encoding="utf-8") for rel in FILES_TO_BUNDLE}

    nb_dir = REPO / "notebooks"
    nb_dir.mkdir(parents=True, exist_ok=True)

    outputs = [
        (nb_dir / "05_phase2_zeroshot_eval.ipynb", build_zeroshot_notebook(bundle)),
        (nb_dir / "06_phase2_finetune_shard0.ipynb", build_finetune_notebook(0, 2, bundle)),
        (nb_dir / "06_phase2_finetune_shard1.ipynb", build_finetune_notebook(1, 2, bundle)),
        (nb_dir / "06_phase2_finetune_seed1_overnight.ipynb", build_finetune_notebook(0, 1, bundle, seeds=[1])),
    ]
    for out, nb in outputs:
        out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
        print(f"Wrote {out} ({out.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
