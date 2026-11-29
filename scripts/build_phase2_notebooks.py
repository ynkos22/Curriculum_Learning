"""Generate pre-configured Colab notebooks for Phase 2 Multi-Task Pretraining.

Produces two zero-edit notebooks (for running 2 Colab Pro tabs in parallel):
  - notebooks/04_phase2_pretrain_seed1.ipynb  (runs all 5 conditions, seed=1)
  - notebooks/04_phase2_pretrain_seed2.ipynb  (runs all 5 conditions, seed=2)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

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


def build_notebook(seed: int, bundle: Dict[str, str]) -> Dict[str, Any]:
    md_intro = f"""# Phase 2 Multi-Task Pretraining — Seed {seed} (All 5 Conditions)

Pre-configured Colab Pro notebook (**zero edits needed — just `Runtime → Run all`**).
Runs matched-compute simultaneous multi-task Brax PPO pretraining across all **5 conditions** (`easy`, `medium`, `hard`, `uniform`, `curriculum`) for **`seed = {seed}`**:
- **Budget:** `120M` total env steps per condition (`H = 500`, `total_envs = 2304` on L4/A100, `1152` on T4)
- **Resumable:** Automatically skips any condition already completed in Google Drive (`Curriculum_Learning_Runs/phase2_pretrain/<condition>/seed_{seed}/summary.json`)
- **CUDA-safe:** Runs each condition in a fresh OS subprocess so Warp/CUDA VRAM resets to 0 MB between conditions
- **Snapshots:** Saves `params.pkl`, `best_params.pkl`, and `ckpt_40M/80M/120M.pkl` (100% Brax-compatible for Phase 2 transfer evals)
"""

    cell1_install = '''# 1. Configure EGL headless rendering BEFORE importing mujoco, verify GPU, and install MJX packages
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

    cell2_bootstrap = f'''# 2. Mount Google Drive, bootstrap Curriculum_Learning package, and download mujoco_menagerie
import os
import sys
from pathlib import Path

from google.colab import drive
drive.mount("/content/drive")

RUNS_DIR = Path("/content/drive/MyDrive/Curriculum_Learning_Runs/phase2_pretrain")
RUNS_DIR.mkdir(parents=True, exist_ok=True)
print("Saving Phase 2 pretraining outputs to:", RUNS_DIR)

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

from curriculum_learning.phase2_splits import PRETRAIN_POOLS, validate_splits
validate_splits()
print("Bootstrapped Curriculum_Learning at:", REPO_DIR)
print("Validated Phase 2 pools:", list(PRETRAIN_POOLS.keys()))
'''

    cell3_config = f'''# 3. Pre-configured Phase 2 settings (Seed {seed})
import subprocess

SEED = {seed}
CONDITIONS = ["easy", "medium", "hard", "uniform", "curriculum"]
TOTAL_TIMESTEPS = 120_000_000
EPISODE_LENGTH = 500
NUM_EVALS = 24
FORCE_RERUN = False

# Auto-detect GPU VRAM (2304 envs on L4/A100, 1152 on T4)
gpu_name = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
).strip()
if "T4" in gpu_name:
    TOTAL_ENVS = 1152
else:
    TOTAL_ENVS = 2304

print(f"GPU: {{gpu_name}} | SEED={{SEED}} | TOTAL_ENVS={{TOTAL_ENVS}} | CONDITIONS={{CONDITIONS}}")
'''

    cell4_run = '''# 4. Run all 5 conditions sequentially in isolated OS subprocesses (auto-skips completed runs)
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from curriculum_learning.logging_utils import is_run_complete

JAX_CACHE_DIR = Path("/tmp/jax_cache_phase2")
JAX_CACHE_DIR.mkdir(parents=True, exist_ok=True)

env = os.environ.copy()
env["MUJOCO_GL"] = "egl"
env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
env["PYTHONPATH"] = str(REPO_DIR)

for idx, cond in enumerate(CONDITIONS, 1):
    run_dir = RUNS_DIR / cond / f"seed_{SEED}"
    if not FORCE_RERUN and is_run_complete(run_dir):
        s = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        print(f"[{idx}/{len(CONDITIONS)}] [SKIP] {cond} seed={SEED} already complete (best={s['best_mean_success_rate']:.1%}, final={s['final_mean_success_rate']:.1%})")
        continue

    print(f"\\n{'='*70}")
    print(f"[{idx}/{len(CONDITIONS)}] [START] {cond} seed={SEED} -> {run_dir}")
    print(f"{'='*70}", flush=True)

    cmd = [
        sys.executable, "-m", "curriculum_learning.train_multitask",
        "--condition", cond,
        "--seed", str(SEED),
        "--total_timesteps", str(TOTAL_TIMESTEPS),
        "--total_envs", str(TOTAL_ENVS),
        "--episode_length", str(EPISODE_LENGTH),
        "--num_evals", str(NUM_EVALS),
        "--impl", "auto",
        "--output_dir", str(run_dir),
        "--jax_cache_dir", str(JAX_CACHE_DIR),
    ]

    t0 = time.time()
    for attempt in (1, 2):
        proc = subprocess.run(cmd, env=env, check=False)
        if proc.returncode == 0:
            break
        if attempt == 1:
            print(f"[RETRY] {cond} seed={SEED} exited with code {proc.returncode}; retrying in fresh subprocess...", flush=True)
        else:
            print(f"[FAIL] {cond} seed={SEED} failed after 2 attempts (code {proc.returncode})", flush=True)
    else:
        continue

    elapsed = time.time() - t0
    s = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    print(f"[{idx}/{len(CONDITIONS)}] [DONE] {cond} seed={SEED} in {elapsed/60:.1f}m | best={s['best_mean_success_rate']:.1%} | final={s['final_mean_success_rate']:.1%}", flush=True)
'''

    cell5_plot = '''# 5. Summary table & multi-task learning curves
import json
import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display

rows = []
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for cond in CONDITIONS:
    run_dir = RUNS_DIR / cond / f"seed_{SEED}"
    sum_path = run_dir / "summary.json"
    hist_path = run_dir / "history.csv"
    if sum_path.is_file():
        s = json.loads(sum_path.read_text(encoding="utf-8"))
        rows.append({
            "condition": cond,
            "seed": SEED,
            "best_mean_succ": f"{s['best_mean_success_rate']*100:.1f}%",
            "final_mean_succ": f"{s['final_mean_success_rate']*100:.1f}%",
            "final_kp_cm": f"{s['final_mean_kp_dist_m']*100:.2f}",
            "elapsed_min": f"{s['total_elapsed_sec']/60:.1f}",
        })
    if hist_path.is_file():
        df = pd.read_csv(hist_path)
        axes[0].plot(df["step"] / 1e6, df["mean_success_rate"] * 100.0, marker="o", markersize=3, label=cond)
        axes[1].plot(df["step"] / 1e6, df["mean_kp_dist_m"] * 100.0, marker="o", markersize=3, label=cond)

if rows:
    display(pd.DataFrame(rows))

axes[0].set_title(f"Phase 2 Multi-Task Mean Success (seed {SEED})")
axes[0].set_xlabel("Total Env Steps (M)")
axes[0].set_ylabel("Pool-Mean Success (%)")
axes[0].set_ylim(-5, 105)
axes[0].grid(True, alpha=0.3)
axes[0].legend()

axes[1].set_title(f"Phase 2 Multi-Task Mean Keypoint Distance (seed {SEED})")
axes[1].set_xlabel("Total Env Steps (M)")
axes[1].set_ylabel("Mean Final Keypoint Error (cm)")
axes[1].grid(True, alpha=0.3)
axes[1].legend()

plt.tight_layout()
plt.show()
'''

    return {
        "cells": [
            _md_cell(md_intro),
            _code_cell(cell1_install),
            _code_cell(cell2_bootstrap),
            _code_cell(cell3_config),
            _code_cell(cell4_run),
            _code_cell(cell5_plot),
        ],
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "L4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }


def main() -> None:
    missing = [rel for rel in FILES_TO_BUNDLE if not (REPO / rel).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing files to bundle: {missing}")
    bundle = {rel: (REPO / rel).read_text(encoding="utf-8") for rel in FILES_TO_BUNDLE}

    nb_dir = REPO / "notebooks"
    nb_dir.mkdir(parents=True, exist_ok=True)
    for seed in (1, 2):
        out = nb_dir / f"04_phase2_pretrain_seed{seed}.ipynb"
        nb = build_notebook(seed=seed, bundle=bundle)
        out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
        print(f"Wrote {out} ({out.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
