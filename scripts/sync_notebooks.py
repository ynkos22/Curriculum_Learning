"""Sync embedded curriculum_learning files into Colab notebooks (01, 02 & 03).

- 01_baseline_push_cube_short.ipynb : single-task smoke notebook (cells 1-2 refreshed).
- 02_hard_tasks_pilot.ipynb         : Pilot v5 (3 hard pilot tasks).
- 03_phase1_50task_sweep.ipynb      : Phase 1 calibration of ALL registered tasks (50),
                                      sharded across parallel Colab tabs (SHARD="i/4").
"""

from __future__ import annotations

import json
from pathlib import Path


REPO = Path(__file__).resolve().parent.parent

FILES_TO_BUNDLE = [
    "curriculum_learning/__init__.py",
    "curriculum_learning/rewards.py",
    "curriculum_learning/env_base.py",
    "curriculum_learning/logging_utils.py",
    "curriculum_learning/train_baseline.py",
    "curriculum_learning/tasks/__init__.py",
    "curriculum_learning/tasks/custom_panda_base.py",
    "curriculum_learning/tasks/push_cube_short.py",
    "curriculum_learning/tasks/pick_place_cube_6dof.py",
    "curriculum_learning/tasks/open_drawer.py",
    "curriculum_learning/tasks/sort_two_cubes.py",
    "curriculum_learning/tasks/stack_two_cubes.py",
    # Tasks #2-#50 (7 skill-family modules, each exporting FAMILY_TASKS / FAMILY_METADATA)
    "curriculum_learning/tasks/family_push_roll.py",
    "curriculum_learning/tasks/family_reorient.py",
    "curriculum_learning/tasks/family_pick_place.py",
    "curriculum_learning/tasks/family_precision.py",
    "curriculum_learning/tasks/family_articulated.py",
    "curriculum_learning/tasks/family_multi_object.py",
    "curriculum_learning/tasks/family_multi_stage.py",
    "scripts/run_calibration_sweep.py",
    "scripts/generate_report_assets.py",
]


def main() -> None:
    missing = [rel for rel in FILES_TO_BUNDLE if not (REPO / rel).is_file()]
    if missing:
        raise FileNotFoundError(
            "Cannot sync notebooks; bundled files are missing (the Colab bootstrap would "
            f"ship a broken package): {missing}"
        )
    bundle = {rel: (REPO / rel).read_text(encoding="utf-8") for rel in FILES_TO_BUNDLE}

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
from mujoco import mjx
import mujoco_playground
import brax

print("JAX version:", jax.__version__, "| Devices:", jax.devices())
print("MuJoCo version:", mujoco.__version__)
print("mujoco_playground & brax ready!")
'''

    def make_cell2(run_subdir: str) -> str:
        return f'''# 2. Optional Google Drive mount + bootstrap Curriculum_Learning package on Colab
import os
import sys
from pathlib import Path

USE_GOOGLE_DRIVE = True  # Set False if you prefer temporary /content storage

if USE_GOOGLE_DRIVE and Path("/content").is_dir():
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        RUNS_DIR = Path("/content/drive/MyDrive/Curriculum_Learning_Runs/{run_subdir}")
        JAX_CACHE_DIR = Path("/content/drive/MyDrive/Curriculum_Learning_Runs/_jax_cache")
    except Exception as exc:
        print(f"Drive mount skipped ({{exc}}); falling back to /content.")
        RUNS_DIR = Path("/content/Curriculum_Learning_Runs/{run_subdir}")
        JAX_CACHE_DIR = Path("/content/Curriculum_Learning_Runs/_jax_cache")
else:
    RUNS_DIR = Path.cwd() / "runs" / "{run_subdir}"
    JAX_CACHE_DIR = Path.cwd() / "runs" / "_jax_cache"

RUNS_DIR.mkdir(parents=True, exist_ok=True)
JAX_CACHE_DIR.mkdir(parents=True, exist_ok=True)
print("Saving calibration outputs to:", RUNS_DIR)

candidates = [
    Path.cwd(),
    Path.cwd().parent,
    Path.cwd() / "Curriculum_Learning",
    Path("/content/Curriculum_Learning"),
    Path("/content/drive/MyDrive/Curriculum_Learning"),
]
REPO_DIR = next((p for p in candidates if (p / "curriculum_learning").is_dir() and (p / ".git").is_dir()), None)

if REPO_DIR is None:
    REPO_DIR = Path("/content/Curriculum_Learning") if Path("/content").is_dir() else Path.cwd() / "Curriculum_Learning"
    _EMBEDDED_FILES = {json.dumps(bundle, indent=2)}
    for rel_path, content in _EMBEDDED_FILES.items():
        dst = REPO_DIR / rel_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(content, encoding="utf-8")
    for mod_name in [m for m in list(sys.modules) if m == "curriculum_learning" or m.startswith("curriculum_learning.")]:
        del sys.modules[mod_name]
    print(f"Bootstrapped curriculum_learning package into {{REPO_DIR}}")
else:
    print("Using existing repo:", REPO_DIR)

if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))
'''

    # ---- Update Notebook 01 ----
    nb1_path = REPO / "notebooks" / "01_baseline_push_cube_short.ipynb"
    nb1 = json.loads(nb1_path.read_text(encoding="utf-8"))
    nb1["cells"][1]["source"] = cell1_install.splitlines(keepends=True)
    nb1["cells"][2]["source"] = make_cell2("phase1_calibration").splitlines(keepends=True)
    nb1_path.write_text(json.dumps(nb1, indent=1) + "\n", encoding="utf-8")

    # ---- Build Notebook 02 (Pilot v6: unsaturated undiluted banked reach for M>=2 tasks) ----
    nb2_cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Hard-Task Hyperparameter Pilot v6 (Method A, Phase 1)\n",
                "\n",
                "Validates our **Pilot v6 Method A reach gradient fix** on the two multi-object ($M=2$) pilot tasks (`OpenDrawer` already hit `100.0%` in v2 and `PickPlaceCube6DoF` hit `78.1%` peak / `solvable=True` in v5):\n",
                "- **Unsaturated, undiluted banked Method A reach (`rewards.py`):** `k_reach=2.0` (4× steeper at 30 cm), `gamma=0.0005`, and `reach_reward = alpha * (num_solved + active_reach)` (undiluted by `1/M`). Eliminates the action-penalty local-maximum moat that froze `SortTwoCubes` at `ee=25 cm` after solving Cube 1.\n",
                "- **Frozen PPO config:** `lr=4e-4, entropy=5e-3, num_updates_per_batch=6, unroll_length=10, max_grad_norm=1.0, batch_size=512, num_minibatches=8, gamma=0.99, H=200, B=40M`, `NUM_ENVS=2048` on L4/A100 (`512` on T4), `best_params.pkl`, `320×240` stride-2 videos.\n",
                "\n",
                "Pilot tasks:\n",
                "1. **`SortTwoCubes`** (Task #39, `★★★`, $M=2$) — Multi-object tabletop sorting.\n",
                "2. **`StackTwoCubes`** (Task #42, `★★★★`, $M=2$) — Multi-object vertical stacking.\n",
                "\n",
                "Saves into `phase1_pilot_v6/` on Google Drive so Pilot v1–v5 logs remain untouched for comparison."
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": cell1_install.splitlines(keepends=True),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": make_cell2("phase1_pilot_v6").splitlines(keepends=True),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 3. Smoke-test all 5 registered tasks & print frozen Method A config\n",
                "import jax\n",
                "import jax.numpy as jnp\n",
                "from curriculum_learning.rewards import METHOD_A_CONFIG\n",
                "from curriculum_learning.tasks import TASK_METADATA, make_task, resolve_impl\n",
                "\n",
                "IMPL = \"auto\"  # 'warp' on Colab CUDA GPUs, 'jax' on CPU\n",
                "print(f\"Resolved MJX backend: {resolve_impl(IMPL)} | Devices: {jax.devices()}\")\n",
                "print(\"Frozen Method A config:\", METHOD_A_CONFIG)\n",
                "\n",
                "for name in [\"PushCubeShort\", \"OpenDrawer\", \"PickPlaceCube6DoF\", \"SortTwoCubes\", \"StackTwoCubes\"]:\n",
                "    env = make_task(name, impl=IMPL)\n",
                "    s = jax.jit(env.reset)(jax.random.PRNGKey(0))\n",
                "    ns = jax.jit(env.step)(s, jnp.zeros(env.action_size, dtype=jnp.float32))\n",
                "    m = env.mj_model\n",
                "    print(\n",
                "        f\"{name:20s} | M={TASK_METADATA[name]['num_entities']} | \"\n",
                "        f\"obs={s.obs.shape} | iter={m.opt.iterations}/{m.opt.ls_iterations} | \"\n",
                "        f\"init_kp={float(s.metrics['keypoint_dist'])*100:5.2f} cm | \"\n",
                "        f\"step1_r={float(ns.reward):.4f}\"\n",
                "    )\n",
                "# Clear smoke-test caches before isolated sweep subprocesses launch\n",
                "jax.clear_caches()\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 4. Run the Hard-Task Pilot v6 via subprocess-isolated sweep (0 MB VRAM leakage between tasks!)\n",
                "import subprocess\n",
                "import sys\n",
                "\n",
                "# Auto-size NUM_ENVS based on GPU VRAM (512 on T4, 2048 on L4 & A100 to prevent M>=2 memory crashes)\n",
                "def _pick_num_envs() -> int:\n",
                "    try:\n",
                "        out = subprocess.check_output(\n",
                "            [\"nvidia-smi\", \"--query-gpu=memory.total\", \"--format=csv,noheader,nounits\"],\n",
                "            text=True,\n",
                "        ).strip().splitlines()[0]\n",
                "        vram_gb = float(out) / 1024.0\n",
                "        if vram_gb >= 20:\n",
                "            return 2048\n",
                "        return 512\n",
                "    except Exception:\n",
                "        return 512\n",
                "\n",
                "PILOT_TASKS = [\"SortTwoCubes\", \"StackTwoCubes\"]\n",
                "NUM_ENVS = _pick_num_envs()\n",
                "BUDGET_STEPS = 40_000_000\n",
                "EPISODE_LENGTH = 200\n",
                "NUM_EVALS = 40\n",
                "print(f\"Auto-selected NUM_ENVS={NUM_ENVS} | BUDGET_STEPS={BUDGET_STEPS:,d} | EPISODE_LENGTH={EPISODE_LENGTH}\")\n",
                "\n",
                "cmd = [\n",
                "    sys.executable,\n",
                "    str(REPO_DIR / \"scripts\" / \"run_calibration_sweep.py\"),\n",
                "    \"--tasks\", \",\".join(PILOT_TASKS),\n",
                "    \"--seeds\", \"0\",\n",
                "    \"--runs_dir\", str(RUNS_DIR),\n",
                "    \"--jax_cache_dir\", str(JAX_CACHE_DIR),\n",
                "    \"--budget_steps\", str(BUDGET_STEPS),\n",
                "    \"--num_envs\", str(NUM_ENVS),\n",
                "    \"--episode_length\", str(EPISODE_LENGTH),\n",
                "    \"--num_evals\", str(NUM_EVALS),\n",
                "    \"--learning_rate\", \"4e-4\",\n",
                "    \"--discounting\", \"0.99\",\n",
                "    \"--entropy_cost\", \"5e-3\",\n",
                "    \"--batch_size\", \"512\",\n",
                "    \"--num_minibatches\", \"8\",\n",
                "    \"--num_updates_per_batch\", \"6\",\n",
                "    \"--unroll_length\", \"10\",\n",
                "    \"--max_grad_norm\", \"1.0\",\n",
                "    \"--impl\", \"auto\",\n",
                "    \"--render_seed0\",\n",
                "]\n",
                "\n",
                "# Stream live output line-by-line (filtering any residual Warp overflow spam as fallback)\n",
                "_SPAM_PREFIXES = (\n",
                "    \"solver iterations limit reached\",\n",
                "    \"linesearch iterations limit reached\",\n",
                "    \"To disable the print warning:\",\n",
                ")\n",
                "suppressed_warnings = 0\n",
                "proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n",
                "assert proc.stdout is not None\n",
                "for line in proc.stdout:\n",
                "    if line.lstrip().startswith(_SPAM_PREFIXES):\n",
                "        suppressed_warnings += 1\n",
                "        continue\n",
                "    print(line, end=\"\")\n",
                "ret = proc.wait()\n",
                "if suppressed_warnings > 0:\n",
                "    print(f\"\\n[Note] Filtered {suppressed_warnings:,d} residual Warp solver warning lines from stdout.\")\n",
                "if ret != 0:\n",
                "    raise RuntimeError(f\"Sweep exited with code {ret}\")\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 5. Display task_rankings.csv, plot S(t) + keypoint error, and export paper/slide assets\n",
                "import matplotlib.pyplot as plt\n",
                "import pandas as pd\n",
                "\n",
                "rankings_df = pd.read_csv(RUNS_DIR / \"task_rankings.csv\")\n",
                "display(rankings_df)\n",
                "\n",
                "fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))\n",
                "for task_name in PILOT_TASKS:\n",
                "    hist_path = RUNS_DIR / task_name / \"seed_0\" / \"history.csv\"\n",
                "    if not hist_path.is_file():\n",
                "        continue\n",
                "    df = pd.read_csv(hist_path)\n",
                "    axes[0].plot(df[\"step\"] / 1e6, df[\"episode_success_rate\"] * 100.0, marker=\"o\", label=task_name)\n",
                "    axes[1].plot(df[\"step\"] / 1e6, df[\"mean_final_kp_dist_m\"] * 100.0, marker=\"o\", label=task_name)\n",
                "\n",
                "axes[0].set_title(\"Sustained Episode Success Rate S(t) — Pilot v6\")\n",
                "axes[0].set_xlabel(\"Env Steps (M)\")\n",
                "axes[0].set_ylabel(\"Success Rate (%)\")\n",
                "axes[0].set_ylim(-5, 105)\n",
                "axes[0].axhline(80, color=\"gray\", linestyle=\"--\", alpha=0.5, label=\"80% threshold\")\n",
                "axes[0].legend()\n",
                "axes[0].grid(True, alpha=0.3)\n",
                "\n",
                "axes[1].set_title(\"Mean Final Keypoint Distance — Pilot v6\")\n",
                "axes[1].set_xlabel(\"Env Steps (M)\")\n",
                "axes[1].set_ylabel(\"Keypoint Error (cm)\")\n",
                "axes[1].axhline(3.0, color=\"red\", linestyle=\"--\", alpha=0.7, label=\"Success tol (3 cm)\")\n",
                "axes[1].legend()\n",
                "axes[1].grid(True, alpha=0.3)\n",
                "\n",
                "plt.tight_layout()\n",
                "plt.show()\n",
                "\n",
                "# Auto-export paper/presentation figures (.png/.pdf) + Markdown/LaTeX tables to Drive\n",
                "from scripts.generate_report_assets import generate_report_assets\n",
                "report_dir = generate_report_assets(RUNS_DIR, RUNS_DIR / \"report\")\n",
                "print(\"Saved presentation figures & tables to:\", report_dir)\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 6. Watch saved rollout.mp4 videos and display static keyframe strips\n",
                "from IPython.display import Image, display\n",
                "import mediapy as media\n",
                "\n",
                "for task_name in PILOT_TASKS:\n",
                "    vid_path = RUNS_DIR / task_name / \"seed_0\" / \"rollout.mp4\"\n",
                "    strip_path = RUNS_DIR / task_name / \"seed_0\" / \"rollout_keyframes.png\"\n",
                "    print(f\"=== {task_name} ===\")\n",
                "    if strip_path.is_file():\n",
                "        display(Image(filename=str(strip_path)))\n",
                "    if vid_path.is_file():\n",
                "        vid = media.read_video(str(vid_path))\n",
                "        fps = getattr(getattr(vid, \"metadata\", None), \"fps\", 25) or 25\n",
                "        media.show_video(vid, fps=fps)\n",
                "    else:\n",
                "        print(f\"No video found for {task_name} at {vid_path}\")\n",
            ],
        },
    ]

    nb2 = {
        "cells": nb2_cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "L4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    nb2_path = REPO / "notebooks" / "02_hard_tasks_pilot.ipynb"
    nb2_path.write_text(json.dumps(nb2, indent=1) + "\n", encoding="utf-8")

    # ---- Build Notebook 03 (Phase 1: all-50-task calibration sweep, sharded) ----
    nb3 = build_notebook_03(cell1_install, make_cell2("phase1_calibration_final"))
    nb3_path = REPO / "notebooks" / "03_phase1_50task_sweep.ipynb"
    nb3_path.write_text(json.dumps(nb3, indent=1) + "\n", encoding="utf-8")

    compile(make_cell2("phase1_pilot_v5"), "<cell2>", "exec")
    compile(make_cell2("phase1_calibration_final"), "<cell2_nb3>", "exec")
    for cell in nb3["cells"][3:]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), "<nb3_cell>", "exec")
    print(
        "Synced 01_baseline_push_cube_short.ipynb, updated 02_hard_tasks_pilot.ipynb (Pilot v5) "
        "and built 03_phase1_50task_sweep.ipynb (Phase 1, all registered tasks)."
    )


def build_notebook_03(cell1_install: str, cell2_source: str) -> dict:
    """Phase 1 calibration notebook over every task in TASK_REGISTRY (run one SHARD per tab)."""

    def code(src: str) -> dict:
        return {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": src.splitlines(keepends=True),
        }

    md_intro = [
        "# Phase 1 — Empirical Difficulty Calibration of All 50 Tasks (Method A)\n",
        "\n",
        "Single-task PPO calibration of **every task in `TASK_REGISTRY`** (50 tasks, 7 skill families) under the frozen Pilot v5 setup:\n",
        "- Frozen banked cliff-free Method A reward (`alpha=0.15, beta=0.85`), unified 155-D obs, 8-D delta-position actions.\n",
        "- Frozen PPO: `B=40M`, `num_evals=40`, `H=200`, `lr=4e-4`, `entropy=5e-3`, `updates=6`, `unroll=10`, `max_grad_norm=1.0`, `batch=512`, `minibatches=8`; early stop at `S >= 0.95` for 3 evals.\n",
        "- `NUM_ENVS=2048` on L4/A100 (`512` on T4), `max_contact_points=32`, `iterations=12/16`, Warp `warn_overflow=0`.\n",
        "\n",
        "**How to run (2 passes, 3–4 parallel Colab tabs into ONE shared Drive folder `phase1_calibration_final/`):**\n",
        "1. *Pass 1:* in tab *i* set `SHARD = \"i/4\"`, `SEEDS = \"0\"` (renders `rollout.mp4` + `rollout_keyframes.png` for seed 0). Visually audit all keyframe strips.\n",
        "2. *Pass 2:* `SEEDS = \"1 2\"` (no rendering) in each shard tab.\n",
        "\n",
        "The sweep is resumable: finished `(task, seed)` runs (with `summary.json`) are skipped, and `summary.csv` / `task_rankings.csv` are rebuilt after every job.",
    ]

    cell3_config = '''# 3. Sweep configuration (edit per Colab tab)
SHARD = "0/4"            # this tab's deterministic shard "idx/total" over all registered tasks ("" = all tasks)
SEEDS = "0"              # Pass 1: "0" (renders seed 0) | Pass 2: "1 2"
TASKS = "all"            # "all" or a comma-separated subset, e.g. "PressButton,CloseDrawer"
RENDER_SEED0 = True      # rollout.mp4 + rollout_keyframes.png from best_params on seed 0
NUM_ENVS = None          # None = auto (2048 on L4/A100, 512 on T4)
BUDGET_STEPS = 40_000_000
EPISODE_LENGTH = 200
NUM_EVALS = 40

import subprocess

def _pick_num_envs() -> int:
    """512 on T4 (16 GB), 2048 on L4 (24 GB) & A100 (40/80 GB); 4096 crashed A100 on M=2 scenes."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            text=True,
        ).strip().splitlines()[0]
        return 2048 if float(out) / 1024.0 >= 20 else 512
    except Exception:
        return 512

if NUM_ENVS is None:
    NUM_ENVS = _pick_num_envs()
SEED_LIST = [s for s in SEEDS.replace(",", " ").split() if s]
print(f"SHARD={SHARD or 'all'} | SEEDS={SEED_LIST} | TASKS={TASKS} | NUM_ENVS={NUM_ENVS} | "
      f"BUDGET_STEPS={BUDGET_STEPS:,d} | RUNS_DIR={RUNS_DIR}")
'''

    cell4_registry = '''# 4. Verify the 50-task registry & list this shard's tasks (no physics compile)
from curriculum_learning.rewards import METHOD_A_CONFIG
from curriculum_learning.tasks import TASK_METADATA, TASK_REGISTRY, resolve_impl
from scripts.run_calibration_sweep import _apply_shard, _parse_shard, _parse_tasks
import jax

print(f"Resolved MJX backend: {resolve_impl('auto')} | Devices: {jax.devices()}")
print("Frozen Method A config:", METHOD_A_CONFIG)
print(f"Registered tasks: {len(TASK_REGISTRY)}")
if len(TASK_REGISTRY) != 50:
    print(f"WARNING: expected 50 registered tasks, found {len(TASK_REGISTRY)}")

SHARD_TASKS = _apply_shard(_parse_tasks(TASKS), _parse_shard(SHARD or None))
print(f"\\nShard {SHARD or 'all'} -> {len(SHARD_TASKS)} tasks:")
for name in SHARD_TASKS:
    meta = TASK_METADATA[name]
    print(f"  #{meta['task_id']:>2d} {name:28s} M={meta['num_entities']} {meta['stars']:6s} {meta['skill_family']}")
'''

    cell5_sweep = '''# 5. Run this shard's calibration sweep (one fresh subprocess per (task, seed): 0 MB VRAM leakage)
import sys

cmd = [
    sys.executable,
    str(REPO_DIR / "scripts" / "run_calibration_sweep.py"),
    "--tasks", TASKS,
    "--seeds", *SEED_LIST,
    "--runs_dir", str(RUNS_DIR),
    "--jax_cache_dir", str(JAX_CACHE_DIR),
    "--budget_steps", str(BUDGET_STEPS),
    "--num_envs", str(NUM_ENVS),
    "--episode_length", str(EPISODE_LENGTH),
    "--num_evals", str(NUM_EVALS),
    "--learning_rate", "4e-4",
    "--discounting", "0.99",
    "--entropy_cost", "5e-3",
    "--batch_size", "512",
    "--num_minibatches", "8",
    "--num_updates_per_batch", "6",
    "--unroll_length", "10",
    "--max_grad_norm", "1.0",
    "--impl", "auto",
]
if SHARD:
    cmd += ["--shard", SHARD]
if RENDER_SEED0:
    cmd.append("--render_seed0")

# Stream live output line-by-line (filtering any residual Warp overflow spam as fallback)
_SPAM_PREFIXES = (
    "solver iterations limit reached",
    "linesearch iterations limit reached",
    "To disable the print warning:",
)
suppressed_warnings = 0
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
assert proc.stdout is not None
for line in proc.stdout:
    if line.lstrip().startswith(_SPAM_PREFIXES):
        suppressed_warnings += 1
        continue
    print(line, end="")
ret = proc.wait()
if suppressed_warnings > 0:
    print(f"\\n[Note] Filtered {suppressed_warnings:,d} residual Warp solver warning lines from stdout.")
if ret != 0:
    print(f"[WARN] Sweep exited with code {ret} (some jobs failed; rerun this cell to resume).")
'''

    cell6_results = '''# 6. Rankings across ALL shards so far + this shard's learning curves, then export report assets
import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display

from curriculum_learning.logging_utils import rebuild_phase1_tables

summary_csv, rankings_csv = rebuild_phase1_tables(RUNS_DIR)
rankings_df = pd.read_csv(rankings_csv)
print(f"{len(rankings_df)} tasks with completed runs in {RUNS_DIR}")
display(rankings_df)

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
for task_name in SHARD_TASKS:
    hist_path = RUNS_DIR / task_name / f"seed_{SEED_LIST[0]}" / "history.csv"
    if not hist_path.is_file():
        continue
    df = pd.read_csv(hist_path)
    axes[0].plot(df["step"] / 1e6, df["episode_success_rate"] * 100.0, label=task_name)
    axes[1].plot(df["step"] / 1e6, df["mean_final_kp_dist_m"] * 100.0, label=task_name)
axes[0].set_title(f"Sustained Episode Success S(t) — shard {SHARD or 'all'}, seed {SEED_LIST[0]}")
axes[0].set_xlabel("Env Steps (M)")
axes[0].set_ylabel("Success Rate (%)")
axes[0].set_ylim(-5, 105)
axes[0].axhline(80, color="gray", linestyle="--", alpha=0.5)
axes[1].set_title("Mean Final Keypoint Distance")
axes[1].set_xlabel("Env Steps (M)")
axes[1].set_ylabel("Keypoint Error (cm)")
axes[1].axhline(3.0, color="red", linestyle="--", alpha=0.7, label="Success tol (3 cm)")
for ax in axes:
    ax.grid(True, alpha=0.3)
axes[1].legend(fontsize=7, ncol=2, loc="upper right")
plt.tight_layout()
plt.show()

from scripts.generate_report_assets import generate_report_assets
report_dir = generate_report_assets(RUNS_DIR, RUNS_DIR / "report")
print("Saved presentation figures & tables to:", report_dir)
'''

    cell7_media = '''# 7. Visual audit: seed-0 keyframe strips (and optional videos) for this shard's tasks
from IPython.display import Image, display
import mediapy as media

SHOW_VIDEOS = False  # keyframe strips are enough for the Pass 1 exploit / broken-contact audit

for task_name in SHARD_TASKS:
    run_dir = RUNS_DIR / task_name / "seed_0"
    strip_path = run_dir / "rollout_keyframes.png"
    vid_path = run_dir / "rollout.mp4"
    print(f"=== {task_name} ===")
    if strip_path.is_file():
        display(Image(filename=str(strip_path)))
    else:
        print(f"No keyframe strip at {strip_path}")
    if SHOW_VIDEOS and vid_path.is_file():
        vid = media.read_video(str(vid_path))
        fps = getattr(getattr(vid, "metadata", None), "fps", 25) or 25
        media.show_video(vid, fps=fps)
'''

    cells = [
        {"cell_type": "markdown", "metadata": {}, "source": md_intro},
        code(cell1_install),
        code(cell2_source),
        code(cell3_config),
        code(cell4_registry),
        code(cell5_sweep),
        code(cell6_results),
        code(cell7_media),
    ]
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


if __name__ == "__main__":
    main()
