"""Sync embedded curriculum_learning files into Colab notebooks (01 & 02)."""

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
    "scripts/run_calibration_sweep.py",
    "scripts/generate_report_assets.py",
]


def main() -> None:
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

    # ---- Build Notebook 02 (Pilot v5: banked cliff-free Method A reach, balanced 40M PPO, safe 2048-env cap) ----
    nb2_cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Hard-Task Hyperparameter Pilot v5 (Method A, Phase 1)\n",
                "\n",
                "Validates our **Pilot v5 fixes** before scaling to all 50 tasks (`OpenDrawer` already reached 100.0% / 0.10 cm cleanly in Pilot v2):\n",
                "- **Cliff-free banked Method A reach (`rewards.py`):** Each solved entity permanently banks `1.0` in the reach numerator (`alpha=0.15, beta=0.85`), eliminating the `-0.084/step` reward cliff that caused both `SortTwoCubes` and `StackTwoCubes` to freeze on Cube 1 after `t = 25%`.\n",
                "- **Balanced fixed PPO cadence:** `lr=4e-4, entropy=5e-3, num_updates_per_batch=6, unroll_length=10, max_grad_norm=1.0, batch_size=512, num_minibatches=8, gamma=0.99, H=200, B=40M` (~4× faster optimization than Pilot v4's under-updated schedule while staying stable) + `best_params.pkl`.\n",
                "- **A100/L4 memory-safe throughput:** Caps `NUM_ENVS=2048` on L4 & A100 (`512` on T4) to avoid `4096`-world multi-object crashes, with `max_contact_points=32`, `iterations=12/16`, Warp `warn_overflow=0`, and `320×240` stride-2 (`25 fps`) videos (~22 s/task).\n",
                "\n",
                "Pilot tasks (all using strictly frozen Method A):\n",
                "1. **`PickPlaceCube6DoF`** (Task #16, `★★★★`, $M=1$) — Wide-workspace 3D pick + reachable 6-DoF orientation.\n",
                "2. **`SortTwoCubes`** (Task #39, `★★★`, $M=2$) — Multi-object tabletop sorting under Method A.\n",
                "3. **`StackTwoCubes`** (Task #42, `★★★★`, $M=2$) — Multi-object vertical stacking under Method A.\n",
                "\n",
                "Saves into `phase1_pilot_v5/` on Google Drive so Pilot v1–v4 logs remain untouched for comparison."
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
            "source": make_cell2("phase1_pilot_v5").splitlines(keepends=True),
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
                "# 4. Run the Hard-Task Pilot v5 via subprocess-isolated sweep (0 MB VRAM leakage between tasks!)\n",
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
                "PILOT_TASKS = [\"PickPlaceCube6DoF\", \"SortTwoCubes\", \"StackTwoCubes\"]\n",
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
                "axes[0].set_title(\"Sustained Episode Success Rate S(t) — Pilot v5\")\n",
                "axes[0].set_xlabel(\"Env Steps (M)\")\n",
                "axes[0].set_ylabel(\"Success Rate (%)\")\n",
                "axes[0].set_ylim(-5, 105)\n",
                "axes[0].axhline(80, color=\"gray\", linestyle=\"--\", alpha=0.5, label=\"80% threshold\")\n",
                "axes[0].legend()\n",
                "axes[0].grid(True, alpha=0.3)\n",
                "\n",
                "axes[1].set_title(\"Mean Final Keypoint Distance — Pilot v5\")\n",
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

    compile(make_cell2("phase1_pilot_v5"), "<cell2>", "exec")
    print("Synced 01_baseline_push_cube_short.ipynb and updated 02_hard_tasks_pilot.ipynb (Pilot v5).")


if __name__ == "__main__":
    main()
