"""Generate presentation- and paper-ready figures, Markdown/LaTeX tables, and summary reports.

Reads a Phase 1 calibration directory (from Google Drive or downloaded locally)
containing `summary.csv`, `task_rankings.csv`, and per-run `history.csv` /
`config.json` files, and outputs clean `.png` + `.pdf` charts plus Markdown and
LaTeX tables ready for slides, reports, or papers.

Example:
    python scripts/generate_report_assets.py \
        --phase_dir runs/phase1_calibration \
        --out_dir reports/phase1
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from curriculum_learning.logging_utils import rebuild_phase1_tables


FAMILY_COLORS = {
    "non_prehensile_push": "#1f77b4",
    "surface_reorientation": "#ff7f0e",
    "prehensile_pick_place": "#2ca02c",
    "precision_insertion": "#d62728",
    "articulated_mechanisms": "#9467bd",
    "multi_object_compositional": "#8c564b",
    "multi_stage_mechanical": "#e377c2",
}


def _safe_float(val: Any) -> Optional[float]:
    if val is None or val == "" or str(val).lower() in ("none", "nan"):
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _fmt_steps(val: Optional[float]) -> str:
    if val is None:
        return "--"
    if val >= 1e6:
        return f"{val / 1e6:.2f}M"
    if val >= 1e3:
        return f"{val / 1e3:.0f}k"
    return f"{val:.0f}"


def _read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _load_task_histories(phase_dir: Path, task_name: str) -> List[List[Dict[str, float]]]:
    task_dir = phase_dir / task_name
    if not task_dir.is_dir():
        return []
    histories = []
    for seed_dir in sorted(task_dir.glob("seed_*")):
        hist_file = seed_dir / "history.csv"
        if not hist_file.is_file():
            continue
        rows = []
        for raw in _read_csv_rows(hist_file):
            parsed = {k: (_safe_float(v) or 0.0) for k, v in raw.items()}
            rows.append(parsed)
        if rows:
            histories.append(rows)
    return histories


def _load_hardware_snapshot(phase_dir: Path) -> Dict[str, Any]:
    for cfg_path in sorted(phase_dir.glob("*/*/config.json")):
        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            continue
    return {}


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.png", dpi=220, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_difficulty_spectrum(rankings: List[Dict[str, str]], out_dir: Path) -> None:
    """Horizontal bar chart of tasks sorted by D_auc_mean +/- std, colored by skill family."""
    if not rankings:
        return
    names = [r["task_name"] for r in rankings]
    means = np.array([float(r["D_auc_mean"]) for r in rankings])
    stds = np.array([_safe_float(r.get("D_auc_std")) or 0.0 for r in rankings])
    families = [r.get("skill_family", "unknown") for r in rankings]
    colors = [FAMILY_COLORS.get(fam, "#7f7f7f") for fam in families]

    height = max(3.5, 0.42 * len(names) + 1.5)
    fig, ax = plt.subplots(figsize=(9.5, height))
    y = np.arange(len(names))
    ax.barh(y, means, xerr=stds, color=colors, alpha=0.88, capsize=3, edgecolor="black", linewidth=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 1.05)
    ax.set_xlabel("Empirical Difficulty $D_{\\mathrm{AUC}} = 1 - \\mathrm{AUC}(S)$ (lower = easier)")
    ax.set_title("Phase 1 Empirical Task Difficulty Spectrum (Method A)")
    ax.grid(axis="x", alpha=0.3)

    # Legend for present skill families
    seen = {}
    for fam, col in zip(families, colors):
        if fam not in seen:
            seen[fam] = col
    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=col, edgecolor="black", linewidth=0.5, label=fam.replace("_", " "))
        for fam, col in seen.items()
    ]
    ax.legend(handles=handles, title="Skill Family", loc="lower right", fontsize=8)
    _save_fig(fig, out_dir, "fig1_difficulty_spectrum")


def plot_learning_curves(phase_dir: Path, rankings: List[Dict[str, str]], out_dir: Path) -> None:
    """Mean +/- std learning curves S(t) and mean_final_kp_dist_m across seeds."""
    if not rankings:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    for r in rankings:
        name = r["task_name"]
        histories = _load_task_histories(phase_dir, name)
        if not histories:
            continue
        # Align on common step grid (min length across seeds)
        min_len = min(len(h) for h in histories)
        steps = np.array([histories[0][i]["step"] for i in range(min_len)]) / 1e6
        succ_mat = np.array([[h[i]["episode_success_rate"] * 100.0 for i in range(min_len)] for h in histories])
        kp_mat = np.array([[h[i]["mean_final_kp_dist_m"] * 100.0 for i in range(min_len)] for h in histories])

        succ_mean, succ_std = succ_mat.mean(axis=0), succ_mat.std(axis=0)
        kp_mean, kp_std = kp_mat.mean(axis=0), kp_mat.std(axis=0)

        line = axes[0].plot(steps, succ_mean, marker="o", markersize=3.5, label=f"{name} (D={float(r['D_auc_mean']):.2f})")[0]
        if len(histories) > 1:
            axes[0].fill_between(steps, np.clip(succ_mean - succ_std, 0, 100), np.clip(succ_mean + succ_std, 0, 100), color=line.get_color(), alpha=0.18)

        axes[1].plot(steps, kp_mean, marker="o", markersize=3.5, color=line.get_color(), label=name)
        if len(histories) > 1:
            axes[1].fill_between(steps, np.maximum(kp_mean - kp_std, 0), kp_mean + kp_std, color=line.get_color(), alpha=0.18)

    axes[0].set_title("Sustained Episode Success Rate $S(t)$")
    axes[0].set_xlabel("Environment Steps (Millions)")
    axes[0].set_ylabel("Episode Success Rate (%)")
    axes[0].set_ylim(-5, 105)
    axes[0].axhline(80, color="gray", linestyle="--", alpha=0.5)
    axes[0].legend(fontsize=8, loc="best")
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title("Mean Final Keypoint Error")
    axes[1].set_xlabel("Environment Steps (Millions)")
    axes[1].set_ylabel("Keypoint Distance (cm)")
    axes[1].axhline(3.0, color="red", linestyle="--", alpha=0.6, label="Success tol (3 cm)")
    axes[1].legend(fontsize=8, loc="best")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    _save_fig(fig, out_dir, "fig2_learning_curves")


def plot_speed_vs_ceiling(rankings: List[Dict[str, str]], out_dir: Path) -> None:
    """Scatter plot of D_auc vs S_final showing Easy / Medium / Hard / Unsolvable regions."""
    if not rankings:
        return
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for r in rankings:
        d_auc = float(r["D_auc_mean"])
        s_final = float(r["S_final_mean"]) * 100.0
        fam = r.get("skill_family", "unknown")
        col = FAMILY_COLORS.get(fam, "#7f7f7f")
        ax.scatter(d_auc, s_final, color=col, s=80, edgecolor="black", linewidth=0.7, zorder=3)
        ax.annotate(r["task_name"], (d_auc, s_final), xytext=(6, 4), textcoords="offset points", fontsize=8)

    ax.axhline(60.0, color="red", linestyle="--", alpha=0.6, label="Solvability gate (60%)")
    ax.set_xlim(-0.02, 1.05)
    ax.set_ylim(-5, 108)
    ax.set_xlabel("Difficulty $D_{\\mathrm{AUC}}$ (0 = easiest, 1 = hardest)")
    ax.set_ylabel("Final Episode Success Rate $S_{\\mathrm{final}}$ (%)")
    ax.set_title("Task Difficulty vs. Asymptotic Mastery")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(True, alpha=0.3)
    _save_fig(fig, out_dir, "fig3_difficulty_vs_mastery")


def plot_difficulty_by_family(rankings: List[Dict[str, str]], out_dir: Path) -> None:
    """Per-skill-family strip/mean plot showing difficulty range inside each skill family."""
    grouped: Dict[str, List[float]] = defaultdict(list)
    for r in rankings:
        grouped[r.get("skill_family", "unknown")].append(float(r["D_auc_mean"]))
    if not grouped:
        return

    fams = sorted(grouped.keys())
    fig, ax = plt.subplots(figsize=(8.5, max(3.5, 0.55 * len(fams) + 1.5)))
    for idx, fam in enumerate(fams):
        vals = grouped[fam]
        col = FAMILY_COLORS.get(fam, "#7f7f7f")
        ax.scatter(vals, [idx] * len(vals), color=col, s=75, edgecolor="black", linewidth=0.6, zorder=3)
        ax.plot([min(vals), max(vals)], [idx, idx], color=col, alpha=0.45, linewidth=3, zorder=2)

    ax.set_yticks(range(len(fams)))
    ax.set_yticklabels([f.replace("_", " ") for f in fams], fontsize=9)
    ax.set_xlim(-0.02, 1.05)
    ax.set_xlabel("Empirical Difficulty $D_{\\mathrm{AUC}}$")
    ax.set_title("Difficulty Spread Within Each Skill Family")
    ax.grid(axis="x", alpha=0.3)
    _save_fig(fig, out_dir, "fig4_difficulty_by_family")


def write_tables_and_summary(
    phase_dir: Path,
    rankings: List[Dict[str, str]],
    out_dir: Path,
) -> None:
    """Write Markdown table, LaTeX table, and narrative summary report."""
    # 1. Markdown table
    md_lines = [
        "| Rank | Task | Skill Family | $M$ | Seeds | $D_{\\text{AUC}}$ (mean ± std) | $T_{50}$ | $T_{80}$ | $S_{\\text{final}}$ | Final Err (cm) | Solvable |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for rank, r in enumerate(rankings, start=1):
        d_m = float(r["D_auc_mean"])
        d_s = _safe_float(r.get("D_auc_std")) or 0.0
        s_m = float(r["S_final_mean"]) * 100.0
        kp_cm = (_safe_float(r.get("final_kp_dist_mean")) or 0.0) * 100.0
        t50 = _fmt_steps(_safe_float(r.get("T_50_median")))
        t80 = _fmt_steps(_safe_float(r.get("T_80_median")))
        solv = "Yes" if str(r.get("solvable", "")).lower() == "true" else "No"
        md_lines.append(
            f"| {rank} | `{r['task_name']}` | {r['skill_family']} | {r['num_entities']} | "
            f"{r['n_seeds']} | {d_m:.3f} ± {d_s:.3f} | {t50} | {t80} | {s_m:.1f}% | {kp_cm:.2f} | {solv} |"
        )
    (out_dir / "table_rankings.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # 2. LaTeX table (booktabs)
    tex_lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Phase 1 Empirical Task Difficulty Calibration (Franka Emika Panda, Method A).}",
        "\\label{tab:phase1_rankings}",
        "\\begin{tabular}{rlcccccc}",
        "\\toprule",
        "Rank & Task & $M$ & $D_{\\mathrm{AUC}}$ & $T_{80}$ & $S_{\\mathrm{final}}$ (\\%) & Err (cm) & Solvable \\\\",
        "\\midrule",
    ]
    for rank, r in enumerate(rankings, start=1):
        name_tex = r["task_name"].replace("_", "\\_")
        d_m = float(r["D_auc_mean"])
        d_s = _safe_float(r.get("D_auc_std")) or 0.0
        s_m = float(r["S_final_mean"]) * 100.0
        kp_cm = (_safe_float(r.get("final_kp_dist_mean")) or 0.0) * 100.0
        t80 = _fmt_steps(_safe_float(r.get("T_80_median")))
        solv = "Yes" if str(r.get("solvable", "")).lower() == "true" else "No"
        tex_lines.append(
            f"{rank} & \\texttt{{{name_tex}}} & {r['num_entities']} & "
            f"${d_m:.3f} \\pm {d_s:.3f}$ & {t80} & {s_m:.1f} & {kp_cm:.2f} & {solv} \\\\"
        )
    tex_lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    (out_dir / "table_rankings.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

    # 3. Presentation-ready markdown summary
    cfg = _load_hardware_snapshot(phase_dir)
    n_solvable = sum(1 for r in rankings if str(r.get("solvable", "")).lower() == "true")
    summary_md = [
        "# Phase 1 Difficulty Calibration Report",
        "",
        f"- **Calibrated Tasks:** {len(rankings)} ({n_solvable} solvable at $S_{{\\text{{final}}}} \\ge 60\\%$)",
        f"- **Budget Steps:** `{cfg.get('budget_steps', 'N/A')}` | **Episode Length:** `{cfg.get('episode_length', 'N/A')}`",
        f"- **Hardware / Backend:** `{cfg.get('gpu_name', 'N/A')}` (`impl={cfg.get('impl', 'N/A')}`, `git={cfg.get('git_commit', 'N/A')}`)",
        "",
        "## Empirical Task Rankings",
        "",
        *md_lines,
        "",
        "## Generated Figures",
        "- `fig1_difficulty_spectrum.png` / `.pdf` — Ranked task difficulty bars colored by skill family",
        "- `fig2_learning_curves.png` / `.pdf` — Sustained success $S(t)$ and keypoint error curves",
        "- `fig3_difficulty_vs_mastery.png` / `.pdf` — Difficulty $D_{\\text{AUC}}$ vs. asymptotic mastery $S_{\\text{final}}$",
        "- `fig4_difficulty_by_family.png` / `.pdf` — Difficulty spread within each skill family",
        "- `table_rankings.tex` — Publication-ready LaTeX `booktabs` table",
    ]
    (out_dir / "report_summary.md").write_text("\n".join(summary_md) + "\n", encoding="utf-8")


def generate_report_assets(phase_dir: Path, out_dir: Path) -> Path:
    """Rebuild Phase 1 CSVs and export all presentation/paper figures and tables."""
    phase_dir = Path(phase_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    _, rankings_csv = rebuild_phase1_tables(phase_dir)
    rankings = _read_csv_rows(rankings_csv)

    plot_difficulty_spectrum(rankings, out_dir)
    plot_learning_curves(phase_dir, rankings, out_dir)
    plot_speed_vs_ceiling(rankings, out_dir)
    plot_difficulty_by_family(rankings, out_dir)
    write_tables_and_summary(phase_dir, rankings, out_dir)
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate paper/presentation assets from Phase 1 calibration data.")
    parser.add_argument("--phase_dir", type=str, default="runs/phase1_calibration")
    parser.add_argument("--out_dir", type=str, default="reports/phase1")
    args = parser.parse_args()

    out = generate_report_assets(Path(args.phase_dir), Path(args.out_dir))
    print(f"Generated presentation figures and tables in {out}")


if __name__ == "__main__":
    main()
