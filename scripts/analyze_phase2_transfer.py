"""Phase 2 Multi-Horizon Transfer Analysis & Publication Plotting Script.

Reads Phase 1 From-Scratch runs (`<phase1_dir>/<task>/seed_<s>/history.csv` and/or
`combined_summary_3seed.csv`), Phase 2 fine-tuning runs
(`<transfer_dir>/<condition>/seed_<s>/<task>/history.csv`), and optional zero-shot
scaling results (`zero_shot_results.csv`), and exports:

  - `transfer_summary_by_horizon.csv`
  - `transfer_per_task_by_horizon.csv`
  - `table_phase2_transfer.md`
  - `table_phase2_transfer.tex`
  - `fig5_transfer_by_horizon.{png,pdf}`
  - `fig6_cross_family_heatmap.{png,pdf}`
  - `fig7_ultra_hard_unlock.{png,pdf}`
  - `fig8_zeroshot_scaling.{png,pdf}`

All statistical inference (95% bootstrap CIs and paired sign-flip permutation
p-values) is implemented in pure NumPy with zero SciPy dependency.

Example:
    python scripts/analyze_phase2_transfer.py \
        --phase1_dir runs/phase1_calibration_final \
        --transfer_dir runs/phase2_transfer \
        --zeroshot_csv runs/phase2_zeroshot/zero_shot_results.csv \
        --out_dir reports/phase2_transfer
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from curriculum_learning.phase2_splits import (
    HELD_OUT_ALL,
    HELD_OUT_LEARNABLE,
    HELD_OUT_ULTRA_HARD,
    PRETRAIN_POOLS,
)
from curriculum_learning.tasks import TASK_METADATA

HORIZONS: List[int] = [0, 5_000_000, 10_000_000, 20_000_000, 40_000_000]
DEFAULT_CONDITIONS: List[str] = ["easy", "medium", "hard", "uniform", "curriculum"]

_TRAPEZOID = getattr(np, "trapezoid", getattr(np, "trapz", None))

CONDITION_LABELS: Dict[str, str] = {
    "scratch": "From Scratch",
    "easy": "Easy-Only",
    "medium": "Medium-Only",
    "hard": "Hard-Only",
    "ultra_hard": "Ultra-Hard-Only",
    "uniform": "Uniform Mix",
    "curriculum": "Curriculum",
}

CONDITION_COLORS: Dict[str, str] = {
    "scratch": "#4d4d4d",
    "easy": "#1f77b4",
    "medium": "#ff7f0e",
    "hard": "#d62728",
    "ultra_hard": "#8c564b",
    "uniform": "#9467bd",
    "curriculum": "#2ca02c",
}

CONDITION_MARKERS: Dict[str, str] = {
    "scratch": "s",
    "easy": "o",
    "medium": "^",
    "hard": "D",
    "ultra_hard": "v",
    "uniform": "P",
    "curriculum": "*",
}

FAMILY_SHORT_LABELS: Dict[str, str] = {
    "non_prehensile_push": "Push/Roll",
    "surface_reorientation": "Reorient",
    "toppling_reorientation": "Reorient",
    "prehensile_pick_place": "Pick & Place",
    "precision_insertion": "Precision",
    "articulated_mechanisms": "Articulated",
    "multi_object_compositional": "Multi-Object",
    "multi_stage_mechanical": "Multi-Stage",
    "multi_stage_interdependent": "Multi-Stage",
}


# ---------------------------------------------------------------------------
# Basic parsing & formatting helpers
# ---------------------------------------------------------------------------


def _safe_float(val: Any) -> Optional[float]:
    if val is None or val == "" or str(val).strip().lower() in ("none", "nan", "null"):
        return None
    try:
        out = float(val)
        return None if (np.isnan(out) or np.isinf(out)) else out
    except (TypeError, ValueError):
        return None


def _fmt_horizon(h: int) -> str:
    if h == 0:
        return "0"
    if h >= 1_000_000 and h % 1_000_000 == 0:
        return f"{h // 1_000_000}M"
    if h >= 1_000_000:
        return f"{h / 1e6:.1f}M"
    if h >= 1_000:
        return f"{h / 1e3:.0f}k"
    return str(h)


def _fmt_float(val: Optional[float], decimals: int = 3, signed: bool = False) -> str:
    if val is None:
        return "--"
    fmt = f"{{:{'+' if signed else ''}.{decimals}f}}"
    return fmt.format(val)


def _fmt_pct(val: Optional[float], decimals: int = 1, signed: bool = False) -> str:
    if val is None:
        return "--"
    fmt = f"{{:{'+' if signed else ''}.{decimals}f}}%"
    return fmt.format(val * 100.0)


def _fmt_pval(p: Optional[float]) -> str:
    if p is None:
        return "--"
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"


def _sig_stars(p: Optional[float]) -> str:
    if p is None:
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> Tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    pdf_path = out_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=200, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


# ---------------------------------------------------------------------------
# Family transfer tagging
# ---------------------------------------------------------------------------


def get_pretrain_skill_families(condition: str) -> set[str]:
    """Return the set of skill families represented in `PRETRAIN_POOLS[condition]`."""
    if condition not in PRETRAIN_POOLS:
        return set()
    return {
        TASK_METADATA[t]["skill_family"]
        for t in PRETRAIN_POOLS[condition]
        if t in TASK_METADATA
    }


def is_in_family(condition: str, task: str) -> bool:
    """Return True if `task`'s skill family is present in `PRETRAIN_POOLS[condition]`."""
    if condition == "scratch" or condition not in PRETRAIN_POOLS:
        return False
    if task not in TASK_METADATA:
        return False
    return TASK_METADATA[task]["skill_family"] in get_pretrain_skill_families(condition)


def family_transfer_tag(condition: str, task: str) -> str:
    """Tag a `(condition, task)` pair as `'in_family'`, `'cross_family'`, or `'scratch'`."""
    if condition == "scratch":
        return "scratch"
    return "in_family" if is_in_family(condition, task) else "cross_family"


# ---------------------------------------------------------------------------
# Multi-horizon metric evaluator
# ---------------------------------------------------------------------------


def evaluate_at_horizon(
    history_rows: Sequence[Dict[str, Any]],
    horizon_steps: int,
) -> Dict[str, Any]:
    """Evaluate a single run's `history.csv` rows at a target step horizon.

    Args:
        history_rows: Sequence of row dicts with keys `step`, `episode_success_rate`,
            and optionally `mean_final_kp_dist_m` and `eval_reward`.
        horizon_steps: Target evaluation horizon in environment steps (0, 5M, 10M, 20M, 40M).

    Returns:
        Dict with keys `S_final`, `D_auc`, `T_50`, `final_kp`, `eval_reward`.
    """
    parsed: List[Dict[str, Optional[float]]] = []
    for raw in history_rows:
        step = _safe_float(raw.get("step"))
        succ = _safe_float(raw.get("episode_success_rate"))
        if step is None or succ is None:
            continue
        parsed.append(
            {
                "step": step,
                "episode_success_rate": float(np.clip(succ, 0.0, 1.0)),
                "mean_final_kp_dist_m": _safe_float(raw.get("mean_final_kp_dist_m")),
                "eval_reward": _safe_float(raw.get("eval_reward")),
            }
        )

    if not parsed:
        return {
            "S_final": 0.0,
            "D_auc": 1.0,
            "T_50": None,
            "final_kp": None,
            "eval_reward": None,
        }

    parsed.sort(key=lambda r: float(r["step"]))  # type: ignore[arg-type]

    if horizon_steps == 0:
        row0 = parsed[0]
        s0 = float(row0["episode_success_rate"])  # type: ignore[arg-type]
        return {
            "S_final": s0,
            "D_auc": float(np.clip(1.0 - s0, 0.0, 1.0)),
            "T_50": 0 if s0 >= 0.50 else None,
            "final_kp": row0["mean_final_kp_dist_m"],
            "eval_reward": row0["eval_reward"],
        }

    budget = float(horizon_steps)
    truncated = [r for r in parsed if float(r["step"]) <= budget]  # type: ignore[arg-type]
    if not truncated:
        truncated = [parsed[0]]

    # Build trapezoidal integration curve on [0, horizon_steps]
    curve_steps: List[float] = []
    curve_rates: List[float] = []

    first_step = float(parsed[0]["step"])  # type: ignore[arg-type]
    if first_step > 0.0:
        curve_steps.append(0.0)
        curve_rates.append(0.0)

    reached_or_passed_budget = False
    for idx, row in enumerate(parsed):
        s = float(row["step"])  # type: ignore[arg-type]
        r = float(row["episode_success_rate"])  # type: ignore[arg-type]
        if s <= budget:
            curve_steps.append(s)
            curve_rates.append(r)
            if s == budget:
                reached_or_passed_budget = True
        else:
            reached_or_passed_budget = True
            if idx > 0 and float(parsed[idx - 1]["step"]) < budget:  # type: ignore[arg-type]
                s_prev = float(parsed[idx - 1]["step"])  # type: ignore[arg-type]
                r_prev = float(parsed[idx - 1]["episode_success_rate"])  # type: ignore[arg-type]
                frac = (budget - s_prev) / (s - s_prev)
                r_interp = float(np.clip(r_prev + frac * (r - r_prev), 0.0, 1.0))
                curve_steps.append(budget)
                curve_rates.append(r_interp)
            elif idx == 0:
                curve_steps.append(budget)
                curve_rates.append(r)
            break

    # Plateau imputation if the run early-stopped before horizon_steps with S >= 0.95
    if not reached_or_passed_budget and curve_steps and curve_steps[-1] < budget:
        last_rate = curve_rates[-1]
        if last_rate >= 0.95:
            curve_steps.append(budget)
            curve_rates.append(last_rate)

    if len(curve_steps) >= 2:
        area = float(
            _TRAPEZOID(
                np.asarray(curve_rates, dtype=np.float64),
                np.asarray(curve_steps, dtype=np.float64),
            )
        )
        d_auc = float(np.clip(1.0 - area / budget, 0.0, 1.0))
    else:
        d_auc = float(np.clip(1.0 - curve_rates[-1], 0.0, 1.0))

    trunc_rates = [float(r["episode_success_rate"]) for r in truncated]  # type: ignore[arg-type]
    s_final = float(np.mean(trunc_rates[-3:])) if len(trunc_rates) >= 3 else float(np.mean(trunc_rates))

    t_50: Optional[int] = None
    for row in truncated:
        if float(row["episode_success_rate"]) >= 0.50:  # type: ignore[arg-type]
            t_50 = int(round(float(row["step"])))  # type: ignore[arg-type]
            break

    last_trunc = truncated[-1]
    return {
        "S_final": s_final,
        "D_auc": d_auc,
        "T_50": t_50,
        "final_kp": last_trunc["mean_final_kp_dist_m"],
        "eval_reward": last_trunc["eval_reward"],
    }


# ---------------------------------------------------------------------------
# Pure-NumPy statistics (zero SciPy dependency)
# ---------------------------------------------------------------------------


def bootstrap_ci(
    values: Sequence[Optional[float]],
    n_resamples: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Compute (mean, ci_low, ci_high) via percentile bootstrap in pure NumPy."""
    clean = [float(v) for v in values if v is not None and np.isfinite(float(v))]
    if not clean:
        return None, None, None
    arr = np.asarray(clean, dtype=np.float64)
    mean_val = float(np.mean(arr))
    if len(arr) == 1:
        return mean_val, mean_val, mean_val
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    boot_means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return mean_val, float(lo), float(hi)


def paired_sign_flip_pvalue(
    diffs: Sequence[Optional[float]],
    n_permutations: int = 10000,
    seed: int = 0,
) -> Optional[float]:
    """Two-sided paired sign-flip permutation p-value in pure NumPy.

    Uses exact enumeration over all 2^n sign assignments when n <= 14
    (covering the 14 held-out tasks exactly), and Monte Carlo sampling
    with fixed RNG seed when n > 14.
    """
    clean = [float(d) for d in diffs if d is not None and np.isfinite(float(d))]
    n = len(clean)
    if n == 0:
        return None
    arr = np.asarray(clean, dtype=np.float64)
    obs = abs(float(np.mean(arr)))
    if obs <= 1e-15:
        return 1.0

    if n <= 14:
        # Exact enumeration: 2^n sign vectors in {-1, +1}^n
        n_total = 1 << n
        bits = (np.arange(n_total, dtype=np.uint32)[:, None] >> np.arange(n, dtype=np.uint32)) & 1
        signs = bits.astype(np.float64) * 2.0 - 1.0
        perm_means = np.abs((signs @ arr) / float(n))
        exceed = int(np.sum(perm_means >= obs - 1e-12))
        return float(exceed / n_total)

    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_permutations, n))
    perm_means = np.abs((signs @ arr) / float(n))
    exceed = int(np.sum(perm_means >= obs - 1e-12))
    return float((exceed + 1) / (n_permutations + 1))


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def _read_csv_dicts(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        return []
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_phase1_data(
    phase1_dir: Path,
    tasks: Sequence[str],
) -> Tuple[Dict[str, List[List[Dict[str, str]]]], Dict[str, List[Dict[str, Any]]]]:
    """Load Phase 1 scratch `history.csv` files and optional `combined_summary_3seed.csv`."""
    histories: Dict[str, List[List[Dict[str, str]]]] = {}
    for task in tasks:
        task_dir = phase1_dir / task
        if not task_dir.is_dir():
            continue
        task_hists: List[List[Dict[str, str]]] = []
        for seed_dir in sorted(task_dir.glob("seed_*")):
            rows = _read_csv_dicts(seed_dir / "history.csv")
            if rows:
                task_hists.append(rows)
        if task_hists:
            histories[task] = task_hists

    summary_fallback: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for fname in ("combined_summary_3seed.csv", "summary.csv"):
        csv_path = phase1_dir / fname
        if csv_path.is_file():
            for row in _read_csv_dicts(csv_path):
                t = row.get("task_name") or row.get("task")
                if t in tasks:
                    summary_fallback[t].append(
                        {
                            "S_final": _safe_float(row.get("S_final")),
                            "D_auc": _safe_float(row.get("D_auc")),
                            "T_50": _safe_float(row.get("T_50")),
                            "final_kp": _safe_float(
                                row.get("final_kp_dist_m") or row.get("mean_final_kp_dist_m")
                            ),
                            "budget_steps": _safe_float(row.get("budget_steps")) or 40_000_000.0,
                        }
                    )
            break

    return histories, summary_fallback


def load_transfer_data(
    transfer_dir: Path,
    tasks: Sequence[str],
    conditions: Optional[Sequence[str]] = None,
) -> Tuple[List[str], Dict[str, Dict[str, List[List[Dict[str, str]]]]]]:
    """Load Phase 2 transfer `<transfer_dir>/<condition>/seed_<s>/<task>/history.csv`."""
    if conditions is None:
        discovered: List[str] = []
        if transfer_dir.is_dir():
            dir_names = {p.name for p in transfer_dir.iterdir() if p.is_dir()}
            for c in DEFAULT_CONDITIONS:
                if c in dir_names:
                    discovered.append(c)
            for c in sorted(dir_names):
                if c not in discovered and c != "scratch":
                    discovered.append(c)
        cond_list = discovered
    else:
        cond_list = [c for c in conditions if c != "scratch"]

    data: Dict[str, Dict[str, List[List[Dict[str, str]]]]] = {c: {} for c in cond_list}
    for cond in cond_list:
        cond_dir = transfer_dir / cond
        if not cond_dir.is_dir():
            continue
        seed_dirs = sorted(cond_dir.glob("seed_*"))
        for task in tasks:
            task_hists: List[List[Dict[str, str]]] = []
            for seed_dir in seed_dirs:
                rows = _read_csv_dicts(seed_dir / task / "history.csv")
                if rows:
                    task_hists.append(rows)
            if task_hists:
                data[cond][task] = task_hists

    return cond_list, data


def _parse_ckpt_steps(raw_ckpt: Any) -> Optional[int]:
    if raw_ckpt is None:
        return None
    s = str(raw_ckpt).strip()
    if not s:
        return None
    # Match patterns like "ckpt_40M", "ckpt_80M.pkl", "40M", "40m"
    m = re.search(r"(\d+(?:\.\d+)?)\s*[mM]\b", s)
    if m:
        return int(round(float(m.group(1)) * 1_000_000))
    m_k = re.search(r"(\d+(?:\.\d+)?)\s*[kK]\b", s)
    if m_k:
        return int(round(float(m_k.group(1)) * 1_000))
    val = _safe_float(s)
    if val is not None:
        return int(round(val))
    return None


def load_zeroshot_data(zeroshot_csv: Optional[Path]) -> List[Dict[str, Any]]:
    """Parse optional `zero_shot_results.csv` with flexible column matching."""
    if zeroshot_csv is None or not zeroshot_csv.is_file():
        return []
    out: List[Dict[str, Any]] = []
    for row in _read_csv_dicts(zeroshot_csv):
        cond = (row.get("condition") or "").strip()
        task = (row.get("task_name") or row.get("task") or "").strip()
        ckpt_raw = (
            row.get("checkpoint")
            or row.get("ckpt")
            or row.get("pretrain_steps")
            or row.get("ckpt_name")
        )
        ckpt_steps = _parse_ckpt_steps(ckpt_raw)
        succ = _safe_float(
            row.get("episode_success_rate")
            or row.get("success_rate")
            or row.get("S_zero_shot")
            or row.get("S_final")
        )
        kp = _safe_float(
            row.get("mean_final_kp_dist_m")
            or row.get("final_kp_dist_m")
            or row.get("kp_dist_m")
        )
        if not cond or ckpt_steps is None or succ is None:
            continue
        out.append(
            {
                "condition": cond,
                "task_name": task,
                "seed": row.get("seed", ""),
                "checkpoint": str(ckpt_raw),
                "ckpt_steps": ckpt_steps,
                "episode_success_rate": float(np.clip(succ, 0.0, 1.0)),
                "mean_final_kp_dist_m": kp,
            }
        )
    return out


# ---------------------------------------------------------------------------
# Metric aggregation across seeds, tasks, horizons, and subsets
# ---------------------------------------------------------------------------


def _aggregate_seed_metrics(evals: List[Dict[str, Any]]) -> Dict[str, Any]:
    s_vals = [float(e["S_final"]) for e in evals if e.get("S_final") is not None]
    d_vals = [float(e["D_auc"]) for e in evals if e.get("D_auc") is not None]
    kp_vals = [float(e["final_kp"]) for e in evals if e.get("final_kp") is not None]
    t50_vals = [float(e["T_50"]) for e in evals if e.get("T_50") is not None]
    return {
        "n_seeds": len(evals),
        "S_final": float(np.mean(s_vals)) if s_vals else None,
        "D_auc": float(np.mean(d_vals)) if d_vals else None,
        "final_kp": float(np.mean(kp_vals)) if kp_vals else None,
        "T_50": float(np.median(t50_vals)) if t50_vals else None,
    }


def compute_per_task_records(
    phase1_histories: Dict[str, List[List[Dict[str, str]]]],
    phase1_fallback: Dict[str, List[Dict[str, Any]]],
    transfer_histories: Dict[str, Dict[str, List[List[Dict[str, str]]]]],
    conditions: Sequence[str],
    tasks: Sequence[str],
    horizons: Sequence[int],
) -> List[Dict[str, Any]]:
    """Compute matched per-(condition, task, horizon) metrics and transfer gains."""
    # 1. Scratch metrics at each (task, horizon)
    scratch_map: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for task in tasks:
        hists = phase1_histories.get(task, [])
        for h in horizons:
            if hists:
                evals = [evaluate_at_horizon(rows, h) for rows in hists]
                scratch_map[(task, h)] = _aggregate_seed_metrics(evals)
            elif task in phase1_fallback and h == max(horizons):
                fb_rows = [
                    {
                        "S_final": r["S_final"],
                        "D_auc": r["D_auc"],
                        "T_50": r["T_50"],
                        "final_kp": r["final_kp"],
                    }
                    for r in phase1_fallback[task]
                    if r.get("D_auc") is not None
                ]
                if fb_rows:
                    scratch_map[(task, h)] = _aggregate_seed_metrics(fb_rows)

    records: List[Dict[str, Any]] = []
    learnable_set = set(HELD_OUT_LEARNABLE)
    ultra_hard_set = set(HELD_OUT_ULTRA_HARD)

    # Add scratch records
    for task in tasks:
        fam = TASK_METADATA.get(task, {}).get("skill_family", "unknown")
        tier = "learnable" if task in learnable_set else ("ultra_hard" if task in ultra_hard_set else "other")
        for h in horizons:
            sm = scratch_map.get((task, h))
            if sm is None:
                continue
            records.append(
                {
                    "condition": "scratch",
                    "task_name": task,
                    "skill_family": fam,
                    "task_tier": tier,
                    "in_family": False,
                    "family_transfer": "scratch",
                    "horizon_steps": h,
                    "n_seeds": sm["n_seeds"],
                    "S_final": sm["S_final"],
                    "D_auc": sm["D_auc"],
                    "T_50": sm["T_50"],
                    "final_kp": sm["final_kp"],
                    "delta_D_auc": 0.0,
                    "delta_S_final": 0.0,
                    "t50_speedup": 1.0 if sm["T_50"] is not None else None,
                }
            )

    # Add pretrained condition records with matched transfer gains vs scratch
    for cond in conditions:
        cond_tasks = transfer_histories.get(cond, {})
        for task in tasks:
            hists = cond_tasks.get(task, [])
            if not hists:
                continue
            fam = TASK_METADATA.get(task, {}).get("skill_family", "unknown")
            tier = "learnable" if task in learnable_set else ("ultra_hard" if task in ultra_hard_set else "other")
            in_fam = is_in_family(cond, task)
            fam_tag = family_transfer_tag(cond, task)

            for h in horizons:
                evals = [evaluate_at_horizon(rows, h) for rows in hists]
                agg = _aggregate_seed_metrics(evals)
                sm = scratch_map.get((task, h))

                delta_d: Optional[float] = None
                delta_s: Optional[float] = None
                speedup: Optional[float] = None
                if sm is not None:
                    if sm["D_auc"] is not None and agg["D_auc"] is not None:
                        delta_d = float(sm["D_auc"] - agg["D_auc"])
                    if sm["S_final"] is not None and agg["S_final"] is not None:
                        delta_s = float(agg["S_final"] - sm["S_final"])
                    if (
                        sm["T_50"] is not None
                        and agg["T_50"] is not None
                        and agg["T_50"] > 0.0
                    ):
                        speedup = float(sm["T_50"] / agg["T_50"])

                records.append(
                    {
                        "condition": cond,
                        "task_name": task,
                        "skill_family": fam,
                        "task_tier": tier,
                        "in_family": in_fam,
                        "family_transfer": fam_tag,
                        "horizon_steps": h,
                        "n_seeds": agg["n_seeds"],
                        "S_final": agg["S_final"],
                        "D_auc": agg["D_auc"],
                        "T_50": agg["T_50"],
                        "final_kp": agg["final_kp"],
                        "delta_D_auc": delta_d,
                        "delta_S_final": delta_s,
                        "t50_speedup": speedup,
                    }
                )

    return records


def compute_summary_rows(
    records: Sequence[Dict[str, Any]],
    conditions: Sequence[str],
    horizons: Sequence[int],
    n_bootstrap: int = 1000,
    n_permutations: int = 10000,
    rng_seed: int = 0,
) -> List[Dict[str, Any]]:
    """Aggregate per-task records into subset-level summary rows with 95% CIs and p-values."""
    subsets = [
        ("all_14", lambda r: True),
        ("learnable_8", lambda r: r["task_tier"] == "learnable"),
        ("ultra_hard_6", lambda r: r["task_tier"] == "ultra_hard"),
        ("in_family", lambda r: r["family_transfer"] == "in_family"),
        ("cross_family", lambda r: r["family_transfer"] == "cross_family"),
    ]

    all_conds = ["scratch"] + list(conditions)
    summary_rows: List[Dict[str, Any]] = []

    for subset_name, pred in subsets:
        for cond in all_conds:
            if cond == "scratch" and subset_name in ("in_family", "cross_family"):
                continue
            for h in horizons:
                sub = [
                    r
                    for r in records
                    if r["condition"] == cond and r["horizon_steps"] == h and pred(r)
                ]
                if not sub:
                    continue

                s_mean, s_lo, s_hi = bootstrap_ci(
                    [r["S_final"] for r in sub], n_resamples=n_bootstrap, seed=rng_seed
                )
                d_mean, d_lo, d_hi = bootstrap_ci(
                    [r["D_auc"] for r in sub], n_resamples=n_bootstrap, seed=rng_seed
                )
                dd_mean, dd_lo, dd_hi = bootstrap_ci(
                    [r["delta_D_auc"] for r in sub], n_resamples=n_bootstrap, seed=rng_seed
                )
                ds_mean, ds_lo, ds_hi = bootstrap_ci(
                    [r["delta_S_final"] for r in sub], n_resamples=n_bootstrap, seed=rng_seed
                )
                kp_vals = [float(r["final_kp"]) * 100.0 for r in sub if r["final_kp"] is not None]
                kp_mean = float(np.mean(kp_vals)) if kp_vals else None
                sp_vals = [float(r["t50_speedup"]) for r in sub if r["t50_speedup"] is not None]
                sp_med = float(np.median(sp_vals)) if sp_vals else None

                if cond == "scratch":
                    p_d = None
                    p_s = None
                else:
                    p_d = paired_sign_flip_pvalue(
                        [r["delta_D_auc"] for r in sub],
                        n_permutations=n_permutations,
                        seed=rng_seed,
                    )
                    p_s = paired_sign_flip_pvalue(
                        [r["delta_S_final"] for r in sub],
                        n_permutations=n_permutations,
                        seed=rng_seed,
                    )

                summary_rows.append(
                    {
                        "condition": cond,
                        "subset": subset_name,
                        "horizon_steps": h,
                        "n_tasks": len(sub),
                        "S_final_mean": s_mean,
                        "S_final_ci_lo": s_lo,
                        "S_final_ci_hi": s_hi,
                        "D_auc_mean": d_mean,
                        "D_auc_ci_lo": d_lo,
                        "D_auc_ci_hi": d_hi,
                        "delta_D_auc_mean": dd_mean,
                        "delta_D_auc_ci_lo": dd_lo,
                        "delta_D_auc_ci_hi": dd_hi,
                        "delta_S_final_mean": ds_mean,
                        "delta_S_final_ci_lo": ds_lo,
                        "delta_S_final_ci_hi": ds_hi,
                        "t50_speedup_median": sp_med,
                        "final_kp_cm_mean": kp_mean,
                        "p_vs_scratch_D_auc": p_d,
                        "p_vs_scratch_S_final": p_s,
                    }
                )

    return summary_rows


def compute_pairwise_comparisons(
    records: Sequence[Dict[str, Any]],
    conditions: Sequence[str],
    horizons: Sequence[int],
    n_bootstrap: int = 1000,
    n_permutations: int = 10000,
    rng_seed: int = 0,
) -> List[Dict[str, Any]]:
    """Compute paired sign-flip tests for condition vs scratch, hard vs easy, curriculum vs uniform."""
    # Index records by (condition, horizon, task)
    by_key: Dict[Tuple[str, int, str], Dict[str, Any]] = {
        (r["condition"], int(r["horizon_steps"]), r["task_name"]): r for r in records
    }
    tasks_present = sorted({r["task_name"] for r in records})

    pairs: List[Tuple[str, str]] = [(c, "scratch") for c in conditions]
    if "hard" in conditions and "easy" in conditions:
        pairs.append(("hard", "easy"))
    if "curriculum" in conditions and "uniform" in conditions:
        pairs.append(("curriculum", "uniform"))

    results: List[Dict[str, Any]] = []
    for cond_a, cond_b in pairs:
        for h in horizons:
            diffs_d: List[float] = []
            diffs_s: List[float] = []
            for t in tasks_present:
                ra = by_key.get((cond_a, h, t))
                rb = by_key.get((cond_b, h, t))
                if ra is None or rb is None:
                    continue
                if ra["D_auc"] is not None and rb["D_auc"] is not None:
                    # Positive = cond_a learns faster (lower D_auc) than cond_b
                    diffs_d.append(float(rb["D_auc"] - ra["D_auc"]))
                if ra["S_final"] is not None and rb["S_final"] is not None:
                    diffs_s.append(float(ra["S_final"] - rb["S_final"]))

            if not diffs_d and not diffs_s:
                continue

            dd_m, dd_lo, dd_hi = bootstrap_ci(diffs_d, n_resamples=n_bootstrap, seed=rng_seed)
            ds_m, ds_lo, ds_hi = bootstrap_ci(diffs_s, n_resamples=n_bootstrap, seed=rng_seed)
            p_d = paired_sign_flip_pvalue(diffs_d, n_permutations=n_permutations, seed=rng_seed)
            p_s = paired_sign_flip_pvalue(diffs_s, n_permutations=n_permutations, seed=rng_seed)
            results.append(
                {
                    "comparison": f"{cond_a}_vs_{cond_b}",
                    "cond_a": cond_a,
                    "cond_b": cond_b,
                    "horizon_steps": h,
                    "n_tasks": max(len(diffs_d), len(diffs_s)),
                    "diff_D_auc_mean": dd_m,
                    "diff_D_auc_ci_lo": dd_lo,
                    "diff_D_auc_ci_hi": dd_hi,
                    "p_D_auc": p_d,
                    "diff_S_final_mean": ds_m,
                    "diff_S_final_ci_lo": ds_lo,
                    "diff_S_final_ci_hi": ds_hi,
                    "p_S_final": p_s,
                }
            )
    return results


# ---------------------------------------------------------------------------
# CSV, Markdown, and LaTeX table exporters
# ---------------------------------------------------------------------------


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_tables(
    summary_rows: Sequence[Dict[str, Any]],
    pairwise_rows: Sequence[Dict[str, Any]],
    conditions: Sequence[str],
    horizons: Sequence[int],
    out_dir: Path,
) -> Tuple[Path, Path]:
    """Write `table_phase2_transfer.md` and `table_phase2_transfer.tex`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    max_h = max(horizons)
    max_h_label = _fmt_horizon(max_h)

    idx: Dict[Tuple[str, str, int], Dict[str, Any]] = {
        (r["condition"], r["subset"], int(r["horizon_steps"])): r for r in summary_rows
    }
    all_conds = ["scratch"] + list(conditions)

    # ---------------- Markdown ----------------
    md: List[str] = [
        "# Phase 2 Multi-Horizon Transfer Evaluation Summary",
        "",
        "## 1. Transfer Performance Across Horizons (All 14 Held-Out Tasks)",
        "",
        "| Condition | "
        + " | ".join(f"$S_{{\\text{{final}}}}$ @{_fmt_horizon(h)}" for h in horizons)
        + f" | $D_{{\\text{{AUC}}}}$ @{max_h_label} | $\\Delta D_{{\\text{{AUC}}}}$ @{max_h_label} (95% CI) | $p$ vs Scratch |",
        "|---|" + "|".join(["---:"] * (len(horizons) + 3)) + "|",
    ]
    for cond in all_conds:
        s_cells = []
        for h in horizons:
            row = idx.get((cond, "all_14", h))
            s_cells.append(_fmt_pct(row["S_final_mean"]) if row else "--")
        rmax = idx.get((cond, "all_14", max_h))
        if rmax:
            d_cell = _fmt_float(rmax["D_auc_mean"], 3)
            if cond == "scratch":
                dd_cell = "0.000 (ref)"
                p_cell = "--"
            else:
                dd_cell = (
                    f"{_fmt_float(rmax['delta_D_auc_mean'], 3, signed=True)} "
                    f"[{_fmt_float(rmax['delta_D_auc_ci_lo'], 3, signed=True)}, "
                    f"{_fmt_float(rmax['delta_D_auc_ci_hi'], 3, signed=True)}]"
                )
                p_cell = f"{_fmt_pval(rmax['p_vs_scratch_D_auc'])}{_sig_stars(rmax['p_vs_scratch_D_auc'])}"
        else:
            d_cell, dd_cell, p_cell = "--", "--", "--"
        label = CONDITION_LABELS.get(cond, cond)
        md.append(f"| **{label}** | " + " | ".join(s_cells) + f" | {d_cell} | {dd_cell} | {p_cell} |")

    md.extend(
        [
            "",
            f"## 2. Subset Breakdown at {max_h_label} Steps (Learnable, Ultra-Hard, In-Family, Cross-Family)",
            "",
            "| Condition | Learnable (8) $\\Delta D_{\\text{AUC}}$ | Ultra-Hard (6) $S_{\\text{final}}$ | In-Family $\\Delta D_{\\text{AUC}}$ | Cross-Family $\\Delta D_{\\text{AUC}}$ | Median $T_{50}$ Speedup |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for cond in all_conds:
        r_learn = idx.get((cond, "learnable_8", max_h))
        r_uh = idx.get((cond, "ultra_hard_6", max_h))
        r_in = idx.get((cond, "in_family", max_h))
        r_out = idx.get((cond, "cross_family", max_h))
        r_all = idx.get((cond, "all_14", max_h))
        label = CONDITION_LABELS.get(cond, cond)
        sp = (
            f"{r_all['t50_speedup_median']:.2f}x"
            if (r_all and r_all.get("t50_speedup_median") is not None)
            else "--"
        )
        md.append(
            f"| **{label}** | "
            f"{_fmt_float(r_learn['delta_D_auc_mean'], 3, signed=True) if r_learn else '--'} | "
            f"{_fmt_pct(r_uh['S_final_mean']) if r_uh else '--'} | "
            f"{_fmt_float(r_in['delta_D_auc_mean'], 3, signed=True) if r_in else '--'} | "
            f"{_fmt_float(r_out['delta_D_auc_mean'], 3, signed=True) if r_out else '--'} | "
            f"{sp} |"
        )

    md.extend(
        [
            "",
            f"## 3. Paired Sign-Flip Permutation Tests at {max_h_label} Steps",
            "",
            "| Comparison | $N$ | $\\Delta D_{\\text{AUC}}$ (95% CI) | $p$ ($D_{\\text{AUC}}$) | $\\Delta S_{\\text{final}}$ (95% CI) | $p$ ($S_{\\text{final}}$) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for pr in pairwise_rows:
        if int(pr["horizon_steps"]) != max_h:
            continue
        lbl_a = CONDITION_LABELS.get(pr["cond_a"], pr["cond_a"])
        lbl_b = CONDITION_LABELS.get(pr["cond_b"], pr["cond_b"])
        dd_str = (
            f"{_fmt_float(pr['diff_D_auc_mean'], 3, signed=True)} "
            f"[{_fmt_float(pr['diff_D_auc_ci_lo'], 3, signed=True)}, "
            f"{_fmt_float(pr['diff_D_auc_ci_hi'], 3, signed=True)}]"
        )
        ds_str = (
            f"{_fmt_pct(pr['diff_S_final_mean'], 1, signed=True)} "
            f"[{_fmt_pct(pr['diff_S_final_ci_lo'], 1, signed=True)}, "
            f"{_fmt_pct(pr['diff_S_final_ci_hi'], 1, signed=True)}]"
        )
        md.append(
            f"| {lbl_a} vs {lbl_b} | {pr['n_tasks']} | {dd_str} | "
            f"{_fmt_pval(pr['p_D_auc'])}{_sig_stars(pr['p_D_auc'])} | "
            f"{ds_str} | {_fmt_pval(pr['p_S_final'])}{_sig_stars(pr['p_S_final'])} |"
        )

    md_path = out_dir / "table_phase2_transfer.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    # ---------------- LaTeX ----------------
    col_spec = "l" + "r" * (len(horizons) + 3)
    h_headers = " & ".join(f"$S_{{{_fmt_horizon(h)}}}$" for h in horizons)
    tex: List[str] = [
        "% Auto-generated by scripts/analyze_phase2_transfer.py",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Phase 2 multi-horizon transfer performance across all 14 held-out tasks. "
        "$\\Delta D_{\\mathrm{AUC}} = D_{\\mathrm{AUC}}^{\\mathrm{scratch}} - D_{\\mathrm{AUC}}^{\\mathrm{pretrain}}$ "
        "(positive indicates faster learning than scratch). 95\\% bootstrap CIs (1000 resamples) and "
        "paired sign-flip permutation $p$-values are reported.}",
        "\\label{tab:phase2_transfer}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
        f"Condition & {h_headers} & $D_{{\\mathrm{{AUC}}}}$ & $\\Delta D_{{\\mathrm{{AUC}}}}$ (95\\% CI) & $p$ \\\\",
        "\\midrule",
    ]
    for cond in all_conds:
        s_cells = []
        for h in horizons:
            row = idx.get((cond, "all_14", h))
            s_cells.append(_fmt_pct(row["S_final_mean"]).replace("%", "\\%") if row else "--")
        rmax = idx.get((cond, "all_14", max_h))
        if rmax:
            d_cell = _fmt_float(rmax["D_auc_mean"], 3)
            if cond == "scratch":
                dd_cell = "0.000 (ref)"
                p_cell = "--"
            else:
                dd_cell = (
                    f"{_fmt_float(rmax['delta_D_auc_mean'], 3, signed=True)} "
                    f"[{_fmt_float(rmax['delta_D_auc_ci_lo'], 3, signed=True)}, "
                    f"{_fmt_float(rmax['delta_D_auc_ci_hi'], 3, signed=True)}]"
                )
                p_cell = f"{_fmt_pval(rmax['p_vs_scratch_D_auc'])}{_sig_stars(rmax['p_vs_scratch_D_auc'])}"
        else:
            d_cell, dd_cell, p_cell = "--", "--", "--"
        label = CONDITION_LABELS.get(cond, cond).replace("_", "\\_")
        tex.append(f"{label} & " + " & ".join(s_cells) + f" & {d_cell} & {dd_cell} & {p_cell} \\\\")

    tex.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
        ]
    )
    tex_path = out_dir / "table_phase2_transfer.tex"
    tex_path.write_text("\n".join(tex) + "\n", encoding="utf-8")
    return md_path, tex_path


# ---------------------------------------------------------------------------
# Publication Figures (fig5 - fig8)
# ---------------------------------------------------------------------------


def plot_fig5_transfer_by_horizon(
    summary_rows: Sequence[Dict[str, Any]],
    conditions: Sequence[str],
    horizons: Sequence[int],
    out_dir: Path,
) -> Tuple[Path, Path]:
    """Fig 5: 2-panel Mean S_final and Mean Delta-D_auc across horizons with 95% CIs."""
    idx: Dict[Tuple[str, int], Dict[str, Any]] = {
        (r["condition"], int(r["horizon_steps"])): r
        for r in summary_rows
        if r["subset"] == "all_14"
    }

    x = np.arange(len(horizons), dtype=np.float64)
    x_labels = [_fmt_horizon(h) for h in horizons]
    all_conds = ["scratch"] + list(conditions)

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0))

    # Left panel: Mean S_final (%)
    ax0 = axes[0]
    for cond in all_conds:
        means, los, his = [], [], []
        valid_x = []
        for i, h in enumerate(horizons):
            row = idx.get((cond, h))
            if row and row["S_final_mean"] is not None:
                valid_x.append(x[i])
                means.append(row["S_final_mean"] * 100.0)
                los.append((row["S_final_ci_lo"] if row["S_final_ci_lo"] is not None else row["S_final_mean"]) * 100.0)
                his.append((row["S_final_ci_hi"] if row["S_final_ci_hi"] is not None else row["S_final_mean"]) * 100.0)
        if not valid_x:
            continue
        vx = np.asarray(valid_x)
        vm = np.asarray(means)
        vlo = np.asarray(los)
        vhi = np.asarray(his)
        col = CONDITION_COLORS.get(cond, "#333333")
        mk = CONDITION_MARKERS.get(cond, "o")
        ls = "--" if cond == "scratch" else "-"
        lw = 2.2 if cond in ("curriculum", "hard", "scratch") else 1.8
        ax0.plot(vx, vm, color=col, marker=mk, markersize=6, linestyle=ls, linewidth=lw, label=CONDITION_LABELS.get(cond, cond))
        ax0.fill_between(vx, np.clip(vlo, 0.0, 100.0), np.clip(vhi, 0.0, 100.0), color=col, alpha=0.14)

    ax0.set_xticks(x)
    ax0.set_xticklabels(x_labels)
    ax0.set_xlabel("Fine-Tuning Budget (Environment Steps)")
    ax0.set_ylabel("Mean Held-Out Success Rate $S_{\\mathrm{final}}$ (%)")
    ax0.set_title("Multi-Horizon Held-Out Mastery (14 Tasks)")
    ax0.set_ylim(-3, 105)
    ax0.grid(True, alpha=0.3)
    ax0.legend(fontsize=8.5, loc="upper left", frameon=True)

    # Right panel: Mean Delta D_auc
    ax1 = axes[1]
    ax1.axhline(0.0, color=CONDITION_COLORS["scratch"], linestyle="--", linewidth=1.6, label="From Scratch (ref = 0)")
    for cond in conditions:
        means, los, his = [], [], []
        valid_x = []
        for i, h in enumerate(horizons):
            row = idx.get((cond, h))
            if row and row["delta_D_auc_mean"] is not None:
                valid_x.append(x[i])
                means.append(row["delta_D_auc_mean"])
                los.append(row["delta_D_auc_ci_lo"] if row["delta_D_auc_ci_lo"] is not None else row["delta_D_auc_mean"])
                his.append(row["delta_D_auc_ci_hi"] if row["delta_D_auc_ci_hi"] is not None else row["delta_D_auc_mean"])
        if not valid_x:
            continue
        vx = np.asarray(valid_x)
        vm = np.asarray(means)
        vlo = np.asarray(los)
        vhi = np.asarray(his)
        col = CONDITION_COLORS.get(cond, "#333333")
        mk = CONDITION_MARKERS.get(cond, "o")
        lw = 2.2 if cond in ("curriculum", "hard") else 1.8
        ax1.plot(vx, vm, color=col, marker=mk, markersize=6, linewidth=lw, label=CONDITION_LABELS.get(cond, cond))
        ax1.fill_between(vx, vlo, vhi, color=col, alpha=0.14)

    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels)
    ax1.set_xlabel("Fine-Tuning Budget (Environment Steps)")
    ax1.set_ylabel("Transfer Gain $\\Delta D_{\\mathrm{AUC}} = D_{\\mathrm{scratch}} - D_{\\mathrm{pretrain}}$")
    ax1.set_title("Sample-Efficiency Transfer Gain vs. Scratch (95% CI)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8.5, loc="best", frameon=True)

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig5_transfer_by_horizon")


def plot_fig6_cross_family_heatmap(
    records: Sequence[Dict[str, Any]],
    conditions: Sequence[str],
    horizons: Sequence[int],
    out_dir: Path,
) -> Tuple[Path, Path]:
    """Fig 6: Condition x Held-Out Skill Family heatmap of Delta-D_auc @ max horizon."""
    max_h = max(horizons)
    families = sorted({TASK_METADATA[t]["skill_family"] for t in HELD_OUT_ALL if t in TASK_METADATA})

    mat = np.full((len(conditions), len(families)), np.nan, dtype=np.float64)
    is_cross = np.zeros((len(conditions), len(families)), dtype=bool)

    for i, cond in enumerate(conditions):
        pretrain_fams = get_pretrain_skill_families(cond)
        for j, fam in enumerate(families):
            is_cross[i, j] = fam not in pretrain_fams
            vals = [
                float(r["delta_D_auc"])
                for r in records
                if r["condition"] == cond
                and r["skill_family"] == fam
                and int(r["horizon_steps"]) == max_h
                and r["delta_D_auc"] is not None
            ]
            if vals:
                mat[i, j] = float(np.mean(vals))

    fig, ax = plt.subplots(figsize=(max(8.5, 1.25 * len(families) + 2.0), max(4.2, 0.72 * len(conditions) + 1.8)))
    finite_vals = mat[np.isfinite(mat)]
    vlim = max(0.05, float(np.max(np.abs(finite_vals)))) if finite_vals.size > 0 else 0.5

    im = ax.imshow(mat, cmap="RdYlGn", vmin=-vlim, vmax=vlim, aspect="auto")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(f"Mean $\\Delta D_{{\\mathrm{{AUC}}}}$ @ {_fmt_horizon(max_h)} (+ = faster than scratch)")

    ax.set_xticks(np.arange(len(families)))
    ax.set_xticklabels([FAMILY_SHORT_LABELS.get(f, f.replace("_", " ")) for f in families], rotation=28, ha="right", fontsize=9.5)
    ax.set_yticks(np.arange(len(conditions)))
    ax.set_yticklabels([CONDITION_LABELS.get(c, c) for c in conditions], fontsize=10)

    for i in range(len(conditions)):
        for j in range(len(families)):
            val = mat[i, j]
            if np.isfinite(val):
                star = "*" if is_cross[i, j] else ""
                txt = f"{val:+.2f}{star}"
                text_color = "white" if abs(val) > 0.65 * vlim else "black"
            else:
                txt = "--"
                text_color = "#666666"
            ax.text(j, i, txt, ha="center", va="center", color=text_color, fontsize=9.5, fontweight="bold" if not is_cross[i, j] else "normal")

    ax.set_title(
        f"In-Family vs. Cross-Family Transfer Gain ($\\Delta D_{{\\mathrm{{AUC}}}}$ @ {_fmt_horizon(max_h)})\n"
        "* denotes strictly cross-family (out-of-family) transfer",
        fontsize=11,
    )
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig6_cross_family_heatmap")


def _interpolate_curve_on_grid(
    history_rows: Sequence[Dict[str, str]],
    grid: np.ndarray,
) -> Optional[np.ndarray]:
    parsed = []
    for raw in history_rows:
        s = _safe_float(raw.get("step"))
        r = _safe_float(raw.get("episode_success_rate"))
        if s is not None and r is not None:
            parsed.append((s, float(np.clip(r, 0.0, 1.0))))
    if not parsed:
        return None
    parsed.sort(key=lambda x: x[0])
    xs = np.asarray([p[0] for p in parsed], dtype=np.float64)
    ys = np.asarray([p[1] for p in parsed], dtype=np.float64)
    # Plateau carry-forward if early-stopped at >= 0.95; else carry last observed value
    return np.interp(grid, xs, ys, left=ys[0], right=ys[-1])


def plot_fig7_ultra_hard_unlock(
    phase1_histories: Dict[str, List[List[Dict[str, str]]]],
    transfer_histories: Dict[str, Dict[str, List[List[Dict[str, str]]]]],
    records: Sequence[Dict[str, Any]],
    conditions: Sequence[str],
    horizons: Sequence[int],
    out_dir: Path,
) -> Tuple[Path, Path]:
    """Fig 7: Learning curves & final success across the 6 Ultra-Hard Held-Out tasks."""
    max_h = max(horizons)
    uh_tasks = list(HELD_OUT_ULTRA_HARD)
    all_conds = ["scratch"] + list(conditions)
    grid = np.linspace(0.0, float(max_h), 41)

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2))

    # Left panel: Mean learning curve S(t) across the 6 Ultra-Hard tasks
    ax0 = axes[0]
    for cond in all_conds:
        task_curves: List[np.ndarray] = []
        for task in uh_tasks:
            hists = phase1_histories.get(task, []) if cond == "scratch" else transfer_histories.get(cond, {}).get(task, [])
            seed_curves = [c for h in hists if (c := _interpolate_curve_on_grid(h, grid)) is not None]
            if seed_curves:
                task_curves.append(np.mean(seed_curves, axis=0))
        if not task_curves:
            continue
        mat = np.asarray(task_curves, dtype=np.float64) * 100.0
        mean_c = mat.mean(axis=0)
        se_c = mat.std(axis=0) / np.sqrt(max(1, len(task_curves)))
        col = CONDITION_COLORS.get(cond, "#333333")
        ls = "--" if cond == "scratch" else "-"
        lw = 2.2 if cond in ("curriculum", "hard", "scratch") else 1.8
        ax0.plot(grid / 1e6, mean_c, color=col, linestyle=ls, linewidth=lw, label=CONDITION_LABELS.get(cond, cond))
        ax0.fill_between(grid / 1e6, np.clip(mean_c - se_c, 0.0, 100.0), np.clip(mean_c + se_c, 0.0, 100.0), color=col, alpha=0.14)

    ax0.set_xlabel("Fine-Tuning Steps (Millions)")
    ax0.set_ylabel("Mean Episode Success Rate (%)")
    ax0.set_title("Ultra-Hard Held-Out Unlock: Mean Learning Curve (6 Tasks)")
    ax0.set_ylim(-3, 105)
    ax0.grid(True, alpha=0.3)
    ax0.legend(fontsize=8.5, loc="upper left", frameon=True)

    # Right panel: Per-task final success @ max horizon grouped bar chart
    ax1 = axes[1]
    rec_map: Dict[Tuple[str, str], float] = {
        (r["condition"], r["task_name"]): float(r["S_final"]) * 100.0
        for r in records
        if int(r["horizon_steps"]) == max_h and r["S_final"] is not None
    }
    n_tasks = len(uh_tasks)
    n_conds = max(1, len(all_conds))
    x = np.arange(n_tasks, dtype=np.float64)
    width = 0.82 / n_conds

    for ci, cond in enumerate(all_conds):
        vals = [rec_map.get((cond, t), 0.0) for t in uh_tasks]
        offset = (ci - (n_conds - 1) / 2.0) * width
        col = CONDITION_COLORS.get(cond, "#333333")
        ax1.bar(
            x + offset,
            vals,
            width=width * 0.92,
            color=col,
            alpha=0.88,
            edgecolor="black",
            linewidth=0.4,
            label=CONDITION_LABELS.get(cond, cond),
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(uh_tasks, rotation=26, ha="right", fontsize=8.5)
    ax1.set_ylabel(f"Final Success Rate $S_{{\\mathrm{{final}}}}$ @ {_fmt_horizon(max_h)} (%)")
    ax1.set_title(f"Per-Task Final Mastery on Ultra-Hard Suite (@ {_fmt_horizon(max_h)})")
    ax1.set_ylim(0, 108)
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(fontsize=8.0, loc="upper right", ncol=2, frameon=True)

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig7_ultra_hard_unlock")


def plot_fig8_zeroshot_scaling(
    zeroshot_rows: Sequence[Dict[str, Any]],
    conditions: Sequence[str],
    out_dir: Path,
) -> Tuple[Path, Path]:
    """Fig 8: Zero-shot mean success & keypoint error across ckpt_40M -> 80M -> 120M."""
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))

    if not zeroshot_rows:
        for ax, title in zip(
            axes,
            [
                "Zero-Shot Held-Out Success vs. Pretraining Budget",
                "Zero-Shot Held-Out Keypoint Error vs. Pretraining Budget",
            ],
        ):
            ax.text(
                0.5,
                0.5,
                "No zero-shot evaluation data provided\n(pass --zeroshot_csv zero_shot_results.csv)",
                ha="center",
                va="center",
                fontsize=10.5,
                color="#555555",
                transform=ax.transAxes,
            )
            ax.set_title(title)
            ax.set_xticks([])
            ax.set_yticks([])
        fig.tight_layout()
        return _save_fig(fig, out_dir, "fig8_zeroshot_scaling")

    ckpts = sorted({int(r["ckpt_steps"]) for r in zeroshot_rows})
    x = np.arange(len(ckpts), dtype=np.float64)
    x_labels = [f"ckpt_{_fmt_horizon(c)}" for c in ckpts]
    present_conds = [c for c in conditions if any(r["condition"] == c for r in zeroshot_rows)]
    for c in sorted({r["condition"] for r in zeroshot_rows}):
        if c not in present_conds:
            present_conds.append(c)

    for cond in present_conds:
        col = CONDITION_COLORS.get(cond, "#333333")
        mk = CONDITION_MARKERS.get(cond, "o")
        lbl = CONDITION_LABELS.get(cond, cond)

        s_means, s_los, s_his, sx = [], [], [], []
        k_means, k_los, k_his, kx = [], [], [], []

        for i, ck in enumerate(ckpts):
            sub = [r for r in zeroshot_rows if r["condition"] == cond and int(r["ckpt_steps"]) == ck]
            if not sub:
                continue
            # Average per task first if multiple seeds exist
            by_task_s: Dict[str, List[float]] = defaultdict(list)
            by_task_k: Dict[str, List[float]] = defaultdict(list)
            for r in sub:
                tkey = r["task_name"] or f"row_{len(by_task_s)}"
                by_task_s[tkey].append(float(r["episode_success_rate"]))
                if r["mean_final_kp_dist_m"] is not None:
                    by_task_k[tkey].append(float(r["mean_final_kp_dist_m"]) * 100.0)

            task_s = [float(np.mean(v)) * 100.0 for v in by_task_s.values()]
            sm, slo, shi = bootstrap_ci(task_s, n_resamples=1000, seed=0)
            if sm is not None:
                sx.append(x[i])
                s_means.append(sm)
                s_los.append(slo if slo is not None else sm)
                s_his.append(shi if shi is not None else sm)

            task_k = [float(np.mean(v)) for v in by_task_k.values()]
            km, klo, khi = bootstrap_ci(task_k, n_resamples=1000, seed=0)
            if km is not None:
                kx.append(x[i])
                k_means.append(km)
                k_los.append(klo if klo is not None else km)
                k_his.append(khi if khi is not None else km)

        if sx:
            axes[0].plot(sx, s_means, color=col, marker=mk, markersize=6, linewidth=2.0, label=lbl)
            axes[0].fill_between(sx, np.clip(s_los, 0.0, 100.0), np.clip(s_his, 0.0, 100.0), color=col, alpha=0.14)
        if kx:
            axes[1].plot(kx, k_means, color=col, marker=mk, markersize=6, linewidth=2.0, label=lbl)
            axes[1].fill_between(kx, np.maximum(k_los, 0.0), k_his, color=col, alpha=0.14)

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(x_labels)
    axes[0].set_xlabel("Pretraining Checkpoint")
    axes[0].set_ylabel("Zero-Shot Mean Success Rate (%)")
    axes[0].set_title("Zero-Shot Transfer Scaling: Success Rate")
    axes[0].set_ylim(-3, 105)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.5, loc="best", frameon=True)

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(x_labels)
    axes[1].set_xlabel("Pretraining Checkpoint")
    axes[1].set_ylabel("Zero-Shot Mean Final Keypoint Error (cm)")
    axes[1].set_title("Zero-Shot Transfer Scaling: Keypoint Precision")
    axes[1].axhline(3.0, color="red", linestyle="--", alpha=0.5, label="Success tol (3 cm)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8.5, loc="best", frameon=True)

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig8_zeroshot_scaling")


# ---------------------------------------------------------------------------
# Main analysis pipeline
# ---------------------------------------------------------------------------


SUMMARY_CSV_COLUMNS: List[str] = [
    "condition",
    "subset",
    "horizon_steps",
    "n_tasks",
    "S_final_mean",
    "S_final_ci_lo",
    "S_final_ci_hi",
    "D_auc_mean",
    "D_auc_ci_lo",
    "D_auc_ci_hi",
    "delta_D_auc_mean",
    "delta_D_auc_ci_lo",
    "delta_D_auc_ci_hi",
    "delta_S_final_mean",
    "delta_S_final_ci_lo",
    "delta_S_final_ci_hi",
    "t50_speedup_median",
    "final_kp_cm_mean",
    "p_vs_scratch_D_auc",
    "p_vs_scratch_S_final",
]

PER_TASK_CSV_COLUMNS: List[str] = [
    "condition",
    "task_name",
    "skill_family",
    "task_tier",
    "in_family",
    "family_transfer",
    "horizon_steps",
    "n_seeds",
    "S_final",
    "D_auc",
    "T_50",
    "final_kp",
    "delta_D_auc",
    "delta_S_final",
    "t50_speedup",
]


def analyze_phase2_transfer(
    phase1_dir: Union[str, Path],
    transfer_dir: Union[str, Path],
    out_dir: Union[str, Path],
    zeroshot_csv: Optional[Union[str, Path]] = None,
    conditions: Optional[Sequence[str]] = None,
    horizons: Sequence[int] = HORIZONS,
    n_bootstrap: int = 1000,
    n_permutations: int = 10000,
    rng_seed: int = 0,
) -> Dict[str, Any]:
    """Run full Phase 2 multi-horizon transfer analysis and generate all tables & figures."""
    p1_dir = Path(phase1_dir)
    tr_dir = Path(transfer_dir)
    out = Path(out_dir)
    zs_path = Path(zeroshot_csv) if zeroshot_csv is not None else None
    out.mkdir(parents=True, exist_ok=True)

    tasks = list(HELD_OUT_ALL)
    horizon_list = sorted(int(h) for h in horizons)

    phase1_histories, phase1_fallback = load_phase1_data(p1_dir, tasks)
    cond_list, transfer_histories = load_transfer_data(tr_dir, tasks, conditions=conditions)
    zeroshot_rows = load_zeroshot_data(zs_path)

    per_task_records = compute_per_task_records(
        phase1_histories=phase1_histories,
        phase1_fallback=phase1_fallback,
        transfer_histories=transfer_histories,
        conditions=cond_list,
        tasks=tasks,
        horizons=horizon_list,
    )

    summary_rows = compute_summary_rows(
        records=per_task_records,
        conditions=cond_list,
        horizons=horizon_list,
        n_bootstrap=n_bootstrap,
        n_permutations=n_permutations,
        rng_seed=rng_seed,
    )

    pairwise_rows = compute_pairwise_comparisons(
        records=per_task_records,
        conditions=cond_list,
        horizons=horizon_list,
        n_bootstrap=n_bootstrap,
        n_permutations=n_permutations,
        rng_seed=rng_seed,
    )

    # Export CSVs
    summary_csv_path = out / "transfer_summary_by_horizon.csv"
    _write_csv(summary_csv_path, SUMMARY_CSV_COLUMNS, summary_rows)

    per_task_csv_path = out / "transfer_per_task_by_horizon.csv"
    _write_csv(per_task_csv_path, PER_TASK_CSV_COLUMNS, per_task_records)

    # Export Markdown & LaTeX tables
    md_path, tex_path = write_tables(
        summary_rows=summary_rows,
        pairwise_rows=pairwise_rows,
        conditions=cond_list,
        horizons=horizon_list,
        out_dir=out,
    )

    # Export 4 publication figures (PNG @ 200 DPI + PDF)
    fig5_png, fig5_pdf = plot_fig5_transfer_by_horizon(summary_rows, cond_list, horizon_list, out)
    fig6_png, fig6_pdf = plot_fig6_cross_family_heatmap(per_task_records, cond_list, horizon_list, out)
    fig7_png, fig7_pdf = plot_fig7_ultra_hard_unlock(
        phase1_histories, transfer_histories, per_task_records, cond_list, horizon_list, out
    )
    fig8_png, fig8_pdf = plot_fig8_zeroshot_scaling(zeroshot_rows, cond_list, out)

    return {
        "horizons": horizon_list,
        "conditions": cond_list,
        "per_task_records": per_task_records,
        "summary_rows": summary_rows,
        "pairwise_comparisons": pairwise_rows,
        "output_files": {
            "transfer_summary_by_horizon_csv": summary_csv_path,
            "transfer_per_task_by_horizon_csv": per_task_csv_path,
            "table_phase2_transfer_md": md_path,
            "table_phase2_transfer_tex": tex_path,
            "fig5_transfer_by_horizon_png": fig5_png,
            "fig5_transfer_by_horizon_pdf": fig5_pdf,
            "fig6_cross_family_heatmap_png": fig6_png,
            "fig6_cross_family_heatmap_pdf": fig6_pdf,
            "fig7_ultra_hard_unlock_png": fig7_png,
            "fig7_ultra_hard_unlock_pdf": fig7_pdf,
            "fig8_zeroshot_scaling_png": fig8_png,
            "fig8_zeroshot_scaling_pdf": fig8_pdf,
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Phase 2 multi-horizon transfer analysis and publication plotting."
    )
    parser.add_argument(
        "--phase1_dir",
        type=Path,
        required=True,
        help="Phase 1 From-Scratch runs directory (<phase1_dir>/<task>/seed_<s>/history.csv).",
    )
    parser.add_argument(
        "--transfer_dir",
        type=Path,
        required=True,
        help="Phase 2 fine-tuning runs directory (<transfer_dir>/<condition>/seed_<s>/<task>/history.csv).",
    )
    parser.add_argument(
        "--zeroshot_csv",
        type=Path,
        default=None,
        help="Optional zero_shot_results.csv from eval_transfer.py --mode zeroshot.",
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        required=True,
        help="Output directory for CSVs, Markdown/LaTeX tables, and .png/.pdf figures.",
    )
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=None,
        help="Optional ordered list of conditions to analyze (default: auto-discover from transfer_dir).",
    )
    parser.add_argument(
        "--n_bootstrap",
        type=int,
        default=1000,
        help="Number of bootstrap resamples for 95%% CIs (default: 1000).",
    )
    parser.add_argument(
        "--rng_seed",
        type=int,
        default=0,
        help="Fixed RNG seed for bootstrap CIs and permutation tests (default: 0).",
    )
    args = parser.parse_args(argv)

    result = analyze_phase2_transfer(
        phase1_dir=args.phase1_dir,
        transfer_dir=args.transfer_dir,
        out_dir=args.out_dir,
        zeroshot_csv=args.zeroshot_csv,
        conditions=args.conditions,
        n_bootstrap=args.n_bootstrap,
        rng_seed=args.rng_seed,
    )
    print(f"Analyzed conditions: {result['conditions']} across horizons {result['horizons']}")
    print(f"Wrote {len(result['output_files'])} output files to {args.out_dir}")


if __name__ == "__main__":
    main()
