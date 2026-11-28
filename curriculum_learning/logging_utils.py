"""Phase 1 Difficulty Calibration logging, metrics, and aggregation utilities.

Compatible with both local filesystems and Google Drive FUSE mounts:
- Streams per-checkpoint metrics immediately to `history.csv` (flush on every eval).
- Writes `config.json`, `summary.json`, and `params.pkl` atomically via temp-file replace.
- Rebuilds `summary.csv` and `task_rankings.csv` cleanly from completed `*/*/summary.json` files.
"""

from __future__ import annotations

import csv
import json
import os
import pickle
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

HISTORY_COLUMNS: List[str] = [
    "step",
    "elapsed_sec",
    "eval_reward",
    "episode_success_rate",
    "any_step_success_rate",
    "step_success_frac",
    "mean_final_kp_dist_m",
    "median_final_kp_dist_m",
    "mean_final_ee_dist_m",
]

SUMMARY_CSV_COLUMNS: List[str] = [
    "task_name",
    "seed",
    "skill_family",
    "num_entities",
    "status",
    "budget_steps",
    "actual_steps",
    "n_evals",
    "total_elapsed_sec",
    "D_auc",
    "T_50",
    "T_80",
    "S_final",
    "S_max",
    "final_any_step_success",
    "final_kp_dist_m",
    "final_eval_reward",
]

TASK_RANKINGS_COLUMNS: List[str] = [
    "task_name",
    "skill_family",
    "num_entities",
    "n_seeds",
    "D_auc_mean",
    "D_auc_std",
    "T_50_median",
    "T_80_median",
    "S_final_mean",
    "S_final_std",
    "final_kp_dist_mean",
    "solvable",
]

_TRAPEZOID = getattr(np, "trapezoid", getattr(np, "trapz", None))


def _to_jsonable(obj: Any) -> Any:
    """Recursively convert numpy/Path/JAX scalar types to JSON-safe Python objects."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if np.isnan(obj) or np.isinf(obj):
            return None
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.generic):
        return _to_jsonable(obj.item())
    if isinstance(obj, np.ndarray):
        return [_to_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    # Fallback for JAX arrays or custom dataclasses/objects
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return _to_jsonable(obj.item())
        except Exception:
            pass
    return str(obj)


def _atomic_write_text(path: Path, text: str) -> None:
    """Write text atomically to `path` via a same-directory temp file and replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
            f.flush()
        os.replace(str(tmp_path), str(path))
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    """Write binary payload atomically to `path` via temp file and replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
            f.flush()
        os.replace(str(tmp_path), str(path))
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _first_sustained_crossing(
    steps: np.ndarray,
    rates: np.ndarray,
    threshold: float,
    consecutive: int = 2,
) -> Optional[int]:
    """Return the first step where `rates >= threshold` for `consecutive` evals."""
    n = len(rates)
    if n < consecutive:
        return None
    above = rates >= threshold
    for i in range(n - consecutive + 1):
        if bool(np.all(above[i : i + consecutive])):
            return int(round(float(steps[i])))
    return None


def compute_calibration_summary(
    history: Sequence[Dict[str, Any]],
    budget_steps: int,
    status: str = "completed",
) -> Dict[str, Any]:
    """Compute Phase 1 Difficulty Calibration metrics from evaluation history.

    Args:
        history: Sequence of evaluation row dicts containing at least `step`
            and `episode_success_rate` (plus optional final-row diagnostics).
        budget_steps: Target training step budget B over which D_auc is normalized.
        status: Run termination status (`"completed"` or `"early_stopped"`).

    Returns:
        Dictionary of standardized calibration summary metrics.
    """
    budget = float(budget_steps)
    if not history:
        return {
            "status": str(status),
            "budget_steps": int(budget_steps),
            "actual_steps": 0,
            "n_evals": 0,
            "total_elapsed_sec": 0.0,
            "D_auc": 1.0,
            "T_50": None,
            "T_80": None,
            "S_final": 0.0,
            "S_max": 0.0,
            "final_any_step_success": 0.0,
            "final_kp_dist_m": None,
            "final_eval_reward": 0.0,
        }

    # Sort monotonically by step to ensure valid integration.
    rows = sorted(history, key=lambda r: float(r["step"]))
    steps = np.asarray([float(r["step"]) for r in rows], dtype=np.float64)
    rates = np.clip(
        np.asarray([float(r["episode_success_rate"]) for r in rows], dtype=np.float64),
        0.0,
        1.0,
    )

    # Build integration curve strictly on [0, budget_steps].
    curve_steps: List[float] = []
    curve_rates: List[float] = []

    if steps[0] > 0.0:
        curve_steps.append(0.0)
        curve_rates.append(0.0)

    if budget > 0.0:
        for idx, (s, r) in enumerate(zip(steps, rates)):
            if s <= budget:
                curve_steps.append(float(s))
                curve_rates.append(float(r))
            else:
                # Linearly interpolate S(budget) if the final eval overshot budget_steps.
                if idx > 0 and steps[idx - 1] < budget:
                    s_prev = float(steps[idx - 1])
                    r_prev = float(rates[idx - 1])
                    frac = (budget - s_prev) / (float(s) - s_prev)
                    r_interp = r_prev + frac * (float(r) - r_prev)
                    curve_steps.append(budget)
                    curve_rates.append(float(np.clip(r_interp, 0.0, 1.0)))
                elif idx == 0:
                    curve_steps.append(budget)
                    curve_rates.append(float(r))
                break

        # If early-stopped before budget_steps, impute the plateau (budget_steps, S_last).
        if steps[-1] < budget and status == "early_stopped":
            curve_steps.append(budget)
            curve_rates.append(float(rates[-1]))

        if len(curve_steps) >= 2:
            area = float(
                _TRAPEZOID(
                    np.asarray(curve_rates, dtype=np.float64),
                    np.asarray(curve_steps, dtype=np.float64),
                )
            )
            d_auc = float(np.clip(1.0 - (area / budget), 0.0, 1.0))
        else:
            d_auc = float(np.clip(1.0 - float(rates[-1]), 0.0, 1.0))
    else:
        d_auc = float(np.clip(1.0 - float(np.mean(rates)), 0.0, 1.0))

    t_50 = _first_sustained_crossing(steps, rates, threshold=0.50, consecutive=2)
    t_80 = _first_sustained_crossing(steps, rates, threshold=0.80, consecutive=2)

    s_final = float(np.mean(rates[-3:])) if len(rates) >= 3 else float(np.mean(rates))
    s_max = float(np.max(rates))

    last_row = rows[-1]
    final_any_step = float(last_row.get("any_step_success_rate", 0.0))
    final_kp = (
        float(last_row["mean_final_kp_dist_m"])
        if last_row.get("mean_final_kp_dist_m") is not None
        else None
    )
    final_reward = float(last_row.get("eval_reward", 0.0))
    total_elapsed = float(last_row.get("elapsed_sec", 0.0))

    return {
        "status": str(status),
        "budget_steps": int(budget_steps),
        "actual_steps": int(round(float(steps[-1]))),
        "n_evals": int(len(rows)),
        "total_elapsed_sec": total_elapsed,
        "D_auc": d_auc,
        "T_50": t_50,
        "T_80": t_80,
        "S_final": s_final,
        "S_max": s_max,
        "final_any_step_success": final_any_step,
        "final_kp_dist_m": final_kp,
        "final_eval_reward": final_reward,
    }


class ExperimentLogger:
    """Crash-safe per-run logger writing config, streaming CSV history, summary, and params."""

    def __init__(self, run_dir: Path | str):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.config_path = self.run_dir / "config.json"
        self.history_path = self.run_dir / "history.csv"
        self.summary_path = self.run_dir / "summary.json"
        self.params_path = self.run_dir / "params.pkl"
        self.best_params_path = self.run_dir / "best_params.pkl"

    def reset_history(self) -> None:
        """Remove any stale partial `history.csv` before starting a fresh run."""
        if self.history_path.exists():
            self.history_path.unlink()

    def write_config(self, config_dict: Dict[str, Any]) -> Path:
        """Write run configuration to `run_dir / config.json`."""
        payload = json.dumps(_to_jsonable(config_dict), indent=2) + "\n"
        _atomic_write_text(self.config_path, payload)
        return self.config_path

    def append_history(self, row_dict: Dict[str, Any]) -> Path:
        """Append and immediately flush one evaluation row to `run_dir / history.csv`."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        write_header = (
            not self.history_path.exists() or self.history_path.stat().st_size == 0
        )
        clean_row = {col: _to_jsonable(row_dict.get(col, "")) for col in HISTORY_COLUMNS}
        with open(self.history_path, "a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=HISTORY_COLUMNS,
                extrasaction="ignore",
            )
            if write_header:
                writer.writeheader()
            writer.writerow(clean_row)
            f.flush()
        return self.history_path

    def write_summary(self, summary_dict: Dict[str, Any]) -> Path:
        """Atomically write final run summary to `run_dir / summary.json`."""
        payload = json.dumps(_to_jsonable(summary_dict), indent=2) + "\n"
        _atomic_write_text(self.summary_path, payload)
        return self.summary_path

    def save_params(self, params: Any, filename: str = "params.pkl") -> Path:
        """Atomically save policy parameters to `run_dir / filename`."""
        host_params = params
        try:
            import jax

            host_params = jax.device_get(params)
        except Exception:
            host_params = params
        target_path = self.params_path if filename == "params.pkl" else (self.run_dir / filename)
        payload = pickle.dumps(host_params, protocol=pickle.HIGHEST_PROTOCOL)
        _atomic_write_bytes(target_path, payload)
        return target_path

    def save_best_params(self, params: Any) -> Path:
        """Atomically save best-checkpoint policy parameters to `run_dir / best_params.pkl`."""
        return self.save_params(params, filename="best_params.pkl")


def is_run_complete(run_dir: Path | str) -> bool:
    """Return True iff `run_dir / summary.json` exists as a regular file."""
    return (Path(run_dir) / "summary.json").is_file()


def _parse_seed_from_dirname(dirname: str) -> int:
    if dirname.startswith("seed_"):
        try:
            return int(dirname.split("_", 1)[1])
        except ValueError:
            pass
    try:
        return int(dirname)
    except ValueError:
        return 0


def _csv_str_from_rows(columns: Sequence[str], rows: Iterable[Dict[str, Any]]) -> str:
    """Serialize rows into a CSV string with exact column order."""
    import io

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(columns), extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        formatted = {}
        for col in columns:
            val = row.get(col)
            formatted[col] = "" if val is None else val
        writer.writerow(formatted)
    return buf.getvalue()


def rebuild_phase1_tables(phase_dir: Path | str) -> Tuple[Path, Path]:
    """Scan all `*/*/summary.json` under `phase_dir` and rebuild CSV summary tables.

    Writes:
        - `phase_dir / "summary.csv"` (1 row per `(task_name, seed)`, sorted)
        - `phase_dir / "task_rankings.csv"` (1 row per `task_name`, sorted by `D_auc_mean` asc)

    Returns:
        `(summary_csv_path, task_rankings_csv_path)`
    """
    phase_path = Path(phase_dir)
    phase_path.mkdir(parents=True, exist_ok=True)

    run_rows: List[Dict[str, Any]] = []
    for summary_file in sorted(phase_path.glob("*/*/summary.json")):
        if not summary_file.is_file():
            continue
        try:
            with open(summary_file, "r", encoding="utf-8") as f:
                summary_data = json.load(f)
        except Exception:
            continue

        # Optional fallback to sibling config.json for metadata fields.
        config_data: Dict[str, Any] = {}
        config_file = summary_file.parent / "config.json"
        if config_file.is_file():
            try:
                with open(config_file, "r", encoding="utf-8") as f:
                    config_data = json.load(f)
            except Exception:
                config_data = {}

        task_name = str(
            summary_data.get("task_name")
            or config_data.get("task_name")
            or summary_file.parent.parent.name
        )
        raw_seed = summary_data.get("seed", config_data.get("seed"))
        seed = (
            int(raw_seed)
            if raw_seed is not None
            else _parse_seed_from_dirname(summary_file.parent.name)
        )
        skill_family = str(
            summary_data.get("skill_family")
            or config_data.get("skill_family")
            or "unknown"
        )
        raw_entities = summary_data.get("num_entities", config_data.get("num_entities"))
        num_entities = int(raw_entities) if raw_entities is not None else 1

        run_rows.append(
            {
                "task_name": task_name,
                "seed": seed,
                "skill_family": skill_family,
                "num_entities": num_entities,
                "status": summary_data.get("status", "completed"),
                "budget_steps": summary_data.get("budget_steps"),
                "actual_steps": summary_data.get("actual_steps"),
                "n_evals": summary_data.get("n_evals"),
                "total_elapsed_sec": summary_data.get("total_elapsed_sec"),
                "D_auc": summary_data.get("D_auc"),
                "T_50": summary_data.get("T_50"),
                "T_80": summary_data.get("T_80"),
                "S_final": summary_data.get("S_final"),
                "S_max": summary_data.get("S_max"),
                "final_any_step_success": summary_data.get("final_any_step_success"),
                "final_kp_dist_m": summary_data.get("final_kp_dist_m"),
                "final_eval_reward": summary_data.get("final_eval_reward"),
            }
        )

    run_rows.sort(key=lambda r: (str(r["task_name"]), int(r["seed"])))

    summary_csv = phase_path / "summary.csv"
    _atomic_write_text(summary_csv, _csv_str_from_rows(SUMMARY_CSV_COLUMNS, run_rows))

    # Group by task_name to build task_rankings.csv
    by_task: Dict[str, List[Dict[str, Any]]] = {}
    for row in run_rows:
        by_task.setdefault(str(row["task_name"]), []).append(row)

    ranking_rows: List[Dict[str, Any]] = []
    for task_name, rows in by_task.items():
        d_aucs = [float(r["D_auc"]) for r in rows if r.get("D_auc") is not None]
        s_finals = [float(r["S_final"]) for r in rows if r.get("S_final") is not None]
        t50s = [float(r["T_50"]) for r in rows if r.get("T_50") is not None]
        t80s = [float(r["T_80"]) for r in rows if r.get("T_80") is not None]
        kp_dists = [
            float(r["final_kp_dist_m"])
            for r in rows
            if r.get("final_kp_dist_m") is not None
        ]

        d_auc_mean = float(np.mean(d_aucs)) if d_aucs else 1.0
        d_auc_std = float(np.std(d_aucs, ddof=0)) if d_aucs else 0.0
        s_final_mean = float(np.mean(s_finals)) if s_finals else 0.0
        s_final_std = float(np.std(s_finals, ddof=0)) if s_finals else 0.0
        t50_median: Optional[float] = float(np.median(t50s)) if t50s else None
        t80_median: Optional[float] = float(np.median(t80s)) if t80s else None
        kp_mean: Optional[float] = float(np.mean(kp_dists)) if kp_dists else None

        ranking_rows.append(
            {
                "task_name": task_name,
                "skill_family": rows[0]["skill_family"],
                "num_entities": rows[0]["num_entities"],
                "n_seeds": len(rows),
                "D_auc_mean": d_auc_mean,
                "D_auc_std": d_auc_std,
                "T_50_median": t50_median,
                "T_80_median": t80_median,
                "S_final_mean": s_final_mean,
                "S_final_std": s_final_std,
                "final_kp_dist_mean": kp_mean,
                "solvable": bool(s_final_mean >= 0.60),
            }
        )

    ranking_rows.sort(key=lambda r: (float(r["D_auc_mean"]), str(r["task_name"])))

    rankings_csv = phase_path / "task_rankings.csv"
    _atomic_write_text(
        rankings_csv, _csv_str_from_rows(TASK_RANKINGS_COLUMNS, ranking_rows)
    )
    return summary_csv, rankings_csv
