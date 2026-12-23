"""
Generate or refresh the Phase 2 optimization interpretability figures for running or
completed Phase 2 experiments:

  1. `figures/phase2_optimization_progression.png`:
       - Top row (A1/A2/A3): Cumulative max OOF Validation Overall Score (%) per cluster
         across Round 1, Round 2 (restarted at 1, with R1-only clusters as horizontal dotted
         lines), and reserved Round 3 panel.
       - Bottom row (B): Task Mean Best OOF Overall Score (%) over wall-clock Date/Time.
  2. `figures/phase2_hyperparameter_spaces.png`:
       - Grid of horizontal boxplots (rows = hyperparameters across original [min, max],
         columns = macro-tasks) showing the Round 1 top-ranked reduced range + Round 2
         refined range overlaid with Round 1 and Round 2 attempt dots colored by Overall Score.

Usage:
    ./env/bin/python bin/plot_phase2_optimization_timeline.py
    ./env/bin/python bin/plot_phase2_optimization_timeline.py --experiments outputs/experiments/<exp_dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR / "bin") not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR / "bin"))

from proteo_prism.phase2_optimization import (  # noqa: E402
    plot_phase2_hyperparameter_spaces,
    plot_phase2_optimization_timeline,
)
from proteo_prism.progress_tracker import OverallProgressTracker  # noqa: E402


def _refresh_overall_progress_if_configured(exp_dir: Path) -> Path | None:
    cfg_p = exp_dir / "experiment_config.json"
    if not cfg_p.is_file():
        return None
    try:
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        planned = cfg.get("planned_clusters_by_task")
        if not isinstance(planned, dict) or not planned:
            return None
        tracker = OverallProgressTracker(
            experiment_name=str(cfg.get("experiment_name") or exp_dir.name),
            planned_tasks=planned,
            active_splits=[int(s) for s in cfg.get("active_splits", [0, 1, 2, 3, 4])],
            json_path=exp_dir / "overall_progress.json",
            plot_path=exp_dir / "figures" / "overall_progress.png",
        )
        tracker.sync_from_disk(
            runs_dir=exp_dir / "runs",
            val_metrics_dir=exp_dir / "validation_metrics",
            planned_tasks=planned,
            current_task=None,
            last_event="Refreshed progress figures from disk",
        )
        return exp_dir / "figures" / "overall_progress.png"
    except Exception as exc:
        sys.stderr.write(f"[warning] Failed to refresh overall_progress.png for {exp_dir.name}: {exc}\n")
        return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render Phase 2 overall progress, optimization timeline, and hyperparameter search-space plots."
    )
    parser.add_argument(
        "--experiments-dir",
        type=Path,
        default=PROJECT_DIR / "outputs" / "experiments",
        help="Root directory of experiments to scan for Phase 2 optimization trials.",
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        type=Path,
        default=None,
        help="Optional explicit list of Phase 2 experiment directories.",
    )
    args = parser.parse_args()

    if args.experiments:
        exp_dirs = [Path(p) for p in args.experiments]
    else:
        exp_dirs = sorted(
            p
            for p in args.experiments_dir.iterdir()
            if p.is_dir() and (p / "optimization" / "trials").is_dir()
        )

    if not exp_dirs:
        print("No Phase 2 experiments with optimization trials found.")
        return

    rendered = 0
    for exp_dir in exp_dirs:
        out_overall = _refresh_overall_progress_if_configured(exp_dir)
        if out_overall is not None:
            out_timeline = exp_dir / "figures" / "phase2_optimization_progression.png"
            out_hp = exp_dir / "figures" / "phase2_hyperparameter_spaces.png"
            if not out_timeline.is_file():
                out_timeline = plot_phase2_optimization_timeline(exp_dir=exp_dir)
            if not out_hp.is_file():
                out_hp = plot_phase2_hyperparameter_spaces(exp_dir=exp_dir)
        else:
            out_timeline = plot_phase2_optimization_timeline(exp_dir=exp_dir)
            out_hp = plot_phase2_hyperparameter_spaces(exp_dir=exp_dir)

        if out_overall is not None or out_timeline is not None or out_hp is not None:
            rendered += 1
            print(f"[ok] {exp_dir.name}:")
            if out_overall is not None and out_overall.is_file():
                print(f"     overall  -> {out_overall}")
            if out_timeline is not None and Path(out_timeline).is_file():
                print(f"     timeline -> {out_timeline}")
            if out_hp is not None and Path(out_hp).is_file():
                print(f"     hp_space -> {out_hp}")
        else:
            print(f"[skip] {exp_dir.name}: no completed optimization trials yet")

    print(f"\nGenerated optimization figures for {rendered} experiment(s).")


if __name__ == "__main__":
    main()

