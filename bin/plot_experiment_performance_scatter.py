"""
Generate IA x Freq performance scatter plots (OWA Score, CWA Score, Overall Score)
for all already-completed experiments (or a specific list of experiment directories).

Writes `figures/perf_ia_freq_oof.png` and `figures/perf_ia_freq_test.png` inside each
experiment folder.

Usage:
    ./env/bin/python bin/plot_experiment_performance_scatter.py
    ./env/bin/python bin/plot_experiment_performance_scatter.py --experiments outputs/experiments/<exp_dir>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR / "bin") not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR / "bin"))

from proteo_prism.reporting import generate_performance_ia_freq_plots  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate IA x Freq performance scatter plots for completed experiments."
    )
    parser.add_argument(
        "--experiments-dir",
        type=Path,
        default=PROJECT_DIR / "outputs" / "experiments",
        help="Root directory of experiments to scan for stats.json.",
    )
    parser.add_argument(
        "--clusterings-dir",
        type=Path,
        default=PROJECT_DIR / "outputs" / "go_clusterings",
        help="Root directory of GO clusterings (for light-grey background clusters).",
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        type=Path,
        default=None,
        help="Optional explicit list of experiment directories.",
    )
    args = parser.parse_args()

    if args.experiments:
        exp_dirs = [Path(p) for p in args.experiments]
    else:
        exp_dirs = sorted(
            p for p in args.experiments_dir.iterdir()
            if p.is_dir() and (p / "stats.json").exists()
        )

    if not exp_dirs:
        print("No completed experiments (with stats.json) found.")
        return

    total_plots = 0
    for exp_dir in exp_dirs:
        stats_path = exp_dir / "stats.json"
        if not stats_path.exists():
            print(f"[skip] {exp_dir.name}: no stats.json")
            continue
        stats_dict = json.loads(stats_path.read_text(encoding="utf-8"))
        paths = generate_performance_ia_freq_plots(
            stats_dict=stats_dict,
            experiment_dir=exp_dir,
            clusterings_root=args.clusterings_dir,
        )
        total_plots += len(paths)
        names = ", ".join(p.name for p in paths)
        print(f"[ok] {exp_dir.name} -> {names}")

    print(f"\nGenerated {total_plots} performance scatter plot(s) across {len(exp_dirs)} experiment(s).")


if __name__ == "__main__":
    main()

