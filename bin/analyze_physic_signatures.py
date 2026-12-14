"""
Analyze unique physicochemical signatures (`physic_core6_5bins` and `physic_core8_4bins`)
across the proteins participating in the latest split sampling (`fold_0_train`, `fold_0_val`,
and `test`), and save the summary JSON + boxplot figure beside the prepared feature Parquets.

Usage:
    ./env/bin/python bin/analyze_physic_signatures.py
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_FEATURES_DIR = (
    PROJECT_DIR
    / "outputs"
    / "splits"
    / "protein_split-test_perc=0.08-splits=5-2026-12-03"
    / "prepared_features"
    / "esm2_150"
)
PHYSIC_COLS = [
    ("physic_core6_5bins", "Core-6 × 5 bins (-2..+2)"),
    ("physic_core8_4bins", "Core-8 × 4 bins (quartis)"),
]


def analyze_signatures(features_dir: Path) -> dict:
    # Union of all proteins in the sampling: fold_0_train + fold_0_val + test
    parts = [
        features_dir / "fold_0_train.parquet",
        features_dir / "fold_0_val.parquet",
        features_dir / "test.parquet",
    ]
    cols_to_read = ["id", *[c for c, _ in PHYSIC_COLS]]
    df = (
        pl.concat([pl.read_parquet(p, columns=cols_to_read) for p in parts])
        .unique(subset=["id"], keep="first")
    )
    n_proteins = df.height

    summary: dict = {
        "features_dir": str(features_dir),
        "n_sampled_proteins": n_proteins,
        "signatures": {},
    }
    counts_by_col: dict[str, np.ndarray] = {}

    for col, label in PHYSIC_COLS:
        mat = df[col].to_numpy()
        sig_counts = Counter(map(tuple, mat.tolist()))
        arr = np.array(list(sig_counts.values()), dtype=np.int64)
        counts_by_col[col] = arr

        n_unique = len(arr)
        n_singleton = int(np.sum(arr == 1))
        n_ge10 = int(np.sum(arr >= 10))
        prots_ge10 = int(np.sum(arr[arr >= 10]))

        summary["signatures"][col] = {
            "label": label,
            "n_unique_signatures": n_unique,
            "n_proteins": n_proteins,
            "min": int(np.min(arr)),
            "p25": float(np.percentile(arr, 25)),
            "median": float(np.median(arr)),
            "mean": round(float(np.mean(arr)), 2),
            "p75": float(np.percentile(arr, 75)),
            "p95": float(np.percentile(arr, 95)),
            "max": int(np.max(arr)),
            "n_singletons": n_singleton,
            "pct_proteins_in_singletons": round(100.0 * n_singleton / n_proteins, 2),
            "n_groups_ge10": n_ge10,
            "pct_proteins_in_groups_ge10": round(100.0 * prots_ge10 / n_proteins, 2),
        }

    # Save JSON beside the parquets
    json_path = features_dir / "physic_signatures_summary.json"
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Plot side-by-side boxplots (linear + log scale)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=150)
    data = [counts_by_col[c] for c, _ in PHYSIC_COLS]
    x_labels = [
        f"{lbl}\n({summary['signatures'][c]['n_unique_signatures']:,} sigs | "
        f"med={summary['signatures'][c]['median']:.0f})"
        for c, lbl in PHYSIC_COLS
    ]

    for ax, use_log, title in (
        (ax1, False, "Proteins per Signature (Linear Scale, without fliers)"),
        (ax2, True, "Proteins per Signature (Log Scale, all points)"),
    ):
        bp = ax.boxplot(
            data,
            tick_labels=x_labels,
            patch_artist=True,
            showfliers=use_log,
            flierprops={"marker": ".", "markersize": 2.5, "alpha": 0.35, "color": "#6b7280"},
            medianprops={"color": "#dc2626", "linewidth": 2.0},
        )
        for patch, color in zip(bp["boxes"], ("#93c5fd", "#6ee7b7")):
            patch.set_facecolor(color)
            patch.set_edgecolor("#1f2937")
        if use_log:
            ax.set_yscale("log")
        ax.set_ylabel("Proteins per Unique Signature", fontsize=10)
        ax.set_title(title, fontsize=10.8, fontweight="bold", pad=10)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        f"Physicochemical Signature Distribution ({n_proteins:,} sampled Swiss-Prot proteins)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    plot_path = features_dir / "physic_signatures_boxplot.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    summary["json_path"] = str(json_path)
    summary["plot_path"] = str(plot_path)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features-dir", type=Path, default=DEFAULT_FEATURES_DIR)
    args = parser.parse_args()

    res = analyze_signatures(args.features_dir)
    print(f"Sampled proteins: {res['n_sampled_proteins']:,}")
    for col, s in res["signatures"].items():
        print(
            f"  {col}: {s['n_unique_signatures']:,} unique signatures | "
            f"min={s['min']}, q25={s['p25']:.1f}, median={s['median']:.1f}, mean={s['mean']:.2f}, "
            f"q75={s['p75']:.1f}, max={s['max']} | "
            f"in >=10 groups: {s['pct_proteins_in_groups_ge10']:.1f}%"
        )
    print(f"Saved JSON: {res['json_path']}")
    print(f"Saved Plot: {res['plot_path']}")


if __name__ == "__main__":
    main()

