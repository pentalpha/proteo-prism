"""
Automated Markdown report and diagnostic chart generation for Proteo-Prism experiments.
Uses `bin/proteo_prism/templates/experiment_report_template.md` and saves reports to
`outputs/reports/<experiment_folder_name>.md`.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TEMPLATE_PATH = Path(__file__).resolve().parent / "templates" / "experiment_report_template.md"
METRIC_COLUMNS = [
    "OWA MCC",
    "OWA AUPRC",
    "OWA Fmax",
    "CWA MCC",
    "CWA AUPRC",
    "CWA Fmax",
    "Overall Score",
]


def _fmt_pct(val: float | None) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "N/A"
    return f"{100.0 * float(val):.2f}%"


def _build_metrics_markdown_table(tasks_stats: dict, macro_row: dict, section_key: str) -> str:
    headers = [
        "Task",
        "Target Group",
        "Eval / Total Cols",
        *METRIC_COLUMNS,
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "|---|---|---:|" + "---:|" * len(METRIC_COLUMNS),
    ]

    for task_name, t_info in tasks_stats.items():
        m = t_info[section_key]
        eval_cols_str = f"{m['n_evaluated_columns']} / {m['n_total_columns']}"
        vals = [_fmt_pct(m.get(col)) for col in METRIC_COLUMNS]
        vals[-1] = f"**{vals[-1]}**"
        lines.append(
            f"| **{task_name}** | `{t_info['cluster_id']}` | {eval_cols_str} | "
            + " | ".join(vals)
            + " |"
        )

    n_groups = len(tasks_stats)
    macro_vals = [_fmt_pct(macro_row.get(col)) for col in METRIC_COLUMNS]
    macro_vals[-1] = f"**{macro_vals[-1]}**"
    lines.append(
        f"| **Macro Mean** | *{n_groups} trained group(s)* | — | " + " | ".join(macro_vals) + " |"
    )
    return "\n".join(lines)


def _build_fold_summary_table(tasks_stats: dict) -> str:
    lines = [
        "| Task | Cluster | Splits Trained | Mean Trees | Total Fit Time (s) | OOF Main Overall | Split Mean ± Std | Split Mean OWA | Split Mean CWA |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for task_name, t_info in tasks_stats.items():
        f_mean = t_info["cv_folds_mean"]
        f_std = t_info["cv_folds_std"]
        oof_m = t_info["oof_validation_combined"]
        folds = t_info["cv_folds"]
        splits_str = ", ".join(str(f["fold"]) for f in folds)
        mean_trees = float(np.mean([f["best_trees"] for f in folds])) if folds else 0.0
        total_fit = float(np.sum([f["fit_time_sec"] for f in folds])) if folds else 0.0
        lines.append(
            f"| **{task_name}** | `{t_info['cluster_id']}` | `{splits_str}` | {mean_trees:.1f} | {total_fit:.1f}s | "
            f"**{_fmt_pct(oof_m.get('Overall Score'))}** | "
            f"{_fmt_pct(f_mean.get('Overall Score'))} ± {_fmt_pct(f_std.get('Overall Score'))} | "
            f"{_fmt_pct(f_mean.get('OWA Score'))} | {_fmt_pct(f_mean.get('CWA Score'))} |"
        )
    return "\n".join(lines)


def _build_task_config_table(stats_dict: dict) -> str:
    lines = [
        "| Task | Selected Cluster | Categories | Mean IA | Mean Freq | Pooling Concatenation | Feature Dim | Strategy |",
        "|---|---|---:|---:|---:|---|---:|---|",
    ]
    configs = stats_dict["configs_used"]
    tasks_stats = stats_dict["statistics"]["tasks"]
    for task_name, t_info in tasks_stats.items():
        cfg = configs[task_name]
        c_meta = t_info.get("cluster_metadata", {})
        ia_str = f"{c_meta['ia_mean']:.3f}" if c_meta.get("ia_mean") is not None else "1.000 (uniform)"
        freq_str = f"{c_meta['freq_mean']:.1f}" if c_meta.get("freq_mean") is not None else "—"
        pool_str = "` + `".join(cfg["poolings"])
        lines.append(
            f"| **{task_name}** | `{t_info['cluster_id']}` | {t_info['n_targets']} | "
            f"{ia_str} | {freq_str} | `{pool_str}` | {cfg['feature_dim']} | {cfg['label_strategy']} |"
        )
    return "\n".join(lines)


def _build_hyperparameters_section(configs_used: dict) -> str:
    blocks: list[str] = []
    gbdt_keys = [
        "ntrees",
        "es",
        "lr",
        "max_depth",
        "min_data_in_leaf",
        "min_gain_to_split",
        "max_bin",
        "lambda_l2",
        "gd_steps",
        "colsample",
        "subsample",
    ]
    blocks.append("### GBDT Parameters (`best_gbdt_params.csv`)\n")
    blocks.append("| Task | " + " | ".join(f"`{k}`" for k in gbdt_keys) + " |")
    blocks.append("|---|" + "---:|" * len(gbdt_keys))
    seen_base: set[str] = set()
    for task_name, cfg in configs_used.items():
        base_label = cfg.get("base_ontology", task_name)
        if base_label in seen_base:
            continue
        seen_base.add(base_label)
        gp = cfg["gbdt_params"]
        vals = [str(gp.get(k, "—")) for k in gbdt_keys]
        blocks.append(f"| **{base_label}** | " + " | ".join(vals) + " |")

    soft_keys = [
        "phylo",
        "curated",
        "conditional_not",
        "Random False Val",
        "curated_not",
        "derived_not",
        "phylo_not",
        "Random Falses Min Perc",
    ]
    soft_rows: list[str] = []
    seen_soft: set[str] = set()
    for task_name, cfg in configs_used.items():
        base_label = cfg.get("base_ontology", task_name)
        if base_label in seen_soft:
            continue
        sc = cfg.get("soft_labeling")
        if not sc:
            continue
        seen_soft.add(base_label)
        vals = [f"{sc[k]:.2f}" if k in sc else "—" for k in soft_keys]
        soft_rows.append(f"| **{base_label}** | " + " | ".join(vals) + " |")

    if soft_rows:
        blocks.append("\n### Soft Labeling & Random Negative Sampling (`soft_labeling_best_values.csv`)\n")
        blocks.append("| Ontology | " + " | ".join(f"`{k}`" for k in soft_keys) + " |")
        blocks.append("|---|" + "---:|" * len(soft_keys))
        blocks.extend(soft_rows)

    return "\n".join(blocks)


def plot_experiment_metrics_summary(stats_dict: dict, out_path: Path) -> None:
    """Render side-by-side comparison of Main OOF Validation vs. Chronological Test metrics."""
    tasks_stats = stats_dict["statistics"]["tasks"]
    task_names = list(tasks_stats.keys())
    n_groups = len(task_names)
    multi_cluster_mode = n_groups > 5
    active_splits = stats_dict.get("active_splits", [])
    n_act = len(active_splits) if active_splits else stats_dict["n_samples"]["n_splits"]

    fig_w = max(14.5, min(20.0, 10.5 + 0.52 * n_groups)) if multi_cluster_mode else 14.5
    fig, (ax_overall, ax_detail) = plt.subplots(
        1,
        2,
        figsize=(fig_w, 5.8),
        gridspec_kw={"width_ratios": [1.18 if multi_cluster_mode else 1.0, 1.25]},
    )

    x = np.arange(n_groups)
    w = 0.25
    oof_scores = [
        100.0 * (tasks_stats[t]["oof_validation_combined"]["Overall Score"] or 0.0)
        for t in task_names
    ]
    fold_means = [
        100.0 * (tasks_stats[t]["cv_folds_mean"]["Overall Score"] or 0.0)
        for t in task_names
    ]
    fold_stds = [
        100.0 * (tasks_stats[t]["cv_folds_std"]["Overall Score"] or 0.0)
        for t in task_names
    ]
    test_scores = [
        100.0 * (tasks_stats[t]["test_ensemble"]["Overall Score"] or 0.0)
        for t in task_names
    ]

    b1 = ax_overall.bar(
        x - w,
        oof_scores,
        w,
        color="#2a9d8f",
        label=f"Main Val: Combined OOF ({n_act} splits)",
    )
    b2 = ax_overall.bar(
        x,
        fold_means,
        w,
        yerr=fold_stds,
        capsize=2.5 if multi_cluster_mode else 3,
        color="#4a7c9b",
        label=f"Split Mean ± Std ({n_act} splits)",
    )
    b3 = ax_overall.bar(
        x + w,
        test_scores,
        w,
        color="#d94841",
        label=f"Time-Split Test Ensemble ({n_act} models)",
    )

    if not multi_cluster_mode:
        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                ax_overall.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h + 1.2,
                    f"{h:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    fontweight="bold",
                )
    else:
        # Annotate only OOF and Test bars concisely when many clusters are shown
        for bar in b1:
            h = bar.get_height()
            ax_overall.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 1.0,
                f"{h:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.0,
                fontweight="bold",
                color="#1b6b61",
            )
        for bar in b3:
            h = bar.get_height()
            ax_overall.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 1.0,
                f"{h:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.0,
                fontweight="bold",
                color="#9e2f2a",
            )

    ax_overall.set_xticks(x)
    if multi_cluster_mode:
        ax_overall.set_xticklabels(
            [tasks_stats[t]["cluster_id"] for t in task_names],
            rotation=32,
            ha="right",
            fontsize=8.6,
            fontweight="bold",
        )
    else:
        ax_overall.set_xticklabels(
            [f"{t}\n({tasks_stats[t]['cluster_id']})" for t in task_names],
            fontsize=9.2,
            fontweight="bold",
        )
    ax_overall.set_ylabel("Overall Score (%)", fontsize=10.5, fontweight="bold")
    ax_overall.set_ylim(0, 108)
    ax_overall.set_title(
        "A. Main OOF Validation vs. Chronological Time-Split Test",
        fontsize=11,
        fontweight="bold",
    )
    ax_overall.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax_overall.spines["top"].set_visible(False)
    ax_overall.spines["right"].set_visible(False)
    ax_overall.legend(loc="lower right", fontsize=8.1, framealpha=0.92)

    # Panel B: 6 individual OOF Validation metrics (aggregated by ontology when >5 clusters)
    indiv_metrics = ["OWA MCC", "OWA AUPRC", "OWA Fmax", "CWA MCC", "CWA AUPRC", "CWA Fmax"]
    palette = ["#1d4e89", "#2a9d8f", "#e76f51", "#e9c46a", "#68b684", "#f4a261"]
    m_x = np.arange(len(indiv_metrics))

    if multi_cluster_mode:
        ont_groups: dict[str, list[dict]] = {}
        for t_name in task_names:
            b_ont = tasks_stats[t_name].get("base_ontology", t_name.split(":")[0])
            ont_groups.setdefault(b_ont, []).append(tasks_stats[t_name]["oof_validation_combined"])
        series_keys = list(ont_groups.keys())
        bar_w = 0.78 / max(1, len(series_keys))
        for s_idx, b_ont in enumerate(series_keys):
            m_list = ont_groups[b_ont]
            means = []
            stds = []
            for m_name in indiv_metrics:
                arr = [100.0 * float(d[m_name]) for d in m_list if d.get(m_name) is not None]
                means.append(float(np.mean(arr)) if arr else 0.0)
                stds.append(float(np.std(arr)) if len(arr) > 1 else 0.0)
            offset = (s_idx - (len(series_keys) - 1) / 2.0) * bar_w
            ax_detail.bar(
                m_x + offset,
                means,
                bar_w * 0.92,
                yerr=stds if len(m_list) > 1 else None,
                capsize=2.5,
                label=f"{b_ont} ({len(m_list)} clusters mean±std)",
                color=palette[s_idx % len(palette)],
                alpha=0.92,
            )
    else:
        bar_w = 0.8 / max(1, len(task_names))
        for t_idx, t_name in enumerate(task_names):
            t_m = tasks_stats[t_name]["oof_validation_combined"]
            vals = [100.0 * (t_m.get(m_name) or 0.0) for m_name in indiv_metrics]
            offset = (t_idx - (len(task_names) - 1) / 2.0) * bar_w
            ax_detail.bar(
                m_x + offset,
                vals,
                bar_w * 0.94,
                label=f"{t_name} ({tasks_stats[t_name]['cluster_id']})",
                color=palette[t_idx % len(palette)],
                alpha=0.9,
            )

    ax_detail.set_xticks(m_x)
    ax_detail.set_xticklabels(indiv_metrics, rotation=20, ha="right", fontsize=9.2, fontweight="bold")
    ax_detail.set_ylabel("OOF Validation Score (%)", fontsize=10.5, fontweight="bold")
    ax_detail.set_ylim(0, 108)
    ax_detail.set_title(
        "B. Main Out-of-Fold (OOF) Validation Breakdown Across All 6 Metrics",
        fontsize=11,
        fontweight="bold",
    )
    ax_detail.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax_detail.spines["top"].set_visible(False)
    ax_detail.spines["right"].set_visible(False)
    ax_detail.legend(loc="lower right", fontsize=8.4, framealpha=0.92)

    fig.suptitle(
        f"Proteo-Prism Experiment Summary — {stats_dict['experiment_name']}",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def generate_performance_ia_freq_plots(
    stats_dict: dict,
    experiment_dir: Path,
    clusterings_root: Path | None = None,
) -> list[Path]:
    """
    Generate `IA x Freq` scatter plots where trained cluster models are colored by:
      - OWA Score
      - CWA Score
      - Overall Score
    Produces one figure for OOF Validation (`figures/perf_ia_freq_oof.png`) and one
    for Time-Split Test Ensemble (`figures/perf_ia_freq_test.png`), with one row per
    trained GO ontology (MF, BP, CC) and 3 columns (OWA, CWA, Overall).
    Untrained clusters from `clusters.json` (if available) are shown in light grey
    in the background to preserve the full ontology Freq x IA landscape.
    """
    tasks_stats = stats_dict.get("statistics", {}).get("tasks", {})
    if not tasks_stats:
        return []

    # Group trained GO clusters by ontology (skip DeepLoc)
    by_ont: dict[str, list[dict]] = {}
    for task_key, t_info in tasks_stats.items():
        ont = str(t_info.get("base_ontology") or task_key.split(":")[0]).upper()
        if ont not in ("MF", "BP", "CC"):
            continue
        c_meta = t_info.get("cluster_metadata") or {}
        if c_meta.get("freq_mean") is None or c_meta.get("ia_mean") is None:
            continue
        by_ont.setdefault(ont, []).append(t_info)

    ont_order = [o for o in ("MF", "BP", "CC") if o in by_ont]
    if not ont_order:
        return []

    # Optionally load all clusters from clusters.json for light-grey background context
    bg_clusters_by_ont: dict[str, list[tuple[float, float]]] = {}
    cname = stats_dict.get("clustering_name")
    if clusterings_root is not None and cname:
        cjson = clusterings_root / cname / "clusters.json"
        if cjson.exists():
            try:
                raw_c = json.loads(cjson.read_text(encoding="utf-8"))
                for ont in ont_order:
                    clist = raw_c.get("ontologies", {}).get(ont.lower(), {}).get("clusters", [])
                    bg_clusters_by_ont[ont] = [
                        (float(c["freq_mean"]), float(c["ia_mean"]))
                        for c in clist
                        if c.get("freq_mean") and c.get("ia_mean") is not None
                    ]
            except (OSError, json.JSONDecodeError, KeyError):
                pass

    ont_labels = {
        "MF": "Molecular Function (MF)",
        "BP": "Biological Process (BP)",
        "CC": "Cellular Component (CC)",
        "ALL": "All Tasks (" + " + ".join(ont_order) + ")",
    }
    ont_markers = {"MF": "o", "BP": "s", "CC": "^"}
    row_keys = [*ont_order, "ALL"] if len(ont_order) >= 2 else list(ont_order)

    score_cols = [
        ("OWA Score", "OWA Score (%)"),
        ("CWA Score", "CWA Score (%)"),
        ("Overall Score", "Overall Score (%)"),
    ]
    figs_dir = experiment_dir / "figures"
    figs_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    for split_key, split_label, fname in (
        ("oof_validation_combined", "OOF Validation", "perf_ia_freq_oof.png"),
        ("test_ensemble", "Time-Split Test Ensemble", "perf_ia_freq_test.png"),
    ):
        # Compute observed min/max score across all trained models & 3 score columns for this figure
        all_obs_scores: list[float] = []
        for ont in ont_order:
            for t_info in by_ont[ont]:
                m_dict = t_info.get(split_key) or {}
                for metric_key, _ in score_cols:
                    sv = m_dict.get(metric_key)
                    if sv is not None and not (isinstance(sv, float) and np.isnan(sv)):
                        all_obs_scores.append(100.0 * float(sv))

        if all_obs_scores:
            vmin = float(min(all_obs_scores))
            vmax = float(max(all_obs_scores))
            if vmax - vmin < 1e-3:
                vmin = max(0.0, vmin - 1.0)
                vmax = min(100.0, vmax + 1.0)
        else:
            vmin, vmax = 0.0, 100.0

        n_rows = len(row_keys)
        fig, axes = plt.subplots(
            n_rows,
            3,
            figsize=(16.5, 4.6 * n_rows + 1.0),
            dpi=160,
            squeeze=False,
        )
        # Red = low (bad), Blue = high (good)
        cmap = plt.get_cmap("RdBu")
        norm = matplotlib.colors.Normalize(vmin=vmin, vmax=vmax)
        last_sc = None

        for r_idx, row_key in enumerate(row_keys):
            is_all_row = row_key == "ALL"
            if is_all_row:
                trained_pairs = [
                    (ont, t_info) for ont in ont_order for t_info in by_ont[ont]
                ]
                bg_pts = [p for ont in ont_order for p in bg_clusters_by_ont.get(ont, [])]
            else:
                trained_pairs = [(row_key, t_info) for t_info in by_ont[row_key]]
                bg_pts = bg_clusters_by_ont.get(row_key, [])

            for c_idx, (metric_key, metric_title) in enumerate(score_cols):
                ax = axes[r_idx, c_idx]

                # Background untrained cluster centroids in light grey
                if bg_pts:
                    bg_x = [p[0] for p in bg_pts]
                    bg_y = [p[1] for p in bg_pts]
                    ax.scatter(
                        bg_x,
                        bg_y,
                        s=32 if is_all_row else 38,
                        color="#d1d5db",
                        alpha=0.45 if is_all_row else 0.55,
                        edgecolors="#9ca3af",
                        linewidths=0.35,
                        zorder=2,
                    )

                scores_all_in_panel: list[float] = []
                # Group by ontology so ALL row can use distinct markers per ontology
                onts_in_row = ont_order if is_all_row else [row_key]
                total_trained = len(trained_pairs)
                annotate_here = (not is_all_row and total_trained <= 30) or (is_all_row and total_trained <= 24)

                for ont in onts_in_row:
                    xs_val, ys_val, scores_val, ids_val = [], [], [], []
                    xs_na, ys_na, ids_na = [], [], []
                    for o_item, t_info in trained_pairs:
                        if o_item != ont:
                            continue
                        cm = t_info["cluster_metadata"]
                        fx = float(cm["freq_mean"])
                        iy = float(cm["ia_mean"])
                        cid_short = str(t_info["cluster_id"]).split("_")[-1]
                        m_dict = t_info.get(split_key) or {}
                        sv = m_dict.get(metric_key)
                        if sv is not None and not (isinstance(sv, float) and np.isnan(sv)):
                            xs_val.append(fx)
                            ys_val.append(iy)
                            scores_val.append(100.0 * float(sv))
                            ids_val.append(cid_short)
                        else:
                            xs_na.append(fx)
                            ys_na.append(iy)
                            ids_na.append(cid_short)

                    scores_all_in_panel.extend(scores_val)
                    marker_shape = ont_markers.get(ont, "o") if is_all_row else "o"

                    if xs_val:
                        last_sc = ax.scatter(
                            xs_val,
                            ys_val,
                            c=scores_val,
                            cmap=cmap,
                            norm=norm,
                            marker=marker_shape,
                            s=125 if total_trained <= 20 else 80,
                            edgecolors="#111827",
                            linewidths=0.85,
                            zorder=4,
                            label=ont if (is_all_row and c_idx == 0) else None,
                        )
                        if annotate_here:
                            for xi, yi, scv, cid_s in zip(xs_val, ys_val, scores_val, ids_val):
                                lbl_txt = f"{ont}:{cid_s}\n{scv:.1f}%" if is_all_row else f"{cid_s}\n{scv:.1f}%"
                                ax.annotate(
                                    lbl_txt,
                                    xy=(xi, yi),
                                    xytext=(0, 7),
                                    textcoords="offset points",
                                    ha="center",
                                    va="bottom",
                                    fontsize=6.8 if total_trained <= 18 else 6.0,
                                    fontweight="bold",
                                    color="#111827",
                                    bbox={
                                        "boxstyle": "round,pad=0.14",
                                        "facecolor": "white",
                                        "edgecolor": "none",
                                        "alpha": 0.72,
                                    },
                                    zorder=5,
                                )

                    if xs_na:
                        ax.scatter(
                            xs_na,
                            ys_na,
                            marker="X",
                            s=90,
                            color="#6b7280",
                            edgecolors="#111827",
                            linewidths=0.7,
                            zorder=4,
                        )
                        if annotate_here:
                            for xi, yi, cid_s in zip(xs_na, ys_na, ids_na):
                                ax.annotate(
                                    f"{cid_s}\nN/A",
                                    xy=(xi, yi),
                                    xytext=(0, 6),
                                    textcoords="offset points",
                                    ha="center",
                                    va="bottom",
                                    fontsize=6.3,
                                    color="#4b5563",
                                    zorder=5,
                                )

                ax.set_xscale("log")
                if r_idx == n_rows - 1:
                    ax.set_xlabel("Cluster Mean Frequency in Swiss-Prot (log scale)", fontsize=9.8)
                if c_idx == 0:
                    ax.set_ylabel(f"{ont_labels[row_key]}\nCluster Mean IA (bits)", fontsize=9.8, fontweight="bold")

                mean_s = float(np.mean(scores_all_in_panel)) if scores_all_in_panel else float("nan")
                sub_t = f"mean={mean_s:.1f}%" if not np.isnan(mean_s) else "mean=N/A"
                if r_idx == 0:
                    ax.set_title(f"{metric_title} ({row_key} {sub_t})", fontsize=11.0, fontweight="bold", pad=10)
                else:
                    ax.set_title(f"{row_key} — {metric_title} ({sub_t})", fontsize=10.2, fontweight="bold", pad=8)

                if is_all_row and c_idx == 0:
                    leg = ax.legend(loc="upper right", frameon=True, fontsize=8.0, title="Task")
                    for lh in leg.legend_handles:
                        lh.set_facecolor("#6b7280")

                ax.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.35, zorder=1)
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)

        if last_sc is not None:
            cbar_ax = fig.add_axes([0.925, 0.10, 0.016, 0.78])
            cbar = fig.colorbar(last_sc, cax=cbar_ax)
            cbar.set_label(f"Score (%) — observed [{vmin:.1f}%, {vmax:.1f}%]", fontsize=10.5, fontweight="bold")

        fig.suptitle(
            f"Performance Map (IA x Freq) — {split_label}\n"
            f"{stats_dict.get('experiment_name', experiment_dir.name)} ({cname or ''})",
            fontsize=12.8,
            fontweight="bold",
            y=0.985,
        )
        fig.tight_layout(rect=[0.0, 0.0, 0.915, 0.935])
        out_path = figs_dir / fname
        fig.savefig(out_path, dpi=160)
        plt.close(fig)
        generated.append(out_path)

    return generated


def generate_experiment_report(
    stats_dict: dict,
    experiment_dir: Path,
    reports_dir: Path,
    project_root: Path,
    template_path: Path = TEMPLATE_PATH,
) -> Path:
    """Render automated Markdown report from template into `outputs/reports/<experiment_name>.md`."""
    template = template_path.read_text(encoding="utf-8")
    samples = stats_dict["n_samples"]
    exp_rel = (
        str(experiment_dir.relative_to(project_root))
        if experiment_dir.is_relative_to(project_root)
        else str(experiment_dir)
    )
    active_splits = stats_dict.get("active_splits", list(range(samples["n_splits"])))
    rep_perc = stats_dict.get("rep_perc")
    if rep_perc is not None:
        rep_desc = f"{100.0 * float(rep_perc):g}% per ontology ({stats_dict.get('significant_file', '')})"
    else:
        rep_desc = str(stats_dict.get("significant_file", "N/A"))

    replacements = {
        "{{EXPERIMENT_NAME}}": stats_dict["experiment_name"],
        "{{EXPERIMENT_TYPE}}": stats_dict["experiment_type"],
        "{{STARTED_AT}}": stats_dict["started_at"],
        "{{FINISHED_AT}}": stats_dict["finished_at"],
        "{{TOTAL_RUNTIME}}": f"{stats_dict['total_runtime_sec']:.1f}s",
        "{{PLM_MODEL}}": stats_dict["plm_model"],
        "{{CLUSTERING_NAME}}": stats_dict["clustering_name"],
        "{{REP_SELECTION_DESC}}": rep_desc,
        "{{SPLIT_NAME}}": stats_dict["split_name"],
        "{{ACTIVE_SPLITS_STR}}": ", ".join(f"split_{k}" for k in active_splits),
        "{{N_ACTIVE_SPLITS}}": str(len(active_splits)),
        "{{TASKS_TRAINED_STR}}": ", ".join(stats_dict.get("tasks_trained", list(stats_dict["statistics"]["tasks"].keys()))),
        "{{MIN_EVAL_POSITIVES}}": str(stats_dict["min_eval_positives"]),
        "{{EXPERIMENT_REL_DIR}}": exp_rel,
        "{{TOTAL_SPLIT_PROTEINS}}": f"{samples['total_split_proteins']:,}",
        "{{N_SPLITS}}": str(samples["n_splits"]),
        "{{TRAIN_PROTEINS}}": f"{samples['train_proteins']:,}",
        "{{TEST_PROTEINS}}": f"{samples['test_proteins']:,}",
        "{{TIME_CUTOFF}}": str(samples.get("time_cutoff_date", "N/A")),
        "{{DEEPLOC_TOTAL_PROTEINS}}": f"{samples['deeploc_total_proteins']:,}",
        "{{DEEPLOC_TRAIN_PROTEINS}}": f"{samples['deeploc_train_proteins']:,}",
        "{{DEEPLOC_TEST_PROTEINS}}": f"{samples['deeploc_test_proteins']:,}",
        "{{TASK_CONFIG_TABLE}}": _build_task_config_table(stats_dict),
        "{{OOF_METRICS_TABLE}}": _build_metrics_markdown_table(
            stats_dict["statistics"]["tasks"],
            stats_dict["statistics"]["macro_average_oof_val"],
            "oof_validation_combined",
        ),
        "{{TEST_METRICS_TABLE}}": _build_metrics_markdown_table(
            stats_dict["statistics"]["tasks"],
            stats_dict["statistics"]["macro_average_test"],
            "test_ensemble",
        ),
        "{{FOLD_SUMMARY_TABLE}}": _build_fold_summary_table(stats_dict["statistics"]["tasks"]),
        "{{HYPERPARAMETERS_SECTION}}": _build_hyperparameters_section(stats_dict["configs_used"]),
    }

    rendered = template
    for key, val in replacements.items():
        rendered = rendered.replace(key, val)

    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / f"{stats_dict['experiment_name']}.md"
    report_path.write_text(rendered, encoding="utf-8")

    # Also generate IA x Freq performance scatter plots (OWA, CWA, Overall)
    generate_performance_ia_freq_plots(
        stats_dict=stats_dict,
        experiment_dir=experiment_dir,
        clusterings_root=project_root / "outputs" / "go_clusterings",
    )
    return report_path
