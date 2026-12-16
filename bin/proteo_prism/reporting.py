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


def _resolve_deeploc_freq_and_ia(project_root: Path | None = None) -> tuple[float, float]:
    """
    Compute `(freq_mean, ia_mean)` in bits across the 15 DeepLoc categories from
    `data/pddb2/deeploc.parquet` (`IA(c) = -log2(P(c))` since DeepLoc categories sit
    directly under the root). Falls back to exact precomputed PDDB 2 constants if unavailable.
    """
    cand_roots = []
    if project_root is not None:
        cand_roots.append(project_root)
    cand_roots.append(Path(__file__).resolve().parents[2])
    for root in cand_roots:
        pq = root / "data" / "pddb2" / "deeploc.parquet"
        if pq.is_file():
            try:
                import polars as pl

                df = pl.read_parquet(pq)
                cats = [c for c in df.columns if c != "id"]
                if cats and df.height > 0:
                    counts = [int(df[c].cast(pl.Int64).sum()) for c in cats]
                    ias = [-float(np.log2(cnt / df.height)) for cnt in counts if cnt > 0]
                    if counts and ias:
                        return float(np.mean(counts)), float(np.mean(ias))
            except Exception:
                pass
    return 4997.07, 3.561


def generate_performance_ia_freq_plots(
    stats_dict: dict,
    experiment_dir: Path,
    clusterings_root: Path | None = None,
) -> list[Path]:
    """
    Generate visual 2-panel performance figures (`figures/perf_ia_freq_oof.png` and
    `figures/perf_ia_freq_test.png`) combining all tasks (`MF`, `BP`, `CC`, `DEEPLOC`):

      - Plot 1 (left): `Freq x IA` landscape colored by `Overall Score (%)`, marker size
        proportional to cluster category count (`n_targets`), task-specific marker shapes,
        and NO marker outlines.
      - Plot 2 (right): `X = CWA Score (%)`, `Y = OWA Score (%)`, color = `Overall Score (%)`,
        size = cluster category count (`n_targets`), same task-specific marker shapes, and
        NO marker outlines.
    """
    tasks_stats = stats_dict.get("statistics", {}).get("tasks", {})
    if not tasks_stats:
        return []

    project_root = clusterings_root.parent.parent if clusterings_root is not None else None
    dl_freq_default, dl_ia_default = _resolve_deeploc_freq_and_ia(project_root)

    # Collect trained cluster/task records across MF, BP, CC, and DEEPLOC
    by_ont: dict[str, list[dict]] = {}
    all_cat_counts: list[int] = []
    for task_key, t_info in tasks_stats.items():
        ont = str(t_info.get("base_ontology") or task_key.split(":")[0]).upper()
        if ont not in ("MF", "BP", "CC", "DEEPLOC"):
            continue
        c_meta = dict(t_info.get("cluster_metadata") or {})
        if ont == "DEEPLOC":
            if not c_meta.get("freq_mean"):
                c_meta["freq_mean"] = dl_freq_default
            if c_meta.get("ia_mean") is None:
                c_meta["ia_mean"] = dl_ia_default
        if c_meta.get("freq_mean") is None or c_meta.get("ia_mean") is None:
            continue

        n_cats = int(t_info.get("n_targets") or c_meta.get("n_terms") or (15 if ont == "DEEPLOC" else 30))
        rec = {
            **t_info,
            "_ont": ont,
            "_freq_mean": float(c_meta["freq_mean"]),
            "_ia_mean": float(c_meta["ia_mean"]),
            "_n_cats": n_cats,
        }
        by_ont.setdefault(ont, []).append(rec)
        all_cat_counts.append(n_cats)

    task_order = [o for o in ("MF", "BP", "CC", "DEEPLOC") if o in by_ont]
    if not task_order:
        return []

    # Optionally load all GO clusters from `clusters.json` for subtle background context in Plot 1
    bg_clusters: list[tuple[float, float, int]] = []
    cname = stats_dict.get("clustering_name")
    if clusterings_root is not None and cname:
        cjson = clusterings_root / cname / "clusters.json"
        if cjson.exists():
            try:
                raw_c = json.loads(cjson.read_text(encoding="utf-8"))
                for ont in ("MF", "BP", "CC"):
                    if ont not in by_ont:
                        continue
                    clist = raw_c.get("ontologies", {}).get(ont.lower(), {}).get("clusters", [])
                    for c in clist:
                        if c.get("freq_mean") and c.get("ia_mean") is not None:
                            bg_clusters.append(
                                (
                                    float(c["freq_mean"]),
                                    float(c["ia_mean"]),
                                    int(c.get("n_terms", 30)),
                                )
                            )
            except (OSError, json.JSONDecodeError, KeyError):
                pass

    task_markers = {
        "MF": "o",
        "BP": "s",
        "CC": "^",
        "DEEPLOC": "D",
    }
    task_display = {
        "MF": "MF",
        "BP": "BP",
        "CC": "CC",
        "DEEPLOC": "DeepLoc",
    }

    total_trained = sum(len(v) for v in by_ont.values())
    cat_lo = min([15, *all_cat_counts])
    cat_hi = max([48, *all_cat_counts])
    # Scale marker areas cleanly by category count (slightly more compact when >80 clusters are plotted)
    s_min, s_max = (45.0, 200.0) if total_trained > 80 else (72.0, 300.0)

    def _cat_to_size(n_c: float) -> float:
        if cat_hi <= cat_lo:
            return 0.5 * (s_min + s_max)
        frac = max(0.0, min(1.0, (float(n_c) - cat_lo) / (cat_hi - cat_lo)))
        return s_min + frac * (s_max - s_min)

    # Rich, high-contrast perceptually uniform colormap clipped away from pale white/yellow so
    # outline-free markers (`edgecolors="none"`) remain crisp across the entire score spectrum.
    base_cmap = plt.get_cmap("plasma")
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "plasma_rich", base_cmap(np.linspace(0.03, 0.88, 256))
    )

    figs_dir = experiment_dir / "figures"
    figs_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    for split_key, split_label, fname in (
        ("oof_validation_combined", "OOF Validation", "perf_ia_freq_oof.png"),
        ("test_ensemble", "Time-Split Test Ensemble", "perf_ia_freq_test.png"),
    ):
        overall_vals: list[float] = []
        cwa_vals_all: list[float] = []
        owa_vals_all: list[float] = []
        for ont in task_order:
            for rec in by_ont[ont]:
                m_dict = rec.get(split_key) or {}
                ov = m_dict.get("Overall Score")
                cw = m_dict.get("CWA Score")
                ow = m_dict.get("OWA Score")
                if ov is not None and not (isinstance(ov, float) and np.isnan(ov)):
                    overall_vals.append(100.0 * float(ov))
                if cw is not None and not (isinstance(cw, float) and np.isnan(cw)):
                    cwa_vals_all.append(100.0 * float(cw))
                if ow is not None and not (isinstance(ow, float) and np.isnan(ow)):
                    owa_vals_all.append(100.0 * float(ow))

        if not overall_vals:
            continue

        vmin = float(min(overall_vals))
        vmax = float(max(overall_vals))
        if vmax - vmin < 1.0:
            vmin = max(0.0, vmin - 2.0)
            vmax = min(100.0, vmax + 2.0)
        norm = matplotlib.colors.Normalize(vmin=vmin, vmax=vmax)

        fig = plt.figure(figsize=(15.2, 7.0), dpi=180, facecolor="white")
        gs = fig.add_gridspec(1, 2, left=0.06, right=0.895, bottom=0.205, top=0.85, wspace=0.18)
        ax1 = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[0, 1])

        for ax in (ax1, ax2):
            ax.set_facecolor("#f4f6f9")
            ax.grid(True, which="major", linestyle="-", linewidth=0.7, color="white", alpha=0.95, zorder=1)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_color("#cbd5e1")
            ax.spines["bottom"].set_color("#cbd5e1")

        # ---------------- PLOT 1: IA x Freq Landscape (Overall Score %) ----------------
        if bg_clusters and total_trained < len(bg_clusters):
            ax1.scatter(
                [p[0] for p in bg_clusters],
                [p[1] for p in bg_clusters],
                s=[0.42 * _cat_to_size(p[2]) for p in bg_clusters],
                color="#cbd5e1",
                alpha=0.42,
                edgecolors="none",
                linewidths=0.0,
                zorder=2,
            )

        last_sc = None
        marker_alpha = 0.86 if total_trained > 40 else 0.90

        for ont in task_order:
            xs, ys, cs, ss = [], [], [], []
            for rec in by_ont[ont]:
                m_dict = rec.get(split_key) or {}
                ov = m_dict.get("Overall Score")
                if ov is None or (isinstance(ov, float) and np.isnan(ov)):
                    continue
                xs.append(rec["_freq_mean"])
                ys.append(rec["_ia_mean"])
                cs.append(100.0 * float(ov))
                ss.append(_cat_to_size(rec["_n_cats"]))
            if xs:
                last_sc = ax1.scatter(
                    xs,
                    ys,
                    c=cs,
                    s=ss,
                    cmap=cmap,
                    norm=norm,
                    marker=task_markers[ont],
                    alpha=marker_alpha,
                    edgecolors="none",
                    linewidths=0.0,
                    zorder=4 if ont != "DEEPLOC" else 5,
                )

        ax1.set_xscale("log")
        ax1.grid(True, which="minor", axis="x", linestyle=":", linewidth=0.45, color="#e2e8f0", zorder=1)
        ax1.set_xlabel("Cluster Mean Frequency in Swiss-Prot (log scale)", fontsize=10.5, fontweight="bold", labelpad=7)
        ax1.set_ylabel("Cluster Mean Information Accretion (bits)", fontsize=10.5, fontweight="bold", labelpad=7)
        mean_ov = float(np.mean(overall_vals))
        ax1.set_title(
            f"Freq × IA Landscape — Overall Score (mean = {mean_ov:.1f}%)",
            fontsize=11.4,
            fontweight="bold",
            pad=10,
        )

        # ---------------- PLOT 2: CWA Score vs OWA Score (Overall Score %) ----------------
        if cwa_vals_all and owa_vals_all:
            x_pad = max(3.5, 0.08 * (max(cwa_vals_all) - min(cwa_vals_all) + 1e-6))
            y_pad = max(3.0, 0.08 * (max(owa_vals_all) - min(owa_vals_all) + 1e-6))
            x_lo = max(0.0, min(cwa_vals_all) - x_pad)
            x_hi = min(102.0, max(cwa_vals_all) + x_pad)
            y_lo = max(0.0, min(owa_vals_all) - y_pad)
            y_hi = min(102.0, max(owa_vals_all) + y_pad)
            ax2.set_xlim(x_lo, x_hi)
            ax2.set_ylim(y_lo, y_hi)

            # Subtle iso-Overall lines: Overall = (CWA + OWA) / 2  =>  OWA = 2*Overall - CWA
            xs_iso = np.linspace(x_lo, x_hi, 200)
            for iso_ov in (40, 50, 60, 70, 80, 90):
                ys_iso = 2.0 * iso_ov - xs_iso
                mask = (ys_iso >= y_lo) & (ys_iso <= y_hi)
                if np.count_nonzero(mask) >= 10:
                    ax2.plot(
                        xs_iso[mask],
                        ys_iso[mask],
                        linestyle="--",
                        linewidth=0.8,
                        color="#94a3b8",
                        alpha=0.40,
                        zorder=2,
                    )
                    valid_idxs = np.flatnonzero(mask)
                    lbl_i = int(valid_idxs[min(len(valid_idxs) - 1, max(0, int(0.12 * len(valid_idxs))))])
                    ax2.text(
                        float(xs_iso[lbl_i]),
                        float(ys_iso[lbl_i]),
                        f" {iso_ov}% ",
                        fontsize=7.3,
                        color="#64748b",
                        ha="center",
                        va="center",
                        bbox={"boxstyle": "round,pad=0.08", "facecolor": "#f4f6f9", "edgecolor": "none", "alpha": 0.88},
                        zorder=2,
                    )

        for ont in task_order:
            xs, ys, cs, ss = [], [], [], []
            for rec in by_ont[ont]:
                m_dict = rec.get(split_key) or {}
                cw = m_dict.get("CWA Score")
                ow = m_dict.get("OWA Score")
                ov = m_dict.get("Overall Score")
                if any(v is None or (isinstance(v, float) and np.isnan(v)) for v in (cw, ow, ov)):
                    continue
                xs.append(100.0 * float(cw))
                ys.append(100.0 * float(ow))
                cs.append(100.0 * float(ov))
                ss.append(_cat_to_size(rec["_n_cats"]))
            if xs:
                last_sc = ax2.scatter(
                    xs,
                    ys,
                    c=cs,
                    s=ss,
                    cmap=cmap,
                    norm=norm,
                    marker=task_markers[ont],
                    alpha=marker_alpha,
                    edgecolors="none",
                    linewidths=0.0,
                    zorder=4 if ont != "DEEPLOC" else 5,
                )

        mean_cwa = float(np.mean(cwa_vals_all)) if cwa_vals_all else float("nan")
        mean_owa = float(np.mean(owa_vals_all)) if owa_vals_all else float("nan")
        ax2.set_xlabel("CWA Score (%)", fontsize=10.5, fontweight="bold", labelpad=7)
        ax2.set_ylabel("OWA Score (%)", fontsize=10.5, fontweight="bold", labelpad=7)
        ax2.set_title(
            f"CWA vs. OWA Score (mean CWA = {mean_cwa:.1f}%, OWA = {mean_owa:.1f}%)",
            fontsize=11.4,
            fontweight="bold",
            pad=10,
        )

        # ---------------- SHARED COLORBAR & BOTTOM LEGENDS ----------------
        if last_sc is not None:
            cbar_ax = fig.add_axes([0.912, 0.205, 0.017, 0.645])
            cbar = fig.colorbar(last_sc, cax=cbar_ax)
            cbar.outline.set_visible(False)
            cbar.set_label(
                f"Overall Score (%)  [{vmin:.1f}% – {vmax:.1f}%]",
                fontsize=10.5,
                fontweight="bold",
                labelpad=8,
            )

        # Clean unified bottom strip with Task shapes + Category count bubble sizes (all outline-free!)
        task_handles = [
            plt.scatter(
                [],
                [],
                marker=task_markers[ont],
                s=115,
                color="#475569",
                edgecolors="none",
                linewidths=0.0,
                label=f"{task_display[ont]} ({len(by_ont[ont])})",
            )
            for ont in task_order
        ]
        ref_cats = sorted({int(min(all_cat_counts)), int(round(float(np.median(all_cat_counts)))), int(max(all_cat_counts))})
        size_handles = [
            plt.scatter(
                [],
                [],
                marker="o",
                s=_cat_to_size(rc),
                color="#64748b",
                alpha=0.75,
                edgecolors="none",
                linewidths=0.0,
                label=f"{rc} cats",
            )
            for rc in ref_cats
        ]

        leg_tasks = fig.legend(
            handles=task_handles,
            loc="lower center",
            bbox_to_anchor=(0.28, 0.018),
            ncol=len(task_handles),
            frameon=True,
            facecolor="#f8fafc",
            edgecolor="#e2e8f0",
            fontsize=9.3,
            title="Task (Shape)",
            title_fontsize=9.3,
        )
        fig.add_artist(leg_tasks)
        fig.legend(
            handles=size_handles,
            loc="lower center",
            bbox_to_anchor=(0.68, 0.018),
            ncol=len(size_handles),
            frameon=True,
            facecolor="#f8fafc",
            edgecolor="#e2e8f0",
            fontsize=9.3,
            title="Cluster Size (Categories)",
            title_fontsize=9.3,
        )

        fig.suptitle(
            f"Proteo-PRISM Performance Overview — {split_label} ({total_trained} trained models)\n"
            f"{stats_dict.get('experiment_name', experiment_dir.name)}"
            + (f"  |  {cname}" if cname else ""),
            fontsize=12.6,
            fontweight="bold",
            y=0.965,
        )

        out_path = figs_dir / fname
        fig.savefig(out_path, dpi=180)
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
