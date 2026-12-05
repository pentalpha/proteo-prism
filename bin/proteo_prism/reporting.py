"""
Automated Markdown report and diagnostic chart generation for Proteo-Prism experiments.
Uses `bin/proteo_prism/templates/experiment_report_template.md` and saves reports to
`outputs/reports/<experiment_folder_name>.md`.
"""
from __future__ import annotations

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

    macro_vals = [_fmt_pct(macro_row.get(col)) for col in METRIC_COLUMNS]
    macro_vals[-1] = f"**{macro_vals[-1]}**"
    lines.append(
        "| **Macro Mean** | *All 4 tasks* | — | " + " | ".join(macro_vals) + " |"
    )
    return "\n".join(lines)


def _build_fold_summary_table(tasks_stats: dict) -> str:
    lines = [
        "| Task | Cluster | Mean Trees | Total Fit Time (s) | Fold Mean Overall | Fold Std Overall | Fold Mean OWA Score | Fold Mean CWA Score |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for task_name, t_info in tasks_stats.items():
        f_mean = t_info["cv_folds_mean"]
        f_std = t_info["cv_folds_std"]
        folds = t_info["cv_folds"]
        mean_trees = float(np.mean([f["best_trees"] for f in folds]))
        total_fit = float(np.sum([f["fit_time_sec"] for f in folds]))
        lines.append(
            f"| **{task_name}** | `{t_info['cluster_id']}` | {mean_trees:.1f} | {total_fit:.1f}s | "
            f"**{_fmt_pct(f_mean.get('Overall Score'))}** | ±{_fmt_pct(f_std.get('Overall Score'))} | "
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
    for task_name, cfg in configs_used.items():
        gp = cfg["gbdt_params"]
        vals = [str(gp.get(k, "—")) for k in gbdt_keys]
        blocks.append(f"| **{task_name}** | " + " | ".join(vals) + " |")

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
    blocks.append("\n### Soft Labeling & Random Negative Sampling (`soft_labeling_best_values.csv`)\n")
    blocks.append("| Ontology | " + " | ".join(f"`{k}`" for k in soft_keys) + " |")
    blocks.append("|---|" + "---:|" * len(soft_keys))
    for task_name, cfg in configs_used.items():
        sc = cfg.get("soft_labeling")
        if not sc:
            continue
        vals = [f"{sc[k]:.2f}" if k in sc else "—" for k in soft_keys]
        blocks.append(f"| **{task_name}** | " + " | ".join(vals) + " |")

    return "\n".join(blocks)


def plot_experiment_metrics_summary(stats_dict: dict, out_path: Path) -> None:
    """Render a side-by-side comparison of Test Ensemble vs OOF Validation metrics across tasks."""
    tasks_stats = stats_dict["statistics"]["tasks"]
    task_names = list(tasks_stats.keys())

    fig, (ax_overall, ax_detail) = plt.subplots(
        1, 2, figsize=(14.5, 5.6), gridspec_kw={"width_ratios": [1.0, 1.35]}
    )

    x = np.arange(len(task_names))
    w = 0.25
    oof_scores = [100.0 * (tasks_stats[t]["oof_validation_combined"]["Overall Score"] or 0.0) for t in task_names]
    test_scores = [100.0 * (tasks_stats[t]["test_ensemble"]["Overall Score"] or 0.0) for t in task_names]
    fold_means = [100.0 * (tasks_stats[t]["cv_folds_mean"]["Overall Score"] or 0.0) for t in task_names]
    fold_stds = [100.0 * (tasks_stats[t]["cv_folds_std"]["Overall Score"] or 0.0) for t in task_names]

    b1 = ax_overall.bar(x - w, fold_means, w, yerr=fold_stds, capsize=3, color="#4a7c9b", label="5-Fold Mean ± Std (Val)")
    b2 = ax_overall.bar(x, oof_scores, w, color="#2a9d8f", label="Combined OOF (Val)")
    b3 = ax_overall.bar(x + w, test_scores, w, color="#d94841", label="5-Model Ensemble (Test)")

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

    ax_overall.set_xticks(x)
    ax_overall.set_xticklabels([f"{t}\n({tasks_stats[t]['cluster_id']})" for t in task_names], fontsize=9.5, fontweight="bold")
    ax_overall.set_ylabel("Overall Score (%)", fontsize=10.5, fontweight="bold")
    ax_overall.set_ylim(0, 105)
    ax_overall.set_title("A. Overall Score: Cross-Validation vs. Chronological Test", fontsize=11, fontweight="bold")
    ax_overall.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax_overall.spines["top"].set_visible(False)
    ax_overall.spines["right"].set_visible(False)
    ax_overall.legend(loc="lower right", fontsize=8.3, framealpha=0.92)

    # Panel B: 6 individual metrics on the Test Ensemble per task
    indiv_metrics = ["OWA MCC", "OWA AUPRC", "OWA Fmax", "CWA MCC", "CWA AUPRC", "CWA Fmax"]
    palette = ["#1d4e89", "#2a9d8f", "#68b684", "#e9c46a", "#f4a261", "#e76f51"]
    m_x = np.arange(len(indiv_metrics))
    bar_w = 0.8 / max(1, len(task_names))

    for t_idx, t_name in enumerate(task_names):
        t_m = tasks_stats[t_name]["test_ensemble"]
        vals = [100.0 * (t_m.get(m_name) or 0.0) for m_name in indiv_metrics]
        offset = (t_idx - (len(task_names) - 1) / 2.0) * bar_w
        ax_detail.bar(m_x + offset, vals, bar_w * 0.94, label=t_name, color=palette[t_idx % len(palette)], alpha=0.9)

    ax_detail.set_xticks(m_x)
    ax_detail.set_xticklabels(indiv_metrics, rotation=20, ha="right", fontsize=9.2, fontweight="bold")
    ax_detail.set_ylabel("Metric Score (%)", fontsize=10.5, fontweight="bold")
    ax_detail.set_ylim(0, 105)
    ax_detail.set_title("B. Chronological Test Breakdown Across All 6 Metrics", fontsize=11, fontweight="bold")
    ax_detail.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax_detail.spines["top"].set_visible(False)
    ax_detail.spines["right"].set_visible(False)
    ax_detail.legend(loc="lower right", fontsize=8.8, ncol=2, framealpha=0.92)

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

    replacements = {
        "{{EXPERIMENT_NAME}}": stats_dict["experiment_name"],
        "{{EXPERIMENT_TYPE}}": stats_dict["experiment_type"],
        "{{STARTED_AT}}": stats_dict["started_at"],
        "{{FINISHED_AT}}": stats_dict["finished_at"],
        "{{TOTAL_RUNTIME}}": f"{stats_dict['total_runtime_sec']:.1f}s",
        "{{PLM_MODEL}}": stats_dict["plm_model"],
        "{{CLUSTERING_NAME}}": stats_dict["clustering_name"],
        "{{SPLIT_NAME}}": stats_dict["split_name"],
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
        "{{TEST_METRICS_TABLE}}": _build_metrics_markdown_table(
            stats_dict["statistics"]["tasks"],
            stats_dict["statistics"]["macro_average_test"],
            "test_ensemble",
        ),
        "{{OOF_METRICS_TABLE}}": _build_metrics_markdown_table(
            stats_dict["statistics"]["tasks"],
            stats_dict["statistics"]["macro_average_oof_val"],
            "oof_validation_combined",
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
    return report_path

