"""
Pipeline de Treinamento — Fase 2: Otimização de Classificadores em Duas Rodadas (+ Rodada 3 Completa).

Executa até 3 rodadas (`--n-rounds {1,2,3}`, padrão `3`):
  - Rodada 1: Avalia `--n-random-configs` combinações aleatórias (de `sample_metaparameters.py`)
    nos clusters representativos (`--rep-perc`, padrão `0.08`) usando splits rápidos (`first_last`).
    Calcula APENAS métricas de validação (OOF) — sem métricas de teste.
  - Rodada 2: Calcula novos ranges de alta performance separadamente por tarefa (top 20% de
    combinações +/- 10% nos parâmetros `int`/`float`; sem expansão nos `discrete_choice`),
    avalia `n_random_configs // 2` combinações em `rep_perc * 2` clusters representativos, e
    adiciona +1 combinação (a melhor da Rodada 1 do cluster representativo da Rodada 1 mais
    próximo) caso ainda não tenha sido tentada naquele cluster. Calcula APENAS validação.
  - Rodada 3 (executada somente quando `--n-rounds 3`): Treina TODOS os splits (`0..K-1`) de
    TODOS os clusters de cada tarefa (usando a melhor combinação própria da R1/R2 nos clusters
    já otimizados, e a melhor combinação do representante da Rodada 2 mais próximo nos demais),
    gera métricas de teste com os scores em sua forma RAW (`normalize_go=False`), salva modelos
    completos `.joblib` (e exporta opcionalmente para ONNX com `--export-onnx`).

Retomada automática (padrão ativo):
  - Antes de criar uma nova pasta de experimento, busca automaticamente em `outputs/experiments/`
    um experimento incompleto (`experiment_config.json` presente e `stats.json` ausente) com a
    mesma assinatura exata de parâmetros e retoma exatamente do split/tentativa onde parou.
    Use `--fresh` para forçar a criação de um novo diretório.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

# Force unbuffered stdout/stderr
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True, write_through=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(line_buffering=True, write_through=True)

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np

BIN_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BIN_DIR.parent
if str(BIN_DIR) not in sys.path:
    sys.path.insert(0, str(BIN_DIR))

from proteo_prism.gene_ontology import create_ontology_dictionaries_full
from proteo_prism.optimization_utils import evaluate_predictions_filtered
from proteo_prism.phase1_data import (
    load_best_extra_features,
    load_best_poolings,
    resolve_ref_config_path,
)
from proteo_prism.phase2_optimization import (
    atomic_write_json,
    build_phase2_tracker_plan,
    compute_round_cluster_selections,
    ensure_round1_task_plan,
    ensure_round2_task_plan,
    ensure_round3_task_plan,
    estimate_cluster_valid_proteins_by_split,
    evaluate_full_ontology_raw_test_metrics,
    load_completed_task_trials,
    plot_final_qualities,
    plot_phase2_hyperparameter_spaces,
    plot_phase2_optimization_timeline,
    plot_phase2_round_clusters_map,
    rebuild_optimization_trials_tables,
    sort_round3_assignments_by_ia_freq,
    unique_tmp_path,
)
from proteo_prism.prepared_datasets import (
    ALL_POOLINGS,
    load_semi_ready_deeploc_targets,
    load_semi_ready_features,
    load_semi_ready_go_targets,
    prepare_feature_parquets,
    prepare_target_parquets,
)
from proteo_prism.progress_tracker import (
    OverallProgressTracker,
    RealTimeExperimentLogger,
    run_split_worker_unbuffered,
)
from proteo_prism.reporting import (
    METRIC_COLUMNS,
    generate_performance_ia_freq_plots,
    plot_experiment_metrics_summary,
)
from proteo_prism.sample_metaparameters import extract_gbdt_and_soft_cfg
from train_phase1_classifiers import (
    _aggregate_fold_metrics,
    _compute_macro_across_tasks,
    _ensure_base_pddb2_data,
    _ensure_physic_features_if_needed,
    _resolve_active_splits,
    _save_incremental_test_preds,
    _save_incremental_val_preds,
    collect_experiment_cluster_summaries,
    ensure_go_clustering,
    ensure_protein_split,
    is_cluster_completed_on_disk,
    is_split_completed_on_disk,
)


def build_phase2_experiment_signature(
    *,
    n_rounds: int,
    n_random_configs: int,
    plm_tag: str,
    plm_model: str,
    test_perc: float,
    n_splits_param: int,
    opt_active_splits: list[int],
    min_proteins: int,
    min_cluster_size: int,
    max_cluster_size: int,
    explicit_split_dir: Path | None,
    explicit_clustering_dir: Path | None,
    rep_perc: float,
    significant_k: int | None,
    min_eval_positives: int,
    nan_to_info_ratio: float,
    seed: int,
    extra_by_task: dict[str, list[str]],
) -> dict[str, Any]:
    return {
        "phase": 2,
        "n_rounds": int(n_rounds),
        "n_random_configs": int(n_random_configs),
        "plm_tag": plm_tag,
        "plm_model": plm_model,
        "test_perc": round(float(test_perc), 6),
        "n_splits": int(n_splits_param),
        "opt_active_splits": [int(s) for s in opt_active_splits],
        "min_proteins": int(min_proteins),
        "min_cluster_size": int(min_cluster_size),
        "max_cluster_size": int(max_cluster_size),
        "explicit_split_name": explicit_split_dir.name if explicit_split_dir else None,
        "explicit_clustering_name": explicit_clustering_dir.name if explicit_clustering_dir else None,
        "rep_perc": None if significant_k is not None else round(float(rep_perc), 6),
        "significant_k": int(significant_k) if significant_k is not None else None,
        "min_eval_positives": int(min_eval_positives),
        "nan_to_info_ratio": round(float(nan_to_info_ratio), 6),
        "seed": int(seed),
        "extra_features_by_task": {k: list(v) for k, v in extra_by_task.items()},
    }


def phase2_signatures_compatible(
    saved_cfg: dict[str, Any],
    candidate_sig: dict[str, Any],
    requested_tasks: list[str],
) -> bool:
    saved_sig = saved_cfg.get("signature")
    if not isinstance(saved_sig, dict):
        return False
    if int(saved_sig.get("phase", 1)) != 2:
        return False
    saved_planned = [str(t).upper() for t in saved_cfg.get("planned_tasks", [])]
    if not set(requested_tasks).issubset(set(saved_planned)):
        return False

    scalar_keys = (
        "phase",
        "n_rounds",
        "n_random_configs",
        "plm_tag",
        "plm_model",
        "test_perc",
        "n_splits",
        "opt_active_splits",
        "min_proteins",
        "min_cluster_size",
        "max_cluster_size",
        "explicit_split_name",
        "explicit_clustering_name",
        "rep_perc",
        "significant_k",
        "min_eval_positives",
        "nan_to_info_ratio",
        "seed",
    )
    for k in scalar_keys:
        if saved_sig.get(k) != candidate_sig.get(k):
            return False

    saved_ef = saved_sig.get("extra_features_by_task", {})
    cand_ef = candidate_sig.get("extra_features_by_task", {})
    for t in requested_tasks:
        if list(saved_ef.get(t, [])) != list(cand_ef.get(t, [])):
            return False
    return True


def find_matching_incomplete_phase2_experiment(
    experiments_root: Path,
    candidate_sig: dict[str, Any],
    requested_tasks: list[str],
) -> Path | None:
    if not experiments_root.is_dir():
        return None
    matches: list[Path] = []
    for d in sorted(experiments_root.iterdir()):
        if not d.is_dir():
            continue
        cfg_p = d / "experiment_config.json"
        if not cfg_p.is_file() or (d / "stats.json").is_file():
            continue
        try:
            saved_cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if phase2_signatures_compatible(saved_cfg, candidate_sig, requested_tasks):
            matches.append(d)
    return matches[-1] if matches else None


def check_phase2_all_planned_items_done(
    exp_dir: Path,
    planned_items_by_task: dict[str, list[dict[str, Any]]],
    save_models_r3: bool = True,
) -> dict[str, list[str]]:
    """Return `{task: [missing_item_id, ...]}` across all planned rounds and tasks."""
    val_metrics_dir = exp_dir / "validation_metrics"
    preds_dir = exp_dir / "predictions"
    models_dir = exp_dir / "models"
    missing: dict[str, list[str]] = {}

    for t_upper, items in planned_items_by_task.items():
        t_miss: list[str] = []
        for it in items:
            rnd = int(it.get("round", 1))
            if rnd in (1, 2):
                s_path = exp_dir / str(it["summary_rel_path"])
                if not s_path.is_file():
                    t_miss.append(str(it["item_id"]))
            else:
                cid = str(it["cluster_id"])
                sp = [int(s) for s in it["active_splits"]]
                if not is_cluster_completed_on_disk(
                    cluster_id=cid,
                    active_splits=sp,
                    val_metrics_dir=val_metrics_dir,
                    preds_dir=preds_dir,
                    models_dir=models_dir,
                    save_models=save_models_r3,
                ):
                    t_miss.append(str(it["item_id"]))
        if t_miss:
            missing[t_upper] = t_miss
    return missing


def plot_phase2_optimization_progression(
    exp_dir: Path,
    planned_tasks: list[str],
    n_rounds: int,
    out_path: Path,
    n_random_configs: int | None = None,
) -> None:
    """Render Phase 2 optimization timeline and hyperparameter search-space figures."""
    try:
        plot_phase2_optimization_timeline(
            exp_dir=exp_dir,
            planned_tasks=planned_tasks,
            n_random_configs=n_random_configs,
            out_path=out_path,
        )
        plot_final_qualities(
            exp_dir=exp_dir,
            planned_tasks=planned_tasks,
            out_path=out_path.parent / "final_qualities.png",
        )
        plot_phase2_hyperparameter_spaces(
            exp_dir=exp_dir,
            planned_tasks=planned_tasks,
            out_path=out_path.parent / "phase2_hyperparameter_spaces.png",
        )
    except Exception as exc:
        sys.stderr.write(f"[phase2-timeline warning] Non-fatal plot update error: {exc}\n")


def generate_phase2_markdown_report(
    stats_payload: dict[str, Any],
    exp_dir: Path,
    reports_dir: Path,
) -> Path:
    """Write a detailed automated Markdown report for Phase 2 (`outputs/reports/<exp_name>.md`)."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    exp_name = str(stats_payload["experiment_name"])
    report_path = reports_dir / f"{exp_name}.md"
    n_rounds = int(stats_payload["n_rounds"])
    n_rand = int(stats_payload["n_random_configs"])

    def _pct(v: Any) -> str:
        return f"{100.0 * float(v):.2f}%" if v is not None else "—"

    lines = [
        f"# Phase 2 Optimization Report: `{exp_name}`",
        "",
        f"- **Experiment Type:** `{stats_payload['experiment_type']}` (`Phase 2`, `n_rounds = {n_rounds}`)",
        f"- **Started At:** `{stats_payload['started_at']}` | **Finished At:** `{stats_payload['finished_at']}` | **Cumulative GPU Fit Time:** `{stats_payload['cumulative_gpu_fit_sec']}s`",
        f"- **PLM Encoder:** `{stats_payload['plm_model']}`",
        f"- **GO Clustering Used:** `{stats_payload['clustering_name']}`",
        f"- **Protein Split Used:** `{stats_payload['split_name']}`",
        f"- **Tasks Scheduled:** `{', '.join(stats_payload['tasks_trained'])}`",
        f"- **Random Configs (Round 1 / Round 2):** `{n_rand}` / `{max(1, n_rand // 2)}` (+1 nearest-R1 transfer for new R2 clusters)",
        f"- **Full 5-Split Ensemble Trained:** `{'YES (Round 3 completed)' if n_rounds == 3 else 'NO (n_rounds < 3)'}`",
        f"- **Trials Table:** `{exp_dir / 'optimization_trials.tsv'}` (`{stats_payload.get('n_trial_rows', 0)}` rows)",
        "",
        "---",
        "",
        "## 1. Optimization Summary by Round & Task (Validation OOF Overall Score)",
        "",
        "| Task | Round 1 Trials | R1 Mean / Max Val | Round 2 Trials | R2 Mean / Max Val | Round 3 Full Clusters | R3 Mean Val OOF |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    opt_sum = stats_payload.get("optimization_summary", {})
    for t_upper in stats_payload["tasks_trained"]:
        ts = opt_sum.get(t_upper, {})
        r1 = ts.get("round_1", {})
        r2 = ts.get("round_2", {})
        r3 = ts.get("round_3", {})
        r1_str = f"{_pct(r1.get('mean_oof_overall'))} / **{_pct(r1.get('max_oof_overall'))}**" if r1.get("n_trials") else "—"
        r2_str = f"{_pct(r2.get('mean_oof_overall'))} / **{_pct(r2.get('max_oof_overall'))}**" if r2.get("n_trials") else "—"
        r3_str = f"**{_pct(r3.get('mean_oof_overall'))}**" if r3.get("n_clusters") else "—"
        lines.append(
            f"| **{t_upper}** | {r1.get('n_trials', 0)} | {r1_str} | "
            f"{r2.get('n_trials', 0)} | {r2_str} | {r3.get('n_clusters', 0)} | {r3_str} |"
        )

    if n_rounds >= 2:
        lines.extend(
            [
                "",
                "---",
                "",
                "## 2. Per-Task Round 1 Config Ranking & Round 2 Refined Ranges (Top 20% ± 10%)",
                "",
            ]
        )
        for t_upper in stats_payload["tasks_trained"]:
            r1_rank = opt_sum.get(t_upper, {}).get("round1_config_ranking") or []
            r2_sp = opt_sum.get(t_upper, {}).get("round2_refined_ranges")
            if not r1_rank and not r2_sp:
                continue
            lines.append(f"### {t_upper}")
            if r1_rank:
                lines.append("#### Ranking of Round 1 Configurations (by Task Validation OOF Overall Score)")
                lines.append("| Rank | Config ID | Mean Val OOF Overall | Top 20%? | Key Params (`depth`, `lr`, `l2`, `colsample`, `subsample`, `ntrees`) |")
                lines.append("|---:|---|---:|:---:|---|")
                for rk in r1_rank:
                    p = rk.get("parameters") or {}
                    top_badge = "YES" if rk.get("selected_in_top_20pct") else "no"
                    kp = (
                        f"`d={p.get('max_depth')}, lr={p.get('lr')}, l2={p.get('lambda_l2')}, "
                        f"col={p.get('colsample')}, sub={p.get('subsample')}, T={p.get('ntrees')}`"
                    )
                    lines.append(
                        f"| {rk.get('rank')} | `{rk.get('config_id')}` | **{_pct(rk.get('mean_val_oof_overall_score'))}** | {top_badge} | {kp} |"
                    )
                lines.append("")
            if r2_sp:
                lines.append("#### Resulting Round 2 High-Performance Ranges")
                lines.append("| Parameter | Refined Range / Choices |")
                lines.append("|---|---|")
                for pk, pv in r2_sp.items():
                    lines.append(f"| `{pk}` | `{pv}` |")
                lines.append("")

    if n_rounds == 3:
        full_ont_raw = stats_payload.get("statistics", {}).get("full_ontology_test_raw", {})
        macro_test_raw = stats_payload.get("statistics", {}).get("macro_average_test_raw", {})
        macro_val = stats_payload.get("statistics", {}).get("macro_average_oof_val", {})

        lines.extend(
            [
                "---",
                "",
                "## 3. Round 3 Final Testing Metrics — Raw Scores (`normalize_go=False`)",
                "",
                "> **Raw Score Baseline:** As specified for Phase 2, held-out chronological time-split test metrics are computed first on raw ensemble scores prior to cross-cluster GO graph hierarchical regularization.",
                "",
                "### 3.1 Unified Full-Ontology Raw Test Performance (Concatenated Across All Clusters)",
                "",
                "| Task | Eval / Total Cols | OWA MCC | OWA AUPRC | OWA Fmax | CWA MCC | CWA AUPRC | CWA Fmax | Overall Score (Raw) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for t_upper in stats_payload["tasks_trained"]:
            m = full_ont_raw.get(t_upper) or {}
            if not m:
                continue
            ev_str = f"{m.get('n_evaluated_columns', 0)} / {m.get('n_total_columns', 0)}"
            lines.append(
                f"| **{t_upper}** | {ev_str} | {_pct(m.get('OWA MCC'))} | {_pct(m.get('OWA AUPRC'))} | "
                f"{_pct(m.get('OWA Fmax'))} | {_pct(m.get('CWA MCC'))} | {_pct(m.get('CWA AUPRC'))} | "
                f"{_pct(m.get('CWA Fmax'))} | **{_pct(m.get('Overall Score'))}** |"
            )

        lines.extend(
            [
                "",
                "### 3.2 Cluster Macro-Average Summary",
                "",
                f"- **Macro Mean OOF Validation Overall Score (across all trained clusters):** **{_pct(macro_val.get('Overall Score'))}**",
                f"- **Macro Mean Raw Test Ensemble Overall Score (across all trained clusters):** **{_pct(macro_test_raw.get('Overall Score'))}**",
            ]
        )

    onnx_info = stats_payload.get("onnx_export") or {}
    if onnx_info.get("enabled"):
        lines.extend(
            [
                "",
                "---",
                "",
                "## 4. Canonical CPU ONNX Meta-Model Export",
                "",
                f"- **Output Directory:** `{onnx_info.get('output_dir')}`",
                f"- **Clusters Converted:** `{onnx_info.get('n_clusters_converted')}` (`{onnx_info.get('total_onnx_files')}` `.onnx` split files)",
            ]
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## Artifacts",
            f"- **Experiment Directory:** `{exp_dir}`",
            f"- **Optimization Trials Table:** `{exp_dir / 'optimization_trials.tsv'}` (also `.csv` and `.parquet`)",
            f"- **Stats JSON:** `{exp_dir / 'stats.json'}`",
        ]
    )

    tmp_md = unique_tmp_path(report_path, suffix_ext=".md")
    tmp_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp_md, report_path)
    return report_path


def _execute_trial_splits(
    *,
    exp_dir: Path,
    runs_dir: Path,
    progress_dir: Path,
    figs_dir: Path,
    val_metrics_dir: Path,
    features_dir: Path,
    target_dir: Path,
    obo_path: Path,
    base_ont: str,
    cluster_id: str,
    is_deeploc: bool,
    task_poolings: list[str],
    gbdt_params: dict[str, Any],
    trial_soft_cfg: dict[str, Any] | None,
    active_splits: list[int],
    runs_rel_dir: str,
    trial_tag: str,
    predict_test: bool,
    save_models: bool,
    task_model_dir: Path | None,
    test_ids: list[str] | None,
    preds_dir: Path | None,
    nan_to_info_ratio: float,
    min_eval_positives: int,
    plot_interval_sec: float,
    seed: int,
    parents_dict_full: dict | None,
    children_dict_full: dict | None,
    go_sortings: dict | None,
    overall_tracker: OverallProgressTracker,
    planned_for_tracker: dict[str, list[dict[str, Any]]],
    planned_tasks_list: list[str],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, np.ndarray], dict[str, list[str]]]:
    """
    Execute (or resume split-by-split) all `active_splits` of one optimization trial or
    Round 3 full cluster run, returning `(oof_metrics, cv_folds_records, test_preds_by_split, val_ids_by_split)`.
    """
    meta = json.loads((target_dir / "meta.json").read_text(encoding="utf-8"))
    target_labels = [str(t) for t in meta["terms"]]
    weights = np.array(meta["weights"], dtype=np.float64)

    val_ids_by_split: dict[str, list[str]] = {}
    val_preds_by_split: dict[str, np.ndarray] = {}
    test_preds_by_split: dict[str, np.ndarray] = {}
    oof_cwa_chunks: list[np.ndarray] = []
    oof_owa_chunks: list[np.ndarray] = []
    cv_folds_records: list[dict[str, Any]] = []

    if save_models and task_model_dir is not None:
        task_model_dir.mkdir(parents=True, exist_ok=True)

    progress_plot_path = str(figs_dir / f"progress_{trial_tag}.png")
    progress_json_path = str(progress_dir / f"{trial_tag}_loss_history.json")

    for split_pos, fold_k in enumerate(active_splits):
        split_col = f"split_{fold_k}"
        split_work_dir = runs_dir / runs_rel_dir / split_col
        split_work_dir.mkdir(parents=True, exist_ok=True)

        model_file = (
            str(task_model_dir / f"fold_{fold_k}.joblib")
            if (save_models and task_model_dir is not None)
            else None
        )
        val_metrics_file = split_work_dir / f"{trial_tag}_fold_{fold_k}_val.json"
        job_cfg_path = split_work_dir / "job_config.json"

        split_was_resumed = is_split_completed_on_disk(
            split_work_dir=split_work_dir,
            model_file=model_file,
            save_models=save_models,
            predict_test=predict_test,
        )
        if split_was_resumed:
            print(
                f"    [resume-skip] Split {trial_tag}/split_{fold_k} already completed on disk; reloading."
            )
        else:
            for stale_tmp in split_work_dir.glob(".*tmp*"):
                stale_tmp.unlink(missing_ok=True)

            job_cfg = {
                "work_dir": str(split_work_dir),
                "task_key": base_ont,
                "cluster_id": cluster_id,
                "fold_k": fold_k,
                "is_deeploc": is_deeploc,
                "poolings": task_poolings,
                "features_dir": str(features_dir),
                "target_dir": str(target_dir),
                "obo_path": str(obo_path),
                "gbdt_params": gbdt_params,
                "soft_cfg": trial_soft_cfg,
                "nan_to_info_ratio": 0.0 if is_deeploc else nan_to_info_ratio,
                "min_eval_positives": min_eval_positives,
                "predict_test": predict_test,
                "save_model_path": model_file,
                "progress_plot_path": progress_plot_path,
                "progress_json_path": progress_json_path,
                "plot_interval_sec": plot_interval_sec,
                "val_metrics_out_path": str(val_metrics_file),
                "seed": seed,
            }
            atomic_write_json(job_cfg_path, job_cfg)

            run_split_worker_unbuffered(
                cmd=[
                    sys.executable,
                    "-u",
                    str(BIN_DIR / "train_single_split_gbdt.py"),
                    "--job-config",
                    str(job_cfg_path),
                ],
                stdout_log_path=split_work_dir / "gbdt_stdout.log",
                stderr_log_path=split_work_dir / "gbdt_stderr.log",
                cwd=PROJECT_ROOT,
            )

        va_ids_k: list[str] = json.loads(
            (split_work_dir / "val_ids.json").read_text(encoding="utf-8")
        )
        val_pred_k = np.load(split_work_dir / "val_pred.npy")
        fold_eval = json.loads(
            (split_work_dir / "split_summary.json").read_text(encoding="utf-8")
        )

        if not is_deeploc:
            _, fold_val_cwa, fold_val_owa, _ = load_semi_ready_go_targets(
                target_dir / f"fold_{fold_k}_val_targets.parquet",
                expected_ids=va_ids_k,
            )
        else:
            _, fold_val_cwa, fold_val_owa, _ = load_semi_ready_deeploc_targets(
                target_dir / f"fold_{fold_k}_val_targets.parquet",
                expected_ids=va_ids_k,
            )

        val_ids_by_split[split_col] = va_ids_k
        val_preds_by_split[split_col] = val_pred_k
        oof_cwa_chunks.append(fold_val_cwa)
        oof_owa_chunks.append(fold_val_owa)
        cv_folds_records.append(fold_eval)

        if predict_test:
            test_pred_k = np.load(split_work_dir / "test_pred.npy")
            test_preds_by_split[split_col] = test_pred_k
            if preds_dir is not None and test_ids is not None:
                _save_incremental_val_preds(
                    preds_dir / f"{cluster_id}_val_preds.parquet",
                    val_ids_by_split=val_ids_by_split,
                    val_preds_by_split=val_preds_by_split,
                    n_targets=len(target_labels),
                )
                _save_incremental_test_preds(
                    preds_dir / f"{cluster_id}_test_preds.parquet",
                    test_ids=test_ids,
                    test_preds_by_split=test_preds_by_split,
                    n_targets=len(target_labels),
                )

        is_last_split = split_pos == (len(active_splits) - 1)
        if not is_last_split:
            prog_snap = overall_tracker.sync_from_disk(
                runs_dir=runs_dir,
                val_metrics_dir=val_metrics_dir,
                planned_tasks=planned_for_tracker,
                current_task=base_ont,
                last_event=f"{base_ont} / {trial_tag} / split_{fold_k}",
            )
            ov_p = prog_snap["overall"]
            ct_p = prog_snap["current_task"]
            ct_eta_str = ct_p["eta_remaining_human"] if ct_p else "0s"
            print(
                f"      [Overall Progress: {ov_p['progress_pct']:.1f}% | "
                f"Models {ov_p['n_models_done']}/{ov_p['n_models_planned']} | "
                f"Task ETA: {ct_eta_str} | Total ETA: {ov_p['eta_remaining_human']}]"
            )

    ordered_split_cols = [f"split_{k}" for k in active_splits]
    oof_preds_all = np.concatenate([val_preds_by_split[s] for s in ordered_split_cols], axis=0)
    oof_cwa_all = np.concatenate(oof_cwa_chunks, axis=0)
    oof_owa_all = np.concatenate(oof_owa_chunks, axis=0)

    oof_combined_metrics = evaluate_predictions_filtered(
        y_pred=oof_preds_all,
        labels=target_labels,
        y_eval_cafa=oof_cwa_all,
        y_eval_owa=oof_owa_all,
        weights=weights,
        parents_dict=parents_dict_full if not is_deeploc else None,
        children_dict=children_dict_full if not is_deeploc else None,
        go_sortings_ont=go_sortings[base_ont] if (not is_deeploc and go_sortings) else None,
        is_deeploc=is_deeploc,
        min_positives=min_eval_positives,
        normalize_go=True,
    )
    return oof_combined_metrics, cv_folds_records, test_preds_by_split, val_ids_by_split


def run_phase2_experiment(
    data_dir: Path = PROJECT_ROOT / "data",
    splits_root: Path = PROJECT_ROOT / "outputs" / "splits",
    clusterings_root: Path = PROJECT_ROOT / "outputs" / "go_clusterings",
    prepared_targets_root: Path = PROJECT_ROOT / "outputs" / "prepared_targets",
    experiments_root: Path | None = None,
    reports_root: Path | None = None,
    *,
    n_rounds: int = 3,
    n_random_configs: int = 32,
    test_perc: float = 0.08,
    n_splits_param: int = 5,
    min_proteins: int = 40,
    min_cluster_size: int = 24,
    max_cluster_size: int = 48,
    explicit_split_dir: Path | None = None,
    explicit_clustering_dir: Path | None = None,
    tasks: list[str] | None = None,
    planned_tasks: list[str] | None = None,
    rep_perc: float = 0.08,
    significant_k: int | None = None,
    opt_splits_mode: str = "first_last",
    explicit_opt_splits: list[int] | None = None,
    plm_tag: str = "esm2_150",
    plm_model: str = "facebook/esm2_t30_150M_UR50D",
    extra_features: list[str] | None = None,
    experiment_type: str = "phase2_two_round_opt",
    experiment_dir: Path | None = None,
    resume: bool = True,
    prepare_only: bool = False,
    finalize_only: bool = False,
    skip_download: bool = False,
    min_eval_positives: int = 5,
    nan_to_info_ratio: float = 0.05,
    plot_interval_sec: float = 300.0,
    save_models: bool = True,
    export_onnx: bool = False,
    remove_joblib_after_onnx: bool = False,
    export_compact: bool = False,
    seed: int = 1337,
) -> tuple[Path, Path]:
    if n_rounds not in (1, 2, 3):
        raise ValueError(f"--n-rounds must be 1, 2, or 3 (got {n_rounds}).")
    if n_random_configs < 1:
        raise ValueError(f"--n-random-configs must be >= 1 (got {n_random_configs}).")
    if prepare_only and finalize_only:
        raise ValueError("`--prepare-only` and `--finalize-only` are mutually exclusive.")
    if export_onnx and n_rounds == 3 and not save_models:
        raise ValueError("`--export-onnx` requires saving Round 3 models (do not pass `--no-save-models`).")

    tasks_list = [t.upper() for t in (tasks or ["MF", "BP", "CC", "DEEPLOC"])]
    planned_tasks_list = [t.upper() for t in (planned_tasks or tasks_list)]
    for t in tasks_list:
        if t not in planned_tasks_list:
            planned_tasks_list.append(t)

    if extra_features is None:
        default_extra_map = load_best_extra_features(
            resolve_ref_config_path(data_dir, "best_extra_features.json")
        )
        extra_by_task: dict[str, list[str]] = {
            t: list(default_extra_map.get(t, [])) for t in planned_tasks_list
        }
    else:
        explicit_extra = [str(f).strip() for f in extra_features if str(f).strip()]
        extra_by_task = {t: list(explicit_extra) for t in planned_tasks_list}
    extra_feats_list: list[str] = list(
        dict.fromkeys(f for t in planned_tasks_list for f in extra_by_task.get(t, []))
    )

    exp_root = (
        experiments_root.resolve()
        if experiments_root is not None
        else (PROJECT_ROOT / "outputs" / "experiments")
    )
    rep_root = (
        reports_root.resolve()
        if reports_root is not None
        else (PROJECT_ROOT / "outputs" / "reports")
    )
    exp_root.mkdir(parents=True, exist_ok=True)
    rep_root.mkdir(parents=True, exist_ok=True)

    opt_active_splits_prelim = _resolve_active_splits(
        n_splits_param, opt_splits_mode, explicit_opt_splits
    )
    candidate_sig = build_phase2_experiment_signature(
        n_rounds=n_rounds,
        n_random_configs=n_random_configs,
        plm_tag=plm_tag,
        plm_model=plm_model,
        test_perc=test_perc,
        n_splits_param=n_splits_param,
        opt_active_splits=opt_active_splits_prelim,
        min_proteins=min_proteins,
        min_cluster_size=min_cluster_size,
        max_cluster_size=max_cluster_size,
        explicit_split_dir=explicit_split_dir,
        explicit_clustering_dir=explicit_clustering_dir,
        rep_perc=rep_perc,
        significant_k=significant_k,
        min_eval_positives=min_eval_positives,
        nan_to_info_ratio=nan_to_info_ratio,
        seed=seed,
        extra_by_task=extra_by_task,
    )

    t_start = time.time()
    now_dt = datetime.now()
    resumed_existing = False

    if experiment_dir is not None:
        exp_dir = experiment_dir.resolve()
        resumed_existing = (exp_dir / "experiment_config.json").is_file()
    elif resume:
        found_dir = find_matching_incomplete_phase2_experiment(
            experiments_root=exp_root,
            candidate_sig=candidate_sig,
            requested_tasks=planned_tasks_list if prepare_only else tasks_list,
        )
        if found_dir is not None:
            exp_dir = found_dir
            resumed_existing = True
        else:
            if finalize_only:
                raise FileNotFoundError(
                    f"No matching incomplete Phase 2 experiment found in {exp_root} for `--finalize-only`."
                )
            exp_dir = exp_root / f"{now_dt.strftime('%Y-%m-%d_%H-%M-%S')}_{experiment_type}"
    else:
        exp_dir = exp_root / f"{now_dt.strftime('%Y-%m-%d_%H-%M-%S')}_{experiment_type}"

    saved_exp_cfg: dict[str, Any] | None = None
    if resumed_existing and (exp_dir / "experiment_config.json").is_file():
        saved_exp_cfg = json.loads((exp_dir / "experiment_config.json").read_text(encoding="utf-8"))
        experiment_name = str(saved_exp_cfg.get("experiment_name", exp_dir.name))
        experiment_type = str(saved_exp_cfg.get("experiment_type", experiment_type))
        try:
            started_dt = datetime.fromisoformat(str(saved_exp_cfg["created_at"]))
        except Exception:
            started_dt = now_dt
        planned_tasks_list = [str(t).upper() for t in saved_exp_cfg["planned_tasks"]]
        for t in tasks_list:
            if t not in planned_tasks_list and not finalize_only and not prepare_only:
                raise ValueError(
                    f"Requested task '{t}' is not in existing experiment's planned_tasks={planned_tasks_list}."
                )
        sig = saved_exp_cfg["signature"]
        n_rounds = int(sig["n_rounds"])
        n_random_configs = int(sig["n_random_configs"])
        plm_tag = str(sig["plm_tag"])
        plm_model = str(sig["plm_model"])
        test_perc = float(sig["test_perc"])
        n_splits_param = int(sig["n_splits"])
        explicit_opt_splits = [int(s) for s in sig["opt_active_splits"]]
        min_proteins = int(sig["min_proteins"])
        min_cluster_size = int(sig["min_cluster_size"])
        max_cluster_size = int(sig["max_cluster_size"])
        if sig.get("significant_k") is not None:
            significant_k = int(sig["significant_k"])
        else:
            significant_k = None
            if sig.get("rep_perc") is not None:
                rep_perc = float(sig["rep_perc"])
        min_eval_positives = int(sig["min_eval_positives"])
        nan_to_info_ratio = float(sig["nan_to_info_ratio"])
        seed = int(sig["seed"])
        extra_by_task = {
            str(k).upper(): [str(x) for x in v]
            for k, v in sig.get("extra_features_by_task", {}).items()
        }
        extra_feats_list = list(
            dict.fromkeys(f for t in planned_tasks_list for f in extra_by_task.get(t, []))
        )
        if saved_exp_cfg.get("split_dir") and explicit_split_dir is None:
            cand_sp = Path(saved_exp_cfg["split_dir"])
            if cand_sp.is_dir():
                explicit_split_dir = cand_sp
        if saved_exp_cfg.get("clustering_dir") and explicit_clustering_dir is None:
            cand_cl = Path(saved_exp_cfg["clustering_dir"])
            if cand_cl.is_dir():
                explicit_clustering_dir = cand_cl
    else:
        experiment_name = exp_dir.name
        started_dt = now_dt

    figs_dir = exp_dir / "figures"
    models_dir = exp_dir / "models"
    preds_dir = exp_dir / "predictions"
    val_metrics_dir = exp_dir / "validation_metrics"
    progress_dir = exp_dir / "progress"
    runs_dir = exp_dir / "runs"
    opt_dir = exp_dir / "optimization"
    for d in (figs_dir, models_dir, preds_dir, val_metrics_dir, progress_dir, runs_dir, opt_dir):
        d.mkdir(parents=True, exist_ok=True)

    if prepare_only:
        log_filename = "training_prepare.log"
    elif finalize_only:
        log_filename = "training_finalize.log"
    elif len(tasks_list) == 1 and len(planned_tasks_list) > 1:
        log_filename = f"training_{tasks_list[0]}.log"
    else:
        log_filename = "training.log"

    with RealTimeExperimentLogger(exp_dir / log_filename):
        mode_tag = (
            "[PREPARE-ONLY] "
            if prepare_only
            else "[FINALIZE-ONLY] "
            if finalize_only
            else "[RESUMING] "
            if resumed_existing
            else ""
        )
        print(f"=== {mode_tag}Phase 2 Experiment: {experiment_name} ===")
        print(f"  Experiment dir   : {exp_dir}")
        print(f"  Real-time log    : {exp_dir / log_filename}")
        print(f"  Rounds scheduled : {n_rounds} (full 5-split training: {'YES' if n_rounds == 3 else 'NO'})")
        print(f"  Random configs   : R1={n_random_configs}, R2={max(1, n_random_configs // 2)} (+1 nearest-R1 transfer)")
        print(f"  Planned tasks    : {planned_tasks_list}")
        print(f"  Worker tasks     : {tasks_list if not (prepare_only or finalize_only) else []}")
        print(f"  Extra features   : {extra_by_task}")
        print(
            f"  Cluster params   : min_proteins={min_proteins}, terms=[{min_cluster_size}, {max_cluster_size}], "
            + (f"rep_perc={100.0 * rep_perc:g}% (R2={100.0 * min(1.0, rep_perc * 2):g}%)" if significant_k is None else f"significant_k={significant_k} (R2={significant_k * 2})")
        )

        pddb2_dir = data_dir / "pddb2"
        obo_path = data_dir / "go-basic.obo"

        if not finalize_only:
            _ensure_base_pddb2_data(
                data_dir=data_dir,
                plm_tag=plm_tag,
                required_extra_features=extra_feats_list,
                skip_download=skip_download,
            )

        split_dir = ensure_protein_split(
            splits_root=splits_root,
            data_dir=data_dir,
            test_perc=test_perc,
            n_splits=n_splits_param,
            explicit_split_dir=explicit_split_dir,
        )

        if not finalize_only:
            _ensure_physic_features_if_needed(
                data_dir=data_dir,
                split_parquet=split_dir / "protein_splits.parquet",
                required_extra_features=extra_feats_list,
                skip_download=skip_download,
            )

        clustering_dir = ensure_go_clustering(
            clusterings_root=clusterings_root,
            data_dir=data_dir,
            split_parquet=split_dir / "protein_splits.parquet",
            min_proteins=min_proteins,
            min_cluster_size=min_cluster_size,
            max_cluster_size=max_cluster_size,
            explicit_clustering_dir=explicit_clustering_dir,
        )

        poolings_by_task = load_best_poolings(
            resolve_ref_config_path(data_dir, "best_poolings.json")
        )
        clusters_json = json.loads((clustering_dir / "clusters.json").read_text(encoding="utf-8"))

        required_semi_ready_cols = list(dict.fromkeys([*ALL_POOLINGS, *extra_feats_list]))
        features_dir = prepare_feature_parquets(
            split_dir=split_dir,
            pddb2_dir=pddb2_dir,
            plm_tag=plm_tag,
            poolings=required_semi_ready_cols,
            overwrite=False,
        )
        feat_manifest = json.loads((features_dir / "manifest.json").read_text(encoding="utf-8"))
        n_splits = int(feat_manifest["n_splits"])
        opt_active_splits = _resolve_active_splits(n_splits, opt_splits_mode, explicit_opt_splits)
        full_active_splits = list(range(n_splits))

        # Determine which clusters need target Parquets across Rounds 1..n_rounds
        include_deeploc_planned = "DEEPLOC" in planned_tasks_list
        dl_targets_dir = prepared_targets_root / split_dir.name / "deeploc"

        selections_by_task = compute_round_cluster_selections(
            clusters_json=clusters_json,
            planned_tasks=planned_tasks_list,
            rep_perc=rep_perc,
            significant_k=significant_k,
            deeploc_n_terms=15,
        )

        cluster_ids_to_prepare: dict[str, list[str]] = {"mf": [], "bp": [], "cc": []}
        for t_upper in planned_tasks_list:
            if t_upper not in ("MF", "BP", "CC"):
                continue
            sel = selections_by_task[t_upper]
            if n_rounds == 1:
                needed = list(sel["round1_cluster_ids"])
            elif n_rounds == 2:
                needed = list(dict.fromkeys([*sel["round1_cluster_ids"], *sel["round2_cluster_ids"]]))
            else:
                needed = list(sel["round3_cluster_ids"])
            cluster_ids_to_prepare[t_upper.lower()] = needed

        go_targets_base = prepare_target_parquets(
            split_dir=split_dir,
            features_dir=features_dir,
            clustering_dir=clustering_dir,
            data_dir=data_dir,
            prepared_targets_root=prepared_targets_root,
            cluster_ids_by_ont=cluster_ids_to_prepare,
            include_deeploc=include_deeploc_planned,
            overwrite=False,
        )

        if include_deeploc_planned and (dl_targets_dir / "meta.json").is_file():
            dl_meta = json.loads((dl_targets_dir / "meta.json").read_text(encoding="utf-8"))
            selections_by_task["DEEPLOC"]["deeploc_n_terms"] = int(dl_meta["n_terms"])

        cluster_valid_info = estimate_cluster_valid_proteins_by_split(
            clusters_json=clusters_json,
            feat_manifest=feat_manifest,
        )
        if include_deeploc_planned:
            cluster_valid_info["deeploc_all"]["n_terms"] = int(
                selections_by_task["DEEPLOC"]["deeploc_n_terms"]
            )

        plot_phase2_round_clusters_map(
            clusters_json=clusters_json,
            selections_by_task=selections_by_task,
            n_rounds=n_rounds,
            out_path=figs_dir / "phase2_round_clusters_selection.png",
        )

        planned_for_tracker = build_phase2_tracker_plan(
            planned_tasks=planned_tasks_list,
            selections_by_task=selections_by_task,
            cluster_valid_info=cluster_valid_info,
            n_rounds=n_rounds,
            n_random_configs=n_random_configs,
            opt_active_splits=opt_active_splits,
            full_active_splits=full_active_splits,
            go_targets_base=go_targets_base,
            dl_targets_dir=dl_targets_dir,
        )

        # Pre-freeze Round 1 plans during prepare/startup so every worker shares exact configs
        for t_upper in planned_tasks_list:
            ensure_round1_task_plan(
                exp_dir=exp_dir,
                task_upper=t_upper,
                selection_info=selections_by_task[t_upper],
                n_random_configs=n_random_configs,
                opt_active_splits=opt_active_splits,
                seed=seed,
            )

        exp_cfg_path = exp_dir / "experiment_config.json"
        if not exp_cfg_path.is_file():
            final_sig = build_phase2_experiment_signature(
                n_rounds=n_rounds,
                n_random_configs=n_random_configs,
                plm_tag=plm_tag,
                plm_model=plm_model,
                test_perc=test_perc,
                n_splits_param=n_splits,
                opt_active_splits=opt_active_splits,
                min_proteins=min_proteins,
                min_cluster_size=min_cluster_size,
                max_cluster_size=max_cluster_size,
                explicit_split_dir=explicit_split_dir,
                explicit_clustering_dir=explicit_clustering_dir,
                rep_perc=rep_perc,
                significant_k=significant_k,
                min_eval_positives=min_eval_positives,
                nan_to_info_ratio=nan_to_info_ratio,
                seed=seed,
                extra_by_task=extra_by_task,
            )
            exp_cfg_payload = {
                "schema_version": 2,
                "phase": 2,
                "n_rounds": n_rounds,
                "n_random_configs": n_random_configs,
                "experiment_name": experiment_name,
                "experiment_type": experiment_type,
                "created_at": started_dt.isoformat(timespec="seconds"),
                "planned_tasks": planned_tasks_list,
                "split_dir": str(split_dir),
                "split_name": split_dir.name,
                "clustering_dir": str(clustering_dir),
                "clustering_name": clustering_dir.name,
                "opt_splits_mode": opt_splits_mode,
                "opt_active_splits": opt_active_splits,
                "full_active_splits": full_active_splits,
                "active_splits": full_active_splits if n_rounds == 3 else opt_active_splits,
                "signature": final_sig,
                "round_selections_by_task": selections_by_task,
                "planned_clusters_by_task": planned_for_tracker,
            }
            atomic_write_json(exp_cfg_path, exp_cfg_payload)

        overall_tracker = OverallProgressTracker(
            experiment_name=experiment_name,
            planned_tasks=planned_for_tracker,
            active_splits=full_active_splits if n_rounds == 3 else opt_active_splits,
            json_path=exp_dir / "overall_progress.json",
            plot_path=figs_dir / "overall_progress.png",
        )
        overall_tracker.sync_from_disk(
            runs_dir=runs_dir,
            val_metrics_dir=val_metrics_dir,
            planned_tasks=planned_for_tracker,
            current_task=None if (prepare_only or finalize_only) else (tasks_list[0] if tasks_list else None),
            last_event="Prepared Phase 2 workspace" if prepare_only else "Synchronized Phase 2 progress from disk",
        )

        if prepare_only:
            snap_p = json.loads((exp_dir / "overall_progress.json").read_text(encoding="utf-8"))
            n_tot_items = sum(len(v) for v in planned_for_tracker.values())
            n_tot_models = snap_p["overall"]["n_models_planned"]
            print(
                f"\n[prepare-only] Phase 2 workspace ready at {exp_dir} "
                f"({n_tot_items} trials/clusters, {n_tot_models} split models across {n_rounds} round(s) & {planned_tasks_list})."
            )
            return exp_dir, exp_cfg_path

        # Execute Rounds 1..n_rounds independently per assigned worker task
        if not finalize_only:
            go_onts_worker = [t.lower() for t in tasks_list if t in ("MF", "BP", "CC")]
            parents_dict_full = children_dict_full = go_sortings = None
            if go_onts_worker:
                print("Loading GO hierarchy dictionaries for OOF validation evaluation ...")
                parents_dict_full, children_dict_full, go_sortings = create_ontology_dictionaries_full(
                    str(obo_path)
                )

            for base_ont in tasks_list:
                is_deeploc = base_ont == "DEEPLOC"
                base_poolings = list(poolings_by_task[base_ont])
                task_extra = extra_by_task.get(base_ont, extra_feats_list)
                task_poolings = [
                    *base_poolings,
                    *[f for f in task_extra if f not in base_poolings],
                ]
                sel_task = selections_by_task[base_ont]

                overall_tracker.sync_from_disk(
                    runs_dir=runs_dir,
                    val_metrics_dir=val_metrics_dir,
                    planned_tasks=planned_for_tracker,
                    current_task=base_ont,
                    last_event=f"Starting {base_ont} (Phase 2)",
                )

                # ---------------- ROUND 1 & ROUND 2 (Validation-Only Optimization) ----------------
                r1_plan = ensure_round1_task_plan(
                    exp_dir=exp_dir,
                    task_upper=base_ont,
                    selection_info=sel_task,
                    n_random_configs=n_random_configs,
                    opt_active_splits=opt_active_splits,
                    seed=seed,
                )

                for rnd_idx in range(1, min(2, n_rounds) + 1):
                    if rnd_idx == 1:
                        rnd_plan = r1_plan
                    else:
                        rnd_plan = ensure_round2_task_plan(
                            exp_dir=exp_dir,
                            task_upper=base_ont,
                            selection_info=sel_task,
                            r1_plan=r1_plan,
                            n_random_configs=n_random_configs,
                            opt_active_splits=opt_active_splits,
                            seed=seed,
                        )

                    print(
                        f"\n==================== [{base_ont}] ROUND {rnd_idx}/{n_rounds} "
                        f"({len(rnd_plan['trials'])} trials across {len(rnd_plan['selected_clusters'])} cluster(s)) ===================="
                    )

                    for tr_spec in rnd_plan["trials"]:
                        trial_id = str(tr_spec["trial_id"])
                        cid = str(tr_spec["cluster_id"])
                        summary_path = exp_dir / str(tr_spec["summary_rel_path"])
                        if summary_path.is_file():
                            print(f"  [resume-skip] Trial {trial_id} already completed on disk; skipping.")
                            continue

                        t_dir = dl_targets_dir if is_deeploc else (go_targets_base / cid)
                        meta = json.loads((t_dir / "meta.json").read_text(encoding="utf-8"))
                        base_soft_cfg = meta.get("soft_labeling")
                        cluster_meta = (
                            {"ia_mean": None, "freq_mean": None}
                            if is_deeploc
                            else meta.get("cluster_stats", {})
                        )
                        sampled_cfg = dict(tr_spec["sampled_config"])
                        gbdt_params, trial_soft_cfg = extract_gbdt_and_soft_cfg(
                            sampled_cfg=sampled_cfg,
                            base_soft_cfg=base_soft_cfg,
                            is_deeploc=is_deeploc,
                        )

                        print(
                            f"\n  --- [Round {rnd_idx} | {base_ont} | {cid} | {trial_id} ({tr_spec['config_source']})] ---"
                        )
                        oof_metrics, cv_folds_records, _, _ = _execute_trial_splits(
                            exp_dir=exp_dir,
                            runs_dir=runs_dir,
                            progress_dir=progress_dir,
                            figs_dir=figs_dir,
                            val_metrics_dir=val_metrics_dir,
                            features_dir=features_dir,
                            target_dir=t_dir,
                            obo_path=obo_path,
                            base_ont=base_ont,
                            cluster_id=cid,
                            is_deeploc=is_deeploc,
                            task_poolings=task_poolings,
                            gbdt_params=gbdt_params,
                            trial_soft_cfg=trial_soft_cfg,
                            active_splits=list(tr_spec["active_splits"]),
                            runs_rel_dir=str(tr_spec["runs_rel_dir"]),
                            trial_tag=trial_id,
                            predict_test=False,
                            save_models=False,
                            task_model_dir=None,
                            test_ids=None,
                            preds_dir=None,
                            nan_to_info_ratio=nan_to_info_ratio,
                            min_eval_positives=min_eval_positives,
                            plot_interval_sec=plot_interval_sec,
                            seed=seed,
                            parents_dict_full=parents_dict_full,
                            children_dict_full=children_dict_full,
                            go_sortings=go_sortings,
                            overall_tracker=overall_tracker,
                            planned_for_tracker=planned_for_tracker,
                            planned_tasks_list=planned_tasks_list,
                        )

                        cv_mean, cv_std = _aggregate_fold_metrics(cv_folds_records)
                        oof_ov = oof_metrics.get("Overall Score")
                        oof_str = f"{100.0 * oof_ov:.2f}%" if oof_ov is not None else "N/A"
                        print(f"    => [{trial_id}] Validation OOF Overall = {oof_str}")

                        trial_summary = {
                            "trial_id": trial_id,
                            "round": rnd_idx,
                            "task": base_ont,
                            "cluster_id": cid,
                            "n_terms": int(meta["n_terms"]),
                            "cluster_metadata": cluster_meta,
                            "config_id": tr_spec["config_id"],
                            "config_source": tr_spec["config_source"],
                            "source_cluster_id": tr_spec.get("source_cluster_id"),
                            "sampled_config": sampled_cfg,
                            "gbdt_params": gbdt_params,
                            "soft_labeling": trial_soft_cfg,
                            "active_splits": list(tr_spec["active_splits"]),
                            "completed_at": datetime.now().isoformat(timespec="seconds"),
                            "oof_validation": oof_metrics,
                            "cv_folds_mean": cv_mean,
                            "cv_folds_std": cv_std,
                            "cv_folds": cv_folds_records,
                        }
                        atomic_write_json(summary_path, trial_summary)
                        rebuild_optimization_trials_tables(exp_dir, planned_tasks_list)
                        prog_snap = overall_tracker.sync_from_disk(
                            runs_dir=runs_dir,
                            val_metrics_dir=val_metrics_dir,
                            planned_tasks=planned_for_tracker,
                            current_task=base_ont,
                            last_event=f"R{rnd_idx} {base_ont} / {trial_id} (OOF={oof_str})",
                        )
                        ov_p = prog_snap["overall"]
                        ct_p = prog_snap["current_task"]
                        ct_eta_str = ct_p["eta_remaining_human"] if ct_p else "0s"
                        print(
                            f"    [Overall Progress: {ov_p['progress_pct']:.1f}% | "
                            f"Models {ov_p['n_models_done']}/{ov_p['n_models_planned']} | "
                            f"Task ETA: {ct_eta_str} | Total ETA: {ov_p['eta_remaining_human']}]"
                        )

                # ---------------- ROUND 3 (Full All-Splits Training & Raw Test Metrics) ----------------
                if n_rounds == 3:
                    r2_plan = ensure_round2_task_plan(
                        exp_dir=exp_dir,
                        task_upper=base_ont,
                        selection_info=sel_task,
                        r1_plan=r1_plan,
                        n_random_configs=n_random_configs,
                        opt_active_splits=opt_active_splits,
                        seed=seed,
                    )
                    r3_plan = ensure_round3_task_plan(
                        exp_dir=exp_dir,
                        task_upper=base_ont,
                        selection_info=sel_task,
                        r1_plan=r1_plan,
                        r2_plan=r2_plan,
                        full_active_splits=full_active_splits,
                    )

                    print(
                        f"\n==================== [{base_ont}] ROUND 3/3 — FULL {len(full_active_splits)}-SPLIT TRAINING "
                        f"({len(r3_plan['assignments'])} cluster(s)) ===================="
                    )
                    test_ids, X_test_meta = load_semi_ready_features(
                        features_dir / "test.parquet", task_poolings
                    )
                    feat_dim = int(X_test_meta.shape[1])
                    del X_test_meta

                    r3_assignments = sort_round3_assignments_by_ia_freq(
                        r3_plan["assignments"],
                        go_targets_base,
                        is_deeploc=is_deeploc,
                    )
                    n_c_task = len(r3_assignments)
                    if not is_deeploc and n_c_task > 1:
                        print(
                            f"  [Round 3 ordering] Sorted {n_c_task} {base_ont} clusters descending by (ia_mean * freq_mean); "
                            f"top 5: {[a['cluster_id'] for a in r3_assignments[:5]]}"
                        )
                    for assign in r3_assignments:
                        cid = str(assign["cluster_id"])
                        group_key = (
                            "DEEPLOC"
                            if is_deeploc
                            else (base_ont if n_c_task == 1 else f"{base_ont}:{cid}")
                        )
                        if is_cluster_completed_on_disk(
                            cluster_id=cid,
                            active_splits=full_active_splits,
                            val_metrics_dir=val_metrics_dir,
                            preds_dir=preds_dir,
                            models_dir=models_dir,
                            save_models=save_models,
                        ):
                            print(
                                f"  [resume-skip] Round 3 full cluster {group_key} ({cid}) already completed on disk; skipping."
                            )
                            continue

                        t_dir = dl_targets_dir if is_deeploc else (go_targets_base / cid)
                        meta = json.loads((t_dir / "meta.json").read_text(encoding="utf-8"))
                        target_labels = [str(t) for t in meta["terms"]]
                        weights = np.array(meta["weights"], dtype=np.float64)
                        base_soft_cfg = meta.get("soft_labeling")

                        if not is_deeploc:
                            _, y_test_cwa, y_test_owa, _ = load_semi_ready_go_targets(
                                t_dir / "test_targets.parquet", expected_ids=test_ids
                            )
                            cluster_meta = meta.get("cluster_stats", {})
                            label_strategy = (
                                f"Soft Labeling + Conditional Negatives + RNS (all-NaN={nan_to_info_ratio}*info)"
                            )
                        else:
                            _, y_test_cwa, y_test_owa, _ = load_semi_ready_deeploc_targets(
                                t_dir / "test_targets.parquet", expected_ids=test_ids
                            )
                            cluster_meta = {"ia_mean": None, "freq_mean": None}
                            label_strategy = (
                                f"Binary Multilabel ({len(target_labels)} Subcellular Categories; unlisted=NaN erased in train)"
                            )

                        sampled_cfg = dict(assign["sampled_config"])
                        gbdt_params, trial_soft_cfg = extract_gbdt_and_soft_cfg(
                            sampled_cfg=sampled_cfg,
                            base_soft_cfg=base_soft_cfg,
                            is_deeploc=is_deeploc,
                        )

                        targets_txt_path = preds_dir / f"{cid}_targets.txt"
                        tmp_targets_txt = unique_tmp_path(targets_txt_path, suffix_ext=".txt")
                        tmp_targets_txt.write_text("\n".join(target_labels) + "\n", encoding="utf-8")
                        os.replace(tmp_targets_txt, targets_txt_path)

                        print(
                            f"\n  --- [Round 3 Full | {group_key} | src={assign['config_source']} ({assign['source_cluster_id']})] ---"
                        )
                        oof_metrics, cv_folds_records, test_preds_by_split, val_ids_by_split = _execute_trial_splits(
                            exp_dir=exp_dir,
                            runs_dir=runs_dir,
                            progress_dir=progress_dir,
                            figs_dir=figs_dir,
                            val_metrics_dir=val_metrics_dir,
                            features_dir=features_dir,
                            target_dir=t_dir,
                            obo_path=obo_path,
                            base_ont=base_ont,
                            cluster_id=cid,
                            is_deeploc=is_deeploc,
                            task_poolings=task_poolings,
                            gbdt_params=gbdt_params,
                            trial_soft_cfg=trial_soft_cfg,
                            active_splits=full_active_splits,
                            runs_rel_dir=str(assign["runs_rel_dir"]),
                            trial_tag=cid,
                            predict_test=True,
                            save_models=save_models,
                            task_model_dir=models_dir / cid,
                            test_ids=test_ids,
                            preds_dir=preds_dir,
                            nan_to_info_ratio=nan_to_info_ratio,
                            min_eval_positives=min_eval_positives,
                            plot_interval_sec=plot_interval_sec,
                            seed=seed,
                            parents_dict_full=parents_dict_full,
                            children_dict_full=children_dict_full,
                            go_sortings=go_sortings,
                            overall_tracker=overall_tracker,
                            planned_for_tracker=planned_for_tracker,
                            planned_tasks_list=planned_tasks_list,
                        )

                        ordered_split_cols = [f"split_{k}" for k in full_active_splits]
                        ensemble_test_pred = np.mean(
                            np.stack([test_preds_by_split[s] for s in ordered_split_cols], axis=0),
                            axis=0,
                        ).astype(np.float32)

                        # Phase 2 requirement (line 271): evaluate test metrics using RAW scores first (`normalize_go=False`)
                        test_ensemble_raw_metrics = evaluate_predictions_filtered(
                            y_pred=ensemble_test_pred,
                            labels=target_labels,
                            y_eval_cafa=y_test_cwa,
                            y_eval_owa=y_test_owa,
                            weights=weights,
                            is_deeploc=is_deeploc,
                            min_positives=min_eval_positives,
                            normalize_go=False,
                        )
                        try:
                            from proteo_prism.per_term_evaluation import compute_cluster_class_test_scores

                            class_test_scores_raw = compute_cluster_class_test_scores(
                                y_test_pred=ensemble_test_pred,
                                labels=target_labels,
                                y_test_cwa=y_test_cwa,
                                y_test_owa=y_test_owa,
                                cluster_test_metrics=test_ensemble_raw_metrics,
                                task_name=base_ont,
                                cluster_id=cid,
                                is_deeploc=is_deeploc,
                                min_positives=min_eval_positives,
                                val_preds_parquet=preds_dir / f"{cid}_val_preds.parquet",
                                target_dir=t_dir,
                                cluster_oof_metrics=oof_metrics,
                                weights=weights,
                            )
                        except Exception as exc_cls:
                            print(f"  [warn] Per-class test scoring skipped for {cid}: {exc_cls}")
                            class_test_scores_raw = []

                        cv_mean, cv_std = _aggregate_fold_metrics(cv_folds_records)
                        oof_ov = oof_metrics.get("Overall Score")
                        test_ov = test_ensemble_raw_metrics.get("Overall Score")
                        oof_str = f"{100.0 * oof_ov:.2f}%" if oof_ov is not None else "N/A"
                        test_str = f"{100.0 * test_ov:.2f}%" if test_ov is not None else "N/A"
                        print(
                            f"  [{group_key} Round 3 Summary] "
                            f"5-Fold Val OOF Overall={oof_str} | "
                            f"Raw Test Ensemble Overall={test_str} "
                            f"(eval {test_ensemble_raw_metrics['n_evaluated_columns']}/{test_ensemble_raw_metrics['n_total_columns']} cols)"
                        )

                        cluster_config_used = {
                            "base_ontology": base_ont,
                            "cluster_id": cid,
                            "poolings": task_poolings,
                            "feature_dim": feat_dim,
                            "n_targets": len(target_labels),
                            "label_strategy": label_strategy,
                            "config_id": assign["config_id"],
                            "config_source": assign["config_source"],
                            "source_cluster_id": assign["source_cluster_id"],
                            "sampled_config": sampled_cfg,
                            "gbdt_params": gbdt_params,
                            "soft_labeling": trial_soft_cfg,
                            "nan_to_info_ratio": 0.0 if is_deeploc else nan_to_info_ratio,
                        }
                        cluster_task_stats = {
                            "base_ontology": base_ont,
                            "cluster_id": cid,
                            "n_targets": len(target_labels),
                            "active_splits": full_active_splits,
                            "n_oof_val_samples": int(sum(len(val_ids_by_split[s]) for s in ordered_split_cols)),
                            "n_test_samples": len(test_ids),
                            "cluster_metadata": cluster_meta,
                            "validation_oof": oof_metrics,
                            "oof_validation_combined": oof_metrics,
                            "test_ensemble": test_ensemble_raw_metrics,
                            "test_ensemble_raw": test_ensemble_raw_metrics,
                            "class_test_scores_raw": class_test_scores_raw,
                            "test_score_mode": "raw",
                            "cv_folds_mean": cv_mean,
                            "cv_folds_std": cv_std,
                            "cv_folds": cv_folds_records,
                        }
                        cluster_folds_log = {
                            f"split_{f['fold']}": f for f in cv_folds_records
                        }
                        cluster_summary_payload = {
                            "group_key": group_key,
                            "base_ontology": base_ont,
                            "cluster_id": cid,
                            "completed_at": datetime.now().isoformat(timespec="seconds"),
                            "config_used": cluster_config_used,
                            "task_stats": cluster_task_stats,
                            "incremental_val_entry": {
                                "cluster_id": cid,
                                "folds": cluster_folds_log,
                                "oof_validation_main": oof_metrics,
                            },
                        }
                        atomic_write_json(
                            val_metrics_dir / f"{cid}_cluster_summary.json",
                            cluster_summary_payload,
                        )

                        # Also mirror Round 3 cluster run into `optimization/trials/<TASK>/` so the trial table includes Round 3
                        r3_trial_mirror = {
                            "trial_id": assign["trial_id"],
                            "round": 3,
                            "task": base_ont,
                            "cluster_id": cid,
                            "n_terms": len(target_labels),
                            "cluster_metadata": cluster_meta,
                            "config_id": assign["config_id"],
                            "config_source": assign["config_source"],
                            "source_cluster_id": assign["source_cluster_id"],
                            "sampled_config": sampled_cfg,
                            "gbdt_params": gbdt_params,
                            "soft_labeling": trial_soft_cfg,
                            "active_splits": full_active_splits,
                            "completed_at": cluster_summary_payload["completed_at"],
                            "oof_validation": oof_metrics,
                            "test_ensemble_raw": test_ensemble_raw_metrics,
                            "cv_folds_mean": cv_mean,
                            "cv_folds_std": cv_std,
                            "cv_folds": cv_folds_records,
                        }
                        atomic_write_json(
                            opt_dir / "trials" / base_ont / f"{assign['trial_id']}_summary.json",
                            r3_trial_mirror,
                        )
                        rebuild_optimization_trials_tables(exp_dir, planned_tasks_list)

                        prog_snap = overall_tracker.sync_from_disk(
                            runs_dir=runs_dir,
                            val_metrics_dir=val_metrics_dir,
                            planned_tasks=planned_for_tracker,
                            current_task=base_ont,
                            last_event=f"R3 {base_ont} / {cid} (Val={oof_str}, RawTest={test_str})",
                        )
                        ov_p = prog_snap["overall"]
                        ct_p = prog_snap["current_task"]
                        ct_eta_str = ct_p["eta_remaining_human"] if ct_p else "0s"
                        print(
                            f"    [Overall Progress: {ov_p['progress_pct']:.1f}% | "
                            f"Models {ov_p['n_models_done']}/{ov_p['n_models_planned']} | "
                            f"Task ETA: {ct_eta_str} | Total ETA: {ov_p['eta_remaining_human']}]"
                        )

        # ---------------- AGGREGATION & FINALIZATION ----------------
        tsv_p, csv_p, pq_p, n_trial_rows = rebuild_optimization_trials_tables(
            exp_dir, planned_tasks_list
        )
        missing_by_task = check_phase2_all_planned_items_done(
            exp_dir=exp_dir,
            planned_items_by_task=planned_for_tracker,
            save_models_r3=save_models,
        )

        # Build per-task optimization summary across rounds
        opt_summary_by_task: dict[str, dict[str, Any]] = {}
        total_gpu_fit_sec = 0.0
        for t_upper in planned_tasks_list:
            t_trials = load_completed_task_trials(exp_dir, t_upper)
            for tr in t_trials:
                for fd in tr.get("cv_folds", []):
                    total_gpu_fit_sec += float(fd.get("fit_time_sec", 0.0) or 0.0)

            def _rnd_stats(r_num: int) -> dict[str, Any]:
                sub = [x for x in t_trials if int(x.get("round", 0)) == r_num]
                ovs = [
                    float(x["oof_validation"]["Overall Score"])
                    for x in sub
                    if (x.get("oof_validation") or {}).get("Overall Score") is not None
                ]
                return {
                    "n_trials": len(sub),
                    "n_clusters": len({x["cluster_id"] for x in sub}),
                    "mean_oof_overall": round(float(np.mean(ovs)), 6) if ovs else None,
                    "max_oof_overall": round(float(np.max(ovs)), 6) if ovs else None,
                }

            r2_sp_file = opt_dir / f"round2_space_{t_upper}.json"
            r2_ranges = None
            r1_ranking = None
            if r2_sp_file.is_file():
                r2_sp_data = json.loads(r2_sp_file.read_text(encoding="utf-8"))
                r2_ranges = r2_sp_data.get("refined_space", {}).get("ranges")
                r1_ranking = r2_sp_data.get("config_ranking")

            opt_summary_by_task[t_upper] = {
                "round_1": _rnd_stats(1),
                "round_2": _rnd_stats(2),
                "round_3": _rnd_stats(3),
                "round1_config_ranking": r1_ranking,
                "round2_refined_ranges": r2_ranges,
            }

        tasks_stats: dict[str, Any] = {}
        configs_used: dict[str, Any] = {}
        full_ontology_test_raw: dict[str, Any] = {}

        if n_rounds == 3:
            r3_only_plan = {
                t_u: [it for it in planned_for_tracker[t_u] if int(it.get("round", 0)) == 3]
                for t_u in planned_tasks_list
            }
            tasks_stats, configs_used, _ = collect_experiment_cluster_summaries(
                val_metrics_dir=val_metrics_dir,
                planned_clusters_by_task=r3_only_plan,
                active_splits=full_active_splits,
            )
            if not missing_by_task:
                test_ids_all, _ = load_semi_ready_features(features_dir / "test.parquet", ["parti"])
                for t_upper in planned_tasks_list:
                    cids_t = selections_by_task[t_upper]["round3_cluster_ids"]
                    full_m = evaluate_full_ontology_raw_test_metrics(
                        exp_dir=exp_dir,
                        task_upper=t_upper,
                        cluster_ids=cids_t,
                        go_targets_base=go_targets_base,
                        dl_targets_dir=dl_targets_dir,
                        test_ids=test_ids_all,
                        min_eval_positives=min_eval_positives,
                    )
                    if full_m is not None:
                        full_ontology_test_raw[t_upper] = full_m

        finished_dt = datetime.now()
        wall_elapsed_sec = round(max(time.time() - t_start, (finished_dt - started_dt).total_seconds()), 2)
        split_summary_path = split_dir / "split_summary.json"
        split_summary = (
            json.loads(split_summary_path.read_text(encoding="utf-8"))
            if split_summary_path.is_file()
            else {}
        )

        stats_payload: dict[str, Any] = {
            "phase": 2,
            "n_rounds": n_rounds,
            "n_random_configs": n_random_configs,
            "full_training_executed": (n_rounds == 3),
            "experiment_name": experiment_name,
            "experiment_type": experiment_type,
            "started_at": started_dt.isoformat(timespec="seconds"),
            "finished_at": finished_dt.isoformat(timespec="seconds"),
            "total_runtime_sec": wall_elapsed_sec,
            "cumulative_gpu_fit_sec": round(total_gpu_fit_sec, 2),
            "plm_model": plm_model,
            "extra_features": extra_feats_list,
            "extra_features_by_task": extra_by_task,
            "tasks_trained": planned_tasks_list,
            "clustering_name": clustering_dir.name,
            "clustering_params": {
                "min_proteins": min_proteins,
                "min_cluster_size": min_cluster_size,
                "max_cluster_size": max_cluster_size,
            },
            "rep_perc": None if significant_k is not None else rep_perc,
            "significant_k": significant_k,
            "split_name": split_dir.name,
            "split_params": {
                "test_perc": test_perc,
                "n_splits": n_splits,
            },
            "opt_splits_mode": opt_splits_mode,
            "opt_active_splits": opt_active_splits,
            "active_splits": full_active_splits if n_rounds == 3 else opt_active_splits,
            "min_eval_positives": min_eval_positives,
            "nan_to_info_ratio": nan_to_info_ratio,
            "n_trial_rows": n_trial_rows,
            "trials_table_files": {
                "tsv": str(tsv_p.name),
                "csv": str(csv_p.name),
                "parquet": str(pq_p.name),
            },
            "n_samples": {
                "total_split_proteins": int(feat_manifest["total_valid_proteins"]),
                "train_proteins": int(feat_manifest["train_rows"]),
                "test_proteins": int(feat_manifest["test_rows"]),
                "n_splits": n_splits,
                "time_cutoff_date": split_summary.get("parameters", {}).get("time_cutoff_date"),
                "deeploc_total_proteins": int(
                    feat_manifest["deeploc_train_rows"] + feat_manifest["deeploc_test_rows"]
                ),
                "deeploc_train_proteins": int(feat_manifest["deeploc_train_rows"]),
                "deeploc_test_proteins": int(feat_manifest["deeploc_test_rows"]),
            },
            "optimization_summary": opt_summary_by_task,
            "configs_used": configs_used,
            "onnx_export": {
                "enabled": bool(export_onnx and n_rounds == 3),
                "output_dir": None,
                "n_clusters_converted": 0,
                "total_onnx_files": 0,
                "joblib_removed": False,
            },
            "statistics": {
                "primary_validation_metric": "macro_average_oof_val",
                "test_score_mode": "raw" if n_rounds == 3 else None,
                "macro_average_oof_val": _compute_macro_across_tasks(
                    tasks_stats, "oof_validation_combined"
                )
                if n_rounds == 3
                else {},
                "macro_average_test": _compute_macro_across_tasks(tasks_stats, "test_ensemble")
                if n_rounds == 3
                else {},
                "macro_average_test_raw": _compute_macro_across_tasks(
                    tasks_stats, "test_ensemble_raw"
                )
                if n_rounds == 3
                else {},
                "full_ontology_test_raw": full_ontology_test_raw,
                "tasks": tasks_stats,
            },
        }

        if missing_by_task:
            if finalize_only:
                rem_counts = {k: len(v) for k, v in missing_by_task.items()}
                raise RuntimeError(
                    f"Cannot `--finalize-only` {exp_dir}: incomplete items remaining by task: {rem_counts}."
                )
            partial_path = exp_dir / "stats_partial.json"
            stats_payload["incomplete_items_by_task"] = {
                k: len(v) for k, v in missing_by_task.items()
            }
            atomic_write_json(partial_path, stats_payload)
            overall_tracker.sync_from_disk(
                runs_dir=runs_dir,
                val_metrics_dir=val_metrics_dir,
                planned_tasks=planned_for_tracker,
                current_task=None,
                last_event=f"Worker {tasks_list} finished; waiting on {list(missing_by_task.keys())}",
            )
            print(
                f"\n[partial-complete] Worker task(s) {tasks_list} finished! "
                f"Remaining items by task: {stats_payload['incomplete_items_by_task']}. "
                f"Wrote {partial_path.name}."
            )
            return exp_dir, partial_path

        overall_tracker.sync_from_disk(
            runs_dir=runs_dir,
            val_metrics_dir=val_metrics_dir,
            planned_tasks=planned_for_tracker,
            current_task=None,
            last_event="All scheduled Phase 2 rounds and models completed",
        )

        stats_json_path = exp_dir / "stats.json"
        atomic_write_json(stats_json_path, stats_payload)

        if export_onnx and n_rounds == 3:
            from proteo_prism.onnx_metamodel import convert_experiment_to_onnx

            print("\n=== Post-Training Canonical ONNX Export (Round 3 all clusters trained) ===")
            onnx_out_dir, onnx_manifest = convert_experiment_to_onnx(
                experiment_dir=exp_dir,
                output_dir=exp_dir / "onnx_models",
                data_dir=data_dir,
                obo_path=obo_path,
                verify=True,
                overwrite=False,
            )
            joblib_deleted = False
            if remove_joblib_after_onnx and models_dir.is_dir():
                for jb in models_dir.glob("*/fold_*.joblib"):
                    jb.unlink(missing_ok=True)
                joblib_deleted = True

            stats_payload["onnx_export"] = {
                "enabled": True,
                "output_dir": str(onnx_out_dir.relative_to(PROJECT_ROOT))
                if onnx_out_dir.is_relative_to(PROJECT_ROOT)
                else str(onnx_out_dir),
                "n_clusters_converted": int(onnx_manifest["n_clusters"]),
                "total_onnx_files": int(onnx_manifest["total_onnx_files"]),
                "total_onnx_size_bytes": int(onnx_manifest["total_onnx_size_bytes"]),
                "joblib_removed": joblib_deleted,
            }
            stats_payload["finished_at"] = datetime.now().isoformat(timespec="seconds")
            atomic_write_json(stats_json_path, stats_payload)
        if export_compact and n_rounds == 3:
            from pyboost_compact import export_experiment_to_pbz

            compact_summary = export_experiment_to_pbz(
                experiment_dir=exp_dir,
                output_dir=exp_dir / "compact_models",
                precision=compact_precision,
                workers=os.cpu_count() or 8,
                overwrite=False,
                verify=True,
                remove_joblib_after_export=remove_joblib_after_compact,
            )
            stats_payload["compact_export"] = {"enabled": True, **compact_summary}

        print(f"\nSaved mandatory stats.json -> {stats_json_path}")
        print(f"Saved optimization trials table ({n_trial_rows} rows) -> {tsv_p}")

        plot_phase2_optimization_progression(
            exp_dir=exp_dir,
            planned_tasks=planned_tasks_list,
            n_rounds=n_rounds,
            out_path=figs_dir / "phase2_optimization_progression.png",
        )
        if n_rounds == 3 and tasks_stats:
            plot_experiment_metrics_summary(
                stats_payload, figs_dir / "phase1_metrics_summary.png"
            )
            generate_performance_ia_freq_plots(
                stats_dict=stats_payload,
                experiment_dir=exp_dir,
                clusterings_root=clusterings_root,
            )

        report_path = generate_phase2_markdown_report(
            stats_payload=stats_payload,
            exp_dir=exp_dir,
            reports_dir=rep_root,
        )
        print(f"Saved automated Phase 2 Markdown report -> {report_path}")
        return exp_dir, stats_json_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 2: Multi-round classifier hyperparameter optimization & full training pipeline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--n-rounds", type=int, choices=[1, 2, 3], default=3, help="Number of optimization/training rounds to execute (full all-splits training only runs when --n-rounds 3)")
    parser.add_argument("--n-random-configs", type=int, default=32, help="Number of random hyperparameter configurations in Round 1 (Round 2 uses n_random_configs // 2)")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--splits-root", type=Path, default=PROJECT_ROOT / "outputs" / "splits")
    parser.add_argument("--clusterings-root", type=Path, default=PROJECT_ROOT / "outputs" / "go_clusterings")
    parser.add_argument("--prepared-targets-root", type=Path, default=PROJECT_ROOT / "outputs" / "prepared_targets")
    parser.add_argument("--split-dir", type=Path, default=None)
    parser.add_argument("--clustering-dir", type=Path, default=None)
    parser.add_argument("--test-perc", type=float, default=0.08)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--min-proteins", type=int, default=40)
    parser.add_argument("--min-cluster-size", type=int, default=24)
    parser.add_argument("--max-cluster-size", type=int, default=48)
    parser.add_argument("--tasks", nargs="+", choices=["MF", "BP", "CC", "DEEPLOC"], default=["MF", "BP", "CC", "DEEPLOC"])
    parser.add_argument("--planned-tasks", nargs="+", choices=["MF", "BP", "CC", "DEEPLOC"], default=None)
    parser.add_argument("--rep-perc", type=float, default=0.08, help="Round 1 representative cluster fraction (Round 2 uses rep_perc * 2)")
    parser.add_argument("--significant-k", type=int, default=None, help="Optional explicit Round 1 representative count override (Round 2 uses 2 * significant_k)")
    parser.add_argument("--opt-splits-mode", choices=["first_last", "all"], default="first_last", help="Splits trained per trial during optimization Rounds 1 & 2 (Round 3 always trains all splits)")
    parser.add_argument("--opt-active-splits", type=int, nargs="+", default=None)
    parser.add_argument("--plm-tag", type=str, default="esm2_150")
    parser.add_argument("--plm-model", type=str, default="facebook/esm2_t30_150M_UR50D")
    parser.add_argument("--extra-features", nargs="*", default=None)
    parser.add_argument("--no-extra-features", action="store_true", default=False)
    parser.add_argument("--experiment-type", type=str, default="phase2_two_round_opt")
    parser.add_argument("--experiment-dir", type=Path, default=None)
    parser.add_argument("--fresh", action="store_true", default=False, help="Force starting a brand-new experiment directory instead of auto-resuming a matching incomplete one")
    parser.add_argument("--prepare-only", action="store_true", default=False)
    parser.add_argument("--finalize-only", action="store_true", default=False)
    parser.add_argument("--skip-download", action="store_true", default=False)
    parser.add_argument("--nan-to-info-ratio", type=float, default=0.05)
    parser.add_argument("--min-eval-positives", type=int, default=5)
    parser.add_argument("--plot-interval-sec", type=float, default=300.0)
    parser.add_argument("--no-save-models", action="store_true", default=False)
    parser.add_argument("--export-onnx", action="store_true", default=False)
    parser.add_argument("--remove-joblib-after-onnx", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--export-compact", action="store_true", default=False)
    parser.add_argument("--compact-precision", type="str", default="float16")
    parser.add_argument("--remove-joblib-after-compact", action="store_true", default=False)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_phase2_experiment(
        data_dir=args.data_dir,
        splits_root=args.splits_root,
        clusterings_root=args.clusterings_root,
        prepared_targets_root=args.prepared_targets_root,
        n_rounds=args.n_rounds,
        n_random_configs=args.n_random_configs,
        test_perc=args.test_perc,
        n_splits_param=args.n_splits,
        min_proteins=args.min_proteins,
        min_cluster_size=args.min_cluster_size,
        max_cluster_size=args.max_cluster_size,
        explicit_split_dir=args.split_dir,
        explicit_clustering_dir=args.clustering_dir,
        tasks=args.tasks,
        planned_tasks=args.planned_tasks,
        rep_perc=args.rep_perc,
        significant_k=args.significant_k,
        opt_splits_mode=args.opt_splits_mode,
        explicit_opt_splits=args.opt_active_splits,
        plm_tag=args.plm_tag,
        plm_model=args.plm_model,
        extra_features=[] if args.no_extra_features else args.extra_features,
        experiment_type=args.experiment_type,
        experiment_dir=args.experiment_dir,
        resume=not args.fresh,
        prepare_only=args.prepare_only,
        finalize_only=args.finalize_only,
        skip_download=args.skip_download,
        min_eval_positives=args.min_eval_positives,
        nan_to_info_ratio=args.nan_to_info_ratio,
        plot_interval_sec=args.plot_interval_sec,
        save_models=not args.no_save_models,
        export_onnx=args.export_onnx,
        remove_joblib_after_onnx=args.remove_joblib_after_onnx,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
