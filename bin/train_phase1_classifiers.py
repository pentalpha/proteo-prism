"""
Pipeline de Treinamento — Fase 1 (com Especificações Adicionais):
- Clustering [24, 36] (default: clustering-40-24-32) + `<clustering_dir>/significant<k>.json`
- Semi-ready fold/test feature & target Parquets (selective pooling load, 1-to-1 aligned)
- Train: keep all non-all-NaN rows (including negative-only rows) + `n_not_all_nan * 0.05`
  all-NaN rows, then apply RNS with fixed seed
- Validation (leave-out split) & Test (time-split): keep 100% of all rows including all-NaN
- Live loss progress plot per cluster (`figures/progress_<cluster_id>.png`) updated every 5 min
- Incremental per-split JSON validation metrics + per-split column Parquets
  (`<cluster_id>_val_preds.parquet`, `<cluster_id>_test_preds.parquet`) updated after every split
- Mandatory `stats.json` + automated Markdown report in `outputs/reports/`.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time

import numpy as np
import polars as pl

BIN_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BIN_DIR.parent
if str(BIN_DIR) not in sys.path:
    sys.path.insert(0, str(BIN_DIR))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

from proteo_prism.gene_ontology import create_ontology_dictionaries_full
from proteo_prism.manipulate_y import add_random_false_values
from proteo_prism.optimization_utils import evaluate_predictions_filtered
from proteo_prism.phase1_data import load_best_gbdt_params, load_best_poolings
from proteo_prism.prepared_datasets import (
    ALL_POOLINGS,
    load_semi_ready_deeploc_targets,
    load_semi_ready_features,
    load_semi_ready_go_targets,
    prepare_feature_parquets,
    prepare_target_parquets,
)
from proteo_prism.reporting import (
    METRIC_COLUMNS,
    generate_experiment_report,
    plot_experiment_metrics_summary,
)
from proteo_prism.training import (
    LiveLossProgressCallback,
    downsample_all_nan_rows,
    train_fold_gbdt,
)
from select_significant_clusters import generate_significant_for_clustering_dir


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_parquet(path: Path, df: pl.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.write_parquet(tmp)
    os.replace(tmp, path)


def _aggregate_fold_metrics(fold_metrics_list: list[dict]) -> tuple[dict, dict]:
    keys = [*METRIC_COLUMNS, "OWA Score", "CWA Score"]
    means: dict[str, float | None] = {}
    stds: dict[str, float | None] = {}
    for k in keys:
        vals = [
            float(fm[k])
            for fm in fold_metrics_list
            if fm.get(k) is not None and not np.isnan(float(fm[k]))
        ]
        if vals:
            means[k] = round(float(np.mean(vals)), 6)
            stds[k] = round(float(np.std(vals)), 6)
        else:
            means[k] = None
            stds[k] = None
    return means, stds


def _compute_macro_across_tasks(tasks_stats: dict, section_key: str) -> dict:
    keys = [*METRIC_COLUMNS, "OWA Score", "CWA Score"]
    out: dict[str, float | None] = {}
    for k in keys:
        vals = [
            float(t_info[section_key][k])
            for t_info in tasks_stats.values()
            if t_info[section_key].get(k) is not None
            and not np.isnan(float(t_info[section_key][k]))
        ]
        out[k] = round(float(np.mean(vals)), 6) if vals else None
    return out


def _find_default_split_dir(splits_root: Path) -> Path:
    candidates = sorted(splits_root.glob("protein_split-test_perc=0.10-*"))
    if candidates:
        return candidates[-1]
    all_splits = sorted(splits_root.glob("protein_split-*"))
    if not all_splits:
        raise FileNotFoundError(f"No protein split directories found in {splits_root}")
    return all_splits[-1]


def _save_incremental_test_preds(
    path: Path,
    test_ids: list[str],
    test_preds_by_split: dict[str, np.ndarray],
    n_targets: int,
) -> None:
    arr_dtype = pl.Array(pl.Float32, n_targets)
    cols: dict[str, object] = {"id": test_ids}
    ordered_keys = sorted(test_preds_by_split.keys(), key=lambda s: int(s.split("_")[-1]))
    for sk in ordered_keys:
        cols[sk] = pl.Series(sk, test_preds_by_split[sk], dtype=arr_dtype)
    ens = np.mean(np.stack([test_preds_by_split[sk] for sk in ordered_keys], axis=0), axis=0).astype(
        np.float32
    )
    cols["ensemble_mean"] = pl.Series("ensemble_mean", ens, dtype=arr_dtype)
    _atomic_write_parquet(path, pl.DataFrame(cols))


def _save_incremental_val_preds(
    path: Path,
    val_ids_by_split: dict[str, list[str]],
    val_preds_by_split: dict[str, np.ndarray],
    n_targets: int,
) -> None:
    """
    Save leave-out validation predictions with one dedicated column per split
    (`split_0`, `split_1`, ...) plus unified `oof_pred` across all completed splits.
    """
    arr_dtype = pl.Array(pl.Float32, n_targets)
    ordered_keys = sorted(val_preds_by_split.keys(), key=lambda s: int(s.split("_")[-1]))

    all_ids: list[str] = []
    all_split_ids: list[int] = []
    oof_chunks: list[np.ndarray] = []
    for sk in ordered_keys:
        k_int = int(sk.split("_")[-1])
        ids_k = val_ids_by_split[sk]
        preds_k = val_preds_by_split[sk]
        all_ids.extend(ids_k)
        all_split_ids.extend([k_int] * len(ids_k))
        oof_chunks.append(preds_k)

    oof_all = np.concatenate(oof_chunks, axis=0).astype(np.float32)
    base_df = pl.DataFrame(
        {
            "id": all_ids,
            "val_split_id": pl.Series("val_split_id", all_split_ids, dtype=pl.Int32),
            "oof_pred": pl.Series("oof_pred", oof_all, dtype=arr_dtype),
        }
    )
    split_exprs = [
        pl.when(pl.col("val_split_id") == int(sk.split("_")[-1]))
        .then(pl.col("oof_pred"))
        .otherwise(None)
        .alias(sk)
        for sk in ordered_keys
    ]
    df = base_df.with_columns(split_exprs).select(["id", "val_split_id", *ordered_keys, "oof_pred"])
    _atomic_write_parquet(path, df)


def run_phase1_experiment(
    data_dir: Path,
    clustering_dir: Path,
    split_dir: Path,
    prepared_targets_root: Path,
    plm_tag: str = "esm2_150",
    plm_model: str = "facebook/esm2_t30_150M_UR50D",
    significant_k: int = 1,
    experiment_type: str = "phase1_central_clusters_24_32",
    min_eval_positives: int = 5,
    nan_to_info_ratio: float = 0.05,
    plot_interval_sec: float = 60.0,
    save_models: bool = True,
    seed: int = 1337,
) -> tuple[Path, Path]:
    t_start = time.time()
    started_dt = datetime.now()
    started_stamp = started_dt.strftime("%Y-%m-%d_%H-%M-%S")
    experiment_name = f"{started_stamp}_{experiment_type}"

    exp_dir = PROJECT_ROOT / "outputs" / "experiments" / experiment_name
    reports_dir = PROJECT_ROOT / "outputs" / "reports"
    preds_dir = exp_dir / "predictions"
    models_dir = exp_dir / "models"
    figs_dir = exp_dir / "figures"
    val_metrics_dir = exp_dir / "validation_metrics"
    progress_dir = exp_dir / "progress"
    for d in (exp_dir, preds_dir, models_dir, figs_dir, val_metrics_dir, progress_dir):
        d.mkdir(parents=True, exist_ok=True)

    pddb2_dir = data_dir / "pddb2"
    obo_path = data_dir / "go-basic.obo"

    print(f"=== Starting Experiment: {experiment_name} ===")
    print(f"  Clustering dir   : {clustering_dir}")
    print(f"  Split dir        : {split_dir}")
    print(f"  All-NaN keep rule: n_not_all_nan * {nan_to_info_ratio} (train only; val & test keep 100%)")
    print(f"  Live plot refresh: every {plot_interval_sec:.0f}s")

    # 1. Load PDDB 2 GBDT params and ontology-dependent pooling recipes
    gbdt_params_by_task = load_best_gbdt_params(pddb2_dir / "best_gbdt_params.csv", model_name=plm_model)
    poolings_by_task = load_best_poolings(pddb2_dir / "best_poolings.json")

    # 2. Ensure `<clustering_dir>/significant{k}.json` exists and copy figure to experiment folder
    sig_json_path, sig_plot_path = generate_significant_for_clustering_dir(
        clustering_dir=clustering_dir,
        n_select=significant_k,
        overwrite=False,
    )
    shutil.copy2(sig_plot_path, figs_dir / "significant_clusters_selection.png")
    sig_payload = json.loads(sig_json_path.read_text(encoding="utf-8"))

    cluster_ids_by_ont = {
        ont: info["selected_cluster_ids"]
        for ont, info in sig_payload["ontologies"].items()
    }

    # 3. Ensure semi-ready feature & target Parquets exist
    features_dir = prepare_feature_parquets(
        split_dir=split_dir,
        pddb2_dir=pddb2_dir,
        plm_tag=plm_tag,
        poolings=ALL_POOLINGS,
        overwrite=False,
    )
    go_targets_base = prepare_target_parquets(
        split_dir=split_dir,
        features_dir=features_dir,
        clustering_dir=clustering_dir,
        data_dir=data_dir,
        prepared_targets_root=prepared_targets_root,
        cluster_ids_by_ont=cluster_ids_by_ont,
        include_deeploc=True,
        overwrite=False,
    )
    dl_targets_dir = prepared_targets_root / split_dir.name / "deeploc"

    feat_manifest = json.loads((features_dir / "manifest.json").read_text(encoding="utf-8"))
    n_splits = int(feat_manifest["n_splits"])
    split_summary_path = split_dir / "split_summary.json"
    split_summary = (
        json.loads(split_summary_path.read_text(encoding="utf-8"))
        if split_summary_path.exists()
        else {}
    )

    # 4. Load GO graph sortings/ancestors once for post-prediction GO hierarchy consistency
    print("Loading GO hierarchy dictionaries for prediction normalization ...")
    parents_dict_full, children_dict_full, go_sortings = create_ontology_dictionaries_full(
        str(obo_path)
    )

    tasks_stats: dict[str, dict] = {}
    configs_used: dict[str, dict] = {}
    incremental_val_log: dict[str, dict] = {}

    task_runs: list[tuple[str, str, Path, bool]] = []
    for ont_upper in ["MF", "BP", "CC"]:
        for cid in cluster_ids_by_ont[ont_upper.lower()]:
            task_key = ont_upper if significant_k == 1 else f"{ont_upper}:{cid}"
            task_runs.append((task_key, ont_upper, go_targets_base / cid, False))
    task_runs.append(("DEEPLOC", "DEEPLOC", dl_targets_dir, True))

    for task_key, base_ont, target_dir, is_deeploc in task_runs:
        print(f"\n==================== Training Task: {task_key} ====================")
        meta = json.loads((target_dir / "meta.json").read_text(encoding="utf-8"))
        cluster_id = meta["cluster_id"]
        target_labels = list(meta["terms"])
        weights = np.array(meta["weights"], dtype=np.float64)
        soft_cfg = meta.get("soft_labeling")
        task_poolings = poolings_by_task[base_ont]
        gbdt_params = {
            k: v for k, v in gbdt_params_by_task[base_ont].items() if not k.startswith("_")
        }

        # Selectively load test features (100% of rows including all-NaN kept!)
        test_feat_file = features_dir / ("deeploc_test.parquet" if is_deeploc else "test.parquet")
        test_ids, X_test = load_semi_ready_features(test_feat_file, task_poolings)
        if not is_deeploc:
            _, y_test_cwa, y_test_owa, _ = load_semi_ready_go_targets(
                target_dir / "test_targets.parquet", expected_ids=test_ids
            )
            cluster_meta = meta.get("cluster_stats", {})
            label_strategy = f"Soft Labeling + Conditional Negatives + RNS (all-NaN={nan_to_info_ratio}*info)"
        else:
            _, y_dl_test = load_semi_ready_deeploc_targets(
                target_dir / "test_targets.parquet", expected_ids=test_ids
            )
            y_test_cwa = y_test_owa = y_dl_test
            cluster_meta = {"ia_mean": None, "freq_mean": None}
            label_strategy = f"Binary Multilabel (All {len(target_labels)} Subcellular Categories)"

        configs_used[task_key] = {
            "cluster_id": cluster_id,
            "poolings": task_poolings,
            "feature_dim": int(X_test.shape[1]),
            "n_targets": len(target_labels),
            "label_strategy": label_strategy,
            "gbdt_params": gbdt_params,
            "soft_labeling": soft_cfg,
            "nan_to_info_ratio": nan_to_info_ratio if not is_deeploc else None,
        }

        (preds_dir / f"{cluster_id}_targets.txt").write_text(
            "\n".join(target_labels) + "\n", encoding="utf-8"
        )

        val_ids_by_split: dict[str, list[str]] = {}
        val_preds_by_split: dict[str, np.ndarray] = {}
        test_preds_by_split: dict[str, np.ndarray] = {}
        oof_cwa_chunks: list[np.ndarray] = []
        oof_owa_chunks: list[np.ndarray] = []
        cv_folds_records: list[dict] = []
        loss_history_by_split: dict[str, list[tuple[int, float]]] = {}
        incremental_val_log[task_key] = {"cluster_id": cluster_id, "folds": {}}

        task_model_dir = models_dir / cluster_id
        if save_models:
            task_model_dir.mkdir(parents=True, exist_ok=True)

        progress_plot_path = str(figs_dir / f"progress_{cluster_id}.png")
        progress_json_path = str(progress_dir / f"{cluster_id}_loss_history.json")

        for fold_k in range(n_splits):
            split_col = f"split_{fold_k}"
            tr_feat_file = features_dir / (
                f"deeploc_fold_{fold_k}_train.parquet" if is_deeploc else f"fold_{fold_k}_train.parquet"
            )
            va_feat_file = features_dir / (
                f"deeploc_fold_{fold_k}_val.parquet" if is_deeploc else f"fold_{fold_k}_val.parquet"
            )

            tr_ids_k, fold_tr_x = load_semi_ready_features(tr_feat_file, task_poolings)
            va_ids_k, fold_val_x = load_semi_ready_features(va_feat_file, task_poolings)

            if not is_deeploc:
                _, _, _, fold_tr_y = load_semi_ready_go_targets(
                    target_dir / f"fold_{fold_k}_train_targets.parquet",
                    expected_ids=tr_ids_k,
                )
                _, fold_val_cwa, fold_val_owa, fold_val_y = load_semi_ready_go_targets(
                    target_dir / f"fold_{fold_k}_val_targets.parquet",
                    expected_ids=va_ids_k,
                )
            else:
                _, fold_tr_y = load_semi_ready_deeploc_targets(
                    target_dir / f"fold_{fold_k}_train_targets.parquet",
                    expected_ids=tr_ids_k,
                )
                _, fold_val_y = load_semi_ready_deeploc_targets(
                    target_dir / f"fold_{fold_k}_val_targets.parquet",
                    expected_ids=va_ids_k,
                )
                fold_val_cwa = fold_val_owa = fold_val_y

            # Fixed deterministic seed per fold: first remove excess all-NaN rows, THEN apply RNS
            fold_seed = seed + fold_k
            np.random.seed(fold_seed)
            random.seed(fold_seed)

            if not is_deeploc:
                fold_tr_x, fold_tr_y = downsample_all_nan_rows(
                    fold_tr_x, fold_tr_y, nan_to_info_ratio=nan_to_info_ratio
                )
                assert soft_cfg is not None
                # Re-seed right before RNS so RNS sampling is strictly deterministic after filtering
                np.random.seed(fold_seed)
                fold_tr_y, added_rns = add_random_false_values(
                    fold_tr_y,
                    target_min_zeros=float(soft_cfg["Random Falses Min Perc"]),
                    zero_val=float(soft_cfg["Random False Val"]),
                )
            else:
                added_rns = False

            print(
                f"  [{task_key} | Fold {fold_k + 1}/{n_splits}] "
                f"fit_X={fold_tr_x.shape}, val_X={fold_val_x.shape} (all rows kept), "
                f"test_X={X_test.shape} (all rows kept)"
            )
            model_file = (
                str(task_model_dir / f"fold_{fold_k}.joblib") if save_models else None
            )
            live_cb = LiveLossProgressCallback(
                split_label=f"Split {fold_k}",
                loss_history_by_split=loss_history_by_split,
                plot_path=progress_plot_path,
                history_json_path=progress_json_path,
                task_label=task_key,
                cluster_id=cluster_id,
                plot_interval_sec=plot_interval_sec,
                record_every=10,
            )

            fold_out = train_fold_gbdt(
                train_x=fold_tr_x,
                train_y=fold_tr_y,
                val_x=fold_val_x,
                val_y=fold_val_y,
                test_x=X_test,
                params_dict=gbdt_params,
                save_model_path=model_file,
                callbacks=[live_cb],
            )

            val_ids_by_split[split_col] = va_ids_k
            val_preds_by_split[split_col] = fold_out["val_pred"]
            assert fold_out["test_pred"] is not None
            test_preds_by_split[split_col] = fold_out["test_pred"]
            oof_cwa_chunks.append(fold_val_cwa)
            oof_owa_chunks.append(fold_val_owa)

            # Immediately persist per-split validation & test predictions (one column per split)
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

            fold_eval = evaluate_predictions_filtered(
                y_pred=fold_out["val_pred"],
                labels=target_labels,
                y_eval_cafa=fold_val_cwa,
                y_eval_owa=fold_val_owa,
                weights=weights,
                parents_dict=parents_dict_full if not is_deeploc else None,
                children_dict=children_dict_full if not is_deeploc else None,
                go_sortings_ont=go_sortings[base_ont] if not is_deeploc else None,
                is_deeploc=is_deeploc,
                min_positives=min_eval_positives,
            )
            fold_eval["fold"] = fold_k
            fold_eval["best_trees"] = fold_out["best_trees"]
            fold_eval["fit_time_sec"] = fold_out["fit_time_sec"]
            fold_eval["rns_applied"] = bool(added_rns)
            fold_eval["n_fit_samples"] = int(fold_tr_x.shape[0])
            fold_eval["n_val_samples"] = int(fold_val_x.shape[0])
            cv_folds_records.append(fold_eval)

            # Immediately save split validation metrics JSON
            _atomic_write_json(val_metrics_dir / f"{cluster_id}_fold_{fold_k}.json", fold_eval)
            incremental_val_log[task_key]["folds"][split_col] = fold_eval
            _atomic_write_json(exp_dir / "validation_metrics_incremental.json", incremental_val_log)

            print(
                f"    -> Fold {fold_k} Val Overall={100.0 * fold_eval['Overall Score']:.2f}% "
                f"(OWA={100.0 * (fold_eval['OWA Score'] or 0.0):.2f}%, "
                f"CWA={100.0 * (fold_eval['CWA Score'] or 0.0):.2f}%, "
                f"trees={fold_out['best_trees']}, time={fold_out['fit_time_sec']:.1f}s)"
            )

        ordered_split_cols = [f"split_{k}" for k in range(n_splits)]
        oof_preds_all = np.concatenate([val_preds_by_split[s] for s in ordered_split_cols], axis=0)
        oof_cwa_all = np.concatenate(oof_cwa_chunks, axis=0)
        oof_owa_all = np.concatenate(oof_owa_chunks, axis=0)
        ensemble_test_pred = np.mean(
            np.stack([test_preds_by_split[s] for s in ordered_split_cols], axis=0), axis=0
        ).astype(np.float32)

        oof_combined_metrics = evaluate_predictions_filtered(
            y_pred=oof_preds_all,
            labels=target_labels,
            y_eval_cafa=oof_cwa_all,
            y_eval_owa=oof_owa_all,
            weights=weights,
            parents_dict=parents_dict_full if not is_deeploc else None,
            children_dict=children_dict_full if not is_deeploc else None,
            go_sortings_ont=go_sortings[base_ont] if not is_deeploc else None,
            is_deeploc=is_deeploc,
            min_positives=min_eval_positives,
        )

        test_ensemble_metrics = evaluate_predictions_filtered(
            y_pred=ensemble_test_pred,
            labels=target_labels,
            y_eval_cafa=y_test_cwa,
            y_eval_owa=y_test_owa,
            weights=weights,
            parents_dict=parents_dict_full if not is_deeploc else None,
            children_dict=children_dict_full if not is_deeploc else None,
            go_sortings_ont=go_sortings[base_ont] if not is_deeploc else None,
            is_deeploc=is_deeploc,
            min_positives=min_eval_positives,
        )

        cv_mean, cv_std = _aggregate_fold_metrics(cv_folds_records)
        print(
            f"  [{task_key} Summary] "
            f"OOF Combined Overall={100.0 * oof_combined_metrics['Overall Score']:.2f}% | "
            f"Test 5-Fold Ensemble Overall={100.0 * test_ensemble_metrics['Overall Score']:.2f}% "
            f"(evaluated {test_ensemble_metrics['n_evaluated_columns']}/{test_ensemble_metrics['n_total_columns']} cols)"
        )

        tasks_stats[task_key] = {
            "cluster_id": cluster_id,
            "n_targets": len(target_labels),
            "n_train_samples": int(oof_preds_all.shape[0]),
            "n_test_samples": len(test_ids),
            "cluster_metadata": cluster_meta,
            "test_ensemble": test_ensemble_metrics,
            "oof_validation_combined": oof_combined_metrics,
            "cv_folds_mean": cv_mean,
            "cv_folds_std": cv_std,
            "cv_folds": cv_folds_records,
        }

    finished_dt = datetime.now()
    total_runtime_sec = round(time.time() - t_start, 2)

    stats_payload = {
        "experiment_name": experiment_name,
        "experiment_type": experiment_type,
        "started_at": started_dt.isoformat(timespec="seconds"),
        "finished_at": finished_dt.isoformat(timespec="seconds"),
        "total_runtime_sec": total_runtime_sec,
        "plm_model": plm_model,
        "clustering_name": clustering_dir.name,
        "significant_file": sig_json_path.name,
        "split_name": split_dir.name,
        "min_eval_positives": min_eval_positives,
        "nan_to_info_ratio": nan_to_info_ratio,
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
        "selected_clusters": sig_payload["ontologies"],
        "configs_used": configs_used,
        "statistics": {
            "macro_average_test": _compute_macro_across_tasks(tasks_stats, "test_ensemble"),
            "macro_average_oof_val": _compute_macro_across_tasks(tasks_stats, "oof_validation_combined"),
            "tasks": tasks_stats,
        },
    }

    stats_json_path = exp_dir / "stats.json"
    _atomic_write_json(stats_json_path, stats_payload)
    print(f"\nSaved mandatory stats.json -> {stats_json_path}")

    plot_experiment_metrics_summary(
        stats_payload, figs_dir / "phase1_metrics_summary.png"
    )
    report_path = generate_experiment_report(
        stats_dict=stats_payload,
        experiment_dir=exp_dir,
        reports_dir=reports_dir,
        project_root=PROJECT_ROOT,
    )
    print(f"Saved automated Markdown report -> {report_path}")
    return exp_dir, report_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phase 1 5-fold Py-Boost ensemble training from semi-ready Parquets.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data",
        help="Path to ./data directory",
    )
    parser.add_argument(
        "--clustering-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "go_clusterings" / "clustering-40-24-32",
        help="GO clustering directory from FuncA",
    )
    parser.add_argument(
        "--split-dir",
        type=Path,
        default=None,
        help="Protein split directory from FuncB (defaults to latest test_perc=0.10 split)",
    )
    parser.add_argument(
        "--prepared-targets-root",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "prepared_targets",
        help="Root directory for semi-ready target-matrix Parquets",
    )
    parser.add_argument(
        "--plm-tag",
        type=str,
        default="esm2_150",
        help="Embedding file prefix (`<plm_tag>.<pooling>.parquet`)",
    )
    parser.add_argument(
        "--plm-model",
        type=str,
        default="facebook/esm2_t30_150M_UR50D",
        help="PLM identifier in best_gbdt_params.csv",
    )
    parser.add_argument(
        "--significant-k",
        type=int,
        default=1,
        help="Uses `<clustering_dir>/significant<k>.json`",
    )
    parser.add_argument(
        "--experiment-type",
        type=str,
        default="phase1_central_clusters_24_32",
        help="Experiment suffix appended after yyyy-mm-dd_hh-mm-ss_",
    )
    parser.add_argument(
        "--min-eval-positives",
        type=int,
        default=5,
        help="Minimum positive examples required in a target column to include it in evaluation metrics",
    )
    parser.add_argument(
        "--nan-to-info-ratio",
        type=float,
        default=0.05,
        help="Ratio of all-NaN rows kept in training relative to informative (non-all-NaN) rows",
    )
    parser.add_argument(
        "--plot-interval-sec",
        type=float,
        default=60.0,
        help="Interval in seconds to refresh the live per-cluster training progress plot",
    )
    parser.add_argument(
        "--no-save-models",
        action="store_true",
        help="Skip saving serialized Py-Boost fold models to disk",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1337,
        help="Base random seed for all-NaN subsampling and RNS",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    resolved_split_dir = args.split_dir or _find_default_split_dir(PROJECT_ROOT / "outputs" / "splits")
    run_phase1_experiment(
        data_dir=args.data_dir,
        clustering_dir=args.clustering_dir,
        split_dir=resolved_split_dir,
        prepared_targets_root=args.prepared_targets_root,
        plm_tag=args.plm_tag,
        plm_model=args.plm_model,
        significant_k=args.significant_k,
        experiment_type=args.experiment_type,
        min_eval_positives=args.min_eval_positives,
        nan_to_info_ratio=args.nan_to_info_ratio,
        plot_interval_sec=args.plot_interval_sec,
        save_models=not args.no_save_models,
        seed=args.seed,
    )
