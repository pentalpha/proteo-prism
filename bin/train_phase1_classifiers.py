"""
Pipeline de Treinamento — Fase 1 (Atualizado):
- Auto-resolução / criação automática do split de proteínas (`--test-perc 0.08`, `--n-splits 5`)
  e do clustering GO (`--min-proteins 40`, `--min-cluster-size 20`, `--max-cluster-size 30`)
  apenas quando ainda não existirem em `outputs/`
- Seleção de clusters representativos por percentual (`--rep-perc`, padrão `0.08` = 8%;
  teste atual `0.005` = 0,5%) arredondado para cima por ontologia
- Foco padrão nas tarefas mais leves/informativas (`--tasks MF BP`), mantendo suporte completo
  a `CC` e `DEEPLOC` (onde proteínas ausentes no DeepLoc recebem `NaN` em todas as colunas e
  são removidas do treino)
- Treinamento ágil apenas do primeiro e do último split (`--splits-mode first_last` -> `[0, 4]`)
  enquanto não estamos na rodada final
- Execução isolada de cada split GBDT em processo Python unbuffered separado
  (`bin/train_single_split_gbdt.py`), salvando `gbdt_stdout.log` e `gbdt_stderr.log` por split
  e log completo em tempo real em `<exp_dir>/training.log`
- OOF (Out-of-Fold) como métrica principal de validação, estritamente separada das métricas
  finais de teste (time-split)
- Atualização a cada modelo treinado de `<exp_dir>/overall_progress.json` e
  `<exp_dir>/figures/overall_progress.png` (ponderado por categorias, com barras de progresso
  e ETAs para a tarefa atual e para o processo completo).
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

# Force unbuffered stdout/stderr
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True, write_through=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(line_buffering=True, write_through=True)

import numpy as np
import polars as pl

BIN_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BIN_DIR.parent
if str(BIN_DIR) not in sys.path:
    sys.path.insert(0, str(BIN_DIR))

from cluster_go_terms import run_clustering
from proteo_prism.gene_ontology import create_ontology_dictionaries_full
from proteo_prism.go_data import DEFAULT_EVIDENCE_COLS
from proteo_prism.optimization_utils import evaluate_predictions_filtered
from proteo_prism.phase1_data import (
    load_best_extra_features,
    load_best_gbdt_params,
    load_best_poolings,
    resolve_ref_config_path,
)
from proteo_prism.prepared_datasets import (
    ALL_POOLINGS,
    DEFAULT_EXTRA_FEATURES,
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
    generate_experiment_report,
    plot_experiment_metrics_summary,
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


def _run_logged_cmd(cmd: list[str], env: dict[str, str]) -> None:
    proc = subprocess.Popen(
        cmd,
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in iter(proc.stdout.readline, ""):
        sys.stdout.write(line)
        sys.stdout.flush()
    proc.stdout.close()
    ret = proc.wait()
    if ret != 0:
        raise subprocess.CalledProcessError(ret, cmd)


def ensure_protein_split(
    splits_root: Path,
    data_dir: Path,
    test_perc: float,
    n_splits: int,
    explicit_split_dir: Path | None = None,
) -> Path:
    """
    Resolve an existing protein split matching `(test_perc, n_splits)` or automatically
    create it if it does not exist yet.
    """
    if explicit_split_dir is not None:
        if (explicit_split_dir / "protein_splits.parquet").exists():
            print(f"[skip] Protein split already exists at {explicit_split_dir}")
            return explicit_split_dir
        raise FileNotFoundError(f"Explicit split_dir not found: {explicit_split_dir}")

    splits_root.mkdir(parents=True, exist_ok=True)
    pattern = f"protein_split-test_perc={test_perc:.2f}-splits={n_splits}-*"
    candidates = [
        d for d in sorted(splits_root.glob(pattern)) if (d / "protein_splits.parquet").exists()
    ]
    if candidates:
        chosen = candidates[-1]
        print(f"[skip] Matching protein split already exists at {chosen}")
        return chosen

    print(
        f"Protein split for test_perc={test_perc:.2f}, n_splits={n_splits} not found; "
        f"generating it now ..."
    )
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    _run_logged_cmd(
        [sys.executable, "-u", str(BIN_DIR / "download_protein_metadata.py"), "--data-dir", str(data_dir)],
        env=env,
    )
    _run_logged_cmd(
        [
            sys.executable,
            "-u",
            str(BIN_DIR / "split_proteins.py"),
            "--data-dir",
            str(data_dir),
            "--test-perc",
            f"{test_perc:.4f}".rstrip("0").rstrip("."),
            "--n-splits",
            str(n_splits),
        ],
        env=env,
    )
    created = [
        d for d in sorted(splits_root.glob(pattern)) if (d / "protein_splits.parquet").exists()
    ]
    if not created:
        raise RuntimeError(f"Failed to locate newly created protein split matching {pattern}")
    return created[-1]


def ensure_go_clustering(
    clusterings_root: Path,
    data_dir: Path,
    split_parquet: Path,
    min_proteins: int,
    min_cluster_size: int,
    max_cluster_size: int,
    explicit_clustering_dir: Path | None = None,
) -> Path:
    """
    Resolve an existing GO clustering matching `(min_proteins, min_cluster_size, max_cluster_size)`
    or automatically run clustering if it does not exist yet.
    """
    target_dir = explicit_clustering_dir or (
        clusterings_root / f"clustering-{min_proteins}-{min_cluster_size}-{max_cluster_size}"
    )
    if (target_dir / "clusters.json").exists():
        print(f"[skip] GO clustering already exists at {target_dir}")
        return target_dir

    print(
        f"GO clustering {target_dir.name} does not exist yet; generating it now "
        f"(min_proteins={min_proteins}, terms=[{min_cluster_size}, {max_cluster_size}]) ..."
    )
    run_clustering(
        min_proteins=min_proteins,
        min_cluster_size=min_cluster_size,
        max_cluster_size=max_cluster_size,
        ontologies=["mf", "bp", "cc"],
        evidence_cols=DEFAULT_EVIDENCE_COLS,
        data_dir=data_dir,
        split_parquet=split_parquet,
        output_dir=target_dir,
    )
    return target_dir


def _resolve_active_splits(
    n_splits: int,
    splits_mode: str,
    explicit_splits: list[int] | None,
) -> list[int]:
    if explicit_splits:
        cleaned = sorted({int(s) for s in explicit_splits})
        for s in cleaned:
            if s < 0 or s >= n_splits:
                raise ValueError(f"Invalid split index {s} for n_splits={n_splits}")
        return cleaned
    if splits_mode == "first_last":
        return sorted({0, max(0, n_splits - 1)})
    return list(range(n_splits))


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
    Save leave-out validation predictions with one dedicated column per trained split
    (`split_0`, `split_4`, ...) plus unified `oof_pred` across all trained splits.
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
    prepared_targets_root: Path,
    test_perc: float = 0.08,
    n_splits_param: int = 5,
    min_proteins: int = 40,
    min_cluster_size: int = 20,
    max_cluster_size: int = 30,
    explicit_split_dir: Path | None = None,
    explicit_clustering_dir: Path | None = None,
    tasks: list[str] | None = None,
    rep_perc: float = 0.08,
    significant_k: int | None = None,
    splits_mode: str = "first_last",
    explicit_active_splits: list[int] | None = None,
    plm_tag: str = "esm2_150",
    plm_model: str = "facebook/esm2_t30_150M_UR50D",
    extra_features: list[str] | None = None,
    experiment_type: str = "phase1_mf_bp_20_30_interpro_taxid",
    min_eval_positives: int = 5,
    nan_to_info_ratio: float = 0.05,
    plot_interval_sec: float = 60.0,
    save_models: bool = True,
    export_onnx: bool = False,
    remove_joblib_after_onnx: bool = False,
    seed: int = 1337,
) -> tuple[Path, Path]:
    if export_onnx and not save_models:
        save_models = True
    tasks_list = [t.upper() for t in (tasks or ["MF", "BP"])]
    default_extra_by_task = load_best_extra_features(
        resolve_ref_config_path(data_dir, "best_extra_features.json")
    )
    if extra_features is None:
        extra_by_task = {
            t: list(default_extra_by_task.get(t, DEFAULT_EXTRA_FEATURES))
            for t in tasks_list
        }
    else:
        explicit_ef = [str(f) for f in extra_features]
        extra_by_task = {t: list(explicit_ef) for t in tasks_list}
    # Union of extra features used across requested tasks (for backwards-compatible summary & parquet prep)
    extra_feats_list = list(
        dict.fromkeys(f for t in tasks_list for f in extra_by_task.get(t, []))
    )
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
    runs_dir = exp_dir / "runs"
    for d in (exp_dir, preds_dir, models_dir, figs_dir, val_metrics_dir, progress_dir, runs_dir):
        d.mkdir(parents=True, exist_ok=True)

    with RealTimeExperimentLogger(exp_dir / "training.log"):
        pddb2_dir = data_dir / "pddb2"
        obo_path = data_dir / "go-basic.obo"

        print(f"=== Starting Experiment: {experiment_name} ===")
        print(f"  Experiment dir   : {exp_dir}")
        print(f"  Real-time log    : {exp_dir / 'training.log'}")
        print(f"  Tasks requested  : {tasks_list}")
        print(f"  Extra features   : {extra_by_task} (concatenated at end of PLM poolings)")
        print(
            f"  Split params     : test_perc={test_perc:.2f}, n_splits={n_splits_param} "
            f"(splits_mode={splits_mode})"
        )
        print(
            f"  Cluster params   : min_proteins={min_proteins}, "
            f"terms=[{min_cluster_size}, {max_cluster_size}], "
            f"rep_perc={100.0 * rep_perc:g}%"
            if significant_k is None
            else f"  Cluster params   : min_proteins={min_proteins}, "
            f"terms=[{min_cluster_size}, {max_cluster_size}], significant_k={significant_k}"
        )
        print(
            f"  All-NaN keep rule: n_not_all_nan * {nan_to_info_ratio} on GO train "
            f"(0.0 on DeepLoc train; 100% rows kept on leave-out val & time-split test)"
        )
        print(f"  Live plot refresh: every {plot_interval_sec:.0f}s (background daemon thread)")
        print(
            f"  Post-train ONNX  : {'ENABLED' if export_onnx else 'disabled (default)'}"
            + (" (remove .joblib after verify)" if (export_onnx and remove_joblib_after_onnx) else "")
        )

        # 0. Ensure required PDDB 2 data + embeddings exist
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env.setdefault("HF_HOME", str(data_dir / ".hf_cache"))
        _run_logged_cmd(
            [sys.executable, "-u", str(BIN_DIR / "download_data.py"), "--with-embeddings"],
            env=env,
        )

        # 1. Ensure protein split & GO clustering exist (only running them if missing)
        split_dir = ensure_protein_split(
            splits_root=PROJECT_ROOT / "outputs" / "splits",
            data_dir=data_dir,
            test_perc=test_perc,
            n_splits=n_splits_param,
            explicit_split_dir=explicit_split_dir,
        )
        go_onts_requested = [t.lower() for t in tasks_list if t in ("MF", "BP", "CC")]
        include_deeploc = "DEEPLOC" in tasks_list

        clustering_dir = ensure_go_clustering(
            clusterings_root=PROJECT_ROOT / "outputs" / "go_clusterings",
            data_dir=data_dir,
            split_parquet=split_dir / "protein_splits.parquet",
            min_proteins=min_proteins,
            min_cluster_size=min_cluster_size,
            max_cluster_size=max_cluster_size,
            explicit_clustering_dir=explicit_clustering_dir,
        )

        # 2. Load PDDB 2 GBDT params and ontology-dependent pooling recipes
        gbdt_params_by_task = load_best_gbdt_params(
            resolve_ref_config_path(data_dir, "best_gbdt_params.csv"), model_name=plm_model
        )
        poolings_by_task = load_best_poolings(
            resolve_ref_config_path(data_dir, "best_poolings.json")
        )

        # 3. Select representative clusters via `rep_perc` (or `significant_k`)
        sig_payload: dict = {"ontologies": {}}
        sig_file_name = "none"
        cluster_ids_by_ont: dict[str, list[str]] = {"mf": [], "bp": [], "cc": []}
        if go_onts_requested:
            sig_json_path, sig_plot_path = generate_significant_for_clustering_dir(
                clustering_dir=clustering_dir,
                n_select=significant_k,
                rep_perc=None if significant_k is not None else rep_perc,
                ontologies=["mf", "bp", "cc"],
                overwrite=False,
            )
            shutil.copy2(sig_plot_path, figs_dir / "significant_clusters_selection.png")
            sig_payload = json.loads(sig_json_path.read_text(encoding="utf-8"))
            sig_file_name = sig_json_path.name
            for ont in go_onts_requested:
                cluster_ids_by_ont[ont] = list(
                    sig_payload["ontologies"][ont]["selected_cluster_ids"]
                )

        # 4. Ensure semi-ready feature & target Parquets exist for this split & clustering
        required_semi_ready_cols = list(dict.fromkeys([*ALL_POOLINGS, *extra_feats_list]))
        features_dir = prepare_feature_parquets(
            split_dir=split_dir,
            pddb2_dir=pddb2_dir,
            plm_tag=plm_tag,
            poolings=required_semi_ready_cols,
            overwrite=False,
        )
        go_targets_base = prepare_target_parquets(
            split_dir=split_dir,
            features_dir=features_dir,
            clustering_dir=clustering_dir,
            data_dir=data_dir,
            prepared_targets_root=prepared_targets_root,
            cluster_ids_by_ont=cluster_ids_by_ont,
            include_deeploc=include_deeploc,
            overwrite=False,
        )
        dl_targets_dir = prepared_targets_root / split_dir.name / "deeploc"

        feat_manifest = json.loads((features_dir / "manifest.json").read_text(encoding="utf-8"))
        n_splits = int(feat_manifest["n_splits"])
        active_splits = _resolve_active_splits(n_splits, splits_mode, explicit_active_splits)
        print(f"  Active CV splits : {active_splits} (out of {n_splits} total splits)")

        split_summary_path = split_dir / "split_summary.json"
        split_summary = (
            json.loads(split_summary_path.read_text(encoding="utf-8"))
            if split_summary_path.exists()
            else {}
        )

        # 5. Load GO graph sortings/ancestors once for OOF & Test GO hierarchy consistency
        parents_dict_full = children_dict_full = go_sortings = None
        if go_onts_requested:
            print("Loading GO hierarchy dictionaries for prediction normalization ...")
            parents_dict_full, children_dict_full, go_sortings = create_ontology_dictionaries_full(
                str(obo_path)
            )

        # Build scheduled runs and initialize category-weighted overall progress tracker
        task_runs: list[tuple[str, str, Path, bool, int]] = []
        planned_for_tracker: dict[str, list[dict]] = {}
        for t_upper in tasks_list:
            if t_upper in ("MF", "BP", "CC"):
                cids = cluster_ids_by_ont[t_upper.lower()]
                planned_for_tracker[t_upper] = []
                for cid in cids:
                    t_dir = go_targets_base / cid
                    meta_c = json.loads((t_dir / "meta.json").read_text(encoding="utf-8"))
                    n_terms_c = int(meta_c["n_terms"])
                    group_key = t_upper if len(cids) == 1 else f"{t_upper}:{cid}"
                    task_runs.append((group_key, t_upper, t_dir, False, n_terms_c))
                    planned_for_tracker[t_upper].append(
                        {"cluster_id": cid, "n_terms": n_terms_c}
                    )
            elif t_upper == "DEEPLOC":
                meta_dl = json.loads((dl_targets_dir / "meta.json").read_text(encoding="utf-8"))
                n_cats_dl = int(meta_dl["n_terms"])
                task_runs.append(("DEEPLOC", "DEEPLOC", dl_targets_dir, True, n_cats_dl))
                planned_for_tracker["DEEPLOC"] = [
                    {"cluster_id": "deeploc_all", "n_terms": n_cats_dl}
                ]

        overall_tracker = OverallProgressTracker(
            experiment_name=experiment_name,
            planned_tasks=planned_for_tracker,
            active_splits=active_splits,
            json_path=exp_dir / "overall_progress.json",
            plot_path=figs_dir / "overall_progress.png",
        )
        overall_tracker.save()

        tasks_stats: dict[str, dict] = {}
        configs_used: dict[str, dict] = {}
        incremental_val_log: dict[str, dict] = {}
        current_base_ont: str | None = None

        for group_key, base_ont, target_dir, is_deeploc, _ in task_runs:
            if base_ont != current_base_ont:
                current_base_ont = base_ont
                overall_tracker.start_task(base_ont)

            print(f"\n==================== Training Group: {group_key} ====================")
            meta = json.loads((target_dir / "meta.json").read_text(encoding="utf-8"))
            cluster_id = meta["cluster_id"]
            target_labels = list(meta["terms"])
            weights = np.array(meta["weights"], dtype=np.float64)
            soft_cfg = meta.get("soft_labeling")
            base_poolings = list(poolings_by_task[base_ont])
            task_extra = extra_by_task.get(base_ont, extra_feats_list)
            task_poolings = [
                *base_poolings,
                *[f for f in task_extra if f not in base_poolings],
            ]
            gbdt_params = {
                k: v for k, v in gbdt_params_by_task[base_ont].items() if not k.startswith("_")
            }

            # Load unified chronological test set (100% of rows kept!)
            test_ids, X_test_meta = load_semi_ready_features(
                features_dir / "test.parquet", task_poolings
            )
            feat_dim = int(X_test_meta.shape[1])
            del X_test_meta

            if not is_deeploc:
                _, y_test_cwa, y_test_owa, _ = load_semi_ready_go_targets(
                    target_dir / "test_targets.parquet", expected_ids=test_ids
                )
                cluster_meta = meta.get("cluster_stats", {})
                label_strategy = (
                    f"Soft Labeling + Conditional Negatives + RNS (all-NaN={nan_to_info_ratio}*info)"
                )
            else:
                _, y_test_cwa, y_test_owa, _ = load_semi_ready_deeploc_targets(
                    target_dir / "test_targets.parquet", expected_ids=test_ids
                )
                cluster_meta = {"ia_mean": None, "freq_mean": None}
                label_strategy = (
                    f"Binary Multilabel ({len(target_labels)} Subcellular Categories; unlisted=NaN erased in train)"
                )

            configs_used[group_key] = {
                "base_ontology": base_ont,
                "cluster_id": cluster_id,
                "poolings": task_poolings,
                "feature_dim": feat_dim,
                "n_targets": len(target_labels),
                "label_strategy": label_strategy,
                "gbdt_params": gbdt_params,
                "soft_labeling": soft_cfg,
                "nan_to_info_ratio": 0.0 if is_deeploc else nan_to_info_ratio,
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
            incremental_val_log[group_key] = {"cluster_id": cluster_id, "folds": {}}

            task_model_dir = models_dir / cluster_id
            if save_models:
                task_model_dir.mkdir(parents=True, exist_ok=True)

            progress_plot_path = str(figs_dir / f"progress_{cluster_id}.png")
            progress_json_path = str(progress_dir / f"{cluster_id}_loss_history.json")

            for split_pos, fold_k in enumerate(active_splits):
                split_col = f"split_{fold_k}"
                split_work_dir = runs_dir / cluster_id / split_col
                split_work_dir.mkdir(parents=True, exist_ok=True)

                model_file = (
                    str(task_model_dir / f"fold_{fold_k}.joblib") if save_models else None
                )
                val_metrics_file = val_metrics_dir / f"{cluster_id}_fold_{fold_k}.json"
                job_cfg_path = split_work_dir / "job_config.json"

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
                    "soft_cfg": soft_cfg,
                    "nan_to_info_ratio": 0.0 if is_deeploc else nan_to_info_ratio,
                    "min_eval_positives": min_eval_positives,
                    "predict_test": True,
                    "save_model_path": model_file,
                    "progress_plot_path": progress_plot_path,
                    "progress_json_path": progress_json_path,
                    "plot_interval_sec": plot_interval_sec,
                    "val_metrics_out_path": str(val_metrics_file),
                    "seed": seed,
                }
                _atomic_write_json(job_cfg_path, job_cfg)

                # Launch isolated OS process for Py-Boost split training & validation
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

                # Load subprocess outputs
                va_ids_k: list[str] = json.loads(
                    (split_work_dir / "val_ids.json").read_text(encoding="utf-8")
                )
                val_pred_k = np.load(split_work_dir / "val_pred.npy")
                test_pred_k = np.load(split_work_dir / "test_pred.npy")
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
                test_preds_by_split[split_col] = test_pred_k
                oof_cwa_chunks.append(fold_val_cwa)
                oof_owa_chunks.append(fold_val_owa)
                cv_folds_records.append(fold_eval)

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

                incremental_val_log[group_key]["folds"][split_col] = fold_eval
                _atomic_write_json(exp_dir / "validation_metrics_incremental.json", incremental_val_log)

                is_last_split_of_cluster = split_pos == (len(active_splits) - 1)
                running_oof_score: float | None = None
                if is_last_split_of_cluster:
                    # Compute final stitched OOF validation metrics for this cluster right away
                    ordered_split_cols = [f"split_{k}" for k in active_splits]
                    oof_preds_all = np.concatenate(
                        [val_preds_by_split[s] for s in ordered_split_cols], axis=0
                    )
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
                    )
                    running_oof_score = float(oof_combined_metrics["Overall Score"])
                    incremental_val_log[group_key]["oof_validation_main"] = oof_combined_metrics
                    _atomic_write_json(
                        exp_dir / "validation_metrics_incremental.json", incremental_val_log
                    )

                # Update overall progress JSON + figure after every trained split model
                prog_snap = overall_tracker.record_model_trained(
                    task_key=base_ont,
                    cluster_id=cluster_id,
                    fold_k=fold_k,
                    n_categories=len(target_labels),
                    fit_time_sec=float(fold_eval["fit_time_sec"]),
                    cluster_completed=is_last_split_of_cluster,
                    oof_overall_score=running_oof_score,
                )
                ov_p = prog_snap["overall"]
                ct_p = prog_snap["current_task"]
                ct_eta_str = ct_p["eta_remaining_human"] if ct_p else "0s"
                print(
                    f"    [Overall Progress: {ov_p['progress_pct']:.1f}% | "
                    f"Models {ov_p['n_models_done']}/{ov_p['n_models_planned']} | "
                    f"Task ETA: {ct_eta_str} | Total ETA: {ov_p['eta_remaining_human']}]"
                )

            ordered_split_cols = [f"split_{k}" for k in active_splits]
            ensemble_test_pred = np.mean(
                np.stack([test_preds_by_split[s] for s in ordered_split_cols], axis=0), axis=0
            ).astype(np.float32)

            test_ensemble_metrics = evaluate_predictions_filtered(
                y_pred=ensemble_test_pred,
                labels=target_labels,
                y_eval_cafa=y_test_cwa,
                y_eval_owa=y_test_owa,
                weights=weights,
                parents_dict=parents_dict_full if not is_deeploc else None,
                children_dict=children_dict_full if not is_deeploc else None,
                go_sortings_ont=go_sortings[base_ont] if (not is_deeploc and go_sortings) else None,
                is_deeploc=is_deeploc,
                min_positives=min_eval_positives,
            )

            oof_combined_metrics = incremental_val_log[group_key]["oof_validation_main"]
            cv_mean, cv_std = _aggregate_fold_metrics(cv_folds_records)
            oof_ov = oof_combined_metrics.get("Overall Score")
            test_ov = test_ensemble_metrics.get("Overall Score")
            oof_str = f"{100.0 * oof_ov:.2f}%" if oof_ov is not None else "N/A"
            test_str = f"{100.0 * test_ov:.2f}%" if test_ov is not None else "N/A"
            print(
                f"  [{group_key} Summary] "
                f"Main Val (OOF) Overall={oof_str} "
                f"(eval {oof_combined_metrics['n_evaluated_columns']}/{oof_combined_metrics['n_total_columns']} cols) | "
                f"Time-Split Test Ensemble Overall={test_str} "
                f"(eval {test_ensemble_metrics['n_evaluated_columns']}/{test_ensemble_metrics['n_total_columns']} cols)"
            )

            tasks_stats[group_key] = {
                "base_ontology": base_ont,
                "cluster_id": cluster_id,
                "n_targets": len(target_labels),
                "active_splits": active_splits,
                "n_oof_val_samples": int(sum(len(val_ids_by_split[s]) for s in ordered_split_cols)),
                "n_test_samples": len(test_ids),
                "cluster_metadata": cluster_meta,
                "validation_oof": oof_combined_metrics,
                "oof_validation_combined": oof_combined_metrics,
                "test_ensemble": test_ensemble_metrics,
                "cv_folds_mean": cv_mean,
                "cv_folds_std": cv_std,
                "cv_folds": cv_folds_records,
            }

        overall_tracker.mark_all_finished()
        finished_dt = datetime.now()
        total_runtime_sec = round(time.time() - t_start, 2)

        stats_payload = {
            "experiment_name": experiment_name,
            "experiment_type": experiment_type,
            "started_at": started_dt.isoformat(timespec="seconds"),
            "finished_at": finished_dt.isoformat(timespec="seconds"),
            "total_runtime_sec": total_runtime_sec,
            "plm_model": plm_model,
            "extra_features": extra_feats_list,
            "extra_features_by_task": extra_by_task,
            "tasks_trained": tasks_list,
            "clustering_name": clustering_dir.name,
            "clustering_params": {
                "min_proteins": min_proteins,
                "min_cluster_size": min_cluster_size,
                "max_cluster_size": max_cluster_size,
            },
            "rep_perc": None if significant_k is not None else rep_perc,
            "significant_file": sig_file_name,
            "split_name": split_dir.name,
            "split_params": {
                "test_perc": test_perc,
                "n_splits": n_splits,
            },
            "splits_mode": splits_mode,
            "active_splits": active_splits,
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
            "selected_clusters": {
                ont: sig_payload["ontologies"][ont]
                for ont in go_onts_requested
                if ont in sig_payload.get("ontologies", {})
            },
            "configs_used": configs_used,
            "onnx_export": {
                "enabled": bool(export_onnx),
                "output_dir": None,
                "n_clusters_converted": 0,
                "total_onnx_files": 0,
                "joblib_removed": False,
            },
            "statistics": {
                "primary_validation_metric": "macro_average_oof_val",
                "macro_average_oof_val": _compute_macro_across_tasks(
                    tasks_stats, "oof_validation_combined"
                ),
                "macro_average_test": _compute_macro_across_tasks(tasks_stats, "test_ensemble"),
                "tasks": tasks_stats,
            },
        }

        stats_json_path = exp_dir / "stats.json"
        _atomic_write_json(stats_json_path, stats_payload)

        if export_onnx:
            from proteo_prism.onnx_metamodel import convert_experiment_to_onnx

            print("\n=== Post-Training Canonical ONNX Export (all clusters trained) ===")
            onnx_out_dir, onnx_manifest = convert_experiment_to_onnx(
                experiment_dir=exp_dir,
                output_dir=exp_dir / "onnx_models",
                data_dir=data_dir,
                obo_path=obo_path,
                verify=True,
                overwrite=True,
            )
            joblib_deleted = False
            if remove_joblib_after_onnx and models_dir.is_dir():
                for jb in models_dir.glob("*/fold_*.joblib"):
                    jb.unlink(missing_ok=True)
                joblib_deleted = True
                print(f"Removed intermediate .joblib files under {models_dir} after ONNX verification.")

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
            stats_payload["total_runtime_sec"] = round(time.time() - t_start, 2)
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
        description="Run Phase 1 Py-Boost training with automatic split/clustering check and subprocess isolation.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data",
        help="Path to ./data directory",
    )
    parser.add_argument(
        "--test-perc",
        type=float,
        default=0.08,
        help="Fraction of Swiss-Prot proteins in chronological test set (creates split if missing)",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=5,
        help="Number of UniRef90-disjoint cross-validation splits (creates split if missing)",
    )
    parser.add_argument(
        "--min-proteins",
        type=int,
        default=40,
        help="Minimum positive proteins per GO term for clustering (creates clustering if missing)",
    )
    parser.add_argument(
        "--min-cluster-size",
        type=int,
        default=20,
        help="Minimum GO terms per cluster (creates clustering if missing)",
    )
    parser.add_argument(
        "--max-cluster-size",
        type=int,
        default=30,
        help="Maximum GO terms per cluster (creates clustering if missing)",
    )
    parser.add_argument(
        "--clustering-dir",
        type=Path,
        default=None,
        help="Optional explicit GO clustering directory override",
    )
    parser.add_argument(
        "--split-dir",
        type=Path,
        default=None,
        help="Optional explicit protein split directory override",
    )
    parser.add_argument(
        "--prepared-targets-root",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "prepared_targets",
        help="Root directory for semi-ready target-matrix Parquets",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=["MF", "BP", "CC", "DEEPLOC"],
        default=["MF", "BP"],
        help="Tasks to train (Phase 1 default: MF and BP)",
    )
    parser.add_argument(
        "--extra-features",
        nargs="*",
        default=None,
        help="Explicit auxiliary feature blocks concatenated after PLM poolings (default: per-task recipe from data/refs/best_extra_features.json)",
    )
    parser.add_argument(
        "--no-extra-features",
        action="store_true",
        default=False,
        help="Disable auxiliary autoencoded features (use PLM poolings only)",
    )
    parser.add_argument(
        "--rep-perc",
        type=float,
        default=0.08,
        help="Percentage of representative clusters per ontology, rounded up (default 0.08 = 8%%; e.g. 0.005 = 0.5%%)",
    )
    parser.add_argument(
        "--significant-k",
        type=int,
        default=None,
        help="Optional fixed integer k representative clusters per ontology (overrides --rep-perc)",
    )
    parser.add_argument(
        "--splits-mode",
        choices=["first_last", "all"],
        default="first_last",
        help="Which CV splits to train: 'first_last' (splits 0 and K-1) or 'all' (0..K-1)",
    )
    parser.add_argument(
        "--active-splits",
        type=int,
        nargs="+",
        default=None,
        help="Optional explicit list of split indices to train (overrides --splits-mode)",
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
        "--experiment-type",
        type=str,
        default="phase1_mf_bp_20_30_interpro_taxid",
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
        help="Ratio of all-NaN rows kept in GO training relative to informative (non-all-NaN) rows",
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
        "--export-onnx",
        action="store_true",
        default=False,
        help=(
            "Convert all trained cluster ensembles to canonical CPU ONNX meta-models "
            "(`<exp_dir>/onnx_models/<cluster_id>/`) after all clusters finish training (disabled by default)"
        ),
    )
    parser.add_argument(
        "--remove-joblib-after-onnx",
        action="store_true",
        default=False,
        help="When `--export-onnx` is enabled, delete intermediate `fold_*.joblib` files after ONNX parity verification",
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
    run_phase1_experiment(
        data_dir=args.data_dir,
        prepared_targets_root=args.prepared_targets_root,
        test_perc=args.test_perc,
        n_splits_param=args.n_splits,
        min_proteins=args.min_proteins,
        min_cluster_size=args.min_cluster_size,
        max_cluster_size=args.max_cluster_size,
        explicit_split_dir=args.split_dir,
        explicit_clustering_dir=args.clustering_dir,
        tasks=args.tasks,
        rep_perc=args.rep_perc,
        significant_k=args.significant_k,
        splits_mode=args.splits_mode,
        explicit_active_splits=args.active_splits,
        plm_tag=args.plm_tag,
        plm_model=args.plm_model,
        extra_features=[] if args.no_extra_features else args.extra_features,
        experiment_type=args.experiment_type,
        min_eval_positives=args.min_eval_positives,
        nan_to_info_ratio=args.nan_to_info_ratio,
        plot_interval_sec=args.plot_interval_sec,
        save_models=not args.no_save_models,
        export_onnx=args.export_onnx,
        remove_joblib_after_onnx=args.remove_joblib_after_onnx,
        seed=args.seed,
    )
