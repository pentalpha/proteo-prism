"""
Benchmark Hierarchical GO Regularization Methods on Completed Round 3 Test Predictions.

Reads completed Round 3 cluster predictions (`predictions/*_test_preds.parquet` and
`predictions/*_val_preds.parquet`) from a Phase 2 experiment in STRICT READ-ONLY mode
(never touching or interfering with the running experiment), writes all results to
`outputs/hierarchical_regularization/<exp_name>/`:

  - Operates strictly on GO ontologies (`MF`, `BP`, `CC`; DeepLoc has no GO hierarchy).
  - Builds and persists a unified per-task test predictions file
    (`unified_preds/{task}_unified_test_preds.parquet` + `{task}_unified_meta.json`)
    combining all completed Round 3 clusters/categories of each task BEFORE propagation.
    Automatically regenerates the unified file whenever new completed clusters/models
    appear (or source files change).
  - Computes leak-free single-column OOF Validation quality (`mean(CWA AUPRC, CWA Fmax, CWA MCC)`)
    per modeled category to apply GLOBAL minimum quality thresholds across all tasks
    (default: `all` (>=0%), `min50` (>=50%), `min70` (>=70%)).
  - For EACH `(task, threshold)`, expands the term universe with ALL missing ontology
    ancestors of the selected terms (`ancestrais(S_thr) \\ S_thr`, excluding trivial roots)
    and builds their exact `y_cwa` (1/0), `y_owa` (1/0/NaN), and IA weights from the
    original annotation files (`data/pddb2/go.{mf,bp,cc}.parquet` + `data/go_ia.tsv`).
  - Computes per-ontology Overall Score (`MF_*`, `BP_*`, `CC_*`) AND combined **`AllGO_*`**
    (Overall Score of a single concatenated table containing ALL evaluated GO columns
    across MF + BP + CC at each threshold), sorted descending by `AllGO_Mean`.
  - Supports **Slurm-parallel execution** (`--slurm-parallel`): runs initial preparation
    once on a CPU node, then submits 1 Slurm CPU job per method in parallel, watches
    completion, and atomically updates partial result tables as EACH method finishes!

Usage:
    # Recommended on NPAD: 1 prep job + 9 parallel Slurm CPU jobs (1 per method):
    env/bin/python -u bin/eval_hierarchical_regularization.py --slurm-parallel \
        --experiment-dir outputs/experiments/2026-12-16_08-19-37_phase2_npad_24_48_r3_c8_rep4pct
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import gc
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

import numpy as np
import polars as pl

BIN_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BIN_DIR.parent
if str(BIN_DIR) not in sys.path:
    sys.path.insert(0, str(BIN_DIR))

from proteo_prism.gene_ontology import (
    create_ontology_dictionaries,
    create_ontology_dictionaries_full,
)
from proteo_prism.hierarchical_regularization import (
    METHOD_DESCRIPTIONS,
    PURE_HIERARCHICAL_METHODS,
    apply_hierarchical_method,
    build_ontology_dag_index,
    compute_per_column_oof_quality,
    compute_tpr_violation_rate,
    get_missing_ancestor_terms,
)
from proteo_prism.optimization_utils import evaluate_predictions_filtered
from proteo_prism.phase1_data import load_go_ia_dict
from proteo_prism.prepared_datasets import (
    _build_matrices_from_expanded,
    _expand_ontology_annotations_once,
    load_semi_ready_go_targets,
)

GO_ONTOLOGY_TASKS: tuple[str, ...] = ("MF", "BP", "CC")
DEFAULT_GLOBAL_THRESHOLDS: tuple[float, ...] = (0.0, 0.50, 0.70)
DEFAULT_BENCHMARK_METHODS: tuple[str, ...] = (
    "raw",
    "max_up",
    "cafa_fill",
    "pure_minmax_triple",
    "hybrid_damped_triple",
    "simultaneous_1step",
)

# Read-only fork-shared registry populated right before spawning per-method metric workers
_FORK_EVAL_JOBS: dict[str, tuple[np.ndarray, list[str], np.ndarray, np.ndarray, np.ndarray, int]] = {}


def _run_fork_eval_job(job_key: str) -> tuple[str, dict[str, Any]]:
    y_pred, labels, y_cwa, y_owa, weights, min_pos = _FORK_EVAL_JOBS[job_key]
    m_res = evaluate_predictions_filtered(
        y_pred=y_pred,
        labels=labels,
        y_eval_cafa=y_cwa,
        y_eval_owa=y_owa,
        weights=weights,
        is_deeploc=False,
        min_positives=min_pos,
        normalize_go=False,
    )
    return job_key, m_res


def find_latest_phase2_experiment(experiments_root: Path) -> Path:
    candidates: list[Path] = []
    if experiments_root.is_dir():
        for d in sorted(experiments_root.iterdir()):
            if not d.is_dir():
                continue
            cfg_p = d / "experiment_config.json"
            preds_p = d / "predictions"
            if not cfg_p.is_file() or not preds_p.is_dir():
                continue
            try:
                cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
                if int(cfg.get("phase", 1)) == 2 and any(preds_p.glob("*_test_preds.parquet")):
                    candidates.append(d)
            except Exception:
                continue
    if not candidates:
        raise FileNotFoundError(
            f"No Phase 2 experiment with Round 3 test predictions found in {experiments_root}."
        )
    return candidates[-1]


def _extract_matrix_col(df: pl.DataFrame, col_name: str) -> np.ndarray:
    s = df[col_name]
    if isinstance(s.dtype, pl.Array):
        return np.ascontiguousarray(s.to_numpy(), dtype=np.float32)
    return np.ascontiguousarray(np.stack(s.to_list()), dtype=np.float32)


def _discover_completed_round3_clusters(
    exp_dir: Path,
    exp_cfg: dict[str, Any],
    tasks: list[str],
) -> dict[str, list[str]]:
    preds_dir = exp_dir / "predictions"
    val_dir = exp_dir / "validation_metrics"
    round_sels = exp_cfg.get("round_selections_by_task") or {}
    planned_by_task = exp_cfg.get("planned_clusters_by_task") or {}

    completed: dict[str, list[str]] = {}
    for t_u in tasks:
        if t_u not in GO_ONTOLOGY_TASKS:
            continue
        r3_cids = [str(c) for c in (round_sels.get(t_u) or {}).get("round3_cluster_ids", [])]
        if not r3_cids and planned_by_task.get(t_u):
            r3_cids = [
                str(it["cluster_id"])
                for it in planned_by_task[t_u]
                if int(it.get("round", 0)) == 3 and it.get("cluster_id")
            ]
        ready: list[str] = []
        for cid in r3_cids:
            if (
                (val_dir / f"{cid}_cluster_summary.json").is_file()
                and (preds_dir / f"{cid}_test_preds.parquet").is_file()
                and (preds_dir / f"{cid}_val_preds.parquet").is_file()
            ):
                ready.append(cid)
        completed[t_u] = ready
    return completed


def _compute_cluster_signatures(exp_dir: Path, cluster_ids: list[str]) -> dict[str, dict[str, int]]:
    preds_dir = exp_dir / "predictions"
    sigs: dict[str, dict[str, int]] = {}
    for cid in cluster_ids:
        te_st = (preds_dir / f"{cid}_test_preds.parquet").stat()
        va_st = (preds_dir / f"{cid}_val_preds.parquet").stat()
        sigs[cid] = {
            "test_mtime_ns": int(te_st.st_mtime_ns),
            "test_size": int(te_st.st_size),
            "val_mtime_ns": int(va_st.st_mtime_ns),
            "val_size": int(va_st.st_size),
        }
    return sigs


def _nan_safe_list(arr: np.ndarray) -> list[float | None]:
    return [None if (math.isnan(float(v)) or math.isinf(float(v))) else float(v) for v in arr]


def _from_nan_safe_list(vals: list[float | None]) -> np.ndarray:
    return np.array([np.nan if v is None else float(v) for v in vals], dtype=np.float64)


def _fmt_thr_tag(thr: float) -> str:
    return "all" if thr <= 0.0 else f"min{int(round(thr * 100)):02d}"


def build_or_load_unified_task_test_preds(
    exp_dir: Path,
    exp_name: str,
    task_upper: str,
    cluster_ids: list[str],
    go_targets_base: Path,
    unified_dir: Path,
    n_splits: int,
    min_eval_positives: int,
    force_rebuild: bool = False,
) -> tuple[Path, Path, dict[str, Any], bool]:
    """
    Create or reuse a unified per-task test predictions file:
      - `{unified_dir}/{task_lower}_unified_test_preds.parquet` (`id`, `y_pred`)
      - `{unified_dir}/{task_lower}_unified_meta.json` (cluster_ids, signatures, terms, weights, OOF quality)

    Automatically regenerates whenever `cluster_ids` or any cluster's source prediction files
    have changed (e.g., when a new Round 3 model finishes and adds more categories).
    """
    unified_dir.mkdir(parents=True, exist_ok=True)
    t_l = task_upper.lower()
    pq_path = unified_dir / f"{t_l}_unified_test_preds.parquet"
    meta_path = unified_dir / f"{t_l}_unified_meta.json"
    current_sigs = _compute_cluster_signatures(exp_dir, cluster_ids)

    can_reuse = False
    cached_meta: dict[str, Any] | None = None
    if not force_rebuild and pq_path.is_file() and meta_path.is_file():
        try:
            cached_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if (
                cached_meta.get("task") == task_upper
                and cached_meta.get("cluster_ids") == list(cluster_ids)
                and cached_meta.get("cluster_signatures") == current_sigs
                and int(cached_meta.get("min_eval_positives", -1)) == int(min_eval_positives)
            ):
                can_reuse = True
        except Exception:
            can_reuse = False

    if can_reuse and cached_meta is not None:
        df_uni = pl.read_parquet(pq_path)
        test_ids = df_uni["id"].to_list()
        y_test_pred = _extract_matrix_col(df_uni, "y_pred")
        terms = [str(x) for x in cached_meta["terms"]]
        weights = np.array(cached_meta["weights"], dtype=np.float64)
        oof_quality = _from_nan_safe_list(cached_meta["oof_quality"])
        oof_auprc = _from_nan_safe_list(cached_meta["oof_cwa_auprc"])
        oof_fmax = _from_nan_safe_list(cached_meta["oof_cwa_fmax"])
        oof_mcc = _from_nan_safe_list(cached_meta["oof_cwa_mcc"])

        test_cwa_blocks: list[np.ndarray] = []
        test_owa_blocks: list[np.ndarray] = []
        for cid in cluster_ids:
            t_dir = go_targets_base / cid
            _, y_te_cwa, y_te_owa, _ = load_semi_ready_go_targets(
                t_dir / "test_targets.parquet", expected_ids=test_ids
            )
            test_cwa_blocks.append(y_te_cwa)
            test_owa_blocks.append(y_te_owa)

        return (
            pq_path,
            meta_path,
            {
                "task": task_upper,
                "n_clusters": len(cluster_ids),
                "cluster_ids": list(cluster_ids),
                "cluster_signatures": current_sigs,
                "test_ids": test_ids,
                "terms": terms,
                "weights": weights,
                "y_test_pred": y_test_pred,
                "y_test_cwa": np.concatenate(test_cwa_blocks, axis=1),
                "y_test_owa": np.concatenate(test_owa_blocks, axis=1),
                "oof_quality": oof_quality,
                "oof_cwa_auprc": oof_auprc,
                "oof_cwa_fmax": oof_fmax,
                "oof_cwa_mcc": oof_mcc,
            },
            False,
        )

    preds_dir = exp_dir / "predictions"
    test_ids_ref: list[str] | None = None
    test_pred_blocks: list[np.ndarray] = []
    test_cwa_blocks = []
    test_owa_blocks = []
    weight_blocks: list[np.ndarray] = []
    all_terms: list[str] = []
    oof_quality_blocks: list[np.ndarray] = []
    oof_auprc_blocks: list[np.ndarray] = []
    oof_fmax_blocks: list[np.ndarray] = []
    oof_mcc_blocks: list[np.ndarray] = []

    for cid in cluster_ids:
        t_dir = go_targets_base / cid
        meta = json.loads((t_dir / "meta.json").read_text(encoding="utf-8"))
        terms_c = [str(x) for x in meta["terms"]]
        weights_c = np.array(meta["weights"], dtype=np.float64)

        df_te = pl.read_parquet(preds_dir / f"{cid}_test_preds.parquet", columns=["id", "ensemble_mean"])
        te_ids = df_te["id"].to_list()
        if test_ids_ref is None:
            test_ids_ref = te_ids
        elif te_ids != test_ids_ref:
            raise ValueError(f"Test protein ID sequence mismatch in {cid}_test_preds.parquet")
        y_te_pred = _extract_matrix_col(df_te, "ensemble_mean")

        _, y_te_cwa, y_te_owa, _ = load_semi_ready_go_targets(
            t_dir / "test_targets.parquet", expected_ids=te_ids
        )

        df_va = pl.read_parquet(preds_dir / f"{cid}_val_preds.parquet", columns=["id", "val_split_id", "oof_pred"])
        va_pred_chunks: list[np.ndarray] = []
        va_cwa_chunks: list[np.ndarray] = []
        va_owa_chunks: list[np.ndarray] = []
        for k in range(n_splits):
            sub_k = df_va.filter(pl.col("val_split_id") == k)
            if sub_k.height == 0:
                continue
            va_ids_k = sub_k["id"].to_list()
            va_p_k = _extract_matrix_col(sub_k, "oof_pred")
            tgt_ids_k, cwa_k, owa_k, _ = load_semi_ready_go_targets(
                t_dir / f"fold_{k}_val_targets.parquet"
            )
            if va_ids_k != tgt_ids_k:
                pos_map = {pid: idx for idx, pid in enumerate(va_ids_k)}
                order = [pos_map[pid] for pid in tgt_ids_k]
                va_p_k = va_p_k[order]
            va_pred_chunks.append(va_p_k)
            va_cwa_chunks.append(cwa_k)
            va_owa_chunks.append(owa_k)

        oof_q = compute_per_column_oof_quality(
            y_pred_oof=np.concatenate(va_pred_chunks, axis=0),
            y_true_cwa=np.concatenate(va_cwa_chunks, axis=0),
            y_true_owa=np.concatenate(va_owa_chunks, axis=0),
            is_deeploc=False,
            min_positives=min_eval_positives,
        )

        test_pred_blocks.append(y_te_pred)
        test_cwa_blocks.append(y_te_cwa)
        test_owa_blocks.append(y_te_owa)
        weight_blocks.append(weights_c)
        all_terms.extend(terms_c)
        oof_quality_blocks.append(oof_q["quality_score"])
        oof_auprc_blocks.append(oof_q["cwa_auprc"])
        oof_fmax_blocks.append(oof_q["cwa_fmax"])
        oof_mcc_blocks.append(oof_q["cwa_mcc"])

    assert test_ids_ref is not None
    y_test_pred_uni = np.ascontiguousarray(np.concatenate(test_pred_blocks, axis=1), dtype=np.float32)
    weights_uni = np.concatenate(weight_blocks, axis=0)
    oof_quality_uni = np.concatenate(oof_quality_blocks, axis=0)
    oof_auprc_uni = np.concatenate(oof_auprc_blocks, axis=0)
    oof_fmax_uni = np.concatenate(oof_fmax_blocks, axis=0)
    oof_mcc_uni = np.concatenate(oof_mcc_blocks, axis=0)

    tmp_pq = pq_path.with_suffix(".parquet.tmp")
    df_out = pl.DataFrame(
        {
            "id": pl.Series("id", test_ids_ref, dtype=pl.String),
            "y_pred": pl.Series(
                "y_pred",
                y_test_pred_uni,
                dtype=pl.Array(pl.Float32, y_test_pred_uni.shape[1]),
            ),
        }
    )
    df_out.write_parquet(tmp_pq, compression="zstd")
    tmp_pq.replace(pq_path)

    meta_payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "experiment_name": exp_name,
        "task": task_upper,
        "n_clusters": len(cluster_ids),
        "cluster_ids": list(cluster_ids),
        "cluster_signatures": current_sigs,
        "n_proteins": int(y_test_pred_uni.shape[0]),
        "n_terms": int(len(all_terms)),
        "min_eval_positives": int(min_eval_positives),
        "terms": all_terms,
        "weights": [float(w) for w in weights_uni],
        "oof_quality": _nan_safe_list(oof_quality_uni),
        "oof_cwa_auprc": _nan_safe_list(oof_auprc_uni),
        "oof_cwa_fmax": _nan_safe_list(oof_fmax_uni),
        "oof_cwa_mcc": _nan_safe_list(oof_mcc_uni),
    }
    tmp_meta = meta_path.with_suffix(".json.tmp")
    tmp_meta.write_text(json.dumps(meta_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_meta.replace(meta_path)

    return (
        pq_path,
        meta_path,
        {
            "task": task_upper,
            "n_clusters": len(cluster_ids),
            "cluster_ids": list(cluster_ids),
            "cluster_signatures": current_sigs,
            "test_ids": test_ids_ref,
            "terms": all_terms,
            "weights": weights_uni,
            "y_test_pred": y_test_pred_uni,
            "y_test_cwa": np.concatenate(test_cwa_blocks, axis=1),
            "y_test_owa": np.concatenate(test_owa_blocks, axis=1),
            "oof_quality": oof_quality_uni,
            "oof_cwa_auprc": oof_auprc_uni,
            "oof_cwa_fmax": oof_fmax_uni,
            "oof_cwa_mcc": oof_mcc_uni,
        },
        True,
    )


def _compute_cache_signature(
    exp_name: str,
    completed_by_task: dict[str, list[str]],
    cluster_sigs_by_task: dict[str, Any],
    thresholds: list[float],
    min_eval_positives: int,
) -> str:
    blob = json.dumps(
        {
            "exp_name": exp_name,
            "completed_by_task": completed_by_task,
            "cluster_sigs_by_task": cluster_sigs_by_task,
            "thresholds": thresholds,
            "min_eval_positives": min_eval_positives,
        },
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def prepare_evaluation_cache(
    exp_dir: Path,
    *,
    data_dir: Path = PROJECT_ROOT / "data",
    prepared_targets_root: Path = PROJECT_ROOT / "outputs" / "prepared_targets",
    out_dir: Path | None = None,
    thresholds: list[float] | None = None,
    min_eval_positives: int = 5,
    force_rebuild_unified: bool = False,
) -> tuple[Path, dict[str, Any]]:
    """
    Stage 1 (runs once on a CPU node):
      - Builds/reuses `unified_preds/{mf,bp,cc}_unified_test_preds.parquet`.
      - Expands original GO annotations on `test_ids` ONCE and persists exact `y_cwa`/`y_owa`
        and IA weights for all missing ancestor terms across thresholds into `prepared_eval_cache/`.
      - Writes `prepared_eval_cache/eval_manifest.json` so parallel Slurm method workers can
        load everything in ~2 seconds with zero redundant annotation expansion!
    """
    t0 = time.time()
    exp_dir = Path(exp_dir).resolve()
    exp_cfg = json.loads((exp_dir / "experiment_config.json").read_text(encoding="utf-8"))
    exp_name = str(exp_cfg.get("experiment_name") or exp_dir.name)
    planned_tasks = [
        str(t).upper()
        for t in exp_cfg.get("planned_tasks", list(GO_ONTOLOGY_TASKS))
        if str(t).upper() in GO_ONTOLOGY_TASKS
    ]
    split_name = str(exp_cfg["split_name"])
    clustering_name = str(exp_cfg["clustering_name"])
    n_splits = len(exp_cfg.get("full_active_splits") or [0, 1, 2, 3, 4])

    go_targets_base = prepared_targets_root / split_name / clustering_name
    obo_path = data_dir / "go-basic.obo"
    pddb2_dir = data_dir / "pddb2"
    go_ia_dict = load_go_ia_dict(data_dir / "go_ia.tsv")

    active_thresholds = sorted(
        set(float(x) for x in (thresholds if thresholds is not None else list(DEFAULT_GLOBAL_THRESHOLDS)))
    )

    dest_dir = (
        Path(out_dir).resolve()
        if out_dir is not None
        else (PROJECT_ROOT / "outputs" / "hierarchical_regularization" / exp_name)
    )
    dest_dir.mkdir(parents=True, exist_ok=True)
    unified_dir = dest_dir / "unified_preds"
    cache_dir = dest_dir / "prepared_eval_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = cache_dir / "eval_manifest.json"

    completed_by_task = _discover_completed_round3_clusters(exp_dir, exp_cfg, planned_tasks)
    print(f"=== Preparing Hierarchical GO Evaluation Cache: {exp_name} ===")
    print(f"  Read-only source : {exp_dir}")
    print(f"  Output directory : {dest_dir}")
    print(f"  GO tasks         : {planned_tasks} (DeepLoc excluded — non-hierarchical)")
    print(f"  Completed R3     : { {t: len(v) for t, v in completed_by_task.items()} }")
    print(f"  Global thresholds: {[f'{x:.2f} ({_fmt_thr_tag(x)})' for x in active_thresholds]}")

    task_data: dict[str, dict[str, Any]] = {}
    unified_files: dict[str, str] = {}
    cluster_sigs_by_task: dict[str, Any] = {}
    test_ids_global: list[str] | None = None

    for t_u in planned_tasks:
        cids = completed_by_task.get(t_u, [])
        if not cids:
            continue
        t_load = time.time()
        pq_path, _, td, rebuilt = build_or_load_unified_task_test_preds(
            exp_dir=exp_dir,
            exp_name=exp_name,
            task_upper=t_u,
            cluster_ids=cids,
            go_targets_base=go_targets_base,
            unified_dir=unified_dir,
            n_splits=n_splits,
            min_eval_positives=min_eval_positives,
            force_rebuild=force_rebuild_unified,
        )
        if test_ids_global is None:
            test_ids_global = td["test_ids"]
        elif td["test_ids"] != test_ids_global:
            raise ValueError(f"Test protein ID sequence mismatch across ontologies ({t_u})")
        task_data[t_u] = td
        unified_files[t_u] = str(pq_path)
        cluster_sigs_by_task[t_u] = td["cluster_signatures"]
        state_lbl = "rebuilt unified" if rebuilt else "reused unified"
        print(
            f"  [{state_lbl} {t_u}] {td['n_clusters']} clusters, {len(td['terms'])} modeled terms "
            f"-> {pq_path.name} [{time.time() - t_load:.1f}s]"
        )

    evaluated_tasks = [t for t in planned_tasks if t in task_data]
    assert test_ids_global is not None and len(evaluated_tasks) > 0

    cache_sig = _compute_cache_signature(
        exp_name=exp_name,
        completed_by_task={t: completed_by_task[t] for t in evaluated_tasks},
        cluster_sigs_by_task=cluster_sigs_by_task,
        thresholds=active_thresholds,
        min_eval_positives=min_eval_positives,
    )

    if not force_rebuild_unified and manifest_path.is_file():
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            all_extra_present = all(
                (cache_dir / f"extra_ancestors_{t.lower()}.parquet").is_file()
                for t in evaluated_tasks
            )
            if existing.get("cache_signature") == cache_sig and all_extra_present:
                print(f"  [cache hit] Reusing prepared ancestor cache ({cache_sig}) [{time.time() - t0:.1f}s]")
                return dest_dir, existing
        except Exception:
            pass

    # Expand original GO annotations ONCE on test_ids and save union of extra ancestors per task
    t_ann = time.time()
    print(f"  Expanding original GO annotations on {len(test_ids_global):,} test proteins ...")
    _, children_dict_direct = create_ontology_dictionaries(str(obo_path))
    parents_dict_full, children_dict_full, _ = create_ontology_dictionaries_full(str(obo_path))

    subset_term_counts: dict[str, dict[str, int]] = {}
    extra_meta_by_task: dict[str, dict[str, Any]] = {}

    for t_u in evaluated_tasks:
        td = task_data[t_u]
        q_arr = td["oof_quality"]
        modeled_terms = td["terms"]

        per_thr_sel: dict[str, list[str]] = {}
        per_thr_extra: dict[str, list[str]] = {}
        union_extra: set[str] = set()

        for thr in active_thresholds:
            tag = _fmt_thr_tag(thr)
            if thr <= 0.0:
                sel_mask = np.ones(len(modeled_terms), dtype=bool)
            else:
                sel_mask = (~np.isnan(q_arr)) & (q_arr >= thr)
            sel_terms = [modeled_terms[i] for i in np.flatnonzero(sel_mask)]
            extra_terms = get_missing_ancestor_terms(obo_path, t_u, sel_terms) if sel_terms else []
            per_thr_sel[tag] = sel_terms
            per_thr_extra[tag] = extra_terms
            union_extra.update(extra_terms)
            subset_term_counts[f"{t_u}_{tag}"] = {
                "modeled": len(sel_terms),
                "extra_ancestors": len(extra_terms),
                "total": len(sel_terms) + len(extra_terms),
            }

        union_extra_sorted = sorted(union_extra)
        expanded_ann = _expand_ontology_annotations_once(
            ont_lower=t_u.lower(),
            target_protein_ids=test_ids_global,
            pddb2_dir=pddb2_dir,
            parents_dict_full=parents_dict_full,
            children_dict_full=children_dict_full,
            children_dict_direct=children_dict_direct,
        )
        extra_pq = cache_dir / f"extra_ancestors_{t_u.lower()}.parquet"
        if union_extra_sorted:
            ex_cwa, ex_owa, _ = _build_matrices_from_expanded(
                ordered_ids=test_ids_global,
                goids=union_extra_sorted,
                expanded_by_prot=expanded_ann,
                soft_cfg={},
            )
            arr_dt = pl.Array(pl.Float32, len(union_extra_sorted))
            tmp_epq = extra_pq.with_suffix(".parquet.tmp")
            pl.DataFrame(
                {
                    "id": pl.Series("id", test_ids_global, dtype=pl.String),
                    "y_cwa": pl.Series("y_cwa", ex_cwa, dtype=arr_dt),
                    "y_owa": pl.Series("y_owa", ex_owa, dtype=arr_dt),
                }
            ).write_parquet(tmp_epq, compression="zstd")
            tmp_epq.replace(extra_pq)
            ex_weights = [float(go_ia_dict.get(g, 1.0)) for g in union_extra_sorted]
        else:
            tmp_epq = extra_pq.with_suffix(".parquet.tmp")
            pl.DataFrame({"id": pl.Series("id", test_ids_global, dtype=pl.String)}).write_parquet(tmp_epq)
            tmp_epq.replace(extra_pq)
            ex_weights = []

        extra_meta_by_task[t_u] = {
            "parquet": str(extra_pq),
            "union_extra_terms": union_extra_sorted,
            "union_extra_weights": ex_weights,
            "extra_terms_by_tag": per_thr_extra,
        }
        cnt_summary = ", ".join(
            f"{_fmt_thr_tag(thr)}={subset_term_counts[f'{t_u}_{_fmt_thr_tag(thr)}']['modeled']}"
            f"+{subset_term_counts[f'{t_u}_{_fmt_thr_tag(thr)}']['extra_ancestors']}"
            f"={subset_term_counts[f'{t_u}_{_fmt_thr_tag(thr)}']['total']}"
            for thr in active_thresholds
        )
        print(f"  [universe {t_u}] modeled+ancestors=total -> {cnt_summary}")

    manifest = {
        "cache_signature": cache_sig,
        "prepared_at": datetime.now().isoformat(timespec="seconds"),
        "experiment_name": exp_name,
        "experiment_dir": str(exp_dir),
        "data_dir": str(data_dir.resolve()),
        "prepared_targets_root": str(prepared_targets_root.resolve()),
        "split_name": split_name,
        "clustering_name": clustering_name,
        "n_splits": n_splits,
        "evaluated_tasks": evaluated_tasks,
        "completed_round3_clusters": {t: len(completed_by_task[t]) for t in evaluated_tasks},
        "completed_round3_cluster_ids": {t: completed_by_task[t] for t in evaluated_tasks},
        "completed_round3_modeled_terms": {t: len(task_data[t]["terms"]) for t in evaluated_tasks},
        "unified_test_preds_files": unified_files,
        "thresholds": active_thresholds,
        "min_eval_positives": int(min_eval_positives),
        "subset_term_counts": subset_term_counts,
        "extra_ancestors_by_task": extra_meta_by_task,
    }
    tmp_m = manifest_path.with_suffix(".json.tmp")
    tmp_m.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_m.replace(manifest_path)
    print(f"  Prepared evaluation cache ({cache_sig}) in {time.time() - t_ann:.1f}s -> {manifest_path}")
    return dest_dir, manifest


def _load_bundles_from_cache(dest_dir: Path, manifest: dict[str, Any]) -> dict[tuple[str, float], dict[str, Any]]:
    exp_dir = Path(manifest["experiment_dir"])
    data_dir = Path(manifest["data_dir"])
    obo_path = data_dir / "go-basic.obo"
    go_targets_base = Path(manifest["prepared_targets_root"]) / manifest["split_name"] / manifest["clustering_name"]
    unified_dir = dest_dir / "unified_preds"
    evaluated_tasks: list[str] = manifest["evaluated_tasks"]
    active_thresholds: list[float] = [float(x) for x in manifest["thresholds"]]
    min_eval_positives = int(manifest["min_eval_positives"])
    n_splits = int(manifest["n_splits"])

    bundles: dict[tuple[str, float], dict[str, Any]] = {}
    for t_u in evaluated_tasks:
        cids = manifest["completed_round3_cluster_ids"][t_u]
        _, _, td, _ = build_or_load_unified_task_test_preds(
            exp_dir=exp_dir,
            exp_name=manifest["experiment_name"],
            task_upper=t_u,
            cluster_ids=cids,
            go_targets_base=go_targets_base,
            unified_dir=unified_dir,
            n_splits=n_splits,
            min_eval_positives=min_eval_positives,
            force_rebuild=False,
        )
        n_test = td["y_test_pred"].shape[0]
        q_arr = td["oof_quality"]
        modeled_terms = td["terms"]

        ex_meta = manifest["extra_ancestors_by_task"][t_u]
        union_terms: list[str] = ex_meta["union_extra_terms"]
        union_weights = np.array(ex_meta["union_extra_weights"], dtype=np.float64)
        union_pos = {g: idx for idx, g in enumerate(union_terms)}
        if union_terms:
            df_ex = pl.read_parquet(ex_meta["parquet"])
            union_cwa = _extract_matrix_col(df_ex, "y_cwa")
            union_owa = _extract_matrix_col(df_ex, "y_owa")
        else:
            union_cwa = np.zeros((n_test, 0), dtype=np.float32)
            union_owa = np.zeros((n_test, 0), dtype=np.float32)

        for thr in active_thresholds:
            tag = _fmt_thr_tag(thr)
            if thr <= 0.0:
                sel_mask = np.ones(len(modeled_terms), dtype=bool)
            else:
                sel_mask = (~np.isnan(q_arr)) & (q_arr >= thr)
            sel_idx = np.flatnonzero(sel_mask)
            sel_terms = [modeled_terms[i] for i in sel_idx]
            extra_terms: list[str] = ex_meta["extra_terms_by_tag"][tag]

            if extra_terms:
                ex_idx = np.array([union_pos[g] for g in extra_terms], dtype=np.int64)
                extra_zeros = np.zeros((n_test, len(extra_terms)), dtype=np.float32)
                all_terms_u = sel_terms + extra_terms
                y_in_u = np.ascontiguousarray(
                    np.concatenate([td["y_test_pred"][:, sel_idx], extra_zeros], axis=1),
                    dtype=np.float32,
                )
                y_cwa_u = np.ascontiguousarray(
                    np.concatenate([td["y_test_cwa"][:, sel_idx], union_cwa[:, ex_idx]], axis=1),
                    dtype=np.float32,
                )
                y_owa_u = np.ascontiguousarray(
                    np.concatenate([td["y_test_owa"][:, sel_idx], union_owa[:, ex_idx]], axis=1),
                    dtype=np.float32,
                )
                weights_u = np.concatenate([td["weights"][sel_idx], union_weights[ex_idx]], axis=0)
                obs_mask_u = np.array([True] * len(sel_terms) + [False] * len(extra_terms), dtype=bool)
            else:
                all_terms_u = sel_terms
                y_in_u = np.ascontiguousarray(td["y_test_pred"][:, sel_idx], dtype=np.float32)
                y_cwa_u = np.ascontiguousarray(td["y_test_cwa"][:, sel_idx], dtype=np.float32)
                y_owa_u = np.ascontiguousarray(td["y_test_owa"][:, sel_idx], dtype=np.float32)
                weights_u = td["weights"][sel_idx].copy()
                obs_mask_u = np.ones(len(sel_terms), dtype=bool)

            dag_u = build_ontology_dag_index(obo_path, t_u, all_terms_u) if all_terms_u else None
            bundles[(t_u, thr)] = {
                "terms": all_terms_u,
                "n_modeled": len(sel_terms),
                "n_extra_ancestors": len(extra_terms),
                "n_total": len(all_terms_u),
                "y_in": y_in_u,
                "y_cwa": y_cwa_u,
                "y_owa": y_owa_u,
                "weights": weights_u,
                "observed_mask": obs_mask_u,
                "dag": dag_u,
            }
    return bundles


def evaluate_single_method(
    method: str,
    bundles: dict[tuple[str, float], dict[str, Any]],
    evaluated_tasks: list[str],
    active_thresholds: list[float],
    min_eval_positives: int,
    n_workers: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    t_m = time.time()
    row: dict[str, Any] = {
        "method": method,
        "description": METHOD_DESCRIPTIONS.get(method, method),
    }
    method_details: dict[str, Any] = {t_u: {"by_threshold": {}} for t_u in evaluated_tasks}
    method_details["AllGO"] = {"by_threshold": {}}
    tpr_rates_all: list[float] = []
    allgo_scores_across_thr: list[float] = []

    _FORK_EVAL_JOBS.clear()
    job_meta: dict[str, tuple[str, float, str, dict[str, Any]]] = {}

    for thr in active_thresholds:
        tag = _fmt_thr_tag(thr)
        allgo_pred_blocks: list[np.ndarray] = []
        allgo_cwa_blocks: list[np.ndarray] = []
        allgo_owa_blocks: list[np.ndarray] = []
        allgo_weight_blocks: list[np.ndarray] = []
        allgo_labels: list[str] = []

        for t_u in evaluated_tasks:
            b = bundles[(t_u, thr)]
            col_key = f"{t_u}_{tag}"
            if b["n_total"] == 0:
                row[col_key] = None
                method_details[t_u]["by_threshold"][tag] = {
                    "threshold": thr,
                    "n_modeled": 0,
                    "n_extra_ancestors": 0,
                    "n_total": 0,
                    "metrics": None,
                }
                continue

            y_reg = apply_hierarchical_method(
                b["y_in"],
                method=method,
                dag=b["dag"],
                observed_mask=b["observed_mask"],
            )
            tpr_viol = compute_tpr_violation_rate(y_reg, b["dag"])
            if thr <= 0.0:
                tpr_rates_all.append(tpr_viol)

            _FORK_EVAL_JOBS[col_key] = (
                y_reg,
                b["terms"],
                b["y_cwa"],
                b["y_owa"],
                b["weights"],
                min_eval_positives,
            )
            job_meta[col_key] = (
                t_u,
                thr,
                tag,
                {
                    "n_modeled": b["n_modeled"],
                    "n_extra_ancestors": b["n_extra_ancestors"],
                    "n_total": b["n_total"],
                    "tpr_violation_pct": round(tpr_viol, 4),
                },
            )

            allgo_pred_blocks.append(y_reg)
            allgo_cwa_blocks.append(b["y_cwa"])
            allgo_owa_blocks.append(b["y_owa"])
            allgo_weight_blocks.append(b["weights"])
            allgo_labels.extend(b["terms"])

        if allgo_pred_blocks:
            ag_key = f"AllGO_{tag}"
            _FORK_EVAL_JOBS[ag_key] = (
                np.concatenate(allgo_pred_blocks, axis=1),
                allgo_labels,
                np.concatenate(allgo_cwa_blocks, axis=1),
                np.concatenate(allgo_owa_blocks, axis=1),
                np.concatenate(allgo_weight_blocks, axis=0),
                min_eval_positives,
            )
            job_meta[ag_key] = ("AllGO", thr, tag, {"n_total": len(allgo_labels)})
        else:
            row[f"AllGO_{tag}"] = None

    eval_results: dict[str, dict[str, Any]] = {}
    job_keys = list(_FORK_EVAL_JOBS.keys())
    if n_workers > 1 and len(job_keys) > 1 and hasattr(os, "fork"):
        ctx = multiprocessing.get_context("fork")
        # Matrices with >= 2,000 columns allocate ~35-85 GB each during 120-threshold float64
        # broadcasting in `custom_statistics.py`. Run smaller subsets first with bounded concurrency
        # (<= 4 workers), then run each >= 2,000-column matrix in its own single forked subprocess
        # so the OS reclaims 100% of peak memory after each large evaluation.
        heavy_keys = [jk for jk in job_keys if len(_FORK_EVAL_JOBS[jk][1]) >= 2000]
        light_keys = [jk for jk in job_keys if jk not in heavy_keys]

        if light_keys:
            light_workers = min(4, n_workers, len(light_keys))
            with ProcessPoolExecutor(max_workers=light_workers, mp_context=ctx) as ex:
                futs = [ex.submit(_run_fork_eval_job, jk) for jk in light_keys]
                for fut in as_completed(futs):
                    jk, m_res = fut.result()
                    eval_results[jk] = m_res
            for jk in light_keys:
                _FORK_EVAL_JOBS.pop(jk, None)
            gc.collect()

        for jk in heavy_keys:
            with ProcessPoolExecutor(max_workers=1, mp_context=ctx) as ex:
                _, m_res = ex.submit(_run_fork_eval_job, jk).result()
                eval_results[jk] = m_res
            _FORK_EVAL_JOBS.pop(jk, None)
            gc.collect()
    else:
        for jk in job_keys:
            _, m_res = _run_fork_eval_job(jk)
            eval_results[jk] = m_res
    _FORK_EVAL_JOBS.clear()

    for jk, (scope, thr, tag, extra_info) in job_meta.items():
        m_res = eval_results[jk]
        ov = m_res.get("Overall Score")
        ov_pct = round(100.0 * float(ov), 3) if (ov is not None and not math.isnan(float(ov))) else None
        row[jk] = ov_pct
        method_details[scope]["by_threshold"][tag] = {
            "threshold": thr,
            **extra_info,
            "metrics": m_res,
        }
        if scope == "AllGO" and ov_pct is not None:
            allgo_scores_across_thr.append(ov_pct)

    row["AllGO_Mean"] = round(float(np.mean(allgo_scores_across_thr)), 3) if allgo_scores_across_thr else None
    row["GO_TPR_Viol_Pct"] = round(float(np.mean(tpr_rates_all)), 4) if tpr_rates_all else 0.0
    row["eval_sec"] = round(time.time() - t_m, 2)
    return row, method_details


def write_benchmark_tables_from_method_dir(
    dest_dir: Path,
    manifest: dict[str, Any],
    active_methods: list[str],
    *,
    is_complete: bool,
) -> tuple[int, Path, Path, Path]:
    """
    Aggregate all completed valid `method_results/{method}.json` matching `manifest['cache_signature']`
    and atomically write TSV, CSV, JSON, and Markdown report tables.
    """
    method_dir = dest_dir / "method_results"
    cache_sig = manifest["cache_signature"]
    evaluated_tasks: list[str] = manifest["evaluated_tasks"]
    active_thresholds: list[float] = [float(x) for x in manifest["thresholds"]]
    subset_counts: dict[str, dict[str, int]] = manifest["subset_term_counts"]

    table_rows: list[dict[str, Any]] = []
    detailed_results: dict[str, Any] = {}

    for m in active_methods:
        p = method_dir / f"{m}.json"
        if not p.is_file():
            continue
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
            if payload.get("cache_signature") != cache_sig:
                continue
            table_rows.append(payload["row"])
            detailed_results[m] = payload["details"]
        except Exception:
            continue

    sorted_rows = sorted(
        table_rows,
        key=lambda r: (
            r["AllGO_Mean"] if r["AllGO_Mean"] is not None else -1.0,
            r.get("AllGO_all") if r.get("AllGO_all") is not None else -1.0,
        ),
        reverse=True,
    )

    ordered_cols = ["method", "AllGO_Mean", "GO_TPR_Viol_Pct"]
    for thr in active_thresholds:
        ordered_cols.append(f"AllGO_{_fmt_thr_tag(thr)}")
    for thr in active_thresholds:
        tag = _fmt_thr_tag(thr)
        for t_u in evaluated_tasks:
            ordered_cols.append(f"{t_u}_{tag}")
    ordered_cols.extend(["eval_sec", "description"])

    tsv_path = dest_dir / "hierarchical_benchmark_table.tsv"
    csv_path = dest_dir / "hierarchical_benchmark_table.csv"
    json_path = dest_dir / "hierarchical_benchmark_details.json"
    md_path = dest_dir / "hierarchical_benchmark_report.md"

    if sorted_rows:
        df_table = pl.DataFrame([{c: r.get(c) for c in ordered_cols} for r in sorted_rows])
        tmp_tsv = tsv_path.with_suffix(".tsv.tmp")
        tmp_csv = csv_path.with_suffix(".csv.tmp")
        df_table.write_csv(tmp_tsv, separator="\t")
        df_table.write_csv(tmp_csv)
        tmp_tsv.replace(tsv_path)
        tmp_csv.replace(csv_path)

    status_str = (
        f"completed ({len(sorted_rows)}/{len(active_methods)} methods)"
        if is_complete and len(sorted_rows) == len(active_methods)
        else f"in_progress ({len(sorted_rows)}/{len(active_methods)} methods)"
    )
    json_payload = {
        "status": status_str,
        "is_complete": bool(is_complete and len(sorted_rows) == len(active_methods)),
        "cache_signature": cache_sig,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "experiment_name": manifest["experiment_name"],
        "experiment_dir": manifest["experiment_dir"],
        "evaluated_tasks": evaluated_tasks,
        "unified_test_preds_files": manifest["unified_test_preds_files"],
        "completed_round3_clusters": manifest["completed_round3_clusters"],
        "completed_round3_modeled_terms": manifest["completed_round3_modeled_terms"],
        "single_column_quality_metric": "OOF Validation Col CWA Score = mean(CWA AUPRC, CWA Fmax, CWA MCC)",
        "thresholds": active_thresholds,
        "subset_term_counts": subset_counts,
        "ranking_table": sorted_rows,
        "details_by_method": detailed_results,
    }
    tmp_json = json_path.with_suffix(".json.tmp")
    tmp_json.write_text(json.dumps(json_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_json.replace(json_path)

    md_lines = [
        f"# Benchmark de Regularização Hierárquica no Grafo GO — `{manifest['experiment_name']}`",
        "",
        f"- **Status:** `{status_str}` | **Atualizado em:** `{json_payload['updated_at']}` (leitura estritamente *read-only* dos clusters concluídos da Rodada 3)",
        "- **Escopo:** apenas tarefas hierárquicas GO (**MF**, **BP**, **CC**; **DeepLoc** excluído).",
        "- **Predições unificadas por tarefa:** `unified_preds/{mf,bp,cc}_unified_test_preds.parquet` (regeneradas automaticamente quando novos clusters concluem).",
        "- **Thresholds globais (mesmo corte mínimo de `Col CWA Score` OOF para todas as tarefas):** "
        + ", ".join(f"`{_fmt_thr_tag(x)}` (≥{int(round(x*100))}%)" for x in active_thresholds),
        "- **Expansão de ancestrais propagáveis:** para cada `(tarefa, threshold)`, todos os ancestrais GO ausentes dos termos selecionados (`ancestrais(S_thr) \\ S_thr`, excluindo raízes triviais) são incluídos com gabarito real (`1`, `0`, `NaN`) das anotações originais (`data/pddb2/go.{mf,bp,cc}.parquet`) e pesos IA de `data/go_ia.tsv`.",
        "- **`AllGO`:** `Overall Score` calculado sobre uma **única tabela concatenada** com todas as colunas GO (`MF + BP + CC`, incluindo ancestrais propagados) em cada threshold.",
        "",
        "## 1. Contagem de Termos por Threshold Global (`preditos + ancestrais_extras = total`)",
        "",
        "| Tarefa | " + " | ".join(f"`{_fmt_thr_tag(thr)}` (≥{int(round(thr*100))}%)" for thr in active_thresholds) + " |",
        "|---|" + "|".join(["---:"] * len(active_thresholds)) + "|",
    ]
    for t_u in evaluated_tasks:
        cells = []
        for thr in active_thresholds:
            c = subset_counts[f"{t_u}_{_fmt_thr_tag(thr)}"]
            cells.append(f"{c['modeled']} + {c['extra_ancestors']} = **{c['total']}**")
        md_lines.append(f"| **{t_u}** | " + " | ".join(cells) + " |")
    allgo_cells = []
    for thr in active_thresholds:
        tag = _fmt_thr_tag(thr)
        m_sum = sum(subset_counts[f"{t_u}_{tag}"]["modeled"] for t_u in evaluated_tasks)
        e_sum = sum(subset_counts[f"{t_u}_{tag}"]["extra_ancestors"] for t_u in evaluated_tasks)
        allgo_cells.append(f"{m_sum} + {e_sum} = **{m_sum + e_sum}**")
    md_lines.append("| **AllGO** | " + " | ".join(allgo_cells) + " |")

    md_lines.extend(
        [
            "",
            "## 2. Tabela Comparativa — Overall Score (%) no Teste (Ordenada por `AllGO_Mean`)",
            "",
        ]
    )
    disp_cols = ["method", "AllGO_Mean", "GO_TPR_Viol_Pct"]
    for thr in active_thresholds:
        disp_cols.append(f"AllGO_{_fmt_thr_tag(thr)}")
    for thr in active_thresholds:
        tag = _fmt_thr_tag(thr)
        for t_u in evaluated_tasks:
            disp_cols.append(f"{t_u}_{tag}")

    md_lines.append("| # | " + " | ".join(disp_cols) + " |")
    md_lines.append("|---:|---|" + "|".join(["---:"] * (len(disp_cols) - 1)) + "|")
    for rank_i, r in enumerate(sorted_rows, start=1):
        vals_fmt = []
        for c in disp_cols:
            v = r.get(c)
            if c == "method":
                vals_fmt.append(f"`{v}`")
            elif v is None:
                vals_fmt.append("—")
            elif c == "GO_TPR_Viol_Pct":
                vals_fmt.append(f"{v:.3f}%")
            else:
                vals_fmt.append(f"{v:.2f}%")
        md_lines.append(f"| {rank_i} | " + " | ".join(vals_fmt) + " |")

    md_lines.extend(
        [
            "",
            "## 3. Descrição dos Métodos Avaliados",
            "",
            "| Método | Descrição |",
            "|---|---|",
        ]
    )
    for r in sorted_rows:
        md_lines.append(f"| `{r['method']}` | {r['description']} |")

    tmp_md = md_path.with_suffix(".md.tmp")
    tmp_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    tmp_md.replace(md_path)

    # Also mirror the Markdown report into `outputs/reports/`
    try:
        reports_dir = PROJECT_ROOT / "outputs" / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        rep_path = reports_dir / f"{dest_dir.name}_hierarchical_regularization.md"
        tmp_rep = rep_path.with_suffix(".md.tmp")
        tmp_rep.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
        tmp_rep.replace(rep_path)
    except Exception:
        pass

    return len(sorted_rows), tsv_path, md_path, json_path


def run_worker_method(
    dest_dir: Path,
    method: str,
    active_methods: list[str],
) -> Path:
    """Stage 2 (runs inside its own Slurm CPU job): evaluate ONE method and write `method_results/{method}.json`."""
    manifest_path = dest_dir / "prepared_eval_cache" / "eval_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing prepared cache manifest: {manifest_path}. Run --prepare-only first.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    t_load = time.time()
    bundles = _load_bundles_from_cache(dest_dir, manifest)
    n_workers = max(1, min(16, int(os.environ.get("SLURM_CPUS_PER_TASK") or os.cpu_count() or 1)))
    print(
        f"[worker:{method}] Loaded cache ({manifest['cache_signature']}) in {time.time() - t_load:.1f}s; "
        f"evaluating with {n_workers} CPU workers ..."
    )
    row, details = evaluate_single_method(
        method=method,
        bundles=bundles,
        evaluated_tasks=manifest["evaluated_tasks"],
        active_thresholds=[float(x) for x in manifest["thresholds"]],
        min_eval_positives=int(manifest["min_eval_positives"]),
        n_workers=n_workers,
    )
    method_dir = dest_dir / "method_results"
    method_dir.mkdir(parents=True, exist_ok=True)
    out_p = method_dir / f"{method}.json"
    tmp_p = out_p.with_suffix(".json.tmp")
    tmp_p.write_text(
        json.dumps(
            {
                "cache_signature": manifest["cache_signature"],
                "completed_at": datetime.now().isoformat(timespec="seconds"),
                "method": method,
                "row": row,
                "details": details,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    tmp_p.replace(out_p)
    thr_log = " | ".join(
        f"AllGO_{_fmt_thr_tag(float(thr))}={row.get(f'AllGO_{_fmt_thr_tag(float(thr))}')}"
        for thr in manifest["thresholds"]
    )
    print(
        f"[worker:{method}] DONE: AllGO_Mean={row['AllGO_Mean']}% | {thr_log} | "
        f"TPR_viol(all)={row['GO_TPR_Viol_Pct']:.3f}% ({row['eval_sec']:.1f}s) -> {out_p}"
    )
    return out_p


def _squeue_active_jobs(job_ids: list[str]) -> dict[str, str]:
    if not job_ids:
        return {}
    res = subprocess.run(
        ["squeue", "-h", "-j", ",".join(job_ids), "-o", "%i %T"],
        capture_output=True,
        text=True,
    )
    active: dict[str, str] = {}
    for line in res.stdout.splitlines():
        parts = line.strip().split()
        if len(parts) >= 2:
            active[parts[0]] = parts[1]
    return active


def _squeue_user_jobs_by_name() -> dict[str, str]:
    user = os.environ.get("USER") or ""
    cmd = ["squeue", "-h", "-o", "%i %j"]
    if user:
        cmd[1:1] = ["-u", user]
    res = subprocess.run(cmd, capture_output=True, text=True)
    by_name: dict[str, str] = {}
    for line in res.stdout.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2:
            by_name[parts[1].strip()] = parts[0].strip()
    return by_name


def run_slurm_parallel_orchestrator(
    exp_dir: Path,
    *,
    data_dir: Path,
    prepared_targets_root: Path,
    out_dir: Path | None,
    methods: list[str],
    thresholds: list[float],
    min_eval_positives: int,
    force_rebuild_unified: bool,
    worker_cpus: int,
    worker_mem: str,
    worker_time: str,
    poll_sec: int,
) -> tuple[Path, Path, Path]:
    """
    Stage 3 (lightweight login-node orchestrator — zero heavy compute):
      1. Submits a fast CPU prep job (`--prepare-only --wait`) to build unified preds & ancestor cache.
      2. Submits 1 Slurm CPU job per pending method in parallel (all 9 methods run simultaneously!).
      3. Polls every `poll_sec` seconds; whenever any method finishes, atomically updates the
         partial result tables (`hierarchical_benchmark_table.{tsv,csv}`, `hierarchical_benchmark_report.md`,
         `hierarchical_benchmark_details.json`), and exits once all methods finish!
    """
    exp_dir = Path(exp_dir).resolve()
    exp_cfg = json.loads((exp_dir / "experiment_config.json").read_text(encoding="utf-8"))
    exp_name = str(exp_cfg.get("experiment_name") or exp_dir.name)
    dest_dir = (
        Path(out_dir).resolve()
        if out_dir is not None
        else (PROJECT_ROOT / "outputs" / "hierarchical_regularization" / exp_name)
    )
    dest_dir.mkdir(parents=True, exist_ok=True)
    cpu_runner = BIN_DIR / "npad_cpu_runner.py"
    eval_script = Path(__file__).resolve()
    thr_args = [str(x) for x in thresholds]

    # Step 1: Run Stage 1 (--prepare-only) on an NPAD CPU node and wait for it
    prep_cmd = [
        sys.executable,
        "-u",
        str(cpu_runner),
        "--cpus",
        "4",
        "--mem",
        "16G",
        "--time",
        "00:20:00",
        "--job-name",
        "pprism_hr_prep",
        "--wait",
        "--",
        "python",
        "-u",
        str(eval_script),
        "--prepare-only",
        "--experiment-dir",
        str(exp_dir),
        "--data-dir",
        str(data_dir.resolve()),
        "--prepared-targets-root",
        str(prepared_targets_root.resolve()),
        "--out-dir",
        str(dest_dir),
        "--min-eval-positives",
        str(min_eval_positives),
        "--thresholds",
        *thr_args,
    ]
    if force_rebuild_unified:
        prep_cmd.append("--force-rebuild-unified")

    print("=== [Orchestrator] Step 1/3: Running preparation job on NPAD CPU node ===")
    prep_res = subprocess.run(prep_cmd)
    if prep_res.returncode != 0:
        raise RuntimeError(f"Preparation job failed with exit code {prep_res.returncode}")

    manifest_path = dest_dir / "prepared_eval_cache" / "eval_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cache_sig = manifest["cache_signature"]
    method_dir = dest_dir / "method_results"
    method_dir.mkdir(parents=True, exist_ok=True)

    # Step 2: Submit 1 Slurm CPU job per pending method in parallel
    submitted: dict[str, str] = {}
    already_done: set[str] = set()
    for m in methods:
        mp = method_dir / f"{m}.json"
        if mp.is_file():
            try:
                if json.loads(mp.read_text(encoding="utf-8")).get("cache_signature") == cache_sig:
                    already_done.add(m)
                    continue
            except Exception:
                pass

    print(
        f"\n=== [Orchestrator] Step 2/3: Submitting {len(methods) - len(already_done)} parallel Slurm method job(s) "
        f"(already done: {len(already_done)}) ==="
    )
    live_by_name = _squeue_user_jobs_by_name()

    def _submit_one_method(m_name: str) -> str:
        short_m = m_name[:12]
        sub_cmd = [
            sys.executable,
            "-u",
            str(cpu_runner),
            "--cpus",
            str(worker_cpus),
            "--mem",
            worker_mem,
            "--time",
            worker_time,
            "--job-name",
            f"pprism_hr_{short_m}",
            "--",
            "python",
            "-u",
            str(eval_script),
            "--worker-method",
            m_name,
            "--out-dir",
            str(dest_dir),
            "--methods",
            *methods,
        ]
        res = subprocess.run(sub_cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print(res.stdout)
            print(res.stderr, file=sys.stderr)
            raise RuntimeError(f"Failed to submit worker job for method '{m_name}'")
        match = re.search(r"Submitted batch job\s+(\d+)", res.stdout)
        if not match:
            print(res.stdout)
            raise RuntimeError(f"Could not parse Slurm Job ID for method '{m_name}'")
        jid = match.group(1)
        part_m = re.search(r"Selected least-used CPU partition:\s+'([^']+)'", res.stdout)
        part_str = part_m.group(1) if part_m else "?"
        print(
            f"  [submitted] {m_name:<23} -> Slurm job {jid} "
            f"(partition={part_str}, cpus={worker_cpus}, mem={worker_mem}, time={worker_time})"
        )
        return jid

    adopted_legacy: set[str] = set()
    for m in methods:
        if m in already_done:
            print(f"  [skip] {m} already completed for cache {cache_sig}")
            continue
        jname = f"pprism_hr_{m[:12]}"
        if jname in live_by_name:
            jid = live_by_name[jname]
            submitted[m] = jid
            adopted_legacy.add(m)
            print(f"  [adopted ] {m:<23} -> existing running Slurm job {jid}")
            continue
        submitted[m] = _submit_one_method(m)

    # Step 3: Poll until all methods finish; update partial tables as EACH method completes!
    print(f"\n=== [Orchestrator] Step 3/3: Monitoring {len(submitted)} parallel Slurm job(s) (poll={poll_sec}s) ===")
    seen_done = set(already_done)
    retried_once: set[str] = set()
    if seen_done:
        write_benchmark_tables_from_method_dir(dest_dir, manifest, methods, is_complete=len(seen_done) == len(methods))

    while len(seen_done) < len(methods):
        newly_done: list[str] = []
        for m in methods:
            if m in seen_done:
                continue
            mp = method_dir / f"{m}.json"
            if mp.is_file():
                try:
                    if json.loads(mp.read_text(encoding="utf-8")).get("cache_signature") == cache_sig:
                        newly_done.append(m)
                except Exception:
                    pass

        if newly_done:
            seen_done.update(newly_done)
            is_all = len(seen_done) == len(methods)
            n_done, tsv_p, md_p, json_p = write_benchmark_tables_from_method_dir(
                dest_dir, manifest, methods, is_complete=is_all
            )
            for m in newly_done:
                r = json.loads((method_dir / f"{m}.json").read_text(encoding="utf-8"))["row"]
                print(
                    f"  [done {n_done}/{len(methods)}] {m:<23} | AllGO_Mean={r['AllGO_Mean']}% | "
                    f"AllGO_all={r.get('AllGO_all')}% | TPR_viol={r['GO_TPR_Viol_Pct']:.3f}% [tables updated]"
                )
            if is_all:
                print(f"\nAll {len(methods)}/{len(methods)} methods completed!")
                print(f"  TSV  -> {tsv_p}")
                print(f"  MD   -> {md_p}")
                print(f"  JSON -> {json_p}")
                return tsv_p, md_p, json_p

        active_squeue = _squeue_active_jobs(list(submitted.values()))
        # If an adopted pre-existing job exited without writing results (e.g. OOM on older limits), retry once
        for m, jid in list(submitted.items()):
            if m in seen_done or jid in active_squeue:
                continue
            mp = method_dir / f"{m}.json"
            has_valid = False
            if mp.is_file():
                try:
                    has_valid = json.loads(mp.read_text(encoding="utf-8")).get("cache_signature") == cache_sig
                except Exception:
                    has_valid = False
            if not has_valid and m in adopted_legacy and m not in retried_once:
                retried_once.add(m)
                print(f"  [retry] Adopted job {jid} for '{m}' exited without results; resubmitting with updated limits ...")
                new_jid = _submit_one_method(m)
                submitted[m] = new_jid
                active_squeue[new_jid] = "PENDING"

        if not active_squeue:
            # Give filesystem 2s to settle and check once more
            time.sleep(2)
            for m in methods:
                if m not in seen_done and (method_dir / f"{m}.json").is_file():
                    try:
                        if json.loads((method_dir / f"{m}.json").read_text(encoding="utf-8")).get("cache_signature") == cache_sig:
                            seen_done.add(m)
                    except Exception:
                        pass
            break
        time.sleep(poll_sec)

    n_done, tsv_p, md_p, json_p = write_benchmark_tables_from_method_dir(
        dest_dir, manifest, methods, is_complete=(len(seen_done) == len(methods))
    )
    missing = [m for m in methods if m not in seen_done]
    if missing:
        raise RuntimeError(
            f"All Slurm jobs exited, but {len(missing)} method(s) did not produce results: {missing}. "
            f"Check logs/pprism_hr_* for details."
        )
    print(f"\nAll {n_done}/{len(methods)} methods completed!")
    print(f"  TSV  -> {tsv_p}")
    print(f"  MD   -> {md_p}")
    print(f"  JSON -> {json_p}")
    return tsv_p, md_p, json_p


def run_hierarchical_benchmark_sequential(
    exp_dir: Path,
    *,
    data_dir: Path = PROJECT_ROOT / "data",
    prepared_targets_root: Path = PROJECT_ROOT / "outputs" / "prepared_targets",
    out_dir: Path | None = None,
    methods: list[str] | None = None,
    thresholds: list[float] | None = None,
    min_eval_positives: int = 5,
    force_rebuild_unified: bool = False,
) -> tuple[Path, Path, Path]:
    dest_dir, manifest = prepare_evaluation_cache(
        exp_dir=exp_dir,
        data_dir=data_dir,
        prepared_targets_root=prepared_targets_root,
        out_dir=out_dir,
        thresholds=thresholds,
        min_eval_positives=min_eval_positives,
        force_rebuild_unified=force_rebuild_unified,
    )
    active_methods = list(methods or DEFAULT_BENCHMARK_METHODS)
    for m in active_methods:
        run_worker_method(dest_dir, m, active_methods)
        write_benchmark_tables_from_method_dir(
            dest_dir, manifest, active_methods, is_complete=(m == active_methods[-1])
        )
    _, tsv_p, md_p, json_p = write_benchmark_tables_from_method_dir(
        dest_dir, manifest, active_methods, is_complete=True
    )
    return tsv_p, md_p, json_p


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate pure GO hierarchical regularization methods on unified per-task Round 3 test predictions (MF, BP, CC + propagated ancestors + AllGO).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--experiment-dir",
        type=Path,
        default=None,
        help="Phase 2 experiment directory (defaults to the latest Phase 2 experiment with Round 3 predictions).",
    )
    parser.add_argument("--experiments-root", type=Path, default=PROJECT_ROOT / "outputs" / "experiments")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--prepared-targets-root", type=Path, default=PROJECT_ROOT / "outputs" / "prepared_targets")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory (defaults to outputs/hierarchical_regularization/<exp_name>).",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=list(PURE_HIERARCHICAL_METHODS),
        default=list(DEFAULT_BENCHMARK_METHODS),
    )
    parser.add_argument(
        "--thresholds",
        nargs="+",
        type=float,
        default=list(DEFAULT_GLOBAL_THRESHOLDS),
        help="Global minimum single-column OOF CWA quality thresholds across all tasks (0.0 = all + min 50% and min 70%).",
    )
    parser.add_argument("--min-eval-positives", type=int, default=5)
    parser.add_argument("--force-rebuild-unified", action="store_true")

    # Parallel Slurm orchestration & worker modes
    parser.add_argument(
        "--slurm-parallel",
        action="store_true",
        help="Run prep once on a CPU node, then submit 1 Slurm CPU job per method in parallel and aggregate tables live.",
    )
    parser.add_argument("--prepare-only", action="store_true", help="Internal Stage 1: build unified preds + ancestor cache only.")
    parser.add_argument("--worker-method", type=str, default=None, help="Internal Stage 2: evaluate a single method from prepared cache.")
    parser.add_argument("--worker-cpus", type=int, default=8)
    parser.add_argument("--worker-mem", type=str, default="160G")
    parser.add_argument("--worker-time", type=str, default="01:30:00")
    parser.add_argument("--poll-sec", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.worker_method:
        if args.out_dir is None:
            raise ValueError("--out-dir is required with --worker-method")
        run_worker_method(args.out_dir.resolve(), args.worker_method, list(args.methods))
        return

    exp_dir = args.experiment_dir or find_latest_phase2_experiment(args.experiments_root)

    if args.prepare_only:
        prepare_evaluation_cache(
            exp_dir=exp_dir,
            data_dir=args.data_dir,
            prepared_targets_root=args.prepared_targets_root,
            out_dir=args.out_dir,
            thresholds=args.thresholds,
            min_eval_positives=args.min_eval_positives,
            force_rebuild_unified=args.force_rebuild_unified,
        )
        return

    if args.slurm_parallel:
        run_slurm_parallel_orchestrator(
            exp_dir=exp_dir,
            data_dir=args.data_dir,
            prepared_targets_root=args.prepared_targets_root,
            out_dir=args.out_dir,
            methods=list(args.methods),
            thresholds=list(args.thresholds),
            min_eval_positives=args.min_eval_positives,
            force_rebuild_unified=args.force_rebuild_unified,
            worker_cpus=args.worker_cpus,
            worker_mem=args.worker_mem,
            worker_time=args.worker_time,
            poll_sec=args.poll_sec,
        )
        return

    run_hierarchical_benchmark_sequential(
        exp_dir=exp_dir,
        data_dir=args.data_dir,
        prepared_targets_root=args.prepared_targets_root,
        out_dir=args.out_dir,
        methods=list(args.methods),
        thresholds=list(args.thresholds),
        min_eval_positives=args.min_eval_positives,
        force_rebuild_unified=args.force_rebuild_unified,
    )


if __name__ == "__main__":
    main()
