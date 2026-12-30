"""
Stage 2 Multi-Relational & Integrative Hierarchical GO Regularization Benchmark Suite.

Executes and audits all experimental hypotheses in `knowledgebase/hierarchical_prop.md` Section 6:
  - `prepare` : Builds leak-free OOF & Test Stage-2 cache (supports Section 6.7 category sampling:
                Top 1200 MF, Top 1800 BP, Top 700 CC ranked by leak-free Raw OOF Overall Score
                + all missing intra-ontology ancestors, as well as `--universe full`), audits
                `go-basic.obo` vs `go.obo` + `uniprotkb_sl2go`, and writes `00_graph_audit_and_universe.md`.
  - `run`     : Runs modular hypothesis suites (`hp1`, `hp2`, `hp3`, `hp4`, `synergy`) either
                via parallel NPAD Slurm CPU worker batches (`--slurm-parallel`) or locally on a
                compute node, writing incremental partial TSV/CSV/JSON/MD tables after EVERY
                completed batch and mirroring master progress to `outputs/reports/`.

Strict Zero-Leakage Guarantee:
  - Category ranking for Section 6.7 (`Top 1200 MF / 1800 BP / 700 CC`) uses ONLY Raw 5-fold
    Validation OOF Overall Score (`0.5 * (OWA + CWA)` with cluster OOF placeholders).
  - Per-term quality weights `q_i` in HP3 use ONLY 5-fold Validation OOF predictions.
  - DeepLoc -> GO-CC probability calibrators (`Isotonic`, `Platt`) in HP4 are fit ONLY on
    5-fold Validation OOF (`144,491` proteins).
  - Continuous weight optimization (`W_opt` in HP2, plus OOF model selection in HP3/HP4)
    optimizes strictly on the Validation OOF tuning fold (`fold_0`, `~28,900` proteins,
    100% disjoint from the chronological Test set) and evaluates the frozen winner ONCE on Test.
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

# Prevent thread oversubscription inside ProcessPoolExecutor workers on multi-core Slurm nodes
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["POLARS_MAX_THREADS"] = "2"

import numpy as np
import obonet
import polars as pl
from sklearn.metrics import average_precision_score

BIN_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BIN_DIR.parent
if str(BIN_DIR) not in sys.path:
    sys.path.insert(0, str(BIN_DIR))

from proteo_prism.gene_ontology import (
    create_ontology_dictionaries,
    create_ontology_dictionaries_full,
)
from proteo_prism.hierarchical_regularization import (
    compute_per_column_oof_quality,
    get_missing_ancestor_terms,
)
from proteo_prism.multirel_regularization import (
    ALL_VALID_RELATIONS,
    BACKBONE_RELATIONS,
    CANONICAL_WEIGHT_PROFILES,
    DEEPLOC_MAPPING_VARIANTS,
    REGULATES_ALL_RELATIONS,
    SPATIAL_RELATIONS,
    TEMPORAL_RELATIONS,
    MultiRelDAGIndex,
    apply_deeploc_cc_anchoring,
    apply_stage1_intra_regularization,
    apply_stage2_multirel_regularization,
    audit_relation_subset_acyclicity,
    build_multirel_dag_index,
    compute_strict_tpr_violation_pct,
    evaluate_predictions_filtered_fast,
    fit_deeploc_to_cc_oof_calibrators,
    make_asymmetric_down_weights,
    make_weight_profile,
    weighted_max_up,
    weighted_min_down,
)
from proteo_prism.per_term_evaluation import (
    compute_per_column_metrics_matrix,
    resolve_class_scores_with_cluster_placeholders,
)
from proteo_prism.phase1_data import load_go_ia_dict
from proteo_prism.prepared_datasets import (
    _build_matrices_from_expanded,
    _expand_ontology_annotations_once,
    load_semi_ready_go_targets,
)

GO_TASKS: tuple[str, ...] = ("MF", "BP", "CC")
DEFAULT_THRESHOLDS: tuple[float, ...] = (0.0, 0.50, 0.70)
SEC67_TOP_COUNTS: dict[str, int] = {"MF": 1200, "BP": 1800, "CC": 700}

_FORK_METRIC_JOBS: dict[str, tuple[np.ndarray, list[str], np.ndarray, np.ndarray, np.ndarray, int]] = {}


def _eval_fork_metric_key(job_key: str) -> tuple[str, dict[str, Any]]:
    yp, lbls, yc, yo, w, min_pos = _FORK_METRIC_JOBS[job_key]
    res = evaluate_predictions_filtered_fast(
        y_pred=yp,
        labels=lbls,
        y_eval_cafa=yc,
        y_eval_owa=yo,
        weights=w,
        min_positives=min_pos,
    )
    return job_key, res


def _fmt_thr_tag(thr: float) -> str:
    return "all" if thr <= 0.0 else f"min{int(round(thr * 100)):02d}"


def _extract_array_col(df: pl.DataFrame, col_name: str) -> np.ndarray:
    s = df[col_name]
    if isinstance(s.dtype, pl.Array):
        return np.ascontiguousarray(s.to_numpy(), dtype=np.float32)
    return np.ascontiguousarray(np.stack(s.to_list()), dtype=np.float32)


def _discover_completed_round3_clusters(exp_dir: Path, exp_cfg: dict[str, Any]) -> dict[str, list[str]]:
    preds_dir = exp_dir / "predictions"
    val_dir = exp_dir / "validation_metrics"
    round_sels = exp_cfg.get("round_selections_by_task") or {}
    completed: dict[str, list[str]] = {}
    for t_u in GO_TASKS:
        r3_cids = [str(c) for c in (round_sels.get(t_u) or {}).get("round3_cluster_ids", [])]
        ready = [
            cid
            for cid in r3_cids
            if (val_dir / f"{cid}_cluster_summary.json").is_file()
            and (preds_dir / f"{cid}_test_preds.parquet").is_file()
            and (preds_dir / f"{cid}_val_preds.parquet").is_file()
        ]
        completed[t_u] = ready
    return completed


def _process_single_cluster_for_prep(args_tuple: tuple[Any, ...]) -> dict[str, Any]:
    """
    Parallel per-cluster worker for `prepare_stage2_cache`:
      - Reads Test & 5-fold OOF predictions + targets for `cid`.
      - Reads precomputed `validation_oof` from `validation_metrics/{cid}_cluster_summary.json`
        (eliminating redundant 120-threshold full-cluster OOF recomputation!).
      - Computes `compute_per_column_oof_quality` (exact Stage-1 global threshold metric) AND
        fast NaN-sliced OWA per-column OOF metrics (`vm = ~np.isnan(y_owa[:, j])`, ~50x faster
        than dense 3D broadcasting over 95%-NaN OWA rows!).
    """
    (
        cid,
        go_targets_base_str,
        preds_dir_str,
        val_dir_str,
        n_splits,
        oof_tune_fold,
        min_eval_positives,
        anchor_cc_set,
        is_cc,
    ) = args_tuple
    t_dir = Path(go_targets_base_str) / cid
    preds_dir = Path(preds_dir_str)
    val_dir = Path(val_dir_str)

    meta = json.loads((t_dir / "meta.json").read_text(encoding="utf-8"))
    c_terms = [str(x) for x in meta["terms"]]
    c_weights = np.array(meta["weights"], dtype=np.float64)

    cl_summary = json.loads((val_dir / f"{cid}_cluster_summary.json").read_text(encoding="utf-8"))
    ts = cl_summary.get("task_stats") or {}
    cl_oof = ts.get("oof_validation_combined") or ts.get("validation_oof") or {}

    df_te = pl.read_parquet(preds_dir / f"{cid}_test_preds.parquet", columns=["id", "ensemble_mean"])
    te_ids = df_te["id"].to_list()
    y_te_p = _extract_array_col(df_te, "ensemble_mean")
    _, y_te_cwa, y_te_owa, _ = load_semi_ready_go_targets(
        t_dir / "test_targets.parquet", expected_ids=te_ids
    )

    df_va = pl.read_parquet(preds_dir / f"{cid}_val_preds.parquet", columns=["id", "val_split_id", "oof_pred"])
    va_p_by_k: dict[int, np.ndarray] = {}
    va_c_by_k: dict[int, np.ndarray] = {}
    va_o_by_k: dict[int, np.ndarray] = {}
    ids_by_k: dict[int, list[str]] = {}

    for k in range(n_splits):
        sub_k = df_va.filter(pl.col("val_split_id") == k)
        va_ids_k = sub_k["id"].to_list()
        va_p_k = _extract_array_col(sub_k, "oof_pred")
        tgt_ids_k, cwa_k, owa_k, _ = load_semi_ready_go_targets(t_dir / f"fold_{k}_val_targets.parquet")
        if va_ids_k != tgt_ids_k:
            pos_map = {pid: idx for idx, pid in enumerate(va_ids_k)}
            va_p_k = va_p_k[[pos_map[pid] for pid in tgt_ids_k]]
        ids_by_k[k] = tgt_ids_k
        va_p_by_k[k] = va_p_k
        va_c_by_k[k] = cwa_k
        va_o_by_k[k] = owa_k

    y_oof_p = np.concatenate([va_p_by_k[k] for k in range(n_splits)], axis=0)
    y_oof_c = np.concatenate([va_c_by_k[k] for k in range(n_splits)], axis=0)
    y_oof_o = np.concatenate([va_o_by_k[k] for k in range(n_splits)], axis=0)

    oof_q = compute_per_column_oof_quality(
        y_pred_oof=y_oof_p,
        y_true_cwa=y_oof_c,
        y_true_owa=y_oof_o,
        is_deeploc=False,
        min_positives=min_eval_positives,
    )

    ths_120 = np.linspace(0.0, 1.0, 120, dtype=np.float32)[None, :]
    ths_100 = np.linspace(0.01, 0.99, 100, dtype=np.float32)[None, :]

    oof_raw_overall: list[float] = []
    oof_raw_owa: list[float] = []
    oof_raw_cwa: list[float] = []

    for j in range(len(c_terms)):
        q_c = float(oof_q["quality_score"][j])
        raw_col_d: dict[str, Any] = {}
        if not math.isnan(q_c):
            raw_col_d["CWA Score"] = q_c
            raw_col_d["CWA AUPRC"] = float(oof_q["cwa_auprc"][j])
            raw_col_d["CWA Fmax"] = float(oof_q["cwa_fmax"][j])
            raw_col_d["CWA MCC"] = float(oof_q["cwa_mcc"][j])

        # Fast NaN-masked OWA evaluation strictly on valid non-NaN rows of column j
        vm = ~np.isnan(y_oof_o[:, j])
        if int(np.sum(vm)) >= min_eval_positives + 1:
            yo_v = y_oof_o[vm, j]
            yp_v = y_oof_p[vm, j]
            pos_v = yo_v >= 0.5
            n_pos = int(np.sum(pos_v))
            n_neg = int(len(yo_v) - n_pos)
            if n_pos >= min_eval_positives and n_neg >= 1:
                o_ap = float(average_precision_score(pos_v.astype(np.int32), yp_v))

                # OWA MCC across 120 thresholds
                pb120 = yp_v[:, None] > ths_120
                tp120 = np.sum(pb120 & pos_v[:, None], axis=0, dtype=np.float64)
                fp120 = np.sum(pb120 & (~pos_v[:, None]), axis=0, dtype=np.float64)
                fn120 = float(n_pos) - tp120
                tn120 = float(n_neg) - fp120
                den = np.sqrt((tp120 + fp120) * (tp120 + fn120) * (tn120 + fp120) * (tn120 + fn120))
                mcc_v = np.divide(tp120 * tn120 - fp120 * fn120, den, out=np.zeros_like(den), where=den > 0)
                o_mcc = float(np.max(mcc_v))

                # OWA Fmax across 100 thresholds (strict == 1.0)
                spos_v = yo_v == 1.0
                n_spos = int(np.sum(spos_v))
                if n_spos > 0:
                    pb100 = yp_v[:, None] > ths_100
                    tp100 = np.sum(pb100 & spos_v[:, None], axis=0, dtype=np.float64)
                    fp100 = np.sum(pb100 & (~spos_v[:, None]), axis=0, dtype=np.float64)
                    fn100 = float(n_spos) - tp100
                    fden = 2.0 * tp100 + fp100 + fn100
                    f1_v = np.divide(2.0 * tp100, fden, out=np.zeros_like(fden), where=fden > 0)
                    o_fm = float(np.max(f1_v))
                else:
                    o_fm = 0.0

                raw_col_d["OWA AUPRC"] = o_ap
                raw_col_d["OWA MCC"] = o_mcc
                raw_col_d["OWA Fmax"] = o_fm
                raw_col_d["OWA Score"] = (o_mcc + o_ap + o_fm) / 3.0

        resolved = resolve_class_scores_with_cluster_placeholders(
            raw_test_col=None,
            raw_oof_col=raw_col_d,
            cluster_test_metrics=None,
            cluster_oof_metrics=cl_oof,
        )
        oof_raw_overall.append(float(resolved["Overall Score"]))
        oof_raw_owa.append(float(resolved["OWA Score"]))
        oof_raw_cwa.append(float(resolved["CWA Score"]))

    anchor_cols: dict[str, tuple[dict[int, list[str]], dict[int, np.ndarray]]] = {}
    if is_cc:
        for j_c, g_term in enumerate(c_terms):
            if g_term in anchor_cc_set:
                anchor_cols[g_term] = (ids_by_k, {k: va_c_by_k[k][:, j_c].copy() for k in range(n_splits)})

    return {
        "cid": cid,
        "terms": c_terms,
        "weights": c_weights,
        "te_ids": te_ids,
        "y_te_p": y_te_p,
        "y_te_cwa": y_te_cwa,
        "y_te_owa": y_te_owa,
        "tune_ids": ids_by_k[oof_tune_fold],
        "y_tune_p": va_p_by_k[oof_tune_fold],
        "y_tune_cwa": va_c_by_k[oof_tune_fold],
        "y_tune_owa": va_o_by_k[oof_tune_fold],
        "ids_by_k": ids_by_k if is_cc else {},
        "oof_cwa_quality": oof_q["quality_score"],
        "oof_raw_overall": np.array(oof_raw_overall, dtype=np.float64),
        "oof_raw_owa": np.array(oof_raw_owa, dtype=np.float64),
        "oof_raw_cwa": np.array(oof_raw_cwa, dtype=np.float64),
        "anchor_cols": anchor_cols,
    }


def prepare_stage2_cache(
    exp_dir: Path,
    out_dir: Path,
    *,
    data_dir: Path = PROJECT_ROOT / "data",
    prepared_targets_root: Path = PROJECT_ROOT / "outputs" / "prepared_targets",
    universe_mode: str = "both",
    thresholds: list[float] | None = None,
    min_eval_positives: int = 5,
    oof_tune_fold: int = 0,
    force_rebuild: bool = False,
) -> dict[str, tuple[Path, dict[str, Any]]]:
    """
    Parallel single-pass Stage 2 cache builder (`sec67`, `full`, or `both`):
      - Loads all completed Round 3 clusters ONCE in parallel across `SLURM_CPUS_PER_TASK` workers.
      - Expands GO annotations ONCE per ontology and materializes `prepared_cache_sec67/`
        and/or `prepared_cache_full/` in ~2-3 minutes total!
    """
    t0 = time.time()
    exp_dir = Path(exp_dir).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    modes_to_build = ["sec67", "full"] if universe_mode == "both" else [universe_mode]

    exp_cfg = json.loads((exp_dir / "experiment_config.json").read_text(encoding="utf-8"))
    exp_name = str(exp_cfg.get("experiment_name") or exp_dir.name)
    split_name = str(exp_cfg["split_name"])
    clustering_name = str(exp_cfg["clustering_name"])
    n_splits = len(exp_cfg.get("full_active_splits") or [0, 1, 2, 3, 4])
    active_thresholds = sorted(set(float(x) for x in (thresholds or list(DEFAULT_THRESHOLDS))))
    completed = _discover_completed_round3_clusters(exp_dir, exp_cfg)

    sigs_by_mode: dict[str, str] = {}
    ready_out: dict[str, tuple[Path, dict[str, Any]]] = {}
    modes_needed: list[str] = []

    for um in modes_to_build:
        sig_blob = json.dumps(
            {
                "exp_name": exp_name,
                "completed": completed,
                "universe_mode": um,
                "thresholds": active_thresholds,
                "min_eval_positives": min_eval_positives,
                "oof_tune_fold": oof_tune_fold,
            },
            sort_keys=True,
        ).encode("utf-8")
        sig = hashlib.sha256(sig_blob).hexdigest()[:16]
        sigs_by_mode[um] = sig
        c_dir = out_dir / f"prepared_cache_{um}"
        m_path = c_dir / "stage2_manifest.json"
        if not force_rebuild and m_path.is_file():
            try:
                ex = json.loads(m_path.read_text(encoding="utf-8"))
                if ex.get("cache_signature") == sig:
                    print(f"[cache hit] Reusing Stage 2 ({um}) cache {sig} at {c_dir}")
                    ready_out[um] = (c_dir, ex)
                    continue
            except Exception:
                pass
        modes_needed.append(um)

    if not modes_needed:
        return ready_out

    n_workers = max(1, min(24, int(os.environ.get("SLURM_CPUS_PER_TASK") or os.cpu_count() or 1)))
    print(f"=== Building Stage 2 Multi-Relational Cache ({modes_needed}) with {n_workers} parallel workers ===")
    print(f"  Source experiment : {exp_dir}")
    print(f"  Completed R3      : { {t: len(v) for t, v in completed.items()} }")

    go_targets_base = prepared_targets_root / split_name / clustering_name
    dl_targets_dir = prepared_targets_root / split_name / "deeploc"
    preds_dir = exp_dir / "predictions"
    val_dir = exp_dir / "validation_metrics"
    pddb2_dir = data_dir / "pddb2"
    gobasic_path = data_dir / "go-basic.obo"
    go_obo_path = data_dir / "go.obo"
    go_ia_dict = load_go_ia_dict(data_dir / "go_ia.tsv")

    all_anchor_cc_set = {
        e["go_id"]
        for entries in DEEPLOC_MAPPING_VARIANTS.values()
        for e in entries
    }

    test_ids_ref: list[str] | None = None
    oof_fold_ids_ref: list[str] | None = None
    oof_full_ids_by_fold: dict[int, list[str]] = {}
    cc_full_oof_anchor_cols: dict[str, np.ndarray] = {}
    raw_full_by_task: dict[str, dict[str, Any]] = {}

    for t_u in GO_TASKS:
        t_start = time.time()
        cids = completed[t_u]
        worker_args = [
            (
                cid,
                str(go_targets_base),
                str(preds_dir),
                str(val_dir),
                n_splits,
                oof_tune_fold,
                min_eval_positives,
                all_anchor_cc_set,
                t_u == "CC",
            )
            for cid in cids
        ]
        results_by_cid: dict[str, dict[str, Any]] = {}
        with ProcessPoolExecutor(max_workers=min(n_workers, max(1, len(cids)))) as ex:
            futs = [ex.submit(_process_single_cluster_for_prep, wa) for wa in worker_args]
            for fut in as_completed(futs):
                res = fut.result()
                results_by_cid[res["cid"]] = res

        ordered_res = [results_by_cid[cid] for cid in cids]
        terms_all: list[str] = []
        weights_all: list[np.ndarray] = []
        te_pred_blocks: list[np.ndarray] = []
        te_cwa_blocks: list[np.ndarray] = []
        te_owa_blocks: list[np.ndarray] = []
        oof_fold_pred_blocks: list[np.ndarray] = []
        oof_fold_cwa_blocks: list[np.ndarray] = []
        oof_fold_owa_blocks: list[np.ndarray] = []
        q_cwa_blocks: list[np.ndarray] = []
        q_ov_blocks: list[np.ndarray] = []
        q_owa_blocks: list[np.ndarray] = []
        q_cwas_blocks: list[np.ndarray] = []

        for r in ordered_res:
            if test_ids_ref is None:
                test_ids_ref = r["te_ids"]
            elif r["te_ids"] != test_ids_ref:
                raise ValueError(f"Test ID mismatch in {r['cid']}")

            if oof_fold_ids_ref is None:
                oof_fold_ids_ref = r["tune_ids"]
            tune_p, tune_c, tune_o = r["y_tune_p"], r["y_tune_cwa"], r["y_tune_owa"]
            if r["tune_ids"] != oof_fold_ids_ref:
                pm = {pid: i for i, pid in enumerate(r["tune_ids"])}
                ord_idx = [pm[pid] for pid in oof_fold_ids_ref]
                tune_p, tune_c, tune_o = tune_p[ord_idx], tune_c[ord_idx], tune_o[ord_idx]

            if t_u == "CC" and r["ids_by_k"] and not oof_full_ids_by_fold:
                oof_full_ids_by_fold = dict(r["ids_by_k"])
            for g_term, (a_ids_by_k, a_cols_by_k) in r["anchor_cols"].items():
                aligned_chunks = []
                for k in range(n_splits):
                    col_k = a_cols_by_k[k]
                    if a_ids_by_k[k] != oof_full_ids_by_fold[k]:
                        pm = {pid: i for i, pid in enumerate(a_ids_by_k[k])}
                        col_k = col_k[[pm[pid] for pid in oof_full_ids_by_fold[k]]]
                    aligned_chunks.append(col_k)
                cc_full_oof_anchor_cols[g_term] = np.concatenate(aligned_chunks, axis=0)

            terms_all.extend(r["terms"])
            weights_all.append(r["weights"])
            te_pred_blocks.append(r["y_te_p"])
            te_cwa_blocks.append(r["y_te_cwa"])
            te_owa_blocks.append(r["y_te_owa"])
            oof_fold_pred_blocks.append(tune_p)
            oof_fold_cwa_blocks.append(tune_c)
            oof_fold_owa_blocks.append(tune_o)
            q_cwa_blocks.append(r["oof_cwa_quality"])
            q_ov_blocks.append(r["oof_raw_overall"])
            q_owa_blocks.append(r["oof_raw_owa"])
            q_cwas_blocks.append(r["oof_raw_cwa"])

        raw_full_by_task[t_u] = {
            "terms": terms_all,
            "weights": np.concatenate(weights_all, axis=0),
            "oof_cwa_quality": np.concatenate(q_cwa_blocks, axis=0),
            "oof_raw_overall": np.concatenate(q_ov_blocks, axis=0),
            "oof_raw_owa": np.concatenate(q_owa_blocks, axis=0),
            "oof_raw_cwa": np.concatenate(q_cwas_blocks, axis=0),
            "y_te_pred": np.ascontiguousarray(np.concatenate(te_pred_blocks, axis=1), dtype=np.float32),
            "y_te_cwa": np.ascontiguousarray(np.concatenate(te_cwa_blocks, axis=1), dtype=np.float32),
            "y_te_owa": np.ascontiguousarray(np.concatenate(te_owa_blocks, axis=1), dtype=np.float32),
            "y_oof_pred": np.ascontiguousarray(np.concatenate(oof_fold_pred_blocks, axis=1), dtype=np.float32),
            "y_oof_cwa": np.ascontiguousarray(np.concatenate(oof_fold_cwa_blocks, axis=1), dtype=np.float32),
            "y_oof_owa": np.ascontiguousarray(np.concatenate(oof_fold_owa_blocks, axis=1), dtype=np.float32),
        }
        print(
            f"  [loaded {t_u}] {len(cids)} clusters, {len(terms_all)} modeled terms "
            f"[{time.time() - t_start:.1f}s]"
        )

    assert test_ids_ref is not None and oof_fold_ids_ref is not None

    # Expand original GO annotations ONCE per ontology across `test_ids_ref U oof_fold_ids_ref`
    t_exp = time.time()
    print("  Expanding original GO annotations ONCE across Test + OOF tune fold ...")
    _, children_dict_direct = create_ontology_dictionaries(str(gobasic_path))
    parents_dict_full, children_dict_full, _ = create_ontology_dictionaries_full(str(gobasic_path))
    combined_target_ids = list(dict.fromkeys([*test_ids_ref, *oof_fold_ids_ref]))
    expanded_by_task = {
        t_u: _expand_ontology_annotations_once(
            ont_lower=t_u.lower(),
            target_protein_ids=combined_target_ids,
            pddb2_dir=pddb2_dir,
            parents_dict_full=parents_dict_full,
            children_dict_full=children_dict_full,
            children_dict_direct=children_dict_direct,
        )
        for t_u in GO_TASKS
    }
    print(f"  Expanded all 3 GO ontologies in {time.time() - t_exp:.1f}s")

    # Align DeepLoc Test + OOF Tune + Full 5-fold OOF ONCE
    print("  Aligning DeepLoc Test & 5-fold OOF predictions for HP4 ...")
    dl_meta = json.loads((dl_targets_dir / "meta.json").read_text(encoding="utf-8"))
    dl_terms = [str(x) for x in dl_meta["terms"]]
    df_dl_te = pl.read_parquet(preds_dir / "deeploc_all_test_preds.parquet", columns=["id", "ensemble_mean"])
    dl_te_ids = df_dl_te["id"].to_list()
    y_dl_te = _extract_array_col(df_dl_te, "ensemble_mean")
    if dl_te_ids != test_ids_ref:
        pm = {pid: i for i, pid in enumerate(dl_te_ids)}
        y_dl_te = y_dl_te[[pm[pid] for pid in test_ids_ref]]

    df_dl_va = pl.read_parquet(preds_dir / "deeploc_all_val_preds.parquet", columns=["id", "val_split_id", "oof_pred"])
    dl_oof_full_chunks: list[np.ndarray] = []
    y_dl_oof_tune: np.ndarray | None = None
    for k in range(n_splits):
        sub_k = df_dl_va.filter(pl.col("val_split_id") == k)
        ids_k = sub_k["id"].to_list()
        p_k = _extract_array_col(sub_k, "oof_pred")
        ref_k = oof_full_ids_by_fold[k]
        if ids_k != ref_k:
            pm = {pid: i for i, pid in enumerate(ids_k)}
            p_k = p_k[[pm[pid] for pid in ref_k]]
        dl_oof_full_chunks.append(p_k)
        if k == oof_tune_fold:
            y_dl_oof_tune = p_k
    assert y_dl_oof_tune is not None
    y_dl_oof_full = np.ascontiguousarray(np.concatenate(dl_oof_full_chunks, axis=0), dtype=np.float32)
    present_anchor_cc = [g for g in sorted(all_anchor_cc_set) if g in cc_full_oof_anchor_cols]
    y_cc_anchor_oof_full = np.column_stack([cc_full_oof_anchor_cols[g] for g in present_anchor_cc]).astype(np.float32)

    # Run formal Section 6.2 Graph Acyclicity Audit ONCE
    graph_audits = {
        "go_basic_all": audit_relation_subset_acyclicity(gobasic_path, ALL_VALID_RELATIONS),
        "go_basic_strict_backbone": audit_relation_subset_acyclicity(gobasic_path, BACKBONE_RELATIONS),
        "HP1a_go_obo_core": audit_relation_subset_acyclicity(go_obo_path, BACKBONE_RELATIONS),
        "HP1b_go_obo_occurs": audit_relation_subset_acyclicity(go_obo_path, BACKBONE_RELATIONS | SPATIAL_RELATIONS),
        "HP1c_go_obo_regulates": audit_relation_subset_acyclicity(
            go_obo_path, BACKBONE_RELATIONS | SPATIAL_RELATIONS | REGULATES_ALL_RELATIONS
        ),
        "HP1d_go_obo_all_valid": audit_relation_subset_acyclicity(go_obo_path, ALL_VALID_RELATIONS),
    }

    # Materialize each requested universe (`sec67` and/or `full`) from memory
    for um in modes_needed:
        t_um = time.time()
        cache_dir = out_dir / f"prepared_cache_{um}"
        cache_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = cache_dir / "stage2_manifest.json"
        subset_counts: dict[str, dict[str, int]] = {}
        task_manifest_meta: dict[str, Any] = {}

        for t_u in GO_TASKS:
            rf = raw_full_by_task[t_u]
            terms_all = rf["terms"]
            q_ov_all = rf["oof_raw_overall"]
            if um == "sec67":
                top_k = min(SEC67_TOP_COUNTS[t_u], len(terms_all))
                ranked_idx = sorted(range(len(terms_all)), key=lambda idx: (-q_ov_all[idx], terms_all[idx]))[:top_k]
                keep_idx = np.array(sorted(ranked_idx), dtype=np.int64)
            else:
                keep_idx = np.arange(len(terms_all), dtype=np.int64)

            sel_terms = [terms_all[i] for i in keep_idx]
            q_arr = rf["oof_cwa_quality"][keep_idx]

            extra_by_tag: dict[str, list[str]] = {}
            union_extra: set[str] = set()
            for thr in active_thresholds:
                tag = _fmt_thr_tag(thr)
                mask = np.ones(len(sel_terms), dtype=bool) if thr <= 0.0 else ((~np.isnan(q_arr)) & (q_arr >= thr))
                thr_terms = [sel_terms[i] for i in np.flatnonzero(mask)]
                ex_terms = get_missing_ancestor_terms(gobasic_path, t_u, thr_terms) if thr_terms else []
                extra_by_tag[tag] = ex_terms
                union_extra.update(ex_terms)
                subset_counts[f"{t_u}_{tag}"] = {
                    "modeled": len(thr_terms),
                    "extra_ancestors": len(ex_terms),
                    "total": len(thr_terms) + len(ex_terms),
                }

            union_extra_sorted = sorted(union_extra)
            if union_extra_sorted:
                ex_te_cwa, ex_te_owa, _ = _build_matrices_from_expanded(
                    test_ids_ref, union_extra_sorted, expanded_by_task[t_u], {}
                )
                ex_va_cwa, ex_va_owa, _ = _build_matrices_from_expanded(
                    oof_fold_ids_ref, union_extra_sorted, expanded_by_task[t_u], {}
                )
                ex_weights = np.array([float(go_ia_dict.get(g, 1.0)) for g in union_extra_sorted], dtype=np.float64)
            else:
                ex_te_cwa = np.zeros((len(test_ids_ref), 0), dtype=np.float32)
                ex_te_owa = np.zeros((len(test_ids_ref), 0), dtype=np.float32)
                ex_va_cwa = np.zeros((len(oof_fold_ids_ref), 0), dtype=np.float32)
                ex_va_owa = np.zeros((len(oof_fold_ids_ref), 0), dtype=np.float32)
                ex_weights = np.zeros(0, dtype=np.float64)

            npz_path = cache_dir / f"{t_u.lower()}_matrices.npz"
            np.savez(
                npz_path,
                y_te_pred=rf["y_te_pred"][:, keep_idx],
                y_te_cwa=rf["y_te_cwa"][:, keep_idx],
                y_te_owa=rf["y_te_owa"][:, keep_idx],
                y_oof_pred=rf["y_oof_pred"][:, keep_idx],
                y_oof_cwa=rf["y_oof_cwa"][:, keep_idx],
                y_oof_owa=rf["y_oof_owa"][:, keep_idx],
                weights=rf["weights"][keep_idx],
                oof_cwa_quality=q_arr,
                oof_raw_overall=q_ov_all[keep_idx],
                oof_raw_owa=rf["oof_raw_owa"][keep_idx],
                oof_raw_cwa=rf["oof_raw_cwa"][keep_idx],
                ex_te_cwa=ex_te_cwa,
                ex_te_owa=ex_te_owa,
                ex_oof_cwa=ex_va_cwa,
                ex_oof_owa=ex_va_owa,
                ex_weights=ex_weights,
            )
            task_manifest_meta[t_u] = {
                "npz_path": str(npz_path),
                "n_total_modeled_in_exp": len(terms_all),
                "n_selected_modeled": len(sel_terms),
                "terms": sel_terms,
                "union_extra_terms": union_extra_sorted,
                "extra_terms_by_tag": extra_by_tag,
            }
            summary_str = ", ".join(
                f"{_fmt_thr_tag(th)}={subset_counts[f'{t_u}_{_fmt_thr_tag(th)}']['modeled']}"
                f"+{subset_counts[f'{t_u}_{_fmt_thr_tag(th)}']['extra_ancestors']}"
                f"={subset_counts[f'{t_u}_{_fmt_thr_tag(th)}']['total']}"
                for th in active_thresholds
            )
            print(f"  [universe {um} | {t_u}] {summary_str}")

        dl_npz_path = cache_dir / "deeploc_and_anchors.npz"
        np.savez(
            dl_npz_path,
            y_dl_test=y_dl_te,
            y_dl_oof_tune=y_dl_oof_tune,
            y_dl_oof_full=y_dl_oof_full,
            y_cc_anchor_oof_full=y_cc_anchor_oof_full,
        )

        manifest = {
            "cache_signature": sigs_by_mode[um],
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "universe_mode": um,
            "experiment_name": exp_name,
            "experiment_dir": str(exp_dir),
            "data_dir": str(data_dir.resolve()),
            "gobasic_path": str(gobasic_path.resolve()),
            "go_obo_path": str(go_obo_path.resolve()),
            "completed_round3_clusters": {t: len(completed[t]) for t in GO_TASKS},
            "thresholds": active_thresholds,
            "min_eval_positives": int(min_eval_positives),
            "oof_tune_fold": int(oof_tune_fold),
            "n_test_proteins": len(test_ids_ref),
            "n_oof_tune_proteins": len(oof_fold_ids_ref),
            "n_oof_full_proteins": int(y_dl_oof_full.shape[0]),
            "subset_term_counts": subset_counts,
            "tasks": task_manifest_meta,
            "deeploc": {
                "npz_path": str(dl_npz_path),
                "dl_terms": dl_terms,
                "present_anchor_cc_terms": present_anchor_cc,
            },
            "graph_audits": graph_audits,
            "elapsed_sec": round(time.time() - t0, 2),
        }
        tmp_m = manifest_path.with_suffix(".json.tmp")
        tmp_m.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp_m.replace(manifest_path)
        _write_audit_partial_report(out_dir, manifest)
        ready_out[um] = (cache_dir, manifest)
        print(f"=== Stage 2 Cache ({um}) Ready in {time.time() - t_um:.1f}s (total {manifest['elapsed_sec']}s) -> {manifest_path} ===")

    return ready_out


def _write_audit_partial_report(out_dir: Path, manifest: dict[str, Any]) -> Path:
    p_dir = out_dir / "partial_reports"
    p_dir.mkdir(parents=True, exist_ok=True)
    md_p = p_dir / f"00_graph_audit_and_universe_{manifest['universe_mode']}.md"
    audits = manifest["graph_audits"]
    sc = manifest["subset_term_counts"]
    thrs = [float(x) for x in manifest["thresholds"]]

    lines = [
        f"# Relatório Parcial 00 — Auditoria de Grafos, Aciclicidade e Universo `{manifest['universe_mode']}`",
        "",
        f"- **Gerado em:** `{manifest['created_at']}` | **Experimento-fonte:** `{manifest['experiment_name']}`",
        f"- **Clusters concluídos da Rodada 3:** `MF={manifest['completed_round3_clusters']['MF']}/43`, "
        f"`BP={manifest['completed_round3_clusters']['BP']}/140`, `CC={manifest['completed_round3_clusters']['CC']}/26`",
        f"- **Proteínas avaliadas:** Teste cronológico = `{manifest['n_test_proteins']:,}` | "
        f"OOF Tune (`fold_{manifest['oof_tune_fold']}`) = `{manifest['n_oof_tune_proteins']:,}` | "
        f"OOF Completo (calibração HP4) = `{manifest['n_oof_full_proteins']:,}`",
        "",
        "## 1. Verificação Formal de Aciclicidade (`Protocolo 6.2` — `has_part` Excluído)",
        "",
        "| Subconjunto | Arquivo OBO | Arestas Ativas | `is_DAG` | SCCs Não-Triviais | Arestas Inter-Ontologias |",
        "|---|---|---:|:---:|---:|---|",
    ]
    for k, a in audits.items():
        cross_str = ", ".join(f"`{ck}={cv}`" for ck, cv in sorted(a["cross_ontology_edges"].items())) or "—"
        lines.append(
            f"| `{k}` | `{a['obo_path']}` | {a['n_edges']:,} | `{a['is_dag']}` | {a['n_non_trivial_sccs']} | {cross_str} |"
        )

    lines.extend(
        [
            "",
            f"## 2. Universo de Categorias GO (`{manifest['universe_mode']}`: `preditos + ancestrais_extras = total`)",
            "",
            "| Tarefa | Modelados no Exp | Selecionados | "
            + " | ".join(f"`{_fmt_thr_tag(t)}` (≥{int(round(t*100))}%)" for t in thrs)
            + " |",
            "|---|---:|---:|" + "|".join(["---:"] * len(thrs)) + "|",
        ]
    )
    for t_u in GO_TASKS:
        tm = manifest["tasks"][t_u]
        cells = [
            f"{sc[f'{t_u}_{_fmt_thr_tag(th)}']['modeled']} + {sc[f'{t_u}_{_fmt_thr_tag(th)}']['extra_ancestors']} = **{sc[f'{t_u}_{_fmt_thr_tag(th)}']['total']}**"
            for th in thrs
        ]
        lines.append(
            f"| **{t_u}** | {tm['n_total_modeled_in_exp']} | {tm['n_selected_modeled']} | " + " | ".join(cells) + " |"
        )
    ag_mod_tot = sum(manifest["tasks"][t]["n_total_modeled_in_exp"] for t in GO_TASKS)
    ag_sel_tot = sum(manifest["tasks"][t]["n_selected_modeled"] for t in GO_TASKS)
    ag_cells = []
    for th in thrs:
        tg = _fmt_thr_tag(th)
        m_s = sum(sc[f"{t}_{tg}"]["modeled"] for t in GO_TASKS)
        e_s = sum(sc[f"{t}_{tg}"]["extra_ancestors"] for t in GO_TASKS)
        ag_cells.append(f"{m_s} + {e_s} = **{m_s + e_s}**")
    lines.append(f"| **AllGO** | {ag_mod_tot} | {ag_sel_tot} | " + " | ".join(ag_cells) + " |")
    md_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md_p


class Stage2LoadedWorkspace:
    """In-memory workspace holding loaded Stage 2 matrices, prebuilt DAGs, and OOF calibrators."""

    def __init__(self, cache_dir: Path, split: str = "test") -> None:
        self.cache_dir = Path(cache_dir).resolve()
        self.manifest = json.loads((self.cache_dir / "stage2_manifest.json").read_text(encoding="utf-8"))
        self.split = split  # 'test' or 'oof_tune'
        self.gobasic_path = Path(self.manifest["gobasic_path"])
        self.go_obo_path = Path(self.manifest["go_obo_path"])
        self.thresholds = [float(x) for x in self.manifest["thresholds"]]
        self.min_pos = int(self.manifest["min_eval_positives"])

        dl_npz = np.load(self.manifest["deeploc"]["npz_path"])
        self.dl_terms: list[str] = self.manifest["deeploc"]["dl_terms"]
        self.present_anchor_cc_terms: list[str] = self.manifest["deeploc"]["present_anchor_cc_terms"]
        self.y_dl = dl_npz["y_dl_test"] if split == "test" else dl_npz["y_dl_oof_tune"]
        self.y_dl_oof_full = dl_npz["y_dl_oof_full"]
        self.y_cc_anchor_oof_full = dl_npz["y_cc_anchor_oof_full"]

        # Build per-threshold unified slices: `(MF | BP | CC)` concatenated with exact task slices
        self.slices_by_thr: dict[float, dict[str, Any]] = {}
        self._dag_cache: dict[tuple[Any, ...], MultiRelDAGIndex] = {}
        self._cal_cache: dict[tuple[str, str], dict[tuple[str, str], Any]] = {}

        raw_task_npz = {t_u: np.load(self.manifest["tasks"][t_u]["npz_path"]) for t_u in GO_TASKS}

        for thr in self.thresholds:
            tag = _fmt_thr_tag(thr)
            all_terms: list[str] = []
            task_ranges: dict[str, tuple[int, int]] = {}
            y_in_blocks: list[np.ndarray] = []
            y_cwa_blocks: list[np.ndarray] = []
            y_owa_blocks: list[np.ndarray] = []
            w_blocks: list[np.ndarray] = []
            obs_blocks: list[np.ndarray] = []
            q_cwa_blocks: list[np.ndarray] = []
            q_ov_blocks: list[np.ndarray] = []

            col_cursor = 0
            for t_u in GO_TASKS:
                t_meta = self.manifest["tasks"][t_u]
                npz = raw_task_npz[t_u]
                sel_terms: list[str] = t_meta["terms"]
                q_cwa = npz["oof_cwa_quality"]
                q_ov = npz["oof_raw_overall"]
                mask = np.ones(len(sel_terms), dtype=bool) if thr <= 0.0 else ((~np.isnan(q_cwa)) & (q_cwa >= thr))
                idx = np.flatnonzero(mask)
                mod_terms = [sel_terms[i] for i in idx]

                union_ex: list[str] = t_meta["union_extra_terms"]
                union_pos = {g: i for i, g in enumerate(union_ex)}
                ex_terms: list[str] = t_meta["extra_terms_by_tag"][tag]
                ex_idx = np.array([union_pos[g] for g in ex_terms], dtype=np.int64) if ex_terms else np.empty(0, dtype=np.int64)

                if split == "test":
                    yp_m, yc_m, yo_m = npz["y_te_pred"][:, idx], npz["y_te_cwa"][:, idx], npz["y_te_owa"][:, idx]
                    yc_e = npz["ex_te_cwa"][:, ex_idx] if len(ex_idx) else np.zeros((yp_m.shape[0], 0), dtype=np.float32)
                    yo_e = npz["ex_te_owa"][:, ex_idx] if len(ex_idx) else np.zeros((yp_m.shape[0], 0), dtype=np.float32)
                else:
                    yp_m, yc_m, yo_m = npz["y_oof_pred"][:, idx], npz["y_oof_cwa"][:, idx], npz["y_oof_owa"][:, idx]
                    yc_e = npz["ex_oof_cwa"][:, ex_idx] if len(ex_idx) else np.zeros((yp_m.shape[0], 0), dtype=np.float32)
                    yo_e = npz["ex_oof_owa"][:, ex_idx] if len(ex_idx) else np.zeros((yp_m.shape[0], 0), dtype=np.float32)

                yp_e = np.zeros((yp_m.shape[0], len(ex_terms)), dtype=np.float32)
                w_m = npz["weights"][idx]
                w_e = npz["ex_weights"][ex_idx] if len(ex_idx) else np.zeros(0, dtype=np.float64)

                t_terms = mod_terms + ex_terms
                y_in_t = np.concatenate([yp_m, yp_e], axis=1)
                y_cwa_t = np.concatenate([yc_m, yc_e], axis=1)
                y_owa_t = np.concatenate([yo_m, yo_e], axis=1)
                w_t = np.concatenate([w_m, w_e], axis=0)
                obs_t = np.array([True] * len(mod_terms) + [False] * len(ex_terms), dtype=bool)
                # For unobserved extra ancestors, set OOF quality to neutral 1.0 so they never attenuate pass-through
                qc_t = np.concatenate([np.nan_to_num(q_cwa[idx], nan=0.5), np.ones(len(ex_terms), dtype=np.float64)])
                qo_t = np.concatenate([np.nan_to_num(q_ov[idx], nan=0.5), np.ones(len(ex_terms), dtype=np.float64)])

                task_ranges[t_u] = (col_cursor, col_cursor + len(t_terms))
                col_cursor += len(t_terms)
                all_terms.extend(t_terms)
                y_in_blocks.append(y_in_t)
                y_cwa_blocks.append(y_cwa_t)
                y_owa_blocks.append(y_owa_t)
                w_blocks.append(w_t)
                obs_blocks.append(obs_t)
                q_cwa_blocks.append(qc_t)
                q_ov_blocks.append(qo_t)

            self.slices_by_thr[thr] = {
                "tag": tag,
                "terms": all_terms,
                "task_ranges": task_ranges,
                "y_raw": np.ascontiguousarray(np.concatenate(y_in_blocks, axis=1), dtype=np.float32),
                "y_cwa": np.ascontiguousarray(np.concatenate(y_cwa_blocks, axis=1), dtype=np.float32),
                "y_owa": np.ascontiguousarray(np.concatenate(y_owa_blocks, axis=1), dtype=np.float32),
                "weights": np.concatenate(w_blocks, axis=0),
                "obs_mask": np.concatenate(obs_blocks, axis=0),
                "oof_cwa_quality": np.concatenate(q_cwa_blocks, axis=0),
                "oof_raw_overall": np.concatenate(q_ov_blocks, axis=0),
            }

        # Precompute standard Stage 1 `s1_baseline` (`go-basic.obo` intra-ontology `pure_minmax_triple`) per threshold
        self.y_s1_gobasic: dict[float, np.ndarray] = {}
        for thr in self.thresholds:
            sl = self.slices_by_thr[thr]
            dag_gb = self.get_dag(thr, "gobasic", ALL_VALID_RELATIONS, allow_cross=False)
            self.y_s1_gobasic[thr] = apply_stage1_intra_regularization(sl["y_raw"], dag_gb, sl["obs_mask"])

    def get_dag(
        self,
        thr: float,
        obo_kind: str,
        relations: set[str] | frozenset[str],
        *,
        allow_cross: bool = True,
        allowed_cross_pairs: set[tuple[str, str]] | None = None,
        only_task: str | None = None,
    ) -> MultiRelDAGIndex:
        cp_key = tuple(sorted(allowed_cross_pairs)) if allowed_cross_pairs is not None else None
        key = (thr, obo_kind, tuple(sorted(relations)), allow_cross, cp_key, only_task)
        if key not in self._dag_cache:
            obo_p = self.gobasic_path if obo_kind == "gobasic" else self.go_obo_path
            sl = self.slices_by_thr[thr]
            if only_task is not None:
                c0, c1 = sl["task_ranges"][only_task]
                terms = sl["terms"][c0:c1]
            else:
                terms = sl["terms"]
            self._dag_cache[key] = build_multirel_dag_index(
                obo_p,
                terms,
                relations,
                allow_cross_ontology=allow_cross,
                allowed_cross_pairs=allowed_cross_pairs,
            )
        return self._dag_cache[key]

    def get_deeploc_calibrators(self, variant_name: str, calibration: str) -> dict[tuple[str, str], Any]:
        key = (variant_name, calibration)
        if key not in self._cal_cache:
            entries = DEEPLOC_MAPPING_VARIANTS[variant_name]
            self._cal_cache[key] = fit_deeploc_to_cc_oof_calibrators(
                self.y_dl_oof_full,
                self.dl_terms,
                self.y_cc_anchor_oof_full,
                self.present_anchor_cc_terms,
                entries,
                calibration=calibration,
            )
        return self._cal_cache[key]


def _build_quality_gate_vector(
    q_vec: np.ndarray,
    obs_mask: np.ndarray,
    gate_cfg: dict[str, Any] | None,
) -> np.ndarray | None:
    if not gate_cfg:
        return None
    kind = gate_cfg["kind"]
    q = np.clip(np.asarray(q_vec, dtype=np.float32), 0.0, 1.0)
    if kind == "power":
        alpha = float(gate_cfg["alpha"])
        g = np.power(np.maximum(q, 1e-4), alpha)
    elif kind == "soft_hinge":
        q0, q1 = float(gate_cfg["q_min"]), float(gate_cfg["q_max"])
        floor_w = float(gate_cfg.get("floor", 0.0))
        ramp = np.clip((q - q0) / max(q1 - q0, 1e-6), 0.0, 1.0)
        g = floor_w + (1.0 - floor_w) * ramp
    elif kind == "hard_gate":
        tau = float(gate_cfg["tau"])
        floor_w = float(gate_cfg.get("floor", 0.0))
        g = np.where(q >= tau, 1.0, floor_w).astype(np.float32)
    else:
        raise ValueError(f"Unknown quality gate kind '{kind}'")
    # Unobserved extra ancestors must stay 1.0 so upward cascades transit unimpeded
    g = g.astype(np.float32, copy=True)
    g[~obs_mask] = 1.0
    return g


def predict_config_for_threshold(
    ws: Stage2LoadedWorkspace,
    thr: float,
    cfg: dict[str, Any],
) -> np.ndarray:
    """Execute a declarative Stage-2 experiment `cfg` on threshold slice `thr`."""
    sl = ws.slices_by_thr[thr]
    y_raw = sl["y_raw"]
    obs = sl["obs_mask"]
    q_metric = cfg.get("quality_metric", "oof_cwa_quality")
    q_vec = sl["oof_raw_overall"] if q_metric == "oof_raw_overall" else sl["oof_cwa_quality"]

    kind = cfg["kind"]
    if kind == "raw":
        return y_raw.copy()

    # Step A: Build Stage 1 base (`P^{(1)}`)
    s1_type = cfg.get("stage1", "gobasic_all")
    if s1_type == "gobasic_all" and not cfg.get("s1_up_gate") and not cfg.get("s1_dn_gate") and not cfg.get("s1_self_trust") and not cfg.get("s1_rel_weights") and not cfg.get("s1_asym_reg"):
        y_cur = ws.y_s1_gobasic[thr].copy()
    elif s1_type == "none":
        y_cur = y_raw.copy()
    else:
        s1_rels = BACKBONE_RELATIONS if s1_type == "strict_backbone" else ALL_VALID_RELATIONS
        dag_s1 = ws.get_dag(thr, "gobasic", s1_rels, allow_cross=False)
        up_g = _build_quality_gate_vector(q_vec, obs, cfg.get("s1_up_gate"))
        dn_g = _build_quality_gate_vector(q_vec, obs, cfg.get("s1_dn_gate"))

        self_w: np.ndarray | None = None
        if cfg.get("s1_self_trust"):
            st = cfg["s1_self_trust"]
            # w_self = clip(a + b * q, min_w, max_w)
            self_w = np.clip(
                float(st["a"]) + float(st["b"]) * q_vec,
                float(st.get("min_w", 0.10)),
                float(st.get("max_w", 0.90)),
            ).astype(np.float32)

        if cfg.get("s1_asym_reg"):
            w_up_s1 = cfg.get("s1_rel_weights") or CANONICAL_WEIGHT_PROFILES["W_uniform"]
            w_dn_s1 = make_asymmetric_down_weights(w_up_s1, allow_regulates_down=False)
            ymx = weighted_max_up(y_raw, dag_s1, w_up_s1, cascade=True, source_term_gates=up_g)
            ymn = weighted_min_down(y_raw, dag_s1, w_dn_s1, observed_mask=obs, cascade=True, parent_term_gates=dn_g)
            if self_w is None:
                y_cur = ((y_raw + ymx + ymn) / 3.0).astype(np.float32)
            else:
                ws_col = self_w[None, :]
                wn_col = 0.5 * (1.0 - ws_col)
                y_cur = (ws_col * y_raw + wn_col * ymx + wn_col * ymn).astype(np.float32)
            if not np.all(obs):
                y_cur[:, ~obs] = ymx[:, ~obs]
        else:
            y_cur = apply_stage1_intra_regularization(
                y_raw,
                dag_s1,
                obs,
                source_term_gates_up=up_g,
                parent_term_gates_down=dn_g,
                target_self_weights=self_w,
                rel_weights=cfg.get("s1_rel_weights"),
            )

    if kind == "stage1_only":
        return y_cur

    # Step B: Optional HP4 DeepLoc -> GO-CC anchoring on the CC block of `y_cur`
    if cfg.get("deeploc"):
        dl_cfg = cfg["deeploc"]
        c0, c1 = sl["task_ranges"]["CC"]
        cc_terms = sl["terms"][c0:c1]
        variant = dl_cfg["variant"]
        cal_mode = dl_cfg.get("calibration", "none")
        cals = ws.get_deeploc_calibrators(variant, cal_mode)
        dag_cc = ws.get_dag(
            thr,
            "gobasic",
            BACKBONE_RELATIONS if dl_cfg.get("cc_strict_backbone", False) else ALL_VALID_RELATIONS,
            allow_cross=False,
            only_task="CC",
        )
        y_cc_new = apply_deeploc_cc_anchoring(
            y_cur[:, c0:c1],
            cc_terms,
            ws.y_dl,
            ws.dl_terms,
            DEEPLOC_MAPPING_VARIANTS[variant],
            dag_cc,
            mode=dl_cfg["mode"],
            w_up=float(dl_cfg["w_up"]),
            w_down=float(dl_cfg.get("w_down", dl_cfg["w_up"])),
            calibrators=cals,
            n_to_1_agg=dl_cfg.get("n_to_1_agg", "max"),
            reprop_method=dl_cfg.get("reprop_method", "pure_minmax_triple"),
        )
        y_cur = y_cur.copy()
        y_cur[:, c0:c1] = y_cc_new

    if kind == "hp4_only":
        return y_cur

    # Step C: Stage 2 Multi-Relational Propagation across `go.obo`
    rels = frozenset(cfg.get("relations", list(ALL_VALID_RELATIONS)))
    cross_pairs_raw = cfg.get("allowed_cross_pairs")
    cross_pairs = {tuple(p) for p in cross_pairs_raw} if cross_pairs_raw is not None else None
    dag_m = ws.get_dag(
        thr,
        cfg.get("obo_kind", "go_obo"),
        rels,
        allow_cross=bool(cfg.get("allow_cross", True)),
        allowed_cross_pairs=cross_pairs,
    )

    up_w = cfg["up_weights"]
    if isinstance(up_w, str):
        up_w = CANONICAL_WEIGHT_PROFILES[up_w]
    if cfg.get("symmetric_down", False):
        dn_w = dict(up_w)
    elif cfg.get("down_weights"):
        dn_w = cfg["down_weights"]
    else:
        dn_w = make_asymmetric_down_weights(
            up_w,
            allow_regulates_down=bool(cfg.get("allow_regulates_down", False)),
            allow_temporal_down=bool(cfg.get("allow_temporal_down", False)),
            occurs_down_scale=float(cfg.get("occurs_down_scale", 1.0)),
        )

    s2_up_g = _build_quality_gate_vector(q_vec, obs, cfg.get("s2_up_gate"))
    s2_dn_g = _build_quality_gate_vector(q_vec, obs, cfg.get("s2_dn_gate"))
    frozen = set(cfg.get("frozen_tasks") or [])

    s3_method = cfg.get("stage3_method", "none")
    dag_s3 = (
        ws.get_dag(
            thr,
            "gobasic",
            BACKBONE_RELATIONS if cfg.get("stage3_strict_backbone", False) else ALL_VALID_RELATIONS,
            allow_cross=False,
        )
        if s3_method != "none"
        else None
    )

    # On single-stage `triple_direct` (`stage1 == 'none'`), pass `obs` so extra ancestors don't cap/dilute
    s2_obs = obs if s1_type == "none" else np.any(y_cur > 0.0, axis=0)

    return apply_stage2_multirel_regularization(
        y_cur,
        dag_m,
        up_w,
        down_weights=dn_w,
        mode=cfg.get("s2_mode", "bidir"),
        gamma=float(cfg.get("gamma", 1.0)),
        cascade=bool(cfg.get("cascade", True)),
        observed_mask=s2_obs,
        source_term_gates_up=s2_up_g,
        parent_term_gates_down=s2_dn_g,
        frozen_tasks=frozen if frozen else None,
        dag_stage3_intra=dag_s3,
        stage3_method=s3_method,
    )


def evaluate_experiment_config(
    ws: Stage2LoadedWorkspace,
    cfg: dict[str, Any],
    *,
    n_workers: int = 8,
    thresholds_override: list[float] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate one Stage-2 config across all `(scope, threshold)` pairs using fork parallelism."""
    t0 = time.time()
    exp_id = cfg["id"]
    active_thrs = thresholds_override if thresholds_override is not None else ws.thresholds

    _FORK_METRIC_JOBS.clear()
    tpr_by_thr: dict[str, float] = {}

    for thr in active_thrs:
        sl = ws.slices_by_thr[thr]
        tag = sl["tag"]
        y_pred_all = predict_config_for_threshold(ws, thr, cfg)

        dag_strict = ws.get_dag(thr, "gobasic", BACKBONE_RELATIONS, allow_cross=False)
        tpr_by_thr[tag] = round(compute_strict_tpr_violation_pct(y_pred_all, dag_strict), 4)

        for t_u in GO_TASKS:
            c0, c1 = sl["task_ranges"][t_u]
            _FORK_METRIC_JOBS[f"{t_u}_{tag}"] = (
                y_pred_all[:, c0:c1],
                sl["terms"][c0:c1],
                sl["y_cwa"][:, c0:c1],
                sl["y_owa"][:, c0:c1],
                sl["weights"][c0:c1],
                ws.min_pos,
            )
        _FORK_METRIC_JOBS[f"AllGO_{tag}"] = (
            y_pred_all,
            sl["terms"],
            sl["y_cwa"],
            sl["y_owa"],
            sl["weights"],
            ws.min_pos,
        )

    eval_out: dict[str, dict[str, Any]] = {}
    keys = list(_FORK_METRIC_JOBS.keys())
    if n_workers > 1 and len(keys) > 1 and hasattr(os, "fork"):
        ctx = multiprocessing.get_context("fork")
        pool_w = min(n_workers, len(keys), 12)
        with ProcessPoolExecutor(max_workers=pool_w, mp_context=ctx) as ex:
            futs = [ex.submit(_eval_fork_metric_key, k) for k in keys]
            for fut in as_completed(futs):
                jk, res = fut.result()
                eval_out[jk] = res
    else:
        for k in keys:
            _, eval_out[k] = _eval_fork_metric_key(k)
    _FORK_METRIC_JOBS.clear()
    gc.collect()

    row: dict[str, Any] = {
        "id": exp_id,
        "suite": cfg.get("suite", "misc"),
        "hypothesis": cfg.get("hypothesis", ""),
        "description": cfg.get("description", exp_id),
    }
    allgo_vals: list[float] = []
    for thr in active_thrs:
        tag = _fmt_thr_tag(thr)
        ag_ov = eval_out[f"AllGO_{tag}"].get("Overall Score")
        ag_pct = round(100.0 * float(ag_ov), 3) if ag_ov is not None else None
        row[f"AllGO_{tag}"] = ag_pct
        if ag_pct is not None:
            allgo_vals.append(ag_pct)
        for t_u in GO_TASKS:
            tv = eval_out[f"{t_u}_{tag}"].get("Overall Score")
            row[f"{t_u}_{tag}"] = round(100.0 * float(tv), 3) if tv is not None else None

    row["AllGO_Mean"] = round(float(np.mean(allgo_vals)), 3) if allgo_vals else None
    row["GO_TPR_Viol_Pct"] = tpr_by_thr.get("all", next(iter(tpr_by_thr.values()), 0.0))
    row["eval_sec"] = round(time.time() - t0, 2)

    details = {
        "config": cfg,
        "split": ws.split,
        "tpr_violation_pct_by_threshold": tpr_by_thr,
        "metrics_by_slice": eval_out,
    }
    return row, details


# ==============================================================================
# Declarative Hypothesis Catalog Builders (HP1, HP1.9, HP2, HP3, HP4)
# ==============================================================================


def build_suite_hp1_configs() -> list[dict[str, Any]]:
    """Baselines + HP1 (`go.obo` cross-ontology decomposition) + HP1.9 (`MF -> {BP, CC}` frozen MF)."""
    cfgs: list[dict[str, Any]] = [
        {
            "id": "raw",
            "suite": "hp1",
            "hypothesis": "Baseline",
            "kind": "raw",
            "description": "Scores brutos da Rodada 3 (sem propagação)",
        },
        {
            "id": "s1_baseline",
            "suite": "hp1",
            "hypothesis": "Control (S1)",
            "kind": "stage1_only",
            "stage1": "gobasic_all",
            "description": "Baseline Estágio 1: pure_minmax_triple em go-basic.obo (inclui regulates* intra-BP)",
        },
        {
            "id": "s1_strict_backbone",
            "suite": "hp1",
            "hypothesis": "Control (S1 Backbone)",
            "kind": "stage1_only",
            "stage1": "strict_backbone",
            "description": "Controle Estágio 1 estrito: pure_minmax_triple apenas em {is_a, part_of} intra-ontologia",
        },
        {
            "id": "s1_gobasic_asym_reg",
            "suite": "hp1",
            "hypothesis": "Control (S1 Asym Reg)",
            "kind": "stage1_only",
            "stage1": "gobasic_all",
            "s1_asym_reg": True,
            "description": "Estágio 1 go-basic com regulates* assimétrico (max_up ativo, min_down desligado em regulates*)",
        },
        # --- HP1a: go.obo core {is_a, part_of} (adds MF --part_of--> BP) ---
        {
            "id": "hp1a_core_single_stage",
            "suite": "hp1",
            "hypothesis": "HP1a",
            "kind": "stage2",
            "stage1": "none",
            "relations": sorted(BACKBONE_RELATIONS),
            "up_weights": "W_backbone_only",
            "s2_mode": "triple_direct",
            "description": "HP1a estágio único direto em P_raw: go.obo {is_a, part_of} inter-ontologias",
        },
        {
            "id": "hp1a_core_s2_bidir_g100",
            "suite": "hp1",
            "hypothesis": "HP1a",
            "kind": "stage2",
            "relations": sorted(BACKBONE_RELATIONS),
            "up_weights": "W_backbone_only",
            "s2_mode": "bidir",
            "gamma": 1.0,
            "description": "HP1a Estágio 2 bidirecional (gamma=1.0): go.obo {is_a, part_of} sobre P^(1)",
        },
        {
            "id": "hp1a_core_s2_bidir_g025",
            "suite": "hp1",
            "hypothesis": "HP1a",
            "kind": "stage2",
            "relations": sorted(BACKBONE_RELATIONS),
            "up_weights": "W_backbone_only",
            "s2_mode": "bidir",
            "gamma": 0.25,
            "description": "HP1a Estágio 2 bidirecional suave (gamma=0.25): go.obo {is_a, part_of}",
        },
        {
            "id": "hp1a_core_s2_up_g025",
            "suite": "hp1",
            "hypothesis": "HP1a",
            "kind": "stage2",
            "relations": sorted(BACKBONE_RELATIONS),
            "up_weights": "W_backbone_only",
            "s2_mode": "up_only",
            "gamma": 0.25,
            "description": "HP1a Estágio 2 apenas bottom-up (gamma=0.25): go.obo {is_a, part_of}",
        },
        {
            "id": "hp1a_core_s2_up_g100_s3",
            "suite": "hp1",
            "hypothesis": "HP1a",
            "kind": "stage2",
            "relations": sorted(BACKBONE_RELATIONS),
            "up_weights": "W_backbone_only",
            "s2_mode": "up_only",
            "gamma": 1.0,
            "stage3_method": "pure_minmax_triple",
            "description": "HP1a Estágio 2 bottom-up (gamma=1.0) + Estágio 3 pure_minmax_triple",
        },
    ]

    # --- HP1b (+occurs_in), HP1c (+regulates*), HP1d (+*_during) with W_uniform ---
    for tag, hyp, rels in [
        ("hp1b_occurs", "HP1b", sorted(BACKBONE_RELATIONS | SPATIAL_RELATIONS)),
        ("hp1c_reg", "HP1c", sorted(BACKBONE_RELATIONS | SPATIAL_RELATIONS | REGULATES_ALL_RELATIONS)),
        ("hp1d_allvalid", "HP1d", sorted(ALL_VALID_RELATIONS)),
    ]:
        for mode_lbl, s2_m in [("up", "up_only"), ("bidir", "bidir")]:
            for g in (0.10, 0.25, 0.50, 1.00) if tag == "hp1b_occurs" else (0.25, 1.00):
                g_tag = f"g{int(round(g*100)):03d}"
                cfgs.append(
                    {
                        "id": f"{tag}_{mode_lbl}_{g_tag}",
                        "suite": "hp1",
                        "hypothesis": hyp,
                        "kind": "stage2",
                        "relations": rels,
                        "up_weights": "W_uniform",
                        "s2_mode": s2_m,
                        "gamma": g,
                        "description": f"{hyp} ({s2_m}, W_uniform, gamma={g:.2f}, sem S3)",
                    }
                )
        cfgs.append(
            {
                "id": f"{tag}_bidir_g025_s3",
                "suite": "hp1",
                "hypothesis": hyp,
                "kind": "stage2",
                "relations": rels,
                "up_weights": "W_uniform",
                "s2_mode": "bidir",
                "gamma": 0.25,
                "stage3_method": "pure_minmax_triple",
                "description": f"{hyp} (bidir assimétrico, W_uniform, gamma=0.25 + S3 pure_minmax_triple)",
            }
        )

    # --- HP1.9: MF -> {BP, CC} Asymmetric High-Precision Donor (`frozen_tasks=['MF']`) ---
    for g in (0.10, 0.25, 0.50, 1.00):
        gt = f"g{int(round(g*100)):03d}"
        cfgs.append(
            {
                "id": f"hp19_mf2bp_partof_up_{gt}",
                "suite": "hp1",
                "hypothesis": "HP1.9",
                "kind": "stage2",
                "relations": sorted(BACKBONE_RELATIONS),
                "allowed_cross_pairs": [["MF", "BP"]],
                "frozen_tasks": ["MF"],
                "up_weights": "W_backbone_only",
                "s2_mode": "up_only",
                "gamma": g,
                "description": f"HP1.9 MF->BP (part_of bottom-up, MF congelado, gamma={g:.2f})",
            }
        )
        cfgs.append(
            {
                "id": f"hp19_mf2bpcc_up_{gt}",
                "suite": "hp1",
                "hypothesis": "HP1.9",
                "kind": "stage2",
                "relations": sorted(BACKBONE_RELATIONS | SPATIAL_RELATIONS),
                "allowed_cross_pairs": [["MF", "BP"], ["MF", "CC"]],
                "frozen_tasks": ["MF"],
                "up_weights": "W_uniform",
                "s2_mode": "up_only",
                "gamma": g,
                "description": f"HP1.9 MF->{{BP,CC}} (part_of + occurs_in bottom-up, MF congelado, gamma={g:.2f})",
            }
        )
    for s3_m in ("pure_minmax_triple", "max_up"):
        cfgs.append(
            {
                "id": f"hp19_mf2bpcc_up_g050_s3_{s3_m[:6]}",
                "suite": "hp1",
                "hypothesis": "HP1.9",
                "kind": "stage2",
                "relations": sorted(BACKBONE_RELATIONS | SPATIAL_RELATIONS),
                "allowed_cross_pairs": [["MF", "BP"], ["MF", "CC"]],
                "frozen_tasks": ["MF"],
                "up_weights": "W_uniform",
                "s2_mode": "up_only",
                "gamma": 0.50,
                "stage3_method": s3_m,
                "description": f"HP1.9 MF->{{BP,CC}} (bottom-up, MF congelado, gamma=0.50 + S3 {s3_m})",
            }
        )
    return cfgs


def build_suite_hp2_grid_configs() -> list[dict[str, Any]]:
    """HP2 Leave-One-Family-In ablations (1-hop vs cascade) + 5 Weight Profiles x gamma x S3 + 2-Pass Intra Null Controls."""
    cfgs: list[dict[str, Any]] = []

    # 0. Skeptical Data-Science Null Control: 2nd-pass intra-ontology smoothing (`go-basic.obo`, allow_cross=False)
    # Isolates how much of Stage-2 gain comes from iterating intra-ontology smoothing vs true cross-ontology edges!
    for g in (0.10, 0.25, 0.50, 1.00):
        gt = f"g{int(round(g*100)):03d}"
        cfgs.append(
            {
                "id": f"s2_null_intra_gobasic_bidir_{gt}",
                "suite": "hp2",
                "hypothesis": "S2-NullCtrl(Intra)",
                "kind": "stage2",
                "obo_kind": "gobasic",
                "allow_cross": False,
                "relations": sorted(ALL_VALID_RELATIONS),
                "up_weights": "W_uniform",
                "s2_mode": "bidir",
                "cascade": True,
                "gamma": g,
                "description": f"Controle Nulo 2ª passagem intra-ontologia (go-basic, ZERO arestas cross, bidir, gamma={g:.2f})",
            }
        )
    # Also test HP1.9 bidirectional with MF frozen as read-only donor (`MF -> {BP, CC}`)
    for g in (0.25, 0.50):
        gt = f"g{int(round(g*100)):03d}"
        cfgs.append(
            {
                "id": f"hp19_mf2bpcc_bidir_{gt}",
                "suite": "hp2",
                "hypothesis": "HP1.9-Bidir",
                "kind": "stage2",
                "relations": sorted(BACKBONE_RELATIONS | SPATIAL_RELATIONS),
                "allowed_cross_pairs": [["MF", "BP"], ["MF", "CC"]],
                "frozen_tasks": ["MF"],
                "up_weights": "W_uniform",
                "s2_mode": "bidir",
                "cascade": True,
                "gamma": g,
                "description": f"HP1.9 MF->{{BP,CC}} bidir assimétrico (MF congelado, part_of+occurs_in, gamma={g:.2f})",
            }
        )

    # 1. Leave-One-Family-In Ablations (occurs_in, regulates*, *_during) at gamma=0.25 & 1.0, 1-hop vs cascade
    for fam_name, rel_extra, kw_name in [
        ("occurs", SPATIAL_RELATIONS, "w_occurs"),
        ("reg", REGULATES_ALL_RELATIONS, "w_reg_all"),
        ("during", TEMPORAL_RELATIONS, "w_temporal"),
    ]:
        rels = sorted(BACKBONE_RELATIONS | rel_extra)
        for w_val in (0.10, 0.25, 0.50, 0.75, 0.90, 1.00) if fam_name != "during" else (0.25, 0.50, 1.00):
            wt = f"w{int(round(w_val*100)):03d}"
            if kw_name == "w_reg_all":
                wp = make_weight_profile(w_reg_pos=w_val, w_reg_neg=w_val)
            else:
                wp = make_weight_profile(**{kw_name: w_val})
            for casc_lbl, casc_bool in [("casc", True), ("1hop", False)]:
                if w_val not in (0.25, 0.75, 1.00) and not casc_bool:
                    continue
                cfgs.append(
                    {
                        "id": f"hp2_abl_{fam_name}_{wt}_{casc_lbl}_g025",
                        "suite": "hp2",
                        "hypothesis": f"HP2-Abl({fam_name})",
                        "kind": "stage2",
                        "relations": rels,
                        "up_weights": wp,
                        "s2_mode": "bidir" if fam_name == "occurs" else "up_only",
                        "cascade": casc_bool,
                        "gamma": 0.25,
                        "description": f"HP2 ablação {fam_name}={w_val:.2f} ({casc_lbl}, gamma=0.25)",
                    }
                )

    # 2. Intra-BP `regulates*` weight ablation in Stage 1 (`go-basic.obo`)!
    for w_reg_s1 in (0.0, 0.25, 0.50, 0.75):
        wt = f"w{int(round(w_reg_s1*100)):03d}"
        wp_s1 = make_weight_profile(w_backbone=1.0, w_reg_pos=w_reg_s1, w_reg_neg=w_reg_s1)
        cfgs.append(
            {
                "id": f"hp2_s1_intrabp_reg_{wt}_asym",
                "suite": "hp2",
                "hypothesis": "HP2-IntraBP-Reg",
                "kind": "stage1_only",
                "stage1": "gobasic_all",
                "s1_asym_reg": True,
                "s1_rel_weights": wp_s1,
                "description": f"HP2 ablação regulates* intra-BP no Estágio 1 (w_up={w_reg_s1:.2f}, w_down=0)",
            }
        )

    # 3. Canonical Weight Profiles (`W_uniform`, `W_compressed_05`, `W_wide`, `W_conservative`) x gamma x mode x S3
    for prof in ("W_uniform", "W_compressed_05", "W_wide", "W_conservative"):
        p_short = prof.lower().replace("w_", "")
        for g in (0.05, 0.10, 0.25, 0.50, 1.00):
            gt = f"g{int(round(g*100)):03d}"
            cfgs.append(
                {
                    "id": f"hp2_{p_short}_asym_{gt}",
                    "suite": "hp2",
                    "hypothesis": "HP2-Grid",
                    "kind": "stage2",
                    "relations": sorted(ALL_VALID_RELATIONS),
                    "up_weights": prof,
                    "s2_mode": "bidir",
                    "cascade": True,
                    "gamma": g,
                    "description": f"HP2 {prof} bidir assimétrico (cascata, gamma={g:.2f})",
                }
            )
            if g in (0.10, 0.25):
                cfgs.append(
                    {
                        "id": f"hp2_{p_short}_up_{gt}",
                        "suite": "hp2",
                        "hypothesis": "HP2-Grid",
                        "kind": "stage2",
                        "relations": sorted(ALL_VALID_RELATIONS),
                        "up_weights": prof,
                        "s2_mode": "up_only",
                        "cascade": True,
                        "gamma": g,
                        "description": f"HP2 {prof} apenas bottom-up (cascata, gamma={g:.2f})",
                    }
                )
                cfgs.append(
                    {
                        "id": f"hp2_{p_short}_1hop_{gt}",
                        "suite": "hp2",
                        "hypothesis": "HP2-Grid",
                        "kind": "stage2",
                        "relations": sorted(ALL_VALID_RELATIONS),
                        "up_weights": prof,
                        "s2_mode": "bidir",
                        "cascade": False,
                        "gamma": g,
                        "description": f"HP2 {prof} bidir assimétrico 1-salto Jacobi (gamma={g:.2f})",
                    }
                )
        # Symmetric ablation control + Stage 3 re-projection control at gamma=0.25
        cfgs.append(
            {
                "id": f"hp2_{p_short}_sym_ablation_g025",
                "suite": "hp2",
                "hypothesis": "HP2-SymControl",
                "kind": "stage2",
                "relations": sorted(ALL_VALID_RELATIONS),
                "up_weights": prof,
                "symmetric_down": True,
                "s2_mode": "bidir",
                "cascade": True,
                "gamma": 0.25,
                "description": f"HP2 controle simétrico {prof} (min_down ativo até em regulates*/during, gamma=0.25)",
            }
        )
        cfgs.append(
            {
                "id": f"hp2_{p_short}_asym_g025_s3",
                "suite": "hp2",
                "hypothesis": "HP2-Grid+S3",
                "kind": "stage2",
                "relations": sorted(ALL_VALID_RELATIONS),
                "up_weights": prof,
                "s2_mode": "bidir",
                "cascade": True,
                "gamma": 0.25,
                "stage3_method": "pure_minmax_triple",
                "description": f"HP2 {prof} bidir assimétrico (gamma=0.25) + Estágio 3 pure_minmax_triple",
            }
        )
    return cfgs


def build_suite_hp3_configs() -> list[dict[str, Any]]:
    """HP3 Leak-Free Per-Term OOF Quality-Conditioned Propagation (Source Gates & Target Self-Trust)."""
    cfgs: list[dict[str, Any]] = []

    # 1. Source-quality power gates g(q) = q^alpha in Stage 1 (up only, down only, both)
    for q_met, q_lbl in [("oof_cwa_quality", "qcwa"), ("oof_raw_overall", "qov")]:
        for alpha in (0.25, 0.50, 1.00, 1.50):
            at = f"a{int(round(alpha*100)):03d}"
            g_spec = {"kind": "power", "alpha": alpha}
            cfgs.append(
                {
                    "id": f"hp3_s1_up_pow_{q_lbl}_{at}",
                    "suite": "hp3",
                    "hypothesis": "HP3-SourceGate",
                    "kind": "stage1_only",
                    "quality_metric": q_met,
                    "s1_up_gate": g_spec,
                    "description": f"HP3 S1 max_up ponderado por qualidade OOF ({q_met}^{alpha:.2f})",
                }
            )
            cfgs.append(
                {
                    "id": f"hp3_s1_dn_pow_{q_lbl}_{at}",
                    "suite": "hp3",
                    "hypothesis": "HP3-ParentGate",
                    "kind": "stage1_only",
                    "quality_metric": q_met,
                    "s1_dn_gate": g_spec,
                    "description": f"HP3 S1 min_down relaxado por qualidade OOF do pai ({q_met}^{alpha:.2f})",
                }
            )
            cfgs.append(
                {
                    "id": f"hp3_s1_bidir_pow_{q_lbl}_{at}",
                    "suite": "hp3",
                    "hypothesis": "HP3-BidirGate",
                    "kind": "stage1_only",
                    "quality_metric": q_met,
                    "s1_up_gate": g_spec,
                    "s1_dn_gate": g_spec,
                    "description": f"HP3 S1 max_up + min_down ponderados por qualidade OOF ({q_met}^{alpha:.2f})",
                }
            )

    # 2. Soft hinge & hard threshold quality gates in Stage 1
    for q0, q1, fl in [(0.20, 0.60, 0.20), (0.30, 0.70, 0.25), (0.25, 0.65, 0.0)]:
        tag = f"h_{int(q0*100)}_{int(q1*100)}_f{int(fl*100)}"
        gs = {"kind": "soft_hinge", "q_min": q0, "q_max": q1, "floor": fl}
        cfgs.append(
            {
                "id": f"hp3_s1_bidir_{tag}",
                "suite": "hp3",
                "hypothesis": "HP3-SoftHinge",
                "kind": "stage1_only",
                "s1_up_gate": gs,
                "s1_dn_gate": gs,
                "description": f"HP3 S1 rampa suave OOF [{q0:.2f}, {q1:.2f}] com piso {fl:.2f}",
            }
        )
    for tau, fl in [(0.35, 0.0), (0.50, 0.0), (0.50, 0.30)]:
        tag = f"tau{int(tau*100)}_f{int(fl*100)}"
        gs = {"kind": "hard_gate", "tau": tau, "floor": fl}
        cfgs.append(
            {
                "id": f"hp3_s1_up_hard_{tag}",
                "suite": "hp3",
                "hypothesis": "HP3-HardGate",
                "kind": "stage1_only",
                "s1_up_gate": gs,
                "description": f"HP3 S1 corte rígido em max_up para termos com OOF quality < {tau:.2f} (piso={fl:.2f})",
            }
        )

    # 3. Target Self-Trust adaptive triple blend: w_self(N) = clip(a + b*q_N)
    # Note: standard triple average has w_self = 1/3 = 0.3333
    for name, a, b in [
        ("trust_high_mild", 0.20, 0.25),     # q=0.2 -> 0.25, q=0.8 -> 0.40
        ("trust_high_strong", 0.10, 0.45),   # q=0.2 -> 0.19, q=0.8 -> 0.46
        ("trust_high_ steep", 0.05, 0.65),   # q=0.2 -> 0.18, q=0.8 -> 0.57
        ("inverse_falsif_ctrl", 0.50, -0.30),# Falsification control: trust poor models MORE!
    ]:
        clean_n = name.replace(" ", "")
        cfgs.append(
            {
                "id": f"hp3_s1_self_{clean_n}",
                "suite": "hp3",
                "hypothesis": "HP3-SelfTrust",
                "kind": "stage1_only",
                "s1_self_trust": {"a": a, "b": b, "min_w": 0.10, "max_w": 0.75},
                "description": f"HP3 S1 peso próprio adaptativo w_self = clip({a:.2f} + ({b:+.2f})*q_oof)",
            }
        )

    # 4. Combined Source Quality Gate + Target Self-Trust + Stage 2 cross-ontology
    cfgs.append(
        {
            "id": "hp3_s1_combined_gate_self",
            "suite": "hp3",
            "hypothesis": "HP3-Combined",
            "kind": "stage1_only",
            "s1_up_gate": {"kind": "power", "alpha": 0.50},
            "s1_dn_gate": {"kind": "power", "alpha": 0.50},
            "s1_self_trust": {"a": 0.20, "b": 0.25, "min_w": 0.15, "max_w": 0.60},
            "description": "HP3 S1 combinado: portas q^0.50 (up/down) + peso próprio adaptativo (0.20 + 0.25*q)",
        }
    )
    cfgs.append(
        {
            "id": "hp3_s2_cross_quality_gated",
            "suite": "hp3",
            "hypothesis": "HP3-Stage2Gate",
            "kind": "stage2",
            "relations": sorted(ALL_VALID_RELATIONS),
            "up_weights": "W_wide",
            "s2_mode": "bidir",
            "gamma": 0.25,
            "s2_up_gate": {"kind": "power", "alpha": 1.0},
            "s2_dn_gate": {"kind": "power", "alpha": 1.0},
            "description": "HP3 Estágio 2 (W_wide, gamma=0.25) ponderado pela qualidade OOF q^1.0 da origem",
        }
    )
    for prof, p_lbl in [("W_uniform", "unif"), ("W_wide", "wide")]:
        for q_m, q_l in [("oof_cwa_quality", "qcwa"), ("oof_raw_overall", "qov")]:
            for alpha in (0.50, 1.00):
                if p_lbl == "wide" and alpha == 1.00 and q_l == "qcwa":
                    continue
                at = f"a{int(round(alpha*100)):03d}"
                cfgs.append(
                    {
                        "id": f"hp3_s2_{p_lbl}_g050_{q_l}_{at}",
                        "suite": "hp3",
                        "hypothesis": "HP3-Stage2Gate",
                        "kind": "stage2",
                        "quality_metric": q_m,
                        "relations": sorted(ALL_VALID_RELATIONS),
                        "up_weights": prof,
                        "s2_mode": "bidir",
                        "gamma": 0.50,
                        "s2_up_gate": {"kind": "power", "alpha": alpha},
                        "s2_dn_gate": {"kind": "power", "alpha": alpha},
                        "description": f"HP3 Estágio 2 ({prof}, gamma=0.50) ponderado por qualidade OOF ({q_m}^{alpha:.2f})",
                    }
                )
    return cfgs


def build_suite_hp4_configs() -> list[dict[str, Any]]:
    """HP4 DeepLoc -> GO-CC Virtual-Node Anchoring across Mapping Variants, OOF Calibrations, Modes & Weights."""
    cfgs: list[dict[str, Any]] = []

    # 1. Compare the 4 Mapping Variants x 3 Calibration Regimes (`none`, `platt`, `isotonic`) at w=0.25
    for var in ("DL_Strict11", "DL_Cytosol11", "DL_NoCyto10", "DL_CytosolDualLysoTopo"):
        v_short = var.lower().replace("dl_", "")
        for cal in ("none", "platt", "isotonic"):
            for mode in ("dl_boost_up", "dl_blend_reprop", "dl_bidir_cap"):
                m_short = mode.replace("dl_", "")
                cfgs.append(
                    {
                        "id": f"hp4_{v_short}_{cal}_{m_short}_w025",
                        "suite": "hp4",
                        "hypothesis": f"HP4({var})",
                        "kind": "hp4_only",
                        "deeploc": {
                            "variant": var,
                            "calibration": cal,
                            "mode": mode,
                            "w_up": 0.25,
                            "w_down": 0.25,
                            "reprop_method": "pure_minmax_triple",
                        },
                        "description": f"HP4 {var} | cal={cal} | {mode} (w=0.25, reprop=triple)",
                    }
                )

    # 2. Full Weight Sweep {0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 1.00} on DL_Cytosol11 (raw vs isotonic)
    for cal in ("none", "isotonic"):
        for mode in ("dl_boost_up", "dl_blend_reprop", "dl_bidir_cap"):
            m_short = mode.replace("dl_", "")
            for w in (0.05, 0.10, 0.50, 0.75, 0.90, 1.00):
                wt = f"w{int(round(w*100)):03d}"
                cfgs.append(
                    {
                        "id": f"hp4_cytosol11_{cal}_{m_short}_{wt}",
                        "suite": "hp4",
                        "hypothesis": "HP4-WeightSweep",
                        "kind": "hp4_only",
                        "deeploc": {
                            "variant": "DL_Cytosol11",
                            "calibration": cal,
                            "mode": mode,
                            "w_up": w,
                            "w_down": min(w, 0.50),
                            "reprop_method": "min_down_then_triple" if mode == "dl_bidir_cap" else "pure_minmax_triple",
                        },
                        "description": f"HP4 DL_Cytosol11 | cal={cal} | {mode} (w={w:.2f})",
                    }
                )
    return cfgs


def run_leakfree_oof_optimization_hp2(
    cache_dir: Path,
    n_trials: int = 40,
    seed: int = 20261229,
    n_workers: int = 8,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """
    Section 6.3 / 6.6 Leak-Free OOF Continuous Optimization (`W_opt`):
    Samples `n_trials` continuous combinations of `(w_occurs, w_reg_pos, w_reg_neg, w_temporal, gamma, mode, cascade, frozen_mf)`
    and evaluates strictly on `split='oof_tune'` (`fold_0`, 0% Test overlap!), returning the #1 OOF config.
    """
    print(f"=== [OOF-Opt HP2] Running {n_trials} leak-free OOF random-search trials on fold_0 ===")
    ws_oof = Stage2LoadedWorkspace(cache_dir, split="oof_tune")
    rng = np.random.default_rng(seed)

    base_row, _ = evaluate_experiment_config(
        ws_oof,
        {
            "id": "s1_baseline_oof",
            "suite": "hp2_oof",
            "hypothesis": "S1-OOF-Control",
            "kind": "stage1_only",
            "stage1": "gobasic_all",
            "description": "OOF Baseline S1",
        },
        n_workers=n_workers,
    )
    print(f"  [OOF Baseline s1_baseline] AllGO_Mean={base_row['AllGO_Mean']}% (AllGO_all={base_row['AllGO_all']}%)")

    trials: list[dict[str, Any]] = []
    best_score = -1.0
    best_cfg: dict[str, Any] | None = None

    for t_i in range(n_trials):
        w_occ = round(float(rng.uniform(0.0, 1.0)), 3)
        w_rp = round(float(rng.uniform(0.0, 0.90)), 3)
        w_rn = round(float(rng.uniform(0.0, w_rp)), 3)
        w_tmp = round(float(rng.uniform(0.0, 0.50)), 3)
        gamma = round(float(np.exp(rng.uniform(np.log(0.03), np.log(0.80)))), 3)
        s2_mode = str(rng.choice(["up_only", "bidir"]))
        cascade = bool(rng.choice([True, False]))
        freeze_mf = bool(rng.choice([True, False]))

        wp = make_weight_profile(
            w_backbone=1.0,
            w_occurs=w_occ,
            w_reg_pos=w_rp,
            w_reg_neg=w_rn,
            w_temporal=w_tmp,
        )
        cand_cfg: dict[str, Any] = {
            "id": f"hp2_oof_trial_{t_i:03d}",
            "suite": "hp2",
            "hypothesis": "HP2-OOF-Opt",
            "kind": "stage2",
            "relations": sorted(ALL_VALID_RELATIONS),
            "up_weights": wp,
            "s2_mode": s2_mode,
            "cascade": cascade,
            "gamma": gamma,
            "frozen_tasks": ["MF"] if freeze_mf else [],
            "description": (
                f"W_opt OOF (occ={w_occ}, reg+={w_rp}, reg-={w_rn}, tmp={w_tmp}, "
                f"gamma={gamma}, mode={s2_mode}, casc={cascade}, freeze_MF={freeze_mf})"
            ),
        }
        r_oof, _ = evaluate_experiment_config(ws_oof, cand_cfg, n_workers=n_workers)
        sc = float(r_oof["AllGO_Mean"] or -1.0)
        trials.append({"trial": t_i, "oof_row": r_oof, "config": cand_cfg})
        if sc > best_score:
            best_score = sc
            best_cfg = dict(cand_cfg)
            print(
                f"  [OOF new best #{t_i:02d}] AllGO_Mean={sc:.3f}% (delta={sc - float(base_row['AllGO_Mean']):+.3f}%) | "
                f"{cand_cfg['description']}"
            )

    assert best_cfg is not None
    best_cfg["id"] = "hp2_w_opt_oof_winner"
    best_cfg["description"] = f"Vencedor OOF congelado ({n_trials} trials em fold_0): " + best_cfg["description"]
    return best_cfg, trials


def write_suite_and_master_reports(
    out_dir: Path,
    cache_dir: Path,
    suite_name: str,
    suite_configs: list[dict[str, Any]],
    *,
    is_suite_complete: bool,
) -> tuple[Path, Path]:
    """Aggregate completed JSON results for `suite_name` + update master tables & `outputs/reports/`."""
    manifest = json.loads((cache_dir / "stage2_manifest.json").read_text(encoding="utf-8"))
    u_mode = manifest["universe_mode"]
    res_dir = out_dir / f"results_{u_mode}"
    partial_dir = out_dir / "partial_reports"
    partial_dir.mkdir(parents=True, exist_ok=True)
    thrs = [float(x) for x in manifest["thresholds"]]

    # Always include `s1_baseline` and `raw` in every suite table if available for immediate delta reference!
    ref_ids = ["s1_baseline", "raw"]
    suite_ids = list(dict.fromkeys([*ref_ids, *[c["id"] for c in suite_configs]]))

    def _collect_rows(id_list: list[str] | None = None) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        files = [res_dir / f"{cid}.json" for cid in id_list] if id_list is not None else sorted(res_dir.glob("*.json"))
        for fp in files:
            if not fp.is_file():
                continue
            try:
                pay = json.loads(fp.read_text(encoding="utf-8"))
                if pay.get("cache_signature") == manifest["cache_signature"]:
                    rows.append(pay["row"])
            except Exception:
                continue
        return rows

    suite_rows = _collect_rows(suite_ids)
    all_rows = _collect_rows(None)

    base_mean = next((r["AllGO_Mean"] for r in all_rows if r["id"] == "s1_baseline"), None)
    for r_list in (suite_rows, all_rows):
        for r in r_list:
            if base_mean is not None and r.get("AllGO_Mean") is not None:
                r["Delta_vs_S1"] = round(float(r["AllGO_Mean"]) - float(base_mean), 3)
            else:
                r["Delta_vs_S1"] = None
        r_list.sort(
            key=lambda x: (
                x["AllGO_Mean"] if x.get("AllGO_Mean") is not None else -1.0,
                x.get("AllGO_all") if x.get("AllGO_all") is not None else -1.0,
            ),
            reverse=True,
        )

    cols = ["id", "hypothesis", "AllGO_Mean", "Delta_vs_S1", "GO_TPR_Viol_Pct"]
    for th in thrs:
        cols.append(f"AllGO_{_fmt_thr_tag(th)}")
    for th in thrs:
        tg = _fmt_thr_tag(th)
        for t_u in GO_TASKS:
            cols.append(f"{t_u}_{tg}")
    cols.extend(["eval_sec", "description"])

    suite_num = {"hp1": "01", "hp2": "02", "hp3": "03", "hp4": "04", "synergy": "05"}.get(suite_name, "99")
    suite_stem = f"{suite_num}_{suite_name}_{u_mode}"
    s_tsv = partial_dir / f"{suite_stem}.tsv"
    s_csv = partial_dir / f"{suite_stem}.csv"
    s_md = partial_dir / f"{suite_stem}.md"

    def _atomic_write_text(target: Path, content: str) -> None:
        tmp = target.with_name(f"{target.name}.tmp.{os.getpid()}")
        tmp.write_text(content, encoding="utf-8")
        tmp.replace(target)

    def _atomic_write_csv(df_in: pl.DataFrame, target: Path, sep: str = ",") -> None:
        tmp = target.with_name(f"{target.name}.tmp.{os.getpid()}")
        df_in.write_csv(tmp, separator=sep)
        tmp.replace(target)

    if suite_rows:
        df_s = pl.DataFrame([{c: r.get(c) for c in cols} for r in suite_rows])
        _atomic_write_csv(df_s, s_tsv, sep="\t")
        _atomic_write_csv(df_s, s_csv, sep=",")

    status_lbl = "CONCLUÍDO" if is_suite_complete else "EM ANDAMENTO (PARCIAL)"
    disp_cols = [c for c in cols if c not in ("eval_sec", "description")]

    def _render_md_table(title: str, rows_in: list[dict[str, Any]], sub_note: str) -> str:
        lines = [
            f"# {title}",
            "",
            f"- **Status:** `{status_lbl}` | **Atualizado em:** `{datetime.now().isoformat(timespec='seconds')}`",
            f"- **Universo:** `{u_mode}` | **Configurações avaliadas nesta tabela:** `{len(rows_in)}`",
            f"- {sub_note}",
            "",
            "| # | " + " | ".join(disp_cols) + " |",
            "|---:|---|---|" + "|".join(["---:"] * (len(disp_cols) - 2)) + "|",
        ]
        for idx, r in enumerate(rows_in, start=1):
            cells = []
            for c in disp_cols:
                v = r.get(c)
                if c == "id":
                    cells.append(f"`{v}`")
                elif c == "hypothesis":
                    cells.append(str(v or "—"))
                elif v is None:
                    cells.append("—")
                elif c == "Delta_vs_S1":
                    cells.append(f"{float(v):+.3f} pp")
                elif c == "GO_TPR_Viol_Pct":
                    cells.append(f"{float(v):.3f}%")
                else:
                    cells.append(f"{float(v):.2f}%")
            lines.append(f"| {idx} | " + " | ".join(cells) + " |")
        lines.extend(["", "## Descrições das Configurações", "", "| ID | Hipótese | Descrição |", "|---|---|---|"])
        for r in rows_in:
            lines.append(f"| `{r['id']}` | {r.get('hypothesis','')} | {r.get('description','')} |")
        return "\n".join(lines) + "\n"

    _atomic_write_text(
        s_md,
        _render_md_table(
            f"Relatório Parcial ({suite_num}) — Suíte `{suite_name.upper()}` (`{u_mode}`)",
            suite_rows,
            "**Delta_vs_S1:** diferença em pontos percentuais (`pp`) contra `s1_baseline` (`pure_minmax_triple` em `go-basic.obo`).",
        ),
    )

    # Update master table + mirror partial live summary to `outputs/reports/`
    m_tsv = out_dir / f"stage2_master_table_{u_mode}.tsv"
    m_md = out_dir / f"stage2_master_table_{u_mode}.md"
    if all_rows:
        _atomic_write_csv(pl.DataFrame([{c: r.get(c) for c in cols} for r in all_rows]), m_tsv, sep="\t")
        master_md_txt = _render_md_table(
            f"Tabela Mestre Consolidada (Estágio 2 Multi-Relacional — `{u_mode}`)",
            all_rows,
            "Ranking global consolidado de todas as hipóteses testadas até o momento, ordenado por `AllGO_Mean`.",
        )
        _atomic_write_text(m_md, master_md_txt)
        rep_dir = PROJECT_ROOT / "outputs" / "reports"
        rep_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(rep_dir / f"2026-12-29_stage2_live_master_table_{u_mode}.md", master_md_txt)

    return s_tsv, s_md


def run_worker_batch(
    out_dir: Path,
    cache_dir: Path,
    batch_json: Path,
) -> None:
    """Slurm CPU worker entrypoint: evaluates a batch of configs sharing one loaded workspace."""
    manifest = json.loads((cache_dir / "stage2_manifest.json").read_text(encoding="utf-8"))
    u_mode = manifest["universe_mode"]
    res_dir = out_dir / f"results_{u_mode}"
    res_dir.mkdir(parents=True, exist_ok=True)

    payload = json.loads(batch_json.read_text(encoding="utf-8"))
    configs: list[dict[str, Any]] = payload["configs"]
    n_workers = max(1, min(12, int(os.environ.get("SLURM_CPUS_PER_TASK") or os.cpu_count() or 1)))

    t_l = time.time()
    ws = Stage2LoadedWorkspace(cache_dir, split="test")
    print(f"[batch-worker] Loaded Stage 2 workspace ({u_mode}) in {time.time() - t_l:.1f}s; running {len(configs)} configs (workers={n_workers})")

    for idx, cfg in enumerate(configs, start=1):
        cid = cfg["id"]
        out_p = res_dir / f"{cid}.json"
        if out_p.is_file():
            try:
                if json.loads(out_p.read_text(encoding="utf-8")).get("cache_signature") == manifest["cache_signature"]:
                    print(f"  [{idx}/{len(configs)}] [skip] {cid} already computed")
                    continue
            except Exception:
                pass
        row, details = evaluate_experiment_config(ws, cfg, n_workers=n_workers)
        tmp_p = out_p.with_suffix(".json.tmp")
        tmp_p.write_text(
            json.dumps(
                {
                    "cache_signature": manifest["cache_signature"],
                    "completed_at": datetime.now().isoformat(timespec="seconds"),
                    "id": cid,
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
        print(
            f"  [{idx}/{len(configs)}] {cid:<34} | AllGO_Mean={row['AllGO_Mean']}% | "
            f"AllGO_all={row['AllGO_all']}% | MF={row['MF_all']}% BP={row['BP_all']}% CC={row['CC_all']}% | "
            f"TPR={row['GO_TPR_Viol_Pct']:.3f}% ({row['eval_sec']:.1f}s)"
        )


def _squeue_active(job_ids: list[str]) -> dict[str, str]:
    if not job_ids:
        return {}
    res = subprocess.run(["squeue", "-h", "-j", ",".join(job_ids), "-o", "%i %T"], capture_output=True, text=True)
    out = {}
    for ln in res.stdout.splitlines():
        pts = ln.strip().split()
        if len(pts) >= 2:
            out[pts[0]] = pts[1]
    return out


def orchestrate_suite_slurm(
    out_dir: Path,
    cache_dir: Path,
    suite_name: str,
    configs: list[dict[str, Any]],
    *,
    n_jobs: int = 6,
    worker_cpus: int = 12,
    worker_mem: str = "48G",
    worker_time: str = "01:00:00",
    poll_sec: int = 12,
) -> tuple[Path, Path]:
    """Shard pending `configs` across `n_jobs` parallel NPAD CPU Slurm jobs and update partial reports live."""
    manifest = json.loads((cache_dir / "stage2_manifest.json").read_text(encoding="utf-8"))
    u_mode = manifest["universe_mode"]
    cache_sig = manifest["cache_signature"]
    res_dir = out_dir / f"results_{u_mode}"
    res_dir.mkdir(parents=True, exist_ok=True)
    batch_dir = out_dir / "batches" / f"{suite_name}_{u_mode}"
    batch_dir.mkdir(parents=True, exist_ok=True)

    pending: list[dict[str, Any]] = []
    done_ids: set[str] = set()
    for c in configs:
        fp = res_dir / f"{c['id']}.json"
        if fp.is_file():
            try:
                if json.loads(fp.read_text(encoding="utf-8")).get("cache_signature") == cache_sig:
                    done_ids.add(c["id"])
                    continue
            except Exception:
                pass
        pending.append(c)

    if not pending:
        print(f"[{suite_name}] All {len(configs)} configs already completed for cache {cache_sig}!")
        return write_suite_and_master_reports(out_dir, cache_dir, suite_name, configs, is_suite_complete=True)

    actual_jobs = min(n_jobs, len(pending))
    shards: list[list[dict[str, Any]]] = [[] for _ in range(actual_jobs)]
    for i, cfg in enumerate(pending):
        shards[i % actual_jobs].append(cfg)

    cpu_runner = BIN_DIR / "npad_cpu_runner.py"
    this_script = Path(__file__).resolve()
    job_ids: list[str] = []

    print(
        f"=== [Orchestrator:{suite_name}] Submitting {actual_jobs} parallel Slurm CPU jobs "
        f"for {len(pending)} pending configs (done={len(done_ids)}/{len(configs)}) ==="
    )
    for s_i, shard in enumerate(shards):
        b_path = batch_dir / f"shard_{s_i:02d}.json"
        b_path.write_text(json.dumps({"suite": suite_name, "configs": shard}, indent=2) + "\n", encoding="utf-8")
        cmd = [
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
            f"pprism_s2_{suite_name}_{s_i:02d}",
            "--",
            "python",
            "-u",
            str(this_script),
            "worker-batch",
            "--out-dir",
            str(out_dir),
            "--cache-dir",
            str(cache_dir),
            "--batch-json",
            str(b_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Failed submitting shard {s_i}: {res.stderr}\n{res.stdout}")
        m = re.search(r"Submitted batch job\s+(\d+)", res.stdout)
        if not m:
            raise RuntimeError(f"Could not parse job ID from:\n{res.stdout}")
        jid = m.group(1)
        job_ids.append(jid)
        print(f"  [submitted] shard {s_i:02d} ({len(shard)} configs) -> Slurm job {jid}")

    all_ids = [c["id"] for c in configs]
    while len(done_ids) < len(all_ids):
        newly: list[str] = []
        for cid in all_ids:
            if cid in done_ids:
                continue
            fp = res_dir / f"{cid}.json"
            if fp.is_file():
                try:
                    if json.loads(fp.read_text(encoding="utf-8")).get("cache_signature") == cache_sig:
                        newly.append(cid)
                except Exception:
                    pass
        if newly:
            done_ids.update(newly)
            is_done = len(done_ids) == len(all_ids)
            write_suite_and_master_reports(out_dir, cache_dir, suite_name, configs, is_suite_complete=is_done)
            for cid in newly:
                r = json.loads((res_dir / f"{cid}.json").read_text(encoding="utf-8"))["row"]
                print(
                    f"  [done {len(done_ids)}/{len(all_ids)}] {cid:<34} | AllGO_Mean={r['AllGO_Mean']}% | "
                    f"AllGO_all={r['AllGO_all']}% | TPR={r['GO_TPR_Viol_Pct']:.3f}%"
                )
            if is_done:
                break
        if not _squeue_active(job_ids):
            time.sleep(2)
            for cid in all_ids:
                if cid not in done_ids and (res_dir / f"{cid}.json").is_file():
                    done_ids.add(cid)
            break
        time.sleep(poll_sec)

    s_tsv, s_md = write_suite_and_master_reports(
        out_dir, cache_dir, suite_name, configs, is_suite_complete=(len(done_ids) == len(all_ids))
    )
    missing = [cid for cid in all_ids if cid not in done_ids]
    if missing:
        raise RuntimeError(f"Suite '{suite_name}' jobs exited with {len(missing)} missing configs: {missing[:10]}")
    print(f"=== [Orchestrator:{suite_name}] Completed {len(done_ids)}/{len(all_ids)} configs -> {s_md} ===")
    return s_tsv, s_md


def get_suite_configs(suite_name: str, custom_json: Path | None = None) -> list[dict[str, Any]]:
    if custom_json is not None:
        return json.loads(custom_json.read_text(encoding="utf-8"))["configs"]
    if suite_name == "hp1":
        return build_suite_hp1_configs()
    if suite_name == "hp2":
        return build_suite_hp2_grid_configs()
    if suite_name == "hp3":
        return build_suite_hp3_configs()
    if suite_name == "hp4":
        return build_suite_hp4_configs()
    raise ValueError(f"Unknown built-in suite '{suite_name}' (pass --custom-configs-json for dynamic suites).")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 2 Multi-Relational GO Hierarchical Regularization Suite.")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare", help="Prepare Stage 2 OOF + Test evaluation cache.")
    p_prep.add_argument("--experiment-dir", type=Path, required=True)
    p_prep.add_argument("--out-dir", type=Path, required=True)
    p_prep.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    p_prep.add_argument("--prepared-targets-root", type=Path, default=PROJECT_ROOT / "outputs" / "prepared_targets")
    p_prep.add_argument("--universe", choices=["sec67", "full", "both"], default="both")
    p_prep.add_argument("--oof-tune-fold", type=int, default=0)
    p_prep.add_argument("--force-rebuild", action="store_true")

    p_wb = sub.add_parser("worker-batch", help="Internal Slurm worker batch runner.")
    p_wb.add_argument("--out-dir", type=Path, required=True)
    p_wb.add_argument("--cache-dir", type=Path, required=True)
    p_wb.add_argument("--batch-json", type=Path, required=True)

    p_oof = sub.add_parser("oof-opt-hp2", help="Run leak-free OOF random search for HP2 W_opt and evaluate winner on Test.")
    p_oof.add_argument("--out-dir", type=Path, required=True)
    p_oof.add_argument("--cache-dir", type=Path, required=True)
    p_oof.add_argument("--n-trials", type=int, default=40)
    p_oof.add_argument("--seed", type=int, default=20261229)

    p_run = sub.add_parser("run-suite", help="Orchestrate a hypothesis suite across parallel Slurm CPU workers.")
    p_run.add_argument("--suite", type=str, required=True)
    p_run.add_argument("--out-dir", type=Path, required=True)
    p_run.add_argument("--cache-dir", type=Path, required=True)
    p_run.add_argument("--custom-configs-json", type=Path, default=None)
    p_run.add_argument("--n-jobs", type=int, default=6)
    p_run.add_argument("--worker-cpus", type=int, default=12)
    p_run.add_argument("--worker-mem", type=str, default="48G")
    p_run.add_argument("--worker-time", type=str, default="01:00:00")
    p_run.add_argument("--poll-sec", type=int, default=10)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.cmd == "prepare":
        prepare_stage2_cache(
            exp_dir=args.experiment_dir,
            out_dir=args.out_dir,
            data_dir=args.data_dir,
            prepared_targets_root=args.prepared_targets_root,
            universe_mode=args.universe,
            oof_tune_fold=args.oof_tune_fold,
            force_rebuild=args.force_rebuild,
        )
        return

    if args.cmd == "worker-batch":
        run_worker_batch(args.out_dir.resolve(), args.cache_dir.resolve(), args.batch_json.resolve())
        return

    if args.cmd == "oof-opt-hp2":
        out_dir = args.out_dir.resolve()
        cache_dir = args.cache_dir.resolve()
        n_w = max(1, min(12, int(os.environ.get("SLURM_CPUS_PER_TASK") or os.cpu_count() or 1)))
        best_cfg, trials = run_leakfree_oof_optimization_hp2(
            cache_dir=cache_dir,
            n_trials=args.n_trials,
            seed=args.seed,
            n_workers=n_w,
        )
        oof_log_p = out_dir / "partial_reports" / "02b_hp2_oof_opt_trials.json"
        oof_log_p.parent.mkdir(parents=True, exist_ok=True)
        oof_log_p.write_text(json.dumps({"winner": best_cfg, "trials": trials}, indent=2) + "\n", encoding="utf-8")

        # Evaluate frozen OOF winner ONCE on Test!
        ws_te = Stage2LoadedWorkspace(cache_dir, split="test")
        manifest = ws_te.manifest
        res_dir = out_dir / f"results_{manifest['universe_mode']}"
        res_dir.mkdir(parents=True, exist_ok=True)
        row, details = evaluate_experiment_config(ws_te, best_cfg, n_workers=n_w)
        out_p = res_dir / f"{best_cfg['id']}.json"
        out_p.write_text(
            json.dumps(
                {
                    "cache_signature": manifest["cache_signature"],
                    "completed_at": datetime.now().isoformat(timespec="seconds"),
                    "id": best_cfg["id"],
                    "row": row,
                    "details": details,
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"[OOF-Opt Winner on TEST] {best_cfg['id']} -> AllGO_Mean={row['AllGO_Mean']}% (AllGO_all={row['AllGO_all']}%)")
        return

    if args.cmd == "run-suite":
        cfgs = get_suite_configs(args.suite, args.custom_configs_json)
        orchestrate_suite_slurm(
            out_dir=args.out_dir.resolve(),
            cache_dir=args.cache_dir.resolve(),
            suite_name=args.suite,
            configs=cfgs,
            n_jobs=args.n_jobs,
            worker_cpus=args.worker_cpus,
            worker_mem=args.worker_mem,
            worker_time=args.worker_time,
            poll_sec=args.poll_sec,
        )
        return


if __name__ == "__main__":
    main()

