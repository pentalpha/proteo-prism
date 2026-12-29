"""
Per-column (per-GO-term) evaluation and matched-term intersection analysis for Phase 1 / Optimization A1.

Computes individual metrics for every trained GO term directly from saved prediction
parquets (`predictions/*_val_preds.parquet` and `predictions/*_test_preds.parquet`)
and semi-ready target matrices (`outputs/prepared_targets/...`) WITHOUT retraining:
  - Applies official GO hierarchy normalization (`calc_normalized_y_pred`) at the
    full cluster level first (matching official evaluation), then evaluates each
    target column individually.
  - Safely returns `None` for per-term OWA metrics (`OWA MCC`, `OWA AUPRC`, `OWA Fmax`,
    `OWA Score`) whenever a term lacks sufficient positive or explicit negative (`0.0`)
    annotations in `y_owa`, avoiding division-by-zero or degenerate 0.0 / 1.0 artifacts.
  - Caches per-experiment results in `<exp_dir>/per_term_metrics.json`.
  - Computes:
      1. Exact N-way intersection comparison across all provided experiments.
      2. Key multi-experiment intersection comparisons around peaks (e.g. 40-50 and 120-130)
         when the 6-way intersection of independent 8% samples is empty.
      3. Full pairwise exact-intersection delta matrices (`terms(A) & terms(B)`).
      4. Paired fixed-effects decomposition (`score_{r,t} = regime_effect_r + term_ease_t`)
         to separate true cluster-size effect from term-selection difficulty bias.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score

from proteo_prism.gene_ontology import calc_normalized_y_pred, create_ontology_dictionaries_full
from proteo_prism.optimization_utils import evaluate_predictions_filtered
from proteo_prism.phase1_data import load_go_ia_dict

PER_TERM_CACHE_VERSION = 2


def resolve_class_scores_with_cluster_placeholders(
    raw_test_col: dict[str, Any] | None,
    raw_oof_col: dict[str, Any] | None,
    cluster_test_metrics: dict[str, Any] | None,
    cluster_oof_metrics: dict[str, Any] | None,
) -> dict[str, Any]:
    """
    Canonical rule for class-specific Test scores (`Overall Score`, `OWA Score`, `CWA Score`):
      1. Never compute `Overall Score` from CWA alone (`Overall Score` is always
         `0.5 * (OWA Score + CWA Score)`).
      2. If the class is sufficiently represented on the Test set (`raw_test_col['CWA Score']`
         is available):
           - `CWA`: use the class's individual Test CWA metrics.
           - `OWA`: default to the cluster's Test OWA metrics as placeholders; if the class's
             individual Test OWA metrics can be calculated, replace with those.
      3. Only when the class is NOT represented enough on the Test set (`raw_test_col['CWA Score']`
         is `None`), switch to Validation OOF with the same placeholder logic:
           - `CWA`: use the class's individual OOF CWA if calculable, else cluster OOF CWA.
           - `OWA`: default to cluster OOF OWA; if individual OOF OWA is calculable, replace with it.
      4. If OOF is unavailable as well, fall back to the cluster's Test metrics.
    """
    te_col = raw_test_col or {}
    va_col = raw_oof_col or {}
    cl_te = cluster_test_metrics or {}
    cl_va = cluster_oof_metrics or {}

    def _pick_triplet(
        src: dict[str, Any],
        prefix: str,
    ) -> tuple[float, float, float, float] | None:
        sc = src.get(f"{prefix} Score")
        if sc is None:
            return None
        mcc = src.get(f"{prefix} MCC")
        ap = src.get(f"{prefix} AUPRC")
        fm = src.get(f"{prefix} Fmax")
        sc_f = float(sc)
        return (
            float(mcc) if mcc is not None else sc_f,
            float(ap) if ap is not None else sc_f,
            float(fm) if fm is not None else sc_f,
            sc_f,
        )

    te_cwa = _pick_triplet(te_col, "CWA")
    if te_cwa is not None:
        # Class is represented on the Test set
        cwa_mcc, cwa_auprc, cwa_fmax, cwa_score = te_cwa
        cwa_src = "class_test"

        te_owa = _pick_triplet(te_col, "OWA")
        if te_owa is not None:
            owa_mcc, owa_auprc, owa_fmax, owa_score = te_owa
            owa_src = "class_test"
        else:
            cl_te_owa = _pick_triplet(cl_te, "OWA") or _pick_triplet(cl_va, "OWA")
            if cl_te_owa is None:
                raise ValueError("Cluster placeholder OWA metrics are missing for Test resolution.")
            owa_mcc, owa_auprc, owa_fmax, owa_score = cl_te_owa
            owa_src = "cluster_test" if _pick_triplet(cl_te, "OWA") is not None else "cluster_oof_val"
        eval_split = "test"
    else:
        # Class not represented enough on Test -> use Validation OOF with cluster placeholders
        va_cwa = _pick_triplet(va_col, "CWA")
        cl_va_cwa = _pick_triplet(cl_va, "CWA") or _pick_triplet(cl_te, "CWA")
        if va_cwa is not None:
            cwa_mcc, cwa_auprc, cwa_fmax, cwa_score = va_cwa
            cwa_src = "class_oof_val"
            eval_split = "oof_val"
        elif cl_va_cwa is not None:
            cwa_mcc, cwa_auprc, cwa_fmax, cwa_score = cl_va_cwa
            cwa_src = "cluster_oof_val" if _pick_triplet(cl_va, "CWA") is not None else "cluster_test"
            eval_split = "oof_val" if _pick_triplet(cl_va, "CWA") is not None else "cluster_test_fallback"
        else:
            raise ValueError("Neither class nor cluster CWA metrics available across Test or OOF.")

        va_owa = _pick_triplet(va_col, "OWA")
        cl_va_owa = _pick_triplet(cl_va, "OWA") or _pick_triplet(cl_te, "OWA")
        if va_owa is not None and eval_split == "oof_val":
            owa_mcc, owa_auprc, owa_fmax, owa_score = va_owa
            owa_src = "class_oof_val"
        elif cl_va_owa is not None:
            owa_mcc, owa_auprc, owa_fmax, owa_score = cl_va_owa
            owa_src = "cluster_oof_val" if _pick_triplet(cl_va, "OWA") is not None else "cluster_test"
        else:
            raise ValueError("Neither class nor cluster OWA metrics available across OOF or Test.")

    overall_score = 0.5 * (owa_score + cwa_score)
    return {
        "eval_split": eval_split,
        "cwa_source": cwa_src,
        "owa_source": owa_src,
        "eval_source": f"{eval_split}(cwa:{cwa_src},owa:{owa_src})",
        "OWA MCC": round(owa_mcc, 6),
        "OWA AUPRC": round(owa_auprc, 6),
        "OWA Fmax": round(owa_fmax, 6),
        "OWA Score": round(owa_score, 6),
        "CWA MCC": round(cwa_mcc, 6),
        "CWA AUPRC": round(cwa_auprc, 6),
        "CWA Fmax": round(cwa_fmax, 6),
        "CWA Score": round(cwa_score, 6),
        "Overall Score": round(overall_score, 6),
    }


def compute_cluster_class_test_scores(
    y_test_pred: np.ndarray,
    labels: list[str],
    y_test_cwa: np.ndarray,
    y_test_owa: np.ndarray,
    cluster_test_metrics: dict[str, Any],
    *,
    task_name: str,
    cluster_id: str,
    is_deeploc: bool = False,
    min_positives: int = 5,
    val_preds_parquet: Path | None = None,
    target_dir: Path | None = None,
    cluster_oof_metrics: dict[str, Any] | None = None,
    weights: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """
    Compute class-specific test scores (`class_overall_score`, `class_owa_score`,
    `class_cwa_score`) for all classes in a trained cluster, strictly following the
    canonical `AGENTS.md` cluster-placeholder OWA/OOF rule.

    Only loads Validation OOF predictions/targets when at least one class in the
    cluster lacks sufficient Test representation (`n_test_cwa_pos < min_positives`).
    """
    y_tp = np.asarray(y_test_pred, dtype=np.float32)
    y_tc = np.asarray(y_test_cwa, dtype=np.float32)
    y_to = np.asarray(y_test_owa, dtype=np.float32)
    if is_deeploc:
        in_dl = ~np.isnan(y_to).all(axis=1)
        if np.any(in_dl):
            y_tp, y_tc, y_to = y_tp[in_dl], y_tc[in_dl], y_to[in_dl]

    raw_te_list = compute_per_column_metrics_matrix(
        y_tp, labels, y_tc, y_to, {}, min_positives=min_positives
    )
    raw_te_map = {d["term"]: d for d in raw_te_list}

    needs_oof = any(d.get("CWA Score") is None for d in raw_te_list)
    raw_oof_map: dict[str, dict[str, Any]] = {}
    cl_oof = dict(cluster_oof_metrics or {})

    if needs_oof and val_preds_parquet is not None and target_dir is not None and val_preds_parquet.is_file():
        try:
            vdf = pl.read_parquet(val_preds_parquet, columns=["id", "val_split_id", "oof_pred"]).filter(
                pl.col("oof_pred").is_not_null()
            )
            if vdf.height > 0:
                split_ids = sorted(int(s) for s in vdf["val_split_id"].unique().to_list())
                p_chunks, c_chunks, o_chunks = [], [], []
                for k in split_ids:
                    ft_p = target_dir / f"fold_{k}_val_targets.parquet"
                    if not ft_p.is_file():
                        continue
                    sub = vdf.filter(pl.col("val_split_id") == k)
                    sub_ids = sub["id"].to_list()
                    _, s_cwa, s_owa = _load_Cluster_target_arrays(ft_p, expected_ids=sub_ids)
                    s_col = sub["oof_pred"]
                    s_pred = (
                        s_col.to_numpy().astype(np.float32, copy=False)
                        if isinstance(s_col.dtype, pl.Array)
                        else np.stack(s_col.to_list()).astype(np.float32, copy=False)
                    )
                    p_chunks.append(s_pred)
                    c_chunks.append(s_cwa)
                    o_chunks.append(s_owa)
                if p_chunks:
                    y_vp = np.concatenate(p_chunks, axis=0)
                    y_vc = np.concatenate(c_chunks, axis=0)
                    y_vo = np.concatenate(o_chunks, axis=0)
                    if is_deeploc:
                        in_dl_v = ~np.isnan(y_vo).all(axis=1)
                        if np.any(in_dl_v):
                            y_vp, y_vc, y_vo = y_vp[in_dl_v], y_vc[in_dl_v], y_vo[in_dl_v]
                    if not cl_oof or cl_oof.get("OWA Score") is None or cl_oof.get("CWA Score") is None:
                        w_arr = (
                            np.asarray(weights, dtype=np.float64)
                            if weights is not None
                            else np.ones(len(labels), dtype=np.float64)
                        )
                        cl_oof = evaluate_predictions_filtered(
                            y_pred=y_vp,
                            labels=labels,
                            y_eval_cafa=y_vc,
                            y_eval_owa=y_vo,
                            weights=w_arr,
                            is_deeploc=is_deeploc,
                            min_positives=min_positives,
                            normalize_go=False,
                        )
                    raw_oof_list = compute_per_column_metrics_matrix(
                        y_vp, labels, y_vc, y_vo, {}, min_positives=min_positives
                    )
                    raw_oof_map = {d["term"]: d for d in raw_oof_list}
        except Exception:
            pass

    out_rows: list[dict[str, Any]] = []
    t_upper = str(task_name).upper()
    for lbl in labels:
        resolved = resolve_class_scores_with_cluster_placeholders(
            raw_test_col=raw_te_map.get(lbl),
            raw_oof_col=raw_oof_map.get(lbl),
            cluster_test_metrics=cluster_test_metrics,
            cluster_oof_metrics=cl_oof,
        )
        out_rows.append(
            {
                "class_code": str(lbl),
                "task": t_upper,
                "cluster_id": str(cluster_id),
                "class_overall_score": resolved["Overall Score"],
                "class_owa_score": resolved["OWA Score"],
                "class_cwa_score": resolved["CWA Score"],
            }
        )
    return out_rows


def _load_Cluster_target_arrays(
    parquet_path: Path,
    expected_ids: list[str] | None = None,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Load `id`, `y_cwa`, `y_owa` from a prepared target parquet, aligned to `expected_ids`."""
    df = pl.read_parquet(parquet_path, columns=["id", "y_cwa", "y_owa"])
    ids = df["id"].to_list()
    y_cwa = df["y_cwa"].to_numpy().astype(np.float32, copy=False)
    y_owa = df["y_owa"].to_numpy().astype(np.float32, copy=False)

    if expected_ids is not None and ids != expected_ids:
        idx_map = {pid: i for i, pid in enumerate(ids)}
        order = [idx_map[pid] for pid in expected_ids]
        y_cwa = y_cwa[order]
        y_owa = y_owa[order]
        ids = expected_ids

    return ids, y_cwa, y_owa


def compute_per_column_metrics_matrix(
    y_pred_norm: np.ndarray,
    labels: list[str],
    y_cwa: np.ndarray,
    y_owa: np.ndarray,
    ia_weights: dict[str, float],
    min_positives: int = 5,
    min_negatives: int = 1,
    cluster_placeholder_metrics: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """
    Vectorized per-column computation of CWA and OWA metrics matching `custom_statistics.py`.

    Thresholds match official definitions:
      - MCC: 120 thresholds in [0, 1] (`mcc_bycol_weighted_masked`)
      - CWA Fmax: 120 thresholds in [0, 1] (`faster_fmax_weighted` on 1 column)
      - OWA Fmax: 100 thresholds in [0.01, 0.99] (`calculate_weighted_micro_fmax` on 1 column)
      - AUPRC: `sklearn.metrics.average_precision_score` on non-NaN rows

    Returns a list of dicts (one per GO term in `labels`), using `None` whenever a metric
    is undefined (e.g. `n_pos < min_positives` or `n_neg < min_negatives` in OWA).
    """
    n_samples, n_cols = y_pred_norm.shape
    ths_120 = np.linspace(0.0, 1.0, 120, dtype=np.float32)[:, None, None]
    ths_100 = np.linspace(0.01, 0.99, 100, dtype=np.float32)[:, None, None]

    # --- Vectorized CWA confusion counts across 120 thresholds ---
    cwa_pos_mask = y_cwa >= 0.5
    cwa_neg_mask = ~cwa_pos_mask
    n_cwa_pos = cwa_pos_mask.sum(axis=0).astype(int)
    n_cwa_neg = cwa_neg_mask.sum(axis=0).astype(int)

    pred_120 = y_pred_norm[None, :, :] > ths_120  # (120, N, C)
    tp_cwa = np.sum(pred_120 & cwa_pos_mask[None, :, :], axis=1).astype(np.float64)
    fp_cwa = np.sum(pred_120 & cwa_neg_mask[None, :, :], axis=1).astype(np.float64)
    fn_cwa = np.sum((~pred_120) & cwa_pos_mask[None, :, :], axis=1).astype(np.float64)
    tn_cwa = np.sum((~pred_120) & cwa_neg_mask[None, :, :], axis=1).astype(np.float64)

    with np.errstate(divide="ignore", invalid="ignore"):
        prec_cwa = np.where(tp_cwa + fp_cwa > 0, tp_cwa / (tp_cwa + fp_cwa), 0.0)
        rec_cwa = np.where(tp_cwa + fn_cwa > 0, tp_cwa / (tp_cwa + fn_cwa), 0.0)
        f1_cwa = np.where(prec_cwa + rec_cwa > 0, 2.0 * prec_cwa * rec_cwa / (prec_cwa + rec_cwa), 0.0)
        cwa_fmax_all = np.max(f1_cwa, axis=0)

        num_cwa = (tp_cwa * tn_cwa) - (fp_cwa * fn_cwa)
        den_cwa = np.sqrt((tp_cwa + fp_cwa) * (tp_cwa + fn_cwa) * (tn_cwa + fp_cwa) * (tn_cwa + fn_cwa))
        mcc_cwa = np.where(den_cwa > 0, num_cwa / den_cwa, 0.0)
        cwa_mcc_all = np.max(mcc_cwa, axis=0)

    # --- Vectorized OWA confusion counts (NaN-masked) ---
    owa_valid = ~np.isnan(y_owa)
    owa_pos_mask = owa_valid & (y_owa >= 0.5)
    owa_neg_mask = owa_valid & (y_owa < 0.5)
    n_owa_pos = owa_pos_mask.sum(axis=0).astype(int)
    n_owa_neg = owa_neg_mask.sum(axis=0).astype(int)

    # OWA MCC uses 120 thresholds in [0, 1]
    tp_owa_120 = np.sum(pred_120 & owa_pos_mask[None, :, :], axis=1).astype(np.float64)
    fp_owa_120 = np.sum(pred_120 & owa_neg_mask[None, :, :], axis=1).astype(np.float64)
    fn_owa_120 = np.sum((~pred_120) & owa_pos_mask[None, :, :], axis=1).astype(np.float64)
    tn_owa_120 = np.sum((~pred_120) & owa_neg_mask[None, :, :], axis=1).astype(np.float64)

    with np.errstate(divide="ignore", invalid="ignore"):
        num_owa = (tp_owa_120 * tn_owa_120) - (fp_owa_120 * fn_owa_120)
        den_owa = np.sqrt(
            (tp_owa_120 + fp_owa_120)
            * (tp_owa_120 + fn_owa_120)
            * (tn_owa_120 + fp_owa_120)
            * (tn_owa_120 + fn_owa_120)
        )
        mcc_owa = np.where(den_owa > 0, num_owa / den_owa, 0.0)
        owa_mcc_all = np.max(mcc_owa, axis=0)

    # OWA Fmax uses 100 thresholds in [0.01, 0.99] (strict y_owa == 1.0)
    owa_strict_pos = owa_valid & (y_owa == 1.0)
    owa_strict_neg = owa_valid & (y_owa != 1.0)
    pred_100 = y_pred_norm[None, :, :] > ths_100  # (100, N, C)
    tp_owa_100 = np.sum(pred_100 & owa_strict_pos[None, :, :], axis=1).astype(np.float64)
    fp_owa_100 = np.sum(pred_100 & owa_strict_neg[None, :, :], axis=1).astype(np.float64)
    fn_owa_100 = np.sum((~pred_100) & owa_strict_pos[None, :, :], axis=1).astype(np.float64)

    with np.errstate(divide="ignore", invalid="ignore"):
        prec_owa = np.where(tp_owa_100 + fp_owa_100 > 0, tp_owa_100 / (tp_owa_100 + fp_owa_100), 0.0)
        rec_owa = np.where(tp_owa_100 + fn_owa_100 > 0, tp_owa_100 / (tp_owa_100 + fn_owa_100), 0.0)
        f1_owa = np.where(prec_owa + rec_owa > 0, 2.0 * prec_owa * rec_owa / (prec_owa + rec_owa), 0.0)
        owa_fmax_all = np.max(f1_owa, axis=0)

    results: list[dict[str, Any]] = []
    for j, term in enumerate(labels):
        ia_w = float(ia_weights.get(term, 0.0))
        c_pos = int(n_cwa_pos[j])
        c_neg = int(n_cwa_neg[j])
        o_pos = int(n_owa_pos[j])
        o_neg = int(n_owa_neg[j])

        cwa_src = "class"
        if c_pos >= min_positives and c_neg >= min_negatives:
            c_auprc = float(average_precision_score(cwa_pos_mask[:, j].astype(int), y_pred_norm[:, j]))
            c_fmax = float(cwa_fmax_all[j])
            c_mcc = float(cwa_mcc_all[j])
            c_score = (c_mcc + c_auprc + c_fmax) / 3.0
        elif cluster_placeholder_metrics and cluster_placeholder_metrics.get("CWA Score") is not None:
            c_score = float(cluster_placeholder_metrics["CWA Score"])
            c_mcc = float(cluster_placeholder_metrics.get("CWA MCC", c_score))
            c_auprc = float(cluster_placeholder_metrics.get("CWA AUPRC", c_score))
            c_fmax = float(cluster_placeholder_metrics.get("CWA Fmax", c_score))
            cwa_src = "cluster_placeholder"
        else:
            c_auprc = None
            c_fmax = None
            c_mcc = None
            c_score = None
            cwa_src = "none"

        # OWA metrics — default to cluster OWA placeholder when provided; replace with
        # individual class OWA whenever `o_pos >= min_positives` and `o_neg >= min_negatives`.
        owa_src = "none"
        if cluster_placeholder_metrics and cluster_placeholder_metrics.get("OWA Score") is not None:
            o_score = float(cluster_placeholder_metrics["OWA Score"])
            o_mcc = float(cluster_placeholder_metrics.get("OWA MCC", o_score))
            o_auprc = float(cluster_placeholder_metrics.get("OWA AUPRC", o_score))
            o_fmax = float(cluster_placeholder_metrics.get("OWA Fmax", o_score))
            owa_src = "cluster_placeholder"
        else:
            o_auprc = None
            o_fmax = None
            o_mcc = None
            o_score = None

        if o_pos >= min_positives and o_neg >= min_negatives:
            vm = owa_valid[:, j]
            yt_owa = (y_owa[vm, j] >= 0.5).astype(int)
            yp_owa = y_pred_norm[vm, j]
            if len(np.unique(yt_owa)) > 1:
                o_auprc = float(average_precision_score(yt_owa, yp_owa))
                o_fmax = float(owa_fmax_all[j])
                o_mcc = float(owa_mcc_all[j])
                o_score = (o_mcc + o_auprc + o_fmax) / 3.0
                owa_src = "class"

        overall_strict = (
            0.5 * (o_score + c_score)
            if (o_score is not None and c_score is not None)
            else None
        )

        results.append(
            {
                "term": term,
                "ia_weight": round(ia_w, 6),
                "n_cwa_pos": c_pos,
                "n_cwa_neg": c_neg,
                "n_owa_pos": o_pos,
                "n_owa_neg": o_neg,
                "cwa_source": cwa_src,
                "owa_source": owa_src,
                "OWA MCC": round(o_mcc, 6) if o_mcc is not None else None,
                "OWA AUPRC": round(o_auprc, 6) if o_auprc is not None else None,
                "OWA Fmax": round(o_fmax, 6) if o_fmax is not None else None,
                "OWA Score": round(o_score, 6) if o_score is not None else None,
                "CWA MCC": round(c_mcc, 6) if c_mcc is not None else None,
                "CWA AUPRC": round(c_auprc, 6) if c_auprc is not None else None,
                "CWA Fmax": round(c_fmax, 6) if c_fmax is not None else None,
                "CWA Score": round(c_score, 6) if c_score is not None else None,
                "Overall Score": round(overall_strict, 6) if overall_strict is not None else None,
            }
        )

    return results


def load_or_compute_experiment_per_term_metrics(
    exp_dir: Path,
    project_dir: Path,
    go_resources: tuple[dict, dict, dict, dict] | None = None,
    force_recompute: bool = False,
) -> tuple[dict[str, Any], tuple[dict, dict, dict, dict]]:
    """
    Compute (or load from `<exp_dir>/per_term_metrics.json`) per-GO-term OOF and Test
    metrics for a completed or partially completed Phase 1 experiment.
    """
    cache_path = exp_dir / "per_term_metrics.json"
    stats_path = exp_dir / "stats.json"
    is_completed = stats_path.exists()

    if (
        not force_recompute
        and cache_path.exists()
        and is_completed
    ):
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("cache_version") == PER_TERM_CACHE_VERSION and cached.get("experiment_completed") is True:
            if go_resources is None:
                parents_d, children_d, sortings_d = create_ontology_dictionaries_full(
                    str(project_dir / "data" / "go-basic.obo")
                )
                ia_d = load_go_ia_dict(project_dir / "data" / "go_ia.tsv")
                go_resources = (parents_d, children_d, sortings_d, ia_d)
            return cached, go_resources

    if go_resources is None:
        parents_d, children_d, sortings_d = create_ontology_dictionaries_full(
            str(project_dir / "data" / "go-basic.obo")
        )
        ia_d = load_go_ia_dict(project_dir / "data" / "go_ia.tsv")
        go_resources = (parents_d, children_d, sortings_d, ia_d)

    parents_dict, children_dict, go_sortings, ia_weights = go_resources

    if is_completed:
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        clustering_name = stats["clustering_name"]
        split_name = stats["split_name"]
        active_splits = stats.get("active_splits", [0, 4])
        min_eval_pos = int(stats.get("min_eval_positives", 5))
    else:
        # Fallback for in-progress runs
        from proteo_prism.speed_analysis import inspect_experiment_metadata
        meta = inspect_experiment_metadata(exp_dir)
        if meta is None:
            raise ValueError(f"Cannot inspect experiment metadata in {exp_dir}")
        clustering_name = meta["clustering_name"]
        split_name = "protein_split-test_perc=0.08-splits=5-2026-12-03"
        active_splits = meta.get("active_splits", [0, 4])
        min_eval_pos = 5

    preds_dir = exp_dir / "predictions"
    targets_root = project_dir / "outputs" / "prepared_targets" / split_name / clustering_name

    per_ont: dict[str, dict[str, dict[str, Any]]] = {"MF": {}, "BP": {}, "CC": {}}

    for targets_txt in sorted(preds_dir.glob("*_targets.txt")):
        cluster_id = targets_txt.name[: -len("_targets.txt")]
        ont_prefix = cluster_id.split("_")[0].upper()
        if ont_prefix not in per_ont:
            continue

        labels = [line.strip() for line in targets_txt.read_text(encoding="utf-8").splitlines() if line.strip()]
        val_parquet = preds_dir / f"{cluster_id}_val_preds.parquet"
        test_parquet = preds_dir / f"{cluster_id}_test_preds.parquet"
        cluster_target_dir = targets_root / cluster_id

        if not val_parquet.exists() or not cluster_target_dir.exists():
            continue

        cluster_weights = np.array([float(ia_weights.get(lbl, 1.0)) for lbl in labels], dtype=np.float64)
        cluster_oof_metrics: dict[str, Any] = {}
        cluster_test_metrics: dict[str, Any] = {}

        # 1. OOF Validation per-term metrics (only if all active splits are populated in oof_pred)
        vdf = pl.read_parquet(val_parquet, columns=["id", "val_split_id", "oof_pred"])
        if vdf["oof_pred"].null_count() == 0:
            # Concatenate in active_splits order to align cleanly with fold_{k}_val_targets.parquet
            oof_pred_chunks = []
            oof_cwa_chunks = []
            oof_owa_chunks = []
            for k in active_splits:
                sub = vdf.filter(pl.col("val_split_id") == k)
                sub_ids = sub["id"].to_list()
                sub_preds = sub["oof_pred"].to_numpy().astype(np.float32, copy=False)
                _, sub_cwa, sub_owa = _load_Cluster_target_arrays(
                    cluster_target_dir / f"fold_{k}_val_targets.parquet",
                    expected_ids=sub_ids,
                )
                oof_pred_chunks.append(sub_preds)
                oof_cwa_chunks.append(sub_cwa)
                oof_owa_chunks.append(sub_owa)

            y_oof_pred = np.concatenate(oof_pred_chunks, axis=0)
            y_oof_cwa = np.concatenate(oof_cwa_chunks, axis=0)
            y_oof_owa = np.concatenate(oof_owa_chunks, axis=0)

            y_oof_norm = calc_normalized_y_pred(
                y_oof_pred, labels, parents_dict, children_dict, go_sortings[ont_prefix]
            )
            cluster_oof_metrics = evaluate_predictions_filtered(
                y_pred=y_oof_norm,
                labels=labels,
                y_eval_cafa=y_oof_cwa,
                y_eval_owa=y_oof_owa,
                weights=cluster_weights,
                is_deeploc=False,
                min_positives=min_eval_pos,
                normalize_go=False,
            )
            oof_term_raw = compute_per_column_metrics_matrix(
                y_oof_norm, labels, y_oof_cwa, y_oof_owa, ia_weights, min_positives=min_eval_pos
            )
            oof_term_list = compute_per_column_metrics_matrix(
                y_oof_norm,
                labels,
                y_oof_cwa,
                y_oof_owa,
                ia_weights,
                min_positives=min_eval_pos,
                cluster_placeholder_metrics=cluster_oof_metrics,
            )
        else:
            oof_term_raw = []
            oof_term_list = []

        # 2. Time-Split Test Ensemble per-term metrics
        test_term_raw = []
        test_term_list = []
        if test_parquet.exists() and (cluster_target_dir / "test_targets.parquet").exists():
            tdf = pl.read_parquet(test_parquet, columns=["id", "ensemble_mean"])
            if tdf["ensemble_mean"].null_count() == 0:
                t_ids = tdf["id"].to_list()
                y_test_pred = tdf["ensemble_mean"].to_numpy().astype(np.float32, copy=False)
                _, y_test_cwa, y_test_owa = _load_Cluster_target_arrays(
                    cluster_target_dir / "test_targets.parquet",
                    expected_ids=t_ids,
                )
                y_test_norm = calc_normalized_y_pred(
                    y_test_pred, labels, parents_dict, children_dict, go_sortings[ont_prefix]
                )
                cluster_test_metrics = evaluate_predictions_filtered(
                    y_pred=y_test_norm,
                    labels=labels,
                    y_eval_cafa=y_test_cwa,
                    y_eval_owa=y_test_owa,
                    weights=cluster_weights,
                    is_deeploc=False,
                    min_positives=min_eval_pos,
                    normalize_go=False,
                )
                test_term_raw = compute_per_column_metrics_matrix(
                    y_test_norm, labels, y_test_cwa, y_test_owa, ia_weights, min_positives=min_eval_pos
                )
                test_term_list = compute_per_column_metrics_matrix(
                    y_test_norm,
                    labels,
                    y_test_cwa,
                    y_test_owa,
                    ia_weights,
                    min_positives=min_eval_pos,
                    cluster_placeholder_metrics=cluster_test_metrics,
                )

        oof_raw_by_term = {d["term"]: d for d in oof_term_raw}
        test_raw_by_term = {d["term"]: d for d in test_term_raw}
        oof_by_term = {d["term"]: d for d in oof_term_list}
        test_by_term = {d["term"]: d for d in test_term_list}

        for term in labels:
            if term not in oof_by_term and term not in test_by_term:
                continue
            resolved_test = (
                resolve_class_scores_with_cluster_placeholders(
                    raw_test_col=test_raw_by_term.get(term),
                    raw_oof_col=oof_raw_by_term.get(term),
                    cluster_test_metrics=cluster_test_metrics,
                    cluster_oof_metrics=cluster_oof_metrics,
                )
                if (cluster_test_metrics or cluster_oof_metrics)
                else test_by_term.get(term)
            )
            per_ont[ont_prefix][term] = {
                "term": term,
                "cluster_id": cluster_id,
                "ia_weight": round(float(ia_weights.get(term, 0.0)), 6),
                "oof": oof_by_term.get(term),
                "test": resolved_test,
                "test_strict_no_oof_fallback": test_by_term.get(term),
            }

    payload = {
        "cache_version": PER_TERM_CACHE_VERSION,
        "experiment_name": exp_dir.name,
        "clustering_name": clustering_name,
        "experiment_completed": is_completed,
        "min_eval_positives": min_eval_pos,
        "ontologies": {k: v for k, v in per_ont.items() if v},
    }
    if is_completed:
        cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload, go_resources


def _aggregate_term_subset(
    term_map: dict[str, dict[str, Any]],
    terms: list[str] | set[str],
    split_kind: str = "oof",
) -> dict[str, Any]:
    """
    Aggregate per-term metrics over a specific set of GO terms, reporting exact non-None
    counts for OWA, CWA, and Overall (since OWA has many None entries!).
    """
    owa_vals: list[tuple[float, float]] = []
    cwa_vals: list[tuple[float, float]] = []
    ov_vals: list[tuple[float, float]] = []
    pos_counts: list[int] = []
    ia_list: list[float] = []

    n_present = 0
    for t in terms:
        entry = term_map.get(t)
        if not entry:
            continue
        sub = entry.get(split_kind)
        if not sub:
            continue
        n_present += 1
        w = float(entry.get("ia_weight", 0.0))
        ia_list.append(w)
        pos_counts.append(int(sub.get("n_cwa_pos", 0)))

        if sub.get("OWA Score") is not None:
            owa_vals.append((float(sub["OWA Score"]), w))
        if sub.get("CWA Score") is not None:
            cwa_vals.append((float(sub["CWA Score"]), w))
        if sub.get("Overall Score") is not None:
            ov_vals.append((float(sub["Overall Score"]), w))

    def _mean(pairs: list[tuple[float, float]], weighted: bool = False) -> float | None:
        if not pairs:
            return None
        if not weighted:
            return float(np.mean([v for v, _ in pairs]))
        wsum = sum(w for _, w in pairs if w > 0)
        if wsum <= 0:
            return float(np.mean([v for v, _ in pairs]))
        return float(sum(v * w for v, w in pairs if w > 0) / wsum)

    return {
        "n_terms": n_present,
        "n_owa_valid": len(owa_vals),
        "n_owa_none": n_present - len(owa_vals),
        "n_cwa_valid": len(cwa_vals),
        "n_overall_valid": len(ov_vals),
        "mean_ia": float(np.mean(ia_list)) if ia_list else None,
        "median_cwa_pos": float(np.median(pos_counts)) if pos_counts else None,
        "mean_cwa_pos": float(np.mean(pos_counts)) if pos_counts else None,
        "owa_macro": _mean(owa_vals, weighted=False),
        "cwa_macro": _mean(cwa_vals, weighted=False),
        "overall_macro": _mean(ov_vals, weighted=False),
        "owa_ia_weighted": _mean(owa_vals, weighted=True),
        "cwa_ia_weighted": _mean(cwa_vals, weighted=True),
        "overall_ia_weighted": _mean(ov_vals, weighted=True),
    }


def _fit_paired_fixed_effects(
    regime_labels: list[str],
    term_maps_by_regime: dict[str, dict[str, dict[str, Any]]],
    split_kind: str = "oof",
    metric_key: str = "CWA Score",
    anchor_label: str = "20-30",
) -> dict[str, Any]:
    """
    Fit additive two-way fixed-effects model `y_{r, t} = alpha_r + beta_t` by least squares
    over all GO terms observed with valid `metric_key` in >= 2 regimes.

    Separates:
      - `adjusted_score`: what each regime would score on the EXACT SAME reference term pool
      - `selection_bias_pp`: `(raw_mean - adjusted_score) * 100` -> positive means that regime's
        8% sample happened to include easier-than-average GO terms!
    """
    # Collect valid (regime, term, score) triples
    by_term: dict[str, list[tuple[str, float]]] = {}
    raw_by_regime: dict[str, list[float]] = {r: [] for r in regime_labels}

    for r in regime_labels:
        tmap = term_maps_by_regime.get(r, {})
        for term, entry in tmap.items():
            sub = entry.get(split_kind)
            if not sub:
                continue
            val = sub.get(metric_key)
            if val is not None and math.isfinite(float(val)):
                fval = float(val)
                raw_by_regime[r].append(fval)
                by_term.setdefault(term, []).append((r, fval))

    shared_terms = sorted(t for t, obs in by_term.items() if len(obs) >= 2)
    if not shared_terms or len(regime_labels) < 2:
        return {"n_shared_terms": 0, "by_regime": {}}

    r_to_idx = {r: i for i, r in enumerate(regime_labels)}
    t_to_idx = {t: j for j, t in enumerate(shared_terms)}
    n_r = len(regime_labels)
    n_t = len(shared_terms)

    rows_X = []
    rows_y = []
    for t in shared_terms:
        j = t_to_idx[t]
        for r, val in by_term[t]:
            row = np.zeros(n_r + n_t, dtype=np.float64)
            row[r_to_idx[r]] = 1.0
            row[n_r + j] = 1.0
            rows_X.append(row)
            rows_y.append(val)

    # Identifiability constraint: mean(beta_t) = 0 (or anchor regime centered on global raw mean)
    constraint = np.zeros(n_r + n_t, dtype=np.float64)
    constraint[n_r:] = 1.0
    rows_X.append(constraint)
    rows_y.append(0.0)

    X = np.vstack(rows_X)
    y = np.array(rows_y, dtype=np.float64)
    params, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    alphas = params[:n_r]
    betas = params[n_r:]

    # Re-center alphas so that `anchor_label` (default '20-30') matches its raw mean,
    # or global raw mean across regimes if anchor not present
    anchor_idx = r_to_idx.get(anchor_label, 0)
    anchor_raw = float(np.mean(raw_by_regime[regime_labels[anchor_idx]])) if raw_by_regime[regime_labels[anchor_idx]] else 0.0
    global_raw_mean = float(np.mean([v for vals in raw_by_regime.values() for v in vals]))
    shift = global_raw_mean - float(np.mean(alphas))
    adj_scores = alphas + shift

    # Also compute mean intrinsic term ease (beta_t) for shared terms present in each regime
    out_regimes: dict[str, Any] = {}
    for i, r in enumerate(regime_labels):
        raw_mean = float(np.mean(raw_by_regime[r])) if raw_by_regime[r] else None
        adj = float(adj_scores[i])
        delta_vs_anchor = float((alphas[i] - alphas[anchor_idx]) * 100.0)
        bias_pp = float((raw_mean - adj) * 100.0) if raw_mean is not None else None
        r_shared_betas = [betas[t_to_idx[t]] for t in shared_terms if any(rr == r for rr, _ in by_term[t])]
        out_regimes[r] = {
            "n_total_valid_terms": len(raw_by_regime[r]),
            "n_shared_valid_terms": len(r_shared_betas),
            "raw_mean": raw_mean,
            "adjusted_mean": adj,
            "effect_vs_anchor_pp": round(delta_vs_anchor, 3),
            "selection_bias_pp": round(bias_pp, 3) if bias_pp is not None else None,
            "shared_term_ease_pp": round(float(np.mean(r_shared_betas) * 100.0), 3) if r_shared_betas else None,
        }

    return {
        "metric": metric_key,
        "anchor_label": regime_labels[anchor_idx],
        "n_shared_terms": len(shared_terms),
        "n_observations": len(rows_y) - 1,
        "by_regime": out_regimes,
    }


def analyze_matched_terms_across_regimes(
    regimes: list[dict[str, Any]],
    project_dir: Path,
) -> dict[str, Any]:
    """
    Run complete per-term and matched-intersection analysis across all A1 regimes.
    """
    go_resources = None
    per_exp_payloads: dict[str, dict[str, Any]] = {}
    regime_labels = [r["label"] for r in regimes]

    for r in regimes:
        payload, go_resources = load_or_compute_experiment_per_term_metrics(
            Path(r["exp_dir"]),
            project_dir=project_dir,
            go_resources=go_resources,
        )
        per_exp_payloads[r["label"]] = payload

    analysis_by_ont: dict[str, Any] = {}

    for ont in ("MF", "BP", "CC"):
        active_labels = [
            lbl
            for lbl in regime_labels
            if per_exp_payloads[lbl].get("ontologies", {}).get(ont)
        ]
        if not active_labels:
            continue
        term_maps = {
            lbl: per_exp_payloads[lbl].get("ontologies", {}).get(ont, {})
            for lbl in active_labels
        }

        term_sets = {lbl: set(tmap.keys()) for lbl, tmap in term_maps.items()}
        all_intersection = sorted(set.intersection(*term_sets.values())) if term_sets else []

        cnt = Counter(t for s in term_sets.values() for t in s)
        overlap_counts = {
            f">={k}/{len(active_labels)}": sum(1 for _, c in cnt.items() if c >= k)
            for k in range(len(active_labels), 1, -1)
        }

        # 1. Per-regime full-term per-column summary (showing None counts in OWA + term frequency/IA profile!)
        per_regime_all_terms = {
            lbl: {
                "oof": _aggregate_term_subset(term_maps[lbl], term_sets[lbl], "oof"),
                "test": _aggregate_term_subset(term_maps[lbl], term_sets[lbl], "test"),
            }
            for lbl in active_labels
        }

        # 2. Strict all-regimes intersection evaluation (when non-empty!)
        strict_intersection_eval = None
        if all_intersection and len(active_labels) >= 2:
            strict_intersection_eval = {
                "n_terms": len(all_intersection),
                "terms": all_intersection,
                "by_regime": {
                    lbl: {
                        "oof": _aggregate_term_subset(term_maps[lbl], all_intersection, "oof"),
                        "test": _aggregate_term_subset(term_maps[lbl], all_intersection, "test"),
                    }
                    for lbl in active_labels
                },
            }

        # 3. Targeted multi-regime exact intersections around the two peaks (40-50 and 120-130)
        candidate_subsets = [
            ("Pico 1 (20-30 ∩ 40-50 ∩ 50-60)", ["20-30", "40-50", "50-60"]),
            ("Pico 1 estendido (20-30 ∩ 40-50 ∩ 50-60 ∩ 80-90)", ["20-30", "40-50", "50-60", "80-90"]),
            ("Pico 2 (50-60 ∩ 80-90 ∩ 120-130)", ["50-60", "80-90", "120-130"]),
            ("Pico 1 vs Pico 2 (40-50 ∩ 50-60 ∩ 120-130)", ["40-50", "50-60", "120-130"]),
            ("Base vs Pico 2 (20-30 ∩ 120-130)", ["20-30", "120-130"]),
            ("10-20 vs Pico 2 (10-20 ∩ 120-130)", ["10-20", "120-130"]),
            ("80-90 vs Pico 2 (80-90 ∩ 120-130)", ["80-90", "120-130"]),
        ]
        subset_intersections = []
        for title, members in candidate_subsets:
            if not all(m in term_sets for m in members):
                continue
            shared = sorted(set.intersection(*(term_sets[m] for m in members)))
            if not shared:
                continue
            subset_intersections.append(
                {
                    "title": title,
                    "members": members,
                    "n_terms": len(shared),
                    "by_regime": {
                        m: {
                            "oof": _aggregate_term_subset(term_maps[m], shared, "oof"),
                            "test": _aggregate_term_subset(term_maps[m], shared, "test"),
                        }
                        for m in members
                    },
                }
            )

        # 4. Full Pairwise Matched-Term Matrix (`B - A` on `terms(A) & terms(B)`)
        pairwise: list[dict[str, Any]] = []
        for i, a in enumerate(active_labels):
            for b in active_labels[i + 1 :]:
                shared = sorted(term_sets[a] & term_sets[b])
                if not shared:
                    pairwise.append(
                        {
                            "a": a,
                            "b": b,
                            "n_shared_terms": 0,
                        }
                    )
                    continue

                entry_pair: dict[str, Any] = {
                    "a": a,
                    "b": b,
                    "n_shared_terms": len(shared),
                }
                for sk in ("oof", "test"):
                    for m_short, m_key in (
                        ("overall", "Overall Score"),
                        ("owa", "OWA Score"),
                        ("cwa", "CWA Score"),
                    ):
                        paired_a = []
                        paired_b = []
                        for t in shared:
                            sa = (term_maps[a][t].get(sk) or {}).get(m_key)
                            sb = (term_maps[b][t].get(sk) or {}).get(m_key)
                            if sa is not None and sb is not None:
                                paired_a.append(float(sa))
                                paired_b.append(float(sb))
                        if paired_a:
                            ma = float(np.mean(paired_a))
                            mb = float(np.mean(paired_b))
                            wins_b = int(sum(1 for va, vb in zip(paired_a, paired_b) if vb > va))
                            entry_pair[f"{sk}_{m_short}"] = {
                                "n_valid_paired": len(paired_a),
                                "mean_a": round(ma, 6),
                                "mean_b": round(mb, 6),
                                "delta_b_minus_a_pp": round((mb - ma) * 100.0, 3),
                                "b_wins": wins_b,
                            }
                        else:
                            entry_pair[f"{sk}_{m_short}"] = None
                pairwise.append(entry_pair)

        # 5. Fixed-effects term-difficulty adjustment (separates model quality from easy-term sampling bias!)
        fixed_effects = {
            "oof_cwa": _fit_paired_fixed_effects(active_labels, term_maps, "oof", "CWA Score"),
            "oof_owa": _fit_paired_fixed_effects(active_labels, term_maps, "oof", "OWA Score"),
            "oof_overall": _fit_paired_fixed_effects(active_labels, term_maps, "oof", "Overall Score"),
            "test_cwa": _fit_paired_fixed_effects(active_labels, term_maps, "test", "CWA Score"),
            "test_overall": _fit_paired_fixed_effects(active_labels, term_maps, "test", "Overall Score"),
        }

        analysis_by_ont[ont] = {
            "n_trained_terms_by_regime": {lbl: len(term_sets[lbl]) for lbl in active_labels},
            "n_all_regimes_intersection": len(all_intersection),
            "overlap_counts": overlap_counts,
            "per_regime_all_terms": per_regime_all_terms,
            "strict_intersection_eval": strict_intersection_eval,
            "subset_intersections": subset_intersections,
            "pairwise_intersections": pairwise,
            "fixed_effects_debiased": fixed_effects,
        }

    return analysis_by_ont
