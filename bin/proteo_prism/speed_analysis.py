"""
Optimization A1: Cluster-Size vs Training Speed, Quality, and Full-Training Projections.

Compares Phase 1 multi-output GBDT training runs across different GO cluster-size
regimes (e.g., [20, 30], [50, 60], [80, 90], [120, 130] terms/cluster), computing:
  - GO terms trained per second (per split model, per 2-split cluster, per 5-split cluster)
  - Observed fit time, wall-clock overhead, mean trees, and sample counts
  - Predictive quality trade-off (OOF Overall / OWA / CWA and Time-Split Test Ensemble)
  - Full-universe (100% of clusters in `clusters.json`) time projections for:
      * 2 splits (`first_last`, optimization rounds)
      * 5 splits (`all`, full production ensemble)
    using both:
      1. Linear Terms/sec scaling
      2. Sample x Sketch-weighted scaling (`n_fit_samples * (n_terms * 0.2)`)
  - Publication-quality diagnostic plots + Markdown & JSON reports.

Works seamlessly on both completed experiments (`stats.json`) and live in-progress
experiments (`validation_metrics_incremental.json` + `overall_progress.json` + `training.log`).
"""
from __future__ import annotations

import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DEFAULT_A1_RANGES: list[tuple[int, int]] = [
    (10, 20),
    (20, 30),
    (20, 50),
    (24, 48),
    (40, 50),
    (50, 60),
    (80, 90),
    (120, 130),
]

SKETCH_RATIO = 0.20  # PyBoost subsample/sketch fraction of targets per tree
DEFAULT_NAN_TO_INFO_RATIO = 0.05
DEFAULT_TRAIN_PROTEINS_4FOLDS = 115_593  # 4/5 of 144,491 train proteins (fallback)


def fmt_duration(seconds: float | None) -> str:
    """Format seconds into human-readable duration (e.g. '1h 30m', '42.3h (1.8d)')."""
    if seconds is None or not math.isfinite(seconds) or seconds < 0:
        return "N/A"
    if seconds < 60:
        return f"{seconds:.1f}s"
    if seconds < 3600:
        m = int(seconds // 60)
        s = int(round(seconds % 60))
        return f"{m}m {s:02d}s"
    hours = seconds / 3600.0
    if hours < 24.0:
        h = int(hours)
        m = int(round((hours - h) * 60))
        if m == 60:
            h += 1
            m = 0
        return f"{h}h {m:02d}m"
    days = hours / 24.0
    return f"{hours:.1f}h ({days:.2f}d)"


def _parse_training_log_header(exp_dir: Path) -> dict[str, Any]:
    """Extract clustering params, tasks, extra features, and splits from training.log."""
    log_path = exp_dir / "training.log"
    info: dict[str, Any] = {}
    if not log_path.exists():
        return info

    try:
        with log_path.open("r", encoding="utf-8", errors="ignore") as f:
            head = [f.readline() for _ in range(40)]
    except OSError:
        return info

    text = "".join(head)

    m_tasks = re.search(r"Tasks requested\s*:\s*\[([^\]]*)\]", text)
    if m_tasks:
        info["tasks_trained"] = [
            t.strip().strip("'\"") for t in m_tasks.group(1).split(",") if t.strip()
        ]

    m_extra = re.search(r"Extra features\s*:\s*\[([^\]]*)\]", text)
    if m_extra:
        info["extra_features"] = [
            t.strip().strip("'\"") for t in m_extra.group(1).split(",") if t.strip()
        ]
    elif "Extra features   : none" in text:
        info["extra_features"] = []

    m_cluster = re.search(
        r"Cluster params\s*:\s*min_proteins=(\d+),\s*terms=\[(\d+),\s*(\d+)\](?:,\s*rep_perc=([0-9.]+)%)?",
        text,
    )
    if m_cluster:
        min_p = int(m_cluster.group(1))
        min_c = int(m_cluster.group(2))
        max_c = int(m_cluster.group(3))
        info["clustering_params"] = {
            "min_proteins": min_p,
            "min_cluster_size": min_c,
            "max_cluster_size": max_c,
        }
        info["clustering_name"] = f"clustering-{min_p}-{min_c}-{max_c}"
        if m_cluster.group(4):
            info["rep_perc"] = float(m_cluster.group(4)) / 100.0

    m_split = re.search(r"splits_mode=([a-zA-Z0-9_]+)", text)
    if m_split:
        info["splits_mode"] = m_split.group(1)

    m_nan = re.search(r"n_not_all_nan\s*\*\s*([0-9.]+)", text)
    if m_nan:
        info["nan_to_info_ratio"] = float(m_nan.group(1))

    return info


def inspect_experiment_metadata(exp_dir: Path) -> dict[str, Any] | None:
    """Read lightweight metadata from a completed or in-progress experiment directory."""
    if not exp_dir.is_dir():
        return None

    stats_path = exp_dir / "stats.json"
    inc_path = exp_dir / "validation_metrics_incremental.json"
    prog_path = exp_dir / "overall_progress.json"

    if not stats_path.exists() and not inc_path.exists():
        return None

    meta: dict[str, Any] = {
        "exp_dir": exp_dir,
        "experiment_name": exp_dir.name,
        "status": "completed" if stats_path.exists() else "in_progress",
    }

    if stats_path.exists():
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        meta["clustering_name"] = stats.get("clustering_name")
        meta["clustering_params"] = stats.get("clustering_params", {})
        meta["extra_features"] = stats.get("extra_features", [])
        meta["tasks_trained"] = stats.get("tasks_trained", [])
        meta["active_splits"] = stats.get("active_splits", [0, 4])
        meta["splits_mode"] = stats.get("splits_mode", "first_last")
        meta["rep_perc"] = stats.get("rep_perc")
        meta["nan_to_info_ratio"] = stats.get("nan_to_info_ratio", DEFAULT_NAN_TO_INFO_RATIO)
        meta["total_runtime_sec"] = stats.get("total_runtime_sec")
        meta["started_at"] = stats.get("started_at")
        meta["finished_at"] = stats.get("finished_at")
    else:
        log_info = _parse_training_log_header(exp_dir)
        meta.update(log_info)
        if prog_path.exists():
            prog = json.loads(prog_path.read_text(encoding="utf-8"))
            meta["active_splits"] = prog.get("active_splits", [0, 4])
            meta["progress_pct"] = prog.get("overall", {}).get("progress_pct")
            meta["elapsed_sec"] = prog.get("overall", {}).get("elapsed_sec")
            meta["updated_at"] = prog.get("updated_at")

    if not meta.get("clustering_name"):
        return None
    return meta


def discover_a1_experiments(
    experiments_dir: Path,
    target_ranges: list[tuple[int, int]] = DEFAULT_A1_RANGES,
    min_proteins: int = 40,
    require_extra_features: list[str] | None = None,
    required_tasks: set[str] | None = None,
) -> dict[str, Path]:
    """
    Auto-discover the most recent matching Phase 1 experiment for each target cluster-size range.

    Because `run_phase1_training_alt.sh` reuses the same experiment_type suffix across
    different cluster sizes, discovery relies strictly on `stats.json` / `training.log`
    metadata rather than folder names.
    """
    if require_extra_features is None:
        require_extra_features = ["interpro", "taxid"]
    if required_tasks is None:
        required_tasks = {"MF", "BP"}

    req_extra_set = {f.lower() for f in require_extra_features}
    target_names = {f"clustering-{min_proteins}-{lo}-{hi}" for lo, hi in target_ranges}

    # Sort directories by name (timestamp prefix YYYY-MM-DD_HH-MM-SS) ascending so latest wins
    best_by_clustering: dict[str, Path] = {}
    if not experiments_dir.exists():
        return best_by_clustering

    for exp_dir in sorted(p for p in experiments_dir.iterdir() if p.is_dir()):
        meta = inspect_experiment_metadata(exp_dir)
        if meta is None:
            continue
        cname = meta.get("clustering_name")
        if cname not in target_names:
            continue
        extra_set = {f.lower() for f in (meta.get("extra_features") or [])}
        if req_extra_set and not req_extra_set.issubset(extra_set):
            continue
        tasks_set = {t.upper() for t in (meta.get("tasks_trained") or [])}
        if required_tasks and not required_tasks.issubset(tasks_set):
            continue

        # Prefer completed over in_progress if both exist for same clustering, else latest
        prev = best_by_clustering.get(cname)
        if prev is None:
            best_by_clustering[cname] = exp_dir
        else:
            prev_done = (prev / "stats.json").exists()
            curr_done = (exp_dir / "stats.json").exists()
            if curr_done or not prev_done:
                best_by_clustering[cname] = exp_dir

    return best_by_clustering


def _extract_folds_and_clusters(exp_dir: Path, meta: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Extract normalized per-split-model records and per-cluster summary records
    from either `stats.json` (completed) or `validation_metrics_incremental.json` (in-progress).
    """
    fold_records: list[dict[str, Any]] = []
    cluster_records: list[dict[str, Any]] = []

    stats_path = exp_dir / "stats.json"
    if stats_path.exists():
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        tasks_dict = stats.get("statistics", {}).get("tasks", {})
        for task_key, tdata in tasks_dict.items():
            ont = str(tdata.get("base_ontology") or task_key.split(":")[0]).upper()
            cid = str(tdata.get("cluster_id") or task_key.split(":")[-1])
            n_targets = int(tdata.get("n_targets") or 0)

            oof = tdata.get("oof_validation_combined") or {}
            test = tdata.get("test_ensemble") or {}
            cv_folds = tdata.get("cv_folds") or []

            cluster_fit_sec = 0.0
            for f in cv_folds:
                fit_sec = float(f.get("fit_time_sec") or 0.0)
                n_cols = int(f.get("n_total_columns") or n_targets)
                n_fit = int(f.get("n_fit_samples") or 0)
                n_valid = int(f.get("n_valid_non_nan_train") or 0)
                trees = int(f.get("best_trees") or 0)
                cluster_fit_sec += fit_sec
                fold_records.append(
                    {
                        "ontology": ont,
                        "cluster_id": cid,
                        "fold": int(f.get("fold", -1)),
                        "n_targets": n_cols,
                        "fit_time_sec": fit_sec,
                        "best_trees": trees,
                        "n_fit_samples": n_fit,
                        "n_valid_non_nan_train": n_valid,
                        "work_units": float(n_fit) * float(n_cols) * SKETCH_RATIO,
                        "owa_score": f.get("OWA Score"),
                        "cwa_score": f.get("CWA Score"),
                        "overall_score": f.get("Overall Score"),
                    }
                )

            cluster_records.append(
                {
                    "ontology": ont,
                    "cluster_id": cid,
                    "n_targets": n_targets,
                    "n_splits_done": len(cv_folds),
                    "fit_time_sec": cluster_fit_sec,
                    "oof_owa": oof.get("OWA Score"),
                    "oof_cwa": oof.get("CWA Score"),
                    "oof_overall": oof.get("Overall Score"),
                    "test_owa": test.get("OWA Score"),
                    "test_cwa": test.get("CWA Score"),
                    "test_overall": test.get("Overall Score"),
                }
            )
    else:
        inc_path = exp_dir / "validation_metrics_incremental.json"
        inc = json.loads(inc_path.read_text(encoding="utf-8"))
        for task_key, tdata in inc.items():
            ont = task_key.split(":")[0].upper()
            cid = str(tdata.get("cluster_id") or task_key.split(":")[-1])
            folds_map = tdata.get("folds") or {}
            oof = tdata.get("oof_validation_main") or {}

            cluster_fit_sec = 0.0
            n_targets = 0
            for _, f in sorted(folds_map.items()):
                fit_sec = float(f.get("fit_time_sec") or 0.0)
                n_cols = int(f.get("n_total_columns") or 0)
                n_targets = max(n_targets, n_cols)
                n_fit = int(f.get("n_fit_samples") or 0)
                n_valid = int(f.get("n_valid_non_nan_train") or 0)
                trees = int(f.get("best_trees") or 0)
                cluster_fit_sec += fit_sec
                fold_records.append(
                    {
                        "ontology": ont,
                        "cluster_id": cid,
                        "fold": int(f.get("fold", -1)),
                        "n_targets": n_cols,
                        "fit_time_sec": fit_sec,
                        "best_trees": trees,
                        "n_fit_samples": n_fit,
                        "n_valid_non_nan_train": n_valid,
                        "work_units": float(n_fit) * float(n_cols) * SKETCH_RATIO,
                        "owa_score": f.get("OWA Score"),
                        "cwa_score": f.get("CWA Score"),
                        "overall_score": f.get("Overall Score"),
                    }
                )

            if oof:
                cluster_records.append(
                    {
                        "ontology": ont,
                        "cluster_id": cid,
                        "n_targets": n_targets,
                        "n_splits_done": len(folds_map),
                        "fit_time_sec": cluster_fit_sec,
                        "oof_owa": oof.get("OWA Score"),
                        "oof_cwa": oof.get("CWA Score"),
                        "oof_overall": oof.get("Overall Score"),
                        "test_owa": None,
                        "test_cwa": None,
                        "test_overall": None,
                    }
                )

    return fold_records, cluster_records


def _safe_mean(vals: list[float | None]) -> float | None:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return float(np.mean(clean)) if clean else None


def _weighted_mean(vals: list[tuple[float | None, float]]) -> float | None:
    num = 0.0
    den = 0.0
    for v, w in vals:
        if v is not None and math.isfinite(float(v)) and w > 0:
            num += float(v) * float(w)
            den += float(w)
    return (num / den) if den > 0 else None


def _summarize_ontology_observed(
    folds: list[dict[str, Any]],
    clusters: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute observed speed and quality aggregates for a slice of fold/cluster records."""
    n_models = len(folds)
    n_clusters_done = len(clusters)
    total_fit_sec = sum(f["fit_time_sec"] for f in folds)
    total_term_splits = sum(f["n_targets"] for f in folds)
    total_work_units = sum(f["work_units"] for f in folds)

    # Distinct clusters seen across folds (even if only 1 split finished so far)
    distinct_clusters = {f["cluster_id"]: f["n_targets"] for f in folds}
    n_distinct_terms = sum(distinct_clusters.values())

    terms_per_sec_split = (total_term_splits / total_fit_sec) if total_fit_sec > 0 else 0.0
    sec_per_term_split = (total_fit_sec / total_term_splits) if total_term_splits > 0 else None
    sec_per_work_unit = (total_fit_sec / total_work_units) if total_work_units > 0 else None

    return {
        "n_models_done": n_models,
        "n_clusters_completed": n_clusters_done,
        "n_clusters_touched": len(distinct_clusters),
        "n_distinct_terms_touched": n_distinct_terms,
        "total_term_splits_trained": total_term_splits,
        "total_fit_sec": round(total_fit_sec, 2),
        "mean_fit_sec_per_model": round(total_fit_sec / n_models, 2) if n_models else None,
        "mean_targets_per_model": round(total_term_splits / n_models, 2) if n_models else None,
        "mean_trees_per_model": round(_safe_mean([f["best_trees"] for f in folds]) or 0.0, 1) if n_models else None,
        "mean_fit_samples_per_model": round(_safe_mean([f["n_fit_samples"] for f in folds]) or 0.0, 1) if n_models else None,
        "terms_per_sec_per_split": round(terms_per_sec_split, 6),
        "terms_per_sec_2splits": round(terms_per_sec_split / 2.0, 6),
        "terms_per_sec_5splits": round(terms_per_sec_split / 5.0, 6),
        "sec_per_term_per_split": round(sec_per_term_split, 4) if sec_per_term_split is not None else None,
        "sec_per_work_unit": sec_per_work_unit,
        "oof_overall_mean": _safe_mean([c["oof_overall"] for c in clusters]),
        "oof_owa_mean": _safe_mean([c["oof_owa"] for c in clusters]),
        "oof_cwa_mean": _safe_mean([c["oof_cwa"] for c in clusters]),
        "oof_overall_term_weighted": _weighted_mean([(c["oof_overall"], c["n_targets"]) for c in clusters]),
        "test_overall_mean": _safe_mean([c["test_overall"] for c in clusters]),
        "test_owa_mean": _safe_mean([c["test_owa"] for c in clusters]),
        "test_cwa_mean": _safe_mean([c["test_cwa"] for c in clusters]),
        "fold_overall_mean": _safe_mean([f["overall_score"] for f in folds]),
        "fold_owa_mean": _safe_mean([f["owa_score"] for f in folds]),
        "fold_cwa_mean": _safe_mean([f["cwa_score"] for f in folds]),
    }


def load_clustering_universe(clustering_dir: Path, nan_to_info_ratio: float = DEFAULT_NAN_TO_INFO_RATIO) -> dict[str, Any] | None:
    """
    Load full-universe cluster metadata from `clusters.json` for projection calculations.
    """
    cjson = clustering_dir / "clusters.json"
    if not cjson.exists():
        return None
    raw = json.loads(cjson.read_text(encoding="utf-8"))
    out: dict[str, Any] = {
        "clustering_name": clustering_dir.name,
        "parameters": raw.get("parameters", {}),
        "ontologies": {},
    }
    for ont_lower, odata in raw.get("ontologies", {}).items():
        ont = ont_lower.upper()
        part_summary = odata.get("all_nan_y_summary_by_partition", {})
        split_counts = [
            part_summary[f"split_{i}"]["n_partition_proteins"]
            for i in range(5)
            if f"split_{i}" in part_summary
        ]
        # 4 of 5 splits are used for training each CV fold
        n_train_4folds = int(round(sum(split_counts) * 0.8)) if split_counts else DEFAULT_TRAIN_PROTEINS_4FOLDS

        clusters_list = odata.get("clusters", [])
        total_work_units_per_split = 0.0
        est_fit_samples_list: list[float] = []

        for c in clusters_list:
            n_t = int(c.get("n_terms", 0))
            cond_pcts = c.get("all_nan_y_with_cond_pct", {})
            split_nan_pcts = [
                float(cond_pcts[f"split_{i}"])
                for i in range(5)
                if f"split_{i}" in cond_pcts
            ]
            mean_nan_pct = float(np.mean(split_nan_pcts)) if split_nan_pcts else 50.0
            valid_frac = max(0.0, 1.0 - mean_nan_pct / 100.0)
            est_valid_train = n_train_4folds * valid_frac
            # Cap at total 4-fold train size
            est_fit_samples = min(float(n_train_4folds), est_valid_train * (1.0 + nan_to_info_ratio))
            est_fit_samples_list.append(est_fit_samples)
            total_work_units_per_split += est_fit_samples * float(n_t) * SKETCH_RATIO

        out["ontologies"][ont] = {
            "n_clusters": int(odata.get("n_clusters", len(clusters_list))),
            "n_eligible_terms": int(odata.get("n_eligible_terms", sum(c.get("n_terms", 0) for c in clusters_list))),
            "cluster_size_min": odata.get("cluster_size_min"),
            "cluster_size_max": odata.get("cluster_size_max"),
            "n_train_4folds": n_train_4folds,
            "mean_est_fit_samples": round(float(np.mean(est_fit_samples_list)), 1) if est_fit_samples_list else None,
            "total_work_units_per_split": total_work_units_per_split,
        }
    return out


def analyze_regime(
    exp_dir: Path,
    clusterings_root: Path,
) -> dict[str, Any]:
    """Analyze a single cluster-size experiment and compute full-universe projections."""
    meta = inspect_experiment_metadata(exp_dir)
    if meta is None:
        raise ValueError(f"Could not read experiment metadata from {exp_dir}")

    cname = meta["clustering_name"]
    cparams = meta.get("clustering_params", {})
    min_c = int(cparams.get("min_cluster_size", 0))
    max_c = int(cparams.get("max_cluster_size", 0))
    label = f"{min_c}-{max_c}"
    midpoint = 0.5 * (min_c + max_c)

    folds, clusters = _extract_folds_and_clusters(exp_dir, meta)

    # Progress / wall-clock overhead estimation
    prog_path = exp_dir / "overall_progress.json"
    progress_info: dict[str, Any] = {}
    if prog_path.exists():
        progress_info = json.loads(prog_path.read_text(encoding="utf-8"))

    by_ont: dict[str, dict[str, Any]] = {}
    for ont in ("MF", "BP", "CC"):
        ont_folds = [f for f in folds if f["ontology"] == ont]
        ont_clusters = [c for c in clusters if c["ontology"] == ont]
        if ont_folds:
            by_ont[ont] = _summarize_ontology_observed(ont_folds, ont_clusters)

    combined_obs = _summarize_ontology_observed(folds, clusters)
    mf_bp_folds = [f for f in folds if f["ontology"] in ("MF", "BP")]
    mf_bp_clusters = [c for c in clusters if c["ontology"] in ("MF", "BP")]
    mf_bp_obs = _summarize_ontology_observed(mf_bp_folds, mf_bp_clusters) if mf_bp_folds else combined_obs

    # Wall time and overhead factor
    wall_sec: float | None = None
    if meta["status"] == "completed" and meta.get("total_runtime_sec"):
        wall_sec = float(meta["total_runtime_sec"])
    elif progress_info.get("overall", {}).get("elapsed_sec"):
        wall_sec = float(progress_info["overall"]["elapsed_sec"])

    total_fit_sec = combined_obs["total_fit_sec"]
    # Guard against partial active split inflating wall/fit ratio during in-progress runs:
    # if in_progress, use a conservative fallback cap if wall_sec/fit_sec is inflated by a running model
    overhead_factor = 1.08
    if wall_sec and total_fit_sec > 0:
        raw_ratio = wall_sec / total_fit_sec
        if meta["status"] == "completed":
            overhead_factor = max(1.0, raw_ratio)
        else:
            # During in-progress runs, current active fold's elapsed time is in wall_sec but not yet in total_fit_sec
            overhead_factor = min(max(1.0, raw_ratio), 1.15)

    # Load full clustering universe for projections
    nan_ratio = float(meta.get("nan_to_info_ratio") or DEFAULT_NAN_TO_INFO_RATIO)
    universe = load_clustering_universe(clusterings_root / cname, nan_to_info_ratio=nan_ratio)

    projections: dict[str, Any] = {}
    if universe:
        for ont in ("MF", "BP", "CC"):
            u_ont = universe["ontologies"].get(ont)
            if not u_ont:
                continue

            # For CC, if not trained in this A1 run, estimate using BP's observed rate
            # (both CC and BP share the exact same 704-dim feature matrix: mean + interpro + taxid)
            obs_src = by_ont.get(ont)
            estimated_from = ont
            if obs_src is None and ont == "CC" and "BP" in by_ont:
                obs_src = by_ont["BP"]
                estimated_from = "BP (same 704-dim features)"
            if obs_src is None:
                continue

            tps_split = obs_src["terms_per_sec_per_split"]
            spwu = obs_src["sec_per_work_unit"]
            n_terms_all = u_ont["n_eligible_terms"]
            total_wu_split = u_ont["total_work_units_per_split"]

            lin_1split_fit = (n_terms_all / tps_split) if tps_split > 0 else None
            wu_1split_fit = (total_wu_split * spwu) if spwu is not None else None

            projections[ont] = {
                "estimated_from": estimated_from,
                "n_clusters_total": u_ont["n_clusters"],
                "n_eligible_terms": n_terms_all,
                "linear_fit_sec_2splits": round(lin_1split_fit * 2, 1) if lin_1split_fit else None,
                "linear_fit_sec_5splits": round(lin_1split_fit * 5, 1) if lin_1split_fit else None,
                "linear_wall_sec_2splits": round(lin_1split_fit * 2 * overhead_factor, 1) if lin_1split_fit else None,
                "linear_wall_sec_5splits": round(lin_1split_fit * 5 * overhead_factor, 1) if lin_1split_fit else None,
                "weighted_fit_sec_2splits": round(wu_1split_fit * 2, 1) if wu_1split_fit else None,
                "weighted_fit_sec_5splits": round(wu_1split_fit * 5, 1) if wu_1split_fit else None,
                "weighted_wall_sec_2splits": round(wu_1split_fit * 2 * overhead_factor, 1) if wu_1split_fit else None,
                "weighted_wall_sec_5splits": round(wu_1split_fit * 5 * overhead_factor, 1) if wu_1split_fit else None,
            }

        # Combined MF+BP and MF+BP+CC totals
        for group_name, members in (("MF+BP", ("MF", "BP")), ("MF+BP+CC", ("MF", "BP", "CC"))):
            if all(m in projections for m in members):
                projections[group_name] = {
                    "n_clusters_total": sum(projections[m]["n_clusters_total"] for m in members),
                    "n_eligible_terms": sum(projections[m]["n_eligible_terms"] for m in members),
                    "linear_fit_sec_2splits": round(sum(projections[m]["linear_fit_sec_2splits"] for m in members), 1),
                    "linear_fit_sec_5splits": round(sum(projections[m]["linear_fit_sec_5splits"] for m in members), 1),
                    "linear_wall_sec_2splits": round(sum(projections[m]["linear_wall_sec_2splits"] for m in members), 1),
                    "linear_wall_sec_5splits": round(sum(projections[m]["linear_wall_sec_5splits"] for m in members), 1),
                    "weighted_fit_sec_2splits": round(sum(projections[m]["weighted_fit_sec_2splits"] for m in members), 1),
                    "weighted_fit_sec_5splits": round(sum(projections[m]["weighted_fit_sec_5splits"] for m in members), 1),
                    "weighted_wall_sec_2splits": round(sum(projections[m]["weighted_wall_sec_2splits"] for m in members), 1),
                    "weighted_wall_sec_5splits": round(sum(projections[m]["weighted_wall_sec_5splits"] for m in members), 1),
                }

    n_models_planned = progress_info.get("overall", {}).get("n_models_planned")
    if meta["status"] == "completed":
        n_models_planned = combined_obs["n_models_done"]
        progress_pct = 100.0
    else:
        progress_pct = progress_info.get("overall", {}).get("progress_pct")

    # Detect early-stop collapsed clusters (best_trees < 100)
    collapsed_clusters = [
        {
            "cluster_id": f["cluster_id"],
            "ontology": f["ontology"],
            "fold": f["fold"],
            "n_targets": f["n_targets"],
            "best_trees": f["best_trees"],
            "overall_score": f["overall_score"],
        }
        for f in folds
        if f["best_trees"] < 100
    ]

    return {
        "label": label,
        "min_cluster_size": min_c,
        "max_cluster_size": max_c,
        "midpoint": midpoint,
        "clustering_name": cname,
        "experiment_name": exp_dir.name,
        "exp_dir": str(exp_dir),
        "status": meta["status"],
        "progress_pct": progress_pct,
        "n_models_done": combined_obs["n_models_done"],
        "n_models_planned": n_models_planned,
        "extra_features": meta.get("extra_features", []),
        "active_splits": meta.get("active_splits", [0, 4]),
        "wall_sec": round(wall_sec, 2) if wall_sec is not None else None,
        "overhead_factor": round(overhead_factor, 4),
        "observed_combined": combined_obs,
        "observed_mf_bp": mf_bp_obs,
        "observed_by_ontology": by_ont,
        "collapsed_models": collapsed_clusters,
        "projections": projections,
    }


def _plot_speed_comparison(regimes: list[dict[str, Any]], out_path: Path) -> None:
    """Plot GO Terms/sec (per split) and Mean Fit Time per Model across cluster sizes."""
    labels = [
        f"{r['label']}\n({'done' if r['status'] == 'completed' else format(r['progress_pct'] or 0.0, '.0f') + '%'})"
        for r in regimes
    ]
    x = np.arange(len(regimes))
    width = 0.26

    has_cc = any("CC" in r["observed_by_ontology"] for r in regimes)
    mf_tps = [r["observed_by_ontology"].get("MF", {}).get("terms_per_sec_per_split", 0.0) for r in regimes]
    bp_tps = [r["observed_by_ontology"].get("BP", {}).get("terms_per_sec_per_split", 0.0) for r in regimes]
    cc_tps = [r["observed_by_ontology"].get("CC", {}).get("terms_per_sec_per_split", 0.0) for r in regimes]
    all_tps = [r.get("observed_mf_bp", r["observed_combined"]).get("terms_per_sec_per_split", 0.0) for r in regimes]

    mf_fit = [r["observed_by_ontology"].get("MF", {}).get("mean_fit_sec_per_model") or 0.0 for r in regimes]
    bp_fit = [r["observed_by_ontology"].get("BP", {}).get("mean_fit_sec_per_model") or 0.0 for r in regimes]
    cc_fit = [r["observed_by_ontology"].get("CC", {}).get("mean_fit_sec_per_model") or 0.0 for r in regimes]
    mf_trees = [r["observed_by_ontology"].get("MF", {}).get("mean_trees_per_model") or 0.0 for r in regimes]
    bp_trees = [r["observed_by_ontology"].get("BP", {}).get("mean_trees_per_model") or 0.0 for r in regimes]
    cc_trees = [r["observed_by_ontology"].get("CC", {}).get("mean_trees_per_model") or 0.0 for r in regimes]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5 if has_cc else 13.5, 5.4), dpi=150)

    # Panel 1: GO Terms Trained Per Second (per single split model)
    if has_cc:
        w1 = 0.20
        b1 = ax1.bar(x - 1.5 * w1, mf_tps, w1, label="MF (1,984 dims)", color="#2563eb", alpha=0.9)
        b2 = ax1.bar(x - 0.5 * w1, bp_tps, w1, label="BP (704 dims)", color="#10b981", alpha=0.9)
        b_cc = ax1.bar(x + 0.5 * w1, cc_tps, w1, label="CC (704 dims)", color="#f59e0b", alpha=0.9)
        b3 = ax1.bar(x + 1.5 * w1, all_tps, w1, label="Combined (MF+BP)", color="#6366f1", alpha=0.85)
        bar_groups = (b1, b2, b_cc, b3)
        all_tps_vals = mf_tps + bp_tps + cc_tps + all_tps
    else:
        b1 = ax1.bar(x - width, mf_tps, width, label="MF (1,984 dims)", color="#2563eb", alpha=0.9)
        b2 = ax1.bar(x, bp_tps, width, label="BP (704 dims)", color="#10b981", alpha=0.9)
        b3 = ax1.bar(x + width, all_tps, width, label="Combined (MF+BP)", color="#6366f1", alpha=0.85)
        bar_groups = (b1, b2, b3)
        all_tps_vals = mf_tps + bp_tps + all_tps

    for bars in bar_groups:
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax1.annotate(
                    f"{h:.3f}",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.2 if has_cc else 8.0,
                    fontweight="bold",
                )

    ax1.set_title("Throughput: GO Terms Trained / Second (per split)", fontsize=11.5, fontweight="bold", pad=12)
    ax1.set_xlabel("Cluster Size Range (GO terms / cluster)", fontsize=10)
    ax1.set_ylabel("GO Terms / Second (higher = faster)", fontsize=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.2)
    ax1.set_ylim(0, max(all_tps_vals + [0.05]) * 1.38)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper center", ncol=2 if has_cc else 3, frameon=True, fontsize=8.0)

    # Panel 2: Mean Fit Time per Split Model (s) + Mean Trees annotations
    if has_cc:
        w2 = 0.26
        m1 = ax2.bar(x - w2, mf_fit, w2, label="MF Mean Fit Time (s)", color="#2563eb", alpha=0.85)
        m2 = ax2.bar(x, bp_fit, w2, label="BP Mean Fit Time (s)", color="#10b981", alpha=0.85)
        m_cc = ax2.bar(x + w2, cc_fit, w2, label="CC Mean Fit Time (s)", color="#f59e0b", alpha=0.85)
        fit_groups = ((m1, mf_trees), (m2, bp_trees), (m_cc, cc_trees))
        all_fit_vals = mf_fit + bp_fit + cc_fit
    else:
        w2 = 0.34
        m1 = ax2.bar(x - w2 / 2, mf_fit, w2, label="MF Mean Fit Time (s)", color="#2563eb", alpha=0.85)
        m2 = ax2.bar(x + w2 / 2, bp_fit, w2, label="BP Mean Fit Time (s)", color="#10b981", alpha=0.85)
        fit_groups = ((m1, mf_trees), (m2, bp_trees))
        all_fit_vals = mf_fit + bp_fit

    for bars, trees in fit_groups:
        for bar, tr in zip(bars, trees):
            h = bar.get_height()
            if h > 0:
                ax2.annotate(
                    f"{h:.0f}s\n({tr / 1000:.1f}k tr)",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.2 if has_cc else 7.8,
                )

    ax2.set_title("Mean Fit Time per Split Model & Mean Trees", fontsize=11.5, fontweight="bold", pad=12)
    ax2.set_xlabel("Cluster Size Range (GO terms / cluster)", fontsize=10)
    ax2.set_ylabel("Mean Fit Time per Split Model (seconds)", fontsize=10)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.2)
    ax2.set_ylim(0, max(all_fit_vals + [60.0]) * 1.28)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", frameon=True, fontsize=8.3)

    fig.suptitle("Optimization A1: Cluster Size vs. Training Speed", fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_full_projections(regimes: list[dict[str, Any]], out_path: Path) -> None:
    """Plot projected total hours to train 100% of MF+BP clusters for 2 splits and 5 splits."""
    valid = [r for r in regimes if "MF+BP" in r.get("projections", {})]
    if not valid:
        return

    labels = [
        f"{r['label']}\n({r['projections']['MF+BP']['n_clusters_total']} cl.)"
        for r in valid
    ]
    x = np.arange(len(valid))
    width = 0.34

    lin_2 = [r["projections"]["MF+BP"]["linear_wall_sec_2splits"] / 3600.0 for r in valid]
    wt_2 = [r["projections"]["MF+BP"]["weighted_wall_sec_2splits"] / 3600.0 for r in valid]
    lin_5 = [r["projections"]["MF+BP"]["linear_wall_sec_5splits"] / 3600.0 for r in valid]
    wt_5 = [r["projections"]["MF+BP"]["weighted_wall_sec_5splits"] / 3600.0 for r in valid]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=150)

    for ax, lin_vals, wt_vals, title in (
        (ax1, lin_2, wt_2, "100% MF+BP — 2 Splits (first_last / Optimization Round)"),
        (ax2, lin_5, wt_5, "100% MF+BP — 5 Splits (Full Production Ensemble)"),
    ):
        b1 = ax.bar(x - width / 2, lin_vals, width, label="Linear (Terms/s) Wall-Clock", color="#0284c7", alpha=0.9)
        b2 = ax.bar(x + width / 2, wt_vals, width, label="Sample x Sketch Weighted Wall-Clock", color="#f59e0b", alpha=0.9)

        base_wt = wt_vals[0] if wt_vals and wt_vals[0] > 0 else None
        for idx, (bar1, bar2) in enumerate(zip(b1, b2)):
            h1 = bar1.get_height()
            h2 = bar2.get_height()
            ax.annotate(
                f"{h1:.1f}h",
                xy=(bar1.get_x() + bar1.get_width() / 2, h1),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
            )
            speedup_txt = ""
            if base_wt and idx > 0 and h2 > 0:
                speedup_txt = f"\n({base_wt / h2:.2f}x)"
            ax.annotate(
                f"{h2:.1f}h{speedup_txt}",
                xy=(bar2.get_x() + bar2.get_width() / 2, h2),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.0,
                color="#92400e",
                fontweight="bold",
            )

        ax.set_title(title, fontsize=11, fontweight="bold", pad=12)
        ax.set_xlabel("Cluster Size Range (total MF+BP clusters)", fontsize=10)
        ax.set_ylabel("Projected Wall-Clock Time (hours)", fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9.2)
        ax.set_ylim(0, max(lin_vals + wt_vals + [1.0]) * 1.26)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(loc="upper right", frameon=True, fontsize=8.3)

    fig.suptitle("Optimization A1: Full-Universe Training Time Projections (100% of MF + BP)", fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_sweet_spot_tradeoff(
    regimes: list[dict[str, Any]],
    out_path: Path,
    metric_prefix: str = "oof",
) -> None:
    """Plot Speed vs. Predictive Quality (OOF or Time-Split Test Ensemble) across cluster sizes."""
    is_test = metric_prefix == "test"
    score_tag = "Test Ensemble" if is_test else "OOF"

    cc_regimes = [
        r
        for r in regimes
        if "CC" in r["observed_by_ontology"]
        and (
            not is_test
            or r["observed_by_ontology"]["CC"].get("test_overall_mean") is not None
        )
    ]
    ont_panels: list[tuple[str, list[dict[str, Any]]]] = [
        ("MF", [r for r in regimes if "MF" in r["observed_by_ontology"]]),
        ("BP", [r for r in regimes if "BP" in r["observed_by_ontology"]]),
    ]
    if cc_regimes:
        ont_panels.append(("CC", cc_regimes))

    n_panels = len(ont_panels)
    fig, axes = plt.subplots(1, n_panels, figsize=(6.5 * n_panels, 5.2), dpi=150)
    if n_panels == 1:
        axes = [axes]

    for ax, (ont, sub_regimes) in zip(axes, ont_panels):
        title = f"{ont}: {score_tag} Quality vs. Throughput"
        x = np.arange(len(sub_regimes))
        labels = [r["label"] for r in sub_regimes]

        owa = [
            100.0 * (r["observed_by_ontology"].get(ont, {}).get(f"{metric_prefix}_owa_mean") or np.nan)
            for r in sub_regimes
        ]
        cwa = [
            100.0 * (r["observed_by_ontology"].get(ont, {}).get(f"{metric_prefix}_cwa_mean") or np.nan)
            for r in sub_regimes
        ]
        ov = [
            100.0 * (r["observed_by_ontology"].get(ont, {}).get(f"{metric_prefix}_overall_mean") or np.nan)
            for r in sub_regimes
        ]
        tps = [
            r["observed_by_ontology"].get(ont, {}).get("terms_per_sec_per_split") or np.nan
            for r in sub_regimes
        ]

        ms = 8 if len(sub_regimes) == 1 else 6
        ax.plot(x, owa, marker="o", markersize=ms, linewidth=2.2, label=f"{score_tag} OWA (%)", color="#16a34a")
        ax.plot(x, ov, marker="s", markersize=ms, linewidth=2.4, label=f"{score_tag} Overall (%)", color="#2563eb")
        ax.plot(x, cwa, marker="^", markersize=ms, linewidth=2.2, label=f"{score_tag} CWA (%)", color="#dc2626")

        for xi, val in zip(x, ov):
            if math.isfinite(val):
                ax.annotate(
                    f"{val:.1f}%",
                    xy=(xi, val),
                    xytext=(0, 8),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8.2,
                    fontweight="bold",
                    color="#1e3a8a",
                )

        ax.set_title(title, fontsize=11, fontweight="bold", pad=12)
        ax.set_xlabel("Cluster Size Range (GO terms / cluster)", fontsize=10)
        ax.set_ylabel(f"Mean Cluster {score_tag} Score (%)", fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9.2)
        if len(sub_regimes) == 1:
            ax.set_xlim(-0.5, 0.5)
        ax.set_ylim(0, 105)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

        ax_r = ax.twinx()
        ax_r.plot(x, tps, marker="D", markersize=ms, linestyle="--", linewidth=2.0, color="#7c3aed", label="Terms / sec (per split)")
        ax_r.set_ylabel("GO Terms / sec (per split)", fontsize=9.5, color="#7c3aed")
        ax_r.tick_params(axis="y", labelcolor="#7c3aed")
        finite_tps = [v for v in tps if math.isfinite(v)]
        if finite_tps:
            ax_r.set_ylim(0, max(finite_tps) * 1.35)

        # Combine legends cleanly
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax_r.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc="lower left", frameon=True, fontsize=7.8)

    fig.suptitle(
        f"Optimization A1: Speed vs. {score_tag} Predictive Quality Sweet-Spot",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_matched_terms_debiased(
    regimes: list[dict[str, Any]],
    matched_analysis: dict[str, Any],
    out_path: Path,
) -> None:
    """
    Plot Raw Per-Term Mean vs. Matched-Term Debiased Score (eliminating differences in
    which GO functions were sampled) and Term-Selection Ease Bias (p.p.) across cluster sizes.
    Includes a 3rd column for CC (only experiments with CC) whenever CC is present.
    """
    all_labels = [r["label"] for r in regimes]
    onts_to_plot = [
        ont
        for ont in ("MF", "BP", "CC")
        if matched_analysis.get(ont, {}).get("per_regime_all_terms")
    ]
    if not onts_to_plot:
        return

    n_cols = len(onts_to_plot)
    fig, axes = plt.subplots(2, n_cols, figsize=(6.4 * n_cols, 8.6), dpi=150)
    if n_cols == 1:
        axes = axes[:, None]

    for col_idx, ont in enumerate(onts_to_plot):
        ax_top = axes[0, col_idx]
        ax_bot = axes[1, col_idx]
        ont_data = matched_analysis.get(ont, {})
        all_t = ont_data.get("per_regime_all_terms", {})
        labels = [l for l in all_labels if l in all_t and all_t[l].get("oof", {}).get("n_terms", 0) > 0]
        x = np.arange(len(labels))

        fe_cwa = ont_data.get("fixed_effects_debiased", {}).get("oof_cwa", {}).get("by_regime", {})
        fe_ov = ont_data.get("fixed_effects_debiased", {}).get("oof_overall", {}).get("by_regime", {})
        strict_eval = ont_data.get("strict_intersection_eval")
        has_fe = bool(fe_cwa)

        raw_cwa = [
            100.0 * (all_t.get(l, {}).get("oof", {}).get("cwa_macro") or np.nan)
            for l in labels
        ]
        raw_ov = [
            100.0 * (all_t.get(l, {}).get("oof", {}).get("overall_macro") or np.nan)
            for l in labels
        ]
        adj_cwa = [100.0 * (fe_cwa.get(l, {}).get("adjusted_mean") or np.nan) for l in labels]
        adj_ov = [100.0 * (fe_ov.get(l, {}).get("adjusted_mean") or np.nan) for l in labels]

        ms = 8 if len(labels) == 1 else 6
        ax_top.plot(x, raw_cwa, marker="^", markersize=ms, linestyle=":" if has_fe else "-", linewidth=1.9, color="#f87171" if has_fe else "#dc2626", label="Raw Per-Term CWA (%)")
        if has_fe:
            ax_top.plot(x, adj_cwa, marker="^", markersize=ms, linestyle="-", linewidth=2.5, color="#dc2626", label="Debiased Matched-Term CWA (%)")
        ax_top.plot(x, raw_ov, marker="s", markersize=ms, linestyle=":" if has_fe else "-", linewidth=1.9, color="#60a5fa" if has_fe else "#1d4ed8", label="Raw Per-Term Overall (%)")
        if has_fe:
            ax_top.plot(x, adj_ov, marker="s", markersize=ms, linestyle="-", linewidth=2.5, color="#1d4ed8", label="Debiased Matched-Term Overall (%)")

        if strict_eval and strict_eval.get("n_terms", 0) > 0:
            st_cwa = [
                100.0 * (strict_eval["by_regime"].get(l, {}).get("oof", {}).get("cwa_macro") or np.nan)
                for l in labels
            ]
            ax_top.plot(
                x,
                st_cwa,
                marker="*",
                linewidth=2.4,
                color="#059669",
                label=f"Strict Intersection CWA (n={strict_eval['n_terms']})",
            )

        ann_cwa = adj_cwa if has_fe else raw_cwa
        ann_ov = adj_ov if has_fe else raw_ov
        for xi, val in zip(x, ann_cwa):
            if math.isfinite(val):
                ax_top.annotate(
                    f"{val:.1f}%",
                    xy=(xi, val),
                    xytext=(0, -13),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7.8,
                    fontweight="bold",
                    color="#991b1b",
                )
        for xi, val in zip(x, ann_ov):
            if math.isfinite(val):
                ax_top.annotate(
                    f"{val:.1f}%",
                    xy=(xi, val),
                    xytext=(0, 7),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7.8,
                    fontweight="bold",
                    color="#1e3a8a",
                )

        n_sh_cwa = ont_data.get("fixed_effects_debiased", {}).get("oof_cwa", {}).get("n_shared_terms", 0)
        if has_fe:
            top_title = f"{ont}: Raw vs. Debiased OOF ({n_sh_cwa} shared GO terms)"
        else:
            top_title = f"{ont}: Per-Term OOF (only {len(labels)} run with CC)"
        ax_top.set_title(top_title, fontsize=10.8, fontweight="bold", pad=10)
        ax_top.set_xticks(x)
        ax_top.set_xticklabels(labels, fontsize=9.0)
        if len(labels) == 1:
            ax_top.set_xlim(-0.5, 0.5)
        ax_top.set_ylabel("Per-Term Score (%)", fontsize=9.5)
        ax_top.set_ylim(0, 106)
        ax_top.grid(axis="y", linestyle="--", alpha=0.35)
        leg_loc = "lower left" if ont == "MF" else "upper right"
        ax_top.legend(loc=leg_loc, frameon=True, fontsize=7.4, ncol=2 if has_fe else 1)

        # Bottom panel: Selection Bias (p.p.) + Mean Positive Frequency of sampled terms
        bias_cwa = [fe_cwa.get(l, {}).get("selection_bias_pp") or 0.0 for l in labels]
        mean_pos = [all_t.get(l, {}).get("oof", {}).get("mean_cwa_pos") or 0.0 for l in labels]

        if has_fe:
            bar_colors = ["#16a34a" if b >= 0 else "#ea580c" for b in bias_cwa]
            bars = ax_bot.bar(x, bias_cwa, width=0.46, color=bar_colors, alpha=0.85, label="Selection Ease Bias in CWA (p.p.)")
            ax_bot.axhline(0.0, color="#374151", linewidth=1.0, linestyle="-")
            for bar, bval in zip(bars, bias_cwa):
                offset = 4 if bval >= 0 else -11
                ax_bot.annotate(
                    f"{bval:+.1f} pp",
                    xy=(bar.get_x() + bar.get_width() / 2, bval),
                    xytext=(0, offset),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7.8,
                    fontweight="bold",
                )
            max_abs_b = max([abs(b) for b in bias_cwa] + [5.0]) * 1.38
            ax_bot.set_ylim(-max_abs_b, max_abs_b)
            ax_bot.set_ylabel("Term-Selection Bias (Raw - Debiased, p.p.)", fontsize=8.8)
            ax_bot.set_title(f"{ont}: Sampled Term Ease Bias (+ = easier)", fontsize=10.3, fontweight="bold", pad=10)
            ax_r = ax_bot.twinx()
            ax_r.plot(x, mean_pos, marker="o", linestyle="--", linewidth=1.9, color="#7c3aed", label="Mean Positives / Term")
            ax_r.set_ylabel("Mean OOF Positives / Sampled Term", fontsize=8.6, color="#7c3aed")
            ax_r.tick_params(axis="y", labelcolor="#7c3aed")
            if any(p > 0 for p in mean_pos):
                ax_r.set_ylim(0, max(mean_pos) * 1.32)
            l1, lb1 = ax_bot.get_legend_handles_labels()
            l2, lb2 = ax_r.get_legend_handles_labels()
            ax_bot.legend(l1 + l2, lb1 + lb2, loc="upper left", frameon=True, fontsize=7.4)
        else:
            bars = ax_bot.bar(x, mean_pos, width=0.36, color="#7c3aed", alpha=0.85, label="Mean OOF Positives / Term")
            for bar, pval in zip(bars, mean_pos):
                ax_bot.annotate(
                    f"{pval:.0f}",
                    xy=(bar.get_x() + bar.get_width() / 2, pval),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8.2,
                    fontweight="bold",
                )
            ax_bot.set_ylim(0, max(mean_pos + [10.0]) * 1.32)
            ax_bot.set_ylabel("Mean OOF Positives / Sampled Term", fontsize=8.8)
            ax_bot.set_title(f"{ont}: Sampled Term Frequency (need >=2 CC runs for bias)", fontsize=9.8, fontweight="bold", pad=10)
            ax_bot.legend(loc="upper right", frameon=True, fontsize=7.6)

        ax_bot.set_xticks(x)
        ax_bot.set_xticklabels(labels, fontsize=9.0)
        if len(labels) == 1:
            ax_bot.set_xlim(-0.5, 0.5)
        ax_bot.set_xlabel("Cluster Size Range (GO terms / cluster)", fontsize=9.5)
        ax_bot.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(
        "Optimization A1: Per-Term Evaluation & Selection-Bias Decomposition (Same GO Functions)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _fmt_pct(val: float | None) -> str:
    return f"{100.0 * val:.2f}%" if val is not None and math.isfinite(val) else "—"


def _fmt_num(val: float | None, decimals: int = 4) -> str:
    return f"{val:.{decimals}f}" if val is not None and math.isfinite(val) else "—"


def build_markdown_report(
    regimes: list[dict[str, Any]],
    missing_ranges: list[tuple[int, int]],
    figures_dir: Path,
    report_path: Path,
    matched_analysis: dict[str, Any] | None = None,
) -> str:
    """Build a complete, readable Markdown report for Optimization A1."""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    base = regimes[0] if regimes else None

    lines: list[str] = [
        "# Otimização A1: Relação entre Termos por Cluster e Velocidade de Treinamento",
        "",
        f"- **Gerado em:** `{now_str}`",
        f"- **Regimes analisados:** {len(regimes)} (`{', '.join(r['label'] for r in regimes)}`)",
    ]
    if missing_ranges:
        miss_str = ", ".join(f"{lo}-{hi}" for lo, hi in missing_ranges)
        lines.append(f"- **Regimes ainda pendentes (serão incluídos automaticamente ao reexecutar o relatório):** `{miss_str}`")
    lines.append("")

    # Section 1: Experiment Inventory
    lines += [
        "## 1. Experimentos Analisados",
        "",
        "| Faixa (termos/cluster) | Clustering | Status | Progresso | Modelos (feitos/plan.) | Tempo Fit Obs. | Tempo Wall Obs. | Overhead (Wall/Fit) | Experimento |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in regimes:
        prog_str = "100.0%" if r["status"] == "completed" else f"{r['progress_pct']:.1f}%" if r["progress_pct"] is not None else "—"
        m_plan = r["n_models_planned"] if r["n_models_planned"] is not None else "?"
        lines.append(
            f"| **{r['label']}** | `{r['clustering_name']}` | `{r['status']}` | {prog_str} | "
            f"{r['n_models_done']}/{m_plan} | {fmt_duration(r['observed_combined']['total_fit_sec'])} | "
            f"{fmt_duration(r['wall_sec'])} | {r['overhead_factor']:.2f}x | `{r['experiment_name']}` |"
        )
    lines.append("")

    # Section 2: Speed Comparison (GO Terms Trained Per Second)
    lines += [
        "## 2. Velocidade: Termos GO Treinados por Segundo",
        "",
        "> **Definição:** `Termos/s (por split)` = total de `(termos × splits treinados)` dividido pela soma de `fit_time_sec` dos modelos. "
        "Para obter a taxa efetiva de conclusão de clusters em 2 splits (`first_last`), divide-se por 2; em 5 splits (`all`), divide-se por 5.",
        "",
        "| Faixa | Ontologia | Modelos Feitos | Termos×Splits | Fit Total | Fit Médio/Modelo | Árvores Médias | Amostras Fit Médias | **Termos/s (por split)** | **Termos/s (2 splits)** | **Termos/s (5 splits)** | **Seg/Termo (split)** | Speedup vs Base |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for ont in ("MF", "BP", "CC", "MF+BP"):
        base_tps = None
        if base:
            if ont == "MF+BP":
                base_tps = base.get("observed_mf_bp", base["observed_combined"])["terms_per_sec_per_split"]
            else:
                base_tps = base["observed_by_ontology"].get(ont, {}).get("terms_per_sec_per_split")

        for r in regimes:
            obs = r.get("observed_mf_bp", r["observed_combined"]) if ont == "MF+BP" else r["observed_by_ontology"].get(ont)
            if not obs:
                continue
            tps = obs["terms_per_sec_per_split"]
            speedup_str = f"**{tps / base_tps:.2f}x**" if (base_tps and base_tps > 0) else "—"
            ont_lbl = ont
            lines.append(
                f"| **{r['label']}** | {ont_lbl} | {obs['n_models_done']} | {obs['total_term_splits_trained']} | "
                f"{fmt_duration(obs['total_fit_sec'])} | {obs['mean_fit_sec_per_model']:.1f}s | "
                f"{obs['mean_trees_per_model']:.0f} | {obs['mean_fit_samples_per_model']:,.0f} | "
                f"**{tps:.4f}** | {obs['terms_per_sec_2splits']:.4f} | {obs['terms_per_sec_5splits']:.4f} | "
                f"{obs['sec_per_term_per_split']:.2f}s | {speedup_str} |"
            )
    lines.append("")

    # Section 3: Full-Universe Projections (100% of clusters)
    lines += [
        "## 3. Projeções para Treinamento Completo (100% dos Clusters)",
        "",
        "As projeções cobrem **100% dos clusters elegíveis** em `clusters.json` de cada clustering usando dois métodos complementares:",
        "1. **Projeção Linear (`Termos/s`):** escala diretamente pelo total de termos elegíveis da ontologia (`N_termos × N_splits / Termos_por_seg`).",
        "2. **Projeção Ponderada (`Amostras × Sketching`):** calcula o custo por unidade de trabalho `n_fit_samples × (n_terms × 0.2)` observado em cada regime e integra sobre todos os clusters de `clusters.json` usando o `all_nan_y_with_cond_pct` real de cada cluster.",
        "",
        "Todos os tempos abaixo incluem o fator de overhead observado (`wall/fit`) para refletir tempo real de relógio (*wall-clock*).",
        "",
        "### 3.1. Projeção Combinada MF + BP (100% dos clusters)",
        "",
        "| Faixa | Clusters MF+BP | Termos MF+BP | 2 Splits (Linear Wall) | **2 Splits (Ponderada Wall)** | 5 Splits (Linear Wall) | **5 Splits (Ponderada Wall)** | Speedup 5-Splits (Ponderada) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    base_5s_wt = base["projections"].get("MF+BP", {}).get("weighted_wall_sec_5splits") if base else None
    for r in regimes:
        p = r["projections"].get("MF+BP")
        if not p:
            continue
        sp = f"**{base_5s_wt / p['weighted_wall_sec_5splits']:.2f}x**" if (base_5s_wt and p["weighted_wall_sec_5splits"]) else "—"
        lines.append(
            f"| **{r['label']}** | {p['n_clusters_total']} | {p['n_eligible_terms']:,} | "
            f"{fmt_duration(p['linear_wall_sec_2splits'])} | **{fmt_duration(p['weighted_wall_sec_2splits'])}** | "
            f"{fmt_duration(p['linear_wall_sec_5splits'])} | **{fmt_duration(p['weighted_wall_sec_5splits'])}** | {sp} |"
        )
    lines.append("")

    # Per-ontology breakdown + CC estimate
    lines += [
        "### 3.2. Detalhamento por Ontologia (MF, BP e estimativa CC)",
        "",
        "> *Nota sobre CC:* como a Otimização A1 treina apenas `MF` e `BP`, a projeção de `CC` usa a taxa observada de `BP` (ambas compartilham exatamente o mesmo vetor de 704 features: `mean + interpro + taxid`) ponderada pelos clusters reais de `CC` em `clusters.json`.",
        "",
        "| Faixa | Ontologia | Clusters Totais | Termos Elegíveis | 2 Splits (Ponderada Wall) | 5 Splits (Ponderada Wall) | 5 Splits (Fit Puro) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in regimes:
        for ont in ("MF", "BP", "CC", "MF+BP+CC"):
            p = r["projections"].get(ont)
            if not p:
                continue
            lbl = f"**{ont}**" if ont == "MF+BP+CC" else ont
            lines.append(
                f"| {r['label']} | {lbl} | {p['n_clusters_total']} | {p['n_eligible_terms']:,} | "
                f"{fmt_duration(p['weighted_wall_sec_2splits'])} | **{fmt_duration(p['weighted_wall_sec_5splits'])}** | "
                f"{fmt_duration(p['weighted_fit_sec_5splits'])} |"
            )
    lines.append("")

    # Section 4: Quality Trade-off (Sweet-Spot)
    lines += [
        "## 4. Trade-off Velocidade vs. Qualidade Preditiva (Sweet-Spot)",
        "",
        "> *Atenção metodológica:* cada faixa gera uma partição diferente de clusters, portanto os clusters representativos selecionados (8%) diferem entre si. "
        "As médias OOF abaixo indicam se aumentar o número de termos por cluster degrada ou preserva a capacidade preditiva do multi-output PyBoost sob sketching de 20%.",
        "",
        "| Faixa | Ontologia | Clusters OOF | OOF OWA | OOF CWA | **OOF Overall** | OOF Overall (Pond. Termos) | Test Ensemble Overall | Termos/s (split) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for ont in ("MF", "BP", "CC"):
        for r in regimes:
            obs = r["observed_by_ontology"].get(ont)
            if not obs:
                continue
            lines.append(
                f"| **{r['label']}** | {ont} | {obs['n_clusters_completed']} | "
                f"{_fmt_pct(obs['oof_owa_mean'])} | {_fmt_pct(obs['oof_cwa_mean'])} | "
                f"**{_fmt_pct(obs['oof_overall_mean'])}** | {_fmt_pct(obs['oof_overall_term_weighted'])} | "
                f"{_fmt_pct(obs['test_overall_mean'])} | {obs['terms_per_sec_per_split']:.4f} |"
            )
    lines.append("")

    # Section 5: Per-Term & Matched Intersection Analysis
    if matched_analysis:
        lines += [
            "## 5. Análise por Coluna (Termo GO Individual) e Interseção de Funções",
            "",
            "Para testar se os picos aparentes em **`40-50`** e **`120-130`** decorrem de melhora real do classificador ou da inclusão acidental de **categorias mais fáceis de classificar** na amostra de 8%, avaliamos **cada termo GO individualmente** (sem re-treinar nenhum modelo, diretamente a partir de `predictions/*_{val,test}_preds.parquet` com normalização hierárquica oficial).",
            "",
            "- **Tratamento seguro de `None` no OWA por coluna:** quando um termo GO individual não possui anotações negativas explícitas (`0.0`) ou possui `< 5` positivos na partição avaliada, `OWA MCC`, `OWA AUPRC`, `OWA Fmax` e `OWA Score` recebem `None` (evitando divisões por zero ou Fmax degenerado = 1.0).",
            "",
            "### 5.1. Métricas Individuais por Termo (Todos os Termos Treinados em Cada Faixa — OOF)",
            "",
            "| Faixa | Ontologia | Termos Treinados | OWA Válidos (`None`) | CWA Válidos | Positivos Médios/Termo | IA Médio | Per-Term OWA | Per-Term CWA | Per-Term Overall (ambos válidos) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for ont in ("MF", "BP", "CC"):
            odata = matched_analysis.get(ont, {})
            all_t = odata.get("per_regime_all_terms", {})
            for r in regimes:
                lbl = r["label"]
                s = all_t.get(lbl, {}).get("oof")
                if not s or s["n_terms"] == 0:
                    continue
                lines.append(
                    f"| **{lbl}** | {ont} | {s['n_terms']} | {s['n_owa_valid']} (`{s['n_owa_none']}`) | "
                    f"{s['n_cwa_valid']} | {s['mean_cwa_pos']:.1f} (med {s['median_cwa_pos']:.0f}) | "
                    f"{s['mean_ia']:.2f} | {_fmt_pct(s['owa_macro'])} | **{_fmt_pct(s['cwa_macro'])}** | "
                    f"**{_fmt_pct(s['overall_macro'])}** |"
                )
        lines.append("")

        # 5.2 Intersection coverage & exact subset intersections
        lines += [
            "### 5.2. Cobertura de Interseção entre Experimentos e Subconjuntos Exatos nos Picos",
            "",
        ]
        for ont in ("MF", "BP", "CC"):
            odata = matched_analysis.get(ont)
            if not odata:
                continue
            n_ont_runs = len(odata.get("n_trained_terms_by_regime", {}))
            n_all = odata["n_all_regimes_intersection"]
            ov_str = ", ".join(f"`{k}`: **{v}** termos" for k, v in odata["overlap_counts"].items())
            lines.append(
                f"- **{ont} ({n_ont_runs} runs):** Interseção estrita = **{n_all} termos**. "
                f"Sobreposições parciais: {ov_str}."
            )
            strict_eval = odata.get("strict_intersection_eval")
            if strict_eval and strict_eval["n_terms"] > 0:
                lines += [
                    "",
                    f"#### Interseção Estrita ({ont} — {strict_eval['n_terms']} termos idênticos nos {n_ont_runs} experimentos)",
                    "",
                    "| Faixa | OOF OWA (n) | OOF CWA (n) | OOF Overall (n) | Test CWA (n) | Test Overall (n) |",
                    "| :--- | :---: | :---: | :---: | :---: | :---: |",
                ]
                for r in regimes:
                    lbl = r["label"]
                    if lbl not in strict_eval["by_regime"]:
                        continue
                    so = strict_eval["by_regime"][lbl]["oof"]
                    st = strict_eval["by_regime"][lbl]["test"]
                    lines.append(
                        f"| **{lbl}** | {_fmt_pct(so['owa_macro'])} ({so['n_owa_valid']}) | "
                        f"**{_fmt_pct(so['cwa_macro'])}** ({so['n_cwa_valid']}) | "
                        f"**{_fmt_pct(so['overall_macro'])}** ({so['n_overall_valid']}) | "
                        f"{_fmt_pct(st['cwa_macro'])} ({st['n_cwa_valid']}) | "
                        f"{_fmt_pct(st['overall_macro'])} ({st['n_overall_valid']}) |"
                    )
                lines.append("")

        lines += [
            "",
            "#### Interseções Exatas Focadas nos Dois Picos (`40-50` e `120-130` — Mesmos Termos GO)",
            "",
            "| Ontologia | Recorte de Interseção Exata | Termos em Comum | Faixa | OOF OWA (n vál.) | **OOF CWA (n vál.)** | **OOF Overall (n vál.)** | Test CWA (n vál.) |",
            "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for ont in ("MF", "BP"):
            odata = matched_analysis.get(ont, {})
            for sub in odata.get("subset_intersections", []):
                for m in sub["members"]:
                    so = sub["by_regime"][m]["oof"]
                    st = sub["by_regime"][m]["test"]
                    lines.append(
                        f"| {ont} | {sub['title']} | {sub['n_terms']} | **{m}** | "
                        f"{_fmt_pct(so['owa_macro'])} ({so['n_owa_valid']}) | "
                        f"**{_fmt_pct(so['cwa_macro'])}** ({so['n_cwa_valid']}) | "
                        f"**{_fmt_pct(so['overall_macro'])}** ({so['n_overall_valid']}) | "
                        f"{_fmt_pct(st['cwa_macro'])} ({st['n_cwa_valid']}) |"
                    )
        lines.append("")

        # 5.3 Debiased Fixed-Effects Table
        lines += [
            "### 5.3. Decomposição de Viés de Seleção (Efeito Real do Tamanho do Cluster vs. Facilidade dos Termos)",
            "",
            "Ajustando um modelo aditivo pareado `Score(faixa r, termo t) = α_r + β_t` sobre todos os termos GO compartilhados por `>= 2` experimentos, separamos exatamente:",
            "- **Score Ajustado (Mesmas Funções):** desempenho intrínseco da faixa controlando pela dificuldade exata de cada termo GO.",
            "- **Viés de Seleção (`Bruto - Ajustado`, em p.p.):** positivo (`+`) indica que o sorteio de 8% daquela faixa incluiu categorias GO **mais fáceis que a média**; negativo (`-`) indica categorias **mais difíceis que a média**.",
            "",
            "| Faixa | Ontologia | Termos Compartilhados (CWA) | CWA Bruto | **CWA Ajustado (Mesmas Funções)** | **Viés de Facilidade CWA** | Δ CWA Real vs `20-30` | Overall Bruto | **Overall Ajustado** | **Viés de Facilidade Overall** |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for ont in ("MF", "BP", "CC"):
            fe_cwa = matched_analysis.get(ont, {}).get("fixed_effects_debiased", {}).get("oof_cwa", {}).get("by_regime", {})
            fe_ov = matched_analysis.get(ont, {}).get("fixed_effects_debiased", {}).get("oof_overall", {}).get("by_regime", {})
            for r in regimes:
                lbl = r["label"]
                fc = fe_cwa.get(lbl)
                fo = fe_ov.get(lbl, {})
                if not fc:
                    continue
                b_cwa = f"{fc['selection_bias_pp']:+.2f} p.p." if fc.get("selection_bias_pp") is not None else "—"
                d_cwa = f"{fc['effect_vs_anchor_pp']:+.2f} p.p." if fc.get("effect_vs_anchor_pp") is not None else "—"
                b_ov = f"{fo['selection_bias_pp']:+.2f} p.p." if fo.get("selection_bias_pp") is not None else "—"
                lines.append(
                    f"| **{lbl}** | {ont} | {fc['n_shared_valid_terms']}/{fc['n_total_valid_terms']} | "
                    f"{_fmt_pct(fc['raw_mean'])} | **{_fmt_pct(fc['adjusted_mean'])}** | **{b_cwa}** | {d_cwa} | "
                    f"{_fmt_pct(fo.get('raw_mean'))} | **{_fmt_pct(fo.get('adjusted_mean'))}** | **{b_ov}** |"
                )
        lines.append("")

        # 5.4 Pairwise Matched-Term Comparisons involving peaks
        lines += [
            "### 5.4. Comparações Pareadas Diretas (`A ∩ B` — Exatamente os Mesmos Termos GO)",
            "",
            "| Ontologia | Par (`A` vs `B`) | Termos `A ∩ B` | OOF CWA `A -> B` (`Δ B-A`, vitórias B) | OOF Overall `A -> B` (`Δ B-A`, vitórias B) | Test CWA `A -> B` (`Δ B-A`) |",
            "| :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for ont in ("MF", "BP", "CC"):
            for pw in matched_analysis.get(ont, {}).get("pairwise_intersections", []):
                if pw["n_shared_terms"] == 0:
                    continue
                oc = pw.get("oof_cwa")
                oo = pw.get("oof_overall")
                tc = pw.get("test_cwa")
                oc_str = (
                    f"{100*oc['mean_a']:.2f}% -> {100*oc['mean_b']:.2f}% (**{oc['delta_b_minus_a_pp']:+.2f} pp**, {oc['b_wins']}/{oc['n_valid_paired']})"
                    if oc else "—"
                )
                oo_str = (
                    f"{100*oo['mean_a']:.2f}% -> {100*oo['mean_b']:.2f}% (**{oo['delta_b_minus_a_pp']:+.2f} pp**, {oo['b_wins']}/{oo['n_valid_paired']})"
                    if oo else "—"
                )
                tc_str = (
                    f"{100*tc['mean_a']:.2f}% -> {100*tc['mean_b']:.2f}% ({tc['delta_b_minus_a_pp']:+.2f} pp, n={tc['n_valid_paired']})"
                    if tc else "—"
                )
                lines.append(
                    f"| {ont} | `{pw['a']}` vs `{pw['b']}` | {pw['n_shared_terms']} | {oc_str} | {oo_str} | {tc_str} |"
                )
        # 5.5 Diagnostic summary of early-stopping collapses vs selection bias
        any_collapsed = [
            (r["label"], c)
            for r in regimes
            for c in r.get("collapsed_models", [])
        ]
        if any_collapsed:
            lines += [
                "### 5.5. Diagnóstico da Causa Raiz: Colapso de Early-Stopping (`best_trees = 1`) + Viés de Amostragem em `120-130`",
                "",
                "A análise por coluna revelou **dois fenômenos combinados** que explicam integralmente o vale em `50-60`/`80-90` e o salto aparente em `120-130`:",
                "1. **Nos mesmos termos GO (sem colapso), o desempenho por termo é praticamente invariante ao tamanho do cluster** (variações tipicamente `< 1.5 p.p.` entre `10-20`, `20-30`, `40-50`, `50-60`, `80-90` e `120-130`).",
                "2. **Colapso de Early-Stopping em clusters grandes de alto IA (`50-60` e `80-90`):** quando 50–90 termos raros de alto IA (`IA médio ~ 4.7–6.1`) são agrupados, o shift inicial de prior causado por `RNS + y_soft` faz a BCE mascarada de validação subir levemente nas primeiras 200 árvores, disparando parada prematura em **`best_trees = 1`** (CWA ~ `1%`):",
            ]
            for r_lbl, cm in any_collapsed:
                lines.append(
                    f"   - Faixa **`{r_lbl}`** — `{cm['ontology']}:{cm['cluster_id']}` (split `{cm['fold']}`, {cm['n_targets']} termos): parou em **`best_trees = {cm['best_trees']}`** (`Overall = {_fmt_pct(cm['overall_score'])}`)."
                )
            lines += [
                "3. **Viés de seleção na amostra de 8% em `120-130`:** como `120-130` possui apenas 11 clusters totais em MF e 37 em BP, a seleção de 8% escolheu apenas **1 cluster mediano em MF (`IA médio = 2.23`)** e **3 clusters de baixo/médio IA em BP (`IA médio = 1.55`)**, evitando por sorte a cauda de alto IA (`IA > 4.5`) onde ocorre o colapso `best_trees = 1` e introduzindo um viés positivo de facilidade de **`+22.82 p.p.` em MF CWA** (`+2.42 p.p.` em BP CWA).",
                "",
            ]
    rel_figs = figures_dir.relative_to(report_path.parent) if figures_dir.is_relative_to(report_path.parent) else figures_dir
    lines += [
        "## 6. Gráficos Diagnósticos",
        "",
        f"![Velocidade e Termos por Segundo]({rel_figs}/a1_terms_per_sec_comparison.png)",
        "",
        f"![Projeções de Treinamento Completo]({rel_figs}/a1_full_training_projections.png)",
        "",
        f"![Sweet-Spot Velocidade vs Qualidade (OOF)]({rel_figs}/a1_sweet_spot_tradeoff.png)",
        "",
        f"![Sweet-Spot Velocidade vs Qualidade (Time-Split Test)]({rel_figs}/a1_sweet_spot_tradeoff_test.png)",
        "",
        f"![Decomposição por Termo e Viés de Seleção (Mesmas Funções GO)]({rel_figs}/a1_matched_terms_debiased_comparison.png)",
        "",
    ]

    return "\n".join(lines)


def run_optimization_a1_analysis(
    experiments_dir: Path,
    clusterings_root: Path,
    report_path: Path,
    json_path: Path,
    figures_dir: Path,
    explicit_experiments: list[Path] | None = None,
    target_ranges: list[tuple[int, int]] = DEFAULT_A1_RANGES,
) -> dict[str, Any]:
    """End-to-end runner: discover/load A1 experiments, compute projections, plot, and save reports."""
    if explicit_experiments:
        exp_paths = [Path(p) for p in explicit_experiments]
        missing_ranges: list[tuple[int, int]] = []
    else:
        found = discover_a1_experiments(experiments_dir, target_ranges=target_ranges)
        exp_paths = []
        missing_ranges = []
        for lo, hi in target_ranges:
            cname = f"clustering-40-{lo}-{hi}"
            if cname in found:
                exp_paths.append(found[cname])
            else:
                missing_ranges.append((lo, hi))

    if not exp_paths:
        raise FileNotFoundError(
            f"No matching Optimization A1 experiments found in {experiments_dir}."
        )

    regimes = [analyze_regime(p, clusterings_root) for p in exp_paths]
    regimes.sort(key=lambda r: (r["midpoint"], r["min_cluster_size"], r["max_cluster_size"]))

    from proteo_prism.per_term_evaluation import analyze_matched_terms_across_regimes

    project_dir = clusterings_root.resolve().parent.parent
    matched_analysis = analyze_matched_terms_across_regimes(regimes, project_dir=project_dir)

    figures_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)

    fig_speed = figures_dir / "a1_terms_per_sec_comparison.png"
    fig_proj = figures_dir / "a1_full_training_projections.png"
    fig_trade = figures_dir / "a1_sweet_spot_tradeoff.png"
    fig_trade_test = figures_dir / "a1_sweet_spot_tradeoff_test.png"
    fig_matched = figures_dir / "a1_matched_terms_debiased_comparison.png"

    _plot_speed_comparison(regimes, fig_speed)
    _plot_full_projections(regimes, fig_proj)
    _plot_sweet_spot_tradeoff(regimes, fig_trade, metric_prefix="oof")
    _plot_sweet_spot_tradeoff(regimes, fig_trade_test, metric_prefix="test")
    _plot_matched_terms_debiased(regimes, matched_analysis, fig_matched)

    md_text = build_markdown_report(
        regimes,
        missing_ranges,
        figures_dir,
        report_path,
        matched_analysis=matched_analysis,
    )
    report_path.write_text(md_text, encoding="utf-8")

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "regimes": regimes,
        "matched_terms_analysis": matched_analysis,
        "missing_ranges": [f"{lo}-{hi}" for lo, hi in missing_ranges],
        "report_path": str(report_path),
        "figures": {
            "speed_comparison": str(fig_speed),
            "full_projections": str(fig_proj),
            "sweet_spot_tradeoff": str(fig_trade),
            "sweet_spot_tradeoff_test": str(fig_trade_test),
            "matched_terms_debiased": str(fig_matched),
        },
    }
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
