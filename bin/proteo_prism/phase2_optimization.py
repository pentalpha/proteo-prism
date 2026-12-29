"""
Phase 2 Multi-Round Classifier Optimization Engine for Proteo-PRISM.

Implements the 3-round optimization workflow across GO ontologies (MF, BP, CC)
and DeepLoc, designed for multi-day, multi-GPU Slurm execution with idempotent
split-level and trial-level resume:

  - Round 1 (Broad Exploration):
      Evaluates `n_random_configs` random combinations from `base_hyperparameter_space`
      on representative clusters (`rep_perc`, e.g. 8%) using fast validation splits
      (`first_last` -> `[0, K-1]`). Computes validation metrics ONLY (no test metrics).

  - Round 2 (Focused High-Performance Refinement):
      Per task, selects the top 20% combinations from Round 1 (by mean OOF Validation
      Overall Score across that task's Round 1 clusters), computes refined ranges
      (`min..max` +/- 10% distance for `int`/`float`; `min..max` without expansion for
      `discrete_choice`), and evaluates `n_random_configs // 2` combinations on
      `rep_perc * 2` representative clusters. Any Round 2 cluster that was NOT already
      evaluated in Round 1 also receives +1 extra combination: the best Round 1 config
      of its nearest Round 1 representative in standardized `log10(freq) x IA` space.
      Computes validation metrics ONLY (no test metrics).

  - Round 3 (Full 5-Split Ensemble Training & Raw Test Evaluation, only when `n_rounds == 3`):
      Trains ALL splits (`0 .. K-1`) for ALL clusters of every planned task:
        * Clusters optimized in Round 1 and/or Round 2 use their own highest-validation
          configuration across Rounds 1 & 2.
        * Remaining unoptimized clusters inherit the highest-validation configuration of
          their nearest Round 2 representative in standardized `log10(freq) x IA` space.
      Saves full `.joblib` models, OOF validation predictions, test ensemble predictions,
      and evaluates test metrics using RAW prediction scores (`normalize_go=False`).
"""
from __future__ import annotations

from datetime import datetime
import json
import math
import os
from pathlib import Path
import socket
import threading
from typing import Any

import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
import polars as pl

from proteo_prism.optimization_utils import evaluate_predictions_filtered
from proteo_prism.prepared_datasets import (
    load_semi_ready_deeploc_targets,
    load_semi_ready_go_targets,
)
from proteo_prism.progress_tracker import compute_model_duration_weight
from proteo_prism.sample_metaparameters import (
    base_hyperparameter_space,
    compute_high_performance_space,
    config_dedup_key,
    normalize_sampled_config,
    sample_hyperparameter_configs,
)
from proteo_prism.significant_clusters import (
    OntologyClusterSelection,
    select_significant_clusters_for_ontology,
)

TASK_SEED_OFFSETS: dict[str, int] = {
    "MF": 10_000,
    "BP": 20_000,
    "CC": 30_000,
    "DEEPLOC": 40_000,
}


def unique_tmp_path(path: Path, suffix_ext: str = "") -> Path:
    host = socket.gethostname().split(".")[0]
    tag = f"{host}.{os.getpid()}.{threading.get_ident()}"
    if suffix_ext:
        return path.with_name(f".{path.stem}.{tag}.tmp{suffix_ext}")
    return path.with_name(f".{path.name}.{tag}.tmp")


def atomic_write_json(path: Path, payload: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = unique_tmp_path(path, suffix_ext=".json")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def estimate_cluster_valid_proteins_by_split(
    clusters_json: dict,
    feat_manifest: dict,
) -> dict[str, dict[str, Any]]:
    """
    Precompute per-split and mean valid (non-all-NaN) training protein counts for every
    GO cluster and for `deeploc_all`, enabling exact `n_valid_proteins * (n_categories * 0.2)`
    duration weighting before any split is trained.
    """
    n_splits = int(feat_manifest["n_splits"])
    folds_manifest = feat_manifest.get("folds", {})
    out: dict[str, dict[str, Any]] = {}

    for ont_key, ont_data in clusters_json.get("ontologies", {}).items():
        for c_obj in ont_data.get("clusters", []):
            cid = str(c_obj["cluster_id"])
            all_nan_map = (
                c_obj.get("all_nan_y_with_cond_pct")
                or c_obj.get("all_nan_y_pct")
                or {}
            )
            by_sp: dict[str, float] = {}
            for fk in range(n_splits):
                valid_sum = 0.0
                for jk in range(n_splits):
                    if jk == fk:
                        continue
                    v_rows_j = float(folds_manifest.get(f"fold_{jk}", {}).get("val_rows", 0))
                    nan_pct_j = float(all_nan_map.get(f"split_{jk}", 0.0))
                    valid_sum += v_rows_j * max(0.0, 1.0 - nan_pct_j / 100.0)
                if valid_sum <= 0:
                    valid_sum = float(c_obj.get("n_proteins", 1000))
                by_sp[str(fk)] = round(valid_sum, 1)
            mean_v = round(sum(by_sp.values()) / max(1, len(by_sp)), 1)
            out[cid] = {
                "cluster_id": cid,
                "ontology": ont_key.upper(),
                "n_terms": int(c_obj["n_terms"]),
                "ia_mean": float(c_obj["ia_mean"]),
                "freq_mean": float(c_obj["freq_mean"]),
                "n_proteins": int(c_obj.get("n_proteins", 0)),
                "valid_proteins_by_split": by_sp,
                "mean_valid_proteins": mean_v,
            }

    dl_by_sp = {
        str(fk): float(folds_manifest.get(f"fold_{fk}", {}).get("deeploc_train_rows", 24000))
        for fk in range(n_splits)
    }
    dl_mean = round(sum(dl_by_sp.values()) / max(1, len(dl_by_sp)), 1)
    out["deeploc_all"] = {
        "cluster_id": "deeploc_all",
        "ontology": "DEEPLOC",
        "n_terms": 15,
        "ia_mean": None,
        "freq_mean": None,
        "n_proteins": int(feat_manifest.get("deeploc_train_rows", 0)),
        "valid_proteins_by_split": dl_by_sp,
        "mean_valid_proteins": dl_mean,
    }
    return out


def compute_round_cluster_selections(
    clusters_json: dict,
    planned_tasks: list[str],
    rep_perc: float = 0.08,
    significant_k: int | None = None,
    deeploc_n_terms: int = 15,
) -> dict[str, dict[str, Any]]:
    """
    Determine Round 1, Round 2, and Round 3 cluster sets and nearest-representative
    mappings (`r1_nearest_map`, `r2_nearest_map`) for every planned task.
    """
    selections_by_task: dict[str, dict[str, Any]] = {}
    for t_upper in planned_tasks:
        if t_upper == "DEEPLOC":
            selections_by_task["DEEPLOC"] = {
                "task": "DEEPLOC",
                "n_total_clusters": 1,
                "all_cluster_ids": ["deeploc_all"],
                "round1_cluster_ids": ["deeploc_all"],
                "round2_cluster_ids": ["deeploc_all"],
                "round3_cluster_ids": ["deeploc_all"],
                "r1_nearest_map": {"deeploc_all": "deeploc_all"},
                "r1_distance_map": {"deeploc_all": 0.0},
                "r2_nearest_map": {"deeploc_all": "deeploc_all"},
                "r2_distance_map": {"deeploc_all": 0.0},
                "deeploc_n_terms": int(deeploc_n_terms),
            }
            continue

        ont_low = t_upper.lower()
        ont_clusters = clusters_json["ontologies"][ont_low]["clusters"]
        m_total = len(ont_clusters)
        if significant_k is not None:
            k1 = max(1, min(m_total, int(significant_k)))
            k2 = max(1, min(m_total, int(significant_k) * 2))
        else:
            k1 = max(1, min(m_total, int(math.ceil(m_total * float(rep_perc)))))
            rep_r2 = min(1.0, float(rep_perc) * 2.0)
            k2 = max(1, min(m_total, int(math.ceil(m_total * rep_r2))))

        sel_r1: OntologyClusterSelection = select_significant_clusters_for_ontology(
            ontology=ont_low,
            clusters=ont_clusters,
            n_select=k1,
        )
        sel_r2: OntologyClusterSelection = select_significant_clusters_for_ontology(
            ontology=ont_low,
            clusters=ont_clusters,
            n_select=k2,
        )
        all_cids = [str(c["cluster_id"]) for c in ont_clusters]
        selections_by_task[t_upper] = {
            "task": t_upper,
            "n_total_clusters": m_total,
            "all_cluster_ids": all_cids,
            "round1_cluster_ids": list(sel_r1.selected_cluster_ids),
            "round2_cluster_ids": list(sel_r2.selected_cluster_ids),
            "round3_cluster_ids": all_cids,
            "r1_nearest_map": dict(sel_r1.nearest_selected_map),
            "r1_distance_map": {k: round(float(v), 6) for k, v in sel_r1.distance_to_nearest.items()},
            "r2_nearest_map": dict(sel_r2.nearest_selected_map),
            "r2_distance_map": {k: round(float(v), 6) for k, v in sel_r2.distance_to_nearest.items()},
            "r1_selection_summary": sel_r1.to_dict(),
            "r2_selection_summary": sel_r2.to_dict(),
        }
    return selections_by_task


def plot_phase2_round_clusters_map(
    clusters_json: dict,
    selections_by_task: dict[str, dict[str, Any]],
    n_rounds: int,
    out_path: Path,
) -> None:
    """Plot GO cluster map highlighting Round 1 representatives, Round 2 representatives, and Round 3 clusters."""
    go_tasks = [t for t in selections_by_task if t in ("MF", "BP", "CC")]
    if not go_tasks:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig = Figure(figsize=(6.2 * len(go_tasks), 5.6), facecolor="white")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, len(go_tasks), squeeze=False)

    for idx, t_upper in enumerate(go_tasks):
        ax = axes[0, idx]
        ont_clusters = clusters_json["ontologies"][t_upper.lower()]["clusters"]
        sel = selections_by_task[t_upper]
        r1_set = set(sel["round1_cluster_ids"])
        r2_set = set(sel["round2_cluster_ids"]) if n_rounds >= 2 else set()

        r3_only = [c for c in ont_clusters if c["cluster_id"] not in r1_set and c["cluster_id"] not in r2_set]
        r2_only = [c for c in ont_clusters if c["cluster_id"] in r2_set and c["cluster_id"] not in r1_set]
        r1_both = [c for c in ont_clusters if c["cluster_id"] in r1_set and c["cluster_id"] in r2_set]
        r1_only = [c for c in ont_clusters if c["cluster_id"] in r1_set and c["cluster_id"] not in r2_set]

        if r3_only:
            ax.scatter(
                [c["freq_mean"] for c in r3_only],
                [c["ia_mean"] for c in r3_only],
                s=36,
                c="#cbd5e1",
                alpha=0.75,
                label=f"Round 3 only ({len(r3_only)})" if n_rounds == 3 else f"Unselected ({len(r3_only)})",
            )
        if r2_only:
            ax.scatter(
                [c["freq_mean"] for c in r2_only],
                [c["ia_mean"] for c in r2_only],
                s=76,
                c="#f59e0b",
                edgecolors="#78350f",
                linewidths=0.9,
                marker="^",
                label=f"Round 2 new rep ({len(r2_only)})",
            )
        if r1_only:
            ax.scatter(
                [c["freq_mean"] for c in r1_only],
                [c["ia_mean"] for c in r1_only],
                s=90,
                c="#2563eb",
                edgecolors="#1e3a8a",
                linewidths=1.0,
                marker="o",
                label=f"Round 1 rep ({len(r1_only)})",
            )
        if r1_both:
            ax.scatter(
                [c["freq_mean"] for c in r1_both],
                [c["ia_mean"] for c in r1_both],
                s=110,
                c="#dc2626",
                edgecolors="#450a0a",
                linewidths=1.1,
                marker="*",
                label=f"Round 1 & 2 rep ({len(r1_both)})",
            )

        ax.set_xscale("log")
        ax.set_xlabel("Mean Cluster Protein Frequency (log10)", fontsize=9.5, fontweight="bold")
        ax.set_ylabel("Mean Cluster Information Accretion (IA)", fontsize=9.5, fontweight="bold")
        ax.set_title(
            f"{t_upper}: R1={len(r1_set)}, R2={len(r2_set) if n_rounds >= 2 else 0}, Total={len(ont_clusters)}",
            fontsize=10.5,
            fontweight="bold",
        )
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.legend(loc="best", fontsize=8.0, framealpha=0.9)

    fig.tight_layout()
    tmp_png = unique_tmp_path(out_path, suffix_ext=".png")
    fig.savefig(tmp_png, dpi=160)
    os.replace(tmp_png, out_path)


def make_trial_slot_id(round_idx: int, cluster_id: str, slot_idx: int) -> str:
    return f"r{round_idx}__{cluster_id}__slot_{slot_idx:03d}"


def build_phase2_tracker_plan(
    planned_tasks: list[str],
    selections_by_task: dict[str, dict[str, Any]],
    cluster_valid_info: dict[str, dict[str, Any]],
    n_rounds: int,
    n_random_configs: int,
    opt_active_splits: list[int],
    full_active_splits: list[int],
    go_targets_base: Path,
    dl_targets_dir: Path,
) -> dict[str, list[dict[str, Any]]]:
    """
    Build the exact deterministic list of planned items per task across Rounds `1..n_rounds`
    for `OverallProgressTracker` and `npad_slurm_orchestrator.py`.

    Every item has deterministic `runs_rel_dir`, `summary_rel_path`, `active_splits`,
    `valid_proteins_by_split`, and `mean_valid_proteins`, so progress and ETA
    (`weight = n_valid_proteins * (n_categories * 0.2)`) are 100% accurate from second 0.
    """
    n_r1 = int(n_random_configs)
    n_r2_base = max(1, int(n_random_configs) // 2)

    tracker_plan: dict[str, list[dict[str, Any]]] = {}
    for t_upper in planned_tasks:
        items: list[dict[str, Any]] = []
        sel = selections_by_task[t_upper]
        r1_cids = list(sel["round1_cluster_ids"])
        r1_set = set(r1_cids)
        r2_cids = list(sel["round2_cluster_ids"])
        r3_cids = list(sel["round3_cluster_ids"])

        def _c_meta(cid: str) -> tuple[int, dict[str, float], float, Path]:
            info = cluster_valid_info[cid]
            n_terms = int(sel.get("deeploc_n_terms", info["n_terms"])) if cid == "deeploc_all" else int(info["n_terms"])
            t_dir = dl_targets_dir if cid == "deeploc_all" else (go_targets_base / cid)
            return n_terms, dict(info["valid_proteins_by_split"]), float(info["mean_valid_proteins"]), t_dir

        # Round 1 items
        for cid in r1_cids:
            n_terms, vp_map, vp_mean, t_dir = _c_meta(cid)
            for slot_idx in range(n_r1):
                tid = make_trial_slot_id(1, cid, slot_idx)
                items.append(
                    {
                        "item_id": tid,
                        "round": 1,
                        "slot_idx": slot_idx,
                        "cluster_id": cid,
                        "group_key": f"{t_upper}:{cid}" if t_upper != "DEEPLOC" else "DEEPLOC",
                        "n_terms": n_terms,
                        "target_dir": str(t_dir),
                        "active_splits": list(opt_active_splits),
                        "predict_test": False,
                        "save_models": False,
                        "runs_rel_dir": f"round_1/{t_upper}/{cid}/slot_{slot_idx:03d}",
                        "summary_rel_path": f"optimization/trials/{t_upper}/{tid}_summary.json",
                        "valid_proteins_by_split": vp_map,
                        "mean_valid_proteins": vp_mean,
                        "count_in_categories": (n_rounds == 1 and slot_idx == 0),
                    }
                )

        # Round 2 items
        if n_rounds >= 2:
            for cid in r2_cids:
                n_terms, vp_map, vp_mean, t_dir = _c_meta(cid)
                # Clusters NOT in Round 1 receive +1 transferred best config from nearest Round 1 cluster
                n_slots_c = n_r2_base if (cid in r1_set) else (n_r2_base + 1)
                for slot_idx in range(n_slots_c):
                    tid = make_trial_slot_id(2, cid, slot_idx)
                    items.append(
                        {
                            "item_id": tid,
                            "round": 2,
                            "slot_idx": slot_idx,
                            "cluster_id": cid,
                            "group_key": f"{t_upper}:{cid}" if t_upper != "DEEPLOC" else "DEEPLOC",
                            "n_terms": n_terms,
                            "target_dir": str(t_dir),
                            "active_splits": list(opt_active_splits),
                            "predict_test": False,
                            "save_models": False,
                            "runs_rel_dir": f"round_2/{t_upper}/{cid}/slot_{slot_idx:03d}",
                            "summary_rel_path": f"optimization/trials/{t_upper}/{tid}_summary.json",
                            "valid_proteins_by_split": vp_map,
                            "mean_valid_proteins": vp_mean,
                            "count_in_categories": (n_rounds == 2 and slot_idx == 0),
                        }
                    )

        # Round 3 items (Full training across all splits + raw test evaluation)
        if n_rounds >= 3:
            for cid in r3_cids:
                n_terms, vp_map, vp_mean, t_dir = _c_meta(cid)
                gk = "DEEPLOC" if t_upper == "DEEPLOC" else (t_upper if len(r3_cids) == 1 else f"{t_upper}:{cid}")
                items.append(
                    {
                        "item_id": f"r3__{cid}",
                        "round": 3,
                        "slot_idx": 0,
                        "cluster_id": cid,
                        "group_key": gk,
                        "n_terms": n_terms,
                        "target_dir": str(t_dir),
                        "active_splits": list(full_active_splits),
                        "predict_test": True,
                        "save_models": True,
                        "runs_rel_dir": f"round_3/{t_upper}/{cid}",
                        "summary_rel_path": f"validation_metrics/{cid}_cluster_summary.json",
                        "valid_proteins_by_split": vp_map,
                        "mean_valid_proteins": vp_mean,
                        "count_in_categories": True,
                    }
                )

        tracker_plan[t_upper] = items
    return tracker_plan


def ensure_round1_task_plan(
    exp_dir: Path,
    task_upper: str,
    selection_info: dict[str, Any],
    n_random_configs: int,
    opt_active_splits: list[int],
    seed: int,
) -> dict[str, Any]:
    """Create or reload frozen `<exp_dir>/optimization/round1_plan_<TASK>.json`."""
    plan_path = exp_dir / "optimization" / f"round1_plan_{task_upper}.json"
    if plan_path.is_file():
        return json.loads(plan_path.read_text(encoding="utf-8"))

    # Use a shared Round 1 seed across all tasks so `r1_cfg_000 .. r1_cfg_{N-1}` are
    # identical across MF, BP, CC, and DEEPLOC, and each task ranks them independently
    # by its own validation OOF Overall Score to derive task-specific Round 2 ranges.
    r1_shared_seed = int(seed) + 101
    sampled_configs = sample_hyperparameter_configs(
        n_configs=int(n_random_configs),
        space=base_hyperparameter_space,
        seed=r1_shared_seed,
        is_deeploc=False,
        id_prefix="r1_cfg",
    )

    trials: list[dict[str, Any]] = []
    for cid in selection_info["round1_cluster_ids"]:
        for slot_idx, cfg in enumerate(sampled_configs):
            tid = make_trial_slot_id(1, cid, slot_idx)
            trials.append(
                {
                    "trial_id": tid,
                    "round": 1,
                    "task": task_upper,
                    "cluster_id": cid,
                    "slot_idx": slot_idx,
                    "config_id": cfg["config_id"],
                    "config_source": "round1_random",
                    "source_cluster_id": None,
                    "sampled_config": cfg,
                    "active_splits": list(opt_active_splits),
                    "runs_rel_dir": f"round_1/{task_upper}/{cid}/slot_{slot_idx:03d}",
                    "summary_rel_path": f"optimization/trials/{task_upper}/{tid}_summary.json",
                }
            )

    payload = {
        "round": 1,
        "task": task_upper,
        "seed": r1_shared_seed,
        "active_splits": list(opt_active_splits),
        "selected_clusters": list(selection_info["round1_cluster_ids"]),
        "n_random_configs": int(n_random_configs),
        "hyperparameter_space": base_hyperparameter_space,
        "sampled_configs": sampled_configs,
        "trials": trials,
    }
    atomic_write_json(plan_path, payload)
    return payload


def load_completed_task_trials(
    exp_dir: Path,
    task_upper: str,
    rounds_filter: set[int] | None = None,
) -> list[dict[str, Any]]:
    """Load all completed `*_summary.json` trial files for `task_upper` (optionally filtered by round)."""
    trials_dir = exp_dir / "optimization" / "trials" / task_upper
    if not trials_dir.is_dir():
        return []
    records: list[dict[str, Any]] = []
    for p in sorted(trials_dir.glob("*_summary.json")):
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
            if rounds_filter is not None and int(rec.get("round", -1)) not in rounds_filter:
                continue
            records.append(rec)
        except Exception:
            continue
    return records


def select_best_trial_for_cluster(trials: list[dict[str, Any]], cluster_id: str) -> dict[str, Any]:
    """
    Return the trial record for `cluster_id` with the highest OOF Validation `Overall Score`.
    Strictly uses validation metrics ONLY (never test metrics).
    """
    cands = [t for t in trials if str(t.get("cluster_id")) == cluster_id]
    if not cands:
        raise ValueError(f"No completed optimization trials found for cluster '{cluster_id}'.")

    def _val_key(rec: dict[str, Any]) -> tuple[float, int, str]:
        oof = rec.get("oof_validation") or {}
        ov = oof.get("Overall Score")
        score = float(ov) if (ov is not None and not math.isnan(float(ov))) else -1.0
        # Tie-breaker: prefer Round 2 over Round 1, then deterministic trial_id
        return (score, int(rec.get("round", 0)), str(rec.get("trial_id", "")))

    return max(cands, key=_val_key)


def ensure_round2_task_plan(
    exp_dir: Path,
    task_upper: str,
    selection_info: dict[str, Any],
    r1_plan: dict[str, Any],
    n_random_configs: int,
    opt_active_splits: list[int],
    seed: int,
    top_fraction: float = 0.20,
    expand_fraction: float = 0.10,
) -> dict[str, Any]:
    """
    Once all Round 1 trials of `task_upper` are complete on disk, compute the task's
    high-performance refined hyperparameter space (top 20% combinations +/- 10% range)
    and build/persist frozen `<exp_dir>/optimization/round2_plan_<TASK>.json`.
    """
    plan_path = exp_dir / "optimization" / f"round2_plan_{task_upper}.json"
    if plan_path.is_file():
        return json.loads(plan_path.read_text(encoding="utf-8"))

    is_dl = task_upper == "DEEPLOC"
    r1_trials = load_completed_task_trials(exp_dir, task_upper, rounds_filter={1})
    expected_r1_ids = {t["trial_id"] for t in r1_plan["trials"]}
    done_r1_ids = {t["trial_id"] for t in r1_trials}
    missing = sorted(expected_r1_ids - done_r1_ids)
    if missing:
        raise RuntimeError(
            f"Cannot build Round 2 plan for {task_upper}: {len(missing)} Round 1 trial(s) incomplete "
            f"(first missing: {missing[0]})."
        )

    # Aggregate mean OOF Validation Overall Score per Round 1 config_id across Round 1 clusters
    scores_by_cfg_id: dict[str, list[float]] = {}
    cluster_scores_by_cfg_id: dict[str, dict[str, float]] = {}
    cfg_by_id: dict[str, dict[str, Any]] = {
        str(c["config_id"]): c for c in r1_plan["sampled_configs"]
    }
    r1_keys_by_cluster: dict[str, set[str]] = {}
    all_r1_keys: set[str] = set()

    for tr in r1_trials:
        cid = str(tr["cluster_id"])
        cfg_id = str(tr["config_id"])
        scfg = tr["sampled_config"]
        dkey = config_dedup_key(scfg, is_deeploc=is_dl)
        r1_keys_by_cluster.setdefault(cid, set()).add(dkey)
        all_r1_keys.add(dkey)

        ov = (tr.get("oof_validation") or {}).get("Overall Score")
        if ov is not None and not math.isnan(float(ov)):
            scores_by_cfg_id.setdefault(cfg_id, []).append(float(ov))
            cluster_scores_by_cfg_id.setdefault(cfg_id, {})[cid] = round(float(ov), 6)

    scored_configs: list[tuple[dict[str, Any], float]] = []
    for cfg_id, cfg_obj in cfg_by_id.items():
        vals = scores_by_cfg_id.get(cfg_id, [])
        if vals:
            scored_configs.append((cfg_obj, float(np.mean(vals))))

    refined_space, space_diag = compute_high_performance_space(
        scored_configs=scored_configs,
        base_space=base_hyperparameter_space,
        top_fraction=top_fraction,
        expand_fraction=expand_fraction,
    )
    top_ids_set = set(space_diag.get("top_config_ids") or [])
    ranked_pairs = sorted(scored_configs, key=lambda item: item[1], reverse=True)
    config_ranking = [
        {
            "rank": rank_idx,
            "config_id": str(c_obj.get("config_id")),
            "mean_val_oof_overall_score": round(float(sc), 6),
            "selected_in_top_20pct": str(c_obj.get("config_id")) in top_ids_set,
            "per_cluster_val_oof_overall": cluster_scores_by_cfg_id.get(str(c_obj.get("config_id")), {}),
            "parameters": c_obj,
        }
        for rank_idx, (c_obj, sc) in enumerate(ranked_pairs, start=1)
    ]

    space_path = exp_dir / "optimization" / f"round2_space_{task_upper}.json"
    atomic_write_json(
        space_path,
        {
            "task": task_upper,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "config_ranking": config_ranking,
            "diagnostics": space_diag,
            "refined_space": refined_space,
        },
    )

    n_r2_random = max(1, int(n_random_configs) // 2)
    task_seed_r2 = int(seed) + TASK_SEED_OFFSETS.get(task_upper, 50_000) + 202
    r2_sampled_configs = sample_hyperparameter_configs(
        n_configs=n_r2_random,
        space=refined_space,
        seed=task_seed_r2,
        is_deeploc=is_dl,
        exclude_keys=all_r1_keys,
        id_prefix=f"r2_{task_upper.lower()}_cfg",
    )

    r1_cids_set = set(selection_info["round1_cluster_ids"])
    r1_nearest_map: dict[str, str] = selection_info["r1_nearest_map"]
    r2_cids: list[str] = list(selection_info["round2_cluster_ids"])

    trials: list[dict[str, Any]] = []
    for cid in r2_cids:
        cluster_configs: list[tuple[dict[str, Any], str, str | None]] = []
        tried_on_cid = set(r1_keys_by_cluster.get(cid, set()))

        # Extra transfer rule (project_guidelines.md line 262):
        # Include the best Round 1 config of the nearest Round 1 cluster ONLY if not already tried on `cid`.
        nearest_r1_cid = r1_nearest_map[cid]
        best_r1_trial = select_best_trial_for_cluster(r1_trials, nearest_r1_cid)
        best_r1_cfg = dict(best_r1_trial["sampled_config"])
        best_r1_key = config_dedup_key(best_r1_cfg, is_deeploc=is_dl)

        if cid not in r1_cids_set and best_r1_key not in tried_on_cid:
            transfer_cfg = {
                **normalize_sampled_config(best_r1_cfg),
                "config_id": f"r2_xfer_{nearest_r1_cid}_{best_r1_cfg.get('config_id', 'best')}",
            }
            cluster_configs.append((transfer_cfg, "round1_nearest_transfer", nearest_r1_cid))
            tried_on_cid.add(best_r1_key)

        for r2_cfg in r2_sampled_configs:
            r2_key = config_dedup_key(r2_cfg, is_deeploc=is_dl)
            if r2_key in tried_on_cid:
                # Sample a replacement distinct from `tried_on_cid` so slot count stays exact
                repl = sample_hyperparameter_configs(
                    n_configs=1,
                    space=refined_space,
                    seed=task_seed_r2 + len(trials) + 997,
                    is_deeploc=is_dl,
                    exclude_keys=tried_on_cid,
                    id_prefix=f"r2_{task_upper.lower()}_repl",
                )[0]
                cluster_configs.append((repl, "round2_refined_random", None))
                tried_on_cid.add(config_dedup_key(repl, is_deeploc=is_dl))
            else:
                cluster_configs.append((r2_cfg, "round2_refined_random", None))
                tried_on_cid.add(r2_key)

        for slot_idx, (scfg, c_src, src_cid) in enumerate(cluster_configs):
            tid = make_trial_slot_id(2, cid, slot_idx)
            trials.append(
                {
                    "trial_id": tid,
                    "round": 2,
                    "task": task_upper,
                    "cluster_id": cid,
                    "slot_idx": slot_idx,
                    "config_id": scfg["config_id"],
                    "config_source": c_src,
                    "source_cluster_id": src_cid,
                    "sampled_config": scfg,
                    "active_splits": list(opt_active_splits),
                    "runs_rel_dir": f"round_2/{task_upper}/{cid}/slot_{slot_idx:03d}",
                    "summary_rel_path": f"optimization/trials/{task_upper}/{tid}_summary.json",
                }
            )

    payload = {
        "round": 2,
        "task": task_upper,
        "seed": task_seed_r2,
        "active_splits": list(opt_active_splits),
        "selected_clusters": r2_cids,
        "n_r2_random_configs": n_r2_random,
        "refined_space_file": str(space_path.name),
        "refined_space": refined_space,
        "space_diagnostics": space_diag,
        "sampled_configs": r2_sampled_configs,
        "trials": trials,
    }
    atomic_write_json(plan_path, payload)
    return payload


def ensure_round3_task_plan(
    exp_dir: Path,
    task_upper: str,
    selection_info: dict[str, Any],
    r1_plan: dict[str, Any],
    r2_plan: dict[str, Any],
    full_active_splits: list[int],
) -> dict[str, Any]:
    """
    Once Rounds 1 and 2 of `task_upper` are complete on disk, select the winning
    hyperparameter combination for EVERY cluster in `task_upper`:
      - Previously optimized clusters (in Round 1 and/or Round 2): best own validation
        combination across Rounds 1 & 2.
      - Remaining unoptimized clusters: best validation combination of their nearest
        Round 2 representative cluster.
    Persists frozen `<exp_dir>/optimization/round3_plan_<TASK>.json`.
    """
    plan_path = exp_dir / "optimization" / f"round3_plan_{task_upper}.json"
    if plan_path.is_file():
        return json.loads(plan_path.read_text(encoding="utf-8"))

    opt_trials = load_completed_task_trials(exp_dir, task_upper, rounds_filter={1, 2})
    expected_r1 = {t["trial_id"] for t in r1_plan["trials"]}
    expected_r2 = {t["trial_id"] for t in r2_plan["trials"]}
    done_ids = {t["trial_id"] for t in opt_trials}
    missing = sorted((expected_r1 | expected_r2) - done_ids)
    if missing:
        raise RuntimeError(
            f"Cannot build Round 3 plan for {task_upper}: {len(missing)} optimization trial(s) incomplete "
            f"(first missing: {missing[0]})."
        )

    optimized_cids = {str(t["cluster_id"]) for t in opt_trials}
    r2_nearest_map: dict[str, str] = selection_info["r2_nearest_map"]
    r2_dist_map: dict[str, float] = selection_info["r2_distance_map"]
    all_cids: list[str] = list(selection_info["round3_cluster_ids"])

    assignments: list[dict[str, Any]] = []
    for cid in all_cids:
        if cid in optimized_cids:
            win_trial = select_best_trial_for_cluster(opt_trials, cid)
            src_type = f"best_own_round{win_trial['round']}"
            src_cid = cid
            dist_rep = 0.0
        else:
            near_r2 = r2_nearest_map[cid]
            win_trial = select_best_trial_for_cluster(opt_trials, near_r2)
            src_type = f"nearest_round2_rep_transfer_from_r{win_trial['round']}"
            src_cid = near_r2
            dist_rep = float(r2_dist_map.get(cid, 0.0))

        win_oof = (win_trial.get("oof_validation") or {}).get("Overall Score")
        assignments.append(
            {
                "trial_id": f"r3__{cid}",
                "round": 3,
                "task": task_upper,
                "cluster_id": cid,
                "config_id": win_trial["config_id"],
                "config_source": src_type,
                "source_cluster_id": src_cid,
                "source_trial_id": win_trial["trial_id"],
                "source_val_oof_overall": win_oof,
                "distance_to_source_rep": round(dist_rep, 6),
                "sampled_config": dict(win_trial["sampled_config"]),
                "active_splits": list(full_active_splits),
                "runs_rel_dir": f"round_3/{task_upper}/{cid}",
                "summary_rel_path": f"validation_metrics/{cid}_cluster_summary.json",
            }
        )

    payload = {
        "round": 3,
        "task": task_upper,
        "active_splits": list(full_active_splits),
        "n_clusters": len(assignments),
        "n_previously_optimized_clusters": sum(1 for c in all_cids if c in optimized_cids),
        "n_transferred_clusters": sum(1 for c in all_cids if c not in optimized_cids),
        "assignments": assignments,
    }
    atomic_write_json(plan_path, payload)
    return payload


def sort_round3_assignments_by_ia_freq(
    assignments: list[dict[str, Any]],
    go_targets_base: Path,
    *,
    is_deeploc: bool = False,
) -> list[dict[str, Any]]:
    """
    Order Round 3 cluster assignments descending by `ia_mean * freq_mean`
    (reading `cluster_stats` from `<go_targets_base>/<cluster_id>/meta.json`),
    so the highest-impact GO clusters are trained first on each Slurm job resume.
    """
    if is_deeploc or len(assignments) <= 1:
        return list(assignments)

    def _priority_key(assign: dict[str, Any]) -> tuple[float, str]:
        cid = str(assign["cluster_id"])
        meta_p = Path(go_targets_base) / cid / "meta.json"
        score = 0.0
        if meta_p.is_file():
            try:
                stats = json.loads(meta_p.read_text(encoding="utf-8")).get("cluster_stats") or {}
                ia_m = stats.get("ia_mean")
                fr_m = stats.get("freq_mean")
                if ia_m is not None and fr_m is not None:
                    score = float(ia_m) * float(fr_m)
            except Exception:
                score = 0.0
        return (-score, cid)

    return sorted(assignments, key=_priority_key)


def rebuild_optimization_trials_tables(
    exp_dir: Path,
    planned_tasks: list[str],
) -> tuple[Path, Path, Path, int]:
    """
    Rebuild `<exp_dir>/optimization_trials.{tsv,csv,parquet}` atomically from all
    disjoint per-trial summary JSONs across Rounds 1, 2, and 3 on disk.

    Includes all required columns from `project_guidelines.md` (line 270):
      - task (`mf`, `bp`, `cc`, `deeploc`)
      - param_combination (JSON string) + individual hyperparameter columns
      - cluster_id (`nome do cluster`)
      - ia_mean (`IA média do cluster`)
      - n_terms (`número de termos no cluster`)
      - mean_valid_proteins_per_split (`média de proteínas válidas por split`)
      - total_valid_proteins_all_splits (`total de proteínas válidas - soma de todos os splits`)
      - validation result metrics (`val_oof_*`) and Round 3 raw test metrics (`test_raw_*`).
    """
    rows: list[dict[str, Any]] = []

    for t_upper in planned_tasks:
        # 1. Rounds 1 & 2 (plus Round 3 trial mirrors stored in optimization/trials/<TASK>/)
        for rec in load_completed_task_trials(exp_dir, t_upper):
            rows.append(_trial_summary_to_table_row(rec))

    rows.sort(
        key=lambda r: (
            int(r["round"]),
            str(r["task"]),
            str(r["cluster_id"]),
            str(r["trial_id"]),
        )
    )

    tsv_path = exp_dir / "optimization_trials.tsv"
    csv_path = exp_dir / "optimization_trials.csv"
    pq_path = exp_dir / "optimization_trials.parquet"

    if not rows:
        return tsv_path, csv_path, pq_path, 0

    df = pl.DataFrame(rows, infer_schema_length=None, strict=False)
    tmp_tsv = unique_tmp_path(tsv_path, suffix_ext=".tsv")
    df.write_csv(tmp_tsv, separator="\t")
    os.replace(tmp_tsv, tsv_path)

    tmp_csv = unique_tmp_path(csv_path, suffix_ext=".csv")
    df.write_csv(tmp_csv)
    os.replace(tmp_csv, csv_path)

    tmp_pq = unique_tmp_path(pq_path, suffix_ext=".parquet")
    df.write_parquet(tmp_pq)
    os.replace(tmp_pq, pq_path)

    return tsv_path, csv_path, pq_path, df.height


def _trial_summary_to_table_row(rec: dict[str, Any]) -> dict[str, Any]:
    scfg = normalize_sampled_config(rec.get("sampled_config") or {})
    param_json = json.dumps(scfg, sort_keys=True, ensure_ascii=False)
    oof = rec.get("oof_validation") or {}
    test_raw = rec.get("test_ensemble_raw") or {}
    folds = rec.get("cv_folds") or []

    valid_tr_counts = [int(f.get("n_valid_non_nan_train", 0)) for f in folds]
    valid_val_counts = [int(f.get("n_valid_non_nan_val", 0)) for f in folds]
    fit_times = [float(f.get("fit_time_sec", 0.0) or 0.0) for f in folds]
    trees_list = [int(f.get("best_trees", 0) or 0) for f in folds]

    n_terms = int(rec.get("n_terms", 0))
    mean_valid_tr = round(float(np.mean(valid_tr_counts)), 2) if valid_tr_counts else 0.0
    total_valid_tr = int(sum(valid_tr_counts))
    mean_valid_val = round(float(np.mean(valid_val_counts)), 2) if valid_val_counts else 0.0
    total_valid_val = int(sum(valid_val_counts))
    dur_weight = round(
        sum(compute_model_duration_weight(v, n_terms) for v in valid_tr_counts), 2
    )

    c_meta = rec.get("cluster_metadata") or {}
    ia_val = c_meta.get("ia_mean")
    freq_val = c_meta.get("freq_mean")
    active_splits = rec.get("active_splits") or []

    return {
        "round": int(rec.get("round", 1)),
        "trial_id": str(rec.get("trial_id", "")),
        "task": str(rec.get("task", "")).lower(),
        "cluster_id": str(rec.get("cluster_id", "")),
        "ia_mean": round(float(ia_val), 6) if ia_val is not None else None,
        "freq_mean": round(float(freq_val), 2) if freq_val is not None else None,
        "n_terms": n_terms,
        "config_id": str(rec.get("config_id", "")),
        "config_source": str(rec.get("config_source", "")),
        "source_cluster_id": rec.get("source_cluster_id"),
        "param_combination": param_json,
        "active_splits": ",".join(str(s) for s in active_splits),
        "n_splits_trained": len(folds),
        "mean_valid_proteins_per_split": mean_valid_tr,
        "total_valid_proteins_all_splits": total_valid_tr,
        "mean_valid_val_proteins_per_split": mean_valid_val,
        "total_valid_val_proteins_all_splits": total_valid_val,
        "duration_weight": dur_weight,
        "total_fit_time_sec": round(sum(fit_times), 3),
        "mean_best_trees": round(float(np.mean(trees_list)), 1) if trees_list else 0.0,
        "val_oof_overall_score": oof.get("Overall Score"),
        "val_oof_owa_score": oof.get("OWA Score"),
        "val_oof_cwa_score": oof.get("CWA Score"),
        "val_oof_owa_mcc": oof.get("OWA MCC"),
        "val_oof_owa_auprc": oof.get("OWA AUPRC"),
        "val_oof_owa_fmax": oof.get("OWA Fmax"),
        "val_oof_cwa_mcc": oof.get("CWA MCC"),
        "val_oof_cwa_auprc": oof.get("CWA AUPRC"),
        "val_oof_cwa_fmax": oof.get("CWA Fmax"),
        "val_oof_evaluated_columns": oof.get("n_evaluated_columns"),
        "test_raw_overall_score": test_raw.get("Overall Score"),
        "test_raw_owa_score": test_raw.get("OWA Score"),
        "test_raw_cwa_score": test_raw.get("CWA Score"),
        "test_raw_owa_mcc": test_raw.get("OWA MCC"),
        "test_raw_owa_auprc": test_raw.get("OWA AUPRC"),
        "test_raw_owa_fmax": test_raw.get("OWA Fmax"),
        "test_raw_cwa_mcc": test_raw.get("CWA MCC"),
        "test_raw_cwa_auprc": test_raw.get("CWA AUPRC"),
        "test_raw_cwa_fmax": test_raw.get("CWA Fmax"),
        "test_raw_evaluated_columns": test_raw.get("n_evaluated_columns"),
        "max_depth": scfg.get("max_depth"),
        "min_data_in_leaf": scfg.get("min_data_in_leaf"),
        "min_gain_to_split": scfg.get("min_gain_to_split"),
        "max_bin": scfg.get("max_bin"),
        "lr": scfg.get("lr"),
        "lr_base": scfg.get("lr_base"),
        "lr_exponent": scfg.get("lr_exponent"),
        "lambda_l2": scfg.get("lambda_l2"),
        "gd_steps": scfg.get("gd_steps"),
        "colsample": scfg.get("colsample"),
        "subsample": scfg.get("subsample"),
        "ntrees": scfg.get("ntrees"),
        "es": scfg.get("es"),
        "random_falses_min_perc": scfg.get("Random Falses Min Perc"),
    }


def evaluate_full_ontology_raw_test_metrics(
    exp_dir: Path,
    task_upper: str,
    cluster_ids: list[str],
    go_targets_base: Path,
    dl_targets_dir: Path,
    test_ids: list[str],
    min_eval_positives: int = 5,
) -> dict[str, Any] | None:
    """
    Concatenate raw test ensemble predictions across ALL clusters of `task_upper`
    and evaluate unified ontology-wide raw test metrics (`normalize_go=False`).
    """
    preds_dir = exp_dir / "predictions"
    is_dl = task_upper == "DEEPLOC"

    pred_blocks: list[np.ndarray] = []
    cwa_blocks: list[np.ndarray] = []
    owa_blocks: list[np.ndarray] = []
    weight_blocks: list[np.ndarray] = []
    all_labels: list[str] = []

    for cid in cluster_ids:
        pred_pq = preds_dir / f"{cid}_test_preds.parquet"
        if not pred_pq.is_file():
            return None
        df_p = pl.read_parquet(pred_pq, columns=["id", "ensemble_mean"])
        if df_p["id"].to_list() != test_ids:
            return None
        ens_col = df_p["ensemble_mean"]
        y_p = (
            ens_col.to_numpy().astype(np.float32, copy=False)
            if isinstance(df_p.schema["ensemble_mean"], pl.Array)
            else np.stack(ens_col.to_list()).astype(np.float32, copy=False)
        )

        t_dir = dl_targets_dir if is_dl else (go_targets_base / cid)
        meta = json.loads((t_dir / "meta.json").read_text(encoding="utf-8"))
        terms_c = [str(x) for x in meta["terms"]]
        weights_c = np.array(meta["weights"], dtype=np.float64)

        if is_dl:
            _, y_cwa, y_owa, _ = load_semi_ready_deeploc_targets(
                t_dir / "test_targets.parquet", expected_ids=test_ids
            )
        else:
            _, y_cwa, y_owa, _ = load_semi_ready_go_targets(
                t_dir / "test_targets.parquet", expected_ids=test_ids
            )

        pred_blocks.append(y_p)
        cwa_blocks.append(y_cwa)
        owa_blocks.append(y_owa)
        weight_blocks.append(weights_c)
        all_labels.extend(terms_c)

    if not pred_blocks:
        return None

    full_pred = np.concatenate(pred_blocks, axis=1)
    full_cwa = np.concatenate(cwa_blocks, axis=1)
    full_owa = np.concatenate(owa_blocks, axis=1)
    full_weights = np.concatenate(weight_blocks, axis=0)

    return evaluate_predictions_filtered(
        y_pred=full_pred,
        labels=all_labels,
        y_eval_cafa=full_cwa,
        y_eval_owa=full_owa,
        weights=full_weights,
        is_deeploc=is_dl,
        min_positives=min_eval_positives,
        normalize_go=False,
    )


def _decollide_y_positions(y_targets: list[float], min_gap: float) -> list[float]:
    """Nudge sorted vertical label positions apart so right-edge labels never overlap."""
    if not y_targets:
        return []
    indexed = sorted(enumerate(y_targets), key=lambda x: x[1])
    adjusted = [val for _, val in indexed]
    # Forward pass (push up)
    for i in range(1, len(adjusted)):
        if adjusted[i] - adjusted[i - 1] < min_gap:
            adjusted[i] = adjusted[i - 1] + min_gap
    # Backward re-centering pass
    shift = float(np.mean(adjusted) - np.mean([v for _, v in indexed]))
    adjusted = [v - 0.5 * shift for v in adjusted]
    for i in range(1, len(adjusted)):
        if adjusted[i] - adjusted[i - 1] < min_gap:
            adjusted[i] = adjusted[i - 1] + min_gap
    out = [0.0] * len(y_targets)
    for (orig_idx, _), new_y in zip(indexed, adjusted):
        out[orig_idx] = new_y
    return out


def _extract_metrics_pct_dict(m_dict: dict[str, Any] | None, mode: str) -> dict[str, Any] | None:
    if not isinstance(m_dict, dict):
        return None
    ov = m_dict.get("Overall Score")
    if ov is None or (isinstance(ov, float) and math.isnan(ov)):
        return None
    cw = m_dict.get("CWA Score")
    ow = m_dict.get("OWA Score")
    return {
        "overall_pct": 100.0 * float(ov),
        "cwa_pct": (100.0 * float(cw)) if (cw is not None and not (isinstance(cw, float) and math.isnan(cw))) else None,
        "owa_pct": (100.0 * float(ow)) if (ow is not None and not (isinstance(ow, float) and math.isnan(ow))) else None,
        "mode": mode,
    }


def compute_or_load_r3_test_normalized_cluster_metrics(
    exp_dir: Path,
    exp_cfg: dict[str, Any],
    planned_tasks: list[str],
    r3_planned_by_task: dict[str, list[str]],
    fallback_by_cid: dict[str, dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """
    Compute (or load from `<exp_dir>/figures/.r3_test_maxup_cache.json`) per-cluster
    Round 3 test metrics using cross-cluster `max_up` hierarchical propagation across all
    currently completed Round 3 clusters of each GO ontology (`MF`, `BP`, `CC`).

    - Recomputes an ontology ONLY when its set of completed Round 3 clusters changes
      (hit rate >99% during split-by-split `OverallProgressTracker.save()` updates).
    - Uses `DEEPLOC` raw test metrics directly (flat categories, no GO DAG).
    - Gracefully falls back to `fallback_by_cid` (e.g. `test_ensemble` or `oof_validation`)
      when parquets/OBO are absent (such as synthetic unit tests).
    """
    from concurrent.futures import ThreadPoolExecutor
    import polars as pl
    from proteo_prism.hierarchical_regularization import (
        apply_hierarchical_method,
        build_ontology_dag_index,
    )
    from proteo_prism.optimization_utils import evaluate_predictions_filtered
    from proteo_prism.prepared_datasets import load_semi_ready_go_targets

    exp_dir = Path(exp_dir)
    fallback = dict(fallback_by_cid or {})
    result_by_cid: dict[str, dict[str, Any]] = dict(fallback)

    cand_roots: list[Path] = [Path(__file__).resolve().parents[2]]
    if len(exp_dir.parents) >= 3:
        cand_roots.insert(0, exp_dir.parents[2])
    obo_path: Path | None = None
    prep_root: Path | None = None
    for r_cand in cand_roots:
        if obo_path is None and (r_cand / "data" / "go-basic.obo").is_file():
            obo_path = r_cand / "data" / "go-basic.obo"
        if prep_root is None and (r_cand / "outputs" / "prepared_targets").is_dir():
            prep_root = r_cand / "outputs" / "prepared_targets"

    split_name = str(exp_cfg.get("split_name") or "")
    clustering_name = str(exp_cfg.get("clustering_name") or "")
    min_eval_pos = int(exp_cfg.get("min_eval_positives", 5) or 5)
    if obo_path is None or prep_root is None or not split_name or not clustering_name:
        return result_by_cid

    go_targets_base = prep_root / split_name / clustering_name
    if not go_targets_base.is_dir():
        return result_by_cid

    preds_dir = exp_dir / "predictions"
    val_dir = exp_dir / "validation_metrics"
    figs_dir = exp_dir / "figures"
    figs_dir.mkdir(parents=True, exist_ok=True)
    cache_path = figs_dir / ".r3_test_maxup_cache.json"

    cached_by_task: dict[str, Any] = {}
    if cache_path.is_file():
        try:
            raw_cache = json.loads(cache_path.read_text(encoding="utf-8"))
            if raw_cache.get("method") == "max_up":
                cached_by_task = dict(raw_cache.get("by_task") or {})
        except Exception:
            cached_by_task = {}

    cache_dirty = False
    for t_u in planned_tasks:
        if t_u not in ("MF", "BP", "CC"):
            continue
        ready_cids = sorted(
            cid
            for cid in r3_planned_by_task.get(t_u, [])
            if (val_dir / f"{cid}_cluster_summary.json").is_file()
            and (preds_dir / f"{cid}_test_preds.parquet").is_file()
            and (go_targets_base / cid / "meta.json").is_file()
            and (go_targets_base / cid / "test_targets.parquet").is_file()
        )
        if not ready_cids:
            continue

        t_cached = cached_by_task.get(t_u) or {}
        if t_cached.get("completed_cids") == ready_cids and isinstance(t_cached.get("metrics_by_cid"), dict):
            for cid, m_entry in t_cached["metrics_by_cid"].items():
                if isinstance(m_entry, dict) and m_entry.get("overall_pct") is not None:
                    result_by_cid[cid] = m_entry
            continue

        try:
            test_ids_ref: list[str] | None = None
            pred_blocks: list[np.ndarray] = []
            all_terms: list[str] = []
            cluster_slices: list[tuple[str, int, int, list[str], np.ndarray]] = []
            col_cursor = 0

            for cid in ready_cids:
                t_dir = go_targets_base / cid
                meta = json.loads((t_dir / "meta.json").read_text(encoding="utf-8"))
                terms_c = [str(x) for x in meta["terms"]]
                weights_c = np.array(meta["weights"], dtype=np.float64)
                df_te = pl.read_parquet(preds_dir / f"{cid}_test_preds.parquet", columns=["id", "ensemble_mean"])
                te_ids = df_te["id"].to_list()
                if test_ids_ref is None:
                    test_ids_ref = te_ids
                elif te_ids != test_ids_ref:
                    raise ValueError(f"Test ID order mismatch in {cid}_test_preds.parquet")
                s_col = df_te["ensemble_mean"]
                if isinstance(s_col.dtype, pl.Array):
                    y_c = np.ascontiguousarray(s_col.to_numpy(), dtype=np.float32)
                else:
                    y_c = np.ascontiguousarray(np.stack(s_col.to_list()), dtype=np.float32)
                pred_blocks.append(y_c)
                all_terms.extend(terms_c)
                cluster_slices.append((cid, col_cursor, col_cursor + len(terms_c), terms_c, weights_c))
                col_cursor += len(terms_c)

            assert test_ids_ref is not None
            y_concat = np.ascontiguousarray(np.concatenate(pred_blocks, axis=1), dtype=np.float32)
            dag = build_ontology_dag_index(obo_path, t_u, all_terms)
            y_maxup = apply_hierarchical_method(y_concat, "max_up", dag)

            def _eval_one_cluster(item: tuple[str, int, int, list[str], np.ndarray]) -> tuple[str, dict[str, Any] | None]:
                cid_i, c0, c1, terms_i, weights_i = item
                _, y_cwa_i, y_owa_i, _ = load_semi_ready_go_targets(
                    go_targets_base / cid_i / "test_targets.parquet",
                    expected_ids=test_ids_ref,
                )
                m_res = evaluate_predictions_filtered(
                    y_pred=y_maxup[:, c0:c1],
                    labels=terms_i,
                    y_eval_cafa=y_cwa_i,
                    y_eval_owa=y_owa_i,
                    weights=weights_i,
                    is_deeploc=False,
                    min_positives=min_eval_pos,
                    normalize_go=False,
                )
                return cid_i, _extract_metrics_pct_dict(m_res, mode="max_up")

            fresh_map: dict[str, dict[str, Any]] = {}
            n_thr = min(6, len(cluster_slices))
            if n_thr > 1:
                with ThreadPoolExecutor(max_workers=n_thr) as pool:
                    for cid_i, parsed_m in pool.map(_eval_one_cluster, cluster_slices):
                        if parsed_m is not None:
                            fresh_map[cid_i] = parsed_m
                            result_by_cid[cid_i] = parsed_m
            else:
                for sl in cluster_slices:
                    cid_i, parsed_m = _eval_one_cluster(sl)
                    if parsed_m is not None:
                        fresh_map[cid_i] = parsed_m
                        result_by_cid[cid_i] = parsed_m

            cached_by_task[t_u] = {
                "completed_cids": ready_cids,
                "metrics_by_cid": fresh_map,
            }
            cache_dirty = True
        except Exception:
            continue

    if cache_dirty:
        try:
            atomic_write_json(
                cache_path,
                {
                    "method": "max_up",
                    "updated_at": datetime.now().isoformat(timespec="seconds"),
                    "by_task": cached_by_task,
                },
            )
        except Exception:
            pass

    return result_by_cid


def compute_or_load_r3_test_normalized_class_scores(
    exp_dir: Path,
    exp_cfg: dict[str, Any],
    planned_tasks: list[str],
    r3_planned_by_task: dict[str, list[str]],
    cluster_coords: dict[str, dict[str, Any]],
    r3_test_metrics_by_cid: dict[str, dict[str, Any]],
) -> dict[str, list[float]]:
    """
    Compute and persist the first-class experiment artifact `<exp_dir>/class_test_scores.tsv`
    (with metadata `<exp_dir>/class_test_scores_meta.json`) containing per-class Test scores
    (`class_code`, `task`, `cluster_id`, `class_overall_score`, `class_owa_score`,
    `class_cwa_score`) for every completed Round 3 cluster across `MF`, `BP`, `CC` (after
    ontology-wide `max_up` propagation) and `DEEPLOC` (15 individual classes with `in_deeploc`
    row filtering), strictly following the canonical `AGENTS.md` cluster-placeholder rule.

    Reuses already-computed tasks from `<exp_dir>/class_test_scores.tsv` whenever the task's
    completed Round 3 cluster list has not changed. Returns `{cluster_id: [overall_pct, ...]}`.
    """
    from concurrent.futures import ThreadPoolExecutor
    import polars as pl
    from proteo_prism.hierarchical_regularization import (
        apply_hierarchical_method,
        build_ontology_dag_index,
    )
    from proteo_prism.optimization_utils import evaluate_predictions_filtered
    from proteo_prism.per_term_evaluation import compute_cluster_class_test_scores
    from proteo_prism.prepared_datasets import load_semi_ready_go_targets

    exp_dir = Path(exp_dir)
    result_by_cid: dict[str, list[float]] = {}

    cand_roots: list[Path] = [Path(__file__).resolve().parents[2]]
    if len(exp_dir.parents) >= 3:
        cand_roots.insert(0, exp_dir.parents[2])
    obo_path: Path | None = None
    prep_root: Path | None = None
    for r_cand in cand_roots:
        if obo_path is None and (r_cand / "data" / "go-basic.obo").is_file():
            obo_path = r_cand / "data" / "go-basic.obo"
        if prep_root is None and (r_cand / "outputs" / "prepared_targets").is_dir():
            prep_root = r_cand / "outputs" / "prepared_targets"

    split_name = str(exp_cfg.get("split_name") or "")
    clustering_name = str(exp_cfg.get("clustering_name") or "")
    min_eval_pos = int(exp_cfg.get("min_eval_positives", 5) or 5)

    def _fill_fallback_for_missing() -> dict[str, list[float]]:
        for t_u in planned_tasks:
            for cid in r3_planned_by_task.get(t_u, []):
                if cid in result_by_cid:
                    continue
                m_info = r3_test_metrics_by_cid.get(cid)
                if m_info is not None and m_info.get("overall_pct") is not None:
                    n_c = int((cluster_coords.get(cid) or {}).get("n_terms") or (15 if t_u == "DEEPLOC" else 1))
                    result_by_cid[cid] = [round(float(m_info["overall_pct"]), 4)] * max(1, n_c)
        return result_by_cid

    if obo_path is None or prep_root is None or not split_name or not clustering_name:
        return _fill_fallback_for_missing()

    go_targets_base = prep_root / split_name / clustering_name
    dl_targets_dir = prep_root / split_name / "deeploc"
    preds_dir = exp_dir / "predictions"
    val_dir = exp_dir / "validation_metrics"
    scores_tsv_path = exp_dir / "class_test_scores.tsv"
    scores_meta_path = exp_dir / "class_test_scores_meta.json"

    existing_rows_by_task: dict[str, list[dict[str, Any]]] = {}
    existing_completed_by_task: dict[str, list[str]] = {}
    if scores_tsv_path.is_file() and scores_meta_path.is_file():
        try:
            meta_raw = json.loads(scores_meta_path.read_text(encoding="utf-8"))
            if meta_raw.get("method") == "max_up" and isinstance(meta_raw.get("completed_cids_by_task"), dict):
                existing_completed_by_task = {
                    str(k).upper(): [str(c) for c in v]
                    for k, v in meta_raw["completed_cids_by_task"].items()
                }
                df_ex = pl.read_csv(scores_tsv_path, separator="\t")
                for row in df_ex.iter_rows(named=True):
                    t_k = str(row["task"]).upper()
                    existing_rows_by_task.setdefault(t_k, []).append(row)
        except Exception:
            existing_rows_by_task = {}
            existing_completed_by_task = {}

    def _extract_mat(df_in: pl.DataFrame, col_name: str) -> np.ndarray:
        s_col = df_in[col_name]
        if isinstance(s_col.dtype, pl.Array):
            return np.ascontiguousarray(s_col.to_numpy(), dtype=np.float32)
        return np.ascontiguousarray(np.stack(s_col.to_list()), dtype=np.float32)

    def _load_summary_oof(cid_i: str) -> dict[str, Any]:
        csum_p = val_dir / f"{cid_i}_cluster_summary.json"
        if not csum_p.is_file():
            return {}
        try:
            ts = json.loads(csum_p.read_text(encoding="utf-8")).get("task_stats") or {}
            return dict(ts.get("validation_oof") or ts.get("oof_validation_combined") or {})
        except Exception:
            return {}

    table_dirty = False
    for t_u in planned_tasks:
        if t_u == "DEEPLOC":
            cid = "deeploc_all"
            if not (
                (val_dir / f"{cid}_cluster_summary.json").is_file()
                and (preds_dir / f"{cid}_test_preds.parquet").is_file()
                and (dl_targets_dir / "test_targets.parquet").is_file()
            ):
                continue
            if existing_completed_by_task.get(t_u) == [cid] and existing_rows_by_task.get(t_u):
                result_by_cid[cid] = [
                    round(100.0 * float(r["class_overall_score"]), 4)
                    for r in existing_rows_by_task[t_u]
                    if str(r["cluster_id"]) == cid
                ]
                continue
            try:
                dl_meta_p = dl_targets_dir / "meta.json"
                dl_terms = (
                    [str(x) for x in json.loads(dl_meta_p.read_text(encoding="utf-8"))["terms"]]
                    if dl_meta_p.is_file()
                    else [f"deeploc_{i}" for i in range(15)]
                )
                df_te = pl.read_parquet(preds_dir / f"{cid}_test_preds.parquet", columns=["id", "ensemble_mean"])
                te_ids = df_te["id"].to_list()
                y_te = _extract_mat(df_te, "ensemble_mean")
                _, y_cwa, y_owa, _ = load_semi_ready_go_targets(dl_targets_dir / "test_targets.parquet", expected_ids=te_ids)
                in_dl = ~np.isnan(y_owa).all(axis=1)
                dl_w = np.ones(len(dl_terms), dtype=np.float64)
                cl_te = evaluate_predictions_filtered(
                    y_pred=y_te[in_dl],
                    labels=dl_terms,
                    y_eval_cafa=y_cwa[in_dl],
                    y_eval_owa=y_owa[in_dl],
                    weights=dl_w,
                    is_deeploc=True,
                    min_positives=min_eval_pos,
                    normalize_go=False,
                )
                dl_rows = compute_cluster_class_test_scores(
                    y_test_pred=y_te,
                    labels=dl_terms,
                    y_test_cwa=y_cwa,
                    y_test_owa=y_owa,
                    cluster_test_metrics=cl_te,
                    task_name="DEEPLOC",
                    cluster_id=cid,
                    is_deeploc=True,
                    min_positives=min_eval_pos,
                    val_preds_parquet=preds_dir / f"{cid}_val_preds.parquet",
                    target_dir=dl_targets_dir,
                    cluster_oof_metrics=_load_summary_oof(cid),
                    weights=dl_w,
                )
                existing_rows_by_task[t_u] = dl_rows
                existing_completed_by_task[t_u] = [cid]
                result_by_cid[cid] = [round(100.0 * float(r["class_overall_score"]), 4) for r in dl_rows]
                table_dirty = True
            except Exception:
                continue
            continue

        if t_u not in ("MF", "BP", "CC") or not go_targets_base.is_dir():
            continue

        ready_cids = sorted(
            cid
            for cid in r3_planned_by_task.get(t_u, [])
            if (val_dir / f"{cid}_cluster_summary.json").is_file()
            and (preds_dir / f"{cid}_test_preds.parquet").is_file()
            and (go_targets_base / cid / "meta.json").is_file()
            and (go_targets_base / cid / "test_targets.parquet").is_file()
        )
        if not ready_cids:
            continue

        if existing_completed_by_task.get(t_u) == ready_cids and existing_rows_by_task.get(t_u):
            by_c: dict[str, list[float]] = {}
            for r in existing_rows_by_task[t_u]:
                by_c.setdefault(str(r["cluster_id"]), []).append(
                    round(100.0 * float(r["class_overall_score"]), 4)
                )
            result_by_cid.update(by_c)
            continue

        try:
            test_ids_ref: list[str] | None = None
            pred_blocks: list[np.ndarray] = []
            all_terms: list[str] = []
            cluster_slices: list[tuple[str, int, int, list[str], np.ndarray]] = []
            col_cursor = 0

            for cid in ready_cids:
                t_dir = go_targets_base / cid
                meta = json.loads((t_dir / "meta.json").read_text(encoding="utf-8"))
                terms_c = [str(x) for x in meta["terms"]]
                weights_c = np.array(meta["weights"], dtype=np.float64)
                df_te = pl.read_parquet(preds_dir / f"{cid}_test_preds.parquet", columns=["id", "ensemble_mean"])
                te_ids = df_te["id"].to_list()
                if test_ids_ref is None:
                    test_ids_ref = te_ids
                elif te_ids != test_ids_ref:
                    raise ValueError(f"Test ID order mismatch in {cid}_test_preds.parquet")
                pred_blocks.append(_extract_mat(df_te, "ensemble_mean"))
                all_terms.extend(terms_c)
                cluster_slices.append((cid, col_cursor, col_cursor + len(terms_c), terms_c, weights_c))
                col_cursor += len(terms_c)

            assert test_ids_ref is not None
            y_concat = np.ascontiguousarray(np.concatenate(pred_blocks, axis=1), dtype=np.float32)
            dag = build_ontology_dag_index(obo_path, t_u, all_terms)
            y_maxup = apply_hierarchical_method(y_concat, "max_up", dag)

            def _eval_cluster_classes(
                item: tuple[str, int, int, list[str], np.ndarray],
            ) -> tuple[str, list[dict[str, Any]]]:
                cid_i, c0, c1, terms_i, weights_i = item
                y_pred_i = y_maxup[:, c0:c1]
                _, y_cwa_i, y_owa_i, _ = load_semi_ready_go_targets(
                    go_targets_base / cid_i / "test_targets.parquet",
                    expected_ids=test_ids_ref,
                )
                cl_te = evaluate_predictions_filtered(
                    y_pred=y_pred_i,
                    labels=terms_i,
                    y_eval_cafa=y_cwa_i,
                    y_eval_owa=y_owa_i,
                    weights=weights_i,
                    is_deeploc=False,
                    min_positives=min_eval_pos,
                    normalize_go=False,
                )
                c_rows = compute_cluster_class_test_scores(
                    y_test_pred=y_pred_i,
                    labels=terms_i,
                    y_test_cwa=y_cwa_i,
                    y_test_owa=y_owa_i,
                    cluster_test_metrics=cl_te,
                    task_name=t_u,
                    cluster_id=cid_i,
                    is_deeploc=False,
                    min_positives=min_eval_pos,
                    val_preds_parquet=preds_dir / f"{cid_i}_val_preds.parquet",
                    target_dir=go_targets_base / cid_i,
                    cluster_oof_metrics=_load_summary_oof(cid_i),
                    weights=weights_i,
                )
                return cid_i, c_rows

            task_rows: list[dict[str, Any]] = []
            n_thr = min(6, len(cluster_slices))
            if n_thr > 1:
                with ThreadPoolExecutor(max_workers=n_thr) as pool:
                    for cid_i, c_rows in pool.map(_eval_cluster_classes, cluster_slices):
                        task_rows.extend(c_rows)
                        result_by_cid[cid_i] = [round(100.0 * float(r["class_overall_score"]), 4) for r in c_rows]
            else:
                for sl in cluster_slices:
                    cid_i, c_rows = _eval_cluster_classes(sl)
                    task_rows.extend(c_rows)
                    result_by_cid[cid_i] = [round(100.0 * float(r["class_overall_score"]), 4) for r in c_rows]

            existing_rows_by_task[t_u] = task_rows
            existing_completed_by_task[t_u] = ready_cids
            table_dirty = True
        except Exception:
            continue

    if table_dirty:
        try:
            all_rows = [
                r
                for t_k in ("MF", "BP", "CC", "DEEPLOC")
                for r in existing_rows_by_task.get(t_k, [])
            ]
            if all_rows:
                df_out = pl.DataFrame(all_rows).select(
                    [
                        "class_code",
                        "task",
                        "cluster_id",
                        "class_overall_score",
                        "class_owa_score",
                        "class_cwa_score",
                    ]
                )
                tmp_tsv = exp_dir / f".class_test_scores.{os.getpid()}.tmp.tsv"
                df_out.write_csv(tmp_tsv, separator="\t", null_value="NA")
                os.replace(tmp_tsv, scores_tsv_path)
            atomic_write_json(
                scores_meta_path,
                {
                    "method": "max_up",
                    "updated_at": datetime.now().isoformat(timespec="seconds"),
                    "n_classes": len(all_rows),
                    "completed_cids_by_task": existing_completed_by_task,
                },
            )
            # Clean up legacy hidden figures cache if present
            legacy_cache = exp_dir / "figures" / ".r3_test_maxup_class_scores_cache.json"
            if legacy_cache.is_file():
                legacy_cache.unlink(missing_ok=True)
        except Exception:
            pass

    return _fill_fallback_for_missing()


def _collect_phase2_r3_cluster_records(
    exp_dir: Path,
    planned_tasks: list[str] | None = None,
) -> tuple[
    dict[str, Any],
    list[str],
    dict[str, set[str]],
    dict[str, list[str]],
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, list[dict[str, Any]]],
    dict[str, list[dict[str, Any]]],
    dict[str, list[dict[str, Any]]],
    dict[str, list[dict[str, Any]]],
]:
    """
    Shared loader for `plot_phase2_optimization_timeline` and `plot_final_qualities`:
    gathers Round 1/2/3 trial records, planned Round 3 clusters, `(freq_mean, ia_mean, n_terms)`
    cluster coordinates, and cached `max_up` test-normalized per-cluster metrics.
    """
    from proteo_prism.reporting import _resolve_deeploc_freq_and_ia

    exp_dir = Path(exp_dir)
    exp_cfg_p = exp_dir / "experiment_config.json"
    exp_cfg: dict[str, Any] = {}
    if exp_cfg_p.is_file():
        try:
            exp_cfg = json.loads(exp_cfg_p.read_text(encoding="utf-8"))
        except Exception:
            exp_cfg = {}

    if planned_tasks is None:
        planned_tasks = [str(t).upper() for t in exp_cfg.get("planned_tasks", ["MF", "BP", "CC", "DEEPLOC"])]

    round_sels_cfg: dict[str, Any] = exp_cfg.get("round_selections_by_task") or {}
    planned_items_cfg: dict[str, Any] = exp_cfg.get("planned_clusters_by_task") or {}
    r2_selected_by_task: dict[str, set[str]] = {}
    r3_planned_by_task: dict[str, list[str]] = {}

    for t_upper in planned_tasks:
        r2_ids = set(str(c) for c in (round_sels_cfg.get(t_upper) or {}).get("round2_cluster_ids", []))
        if not r2_ids:
            r2_plan_p = exp_dir / "optimization" / f"round2_plan_{t_upper}.json"
            if r2_plan_p.is_file():
                try:
                    r2_ids = set(str(c) for c in json.loads(r2_plan_p.read_text(encoding="utf-8")).get("selected_clusters", []))
                except Exception:
                    pass
        r2_selected_by_task[t_upper] = r2_ids

        r3_ids = [str(c) for c in (round_sels_cfg.get(t_upper) or {}).get("round3_cluster_ids", [])]
        if not r3_ids and planned_items_cfg.get(t_upper):
            r3_ids = [
                str(it["cluster_id"])
                for it in planned_items_cfg[t_upper]
                if int(it.get("round", 0)) == 3 and it.get("cluster_id")
            ]
        if not r3_ids:
            r3_plan_p = exp_dir / "optimization" / f"round3_plan_{t_upper}.json"
            if r3_plan_p.is_file():
                try:
                    r3_ids = [
                        str(a["cluster_id"])
                        for a in json.loads(r3_plan_p.read_text(encoding="utf-8")).get("assignments", [])
                        if a.get("cluster_id")
                    ]
                except Exception:
                    pass
        r3_planned_by_task[t_upper] = list(dict.fromkeys(r3_ids))

    r1_trials_by_task: dict[str, list[dict[str, Any]]] = {}
    r2_trials_by_task: dict[str, list[dict[str, Any]]] = {}
    timeline_trials_by_task: dict[str, list[dict[str, Any]]] = {}
    test_timeline_by_task: dict[str, list[dict[str, Any]]] = {}
    trial_meta_fallback: dict[str, dict[str, Any]] = {}
    fallback_test_by_cid: dict[str, dict[str, Any]] = {}
    r3_dt_by_cid: dict[str, tuple[str, datetime | None]] = {}

    for t_upper in planned_tasks:
        recs = load_completed_task_trials(exp_dir, t_upper, rounds_filter={1, 2, 3})
        r1_list: list[dict[str, Any]] = []
        r2_list: list[dict[str, Any]] = []
        t_all_list: list[dict[str, Any]] = []
        seen_r3_cids: set[str] = set()

        for r in recs:
            cid = str(r.get("cluster_id") or "")
            c_meta = r.get("cluster_metadata") or {}
            if cid and cid not in trial_meta_fallback and (c_meta.get("freq_mean") is not None and c_meta.get("ia_mean") is not None):
                trial_meta_fallback[cid] = {
                    "freq_mean": float(c_meta["freq_mean"]),
                    "ia_mean": float(c_meta["ia_mean"]),
                    "n_terms": int(r.get("n_terms") or 30),
                }
            ts_raw = str(r.get("completed_at") or "")
            try:
                dt = datetime.fromisoformat(ts_raw)
            except Exception:
                dt = None
            rnd = int(r.get("round", 1))

            if rnd == 3 and cid:
                m_fb = (
                    _extract_metrics_pct_dict(r.get("test_ensemble_max_up"), "max_up")
                    or _extract_metrics_pct_dict(r.get("test_ensemble"), "raw")
                    or _extract_metrics_pct_dict(r.get("test_ensemble_raw"), "raw")
                    or _extract_metrics_pct_dict(r.get("oof_validation"), "oof_fallback")
                )
                if m_fb is not None:
                    fallback_test_by_cid[cid] = m_fb
                    r3_dt_by_cid[cid] = (t_upper, dt)

            ov = (r.get("oof_validation") or {}).get("Overall Score")
            if ov is None or (isinstance(ov, float) and math.isnan(ov)):
                continue
            sc_pct = 100.0 * float(ov)
            item = {**r, "_score_pct": sc_pct, "_dt": dt}
            if rnd == 1:
                r1_list.append(item)
            elif rnd == 2:
                r2_list.append(item)
                r2_selected_by_task.setdefault(t_upper, set()).add(cid)
            elif rnd == 3 and cid:
                seen_r3_cids.add(cid)
            t_all_list.append(item)

        for cid in r3_planned_by_task.get(t_upper, []):
            csum_p = exp_dir / "validation_metrics" / f"{cid}_cluster_summary.json"
            if not csum_p.is_file():
                continue
            try:
                csum = json.loads(csum_p.read_text(encoding="utf-8"))
                t_stats = csum.get("task_stats") or {}
                c_meta = t_stats.get("cluster_metadata") or {}
                if cid not in trial_meta_fallback and (c_meta.get("freq_mean") is not None and c_meta.get("ia_mean") is not None):
                    trial_meta_fallback[cid] = {
                        "freq_mean": float(c_meta["freq_mean"]),
                        "ia_mean": float(c_meta["ia_mean"]),
                        "n_terms": int(t_stats.get("n_targets") or 30),
                    }
                try:
                    dt_cs = datetime.fromisoformat(str(csum.get("completed_at") or ""))
                except Exception:
                    dt_cs = None
                val_oof_d = t_stats.get("validation_oof") or t_stats.get("oof_validation_combined") or {}
                val_oof = val_oof_d.get("Overall Score")
                if val_oof is not None and not (isinstance(val_oof, float) and math.isnan(val_oof)):
                    sc_pct = 100.0 * float(val_oof)
                    if cid not in seen_r3_cids:
                        t_all_list.append(
                            {
                                "trial_id": f"r3__{cid}",
                                "round": 3,
                                "task": t_upper,
                                "cluster_id": cid,
                                "_score_pct": sc_pct,
                                "_dt": dt_cs,
                            }
                        )
                        seen_r3_cids.add(cid)

                m_fb = (
                    _extract_metrics_pct_dict(t_stats.get("test_ensemble_max_up"), "max_up")
                    or _extract_metrics_pct_dict(t_stats.get("test_ensemble"), "raw")
                    or _extract_metrics_pct_dict(t_stats.get("test_ensemble_raw"), "raw")
                    or _extract_metrics_pct_dict(val_oof_d, "oof_fallback")
                )
                if m_fb is not None:
                    fallback_test_by_cid[cid] = m_fb
                    if cid not in r3_dt_by_cid or r3_dt_by_cid[cid][1] is None:
                        r3_dt_by_cid[cid] = (t_upper, dt_cs)
            except Exception:
                continue

        if r1_list:
            r1_trials_by_task[t_upper] = r1_list
        if r2_list:
            r2_trials_by_task[t_upper] = r2_list
        if t_all_list:
            timeline_trials_by_task[t_upper] = t_all_list

    cluster_coords: dict[str, dict[str, Any]] = dict(trial_meta_fallback)
    cand_cjson_paths: list[Path] = []
    if exp_cfg.get("clustering_dir"):
        cand_cjson_paths.append(Path(str(exp_cfg["clustering_dir"])) / "clusters.json")
    if exp_cfg.get("clustering_name") and len(exp_dir.parents) >= 2:
        cand_cjson_paths.append(exp_dir.parents[1] / "go_clusterings" / str(exp_cfg["clustering_name"]) / "clusters.json")

    for cjson_p in cand_cjson_paths:
        if cjson_p.is_file():
            try:
                raw_c = json.loads(cjson_p.read_text(encoding="utf-8"))
                for ont_k in ("mf", "bp", "cc"):
                    t_u = ont_k.upper()
                    clist = (raw_c.get("ontologies") or {}).get(ont_k, {}).get("clusters", [])
                    if not r3_planned_by_task.get(t_u) and t_u in planned_tasks:
                        r3_planned_by_task[t_u] = [str(c["cluster_id"]) for c in clist if c.get("cluster_id")]
                    for c in clist:
                        cid = str(c.get("cluster_id") or "")
                        if cid and c.get("freq_mean") is not None and c.get("ia_mean") is not None:
                            cluster_coords[cid] = {
                                "freq_mean": float(c["freq_mean"]),
                                "ia_mean": float(c["ia_mean"]),
                                "n_terms": int(c.get("n_terms") or 30),
                            }
                break
            except Exception:
                continue

    if "DEEPLOC" in planned_tasks:
        dl_freq, dl_ia = _resolve_deeploc_freq_and_ia(
            exp_dir.parents[2] if len(exp_dir.parents) >= 3 else None
        )
        cluster_coords.setdefault(
            "deeploc_all",
            {"freq_mean": float(dl_freq), "ia_mean": float(dl_ia), "n_terms": 15},
        )
        if not r3_planned_by_task.get("DEEPLOC"):
            r3_planned_by_task["DEEPLOC"] = ["deeploc_all"]

    for t_upper in planned_tasks:
        if not r3_planned_by_task.get(t_upper):
            seen_c = [
                str(r.get("cluster_id"))
                for r in timeline_trials_by_task.get(t_upper, [])
                if r.get("cluster_id")
            ]
            r3_planned_by_task[t_upper] = list(dict.fromkeys(seen_c))

    r3_test_metrics_by_cid = compute_or_load_r3_test_normalized_cluster_metrics(
        exp_dir=exp_dir,
        exp_cfg=exp_cfg,
        planned_tasks=planned_tasks,
        r3_planned_by_task=r3_planned_by_task,
        fallback_by_cid=fallback_test_by_cid,
    )

    for cid, (t_u, dt_c) in r3_dt_by_cid.items():
        m_info = r3_test_metrics_by_cid.get(cid)
        if m_info is not None and m_info.get("mode") in ("max_up", "raw"):
            test_timeline_by_task.setdefault(t_u, []).append(
                {
                    "cluster_id": cid,
                    "_score_pct": float(m_info["overall_pct"]),
                    "_dt": dt_c,
                }
            )

    return (
        exp_cfg,
        planned_tasks,
        r2_selected_by_task,
        r3_planned_by_task,
        cluster_coords,
        r3_test_metrics_by_cid,
        r1_trials_by_task,
        r2_trials_by_task,
        timeline_trials_by_task,
        test_timeline_by_task,
    )


def plot_phase2_optimization_timeline(
    exp_dir: Path,
    planned_tasks: list[str] | None = None,
    n_random_configs: int | None = None,
    out_path: Path | None = None,
) -> Path | None:
    """
    Render a 3-row optimization & Round 3 progress figure
    (`figures/phase2_optimization_progression.png`):

      - Top row (3 panels side-by-side):
          * A1 (Round 1): Cumulative maximum OOF Validation `Overall Score (%)` vs.
            Round 1 configurations evaluated (`1..N_R1`), one line per Round 1 cluster
            colored by task.
          * A2 (Round 2): Separate panel with parameter count restarting at `1`, showing
            cumulative maximum OOF Validation `Overall Score (%)` across Round 2 trials
            (with Round-1-only clusters held as low-alpha horizontal dotted lines).
          * A3 (Round 3 Quality Tiers): 100% stacked bar chart (one bar per task) grouping
            planned Round 3 clusters into 5 tiers by `max_up` test-normalized `Overall Score (%)`:
            Gray (`Untrained`), Navy (`< 40%`), Purple (`40–70%`), Orange (`70–80%`), Yellow (`>= 80%`).
      - Middle row (B): Wall-clock timeline of Task Mean Best OOF Validation `Overall Score (%)`.
      - Bottom row (C): Wall-clock timeline of Task Mean `max_up` Test-Normalized `Overall Score (%)`.
    """
    from datetime import timedelta
    import matplotlib.dates as mdates
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    exp_dir = Path(exp_dir)
    (
        exp_cfg,
        planned_tasks,
        r2_selected_by_task,
        r3_planned_by_task,
        cluster_coords,
        r3_test_metrics_by_cid,
        r1_trials_by_task,
        r2_trials_by_task,
        timeline_trials_by_task,
        test_timeline_by_task,
    ) = _collect_phase2_r3_cluster_records(exp_dir, planned_tasks)

    r3_class_scores_by_cid = compute_or_load_r3_test_normalized_class_scores(
        exp_dir=exp_dir,
        exp_cfg=exp_cfg,
        planned_tasks=planned_tasks,
        r3_planned_by_task=r3_planned_by_task,
        cluster_coords=cluster_coords,
        r3_test_metrics_by_cid=r3_test_metrics_by_cid,
    )

    if n_random_configs is None and exp_cfg.get("n_random_configs") is not None:
        n_random_configs = int(exp_cfg["n_random_configs"])

    dest_path = out_path or (exp_dir / "figures" / "phase2_optimization_progression.png")
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    task_palette = {
        "MF": "#1f77b4",
        "BP": "#2a9d8f",
        "CC": "#e76f51",
        "DEEPLOC": "#7c3aed",
    }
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

    if not timeline_trials_by_task:
        return None

    fig = Figure(figsize=(19.2, 13.4), dpi=175, facecolor="#fbfaf8")
    FigureCanvasAgg(fig)
    gs = fig.add_gridspec(
        3,
        1,
        left=0.052,
        right=0.958,
        top=0.884,
        bottom=0.056,
        height_ratios=[1.22, 0.90, 0.90],
        hspace=0.33,
    )
    gs_top = gs[0].subgridspec(
        1,
        4,
        width_ratios=[1.0, 0.96, 0.09, 1.00],
        wspace=0.09,
    )
    ax_r1 = fig.add_subplot(gs_top[0, 0])
    ax_r2 = fig.add_subplot(gs_top[0, 1], sharey=ax_r1)
    ax_r3 = fig.add_subplot(gs_top[0, 3])
    ax_b = fig.add_subplot(gs[1])
    ax_c = fig.add_subplot(gs[2], sharex=ax_b)

    for ax in (ax_r1, ax_r2, ax_r3, ax_b, ax_c):
        ax.set_facecolor("#ffffff")
        ax.grid(True, which="major", linestyle="-", linewidth=0.65, color="#e5e7eb", zorder=1)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#374151")
        ax.spines["bottom"].set_color("#374151")
        ax.spines["left"].set_linewidth(1.1)
        ax.spines["bottom"].set_linewidth(1.1)

    def _build_round_curves(trials_map: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
        curves: list[dict[str, Any]] = []
        for t_upper in planned_tasks:
            recs = trials_map.get(t_upper, [])
            by_cid: dict[str, list[dict[str, Any]]] = {}
            for r in recs:
                by_cid.setdefault(str(r["cluster_id"]), []).append(r)
            for cid, c_recs in sorted(by_cid.items()):
                c_recs.sort(
                    key=lambda r: (
                        r["_dt"] or datetime.min,
                        str(r.get("trial_id", "")),
                    )
                )
                running_max: list[float] = []
                cur_best = -1e9
                for r in c_recs:
                    cur_best = max(cur_best, float(r["_score_pct"]))
                    running_max.append(cur_best)
                xs = list(range(1, len(running_max) + 1))
                in_r2 = cid in r2_selected_by_task.get(t_upper, set())
                curves.append(
                    {
                        "task": t_upper,
                        "cluster_id": cid,
                        "xs": xs,
                        "ys": running_max,
                        "in_r2": in_r2,
                    }
                )
        return curves

    r1_curves = _build_round_curves(r1_trials_by_task)
    r2_curves = _build_round_curves(r2_trials_by_task)

    all_top_scores = [y for c in (*r1_curves, *r2_curves) for y in c["ys"]]
    has_r1_dotted = any(not c["in_r2"] for c in r1_curves)

    # ==========================================================================
    # PANEL A1: Round 1 Exploration (all Round 1 clusters rendered as solid lines)
    # ==========================================================================
    max_r1_x = max([n_random_configs or 1] + [c["xs"][-1] for c in r1_curves]) if r1_curves else (n_random_configs or 1)
    for curve in r1_curves:
        t_u = curve["task"]
        col = task_palette.get(t_u, "#475569")
        mk = task_markers.get(t_u, "o")
        xs, ys = curve["xs"], curve["ys"]
        ax_r1.plot(
            xs,
            ys,
            color=col,
            linestyle="-",
            linewidth=2.1 if len(r1_curves) <= 30 else 1.6,
            alpha=0.84 if len(r1_curves) <= 30 else 0.68,
            zorder=3,
        )
        ax_r1.scatter(
            [xs[-1]],
            [ys[-1]],
            color=col,
            marker=mk,
            s=68 if len(r1_curves) <= 30 else 44,
            edgecolors="none",
            alpha=0.94,
            zorder=4,
        )

    ax_r1.set_xlim(0.75, max_r1_x + 0.55)
    if max_r1_x <= 20:
        ax_r1.set_xticks(list(range(1, max_r1_x + 1)))
    ax_r1.set_title(
        f"A1: Round 1 — Exploration ({len(r1_curves)} cluster{'s' if len(r1_curves) != 1 else ''})",
        fontsize=11.4,
        fontweight="bold",
        color="#111827",
        pad=10,
    )
    ax_r1.set_xlabel("Round 1 Parameter Configs Evaluated", fontsize=10.0, fontweight="bold", color="#374151", labelpad=6)
    ax_r1.set_ylabel("Max OOF Overall Score Seen So Far (%)", fontsize=10.2, fontweight="bold", color="#374151", labelpad=6)

    # ==========================================================================
    # PANEL A2: Round 2 Refined Ranges (parameter count restarts at 1;
    #           R1-only clusters held as low-alpha horizontal dotted lines)
    # ==========================================================================
    planned_r2_max = max(1, (n_random_configs // 2) + 1) if n_random_configs is not None else 1
    max_r2_x = max([planned_r2_max] + [c["xs"][-1] for c in r2_curves]) if r2_curves else planned_r2_max
    r2_right_pad = 1.25 if (r2_curves and len(r2_curves) <= 18) else 0.5
    r2_x_lo, r2_x_hi = 0.75, max_r2_x + r2_right_pad

    # Draw R1-only clusters (not included in R2) as low-alpha horizontal dotted lines
    for curve in r1_curves:
        if curve["in_r2"]:
            continue
        t_u = curve["task"]
        col = task_palette.get(t_u, "#475569")
        r1_best = curve["ys"][-1]
        ax_r2.plot(
            [r2_x_lo, max_r2_x],
            [r1_best, r1_best],
            color=col,
            linestyle=":",
            linewidth=1.6,
            alpha=0.38,
            zorder=2,
        )

    for curve in r2_curves:
        t_u = curve["task"]
        col = task_palette.get(t_u, "#475569")
        mk = task_markers.get(t_u, "o")
        xs, ys = curve["xs"], curve["ys"]
        ax_r2.plot(
            xs,
            ys,
            color=col,
            linestyle="-",
            linewidth=2.1 if len(r2_curves) <= 30 else 1.6,
            alpha=0.84 if len(r2_curves) <= 30 else 0.68,
            zorder=3,
        )
        ax_r2.scatter(
            [xs[-1]],
            [ys[-1]],
            color=col,
            marker=mk,
            s=68 if len(r2_curves) <= 30 else 44,
            edgecolors="none",
            alpha=0.94,
            zorder=4,
        )

    if not r2_curves:
        ax_r2.text(
            0.5,
            0.5,
            "No Round 2 trials completed yet",
            transform=ax_r2.transAxes,
            ha="center",
            va="center",
            fontsize=10.2,
            color="#94a3b8",
            style="italic",
        )
    elif len(r2_curves) <= 18 and all_top_scores:
        y_span_top = max(4.0, max(all_top_scores) - min(all_top_scores))
        at_right = [c for c in r2_curves if c["xs"][-1] >= max(1, max_r2_x - 2)]
        if at_right and len(at_right) <= 12:
            decollided = _decollide_y_positions([c["ys"][-1] for c in at_right], min_gap=0.042 * y_span_top)
            for c_item, y_lbl in zip(at_right, decollided):
                short_lbl = "DeepLoc" if c_item["cluster_id"] == "deeploc_all" else c_item["cluster_id"]
                ax_r2.text(
                    c_item["xs"][-1] + 0.14,
                    y_lbl,
                    f"{short_lbl} ({c_item['ys'][-1]:.1f}%)",
                    fontsize=7.3,
                    color="#374151",
                    va="center",
                    ha="left",
                    zorder=5,
                )

    ax_r2.set_xlim(r2_x_lo, r2_x_hi)
    if max_r2_x <= 20:
        ax_r2.set_xticks(list(range(1, max_r2_x + 1)))
    ax_r2.tick_params(axis="y", labelleft=False)
    ax_r2.set_title(
        f"A2: Round 2 — Refined Ranges ({len(r2_curves)} cluster{'s' if len(r2_curves) != 1 else ''})",
        fontsize=11.4,
        fontweight="bold",
        color="#111827",
        pad=10,
    )
    ax_r2.set_xlabel("Round 2 Parameter Configs Evaluated (restarted)", fontsize=10.0, fontweight="bold", color="#374151", labelpad=6)

    if all_top_scores:
        ya_min, ya_max = min(all_top_scores), max(all_top_scores)
        pad_a = max(1.5, 0.08 * (ya_max - ya_min + 1e-6))
        ax_r1.set_ylim(max(0.0, ya_min - pad_a), min(100.5, ya_max + pad_a))

    # ==========================================================================
    # PANEL A3: Round 3 Stacked Quality Tiers Bar Chart (1 bar per task)
    #   Thresholds: 30 | 50 | 60 | 70 | 80% (test-normalized max_up Overall Score)
    #   - Midnight Navy : < 30%
    #   - Navy Blue     : 30–50%
    #   - Purple        : 50–60%
    #   - Magenta-Rose  : 60–70%
    #   - Orange        : 70–80%
    #   - Yellow        : >= 80%
    #   - Gray          : Untrained clusters
    # ==========================================================================
    tier_defs = [
        ("lt30", "< 30%", "#0f172a", "#ffffff"),
        ("lt50", "30–50%", "#1e40af", "#ffffff"),
        ("lt60", "50–60%", "#6d28d9", "#ffffff"),
        ("lt70", "60–70%", "#db2777", "#ffffff"),
        ("lt80", "70–80%", "#ea580c", "#ffffff"),
        ("ge80", "≥ 80%", "#facc15", "#1e293b"),
        ("untrained", "Untrained", "#cbd5e1", "#475569"),
    ]

    bar_tasks = [t for t in planned_tasks if r3_planned_by_task.get(t)]
    n_r3_total = sum(len(r3_planned_by_task.get(t, [])) for t in planned_tasks)
    n_r3_done = sum(
        1
        for t in planned_tasks
        for cid in r3_planned_by_task.get(t, [])
        if cid in r3_test_metrics_by_cid
    )

    n_r3_classes_total = 0
    n_r3_classes_done = 0

    if bar_tasks:
        x_pos = np.arange(len(bar_tasks), dtype=np.float64)
        bar_w = 0.56
        counts_by_tier: dict[str, list[int]] = {k: [] for k, _, _, _ in tier_defs}
        totals_per_task: list[int] = []
        dones_per_task: list[int] = []

        for t_u in bar_tasks:
            cids_t = r3_planned_by_task.get(t_u, [])
            c_untr = c_lt30 = c_lt50 = c_lt60 = c_lt70 = c_lt80 = c_ge80 = 0
            for cid in cids_t:
                class_scores = r3_class_scores_by_cid.get(cid)
                if not class_scores:
                    n_untr_c = int((cluster_coords.get(cid) or {}).get("n_terms") or (15 if t_u == "DEEPLOC" else 30))
                    c_untr += max(1, n_untr_c)
                else:
                    for sc in class_scores:
                        sc_f = float(sc)
                        if sc_f < 30.0:
                            c_lt30 += 1
                        elif sc_f < 50.0:
                            c_lt50 += 1
                        elif sc_f < 60.0:
                            c_lt60 += 1
                        elif sc_f < 70.0:
                            c_lt70 += 1
                        elif sc_f < 80.0:
                            c_lt80 += 1
                        else:
                            c_ge80 += 1
            counts_by_tier["lt30"].append(c_lt30)
            counts_by_tier["lt50"].append(c_lt50)
            counts_by_tier["lt60"].append(c_lt60)
            counts_by_tier["lt70"].append(c_lt70)
            counts_by_tier["lt80"].append(c_lt80)
            counts_by_tier["ge80"].append(c_ge80)
            counts_by_tier["untrained"].append(c_untr)
            tot_t = c_lt30 + c_lt50 + c_lt60 + c_lt70 + c_lt80 + c_ge80 + c_untr
            done_t = tot_t - c_untr
            totals_per_task.append(max(1, tot_t))
            dones_per_task.append(done_t)
            n_r3_classes_total += tot_t
            n_r3_classes_done += done_t

        totals_arr = np.array(totals_per_task, dtype=np.float64)
        bottoms = np.zeros(len(bar_tasks), dtype=np.float64)

        for t_key, t_lbl, fill_col, txt_col in tier_defs:
            cnts = np.array(counts_by_tier[t_key], dtype=np.float64)
            pcts = 100.0 * cnts / totals_arr
            ax_r3.bar(
                x_pos,
                pcts,
                width=bar_w,
                bottom=bottoms,
                color=fill_col,
                edgecolor="#ffffff",
                linewidth=0.8,
                label=t_lbl,
                zorder=3,
            )
            for idx_b, (cnt_val, pct_val, bot_val) in enumerate(zip(counts_by_tier[t_key], pcts, bottoms)):
                if cnt_val > 0 and pct_val >= 5.2:
                    ax_r3.text(
                        x_pos[idx_b],
                        bot_val + 0.5 * pct_val,
                        f"{cnt_val}",
                        ha="center",
                        va="center",
                        fontsize=8.3,
                        fontweight="bold",
                        color=txt_col,
                        zorder=4,
                    )
            bottoms += pcts

        ax_r3.set_xticks(x_pos)
        ax_r3.set_xticklabels(
            [
                f"{task_display.get(t_u, t_u)}\n({d_n:,}/{tot_n:,})"
                for t_u, d_n, tot_n in zip(bar_tasks, dones_per_task, totals_per_task)
            ],
            fontsize=8.8,
            fontweight="bold",
            color="#1f2937",
        )
        ax_r3.set_xlim(-0.55, len(bar_tasks) - 0.45)
        ax_r3.set_ylim(0.0, 121.0)
        ax_r3.set_yticks([0, 20, 40, 60, 80, 100])
        ax_r3.grid(False, axis="x")

        tier_patches = [
            Patch(facecolor=fill_c, edgecolor="#94a3b8", linewidth=0.5, label=lbl)
            for _, lbl, fill_c, _ in tier_defs
        ]
        ax_r3.legend(
            handles=tier_patches,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.005),
            ncol=4,
            fontsize=7.3,
            frameon=True,
            facecolor="#ffffff",
            edgecolor="#e5e7eb",
            framealpha=0.96,
            handlelength=1.1,
            handletextpad=0.35,
            columnspacing=0.75,
            labelspacing=0.30,
        )
    else:
        ax_r3.text(
            0.5,
            0.5,
            "No Round 3 clusters planned",
            transform=ax_r3.transAxes,
            ha="center",
            va="center",
            fontsize=10.0,
            color="#94a3b8",
            style="italic",
        )

    ax_r3.set_title(
        f"A3: Round 3 Class Quality Tiers — Test max_up ({n_r3_classes_done:,}/{n_r3_classes_total:,} classes)",
        fontsize=10.8,
        fontweight="bold",
        color="#111827",
        pad=10,
    )
    ax_r3.set_xlabel("Task (Trained / Planned Classes)", fontsize=10.0, fontweight="bold", color="#374151", labelpad=6)
    ax_r3.set_ylabel("Class Share (%)", fontsize=10.0, fontweight="bold", color="#374151", labelpad=5)

    # Shared top legend: Task colors/shapes + line-style cue
    legend_handles_a: list[Any] = []
    for t_u in planned_tasks:
        cids_t = {str(r["cluster_id"]) for r in timeline_trials_by_task.get(t_u, [])}
        if not cids_t and not r3_planned_by_task.get(t_u):
            continue
        col = task_palette.get(t_u, "#475569")
        mk = task_markers.get(t_u, "o")
        r1_n = len({c["cluster_id"] for c in r1_curves if c["task"] == t_u})
        r2_n = len({c["cluster_id"] for c in r2_curves if c["task"] == t_u})
        r3_t_tot = len(r3_planned_by_task.get(t_u, []))
        r3_t_done = sum(1 for cid in r3_planned_by_task.get(t_u, []) if cid in r3_test_metrics_by_cid)
        r3_lbl = f", R3:{r3_t_done}/{r3_t_tot}" if r3_t_tot else ""
        legend_handles_a.append(
            Line2D(
                [0],
                [0],
                color=col,
                marker=mk,
                markersize=7,
                linewidth=2.2,
                label=f"{task_display.get(t_u, t_u)} (R1:{r1_n}, R2:{r2_n}{r3_lbl})",
            )
        )
    if has_r1_dotted:
        legend_handles_a.append(
            Line2D([0], [0], color="#475569", linestyle="-", linewidth=2.1, label="Active in round")
        )
        legend_handles_a.append(
            Line2D([0], [0], color="#475569", linestyle=":", linewidth=1.7, alpha=0.55, label="R1 only → R3")
        )
    if legend_handles_a:
        fig.legend(
            handles=legend_handles_a,
            loc="upper center",
            bbox_to_anchor=(0.505, 0.933),
            ncol=len(legend_handles_a),
            fontsize=8.6,
            frameon=True,
            facecolor="#ffffff",
            edgecolor="#e5e7eb",
            framealpha=0.96,
            columnspacing=1.1,
        )

    # ==========================================================================
    # PANEL B: Task-Level Mean Best OOF Score Trajectory Over Wall-Clock Time
    #          (Includes Rounds 1, 2, and Round 3 full 5-split completions)
    # ==========================================================================
    task_time_series: dict[str, tuple[list[datetime], list[float]]] = {}
    all_dts: list[datetime] = []
    all_b_scores: list[float] = []

    for t_upper in planned_tasks:
        recs = [r for r in timeline_trials_by_task.get(t_upper, []) if r["_dt"] is not None]
        if not recs:
            continue
        recs.sort(key=lambda r: (r["_dt"], int(r.get("round", 1)), str(r.get("trial_id", ""))))
        best_by_cid: dict[str, float] = {}
        dts_t: list[datetime] = []
        means_t: list[float] = []

        for r in recs:
            cid = str(r["cluster_id"])
            sc = float(r["_score_pct"])
            rnd = int(r.get("round", 1))
            if rnd == 3:
                # Round 3 evaluates the definitive 5-split OOF validation score for `cid`
                best_by_cid[cid] = sc
            elif cid not in best_by_cid or sc > best_by_cid[cid]:
                best_by_cid[cid] = sc
            mean_best = float(np.mean(list(best_by_cid.values())))
            dts_t.append(r["_dt"])
            means_t.append(mean_best)

        task_time_series[t_upper] = (dts_t, means_t)
        all_dts.extend(dts_t)
        all_b_scores.extend(means_t)

    if all_dts:
        global_max_dt = max(all_dts)
        global_min_dt = min(all_dts)
        dt_span_sec = max(60.0, (global_max_dt - global_min_dt).total_seconds())

        end_labels_b: list[tuple[str, datetime, float, str]] = []
        for t_u, (dts_t, means_t) in task_time_series.items():
            col = task_palette.get(t_u, "#475569")
            mk = task_markers.get(t_u, "o")
            ax_b.plot(dts_t, means_t, color=col, linewidth=2.5, alpha=0.90, zorder=3)
            ax_b.scatter(dts_t, means_t, color=col, marker=mk, s=22, alpha=0.55, edgecolors="none", zorder=3)
            ax_b.scatter([dts_t[-1]], [means_t[-1]], color=col, marker=mk, s=95, edgecolors="none", zorder=5)
            if (global_max_dt - dts_t[-1]).total_seconds() > 0.03 * dt_span_sec:
                ax_b.plot(
                    [dts_t[-1], global_max_dt],
                    [means_t[-1], means_t[-1]],
                    color=col,
                    linestyle=":",
                    linewidth=1.6,
                    alpha=0.65,
                    zorder=2,
                )
                end_labels_b.append((t_u, global_max_dt, means_t[-1], col))
            else:
                end_labels_b.append((t_u, dts_t[-1], means_t[-1], col))

        if end_labels_b and all_b_scores:
            yb_span = max(4.0, max(all_b_scores) - min(all_b_scores))
            y_decol_b = _decollide_y_positions([e[2] for e in end_labels_b], min_gap=0.055 * yb_span)
            x_offset = timedelta(seconds=0.012 * dt_span_sec)
            for (t_u, x_dt, raw_y, col), adj_y in zip(end_labels_b, y_decol_b):
                ax_b.text(
                    x_dt + x_offset,
                    adj_y,
                    f"{task_display.get(t_u, t_u)}  {raw_y:.1f}%",
                    fontsize=9.0,
                    fontweight="bold",
                    color=col,
                    va="center",
                    ha="left",
                    zorder=5,
                )

        ax_b.set_xlim(
            global_min_dt - timedelta(seconds=0.02 * dt_span_sec),
            global_max_dt + timedelta(seconds=0.10 * dt_span_sec),
        )
        locator = mdates.AutoDateLocator(minticks=4, maxticks=10)
        formatter = mdates.ConciseDateFormatter(locator)
        ax_b.xaxis.set_major_locator(locator)
        ax_b.xaxis.set_major_formatter(formatter)

        if all_b_scores:
            yb_min, yb_max = min(all_b_scores), max(all_b_scores)
            pad_b = max(1.8, 0.10 * (yb_max - yb_min + 1e-6))
            ax_b.set_ylim(max(0.0, yb_min - pad_b), min(100.5, yb_max + pad_b))

    ax_b.set_title(
        "B: Task Mean OOF Validation Quality Over Wall-Clock Time (Mean Across Evaluated Clusters Seen So Far)",
        fontsize=11.6,
        fontweight="bold",
        color="#111827",
        pad=9,
    )
    ax_b.set_ylabel("Task Mean Best OOF Overall (%)", fontsize=10.2, fontweight="bold", color="#374151", labelpad=6)

    # ==========================================================================
    # PANEL C: Task-Level Mean Raw Test Score Trajectory Over Wall-Clock Time
    #          (Round 3 Completed Clusters, aligned to Panel B's wall-clock X axis)
    # ==========================================================================
    test_time_series: dict[str, tuple[list[datetime], list[float]]] = {}
    all_c_dts: list[datetime] = []
    all_c_scores: list[float] = []

    for t_upper in planned_tasks:
        recs_c = [r for r in test_timeline_by_task.get(t_upper, []) if r["_dt"] is not None]
        if not recs_c:
            continue
        recs_c.sort(key=lambda r: (r["_dt"], str(r.get("cluster_id", ""))))
        test_by_cid: dict[str, float] = {}
        dts_c: list[datetime] = []
        means_c: list[float] = []

        for r in recs_c:
            cid = str(r["cluster_id"])
            test_by_cid[cid] = float(r["_score_pct"])
            dts_c.append(r["_dt"])
            means_c.append(float(np.mean(list(test_by_cid.values()))))

        test_time_series[t_upper] = (dts_c, means_c)
        all_c_dts.extend(dts_c)
        all_c_scores.extend(means_c)

    if test_time_series and (all_dts or all_c_dts):
        ref_max_dt = max([*(all_dts or []), *all_c_dts])
        ref_min_dt = min([*(all_dts or []), *all_c_dts])
        ref_span_sec = max(60.0, (ref_max_dt - ref_min_dt).total_seconds())

        end_labels_c: list[tuple[str, datetime, float, str]] = []
        for t_u, (dts_c, means_c) in test_time_series.items():
            col = task_palette.get(t_u, "#475569")
            mk = task_markers.get(t_u, "o")
            ax_c.plot(dts_c, means_c, color=col, linewidth=2.5, alpha=0.90, zorder=3)
            ax_c.scatter(dts_c, means_c, color=col, marker=mk, s=26, alpha=0.65, edgecolors="none", zorder=3)
            ax_c.scatter([dts_c[-1]], [means_c[-1]], color=col, marker=mk, s=95, edgecolors="none", zorder=5)
            if (ref_max_dt - dts_c[-1]).total_seconds() > 0.03 * ref_span_sec:
                ax_c.plot(
                    [dts_c[-1], ref_max_dt],
                    [means_c[-1], means_c[-1]],
                    color=col,
                    linestyle=":",
                    linewidth=1.6,
                    alpha=0.65,
                    zorder=2,
                )
                end_labels_c.append((t_u, ref_max_dt, means_c[-1], col))
            else:
                end_labels_c.append((t_u, dts_c[-1], means_c[-1], col))

        if end_labels_c and all_c_scores:
            yc_span = max(4.0, max(all_c_scores) - min(all_c_scores))
            y_decol_c = _decollide_y_positions([e[2] for e in end_labels_c], min_gap=0.060 * yc_span)
            x_offset_c = timedelta(seconds=0.012 * ref_span_sec)
            for (t_u, x_dt, raw_y, col), adj_y in zip(end_labels_c, y_decol_c):
                ax_c.text(
                    x_dt + x_offset_c,
                    adj_y,
                    f"{task_display.get(t_u, t_u)}  {raw_y:.1f}%",
                    fontsize=9.0,
                    fontweight="bold",
                    color=col,
                    va="center",
                    ha="left",
                    zorder=5,
                )

        if all_c_scores:
            yc_min, yc_max = min(all_c_scores), max(all_c_scores)
            pad_c = max(1.8, 0.12 * (yc_max - yc_min + 1e-6))
            ax_c.set_ylim(max(0.0, yc_min - pad_c), min(100.5, yc_max + pad_c))
        if not all_dts:
            ax_c.set_xlim(
                ref_min_dt - timedelta(seconds=0.02 * ref_span_sec),
                ref_max_dt + timedelta(seconds=0.10 * ref_span_sec),
            )
            locator_c = mdates.AutoDateLocator(minticks=4, maxticks=10)
            ax_c.xaxis.set_major_locator(locator_c)
            ax_c.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator_c))
    else:
        ax_c.text(
            0.5,
            0.5,
            "No Round 3 test evaluations completed yet (Rounds 1–2 are validation-only)",
            transform=ax_c.transAxes,
            ha="center",
            va="center",
            fontsize=10.2,
            color="#94a3b8",
            style="italic",
        )

    ax_c.set_title(
        "C: Task Mean Test Quality (max_up Normalized) Over Wall-Clock Time (Round 3 Completed Clusters)",
        fontsize=11.6,
        fontweight="bold",
        color="#111827",
        pad=9,
    )
    ax_c.set_xlabel("Date / Time (Trial / Cluster Completion Timestamp)", fontsize=10.2, fontweight="bold", color="#374151", labelpad=6)
    ax_c.set_ylabel("Task Mean Test Overall (%)", fontsize=10.2, fontweight="bold", color="#374151", labelpad=6)

    total_opt_trials = sum(len(v) for v in (*r1_trials_by_task.values(), *r2_trials_by_task.values()))
    fig.suptitle(
        f"Phase 2 Hyperparameter Optimization & Full Training Progress "
        f"({total_opt_trials} R1+R2 trials · {n_r3_done}/{n_r3_total} R3 clusters)\n"
        f"{exp_dir.name}",
        fontsize=12.6,
        fontweight="bold",
        color="#111827",
        y=0.978,
    )

    tmp_png = unique_tmp_path(dest_path, suffix_ext=".png")
    fig.savefig(tmp_png, dpi=175)
    os.replace(tmp_png, dest_path)
    return dest_path


def plot_final_qualities(
    exp_dir: Path,
    planned_tasks: list[str] | None = None,
    out_path: Path | None = None,
) -> Path | None:
    """
    Render the multi-panel Round 3 cluster quality landscape (`figures/final_qualities.png`)
    using `max_up` test-normalized metrics:

      - Row A (all tasks combined):
          * A1: `Freq × IA`, color = Test `max_up` `Overall Score (%)` (untrained in gray).
          * A2: `CWA Score (%) × OWA Score (%)`, color = Cluster Mean Frequency (`LogNorm`).
      - Row B (per-GO-ontology breakdowns sharing A1's `Overall Score (%)` colorscale):
          * B1: `MF` (`Freq × IA`, color = Test `max_up` `Overall Score (%)`).
          * B2: `BP` (`Freq × IA`, color = Test `max_up` `Overall Score (%)`).
          * B3: `CC` (`Freq × IA`, color = Test `max_up` `Overall Score (%)`).
    """
    import matplotlib.cm as cm
    from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
    from matplotlib.lines import Line2D

    exp_dir = Path(exp_dir)
    (
        _exp_cfg,
        planned_tasks,
        _r2_sel,
        r3_planned_by_task,
        cluster_coords,
        r3_test_metrics_by_cid,
        _r1_tr,
        _r2_tr,
        timeline_trials_by_task,
        _test_tl,
    ) = _collect_phase2_r3_cluster_records(exp_dir, planned_tasks)

    if not timeline_trials_by_task and not r3_test_metrics_by_cid:
        return None

    dest_path = out_path or (exp_dir / "figures" / "final_qualities.png")
    dest_path.parent.mkdir(parents=True, exist_ok=True)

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

    r3_points: list[dict[str, Any]] = []
    for t_u in planned_tasks:
        for cid in r3_planned_by_task.get(t_u, []):
            coords = cluster_coords.get(cid)
            if not coords or coords.get("freq_mean") is None or coords.get("ia_mean") is None:
                continue
            m_info = r3_test_metrics_by_cid.get(cid)
            r3_points.append(
                {
                    "task": t_u,
                    "cluster_id": cid,
                    "freq": max(1.0, float(coords["freq_mean"])),
                    "ia": float(coords["ia_mean"]),
                    "n_terms": int(coords.get("n_terms") or 30),
                    "overall_pct": float(m_info["overall_pct"]) if (m_info and m_info.get("overall_pct") is not None) else None,
                    "cwa_pct": float(m_info["cwa_pct"]) if (m_info and m_info.get("cwa_pct") is not None) else None,
                    "owa_pct": float(m_info["owa_pct"]) if (m_info and m_info.get("owa_pct") is not None) else None,
                }
            )

    if not r3_points:
        return None

    r3_trained = [p for p in r3_points if p["overall_pct"] is not None]
    r3_untrained = [p for p in r3_points if p["overall_pct"] is None]
    n_r3_total = sum(len(r3_planned_by_task.get(t, [])) for t in planned_tasks) or len(r3_points)
    n_r3_done = len(r3_trained)

    # Colorscale 1 (shared across A1, B1, B2, B3): Test max_up Overall Score (%)
    base_plasma = matplotlib.colormaps["plasma"]
    ov_cmap = LinearSegmentedColormap.from_list("plasma_fq", base_plasma(np.linspace(0.03, 0.89, 256)))
    if r3_trained:
        ov_vals = [float(p["overall_pct"]) for p in r3_trained]
        ov_min, ov_max = min(ov_vals), max(ov_vals)
    else:
        ov_min, ov_max = 40.0, 90.0
    if ov_max - ov_min < 2.0:
        ov_min = max(0.0, ov_min - 2.0)
        ov_max = min(100.0, ov_max + 2.0)
    ov_norm = Normalize(vmin=ov_min, vmax=ov_max)

    # Colorscale 2 (A2): Cluster Mean Frequency (log scale)
    base_viridis = matplotlib.colormaps["viridis"]
    freq_cmap = LinearSegmentedColormap.from_list("viridis_fq", base_viridis(np.linspace(0.04, 0.94, 256)))
    all_freqs = [p["freq"] for p in (r3_trained if r3_trained else r3_points)]
    f_min, f_max = min(all_freqs), max(all_freqs)
    if f_max <= f_min * 1.05:
        f_min = max(1.0, 0.8 * f_min)
        f_max = max(f_min * 2.0, 1.25 * f_max)
    freq_norm = LogNorm(vmin=f_min, vmax=f_max)

    def _pt_size(n_terms: int, trained: bool, compact: bool = False) -> float:
        frac = max(0.0, min(1.0, (float(n_terms) - 15.0) / 33.0))
        base_s = (36.0 + frac * 62.0) if compact else (48.0 + frac * 84.0)
        return base_s if trained else 0.68 * base_s

    fig = Figure(figsize=(18.6, 11.2), dpi=180, facecolor="#fbfaf8")
    FigureCanvasAgg(fig)
    gs = fig.add_gridspec(
        2,
        1,
        left=0.052,
        right=0.955,
        top=0.875,
        bottom=0.064,
        height_ratios=[1.08, 0.96],
        hspace=0.30,
    )
    gs_a = gs[0].subgridspec(
        1,
        5,
        width_ratios=[1.0, 0.028, 0.11, 1.0, 0.028],
        wspace=0.05,
    )
    gs_b = gs[1].subgridspec(1, 3, wspace=0.18)

    ax_a1 = fig.add_subplot(gs_a[0, 0])
    cax_a1 = fig.add_subplot(gs_a[0, 1])
    ax_a2 = fig.add_subplot(gs_a[0, 3])
    cax_a2 = fig.add_subplot(gs_a[0, 4])
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[0, 1])
    ax_b3 = fig.add_subplot(gs_b[0, 2])

    for ax in (ax_a1, ax_a2, ax_b1, ax_b2, ax_b3):
        ax.set_facecolor("#f4f6f9")
        ax.grid(True, which="major", linestyle="-", linewidth=0.7, color="#ffffff", alpha=0.95, zorder=1)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#475569")
        ax.spines["bottom"].set_color("#475569")

    # ---------------- A1: All Tasks — Freq x IA (Color = Test Overall Score %) ----------------
    for t_u in planned_tasks:
        sub_u = [p for p in r3_untrained if p["task"] == t_u]
        if sub_u:
            ax_a1.scatter(
                [p["freq"] for p in sub_u],
                [p["ia"] for p in sub_u],
                s=[_pt_size(p["n_terms"], trained=False) for p in sub_u],
                color="#94a3b8",
                alpha=0.40,
                marker=task_markers.get(t_u, "o"),
                edgecolors="none",
                zorder=2,
            )
    for t_u in planned_tasks:
        sub_tr = sorted(
            [p for p in r3_trained if p["task"] == t_u],
            key=lambda x: float(x["overall_pct"]),
        )
        if sub_tr:
            ax_a1.scatter(
                [p["freq"] for p in sub_tr],
                [p["ia"] for p in sub_tr],
                c=[float(p["overall_pct"]) for p in sub_tr],
                s=[_pt_size(p["n_terms"], trained=True) for p in sub_tr],
                cmap=ov_cmap,
                norm=ov_norm,
                marker=task_markers.get(t_u, "o"),
                alpha=0.92,
                edgecolors="none",
                zorder=5 if t_u == "DEEPLOC" else 4,
            )
    ax_a1.set_xscale("log")
    ax_a1.grid(True, which="minor", axis="x", linestyle=":", linewidth=0.45, color="#e2e8f0", zorder=1)
    mean_ov_str = f" · mean = {np.mean([float(p['overall_pct']) for p in r3_trained]):.1f}%" if r3_trained else ""
    ax_a1.set_title(
        f"A1: All Tasks — Freq × IA ({n_r3_done}/{n_r3_total} trained{mean_ov_str})",
        fontsize=11.3,
        fontweight="bold",
        color="#111827",
        pad=9,
    )
    ax_a1.set_xlabel("Cluster Mean Frequency (log scale)", fontsize=10.0, fontweight="bold", color="#374151", labelpad=5)
    ax_a1.set_ylabel("Mean Information Accretion (IA)", fontsize=10.0, fontweight="bold", color="#374151", labelpad=5)

    sm_ov = cm.ScalarMappable(norm=ov_norm, cmap=ov_cmap)
    sm_ov.set_array([])
    cbar_ov = fig.colorbar(sm_ov, cax=cax_a1, orientation="vertical")
    cbar_ov.outline.set_linewidth(0.75)
    cbar_ov.outline.set_edgecolor("#475569")
    cbar_ov.ax.tick_params(labelsize=8.2, colors="#334155", length=2.5, pad=2)
    cbar_ov.set_label("Test Overall Score (%, max_up)", fontsize=9.2, fontweight="bold", color="#374151", labelpad=4)

    # ---------------- A2: All Tasks — CWA Score x OWA Score (Color = Freq) ----------------
    cwa_owa_pts = [p for p in r3_trained if p["cwa_pct"] is not None and p["owa_pct"] is not None]
    if cwa_owa_pts:
        cwas = [float(p["cwa_pct"]) for p in cwa_owa_pts]
        owas = [float(p["owa_pct"]) for p in cwa_owa_pts]
        x_pad = max(3.5, 0.08 * (max(cwas) - min(cwas) + 1e-6))
        y_pad = max(3.0, 0.08 * (max(owas) - min(owas) + 1e-6))
        x_lo, x_hi = max(0.0, min(cwas) - x_pad), min(102.0, max(cwas) + x_pad)
        y_lo, y_hi = max(0.0, min(owas) - y_pad), min(102.0, max(owas) + y_pad)
        ax_a2.set_xlim(x_lo, x_hi)
        ax_a2.set_ylim(y_lo, y_hi)

        xs_iso = np.linspace(x_lo, x_hi, 200)
        for iso_ov in (40, 50, 60, 70, 80, 90):
            ys_iso = 2.0 * iso_ov - xs_iso
            mask_iso = (ys_iso >= y_lo) & (ys_iso <= y_hi)
            if np.any(mask_iso):
                ax_a2.plot(
                    xs_iso[mask_iso],
                    ys_iso[mask_iso],
                    linestyle="--",
                    linewidth=0.8,
                    color="#cbd5e1",
                    alpha=0.85,
                    zorder=2,
                )

        for t_u in planned_tasks:
            sub_co = sorted(
                [p for p in cwa_owa_pts if p["task"] == t_u],
                key=lambda x: float(x["freq"]),
            )
            if sub_co:
                ax_a2.scatter(
                    [float(p["cwa_pct"]) for p in sub_co],
                    [float(p["owa_pct"]) for p in sub_co],
                    c=[float(p["freq"]) for p in sub_co],
                    s=[_pt_size(p["n_terms"], trained=True) for p in sub_co],
                    cmap=freq_cmap,
                    norm=freq_norm,
                    marker=task_markers.get(t_u, "o"),
                    alpha=0.92,
                    edgecolors="none",
                    zorder=5 if t_u == "DEEPLOC" else 4,
                )
    else:
        ax_a2.text(
            0.5,
            0.5,
            "No completed Round 3 CWA/OWA test metrics yet",
            transform=ax_a2.transAxes,
            ha="center",
            va="center",
            fontsize=10.0,
            color="#94a3b8",
            style="italic",
        )

    ax_a2.set_title(
        "A2: All Tasks — Test CWA Score vs. OWA Score (Color = Frequency)",
        fontsize=11.3,
        fontweight="bold",
        color="#111827",
        pad=9,
    )
    ax_a2.set_xlabel("Test CWA Score (%, max_up)", fontsize=10.0, fontweight="bold", color="#374151", labelpad=5)
    ax_a2.set_ylabel("Test OWA Score (%, max_up)", fontsize=10.0, fontweight="bold", color="#374151", labelpad=5)

    sm_freq = cm.ScalarMappable(norm=freq_norm, cmap=freq_cmap)
    sm_freq.set_array([])
    cbar_freq = fig.colorbar(sm_freq, cax=cax_a2, orientation="vertical")
    cbar_freq.outline.set_linewidth(0.75)
    cbar_freq.outline.set_edgecolor("#475569")
    cbar_freq.ax.tick_params(labelsize=8.2, colors="#334155", length=2.5, pad=2)
    cbar_freq.set_label("Cluster Mean Frequency (log)", fontsize=9.2, fontweight="bold", color="#374151", labelpad=4)

    # ---------------- B1 (MF), B2 (BP), B3 (CC): Per-Ontology Freq x IA ----------------
    for panel_lbl, ont_u, ax_b in (("B1", "MF", ax_b1), ("B2", "BP", ax_b2), ("B3", "CC", ax_b3)):
        pts_ont = [p for p in r3_points if p["task"] == ont_u]
        tr_ont = sorted(
            [p for p in pts_ont if p["overall_pct"] is not None],
            key=lambda x: float(x["overall_pct"]),
        )
        un_ont = [p for p in pts_ont if p["overall_pct"] is None]
        n_tot_o = len(r3_planned_by_task.get(ont_u, [])) or len(pts_ont)
        n_done_o = len(tr_ont)

        if un_ont:
            ax_b.scatter(
                [p["freq"] for p in un_ont],
                [p["ia"] for p in un_ont],
                s=[_pt_size(p["n_terms"], trained=False, compact=True) for p in un_ont],
                color="#94a3b8",
                alpha=0.42,
                marker=task_markers.get(ont_u, "o"),
                edgecolors="none",
                zorder=2,
            )
        if tr_ont:
            ax_b.scatter(
                [p["freq"] for p in tr_ont],
                [p["ia"] for p in tr_ont],
                c=[float(p["overall_pct"]) for p in tr_ont],
                s=[_pt_size(p["n_terms"], trained=True, compact=True) for p in tr_ont],
                cmap=ov_cmap,
                norm=ov_norm,
                marker=task_markers.get(ont_u, "o"),
                alpha=0.93,
                edgecolors="none",
                zorder=4,
            )
        if pts_ont:
            ax_b.set_xscale("log")
            ax_b.grid(True, which="minor", axis="x", linestyle=":", linewidth=0.45, color="#e2e8f0", zorder=1)
        else:
            ax_b.text(
                0.5,
                0.5,
                f"No {ont_u} clusters scheduled",
                transform=ax_b.transAxes,
                ha="center",
                va="center",
                fontsize=9.8,
                color="#94a3b8",
                style="italic",
            )

        mean_o_str = f" · mean = {np.mean([float(p['overall_pct']) for p in tr_ont]):.1f}%" if tr_ont else ""
        ax_b.set_title(
            f"{panel_lbl}: {ont_u} — Freq × IA ({n_done_o}/{n_tot_o} trained{mean_o_str})",
            fontsize=11.0,
            fontweight="bold",
            color="#111827",
            pad=8,
        )
        ax_b.set_xlabel("Cluster Mean Frequency (log scale)", fontsize=9.6, fontweight="bold", color="#374151", labelpad=5)
        if ont_u == "MF":
            ax_b.set_ylabel("Mean Information Accretion (IA)", fontsize=9.8, fontweight="bold", color="#374151", labelpad=5)

    # Top shared legend (marker shapes per task + untrained gray + size note)
    leg_handles: list[Any] = []
    for t_u in planned_tasks:
        if not r3_planned_by_task.get(t_u):
            continue
        d_cnt = sum(1 for p in r3_trained if p["task"] == t_u)
        t_cnt = len(r3_planned_by_task.get(t_u, []))
        leg_handles.append(
            Line2D(
                [0],
                [0],
                marker=task_markers.get(t_u, "o"),
                color="none",
                markerfacecolor="#475569",
                markeredgecolor="none",
                markersize=7.5,
                label=f"{task_display.get(t_u, t_u)} ({d_cnt}/{t_cnt})",
            )
        )
    if r3_untrained:
        leg_handles.append(
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor="#94a3b8",
                markeredgecolor="none",
                alpha=0.55,
                markersize=7.0,
                label="Untrained cluster",
            )
        )
    leg_handles.append(
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="#cbd5e1",
            markeredgecolor="#475569",
            markersize=9.0,
            label="Marker area ∝ cluster categories (n_terms)",
        )
    )
    fig.legend(
        handles=leg_handles,
        loc="upper center",
        bbox_to_anchor=(0.50, 0.930),
        ncol=len(leg_handles),
        fontsize=8.8,
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#e5e7eb",
        framealpha=0.96,
        columnspacing=1.3,
    )

    fig.suptitle(
        f"Round 3 Final Cluster Qualities — Test Ensemble (max_up Normalized · {n_r3_done}/{n_r3_total} clusters)\n"
        f"{exp_dir.name}",
        fontsize=12.6,
        fontweight="bold",
        color="#111827",
        y=0.978,
    )

    tmp_png = unique_tmp_path(dest_path, suffix_ext=".png")
    fig.savefig(tmp_png, dpi=180)
    os.replace(tmp_png, dest_path)
    return dest_path


def _format_hp_bound(val: float, ptype: str, param_name: str) -> str:
    if param_name == "ntrees":
        if abs(val) >= 1000:
            k = val / 1000.0
            return f"{int(round(k))}k" if abs(k - round(k)) < 0.05 else f"{k:.1f}k"
        return f"{int(round(val))}"
    if ptype == "int":
        return f"{int(round(val))}"
    if ptype == "discrete_choice":
        return f"{int(round(val))}" if abs(val - round(val)) < 1e-6 else f"{val:g}"
    if abs(val) >= 10:
        return f"{val:.1f}"
    if abs(val) >= 1:
        return f"{val:.2f}".rstrip("0").rstrip(".")
    return f"{val:.3f}".rstrip("0").rstrip(".")


def plot_phase2_hyperparameter_spaces(
    exp_dir: Path,
    planned_tasks: list[str] | None = None,
    out_path: Path | None = None,
) -> Path | None:
    """
    Render a compact interpretability figure (`figures/phase2_hyperparameter_spaces.png`)
    designed to be readable without zooming in:

      - Columns: narrower columns, one per macro-task (`MF`, `BP`, `CC`, `DEEPLOC`).
      - Rows: one row per hyperparameter from `base_hyperparameter_space` with large
        parameter names on the left and only `min` / `max` values shown (no full X-axis
        bar under every cell).
      - Horizontal boxplot: reduced range found by Round 1 top-ranked experiments
        (`box = [top_min, top_max]` + median; `whiskers` = Round 2 refined range).
      - Dots: Round 1 and Round 2 attempts plotted together with vertical Y-jitter,
        all sharing a single global `Overall Score (%)` colorscale.
    """
    import matplotlib.cm as cm
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle

    exp_dir = Path(exp_dir)
    exp_cfg_p = exp_dir / "experiment_config.json"
    exp_cfg: dict[str, Any] = {}
    if exp_cfg_p.is_file():
        try:
            exp_cfg = json.loads(exp_cfg_p.read_text(encoding="utf-8"))
        except Exception:
            exp_cfg = {}

    if planned_tasks is None:
        planned_tasks = [
            str(t).upper() for t in exp_cfg.get("planned_tasks", ["MF", "BP", "CC", "DEEPLOC"])
        ]
    else:
        planned_tasks = [str(t).upper() for t in planned_tasks]

    dest_path = out_path or (exp_dir / "figures" / "phase2_hyperparameter_spaces.png")
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    # Unify `lr_exponent` + `lr_base` into a single `lr` row (log-scaled X axis)
    param_names: list[str] = []
    param_types: dict[str, str] = {}
    for p in base_hyperparameter_space["ranges"].keys():
        if p == "lr_exponent":
            param_names.append("lr")
            param_types["lr"] = "float"
        elif p == "lr_base":
            continue
        else:
            param_names.append(p)
            param_types[p] = base_hyperparameter_space["types"][p]

    log_scale_params = {"lr"}
    exp_rng = base_hyperparameter_space["ranges"]["lr_exponent"]
    base_rng = base_hyperparameter_space["ranges"]["lr_base"]
    lr_orig_min = float(min(base_rng)) * (10.0 ** (-int(max(exp_rng))))
    lr_orig_max = float(max(base_rng)) * (10.0 ** (-int(min(exp_rng))))

    param_display = {
        "max_depth": "Max Depth",
        "min_data_in_leaf": "Min Data / Leaf",
        "min_gain_to_split": "Min Gain to Split",
        "max_bin": "Max Bin",
        "lr": "Learning Rate",
        "lambda_l2": "Lambda L2",
        "gd_steps": "GD Steps",
        "colsample": "Colsample",
        "subsample": "Subsample",
        "ntrees": "N Trees",
        "es": "Early Stopping",
        "Random Falses Min Perc": "Rand. Falses %",
    }

    task_palette = {
        "MF": "#1f77b4",
        "BP": "#2a9d8f",
        "CC": "#e76f51",
        "DEEPLOC": "#7c3aed",
    }
    task_display = {
        "MF": "MF",
        "BP": "BP",
        "CC": "CC",
        "DEEPLOC": "DeepLoc",
    }

    # Load Round 1 & Round 2 trials together and Round 2 refined spaces per task
    trials_by_task: dict[str, list[dict[str, Any]]] = {}
    r2_space_by_task: dict[str, dict[str, Any] | None] = {}
    all_global_scores: list[float] = []

    for t_upper in planned_tasks:
        recs = load_completed_task_trials(exp_dir, t_upper, rounds_filter={1, 2})
        t_list: list[dict[str, Any]] = []
        for rec in recs:
            ov = (rec.get("oof_validation") or {}).get("Overall Score")
            if ov is None or (isinstance(ov, float) and math.isnan(ov)):
                continue
            scfg = normalize_sampled_config(rec.get("sampled_config") or {})
            if not scfg:
                continue
            sc_pct = 100.0 * float(ov)
            t_list.append(
                {
                    "round": int(rec.get("round", 1)),
                    "trial_id": str(rec.get("trial_id", "")),
                    "score_pct": sc_pct,
                    "params": scfg,
                }
            )
            all_global_scores.append(sc_pct)
        trials_by_task[t_upper] = t_list

        sp_path = exp_dir / "optimization" / f"round2_space_{t_upper}.json"
        if sp_path.is_file():
            try:
                r2_space_by_task[t_upper] = json.loads(sp_path.read_text(encoding="utf-8"))
            except Exception:
                r2_space_by_task[t_upper] = None
        else:
            r2_space_by_task[t_upper] = None

    if not all_global_scores:
        return None

    def _extract_box_stats(t_upper: str, param: str) -> dict[str, Any] | None:
        sp_doc = r2_space_by_task.get(t_upper)
        if not sp_doc:
            return None
        p_diags = (sp_doc.get("diagnostics") or {}).get("parameters") or {}
        ref_ranges = (sp_doc.get("refined_space") or {}).get("ranges") or {}

        if param == "lr":
            e_d = p_diags.get("lr_exponent")
            b_d = p_diags.get("lr_base")
            e_ref = ref_ranges.get("lr_exponent")
            b_ref = ref_ranges.get("lr_base")
            if not (e_d or e_ref) or not (b_d or b_ref):
                return None

            def _pair_bounds(d_obj: dict[str, Any] | None, r_obj: list | None) -> tuple[float, float, float, float]:
                if d_obj:
                    t_lo, t_hi = float(d_obj["top_min"]), float(d_obj["top_max"])
                    rr = d_obj.get("refined_range") or r_obj or [t_lo, t_hi]
                    r_lo, r_hi = float(min(rr)), float(max(rr))
                else:
                    vals = [float(x) for x in (r_obj or [])]
                    t_lo = r_lo = min(vals)
                    t_hi = r_hi = max(vals)
                return t_lo, t_hi, r_lo, r_hi

            et_lo, et_hi, er_lo, er_hi = _pair_bounds(e_d, e_ref)
            bt_lo, bt_hi, br_lo, br_hi = _pair_bounds(b_d, b_ref)
            top_min = bt_lo * (10.0 ** (-et_hi))
            top_max = bt_hi * (10.0 ** (-et_lo))
            ref_min = br_lo * (10.0 ** (-er_hi))
            ref_max = br_hi * (10.0 ** (-er_lo))

            n_top = int((sp_doc.get("diagnostics") or {}).get("n_top_selected", 0) or 0)
            ranking = sp_doc.get("config_ranking") or []
            top_vals: list[float] = []
            if n_top > 0 and ranking:
                for rk in ranking[:n_top]:
                    p_dict = rk.get("parameters") or {}
                    if p_dict.get("lr") is not None:
                        top_vals.append(float(p_dict["lr"]))
                    elif p_dict.get("lr_base") is not None and p_dict.get("lr_exponent") is not None:
                        top_vals.append(float(p_dict["lr_base"]) * (10.0 ** (-int(round(p_dict["lr_exponent"])))))
            median_val = float(np.median(top_vals)) if top_vals else math.sqrt(max(1e-12, top_min * top_max))
            return {
                "top_min": top_min,
                "top_max": top_max,
                "ref_min": ref_min,
                "ref_max": ref_max,
                "median": median_val,
            }

        p_d = p_diags.get(param)
        ref_spec = ref_ranges.get(param)
        if not p_d and not ref_spec:
            return None

        ptype = param_types[param]
        if p_d:
            top_min = float(p_d["top_min"])
            top_max = float(p_d["top_max"])
            if ptype == "discrete_choice":
                choices = [float(x) for x in (p_d.get("refined_choices") or ref_spec or [top_min, top_max])]
                ref_min = min(choices)
                ref_max = max(choices)
            else:
                rr = p_d.get("refined_range") or ref_spec or [top_min, top_max]
                ref_min = float(min(rr))
                ref_max = float(max(rr))
        else:
            vals_ref = [float(x) for x in ref_spec]
            top_min = ref_min = min(vals_ref)
            top_max = ref_max = max(vals_ref)

        n_top = int((sp_doc.get("diagnostics") or {}).get("n_top_selected", 0) or 0)
        ranking = sp_doc.get("config_ranking") or []
        top_vals: list[float] = []
        if n_top > 0 and ranking:
            for rk in ranking[:n_top]:
                pv = (rk.get("parameters") or {}).get(param)
                if pv is not None:
                    top_vals.append(float(pv))
        median_val = float(np.median(top_vals)) if top_vals else 0.5 * (top_min + top_max)

        return {
            "top_min": top_min,
            "top_max": top_max,
            "ref_min": ref_min,
            "ref_max": ref_max,
            "median": median_val,
        }

    # Precompute shared X-axis limits per hyperparameter row
    row_xlims: dict[str, tuple[float, float, float, float]] = {}
    for param in param_names:
        if param == "lr":
            orig_min, orig_max = lr_orig_min, lr_orig_max
        else:
            orig_spec = [float(x) for x in base_hyperparameter_space["ranges"][param]]
            orig_min, orig_max = min(orig_spec), max(orig_spec)
        x_lo, x_hi = orig_min, orig_max
        for t_upper in planned_tasks:
            if t_upper == "DEEPLOC" and param == "Random Falses Min Perc":
                continue
            bstats = _extract_box_stats(t_upper, param)
            if bstats is not None:
                x_lo = min(x_lo, bstats["ref_min"], bstats["top_min"])
                x_hi = max(x_hi, bstats["ref_max"], bstats["top_max"])
            for tr in trials_by_task.get(t_upper, []):
                if param in tr["params"] and tr["params"][param] is not None:
                    v = float(tr["params"][param])
                    if param in log_scale_params and v <= 0.0:
                        continue
                    x_lo = min(x_lo, v)
                    x_hi = max(x_hi, v)
        if param in log_scale_params:
            log_span = max(1e-6, math.log10(orig_max) - math.log10(orig_min))
            row_xlims[param] = (
                10.0 ** (math.log10(x_lo) - 0.06 * log_span),
                10.0 ** (math.log10(x_hi) + 0.06 * log_span),
                orig_min,
                orig_max,
            )
        else:
            orig_span = max(1e-6, orig_max - orig_min)
            pad = 0.055 * orig_span
            row_xlims[param] = (x_lo - pad, x_hi + pad, orig_min, orig_max)

    # Single shared colorscale across ALL macro-tasks
    base_cmap = matplotlib.colormaps["plasma"]
    score_cmap = LinearSegmentedColormap.from_list(
        "plasma_rich", base_cmap(np.linspace(0.04, 0.92, 256))
    )
    g_min = float(min(all_global_scores))
    g_max = float(max(all_global_scores))
    extend_mode = "neither"
    vmin = g_min
    if len(all_global_scores) >= 12:
        q25, q75 = np.percentile(all_global_scores, [25, 75])
        tukey_lo = float(q25 - 1.5 * (q75 - q25))
        if g_min < tukey_lo - 2.0 and g_max > tukey_lo + 1.0:
            vmin = tukey_lo
            extend_mode = "min"
    if g_max - vmin < 0.5:
        vmin = max(0.0, vmin - 0.5)
        g_max = min(100.0, g_max + 0.5)
    shared_norm = Normalize(vmin=vmin, vmax=g_max)

    # Compact, narrower dimensions so everything is readable without zooming in
    n_rows = len(param_names)
    n_cols = max(1, len(planned_tasks))
    fig_w = max(7.2, 1.85 * n_cols + 2.45)
    fig_h = 0.58 * n_rows + 2.15

    fig = Figure(figsize=(fig_w, fig_h), dpi=165, facecolor="#fbfaf8")
    FigureCanvasAgg(fig)
    gs = fig.add_gridspec(
        n_rows,
        n_cols,
        left=0.205,
        right=0.975,
        top=0.868,
        bottom=0.095,
        hspace=0.40,
        wspace=0.11,
    )

    def _deterministic_jitter(key: str, amplitude: float = 0.22) -> float:
        h = 2166136261
        for ch in key:
            h ^= ord(ch)
            h = (h * 16777619) & 0xFFFFFFFF
        frac = (h % 10001) / 10000.0
        return (2.0 * frac - 1.0) * amplitude

    for r_idx, param in enumerate(param_names):
        ptype = param_types[param]
        is_log = param in log_scale_params
        xlim_lo, xlim_hi, orig_min, orig_max = row_xlims[param]
        orig_span = max(1e-6, orig_max - orig_min)
        if param == "lr":
            orig_lo_s = f"{orig_min:.0e}".replace("e-0", "e-")
            orig_hi_s = f"{orig_max:g}"
        else:
            orig_lo_s = _format_hp_bound(orig_min, ptype, param)
            orig_hi_s = _format_hp_bound(orig_max, ptype, param)

        for c_idx, t_upper in enumerate(planned_tasks):
            ax = fig.add_subplot(gs[r_idx, c_idx])
            t_col = task_palette.get(t_upper, "#334155")

            ax.set_facecolor("#f4f6f9")
            for sp_name in ("top", "right", "bottom", "left"):
                ax.spines[sp_name].set_visible(False)
            if is_log:
                ax.set_xscale("log")
            ax.set_xlim(xlim_lo, xlim_hi)
            ax.set_ylim(-0.52, 0.52)
            ax.set_xticks([])
            ax.set_xticks([], minor=True)
            ax.set_yticks([])
            ax.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False)

            # Column header on top row
            if r_idx == 0:
                n_tr = len(trials_by_task.get(t_upper, []))
                ax.set_title(
                    f"{task_display.get(t_upper, t_upper)} ({n_tr})",
                    fontsize=11.8,
                    fontweight="bold",
                    color=t_col,
                    pad=10,
                )

            # Large parameter name on the left of the first column
            if c_idx == 0:
                ax.text(
                    -0.08,
                    0.50,
                    param_display.get(param, param),
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    fontsize=11.0,
                    fontweight="bold",
                    color="#111827",
                )

            # DeepLoc does not use Random Falses Min Perc (no RNS)
            if t_upper == "DEEPLOC" and param == "Random Falses Min Perc":
                ax.set_facecolor("#f8fafc")
                ax.text(
                    0.5,
                    0.5,
                    "N/A",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=9.2,
                    color="#94a3b8",
                    style="italic",
                )
                continue

            # Highlight original [orig_min, orig_max] domain track & show only min / max values
            ax.axvspan(orig_min, orig_max, color="#ffffff", alpha=1.0, zorder=0)
            ax.axvline(orig_min, color="#cbd5e1", linestyle="-", linewidth=0.9, zorder=1)
            ax.axvline(orig_max, color="#cbd5e1", linestyle="-", linewidth=0.9, zorder=1)

            x_trans = ax.get_xaxis_transform()
            ax.text(
                orig_min,
                -0.05,
                orig_lo_s,
                transform=x_trans,
                ha="left",
                va="top",
                fontsize=7.8,
                color="#64748b",
                fontweight="bold",
            )
            ax.text(
                orig_max,
                -0.05,
                orig_hi_s,
                transform=x_trans,
                ha="right",
                va="top",
                fontsize=7.8,
                color="#64748b",
                fontweight="bold",
            )

            # 1. Horizontal boxplot of the Round 1 top-ranked reduced range
            bstats = _extract_box_stats(t_upper, param)
            if bstats is not None:
                ref_min = bstats["ref_min"]
                ref_max = bstats["ref_max"]
                top_min = bstats["top_min"]
                top_max = bstats["top_max"]
                med = bstats["median"]

                min_vis_w = 0.028 * orig_span
                if ref_max > ref_min:
                    ax.plot([ref_min, ref_max], [0.0, 0.0], color="#334155", linewidth=1.35, zorder=2)
                    cap_h = 0.17
                    ax.plot([ref_min, ref_min], [-cap_h, cap_h], color="#334155", linewidth=1.35, zorder=2)
                    ax.plot([ref_max, ref_max], [-cap_h, cap_h], color="#334155", linewidth=1.35, zorder=2)

                box_h = 0.56
                if is_log:
                    log_span = max(1e-6, math.log10(orig_max) - math.log10(orig_min))
                    min_log_w = 0.028 * log_span
                    log_lo = math.log10(max(1e-12, top_min))
                    log_hi = math.log10(max(1e-12, top_max))
                    if (log_hi - log_lo) < min_log_w:
                        mid_log = 0.5 * (log_lo + log_hi)
                        draw_x = 10.0 ** (mid_log - 0.5 * min_log_w)
                        draw_w = (10.0 ** (mid_log + 0.5 * min_log_w)) - draw_x
                    else:
                        draw_x = top_min
                        draw_w = top_max - top_min
                else:
                    min_vis_w = 0.028 * orig_span
                    box_w = top_max - top_min
                    draw_x = (top_min - 0.5 * min_vis_w) if box_w < min_vis_w else top_min
                    draw_w = max(box_w, min_vis_w)
                rect = Rectangle(
                    (draw_x, -0.5 * box_h),
                    draw_w,
                    box_h,
                    facecolor="#cbd5e1",
                    alpha=0.55,
                    edgecolor="#1e293b",
                    linewidth=1.15,
                    zorder=3,
                )
                ax.add_patch(rect)
                ax.plot([med, med], [-0.5 * box_h, 0.5 * box_h], color="#0f172a", linewidth=1.9, zorder=4)

            # 2. Combined Round 1 + Round 2 attempt dots with Y-jitter on the shared colorscale
            pts = [
                (float(tr["params"][param]), tr["score_pct"], f"{tr['round']}|{tr['trial_id']}")
                for tr in trials_by_task.get(t_upper, [])
                if param in tr["params"] and tr["params"][param] is not None
            ]
            if pts:
                pts.sort(key=lambda p: p[1])
                xs = [p[0] for p in pts]
                ys = [_deterministic_jitter(f"{p[2]}|{param}", amplitude=0.22) for p in pts]
                cs = [p[1] for p in pts]
                ax.scatter(
                    xs,
                    ys,
                    c=cs,
                    cmap=score_cmap,
                    norm=shared_norm,
                    marker="o",
                    s=30 if len(pts) <= 45 else 22,
                    alpha=0.88,
                    edgecolors="none",
                    zorder=5,
                )

    # Single shared horizontal colorbar centered at the bottom with clean breathing room
    cax = fig.add_axes([0.34, 0.042, 0.50, 0.017])
    sm = cm.ScalarMappable(norm=shared_norm, cmap=score_cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal", extend=extend_mode)
    cbar.outline.set_linewidth(0.8)
    cbar.outline.set_edgecolor("#475569")
    cbar.ax.tick_params(labelsize=9.2, colors="#1e293b", length=3, pad=2)
    cbar.set_label(
        "OOF Validation Overall Score (%)",
        fontsize=10.2,
        fontweight="bold",
        color="#111827",
        labelpad=4,
    )

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=score_cmap(0.76),
            markeredgecolor="none",
            markersize=7.5,
            label="Attempts (R1 & R2)",
        ),
        Patch(
            facecolor="#cbd5e1",
            alpha=0.65,
            edgecolor="#1e293b",
            linewidth=1.1,
            label="R1 top-20% box + median",
        ),
        Line2D(
            [0],
            [0],
            color="#334155",
            linewidth=1.5,
            marker="|",
            markersize=8,
            label="R2 refined range (±10%)",
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.59, 0.946),
        ncol=3,
        fontsize=9.4,
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#e2e8f0",
        framealpha=0.96,
        columnspacing=1.3,
    )

    fig.suptitle(
        f"Hyperparameter Space Refinement by Task ({len(all_global_scores)} R1+R2 trials)",
        fontsize=12.4,
        fontweight="bold",
        color="#111827",
        x=0.59,
        y=0.983,
    )

    tmp_png = unique_tmp_path(dest_path, suffix_ext=".png")
    fig.savefig(tmp_png, dpi=165)
    os.replace(tmp_png, dest_path)
    return dest_path



