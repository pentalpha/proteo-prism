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

    df = pl.DataFrame(rows)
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

