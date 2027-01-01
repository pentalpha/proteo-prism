#!/usr/bin/env python3
"""
Build an auto-encapsulated Proteo-PRISM CPU Model Release directory under `outputs/releases/`
conforming to the `AGENTS.md` Model Release and Output Format specifications.

Copies ONLY the minimal canonical Python files required for CPU inference from `bin/`
(zero duplicated source files in the repository, zero training or analysis scripts in
the release), together with:
  - `env/environment.yml` (Conda) & `env/requirements.txt` (pip, CPU PyTorch wheels)
  - `bin/predict.py`, `bin/pyboost_compact.py` + minimal `bin/proteo_prism/` inference modules
  - `models/interpro_autoencoder/` & `models/taxid_autoencoder/`
  - `models/plm/<plm_tag>/` (`esm2_150` for Proteo Prism Base; `ankh2_large` for Large)
  - `models/compact_models/` (`.pbz`) or `models/onnx_models/` (`.onnx`)
  - `refs/` (`best_poolings.json`, `best_extra_features.json`, `physic_features_bins.json`,
    `go-basic.obo`, compact `taxid_lineages.parquet`, and per-class `class_scores.tsv`)
  - `examples/` (`proteins.fasta`, `interproscan.tsv`, `interpro_terms.tsv`, `taxids.tsv`)
  - `README.md` (release quickstart) + `PROJECT_README.md` + `release_manifest.json`
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any

import numpy as np
import polars as pl

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True, write_through=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(line_buffering=True, write_through=True)

BIN_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BIN_DIR.parent
if str(BIN_DIR) not in sys.path:
    sys.path.insert(0, str(BIN_DIR))

from proteo_prism.gene_ontology import (
    create_ontology_dictionaries,
    create_ontology_dictionaries_full,
)
from proteo_prism.hierarchical_regularization import (
    _load_obo_cached,
    apply_hierarchical_method,
    build_ontology_dag_index,
    get_missing_ancestor_terms,
)
from proteo_prism.onnx_metamodel import convert_experiment_to_onnx
from proteo_prism.optimization_utils import evaluate_predictions_filtered
from proteo_prism.per_term_evaluation import (
    compute_per_column_metrics_matrix,
    resolve_class_scores_with_cluster_placeholders,
)
from proteo_prism.phase1_data import load_go_ia_dict
from proteo_prism.plm_cpu_runner import parse_fasta_header_id, resolve_plm_spec
from proteo_prism.prepared_datasets import (
    _build_matrices_from_expanded,
    _expand_ontology_annotations_once,
)

# Exact minimal list of canonical inference Python files copied verbatim from `bin/`
RELEASE_CANONICAL_BIN_FILES: tuple[str, ...] = (
    "predict.py",
    "pyboost_compact.py",
    "proteo_prism/__init__.py",
    "proteo_prism/inference_pipeline.py",
    "proteo_prism/plm_cpu_runner.py",
    "proteo_prism/physic_features.py",
    "proteo_prism/onnx_metamodel.py",
    "proteo_prism/hierarchical_regularization.py",
    "proteo_prism/multirel_regularization.py",
    "proteo_prism/context_autoencoders/__init__.py",
    "proteo_prism/context_autoencoders/autoencoder.py",
    "proteo_prism/context_autoencoders/onehot_encoder.py",
    "proteo_prism/context_autoencoders/interpro_parsing.py",
    "proteo_prism/context_autoencoders/inference.py",
)

RELEASE_LINE_PLMS: dict[str, tuple[str, str]] = {
    "base": ("Proteo Prism Base", "esm2_150"),
    "large": ("Proteo Prism Large", "ankh2_large"),
}

EXAMPLE_PROTEIN_IDS: tuple[str, ...] = ("P04637", "P38398", "Q97E66")

_METRIC_KEYS: tuple[str, ...] = (
    "OWA MCC", "OWA AUPRC", "OWA Fmax", "OWA Score",
    "CWA MCC", "CWA AUPRC", "CWA Fmax", "CWA Score",
    "Overall Score",
)


# ---------------------------------------------------------------------------
# Low-level utilities (top-level only, no nested helper definitions)
# ---------------------------------------------------------------------------


def _extract_array_col(df: pl.DataFrame, col_name: str) -> np.ndarray:
    s = df[col_name]
    if isinstance(s.dtype, pl.Array):
        return np.ascontiguousarray(s.to_numpy(), dtype=np.float32)
    return np.ascontiguousarray(np.stack(s.to_list()), dtype=np.float32)


def _mean_metric_dicts(dicts: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [d for d in dicts if d]
    if not valid:
        return {}
    if len(valid) == 1:
        return valid[0]
    out: dict[str, Any] = {}
    for k in _METRIC_KEYS:
        vals = [float(d[k]) for d in valid if d.get(k) is not None]
        out[k] = round(float(np.mean(vals)), 6) if vals else None
    return out


def _copy_or_link_file(src: Path, dst: Path, *, link_models: bool = False) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    if link_models:
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def _infer_task_from_cluster_id(cluster_id: str) -> str:
    low = cluster_id.lower()
    if low.startswith("mf"):
        return "MF"
    if low.startswith("bp"):
        return "BP"
    if low.startswith("cc"):
        return "CC"
    if low.startswith("deeploc"):
        return "DEEPLOC"
    raise ValueError(f"Cannot infer task from cluster_id={cluster_id!r}")


# ---------------------------------------------------------------------------
# Cluster selection & model packaging (PBZ / ONNX)
# ---------------------------------------------------------------------------


def _select_clusters_for_release(
    experiment_dir: Path,
    explicit_clusters: list[str] | None,
    max_clusters_per_task: int | None,
    tasks: list[str] | None,
) -> list[str]:
    if explicit_clusters:
        out: list[str] = []
        for raw in explicit_clusters:
            for tok in raw.split(","):
                if tok.strip():
                    out.append(tok.strip())
        return list(dict.fromkeys(out))

    models_dir = experiment_dir / "models"
    val_dir = experiment_dir / "validation_metrics"
    preds_dir = experiment_dir / "predictions"
    wanted_tasks = {t.upper() for t in tasks} if tasks else {"MF", "BP", "CC", "DEEPLOC"}

    by_task: dict[str, list[tuple[int, str]]] = {t: [] for t in sorted(wanted_tasks)}
    for c_dir in sorted(models_dir.iterdir(), key=lambda p: p.name):
        if not c_dir.is_dir():
            continue
        cid = c_dir.name
        prefix = "DEEPLOC" if "deeploc" in cid.lower() else cid.split("_")[0].upper()
        if prefix not in by_task:
            continue
        joblibs = list(c_dir.glob("fold_*.joblib"))
        if not joblibs:
            continue
        if (val_dir / f"{cid}_cluster_summary.json").is_file() and not (
            preds_dir / f"{cid}_test_preds.parquet"
        ).is_file():
            continue
        total_bytes = sum(f.stat().st_size for f in joblibs)
        fold_penalty = 0 if len(joblibs) >= 5 else 1
        by_task[prefix].append((fold_penalty * 10**15 + total_bytes, cid))

    selected: list[str] = []
    for t_name in ("MF", "BP", "CC", "DEEPLOC"):
        if t_name not in by_task or not by_task[t_name]:
            continue
        ranked = [cid for _, cid in sorted(by_task[t_name])]
        if max_clusters_per_task is not None and max_clusters_per_task > 0:
            non_tiny = [
                cid
                for sz, cid in sorted(by_task[t_name])
                if (sz % 10**15) >= 5 * 1024 * 1024
            ]
            pool = non_tiny if non_tiny else ranked
            selected.extend(pool[:max_clusters_per_task])
        else:
            selected.extend(sorted(ranked))
    if not selected:
        raise RuntimeError(f"No trained clusters found in {models_dir} for tasks {sorted(wanted_tasks)}")
    return selected


def _enrich_model_provenance_from_cluster_summaries(
    experiment_dir: Path,
    models_out_dir: Path,
    cluster_ids: list[str],
) -> None:
    val_dir = experiment_dir / "validation_metrics"
    for cid in cluster_ids:
        summary_p = val_dir / f"{cid}_cluster_summary.json"
        meta_p = models_out_dir / cid / "metadata.json"
        if not summary_p.is_file() or not meta_p.is_file():
            continue
        csum = json.loads(summary_p.read_text(encoding="utf-8"))
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        ts = csum.get("task_stats") or {}
        prov = meta.setdefault("training_provenance", {})
        if not prov.get("oof_validation_metrics") and ts.get("validation_oof"):
            prov["oof_validation_metrics"] = ts["validation_oof"]
        if not prov.get("test_ensemble_metrics") and ts.get("test_ensemble"):
            prov["test_ensemble_metrics"] = ts["test_ensemble"]
        meta_p.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _prepare_compact_models_for_release(
    experiment_dir: Path,
    compact_out: Path,
    selected_clusters: list[str],
    *,
    plm_tag: str,
    plm_hf_repo: str,
    data_dir: Path,
    obo_path: Path,
    precision: str = "float16",
    link_models: bool = False,
) -> dict[str, Any]:
    """Copy/link `.pbz` clusters into `<release_dir>/models/compact_models/` and write metadata."""
    from pyboost_compact import export_experiment_to_pbz, load_compact_fold

    compact_out.mkdir(parents=True, exist_ok=True)
    reuse_src = experiment_dir / "compact_models"

    missing = [
        cid for cid in selected_clusters
        if not (reuse_src / cid).is_dir() or not any((reuse_src / cid).glob("fold_*.pbz"))
    ]
    if missing:
        export_experiment_to_pbz(
            experiment_dir=experiment_dir,
            output_dir=reuse_src,
            clusters=missing,
            precision=precision,
            workers=max(1, min(16, os.cpu_count() or 4)),
            overwrite=False,
            verify=False,
        )

    exp_cfg_p = experiment_dir / "experiment_config.json"
    exp_cfg = json.loads(exp_cfg_p.read_text(encoding="utf-8")) if exp_cfg_p.is_file() else {}
    sig = exp_cfg.get("signature") or {}
    refs_dir = data_dir / "refs"
    best_poolings = (
        json.loads((refs_dir / "best_poolings.json").read_text(encoding="utf-8"))
        if (refs_dir / "best_poolings.json").is_file()
        else {"MF": ["parti", "std", "max"], "DEEPLOC": ["parti", "std", "max"], "CC": ["parti"], "BP": ["parti"]}
    )
    extra_by_task = sig.get("extra_features_by_task") or (
        json.loads((refs_dir / "best_extra_features.json").read_text(encoding="utf-8"))
        if (refs_dir / "best_extra_features.json").is_file()
        else {"MF": ["interpro", "taxid"], "BP": ["interpro", "taxid"], "CC": ["interpro", "taxid", "physic_core6_5bins"], "DEEPLOC": []}
    )
    ia_weights = load_go_ia_dict(data_dir / "go_ia.tsv") if (data_dir / "go_ia.tsv").is_file() else {}
    go_graph = _load_obo_cached(obo_path) if obo_path.is_file() else None
    go_names = (
        {str(nid): str(nd["name"]) for nid, nd in go_graph.nodes(data=True) if "name" in nd}
        if go_graph is not None else {}
    )

    val_dir = experiment_dir / "validation_metrics"
    manifest_clusters: list[dict[str, Any]] = []
    tasks_seen: set[str] = set()

    for cid in selected_clusters:
        src_c = reuse_src / cid
        dst_c = compact_out / cid
        if dst_c.exists():
            shutil.rmtree(dst_c)
        dst_c.mkdir(parents=True, exist_ok=True)

        pbz_files = sorted(src_c.glob("fold_*.pbz"))
        if not pbz_files:
            raise FileNotFoundError(f"No fold_*.pbz files found for cluster {cid} in {src_c}")

        for f in pbz_files:
            _copy_or_link_file(f, dst_c / f.name, link_models=link_models)
        for aux in ("targets.txt", "targets.tsv", "metadata.json"):
            if (src_c / aux).is_file():
                shutil.copy2(src_c / aux, dst_c / aux)

        task = _infer_task_from_cluster_id(cid)
        tasks_seen.add(task)

        if not (dst_c / "metadata.json").is_file():
            fold0 = load_compact_fold(dst_c / pbz_files[0].name)
            n_feats = fold0.n_features
            n_outputs = fold0.n_outputs
            del fold0

            target_labels: list[str] = []
            if (dst_c / "targets.txt").is_file():
                target_labels = [
                    ln.strip() for ln in (dst_c / "targets.txt").read_text(encoding="utf-8").splitlines()
                    if ln.strip()
                ]
            if not target_labels and (val_dir / f"{cid}_cluster_summary.json").is_file():
                csum = json.loads((val_dir / f"{cid}_cluster_summary.json").read_text(encoding="utf-8"))
                target_labels = list(csum.get("target_labels") or csum.get("targets") or [])
            if len(target_labels) != n_outputs:
                target_labels = [f"target_{i:03d}" for i in range(n_outputs)]

            if not (dst_c / "targets.txt").is_file():
                (dst_c / "targets.txt").write_text("\n".join(target_labels) + "\n", encoding="utf-8")

            if not (dst_c / "targets.tsv").is_file():
                lines = ["col_idx\ttarget_id\tname\tia_weight\tontology"]
                for i, tid in enumerate(target_labels):
                    lines.append(f"{i}\t{tid}\t{go_names.get(tid, '')}\t{ia_weights.get(tid, 1.0)}\t{task}")
                (dst_c / "targets.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")

            meta = {
                "cluster_id": cid,
                "task": task,
                "model_format": "pbz",
                "input_spec": {
                    "feature_dim": n_feats,
                    "plm_model": plm_hf_repo,
                    "plm_tag": plm_tag,
                    "poolings": list(best_poolings.get(task, ["parti"])),
                    "extra_features": list(extra_by_task.get(task, [])),
                },
                "output_spec": {
                    "n_targets": n_outputs,
                    "target_labels": target_labels,
                    "target_names": {tid: go_names.get(tid, "") for tid in target_labels},
                    "target_weights": [float(ia_weights.get(tid, 1.0)) for tid in target_labels],
                    "python_postprocess": {},
                },
                "ensemble": {
                    "format": "pbz",
                    "precision": precision,
                    "aggregation": "mean",
                    "members": [{"file": f.name, "fold": idx} for idx, f in enumerate(pbz_files)],
                },
                "training_provenance": {},
            }
            (dst_c / "metadata.json").write_text(
                json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )

        manifest_clusters.append({"cluster_id": cid, "relative_dir": cid, "task": task})

    manifest = {
        "model_format": "pbz",
        "precision": precision,
        "source_experiment": experiment_dir.name,
        "tasks": sorted(tasks_seen),
        "n_clusters": len(manifest_clusters),
        "clusters": manifest_clusters,
    }
    (compact_out / "experiment_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def _prepare_onnx_models_for_release(
    experiment_dir: Path,
    onnx_out: Path,
    selected_clusters: list[str],
    *,
    data_dir: Path,
    obo_path: Path,
) -> dict[str, Any]:
    """Reuse pre-exported ONNX clusters or convert from `.joblib` into `<release_dir>/models/onnx_models/`."""
    reuse_src = experiment_dir / "onnx_models"
    if (reuse_src / "experiment_manifest.json").is_file() and all(
        (reuse_src / cid / "metadata.json").is_file() for cid in selected_clusters
    ):
        onnx_out.mkdir(parents=True, exist_ok=True)
        for cid in selected_clusters:
            dst_c = onnx_out / cid
            if dst_c.exists():
                shutil.rmtree(dst_c)
            shutil.copytree(reuse_src / cid, dst_c)
        manifest = json.loads((reuse_src / "experiment_manifest.json").read_text(encoding="utf-8"))
        print(
            f"[4/6] Reused {len(selected_clusters)} pre-exported ONNX meta-model(s) from {reuse_src} -> {onnx_out}",
            flush=True,
        )
        return manifest

    _, manifest = convert_experiment_to_onnx(
        experiment_dir=experiment_dir,
        output_dir=onnx_out,
        data_dir=data_dir,
        obo_path=obo_path,
        clusters_filter=selected_clusters,
        verify=False,
        overwrite=False,
    )
    print(f"[4/6] Converted {len(selected_clusters)} ONNX cluster meta-model(s) -> {onnx_out}", flush=True)
    return manifest


# ---------------------------------------------------------------------------
# Class benchmark scores, env definitions, examples & README
# ---------------------------------------------------------------------------


def _compute_release_class_scores_tsv(
    experiment_dir: Path,
    models_dir: Path,
    cluster_ids: list[str],
    data_dir: Path,
    obo_path: Path,
    propagation_method: str,
    out_tsv_path: Path,
    min_positives: int = 5,
) -> pl.DataFrame:
    """
    Compute per-class `(overall_score, owa_score, cwa_score)` for all classes predicted
    by the release (including hierarchically propagated ancestor GO terms!) using the
    experiment's held-out Test predictions (with OOF Validation fallback on rare terms).
    """
    exp_cfg_p = experiment_dir / "experiment_config.json"
    stats_p = experiment_dir / "stats.json"
    cfg_obj = (
        json.loads(exp_cfg_p.read_text(encoding="utf-8"))
        if exp_cfg_p.is_file()
        else (json.loads(stats_p.read_text(encoding="utf-8")) if stats_p.is_file() else {})
    )
    split_name = str(cfg_obj.get("split_name", "protein_split-test_perc=0.08-splits=5-2026-12-03"))
    preds_dir = experiment_dir / "predictions"
    val_metrics_dir = experiment_dir / "validation_metrics"
    targets_root = PROJECT_ROOT / "outputs" / "prepared_targets" / split_name
    pddb2_dir = data_dir / "pddb2"
    ia_weights = load_go_ia_dict(data_dir / "go_ia.tsv") if (data_dir / "go_ia.tsv").is_file() else {}

    go_graph = _load_obo_cached(obo_path)
    go_names: dict[str, str] = {
        str(nid): str(ndata["name"])
        for nid, ndata in go_graph.nodes(data=True)
        if "name" in ndata
    }
    _, children_direct = create_ontology_dictionaries(str(obo_path))
    parents_full, children_full, _ = create_ontology_dictionaries_full(str(obo_path))

    clusters_by_task: dict[str, list[str]] = {}
    summary_test_by_cid: dict[str, dict[str, Any]] = {}
    summary_oof_by_cid: dict[str, dict[str, Any]] = {}
    term_names_by_code: dict[str, str] = dict(go_names)

    for cid in cluster_ids:
        meta = json.loads((models_dir / cid / "metadata.json").read_text(encoding="utf-8"))
        t_name = str(meta["task"]).upper()
        clusters_by_task.setdefault(t_name, []).append(cid)
        tnames = (meta.get("output_spec") or {}).get("target_names") or {}
        if isinstance(tnames, dict):
            for k, v in tnames.items():
                if v:
                    term_names_by_code[str(k)] = str(v)

        prov = meta.get("training_provenance") or {}
        te_s = prov.get("test_ensemble_metrics") or {}
        va_s = prov.get("oof_validation_metrics") or {}
        if (not te_s or not va_s) and (val_metrics_dir / f"{cid}_cluster_summary.json").is_file():
            ts = json.loads((val_metrics_dir / f"{cid}_cluster_summary.json").read_text(encoding="utf-8")).get("task_stats") or {}
            te_s = te_s or (ts.get("test_ensemble") or {})
            va_s = va_s or (ts.get("validation_oof") or {})
        summary_test_by_cid[cid] = dict(te_s)
        summary_oof_by_cid[cid] = dict(va_s)

    exp_class_scores_by_task: dict[str, dict[str, dict[str, Any]]] = {}
    exp_scores_tsv = experiment_dir / "class_test_scores.tsv"
    exp_scores_meta = experiment_dir / "class_test_scores_meta.json"
    if exp_scores_tsv.is_file() and exp_scores_meta.is_file():
        try:
            em = json.loads(exp_scores_meta.read_text(encoding="utf-8"))
            cids_by_t = em.get("completed_cids_by_task") or {}
            df_es = pl.read_csv(exp_scores_tsv, separator="\t")
            for t_name, task_cids in clusters_by_task.items():
                if (t_name == "DEEPLOC" or em.get("method") == propagation_method) and sorted(
                    task_cids
                ) == sorted(str(c) for c in cids_by_t.get(t_name, [])):
                    sub_es = df_es.filter(pl.col("task") == t_name)
                    exp_class_scores_by_task[t_name] = {
                        str(r["class_code"]): r for r in sub_es.iter_rows(named=True)
                    }
        except Exception:
            exp_class_scores_by_task = {}

    rows: list[dict[str, Any]] = []

    for task_name, task_cids in sorted(clusters_by_task.items()):
        modeled_terms: list[str] = []
        term_to_cid: dict[str, str] = {}
        cid_to_col_indices: dict[str, list[int]] = {cid: [] for cid in task_cids}
        test_ids_ref: list[str] | None = None
        test_blocks: list[np.ndarray] = []
        val_ids_ref: list[str] | None = None
        val_blocks: list[np.ndarray] = []
        can_eval_test = True
        can_eval_val = True

        for cid in task_cids:
            meta = json.loads((models_dir / cid / "metadata.json").read_text(encoding="utf-8"))
            c_terms = [str(x) for x in meta["output_spec"]["target_labels"]]
            keep_local_idx: list[int] = []
            for j, t_code in enumerate(c_terms):
                if t_code not in term_to_cid:
                    col_pos = len(modeled_terms)
                    term_to_cid[t_code] = cid
                    cid_to_col_indices[cid].append(col_pos)
                    modeled_terms.append(t_code)
                    keep_local_idx.append(j)
            if not keep_local_idx:
                continue

            te_pq = preds_dir / f"{cid}_test_preds.parquet"
            if te_pq.is_file() and can_eval_test:
                df_te = pl.read_parquet(te_pq, columns=["id", "ensemble_mean"])
                if df_te["ensemble_mean"].null_count() == 0:
                    if test_ids_ref is None:
                        test_ids_ref = df_te["id"].to_list()
                        test_mat = _extract_array_col(df_te, "ensemble_mean")[:, keep_local_idx]
                    else:
                        if df_te["id"].to_list() != test_ids_ref:
                            idx_m = {pid: i for i, pid in enumerate(df_te["id"].to_list())}
                            order = [idx_m[pid] for pid in test_ids_ref]
                            test_mat = _extract_array_col(df_te, "ensemble_mean")[order][:, keep_local_idx]
                        else:
                            test_mat = _extract_array_col(df_te, "ensemble_mean")[:, keep_local_idx]
                    test_blocks.append(test_mat)
                else:
                    can_eval_test = False
            else:
                can_eval_test = False

            va_pq = preds_dir / f"{cid}_val_preds.parquet"
            if va_pq.is_file() and can_eval_val:
                df_va = pl.read_parquet(va_pq, columns=["id", "oof_pred"]).filter(pl.col("oof_pred").is_not_null())
                if df_va.height > 0:
                    df_va = df_va.sort("id")
                    if val_ids_ref is None:
                        val_ids_ref = df_va["id"].to_list()
                        val_mat = _extract_array_col(df_va, "oof_pred")[:, keep_local_idx]
                    elif df_va["id"].to_list() == val_ids_ref:
                        val_mat = _extract_array_col(df_va, "oof_pred")[:, keep_local_idx]
                    else:
                        can_eval_val = False
                        continue
                    val_blocks.append(val_mat)
                else:
                    can_eval_val = False
            else:
                can_eval_val = False

        if task_name in ("MF", "BP", "CC") and propagation_method != "raw":
            extra_ancestors = get_missing_ancestor_terms(obo_path, task_name, modeled_terms)
            all_terms = [*modeled_terms, *extra_ancestors]
            obs_mask = np.zeros(len(all_terms), dtype=bool)
            obs_mask[: len(modeled_terms)] = True
            dag = build_ontology_dag_index(obo_path, task_name, all_terms)
        else:
            extra_ancestors = []
            all_terms = list(modeled_terms)
            obs_mask = None
            dag = None

        all_weights = (
            np.ones(len(all_terms), dtype=np.float64)
            if task_name == "DEEPLOC"
            else np.array([float(ia_weights.get(t, 1.0)) for t in all_terms], dtype=np.float64)
        )

        test_metrics_by_term: dict[str, dict[str, Any]] = {}
        val_metrics_by_term: dict[str, dict[str, Any]] = {}
        cluster_test_eval: dict[str, dict[str, Any]] = {cid: dict(summary_test_by_cid.get(cid, {})) for cid in task_cids}
        cluster_oof_eval: dict[str, dict[str, Any]] = {cid: dict(summary_oof_by_cid.get(cid, {})) for cid in task_cids}

        calib_method = "pure_minmax_triple" if propagation_method == "stage2_integrative" else propagation_method
        if can_eval_test and test_ids_ref and test_blocks:
            y_te_raw = np.hstack(test_blocks)
            if extra_ancestors:
                y_te_in = np.hstack([y_te_raw, np.zeros((len(test_ids_ref), len(extra_ancestors)), dtype=np.float32)])
                y_te_prop = apply_hierarchical_method(y_te_in, calib_method, dag, observed_mask=obs_mask)
            elif dag is not None and calib_method != "raw":
                y_te_prop = apply_hierarchical_method(y_te_raw, calib_method, dag)
            else:
                y_te_prop = y_te_raw

            y_cwa_eval: np.ndarray | None = None
            y_owa_eval: np.ndarray | None = None
            y_pred_eval = y_te_prop
            if task_name == "DEEPLOC":
                dl_te_pq = targets_root / "deeploc" / "test_targets.parquet"
                if dl_te_pq.is_file():
                    df_dt = pl.read_parquet(dl_te_pq, columns=["id", "y_cwa", "y_owa"])
                    idx_m = {pid: i for i, pid in enumerate(df_dt["id"].to_list())}
                    ord_i = [idx_m[pid] for pid in test_ids_ref]
                    y_cwa_full = _extract_array_col(df_dt, "y_cwa")[ord_i]
                    y_owa_full = _extract_array_col(df_dt, "y_owa")[ord_i]
                    in_dl = ~np.isnan(y_owa_full).all(axis=1)
                    y_pred_eval = y_te_prop[in_dl]
                    y_cwa_eval = y_cwa_full[in_dl]
                    y_owa_eval = y_owa_full[in_dl]
            else:
                exp_ann = _expand_ontology_annotations_once(
                    ont_lower=task_name.lower(),
                    target_protein_ids=test_ids_ref,
                    pddb2_dir=pddb2_dir,
                    parents_dict_full=parents_full,
                    children_dict_full=children_full,
                    children_dict_direct=children_direct,
                )
                y_cwa_eval, y_owa_eval, _ = _build_matrices_from_expanded(
                    ordered_ids=test_ids_ref,
                    goids=all_terms,
                    expanded_by_prot=exp_ann,
                    soft_cfg={},
                )

            if y_cwa_eval is not None and y_owa_eval is not None:
                res_te = compute_per_column_metrics_matrix(
                    y_pred_eval, all_terms, y_cwa_eval, y_owa_eval, ia_weights, min_positives=min_positives
                )
                test_metrics_by_term = {d["term"]: d for d in res_te}
                for cid in task_cids:
                    c_idx = cid_to_col_indices[cid]
                    if not c_idx:
                        continue
                    c_eval = evaluate_predictions_filtered(
                        y_pred=y_pred_eval[:, c_idx],
                        labels=[all_terms[i] for i in c_idx],
                        y_eval_cafa=y_cwa_eval[:, c_idx],
                        y_eval_owa=y_owa_eval[:, c_idx],
                        weights=all_weights[c_idx],
                        is_deeploc=(task_name == "DEEPLOC"),
                        min_positives=min_positives,
                        normalize_go=False,
                    )
                    if c_eval.get("OWA Score") is not None and c_eval.get("CWA Score") is not None:
                        cluster_test_eval[cid] = c_eval

        needs_val_fallback = any(
            (test_metrics_by_term.get(t) or {}).get("CWA Score") is None
            for t in all_terms
        )
        if needs_val_fallback and can_eval_val and val_ids_ref and val_blocks:
            y_va_raw = np.hstack(val_blocks)
            if extra_ancestors:
                y_va_in = np.hstack([y_va_raw, np.zeros((len(val_ids_ref), len(extra_ancestors)), dtype=np.float32)])
                y_va_prop = apply_hierarchical_method(y_va_in, calib_method, dag, observed_mask=obs_mask)
            elif dag is not None and calib_method != "raw":
                y_va_prop = apply_hierarchical_method(y_va_raw, calib_method, dag)
            else:
                y_va_prop = y_va_raw

            y_cwa_v_eval: np.ndarray | None = None
            y_owa_v_eval: np.ndarray | None = None
            y_pred_v_eval = y_va_prop
            if task_name == "DEEPLOC":
                dl_dir = targets_root / "deeploc"
                fold_pqs = sorted(dl_dir.glob("fold_*_val_targets.parquet"))
                if fold_pqs:
                    df_dv = pl.concat([pl.read_parquet(p, columns=["id", "y_cwa", "y_owa"]) for p in fold_pqs]).sort("id")
                    if df_dv["id"].to_list() == val_ids_ref:
                        y_cwa_vf = _extract_array_col(df_dv, "y_cwa")
                        y_owa_vf = _extract_array_col(df_dv, "y_owa")
                        in_dl_v = ~np.isnan(y_owa_vf).all(axis=1)
                        y_pred_v_eval = y_va_prop[in_dl_v]
                        y_cwa_v_eval = y_cwa_vf[in_dl_v]
                        y_owa_v_eval = y_owa_vf[in_dl_v]
            else:
                exp_ann_v = _expand_ontology_annotations_once(
                    ont_lower=task_name.lower(),
                    target_protein_ids=val_ids_ref,
                    pddb2_dir=pddb2_dir,
                    parents_dict_full=parents_full,
                    children_dict_full=children_full,
                    children_dict_direct=children_direct,
                )
                y_cwa_v_eval, y_owa_v_eval, _ = _build_matrices_from_expanded(
                    ordered_ids=val_ids_ref,
                    goids=all_terms,
                    expanded_by_prot=exp_ann_v,
                    soft_cfg={},
                )

            if y_cwa_v_eval is not None and y_owa_v_eval is not None:
                res_va = compute_per_column_metrics_matrix(
                    y_pred_v_eval, all_terms, y_cwa_v_eval, y_owa_v_eval, ia_weights, min_positives=min_positives
                )
                val_metrics_by_term = {d["term"]: d for d in res_va}
                for cid in task_cids:
                    c_idx = cid_to_col_indices[cid]
                    if not c_idx:
                        continue
                    c_eval_v = evaluate_predictions_filtered(
                        y_pred=y_pred_v_eval[:, c_idx],
                        labels=[all_terms[i] for i in c_idx],
                        y_eval_cafa=y_cwa_v_eval[:, c_idx],
                        y_eval_owa=y_owa_v_eval[:, c_idx],
                        weights=all_weights[c_idx],
                        is_deeploc=(task_name == "DEEPLOC"),
                        min_positives=min_positives,
                        normalize_go=False,
                    )
                    if c_eval_v.get("OWA Score") is not None and c_eval_v.get("CWA Score") is not None:
                        cluster_oof_eval[cid] = c_eval_v

        modeled_set = set(modeled_terms)
        n_modeled = len(modeled_terms)
        precomputed_t_scores = exp_class_scores_by_task.get(task_name) or {}
        for idx_term, t_code in enumerate(all_terms):
            if t_code in modeled_set and t_code in precomputed_t_scores:
                pre_r = precomputed_t_scores[t_code]
                rows.append(
                    {
                        "class_code": t_code,
                        "task": task_name,
                        "class_name": term_names_by_code.get(t_code, t_code),
                        "is_modeled": True,
                        "overall_score": float(pre_r["class_overall_score"]),
                        "owa_score": float(pre_r["class_owa_score"]),
                        "cwa_score": float(pre_r["class_cwa_score"]),
                    }
                )
                continue

            if t_code in modeled_set:
                contrib_cids = [term_to_cid[t_code]]
            elif dag is not None:
                desc_modeled = [all_terms[ch] for ch in dag.children_by_idx[idx_term] if ch < n_modeled]
                contrib_cids = sorted({term_to_cid[d] for d in desc_modeled}) or list(task_cids)
            else:
                contrib_cids = list(task_cids)

            cl_te_m = _mean_metric_dicts([cluster_test_eval.get(c, {}) for c in contrib_cids])
            cl_va_m = _mean_metric_dicts([cluster_oof_eval.get(c, {}) for c in contrib_cids])

            resolved = resolve_class_scores_with_cluster_placeholders(
                raw_test_col=test_metrics_by_term.get(t_code),
                raw_oof_col=val_metrics_by_term.get(t_code),
                cluster_test_metrics=cl_te_m,
                cluster_oof_metrics=cl_va_m,
            )

            rows.append(
                {
                    "class_code": t_code,
                    "task": task_name,
                    "class_name": term_names_by_code.get(t_code, t_code),
                    "is_modeled": t_code in modeled_set,
                    "overall_score": resolved["Overall Score"],
                    "owa_score": resolved["OWA Score"],
                    "cwa_score": resolved["CWA Score"],
                }
            )

    df_scores = pl.DataFrame(rows)
    out_tsv_path.parent.mkdir(parents=True, exist_ok=True)
    df_scores.write_csv(out_tsv_path, separator="\t", null_value="NA")
    return df_scores


def _write_env_definitions(env_out_dir: Path, cpu_env_prefix: Path) -> None:
    """
    Generate clean, portable `env/environment.yml` (Conda) and `env/requirements.txt` (pip)
    from the target CPU environment (`/home/pdaasobrinho/.conda/envs/pprism_cpu`).
    """
    env_out_dir.mkdir(parents=True, exist_ok=True)
    pip_bin = cpu_env_prefix / "bin" / "pip"
    py_bin = cpu_env_prefix / "bin" / "python"

    py_ver = "3.12"
    if py_bin.is_file():
        res_v = subprocess.run(
            [str(py_bin), "-c", "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )
        py_ver = res_v.stdout.strip()

    frozen_lines: list[str] = []
    if pip_bin.is_file():
        res_p = subprocess.run(
            [str(pip_bin), "list", "--format=freeze"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )
        for ln in res_p.stdout.splitlines():
            s = ln.strip()
            if not s or s.startswith(("pip==", "setuptools==", "wheel==")):
                continue
            s_clean = re.sub(r"\+cpu$", "", s)
            frozen_lines.append(s_clean)

    req_txt = (
        "# Proteo-PRISM CPU Inference pip environment (exported from `pprism_cpu`)\n"
        "# Recommended Python version: " + py_ver + "\n"
        "--extra-index-url https://download.pytorch.org/whl/cpu\n\n"
        + "\n".join(frozen_lines)
        + "\n"
    )
    (env_out_dir / "requirements.txt").write_text(req_txt, encoding="utf-8")

    pip_yaml_block = "\n".join(
        ["      - --extra-index-url https://download.pytorch.org/whl/cpu"]
        + [f"      - {pkg}" for pkg in frozen_lines]
    )
    env_yml = (
        "# Proteo-PRISM CPU Inference Conda environment (exported from `pprism_cpu`)\n"
        "name: pprism_cpu\n"
        "channels:\n"
        "  - conda-forge\n"
        "  - defaults\n"
        "dependencies:\n"
        f"  - python={py_ver}\n"
        "  - pip\n"
        "  - pip:\n"
        f"{pip_yaml_block}\n"
    )
    (env_out_dir / "environment.yml").write_text(env_yml, encoding="utf-8")


def _write_small_input_examples(examples_dir: Path, data_dir: Path) -> None:
    examples_dir.mkdir(parents=True, exist_ok=True)
    pddb2_dir = data_dir / "pddb2"
    sprot_gz = pddb2_dir / "uniprot_sprot.fasta.gz"
    ipr_tsv = pddb2_dir / "interpro.tsv"
    tax_tsv = pddb2_dir / "taxid.tsv"

    target_set = set(EXAMPLE_PROTEIN_IDS)
    found_fasta: dict[str, tuple[str, str]] = {}
    cur_id: str | None = None
    cur_hdr = ""
    keep = False
    seq_buf: list[str] = []

    with gzip.open(sprot_gz, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith(">"):
                if cur_id is not None and keep:
                    found_fasta[cur_id] = (cur_hdr, "".join(seq_buf))
                    if len(found_fasta) >= len(target_set):
                        break
                cur_id = parse_fasta_header_id(line, parse_uniprot_pipe=True)
                cur_hdr = line.rstrip("\n")
                keep = cur_id in target_set and cur_id not in found_fasta
                seq_buf = []
            elif keep:
                s = line.strip()
                if s:
                    seq_buf.append(s)
        else:
            if cur_id is not None and keep:
                found_fasta[cur_id] = (cur_hdr, "".join(seq_buf))

    fasta_lines: list[str] = []
    for pid in EXAMPLE_PROTEIN_IDS:
        hdr, seq = found_fasta[pid]
        fasta_lines.append(hdr)
        for start in range(0, len(seq), 60):
            fasta_lines.append(seq[start : start + 60])
    (examples_dir / "proteins.fasta").write_text("\n".join(fasta_lines) + "\n", encoding="utf-8")

    df_ipr = (
        pl.scan_csv(ipr_tsv, separator="\t", infer_schema_length=0, quote_char=None)
        .filter(pl.col("ids").is_in(list(EXAMPLE_PROTEIN_IDS)))
        .collect()
    )
    df_ipr.write_csv(examples_dir / "interpro_terms.tsv", separator="\t")

    raw_lines: list[str] = []
    for pid, terms_s in zip(df_ipr["ids"].to_list(), df_ipr["terms"].to_list()):
        seq_len_s = str(len(found_fasta[pid][1]))
        for idx_t, ipr_id in enumerate((terms_s or "").split(";")):
            ipr_id = ipr_id.strip()
            if not ipr_id:
                continue
            raw_lines.append(
                "\t".join(
                    [
                        pid, "md5example", seq_len_s, "Pfam", f"PF{idx_t:05d}",
                        "Example signature", "1", "100", "1.0E-20", "T",
                        "28-12-2026", ipr_id, f"InterPro {ipr_id}", "-", "-",
                    ]
                )
            )
    (examples_dir / "interproscan.tsv").write_text("\n".join(raw_lines) + "\n", encoding="utf-8")

    df_tax = (
        pl.scan_csv(tax_tsv, separator="\t", infer_schema_length=0, quote_char=None)
        .filter(pl.col("uniprot_id").is_in(list(EXAMPLE_PROTEIN_IDS)))
        .select([pl.col("uniprot_id").alias("id"), pl.col("taxid")])
        .collect()
    )
    df_tax.write_csv(examples_dir / "taxids.tsv", separator="\t")


def _write_release_readme(
    release_dir: Path,
    release_title: str,
    release_name: str,
    plm_tag: str,
    cluster_ids: list[str],
    repo_readme_path: Path,
    *,
    model_format: str = "onnx",
    models_subdir: str = "models/onnx_models",
) -> None:
    """
    Write `<release_dir>/README.md` with self-contained setup & `bin/predict.py`
    instructions, and copy the repository `README.md` into `PROJECT_README.md`.
    """
    if repo_readme_path.is_file():
        shutil.copy2(repo_readme_path, release_dir / "PROJECT_README.md")

    fmt_desc = (
        "Compact `.pbz` (float16 + zstd) Py-Boost cluster meta-models"
        if model_format == "pbz"
        else "Converted ONNX cluster meta-models"
    )
    cluster_preview = (
        f"{len(cluster_ids)} clusters"
        if len(cluster_ids) > 12
        else ", ".join(cluster_ids)
    )

    readme_md = f"""# {release_title} (`{release_name}`)

Self-contained CPU inference release of **Proteo-PRISM** for automated protein function prediction across Gene Ontology (**MF**, **BP**, **CC**) and **DeepLoc** subcellular localization.

## Contents

- `bin/predict.py` — Central CPU preprocessing, model prediction, and GO hierarchical propagation CLI
- `bin/pyboost_compact.py` — Compact `.pbz` fold loader and CPU inference engine
- `bin/proteo_prism/` — Minimal inference-only Python modules (no training or analysis code)
- `env/environment.yml` & `env/requirements.txt` — Conda and pip CPU environment definitions (`pprism_cpu`)
- `models/plm/{plm_tag}/` — Bundled Protein Language Model encoder
- `models/interpro_autoencoder/` & `models/taxid_autoencoder/` — Biological context autoencoders
- `{models_subdir}/` — {fmt_desc} (`{cluster_preview}`)
- `refs/` — Frozen physicochemical quantile bin edges (`physic_features_bins.json`), GO DAG (`go-basic.obo`), Taxallnomy lineage lookup (`taxid_lineages.parquet`), feature configs (`best_poolings.json`, `best_extra_features.json`), and per-class benchmark scores (`class_scores.tsv`)
- `examples/` — Small example inputs (`proteins.fasta`, `interproscan.tsv`, `interpro_terms.tsv`, `taxids.tsv`)

## 1. Environment Setup (CPU)

Using **Conda**:
```bash
conda env create -f env/environment.yml
conda activate pprism_cpu
```

Or using **pip** (`Python 3.12+`):
```bash
python3 -m venv pprism_cpu
source pprism_cpu/bin/activate
pip install -r env/requirements.txt
```

## 2. Quickstart Prediction

Run `bin/predict.py` directly from the release directory (bundled models and reference configs are detected automatically):

```bash
python bin/predict.py \\
    --fasta examples/proteins.fasta \\
    --interpro-input examples/interproscan.tsv \\
    --taxid-input examples/taxids.tsv \\
    --output-dir examples_output \\
    --local-files-only
```

Filter the output TSV by minimum class **Overall Score** (e.g. `>= 0.60`):

```bash
python bin/predict.py \\
    --fasta examples/proteins.fasta \\
    --interpro-input examples/interproscan.tsv \\
    --taxid-input examples/taxids.tsv \\
    --output-dir examples_output \\
    --min-overall-score 0.60 \\
    --local-files-only
```

## 3. Output Format

### `<output-dir>/predictions.tsv` (8-Column Tab-Separated Table)

| Col | Column Name | Description |
|---:|---|---|
| 1 | `protein_id` | Protein ID from FASTA |
| 2 | `prediction_score` | Normalized prediction score (`0.0–1.0`, hierarchically propagated for GO) |
| 3 | `task` | Task name (`MF`, `BP`, `CC`, `DEEPLOC`) |
| 4 | `class_code` | GO term code (`GO:XXXXXXX`) or DeepLoc location code |
| 5 | `class_name` | Full GO term name or DeepLoc location name |
| 6 | `class_overall_score` | Benchmark Overall Score of the predicted class (`0.0–1.0`) |
| 7 | `class_owa_score` | Benchmark OWA Score of the predicted class (`0.0–1.0`, using cluster OWA placeholder when class-level OWA lacks explicit negative annotations) |
| 8 | `class_cwa_score` | Benchmark CWA Score of the predicted class (`0.0–1.0`) |

### Additional Outputs
- `<output-dir>/predictions/<TASK>_predictions.parquet` — Full wide Float32 score matrix per task (`MF`, `BP`, `CC`, `DEEPLOC`)
- `<output-dir>/features/*.parquet` — Preprocessed PLM poolings, autoencoder embeddings, and physicochemical features (reused automatically on subsequent runs)
- `<output-dir>/inference_summary.json` — Run metadata, counts, and timing
"""
    (release_dir / "README.md").write_text(readme_md, encoding="utf-8")


# ---------------------------------------------------------------------------
# Main release orchestrator
# ---------------------------------------------------------------------------


def build_model_release(
    experiment_dir: Path,
    release_dir: Path,
    *,
    release_line: str = "base",
    plm_model_override: str | None = None,
    clusters: list[str] | None = None,
    max_clusters_per_task: int | None = None,
    tasks: list[str] | None = None,
    data_dir: Path = PROJECT_ROOT / "data",
    plm_models_dir: Path = PROJECT_ROOT / "data" / "plm_models",
    interpro_model_dir: Path = PROJECT_ROOT / "models" / "interpro_autoencoder",
    taxid_model_dir: Path = PROJECT_ROOT / "models" / "taxid_autoencoder",
    cpu_env_prefix: Path = Path("/home/pdaasobrinho/.conda/envs/pprism_cpu"),
    propagation_method: str = "pure_minmax_triple",
    model_format: str = "onnx",
    compact_precision: str = "float16",
    link_models: bool = False,
    overwrite: bool = False,
) -> Path:
    t0 = time.time()
    experiment_dir = Path(experiment_dir).resolve()
    release_dir = Path(release_dir).resolve()

    if release_dir.exists():
        if not overwrite:
            raise FileExistsError(f"Release directory already exists: {release_dir} (pass --overwrite)")
        shutil.rmtree(release_dir)
    release_dir.mkdir(parents=True, exist_ok=True)

    release_title, default_plm = RELEASE_LINE_PLMS[release_line]
    plm_spec = resolve_plm_spec(plm_model_override or default_plm)
    plm_tag = plm_spec.plm_tag

    selected_clusters = _select_clusters_for_release(
        experiment_dir=experiment_dir,
        explicit_clusters=clusters,
        max_clusters_per_task=max_clusters_per_task,
        tasks=tasks,
    )
    print(f"=== Building {release_title} Release -> {release_dir} ===", flush=True)
    print(f"  Source experiment : {experiment_dir.name}", flush=True)
    print(f"  PLM encoder       : {plm_tag} ({plm_spec.hf_repo_id})", flush=True)
    print(f"  Model format      : {model_format}", flush=True)
    print(f"  Selected clusters : {len(selected_clusters)} total", flush=True)

    # 1. Copy minimal canonical inference Python files from `bin/`
    rel_bin = release_dir / "bin"
    for rel_path in RELEASE_CANONICAL_BIN_FILES:
        src_f = BIN_DIR / rel_path
        if not src_f.is_file():
            raise FileNotFoundError(f"Required canonical inference file missing: {src_f}")
        dst_f = rel_bin / rel_path
        dst_f.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_f, dst_f)
    os.chmod(rel_bin / "predict.py", 0o755)
    print(f"[1/6] Copied {len(RELEASE_CANONICAL_BIN_FILES)} canonical inference files -> {rel_bin}", flush=True)

    # 2. Export Conda & pip environment definitions from `pprism_cpu`
    _write_env_definitions(release_dir / "env", cpu_env_prefix=cpu_env_prefix)
    print(f"[2/6] Wrote Conda & pip environment specs -> {release_dir / 'env'}", flush=True)

    # 3. Copy autoencoder models & PLM encoder
    rel_models = release_dir / "models"
    for ae_name, src_ae in (("interpro_autoencoder", interpro_model_dir), ("taxid_autoencoder", taxid_model_dir)):
        dst_ae = rel_models / ae_name
        dst_ae.mkdir(parents=True, exist_ok=True)
        for fn in ("model.pth", "metadata.json", "metadata.pkl"):
            if (src_ae / fn).is_file():
                shutil.copy2(src_ae / fn, dst_ae / fn)

    src_plm_dir = Path(plm_models_dir) / plm_tag
    if not src_plm_dir.is_dir():
        raise FileNotFoundError(f"Local PLM directory not found: {src_plm_dir}")
    dst_plm_dir = rel_models / "plm" / plm_tag
    dst_plm_dir.mkdir(parents=True, exist_ok=True)
    for item in sorted(src_plm_dir.iterdir()):
        if item.is_file() and not item.name.startswith("."):
            shutil.copy2(item, dst_plm_dir / item.name)
    print(f"[3/6] Copied InterPro/TaxID autoencoders and PLM '{plm_tag}' -> {rel_models}", flush=True)

    # 4. Prepare compact `.pbz` or `.onnx` cluster models in `<release_dir>/models/`
    obo_src = data_dir / "go-basic.obo"
    go_full_obo_src = data_dir / "go.obo"

    if model_format == "pbz":
        models_out = rel_models / "compact_models"
        models_manifest = _prepare_compact_models_for_release(
            experiment_dir=experiment_dir,
            compact_out=models_out,
            selected_clusters=selected_clusters,
            plm_tag=plm_tag,
            plm_hf_repo=plm_spec.hf_repo_id,
            data_dir=data_dir,
            obo_path=obo_src,
            precision=compact_precision,
            link_models=link_models,
        )
        mode_lbl = "hardlinked" if link_models else "copied"
        print(
            f"[4/6] Prepared {len(selected_clusters)} compact `.pbz` cluster(s) ({mode_lbl}) -> {models_out}",
            flush=True,
        )
    else:
        models_out = rel_models / "onnx_models"
        models_manifest = _prepare_onnx_models_for_release(
            experiment_dir=experiment_dir,
            onnx_out=models_out,
            selected_clusters=selected_clusters,
            data_dir=data_dir,
            obo_path=obo_src,
        )

    _enrich_model_provenance_from_cluster_summaries(experiment_dir, models_out, selected_clusters)

    # 5. Copy reference configs (`refs/`), build compact `taxid_lineages.parquet`, and compute `class_scores.tsv`
    rel_refs = release_dir / "refs"
    rel_refs.mkdir(parents=True, exist_ok=True)
    for ref_json in ("best_poolings.json", "best_extra_features.json", "physic_features_bins.json"):
        src_rj = data_dir / "refs" / ref_json
        if src_rj.is_file():
            shutil.copy2(src_rj, rel_refs / ref_json)
    shutil.copy2(obo_src, rel_refs / "go-basic.obo")
    if go_full_obo_src.is_file():
        shutil.copy2(go_full_obo_src, rel_refs / "go.obo")

    tax_src_tsv = data_dir / "pddb2" / "taxid.tsv"
    if tax_src_tsv.is_file():
        (
            pl.scan_csv(tax_src_tsv, separator="\t", infer_schema_length=0, quote_char=None)
            .select([pl.col("taxid").cast(pl.String), pl.col("lineage").cast(pl.String)])
            .unique(subset=["taxid"], keep="first")
            .sort("taxid")
            .collect()
            .write_parquet(rel_refs / "taxid_lineages.parquet", compression="zstd")
        )

    df_class_scores = _compute_release_class_scores_tsv(
        experiment_dir=experiment_dir,
        models_dir=models_out,
        cluster_ids=selected_clusters,
        data_dir=data_dir,
        obo_path=obo_src,
        propagation_method=propagation_method,
        out_tsv_path=rel_refs / "class_scores.tsv",
    )
    print(
        f"[5/6] Packaged reference configs & computed per-class benchmark scores for "
        f"{df_class_scores.height:,} predicted classes -> {rel_refs / 'class_scores.tsv'}",
        flush=True,
    )

    # 6. Write small input examples, README instructions, and `release_manifest.json`
    models_subdir = f"models/{models_out.name}"
    _write_small_input_examples(release_dir / "examples", data_dir=data_dir)
    _write_release_readme(
        release_dir=release_dir,
        release_title=release_title,
        release_name=release_dir.name,
        plm_tag=plm_tag,
        cluster_ids=selected_clusters,
        repo_readme_path=PROJECT_ROOT / "README.md",
        model_format=model_format,
        models_subdir=models_subdir,
    )

    manifest = {
        "release_name": release_dir.name,
        "release_line": release_line,
        "release_title": release_title,
        "model_format": model_format,
        "models_subdir": models_subdir,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_experiment": experiment_dir.name,
        "plm_tag": plm_tag,
        "plm_hf_repo": plm_spec.hf_repo_id,
        "default_propagation_method": propagation_method,
        "n_clusters": len(selected_clusters),
        "clusters": selected_clusters,
        "tasks": models_manifest["tasks"],
        "n_scored_classes": int(df_class_scores.height),
        "canonical_bin_files": list(RELEASE_CANONICAL_BIN_FILES),
        "entrypoint": "bin/predict.py",
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (release_dir / "release_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"[6/6] Release complete in {manifest['elapsed_sec']}s -> {release_dir}",
        flush=True,
    )
    return release_dir


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build an auto-encapsulated Proteo-PRISM Model Release directory under `outputs/releases/`.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--experiment-dir", type=Path, required=True, help="Source trained experiment directory")
    parser.add_argument("--release-name", type=str, required=True, help="Release folder name created inside `--releases-root`")
    parser.add_argument("--releases-root", type=Path, default=PROJECT_ROOT / "outputs" / "releases", help="Root folder for releases")
    parser.add_argument("--release-line", choices=["base", "large"], default="base", help="'base' (ESM2 150M) or 'large' (Ankh2-Large)")
    parser.add_argument("--plm-model", type=str, default=None, help="Optional explicit PLM tag override")
    parser.add_argument("--clusters", nargs="+", default=None, help="Explicit cluster IDs to include")
    parser.add_argument("--max-clusters-per-task", type=int, default=None, help="Cap clusters per task (e.g. `1` for a 1-model-per-task test release)")
    parser.add_argument("--tasks", nargs="+", choices=["MF", "BP", "CC", "DEEPLOC"], default=None, help="Optional task subset")
    parser.add_argument("--propagation-method", type=str, default="stage2_integrative", help="Default GO propagation method packaged in release (`stage2_integrative` or `pure_minmax_triple`)")
    parser.add_argument("--cpu-env-prefix", type=Path, default=Path("/home/pdaasobrinho/.conda/envs/pprism_cpu"), help="Path to CPU Conda environment used to export environment.yml & requirements.txt")
    parser.add_argument(
        "--model-format",
        choices=["onnx", "pbz"],
        default="onnx",
        help="Model format packaged in the release (`onnx` or compact `pbz`)",
    )
    parser.add_argument(
        "--compact-precision",
        choices=["float16", "float32", "int8"],
        default="float16",
        help="Precision used when exporting missing `.pbz` clusters",
    )
    parser.add_argument(
        "--link-models",
        action="store_true",
        help="Hardlink `.pbz` files instead of copying (saves disk space on the same filesystem)",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite release directory if it already exists")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    args = parse_args(argv)
    target_dir = Path(args.releases_root) / args.release_name
    return build_model_release(
        experiment_dir=args.experiment_dir,
        release_dir=target_dir,
        release_line=args.release_line,
        plm_model_override=args.plm_model,
        clusters=args.clusters,
        max_clusters_per_task=args.max_clusters_per_task,
        tasks=args.tasks,
        cpu_env_prefix=args.cpu_env_prefix,
        propagation_method=args.propagation_method,
        model_format=args.model_format,
        compact_precision=args.compact_precision,
        link_models=args.link_models,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()