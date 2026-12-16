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
import socket
import subprocess
import sys
import threading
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


def _unique_tmp_path(path: Path, suffix_ext: str = "") -> Path:
    host = socket.gethostname().split(".")[0]
    tag = f"{host}.{os.getpid()}.{threading.get_ident()}"
    if suffix_ext:
        return path.with_name(f".{path.stem}.{tag}.tmp{suffix_ext}")
    return path.with_name(f".{path.name}.{tag}.tmp")


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _unique_tmp_path(path, suffix_ext=".json")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_parquet(path: Path, df: pl.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _unique_tmp_path(path, suffix_ext=".parquet")
    df.write_parquet(tmp)
    os.replace(tmp, path)


def _atomic_copy_if_missing(src: Path, dst: Path) -> None:
    if dst.exists() or not src.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = _unique_tmp_path(dst, suffix_ext=dst.suffix)
    shutil.copy2(src, tmp)
    if not dst.exists():
        os.replace(tmp, dst)
    else:
        tmp.unlink(missing_ok=True)


def _has_local_plm_pooling(pddb2_dir: Path, plm_tag: str, col: str) -> bool:
    return any(
        (pddb2_dir / name).is_file()
        for name in (
            f"{plm_tag}.{col}.parquet",
            f"emb.{plm_tag}_{col}.parquet",
            f"emb.{plm_tag}.{col}.parquet",
        )
    )


def _ensure_base_pddb2_data(
    data_dir: Path,
    plm_tag: str,
    required_extra_features: list[str],
    skip_download: bool,
) -> None:
    """
    Check if required PDDB 2 base files exist locally first so offline HPC compute nodes
    never spawn `download_data.py` when files are already prepared.
    """
    pddb2_dir = data_dir / "pddb2"
    required_files = [
        data_dir / "go-basic.obo",
        pddb2_dir / "go.mf.parquet",
        pddb2_dir / "go.bp.parquet",
        pddb2_dir / "go.cc.parquet",
        pddb2_dir / "deeploc.parquet",
    ]
    if "interpro" in required_extra_features:
        required_files.append(pddb2_dir / "emb.interpro_autoencoded.parquet")
    if "taxid" in required_extra_features:
        required_files.append(pddb2_dir / "emb.taxid_autoencoded.parquet")

    missing_files = [str(p) for p in required_files if not p.is_file()]
    missing_poolings = [
        col
        for col in ("mean", "parti", "std", "max")
        if not _has_local_plm_pooling(pddb2_dir, plm_tag, col)
    ]

    if not missing_files and not missing_poolings:
        print(
            f"[skip] All required PDDB 2 annotations, GO OBO & {plm_tag} embeddings "
            f"already exist in {data_dir}"
        )
        return

    if skip_download:
        raise FileNotFoundError(
            "Missing local PDDB 2 base files while `--skip-download` is enabled. "
            f"Missing files: {missing_files}; missing poolings: {missing_poolings}. "
            "Run `--prepare-only` on the login node before submitting offline compute jobs."
        )

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("HF_HOME", str(data_dir / ".hf_cache"))
    _run_logged_cmd(
        [
            sys.executable,
            "-u",
            str(BIN_DIR / "download_data.py"),
            "--data-dir",
            str(data_dir),
            "--with-embeddings",
        ],
        env=env,
    )


def _ensure_physic_features_if_needed(
    data_dir: Path,
    split_parquet: Path,
    required_extra_features: list[str],
    skip_download: bool,
) -> None:
    needs_physic = any(
        f in required_extra_features for f in ("physic_core6_5bins", "physic_core8_4bins")
    )
    if not needs_physic:
        return
    pddb2_dir = data_dir / "pddb2"
    phys_pq = pddb2_dir / "emb.physic_features.parquet"
    if phys_pq.is_file() or (data_dir / "emb.physic_features.parquet").is_file():
        print(f"[skip] Physicochemical feature parquet already exists at {phys_pq}")
        return
    if skip_download:
        raise FileNotFoundError(
            f"Missing {phys_pq} required by extra features {required_extra_features} while "
            "`--skip-download` is enabled. Run `--prepare-only` or `bin/build_physic_features.py` on the login node."
        )
    print(f"Building physicochemical features ({phys_pq}) from full-length Swiss-Prot FASTA ...")
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    _run_logged_cmd(
        [
            sys.executable,
            "-u",
            str(BIN_DIR / "build_physic_features.py"),
            "--data-dir",
            str(data_dir),
            "--split-parquet",
            str(split_parquet),
        ],
        env=env,
    )


def is_split_completed_on_disk(
    split_work_dir: Path,
    model_file: str | None,
    save_models: bool,
    predict_test: bool = True,
) -> bool:
    if not (split_work_dir / "split_summary.json").is_file():
        return False
    if not (split_work_dir / "val_ids.json").is_file():
        return False
    if not (split_work_dir / "val_pred.npy").is_file():
        return False
    if predict_test and not (split_work_dir / "test_pred.npy").is_file():
        return False
    if save_models and (model_file is None or not Path(model_file).is_file()):
        return False
    return True


def is_cluster_completed_on_disk(
    cluster_id: str,
    active_splits: list[int],
    val_metrics_dir: Path,
    preds_dir: Path,
    models_dir: Path,
    save_models: bool,
) -> bool:
    cs_path = val_metrics_dir / f"{cluster_id}_cluster_summary.json"
    if not cs_path.is_file():
        return False
    try:
        cs_data = json.loads(cs_path.read_text(encoding="utf-8"))
        if cs_data.get("task_stats", {}).get("active_splits") != list(active_splits):
            return False
    except Exception:
        return False
    if not (preds_dir / f"{cluster_id}_val_preds.parquet").is_file():
        return False
    if not (preds_dir / f"{cluster_id}_test_preds.parquet").is_file():
        return False
    if save_models:
        for fold_k in active_splits:
            if not (models_dir / cluster_id / f"fold_{fold_k}.joblib").is_file():
                return False
    return True


def rebuild_incremental_val_metrics(
    exp_dir: Path,
    planned_clusters_by_task: dict[str, list[dict]],
    active_splits: list[int],
) -> dict[str, dict]:
    """
    Reconstruct `<exp_dir>/validation_metrics_incremental.json` atomically from disjoint
    per-cluster and per-split JSON artifacts on disk so concurrent ontology workers never
    clobber each other's validation metrics.
    """
    runs_dir = exp_dir / "runs"
    val_metrics_dir = exp_dir / "validation_metrics"
    combined: dict[str, dict] = {}

    for cluster_list in planned_clusters_by_task.values():
        for c_info in cluster_list:
            cid = str(c_info["cluster_id"])
            g_key = str(c_info["group_key"])
            cs_path = val_metrics_dir / f"{cid}_cluster_summary.json"
            if cs_path.is_file():
                try:
                    cs_data = json.loads(cs_path.read_text(encoding="utf-8"))
                    inc_entry = cs_data.get("incremental_val_entry")
                    if isinstance(inc_entry, dict):
                        combined[g_key] = inc_entry
                        continue
                except Exception:
                    pass

            folds_dict: dict[str, dict] = {}
            for fold_k in active_splits:
                sp_path = runs_dir / cid / f"split_{fold_k}" / "split_summary.json"
                if sp_path.is_file():
                    try:
                        folds_dict[f"split_{fold_k}"] = json.loads(
                            sp_path.read_text(encoding="utf-8")
                        )
                    except Exception:
                        pass
            if folds_dict:
                combined[g_key] = {"cluster_id": cid, "folds": folds_dict}

    try:
        _atomic_write_json(exp_dir / "validation_metrics_incremental.json", combined)
    except OSError as exc:
        sys.stderr.write(f"[incremental-val warning] Non-fatal write error: {exc}\n")
    return combined


def collect_experiment_cluster_summaries(
    val_metrics_dir: Path,
    planned_clusters_by_task: dict[str, list[dict]],
    active_splits: list[int],
) -> tuple[dict[str, dict], dict[str, dict], dict[str, list[str]]]:
    """
    Collect `tasks_stats` and `configs_used` across ALL planned tasks in canonical order,
    returning `(tasks_stats, configs_used, missing_by_task)`.
    """
    tasks_stats: dict[str, dict] = {}
    configs_used: dict[str, dict] = {}
    missing_by_task: dict[str, list[str]] = {}

    for task_key, cluster_list in planned_clusters_by_task.items():
        for c_info in cluster_list:
            cid = str(c_info["cluster_id"])
            g_key = str(c_info["group_key"])
            cs_path = val_metrics_dir / f"{cid}_cluster_summary.json"
            loaded_ok = False
            if cs_path.is_file():
                try:
                    cs_data = json.loads(cs_path.read_text(encoding="utf-8"))
                    t_st = cs_data.get("task_stats", {})
                    cfg_u = cs_data.get("config_used", {})
                    if t_st.get("active_splits") == list(active_splits) and cfg_u:
                        tasks_stats[g_key] = t_st
                        configs_used[g_key] = cfg_u
                        loaded_ok = True
                except Exception:
                    loaded_ok = False
            if not loaded_ok:
                missing_by_task.setdefault(task_key, []).append(cid)

    return tasks_stats, configs_used, missing_by_task


def _build_experiment_signature(
    *,
    plm_tag: str,
    plm_model: str,
    test_perc: float,
    n_splits_param: int,
    active_splits: list[int],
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
) -> dict:
    return {
        "phase": 1,
        "plm_tag": plm_tag,
        "plm_model": plm_model,
        "test_perc": round(float(test_perc), 6),
        "n_splits": int(n_splits_param),
        "active_splits": list(active_splits),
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


def _signatures_compatible(
    saved_cfg: dict,
    candidate_sig: dict,
    requested_tasks: list[str],
) -> bool:
    saved_sig = saved_cfg.get("signature")
    if not isinstance(saved_sig, dict):
        return False
    if int(saved_sig.get("phase", 1)) != int(candidate_sig.get("phase", 1)):
        return False
    saved_planned = [str(t).upper() for t in saved_cfg.get("planned_tasks", [])]
    if not set(requested_tasks).issubset(set(saved_planned)):
        return False

    scalar_keys = (
        "plm_tag",
        "plm_model",
        "test_perc",
        "n_splits",
        "active_splits",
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


def find_matching_incomplete_experiment(
    experiments_root: Path,
    candidate_sig: dict,
    requested_tasks: list[str],
) -> Path | None:
    """
    Find the most recent incomplete experiment (`experiment_config.json` exists,
    `stats.json` does NOT exist) whose parameter signature matches `candidate_sig`.
    """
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
        if _signatures_compatible(saved_cfg, candidate_sig, requested_tasks):
            matches.append(d)
    return matches[-1] if matches else None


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
    planned_tasks: list[str] | None = None,
    rep_perc: float = 0.08,
    significant_k: int | None = None,
    splits_mode: str = "first_last",
    explicit_active_splits: list[int] | None = None,
    plm_tag: str = "esm2_150",
    plm_model: str = "facebook/esm2_t30_150M_UR50D",
    extra_features: list[str] | None = None,
    experiment_type: str = "phase1_mf_bp_20_30_interpro_taxid",
    experiment_dir: Path | None = None,
    experiments_root: Path | None = None,
    resume: bool = False,
    prepare_only: bool = False,
    finalize_only: bool = False,
    skip_download: bool = False,
    min_eval_positives: int = 5,
    nan_to_info_ratio: float = 0.05,
    plot_interval_sec: float = 60.0,
    save_models: bool = True,
    export_onnx: bool = False,
    remove_joblib_after_onnx: bool = False,
    seed: int = 1337,
) -> tuple[Path, Path]:
    if prepare_only and finalize_only:
        raise ValueError("Cannot enable both `--prepare-only` and `--finalize-only`.")
    if finalize_only and experiment_dir is None and not resume:
        raise ValueError("`--finalize-only` requires `--experiment-dir <path>` (or `--resume`).")
    if export_onnx and not save_models:
        save_models = True

    exp_root = (experiments_root or (PROJECT_ROOT / "outputs" / "experiments")).resolve()
    reports_dir = (
        exp_root.parent / "reports"
        if experiments_root is not None
        else PROJECT_ROOT / "outputs" / "reports"
    )
    splits_root = (
        exp_root.parent / "splits"
        if experiments_root is not None
        else PROJECT_ROOT / "outputs" / "splits"
    )
    clusterings_root = (
        exp_root.parent / "go_clusterings"
        if experiments_root is not None
        else PROJECT_ROOT / "outputs" / "go_clusterings"
    )

    tasks_list = [t.upper() for t in (tasks or ["MF", "BP"])]
    planned_tasks_list = list(
        dict.fromkeys([t.upper() for t in (planned_tasks or tasks_list)])
    )
    for t in tasks_list:
        if t not in planned_tasks_list:
            planned_tasks_list.append(t)

    default_extra_by_task = load_best_extra_features(
        resolve_ref_config_path(data_dir, "best_extra_features.json")
    )
    if extra_features is None:
        extra_by_task = {
            t: list(default_extra_by_task.get(t, DEFAULT_EXTRA_FEATURES))
            for t in planned_tasks_list
        }
    else:
        explicit_ef = [str(f) for f in extra_features]
        extra_by_task = {t: list(explicit_ef) for t in planned_tasks_list}

    prelim_active_splits = _resolve_active_splits(
        n_splits_param, splits_mode, explicit_active_splits
    )
    candidate_sig = _build_experiment_signature(
        plm_tag=plm_tag,
        plm_model=plm_model,
        test_perc=test_perc,
        n_splits_param=n_splits_param,
        active_splits=prelim_active_splits,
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

    resumed_existing = False
    t_start = time.time()
    now_dt = datetime.now()

    if experiment_dir is not None:
        exp_dir = experiment_dir.resolve()
        resumed_existing = (exp_dir / "experiment_config.json").is_file()
    elif resume:
        found_dir = find_matching_incomplete_experiment(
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
                    f"No matching incomplete experiment found in {exp_root} for `--finalize-only`."
                )
            started_stamp = now_dt.strftime("%Y-%m-%d_%H-%M-%S")
            exp_dir = exp_root / f"{started_stamp}_{experiment_type}"
    else:
        started_stamp = now_dt.strftime("%Y-%m-%d_%H-%M-%S")
        exp_dir = exp_root / f"{started_stamp}_{experiment_type}"

    saved_exp_cfg: dict | None = None
    if resumed_existing and (exp_dir / "experiment_config.json").is_file():
        saved_exp_cfg = json.loads(
            (exp_dir / "experiment_config.json").read_text(encoding="utf-8")
        )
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
                    f"Requested task '{t}' is not in existing experiment's planned_tasks={planned_tasks_list} "
                    f"({exp_dir / 'experiment_config.json'})."
                )
        sig = saved_exp_cfg["signature"]
        plm_tag = str(sig["plm_tag"])
        plm_model = str(sig["plm_model"])
        test_perc = float(sig["test_perc"])
        n_splits_param = int(sig["n_splits"])
        explicit_active_splits = [int(s) for s in sig["active_splits"]]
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
        if saved_exp_cfg.get("split_dir") and explicit_split_dir is None:
            cand_sp = Path(saved_exp_cfg["split_dir"])
            if cand_sp.is_dir():
                explicit_split_dir = cand_sp
        if saved_exp_cfg.get("clustering_dir") and explicit_clustering_dir is None:
            cand_cl = Path(saved_exp_cfg["clustering_dir"])
            if cand_cl.is_dir():
                explicit_clustering_dir = cand_cl
    else:
        started_dt = now_dt
        experiment_name = exp_dir.name

    # Union of extra features across ALL planned tasks (for Parquet prep & summary)
    extra_feats_list = list(
        dict.fromkeys(f for t in planned_tasks_list for f in extra_by_task.get(t, []))
    )

    preds_dir = exp_dir / "predictions"
    models_dir = exp_dir / "models"
    figs_dir = exp_dir / "figures"
    val_metrics_dir = exp_dir / "validation_metrics"
    progress_dir = exp_dir / "progress"
    runs_dir = exp_dir / "runs"
    for d in (exp_dir, preds_dir, models_dir, figs_dir, val_metrics_dir, progress_dir, runs_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Disjoint log file per worker mode so concurrent Slurm ontology jobs never interleave logs
    if prepare_only:
        log_filename = "training_prepare.log"
    elif finalize_only:
        log_filename = "training_finalize.log"
    elif set(tasks_list) != set(planned_tasks_list) or experiment_dir is not None:
        log_filename = f"training_{'_'.join(tasks_list)}.log"
    else:
        log_filename = "training.log"

    with RealTimeExperimentLogger(exp_dir / log_filename):
        pddb2_dir = data_dir / "pddb2"
        obo_path = data_dir / "go-basic.obo"

        mode_banner = (
            "PREPARE-ONLY"
            if prepare_only
            else ("FINALIZE-ONLY" if finalize_only else ("RESUMING" if resumed_existing else "STARTING"))
        )
        print(f"=== [{mode_banner}] Experiment: {experiment_name} ===")
        print(f"  Experiment dir   : {exp_dir}")
        print(f"  Real-time log    : {exp_dir / log_filename}")
        print(f"  Planned tasks    : {planned_tasks_list}")
        print(f"  Worker tasks     : {[] if (prepare_only or finalize_only) else tasks_list}")
        print(f"  Extra features   : {extra_by_task} (concatenated at end of PLM poolings)")
        if resumed_existing:
            print(f"  [resume-config]  : Loaded frozen config from {exp_dir / 'experiment_config.json'}")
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

        # 0. Ensure required PDDB 2 data + embeddings exist (auto-skips if already on local disk)
        if not finalize_only:
            _ensure_base_pddb2_data(
                data_dir=data_dir,
                plm_tag=plm_tag,
                required_extra_features=extra_feats_list,
                skip_download=skip_download,
            )

        # 1. Ensure protein split & GO clustering exist (only running them if missing)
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

        go_onts_planned = [t.lower() for t in planned_tasks_list if t in ("MF", "BP", "CC")]
        go_onts_worker = [t.lower() for t in tasks_list if t in ("MF", "BP", "CC")]
        include_deeploc_planned = "DEEPLOC" in planned_tasks_list

        clustering_dir = ensure_go_clustering(
            clusterings_root=clusterings_root,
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

        # 3. Select representative clusters via `rep_perc` (or `significant_k`) across all planned GO tasks
        sig_payload: dict = {"ontologies": {}}
        sig_file_name = "none"
        cluster_ids_by_ont: dict[str, list[str]] = {"mf": [], "bp": [], "cc": []}
        if go_onts_planned:
            sig_json_path, sig_plot_path = generate_significant_for_clustering_dir(
                clustering_dir=clustering_dir,
                n_select=significant_k,
                rep_perc=None if significant_k is not None else rep_perc,
                ontologies=["mf", "bp", "cc"],
                overwrite=False,
            )
            _atomic_copy_if_missing(sig_plot_path, figs_dir / "significant_clusters_selection.png")
            sig_payload = json.loads(sig_json_path.read_text(encoding="utf-8"))
            sig_file_name = sig_json_path.name
            for ont in go_onts_planned:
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
            include_deeploc=include_deeploc_planned,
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

        clusters_json_data = json.loads((clustering_dir / "clusters.json").read_text(encoding="utf-8"))
        cluster_entry_lookup: dict[str, dict] = {}
        for ont_k, ont_v in clusters_json_data.get("ontologies", {}).items():
            for c_obj in ont_v.get("clusters", []):
                cluster_entry_lookup[str(c_obj["cluster_id"])] = c_obj
        folds_manifest = feat_manifest.get("folds", {})

        def _estimate_go_valid_by_split(cid_k: str) -> tuple[dict[str, float], float]:
            c_obj = cluster_entry_lookup.get(cid_k, {})
            all_nan_map = c_obj.get("all_nan_y_with_cond_pct") or c_obj.get("all_nan_y_pct") or {}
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
            return by_sp, mean_v

        # Build full multi-task plan across ALL `planned_tasks_list` + filtered `task_runs` for THIS worker
        all_task_runs_by_task: dict[str, list[tuple[str, str, Path, bool, int]]] = {}
        planned_for_tracker: dict[str, list[dict]] = {}
        for t_upper in planned_tasks_list:
            all_task_runs_by_task[t_upper] = []
            planned_for_tracker[t_upper] = []
            if t_upper in ("MF", "BP", "CC"):
                cids = cluster_ids_by_ont[t_upper.lower()]
                for cid in cids:
                    t_dir = go_targets_base / cid
                    meta_c = json.loads((t_dir / "meta.json").read_text(encoding="utf-8"))
                    n_terms_c = int(meta_c["n_terms"])
                    group_key = t_upper if len(cids) == 1 else f"{t_upper}:{cid}"
                    vp_map, vp_mean = _estimate_go_valid_by_split(cid)
                    all_task_runs_by_task[t_upper].append(
                        (group_key, t_upper, t_dir, False, n_terms_c)
                    )
                    planned_for_tracker[t_upper].append(
                        {
                            "cluster_id": cid,
                            "group_key": group_key,
                            "n_terms": n_terms_c,
                            "target_dir": str(t_dir),
                            "valid_proteins_by_split": vp_map,
                            "mean_valid_proteins": vp_mean,
                        }
                    )
            elif t_upper == "DEEPLOC":
                meta_dl = json.loads((dl_targets_dir / "meta.json").read_text(encoding="utf-8"))
                n_cats_dl = int(meta_dl["n_terms"])
                dl_vp_map = {
                    str(fk): float(folds_manifest.get(f"fold_{fk}", {}).get("deeploc_train_rows", 24000))
                    for fk in range(n_splits)
                }
                dl_vp_mean = round(sum(dl_vp_map.values()) / max(1, len(dl_vp_map)), 1)
                all_task_runs_by_task["DEEPLOC"].append(
                    ("DEEPLOC", "DEEPLOC", dl_targets_dir, True, n_cats_dl)
                )
                planned_for_tracker["DEEPLOC"].append(
                    {
                        "cluster_id": "deeploc_all",
                        "group_key": "DEEPLOC",
                        "n_terms": n_cats_dl,
                        "target_dir": str(dl_targets_dir),
                        "valid_proteins_by_split": dl_vp_map,
                        "mean_valid_proteins": dl_vp_mean,
                    }
                )

        # Persist frozen `experiment_config.json` once so resumes & parallel Slurm workers share exact plan
        exp_cfg_path = exp_dir / "experiment_config.json"
        if not exp_cfg_path.is_file():
            final_sig = _build_experiment_signature(
                plm_tag=plm_tag,
                plm_model=plm_model,
                test_perc=test_perc,
                n_splits_param=n_splits,
                active_splits=active_splits,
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
                "schema_version": 1,
                "experiment_name": experiment_name,
                "experiment_type": experiment_type,
                "created_at": started_dt.isoformat(timespec="seconds"),
                "planned_tasks": planned_tasks_list,
                "split_dir": str(split_dir),
                "split_name": split_dir.name,
                "clustering_dir": str(clustering_dir),
                "clustering_name": clustering_dir.name,
                "significant_file": sig_file_name,
                "splits_mode": splits_mode,
                "active_splits": active_splits,
                "signature": final_sig,
                "planned_clusters_by_task": planned_for_tracker,
            }
            _atomic_write_json(exp_cfg_path, exp_cfg_payload)

        overall_tracker = OverallProgressTracker(
            experiment_name=experiment_name,
            planned_tasks=planned_for_tracker,
            active_splits=active_splits,
            json_path=exp_dir / "overall_progress.json",
            plot_path=figs_dir / "overall_progress.png",
        )
        overall_tracker.sync_from_disk(
            runs_dir=runs_dir,
            val_metrics_dir=val_metrics_dir,
            planned_tasks=planned_for_tracker,
            current_task=None if (prepare_only or finalize_only) else (tasks_list[0] if tasks_list else None),
            last_event="Prepared experiment workspace" if prepare_only else "Synchronized progress from disk",
        )

        if prepare_only:
            total_planned_clusters = sum(len(v) for v in planned_for_tracker.values())
            total_planned_models = total_planned_clusters * len(active_splits)
            print(
                f"\n[prepare-only] Workspace ready at {exp_dir} "
                f"({total_planned_clusters} clusters, {total_planned_models} split models across {planned_tasks_list})."
            )
            return exp_dir, exp_cfg_path

        task_runs: list[tuple[str, str, Path, bool, int]] = []
        if not finalize_only:
            for t_upper in tasks_list:
                task_runs.extend(all_task_runs_by_task.get(t_upper, []))

        # 5. Load GO graph sortings/ancestors only if at least one assigned GO cluster actually needs work
        parents_dict_full = children_dict_full = go_sortings = None
        if not finalize_only and go_onts_worker:
            needs_go_eval = any(
                not is_dl
                and not is_cluster_completed_on_disk(
                    cluster_id=json.loads((t_dir / "meta.json").read_text(encoding="utf-8"))["cluster_id"],
                    active_splits=active_splits,
                    val_metrics_dir=val_metrics_dir,
                    preds_dir=preds_dir,
                    models_dir=models_dir,
                    save_models=save_models,
                )
                for _, _, t_dir, is_dl, _ in task_runs
            )
            if needs_go_eval:
                print("Loading GO hierarchy dictionaries for prediction normalization ...")
                parents_dict_full, children_dict_full, go_sortings = create_ontology_dictionaries_full(
                    str(obo_path)
                )

        current_base_ont: str | None = None

        for group_key, base_ont, target_dir, is_deeploc, _ in task_runs:
            meta = json.loads((target_dir / "meta.json").read_text(encoding="utf-8"))
            cluster_id = str(meta["cluster_id"])

            if is_cluster_completed_on_disk(
                cluster_id=cluster_id,
                active_splits=active_splits,
                val_metrics_dir=val_metrics_dir,
                preds_dir=preds_dir,
                models_dir=models_dir,
                save_models=save_models,
            ):
                print(
                    f"[resume-skip] Group {group_key} ({cluster_id}) already completed on disk "
                    f"({len(active_splits)} splits); skipping."
                )
                continue

            if base_ont != current_base_ont:
                current_base_ont = base_ont
                overall_tracker.sync_from_disk(
                    runs_dir=runs_dir,
                    val_metrics_dir=val_metrics_dir,
                    planned_tasks=planned_for_tracker,
                    current_task=base_ont,
                    last_event=f"Starting {base_ont}",
                )

            print(f"\n==================== Training Group: {group_key} ====================")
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

            cluster_config_used = {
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

            targets_txt_path = preds_dir / f"{cluster_id}_targets.txt"
            tmp_targets_txt = _unique_tmp_path(targets_txt_path, suffix_ext=".txt")
            tmp_targets_txt.write_text("\n".join(target_labels) + "\n", encoding="utf-8")
            os.replace(tmp_targets_txt, targets_txt_path)

            val_ids_by_split: dict[str, list[str]] = {}
            val_preds_by_split: dict[str, np.ndarray] = {}
            test_preds_by_split: dict[str, np.ndarray] = {}
            oof_cwa_chunks: list[np.ndarray] = []
            oof_owa_chunks: list[np.ndarray] = []
            cv_folds_records: list[dict] = []
            cluster_folds_log: dict[str, dict] = {}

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

                split_was_resumed = is_split_completed_on_disk(
                    split_work_dir=split_work_dir,
                    model_file=model_file,
                    save_models=save_models,
                    predict_test=True,
                )
                if split_was_resumed:
                    print(
                        f"  [resume-skip] Split {cluster_id}/split_{fold_k} already completed on disk; "
                        f"reloading saved predictions & metrics."
                    )
                else:
                    # Clean stale temp artifacts from an interrupted previous split attempt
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

                # Load subprocess (or resumed on-disk) outputs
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
                cluster_folds_log[split_col] = fold_eval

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

                is_last_split_of_cluster = split_pos == (len(active_splits) - 1)
                if not is_last_split_of_cluster:
                    rebuild_incremental_val_metrics(exp_dir, planned_for_tracker, active_splits)
                    prog_snap = overall_tracker.sync_from_disk(
                        runs_dir=runs_dir,
                        val_metrics_dir=val_metrics_dir,
                        planned_tasks=planned_for_tracker,
                        current_task=base_ont,
                        last_event=f"{base_ont} / {cluster_id} / split_{fold_k}",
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

            cluster_task_stats = {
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
            cluster_summary_payload = {
                "group_key": group_key,
                "base_ontology": base_ont,
                "cluster_id": cluster_id,
                "completed_at": datetime.now().isoformat(timespec="seconds"),
                "config_used": cluster_config_used,
                "task_stats": cluster_task_stats,
                "incremental_val_entry": {
                    "cluster_id": cluster_id,
                    "folds": cluster_folds_log,
                    "oof_validation_main": oof_combined_metrics,
                },
            }
            _atomic_write_json(
                val_metrics_dir / f"{cluster_id}_cluster_summary.json",
                cluster_summary_payload,
            )

            rebuild_incremental_val_metrics(exp_dir, planned_for_tracker, active_splits)
            prog_snap = overall_tracker.sync_from_disk(
                runs_dir=runs_dir,
                val_metrics_dir=val_metrics_dir,
                planned_tasks=planned_for_tracker,
                current_task=base_ont,
                last_event=f"{base_ont} / {cluster_id} / split_{active_splits[-1]}",
            )
            ov_p = prog_snap["overall"]
            ct_p = prog_snap["current_task"]
            ct_eta_str = ct_p["eta_remaining_human"] if ct_p else "0s"
            print(
                f"    [Overall Progress: {ov_p['progress_pct']:.1f}% | "
                f"Models {ov_p['n_models_done']}/{ov_p['n_models_planned']} | "
                f"Task ETA: {ct_eta_str} | Total ETA: {ov_p['eta_remaining_human']}]"
            )

        # Aggregate ALL completed cluster summaries across ALL planned tasks from disk
        tasks_stats, configs_used, missing_by_task = collect_experiment_cluster_summaries(
            val_metrics_dir=val_metrics_dir,
            planned_clusters_by_task=planned_for_tracker,
            active_splits=active_splits,
        )
        rebuild_incremental_val_metrics(exp_dir, planned_for_tracker, active_splits)

        finished_dt = datetime.now()
        wall_elapsed_sec = round(max(time.time() - t_start, (finished_dt - started_dt).total_seconds()), 2)
        cumulative_gpu_fit_sec = round(
            sum(
                float(f.get("fit_time_sec", 0.0) or 0.0)
                for t_st in tasks_stats.values()
                for f in t_st.get("cv_folds", [])
            ),
            2,
        )

        stats_payload = {
            "experiment_name": experiment_name,
            "experiment_type": experiment_type,
            "started_at": started_dt.isoformat(timespec="seconds"),
            "finished_at": finished_dt.isoformat(timespec="seconds"),
            "total_runtime_sec": wall_elapsed_sec,
            "cumulative_gpu_fit_sec": cumulative_gpu_fit_sec,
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
                for ont in go_onts_planned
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

        if missing_by_task:
            if finalize_only:
                raise RuntimeError(
                    f"Cannot `--finalize-only` {exp_dir}: missing completed cluster summaries for "
                    f"{missing_by_task}."
                )
            partial_path = exp_dir / "stats_partial.json"
            stats_payload["incomplete_clusters_by_task"] = missing_by_task
            _atomic_write_json(partial_path, stats_payload)
            overall_tracker.sync_from_disk(
                runs_dir=runs_dir,
                val_metrics_dir=val_metrics_dir,
                planned_tasks=planned_for_tracker,
                current_task=None,
                last_event=f"Worker {tasks_list} finished; waiting on {list(missing_by_task.keys())}",
            )
            rem_counts = {k: len(v) for k, v in missing_by_task.items()}
            print(
                f"\n[partial-complete] Worker task(s) {tasks_list} finished! "
                f"Completed {len(tasks_stats)} cluster(s) across disk; remaining by task: {rem_counts}. "
                f"Wrote {partial_path.name} (final stats.json & report will generate once all planned tasks finish)."
            )
            return exp_dir, partial_path

        overall_tracker.sync_from_disk(
            runs_dir=runs_dir,
            val_metrics_dir=val_metrics_dir,
            planned_tasks=planned_for_tracker,
            current_task=None,
            last_event="All scheduled models completed",
        )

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
        help="Tasks to train in THIS worker process (Phase 1 default: MF and BP)",
    )
    parser.add_argument(
        "--planned-tasks",
        nargs="+",
        choices=["MF", "BP", "CC", "DEEPLOC"],
        default=None,
        help="Full set of tasks planned for a shared multi-worker experiment (defaults to --tasks)",
    )
    parser.add_argument(
        "--experiment-dir",
        type=Path,
        default=None,
        help="Explicit experiment directory to create or resume (shared across Slurm jobs)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help="Automatically resume the latest incomplete experiment with matching parameters",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        default=False,
        help="Prepare data, splits, clusterings, semi-ready Parquets & experiment_config.json without training (for HPC login node)",
    )
    parser.add_argument(
        "--finalize-only",
        action="store_true",
        default=False,
        help="Re-aggregate all completed cluster summaries in --experiment-dir into unified stats.json, plots & report",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        default=False,
        help="Skip network download checks (for offline HPC compute nodes after --prepare-only)",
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
        planned_tasks=args.planned_tasks,
        rep_perc=args.rep_perc,
        significant_k=args.significant_k,
        splits_mode=args.splits_mode,
        explicit_active_splits=args.active_splits,
        plm_tag=args.plm_tag,
        plm_model=args.plm_model,
        extra_features=[] if args.no_extra_features else args.extra_features,
        experiment_type=args.experiment_type,
        experiment_dir=args.experiment_dir,
        resume=args.resume,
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
