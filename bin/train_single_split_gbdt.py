"""
Standalone unbuffered worker process to train and validate ONE Py-Boost GBDT split
inside a dedicated subdirectory of an experiment (`<exp_dir>/runs/<cluster_id>/split_<k>/`).

Running each split in an isolated OS process guarantees 100% GPU VRAM (CuPy/CUDA),
Numba cache, and host RAM cleanup upon process exit, while streaming unbuffered GBDT
stdout/stderr logs to disk in real time.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import socket
import sys

# Force unbuffered stdout/stderr immediately
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True, write_through=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(line_buffering=True, write_through=True)

import numpy as np

BIN_DIR = Path(__file__).resolve().parent
if str(BIN_DIR) not in sys.path:
    sys.path.insert(0, str(BIN_DIR))

from proteo_prism.gene_ontology import create_ontology_dictionaries_full
from proteo_prism.manipulate_y import add_random_false_values
from proteo_prism.optimization_utils import evaluate_predictions_filtered
from proteo_prism.prepared_datasets import (
    load_semi_ready_deeploc_targets,
    load_semi_ready_features,
    load_semi_ready_go_targets,
)
from proteo_prism.training import (
    LiveLossProgressCallback,
    downsample_all_nan_rows,
    train_fold_gbdt,
)


def _unique_tmp_path(path: Path) -> Path:
    host = socket.gethostname().split(".")[0]
    return path.with_name(f".{path.name}.{host}.{os.getpid()}.tmp")


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _unique_tmp_path(path)
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _atomic_save_npy(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    host = socket.gethostname().split(".")[0]
    tmp = path.with_name(f".{path.stem}.{host}.{os.getpid()}.tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)


def run_single_split_job(job_config_path: Path) -> None:
    cfg = json.loads(job_config_path.read_text(encoding="utf-8"))

    work_dir = Path(cfg["work_dir"])
    work_dir.mkdir(parents=True, exist_ok=True)

    task_key: str = cfg["task_key"]
    cluster_id: str = cfg["cluster_id"]
    fold_k: int = int(cfg["fold_k"])
    is_deeploc: bool = bool(cfg.get("is_deeploc", task_key == "DEEPLOC"))
    poolings: list[str] = list(cfg["poolings"])
    features_dir = Path(cfg["features_dir"])
    target_dir = Path(cfg["target_dir"])
    obo_path = Path(cfg["obo_path"])
    gbdt_params: dict = dict(cfg["gbdt_params"])
    soft_cfg: dict | None = cfg.get("soft_cfg")
    nan_to_info_ratio: float = float(cfg["nan_to_info_ratio"])
    min_eval_positives: int = int(cfg.get("min_eval_positives", 5))
    predict_test: bool = bool(cfg.get("predict_test", True))
    save_model_path: str | None = cfg.get("save_model_path")
    progress_plot_path: str = cfg["progress_plot_path"]
    progress_json_path: str = cfg["progress_json_path"]
    plot_interval_sec: float = float(cfg.get("plot_interval_sec", 60.0))
    val_metrics_out_path = Path(cfg["val_metrics_out_path"])
    seed: int = int(cfg.get("seed", 1337))

    meta = json.loads((target_dir / "meta.json").read_text(encoding="utf-8"))
    target_labels: list[str] = list(meta["terms"])
    target_weights = np.array(meta["weights"], dtype=np.float32)

    # Load semi-ready features for this split (and optional held-out test set)
    tr_ids_k, fold_tr_x = load_semi_ready_features(
        features_dir / f"fold_{fold_k}_train.parquet", poolings
    )
    va_ids_k, fold_val_x = load_semi_ready_features(
        features_dir / f"fold_{fold_k}_val.parquet", poolings
    )
    test_ids: list[str] | None = None
    X_test: np.ndarray | None = None
    if predict_test:
        test_ids, X_test = load_semi_ready_features(features_dir / "test.parquet", poolings)

    # Load 1-to-1 aligned target matrices (for DeepLoc, unlisted proteins are all-NaN in y_owa/y_soft)
    if is_deeploc:
        _, _, _, fold_tr_y = load_semi_ready_deeploc_targets(
            target_dir / f"fold_{fold_k}_train_targets.parquet", expected_ids=tr_ids_k
        )
        _, fold_val_cwa, fold_val_owa, fold_val_y = load_semi_ready_deeploc_targets(
            target_dir / f"fold_{fold_k}_val_targets.parquet", expected_ids=va_ids_k
        )
    else:
        _, _, _, fold_tr_y = load_semi_ready_go_targets(
            target_dir / f"fold_{fold_k}_train_targets.parquet", expected_ids=tr_ids_k
        )
        _, fold_val_cwa, fold_val_owa, fold_val_y = load_semi_ready_go_targets(
            target_dir / f"fold_{fold_k}_val_targets.parquet", expected_ids=va_ids_k
        )

    n_valid_non_nan_train = int(np.sum(~np.isnan(fold_tr_y).all(axis=1)))
    n_valid_non_nan_val = int(np.sum(~np.isnan(fold_val_owa).all(axis=1)))

    # Seed deterministically per split BEFORE removing excess all-NaN rows and applying RNS
    np.random.seed(seed + fold_k * 101)
    fold_tr_x, fold_tr_y = downsample_all_nan_rows(
        fold_tr_x,
        fold_tr_y,
        nan_to_info_ratio=0.0 if is_deeploc else nan_to_info_ratio,
    )

    if not is_deeploc and soft_cfg is not None:
        fold_tr_y, added_rns = add_random_false_values(
            fold_tr_y,
            target_min_zeros=float(soft_cfg["Random Falses Min Perc"]),
            zero_val=float(soft_cfg["Random False Val"]),
        )
    else:
        added_rns = False

    print(
        f"  [{task_key} | {cluster_id} | Split {fold_k}] "
        f"fit_X={fold_tr_x.shape}, val_X={fold_val_x.shape} (all rows kept), "
        f"test_X={X_test.shape if X_test is not None else None}",
        flush=True,
    )

    # Load previous splits' loss curves so the live cluster plot shows all splits together
    loss_history_by_split: dict[str, list[tuple[int, float]]] = {}
    p_json = Path(progress_json_path)
    if p_json.exists():
        try:
            raw_hist = json.loads(p_json.read_text(encoding="utf-8"))
            loss_history_by_split = {
                k: [(int(pt[0]), float(pt[1])) for pt in v] for k, v in raw_hist.items()
            }
        except Exception:
            loss_history_by_split = {}

    if save_model_path is not None:
        Path(save_model_path).parent.mkdir(parents=True, exist_ok=True)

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
        save_model_path=save_model_path,
        callbacks=[live_cb],
    )

    val_pred: np.ndarray = fold_out["val_pred"]
    _atomic_save_npy(work_dir / "val_pred.npy", val_pred)
    _atomic_write_json(work_dir / "val_ids.json", va_ids_k)  # type: ignore[arg-type]

    if predict_test and fold_out["test_pred"] is not None:
        _atomic_save_npy(work_dir / "test_pred.npy", fold_out["test_pred"])
        if test_ids is not None:
            _atomic_write_json(work_dir / "test_ids.json", test_ids)  # type: ignore[arg-type]

    # Compute per-split leave-out validation metrics
    parents_dict = children_dict = go_sort_ont = None
    if not is_deeploc:
        parents_dict, children_dict, go_sortings = create_ontology_dictionaries_full(str(obo_path))
        go_sort_ont = go_sortings[task_key]

    fold_eval = evaluate_predictions_filtered(
        y_pred=val_pred,
        labels=target_labels,
        y_eval_cafa=fold_val_cwa,
        y_eval_owa=fold_val_owa,
        weights=target_weights,
        parents_dict=parents_dict,
        children_dict=children_dict,
        go_sortings_ont=go_sort_ont,
        is_deeploc=is_deeploc,
        min_positives=min_eval_positives,
    )
    fold_eval["fold"] = fold_k
    fold_eval["cluster_id"] = cluster_id
    fold_eval["task"] = task_key
    fold_eval["best_trees"] = fold_out["best_trees"]
    fold_eval["fit_time_sec"] = fold_out["fit_time_sec"]
    fold_eval["rns_applied"] = bool(added_rns)
    fold_eval["n_fit_samples"] = int(fold_tr_x.shape[0])
    fold_eval["n_val_samples"] = int(fold_val_x.shape[0])
    fold_eval["n_valid_non_nan_train"] = n_valid_non_nan_train
    fold_eval["n_valid_non_nan_val"] = n_valid_non_nan_val

    _atomic_write_json(work_dir / "split_summary.json", fold_eval)
    _atomic_write_json(val_metrics_out_path, fold_eval)

    ov_val = fold_eval.get("Overall Score")
    ov_str = f"{100 * ov_val:.2f}%" if ov_val is not None else "N/A"
    print(
        f"    -> [{cluster_id} | Split {fold_k}] Val Overall={ov_str} "
        f"(OWA={100 * (fold_eval['OWA Score'] or 0):.2f}%, "
        f"CWA={100 * (fold_eval['CWA Score'] or 0):.2f}%, "
        f"trees={fold_out['best_trees']}, time={fold_out['fit_time_sec']:.1f}s)",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Isolated subprocess worker to train a single Py-Boost GBDT split."
    )
    parser.add_argument(
        "--job-config",
        type=Path,
        required=True,
        help="Path to JSON job configuration file",
    )
    args = parser.parse_args()
    run_single_split_job(args.job_config)


if __name__ == "__main__":
    main()

