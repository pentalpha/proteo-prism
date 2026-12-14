"""
Reference GPU Python Meta-Model for Proteo-Prism Phase 1 Py-Boost clusters.

Wraps a cluster directory containing `1..5` (or `K`) cross-validation split `.joblib`
files (`<exp_dir>/models/<cluster_id>/fold_<k>.joblib`), executing GPU tree inference
through `py_boost.GradientBoosting.predict()` (which requires CUDA/CuPy), averaging
post-processed split probabilities in a custom `.predict()` method, and optionally
applying True-Path GO hierarchy post-processing (`calc_normalized_y_pred`).
"""
from __future__ import annotations

from collections.abc import Sequence
import json
from pathlib import Path
import re
from typing import Any

import numpy as np

_FOLD_JOBLIB_RE = re.compile(r"^fold_(\d+)\.joblib$")


def _load_json_opt(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _infer_task_from_cid(cluster_id: str) -> str:
    low = cluster_id.lower()
    if low.startswith("mf_") or low == "mf":
        return "MF"
    if low.startswith("bp_") or low == "bp":
        return "BP"
    if low.startswith("cc_") or low == "cc":
        return "CC"
    if "deeploc" in low:
        return "DEEPLOC"
    return "UNKNOWN"


class PyBoostGPUClusterMetaModel:
    """
    Reference GPU-backed Python Meta-Model composed of `K` Py-Boost `GradientBoosting`
    split models (`fold_<k>.joblib`) whose predictions are combined via arithmetic mean
    in `.predict()`, followed by optional GO DAG post-processing.
    """

    def __init__(
        self,
        cluster_model_dir: Path | str,
        *,
        experiment_dir: Path | str | None = None,
        data_dir: Path | str | None = None,
        obo_path: Path | str | None = None,
        explicit_task: str | None = None,
        explicit_poolings: Sequence[str] | None = None,
        explicit_target_labels: Sequence[str] | None = None,
    ) -> None:
        import joblib

        # Import `proteo_prism.training` first so CUDA Unified Memory is configured
        # and custom pickled classes (`BCEWithNaNLoss`, `BCEwithNaNMetric`,
        # `LiveLossProgressCallback`) resolve natively on GPU.
        from proteo_prism import training as _gpu_training  # noqa: F401

        self.cluster_model_dir = Path(cluster_model_dir).resolve()
        if not self.cluster_model_dir.is_dir():
            raise NotADirectoryError(f"Cluster model directory not found: {self.cluster_model_dir}")

        self.cluster_id: str = self.cluster_model_dir.name

        if experiment_dir is not None:
            self.experiment_dir: Path | None = Path(experiment_dir).resolve()
        elif self.cluster_model_dir.parent.name == "models":
            cand_exp = self.cluster_model_dir.parent.parent
            self.experiment_dir = (
                cand_exp
                if (
                    (cand_exp / "stats.json").exists()
                    or (cand_exp / "runs").is_dir()
                    or (cand_exp / "predictions").is_dir()
                )
                else None
            )
        else:
            self.experiment_dir = None

        default_data_dir = Path(__file__).resolve().parents[2] / "data"
        self.data_dir: Path | None = (
            Path(data_dir).resolve()
            if data_dir is not None
            else (default_data_dir if default_data_dir.is_dir() else None)
        )

        # Discover and load all `fold_<k>.joblib` split models
        fold_entries: list[tuple[int, Path]] = []
        for p in self.cluster_model_dir.iterdir():
            if p.is_file():
                m = _FOLD_JOBLIB_RE.match(p.name)
                if m:
                    fold_entries.append((int(m.group(1)), p))
        fold_entries.sort(key=lambda item: item[0])
        if not fold_entries:
            raise FileNotFoundError(
                f"No 'fold_<k>.joblib' files found in {self.cluster_model_dir}"
            )

        self.active_splits: list[int] = []
        self.fold_models: list[tuple[int, Any]] = []
        feat_dim: int | None = None
        n_targets: int | None = None

        for fold_k, j_path in fold_entries:
            model = joblib.load(j_path)
            k_targets = int(np.asarray(model.base_score).shape[0])
            k_feats = int(getattr(model, "nfeats", 0) or 0)
            if n_targets is None:
                n_targets = k_targets
            elif k_targets != n_targets:
                raise ValueError(
                    f"Inconsistent n_targets across folds in {self.cluster_model_dir}: "
                    f"fold_{fold_k} has {k_targets}, expected {n_targets}"
                )
            if feat_dim is None:
                feat_dim = k_feats
            elif k_feats != feat_dim:
                raise ValueError(
                    f"Inconsistent nfeats across folds in {self.cluster_model_dir}: "
                    f"fold_{fold_k} has {k_feats}, expected {feat_dim}"
                )
            self.active_splits.append(fold_k)
            self.fold_models.append((fold_k, model))

        assert n_targets is not None
        assert feat_dim is not None
        self.n_splits: int = len(self.fold_models)
        self.n_targets: int = n_targets
        self.feature_dim: int = feat_dim

        # Resolve task, poolings, target_labels, and obo_path from experiment metadata
        stats_json = (
            _load_json_opt(self.experiment_dir / "stats.json")
            if self.experiment_dir is not None
            else None
        )
        stats_cfg: dict[str, Any] = {}
        if stats_json:
            for cfg_val in stats_json.get("configs_used", {}).values():
                if cfg_val.get("cluster_id") == self.cluster_id:
                    stats_cfg = cfg_val
                    break

        any_job_cfg: dict[str, Any] = {}
        if self.experiment_dir is not None:
            for fk in self.active_splits:
                jc = _load_json_opt(
                    self.experiment_dir / "runs" / self.cluster_id / f"split_{fk}" / "job_config.json"
                )
                if jc:
                    any_job_cfg = jc
                    break

        target_meta = (
            _load_json_opt(Path(any_job_cfg["target_dir"]) / "meta.json")
            if "target_dir" in any_job_cfg
            else None
        )
        feat_manifest = (
            _load_json_opt(Path(any_job_cfg["features_dir"]) / "manifest.json")
            if "features_dir" in any_job_cfg
            else None
        )

        self.task: str = (
            (explicit_task.upper() if explicit_task else None)
            or stats_cfg.get("base_ontology")
            or any_job_cfg.get("task_key")
            or (target_meta.get("ontology") if target_meta else None)
            or _infer_task_from_cid(self.cluster_id)
        ).upper()
        self.is_deeploc: bool = bool(any_job_cfg.get("is_deeploc", self.task == "DEEPLOC"))
        self.plm_model: str = (
            (stats_json.get("plm_model") if stats_json else None)
            or "facebook/esm2_t30_150M_UR50D"
        )
        self.plm_tag: str = (
            (feat_manifest.get("plm_tag") if feat_manifest else None)
            or "esm2_150"
        )

        if explicit_poolings:
            self.poolings: list[str] = [str(p) for p in explicit_poolings]
        elif stats_cfg.get("poolings"):
            self.poolings = [str(p) for p in stats_cfg["poolings"]]
        elif any_job_cfg.get("poolings"):
            self.poolings = [str(p) for p in any_job_cfg["poolings"]]
        elif self.data_dir is not None and (
            (self.data_dir / "refs" / "best_poolings.json").exists()
            or (self.data_dir / "pddb2" / "best_poolings.json").exists()
        ):
            bp_file = (
                self.data_dir / "refs" / "best_poolings.json"
                if (self.data_dir / "refs" / "best_poolings.json").exists()
                else self.data_dir / "pddb2" / "best_poolings.json"
            )
            bp_map = _load_json_opt(bp_file) or {}
            base_p = [str(p) for p in bp_map.get(self.task, [])]
            ef_file = (
                self.data_dir / "refs" / "best_extra_features.json"
                if (self.data_dir / "refs" / "best_extra_features.json").exists()
                else self.data_dir / "pddb2" / "best_extra_features.json"
            )
            ef_map = _load_json_opt(ef_file) or {}
            extra_p = [str(f) for f in ef_map.get(self.task, []) if str(f) not in base_p]
            self.poolings = [*base_p, *extra_p]
        else:
            self.poolings = []

        if self.feature_dim <= 0 and stats_cfg.get("feature_dim"):
            self.feature_dim = int(stats_cfg["feature_dim"])

        # Resolve target labels
        labels: list[str] = []
        if explicit_target_labels:
            labels = [str(t) for t in explicit_target_labels]
        elif target_meta and target_meta.get("terms"):
            labels = [str(t) for t in target_meta["terms"]]
        elif self.experiment_dir is not None:
            t_file = self.experiment_dir / "predictions" / f"{self.cluster_id}_targets.txt"
            if t_file.exists():
                labels = [
                    ln.strip()
                    for ln in t_file.read_text(encoding="utf-8").splitlines()
                    if ln.strip()
                ]
        self.target_labels: list[str] = (
            labels if len(labels) == self.n_targets else [f"target_{i:03d}" for i in range(self.n_targets)]
        )

        if obo_path is not None:
            self.obo_path: Path | None = Path(obo_path).resolve()
        elif "obo_path" in any_job_cfg and Path(any_job_cfg["obo_path"]).exists():
            self.obo_path = Path(any_job_cfg["obo_path"]).resolve()
        elif self.data_dir is not None and (self.data_dir / "go-basic.obo").exists():
            self.obo_path = (self.data_dir / "go-basic.obo").resolve()
        else:
            self.obo_path = None

        self._go_dicts_cache: tuple[dict[str, set[str]], dict[str, set[str]], dict[str, Any]] | None = None

    @classmethod
    def load(cls, cluster_model_dir: Path | str, **kwargs: Any) -> "PyBoostGPUClusterMetaModel":
        return cls(cluster_model_dir, **kwargs)

    def assemble_features(self, poolings_map: dict[str, np.ndarray]) -> np.ndarray:
        """Concatenate pooling arrays in `self.poolings` order as C-contiguous `float32`."""
        from proteo_prism.training import to_float32

        if not self.poolings:
            raise ValueError(
                f"Pooling list unknown for '{self.cluster_id}'; pass a 2D numpy array directly."
            )
        missing = [p for p in self.poolings if p not in poolings_map]
        if missing:
            raise KeyError(
                f"Missing required pooling(s) {missing} for '{self.cluster_id}' (expected {self.poolings})."
            )
        blocks = [np.asarray(poolings_map[p], dtype=np.float32) for p in self.poolings]
        x_mat = blocks[0] if len(blocks) == 1 else np.concatenate(blocks, axis=1)
        return to_float32(x_mat)

    def _prepare_x(self, X: np.ndarray | dict[str, np.ndarray]) -> np.ndarray:
        from proteo_prism.training import to_float32

        x_mat = self.assemble_features(X) if isinstance(X, dict) else to_float32(np.asarray(X))
        if x_mat.ndim == 1 and self.feature_dim > 0 and x_mat.shape[0] == self.feature_dim:
            x_mat = to_float32(x_mat.reshape(1, self.feature_dim))
        if x_mat.ndim != 2:
            raise ValueError(f"Expected 2D input matrix, got shape {x_mat.shape}.")
        if self.feature_dim > 0 and x_mat.shape[1] != self.feature_dim:
            raise ValueError(
                f"Feature dimension mismatch for '{self.cluster_id}': "
                f"got {x_mat.shape[1]}, expected {self.feature_dim} (poolings={self.poolings})."
            )
        return x_mat

    def _ensure_go_dicts(self) -> tuple[dict[str, set[str]], dict[str, set[str]], dict[str, Any]]:
        if self._go_dicts_cache is not None:
            return self._go_dicts_cache
        if self.obo_path is None or not self.obo_path.exists():
            raise FileNotFoundError(
                f"`go-basic.obo` is required for `normalize_go=True` on '{self.cluster_id}', "
                f"but was not found (checked {self.obo_path})."
            )
        from proteo_prism.gene_ontology import create_ontology_dictionaries_full

        self._go_dicts_cache = create_ontology_dictionaries_full(str(self.obo_path))
        return self._go_dicts_cache

    def predict(
        self,
        X: np.ndarray | dict[str, np.ndarray],
        *,
        weights: Sequence[float] | None = None,
        normalize_go: bool = False,
        return_split_predictions: bool = False,
        offload_after_predict: bool = True,
    ) -> np.ndarray | tuple[np.ndarray, dict[str, np.ndarray]]:
        """
        Run GPU inference across all `K` Py-Boost split models, average their post-processed
        probabilities, and optionally apply GO True-Path hierarchy post-processing
        (`proteo_prism.gene_ontology.calc_normalized_y_pred`).
        """
        import cupy as cp
        from proteo_prism.gene_ontology import calc_normalized_y_pred

        x_mat = self._prepare_x(X)
        n_rows = int(x_mat.shape[0])

        if weights is not None:
            w_arr = np.asarray(weights, dtype=np.float64)
            if w_arr.shape != (self.n_splits,):
                raise ValueError(
                    f"Expected `weights` of length {self.n_splits}, got {w_arr.shape}."
                )
            w_sum = float(w_arr.sum())
            if w_sum <= 0.0 or np.any(w_arr < 0.0):
                raise ValueError("`weights` must be non-negative with positive sum.")
            norm_weights = (w_arr / w_sum).tolist()
        else:
            norm_weights = [1.0 / float(self.n_splits)] * self.n_splits

        if n_rows == 0:
            empty = np.empty((0, self.n_targets), dtype=np.float32)
            if return_split_predictions:
                return empty, {f"split_{fk}": empty.copy() for fk, _ in self.fold_models}
            return empty

        acc = np.zeros((n_rows, self.n_targets), dtype=np.float64)
        per_split: dict[str, np.ndarray] = {}

        for w_k, (fold_k, model) in zip(norm_weights, self.fold_models):
            try:
                pred_k = np.asarray(model.predict(x_mat), dtype=np.float32)
            finally:
                if offload_after_predict:
                    model.to_cpu()
                    cp.get_default_memory_pool().free_all_blocks()

            acc += w_k * pred_k.astype(np.float64)
            if return_split_predictions:
                per_split[f"split_{fold_k}"] = pred_k

        ensemble_mean = acc.astype(np.float32)

        if normalize_go and not self.is_deeploc:
            parents_dict, children_dict, go_sortings = self._ensure_go_dicts()
            ensemble_mean = np.asarray(
                calc_normalized_y_pred(
                    ensemble_mean,
                    self.target_labels,
                    parents_dict,
                    children_dict,
                    go_sortings[self.task],
                ),
                dtype=np.float32,
            )

        if return_split_predictions:
            return ensemble_mean, per_split
        return ensemble_mean

    def offload_to_cpu(self) -> None:
        """Move all loaded Py-Boost trees back to host RAM and release CuPy memory pool blocks."""
        import cupy as cp

        for _, model in self.fold_models:
            model.to_cpu()
        cp.get_default_memory_pool().free_all_blocks()

    def __repr__(self) -> str:
        return (
            f"PyBoostGPUClusterMetaModel(cluster_id={self.cluster_id!r}, task={self.task!r}, "
            f"splits={self.active_splits}, feature_dim={self.feature_dim}, n_targets={self.n_targets})"
        )
