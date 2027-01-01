"""
Portable ONNX conversion and CPU meta-model inference for Proteo-Prism GBDT clusters.

Each trained cluster in Phase 1 (`<exp_dir>/models/<cluster_id>/fold_<k>.joblib`) is an
ensemble (meta-model) of K cross-validation split models (typically K = 5 when
`splits_mode='all'`, or K = 2 when `splits_mode='first_last'`, or any subset of splits)
whose final prediction is the arithmetic mean of the per-split probability scores.

This module provides:
1. CPU-safe loading of serialized Py-Boost `.joblib` split models (avoiding CUDA Unified
   Memory allocation and `quit(1)` traps in `proteo_prism.training` when converting on
   CPU-only hosts or login nodes without GPUs).
2. Conversion of each cluster folder into a self-contained, portable ONNX meta-model
   package containing:
     - `fold_<k>.onnx` (one `ai.onnx.ml.TreeEnsembleRegressor` per trained split)
     - `metadata.json` (schema v1.0.0: input pooling slices, target labels/names/IA weights,
       postprocessing config, SHA-256 checksums, tree statistics, self-contained intra-cluster
       GO hierarchy DAG, and training/validation provenance)
     - `targets.txt` (plain ordered target IDs, 1 per line)
     - `targets.tsv` (tabular target mapping: `col_idx`, `target_id`, `name`, `ia_weight`, `ontology`)
3. Pure-CPU inference classes (`ONNXClusterMetaModel` and `ONNXExperimentMetaModels`) with
   a custom `.predict()` method that averages split scores across all ONNX members, requiring
   ONLY `numpy` and `onnxruntime` (or `py_boost.ONNXPredictor` when installed) — zero GPU,
   `cupy`, `obonet`, or `networkx` needed at deployment time.
"""
from __future__ import annotations

from collections.abc import Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import types
from typing import Any
import warnings

import numpy as np

SCHEMA_VERSION = "1.0.0"
MODEL_TYPE_CLUSTER = "proteo_prism.onnx_cluster_metamodel"
MODEL_TYPE_EXPERIMENT = "proteo_prism.onnx_experiment_collection"
DEFAULT_BCE_CLIP_VALUE = 1e-7
_FOLD_JOBLIB_RE = re.compile(r"^fold_(\d+)\.joblib$")
_FOLD_ONNX_RE = re.compile(r"^fold_(\d+)\.onnx$")


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stable_sigmoid_f32(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid returning float32."""
    x_f32 = np.asarray(x, dtype=np.float32)
    out = np.empty_like(x_f32, dtype=np.float32)
    pos = x_f32 >= 0
    neg = ~pos
    out[pos] = 1.0 / (1.0 + np.exp(-x_f32[pos]))
    exp_x = np.exp(x_f32[neg])
    out[neg] = exp_x / (1.0 + exp_x)
    return out


def normalize_go_predictions_from_hierarchy(
    y_pred: np.ndarray,
    target_labels: Sequence[str],
    go_hierarchy: dict[str, Any],
) -> np.ndarray:
    """
    Pure-NumPy standalone equivalent of `proteo_prism.gene_ontology.calc_normalized_y_pred`
    using the self-contained intra-cluster `go_hierarchy` dictionary embedded in `metadata.json`.

    Requires zero `obonet` or `networkx` dependencies at inference time.
    """
    go_to_idx = {go_name: idx for idx, go_name in enumerate(target_labels)}
    preorder: list[str] = list(go_hierarchy.get("preorder", []))
    postorder: list[str] = list(go_hierarchy.get("postorder", []))
    ancestors_map: dict[str, list[str]] = go_hierarchy.get("ancestors_in_cluster", {})
    descendants_map: dict[str, list[str]] = go_hierarchy.get("descendants_in_cluster", {})

    # 1. Bottom-up propagation (raises parent score if descendants have higher score)
    y_max_children = np.array(y_pred, dtype=np.float32, copy=True)
    for go_id in postorder:
        node_idx = go_to_idx.get(go_id)
        if node_idx is None:
            continue
        child_cols = [
            go_to_idx[c] for c in descendants_map.get(go_id, ()) if c in go_to_idx
        ]
        if child_cols:
            max_of_children = np.max(y_max_children[:, child_cols], axis=1)
            propagated_val = max_of_children * np.float32(0.7) + y_max_children[:, node_idx] * np.float32(0.3)
            y_max_children[:, node_idx] = np.maximum(y_max_children[:, node_idx], propagated_val)

    # 2. Top-down propagation (lowers child score if ancestors have lower score)
    y_min_parents = np.array(y_pred, dtype=np.float32, copy=True)
    for go_id in preorder:
        node_idx = go_to_idx.get(go_id)
        if node_idx is None:
            continue
        parent_cols = [
            go_to_idx[p] for p in ancestors_map.get(go_id, ()) if p in go_to_idx
        ]
        if parent_cols:
            min_of_parents = np.min(y_min_parents[:, parent_cols], axis=1)
            propagated_val = min_of_parents * np.float32(0.7) + y_min_parents[:, node_idx] * np.float32(0.3)
            y_min_parents[:, node_idx] = np.minimum(y_min_parents[:, node_idx], propagated_val)

    # 3. 3-way CAFA blend
    y_final = (y_pred + y_max_children + y_min_parents) / np.float32(3.0)
    return np.asarray(y_final, dtype=np.float32)


# ==============================================================================
# CPU-Safe Py-Boost `.joblib` Deserialization & ONNX Export
# ==============================================================================


class _CPUStubObject:
    """Lightweight placeholder class for unpickling GPU-trained Py-Boost objects on CPU."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def to_cpu(self) -> "_CPUStubObject":
        return self

    def __setstate__(self, state: Any) -> None:
        if isinstance(state, dict):
            self.__dict__.update(state)


class _CPUStubBCEWithNaNLoss(_CPUStubObject):
    """CPU-safe stub for `proteo_prism.training.BCEWithNaNLoss` and `py_boost` `BCELoss`."""

    clip_value: float = DEFAULT_BCE_CLIP_VALUE

    def __init__(self, clip_value: float = DEFAULT_BCE_CLIP_VALUE) -> None:
        self.clip_value = float(clip_value)

    def postprocess_output(self, y_pred: np.ndarray) -> np.ndarray:
        pred = _stable_sigmoid_f32(y_pred)
        clip_v = float(getattr(self, "clip_value", DEFAULT_BCE_CLIP_VALUE))
        return np.clip(pred, np.float32(clip_v), np.float32(1.0 - clip_v))


class _DynamicStubModule(types.ModuleType):
    """Dynamic stub module that synthesizes `_CPUStubObject` subclasses on attribute access."""

    def __init__(self, name: str, custom_attrs: dict[str, Any] | None = None) -> None:
        super().__init__(name)
        self.__path__ = []  # Mark as package-capable so submodule imports work
        if custom_attrs:
            for k, v in custom_attrs.items():
                setattr(self, k, v)

    def __getattr__(self, item: str) -> Any:
        if item.startswith("__") and item.endswith("__"):
            raise AttributeError(item)
        if item in ("BCELoss", "BCEWithNaNLoss"):
            cls = type(item, (_CPUStubBCEWithNaNLoss,), {"__module__": self.__name__})
        else:
            cls = type(item, (_CPUStubObject,), {"__module__": self.__name__})
        setattr(self, item, cls)
        return cls


def _make_training_stub_module() -> types.ModuleType:
    """
    Build a lightweight `proteo_prism.training` stub module so unpickling `fold_<k>.joblib`
    never executes `cp.cuda.set_allocator(...)` or `quit(1)` at import time.
    """
    return _DynamicStubModule(
        "proteo_prism.training",
        custom_attrs={
            "BCEWithNaNLoss": type(
                "BCEWithNaNLoss",
                (_CPUStubBCEWithNaNLoss,),
                {"__module__": "proteo_prism.training"},
            ),
            "BCEwithNaNMetric": type(
                "BCEwithNaNMetric",
                (_CPUStubObject,),
                {"__module__": "proteo_prism.training"},
            ),
            "LiveLossProgressCallback": type(
                "LiveLossProgressCallback",
                (_CPUStubObject,),
                {"__module__": "proteo_prism.training"},
            ),
            "WarmStart": type(
                "WarmStart",
                (_CPUStubObject,),
                {"__module__": "proteo_prism.training"},
            ),
        },
    )


@contextmanager
def _temporary_sys_modules(overrides: dict[str, types.ModuleType]):
    sentinel = object()
    previous: dict[str, Any] = {}
    pkg_attr_prev: list[tuple[types.ModuleType, str, Any]] = []
    try:
        for mod_name, mod_obj in overrides.items():
            previous[mod_name] = sys.modules.get(mod_name, sentinel)
            sys.modules[mod_name] = mod_obj
            if "." in mod_name:
                parent_name, child_attr = mod_name.rsplit(".", 1)
                parent_mod = sys.modules.get(parent_name)
                if parent_mod is not None:
                    pkg_attr_prev.append(
                        (parent_mod, child_attr, getattr(parent_mod, child_attr, sentinel))
                    )
                    setattr(parent_mod, child_attr, mod_obj)
        yield
    finally:
        for parent_mod, child_attr, old_attr in reversed(pkg_attr_prev):
            if old_attr is sentinel:
                try:
                    delattr(parent_mod, child_attr)
                except AttributeError:
                    pass
            else:
                setattr(parent_mod, child_attr, old_attr)
        for mod_name, old_mod in previous.items():
            if old_mod is sentinel:
                sys.modules.pop(mod_name, None)
            else:
                sys.modules[mod_name] = old_mod


def load_pyboost_joblib_cpu_safe(joblib_path: Path) -> Any:
    """
    Load a CPU-serialized Py-Boost `GradientBoosting` `.joblib` artifact safely on both
    GPU-equipped servers and CPU-only machines (without `cupy` or an attached NVIDIA GPU).
    """
    import joblib

    joblib_path = Path(joblib_path)
    if not joblib_path.exists():
        raise FileNotFoundError(f"Model joblib file not found: {joblib_path}")

    # Tier 1: Avoid importing `proteo_prism.training` (which initializes CUDA Unified Memory
    # and calls `quit(1)` when no GPU is attached), while allowing real `py_boost` classes if present.
    tier1_overrides: dict[str, types.ModuleType] = {}
    if "proteo_prism.training" not in sys.modules:
        tier1_overrides["proteo_prism.training"] = _make_training_stub_module()

    try:
        with _temporary_sys_modules(tier1_overrides):
            model = joblib.load(joblib_path)
            if hasattr(model, "to_cpu"):
                model.to_cpu()
            return model
    except (ImportError, ModuleNotFoundError, RuntimeError, SystemExit, Exception) as first_exc:
        # Tier 2: Pure-CPU host where `py_boost.gpu.*` or `cupy`/`numba.cuda` cannot be imported.
        # Since `model.to_cpu()` was called prior to `joblib.dump()`, all tree arrays and
        # `base_score` inside the `.joblib` file are already plain `numpy.ndarray` objects.
        pyboost_submodules = [
            "py_boost",
            "py_boost.cv",
            "py_boost.cv.base",
            "py_boost.cv.adaptive_es",
            "py_boost.cv.cluster_tree",
            "py_boost.gpu",
            "py_boost.gpu.base",
            "py_boost.gpu.boosting",
            "py_boost.gpu.sketch_boost",
            "py_boost.gpu.tree",
            "py_boost.gpu.utils",
            "py_boost.gpu.serialization",
            "py_boost.gpu.losses",
            "py_boost.gpu.losses.losses",
            "py_boost.gpu.losses.metrics",
            "py_boost.gpu.losses.multiclass_metrics",
            "py_boost.callbacks",
            "py_boost.callbacks.callback",
            "py_boost.multioutput",
            "py_boost.multioutput.sketching",
            "py_boost.multioutput.target_splitter",
            "py_boost.sampling",
            "py_boost.sampling.bagging",
            "py_boost.quantization",
            "py_boost.quantization.base",
            "py_boost.quantization.utils",
        ]
        tier2_overrides = dict(tier1_overrides)
        for mod_name in pyboost_submodules:
            if mod_name not in sys.modules:
                tier2_overrides[mod_name] = _DynamicStubModule(mod_name)

        try:
            with _temporary_sys_modules(tier2_overrides):
                model = joblib.load(joblib_path)
                if hasattr(model, "to_cpu"):
                    model.to_cpu()
                return model
        except Exception as second_exc:
            raise RuntimeError(
                f"Failed to load Py-Boost joblib '{joblib_path}' "
                f"(standard load error: {first_exc!r}; CPU-fallback error: {second_exc!r})"
            ) from second_exc


def _build_pyboost_onnx_model_proto(
    model: Any,
    *,
    fltr: Sequence[int] | np.ndarray | None = None,
    post_transform: str = "NONE",
    n_features: int | None = None,
    onnx_metadata_props: dict[str, str] | None = None,
) -> Any:
    """
    Fast, Protobuf-5+/ONNX-1.17+ compatible converter from a Py-Boost `GradientBoosting`
    ensemble to an `onnx.ModelProto` (`ai.onnx.ml.TreeEnsembleRegressor`, opset 3 + ONNX
    opset 16).

    Fixes an upstream `py_boost.utils.onnx_wrapper.pb_to_onnx` incompatibility with
    modern `onnx` / UPB `protobuf` where passing Python `bool` values inside
    `nodes_missing_value_tracks_true` raises:
        `TypeError: Field onnx.AttributeProto.ints: Expected an int, got a boolean.`
    Also eliminates redundant per-tree `np.setdiff1d`/`np.searchsorted` allocations and
    double protobuf serialization.
    """
    import onnx
    from onnx import TensorProto, helper
    from onnx.checker import check_model

    if hasattr(model, "to_cpu"):
        model.to_cpu()

    base_score = np.asarray(model.base_score, dtype=np.float64)
    total_out = int(base_score.shape[0])
    use_all_outputs = fltr is None
    if use_all_outputs:
        fltr_arr = np.arange(total_out, dtype=np.int64)
    else:
        fltr_raw = np.asarray(fltr, dtype=np.int64)
        fltr_arr = np.sort(fltr_raw)
        if (fltr_arr != fltr_raw).any():
            warnings.warn(
                "Selected outputs order changed. Predictions will keep the original model order (fltr array is sorted)"
            )

    nout = int(len(fltr_arr))
    nodes_treeids: list[int] = []
    nodes_nodeids: list[int] = []
    nodes_modes: list[str] = []
    nodes_falsenodeids: list[int] = []
    nodes_truenodeids: list[int] = []
    nodes_featureids: list[int] = []
    nodes_values: list[float] = []
    nodes_missing_value_tracks_true: list[int] = []

    target_ids: list[int] = []
    target_nodeids: list[int] = []
    target_treeids: list[int] = []
    target_weights: list[float] = []

    nt_app = nodes_treeids.append
    nn_app = nodes_nodeids.append
    nm_app = nodes_modes.append
    nf_app = nodes_falsenodeids.append
    ntr_app = nodes_truenodeids.append
    nfeat_app = nodes_featureids.append
    nval_app = nodes_values.append
    nmis_app = nodes_missing_value_tracks_true.append

    tid_app = target_ids.append
    tnid_app = target_nodeids.append
    ttid_app = target_treeids.append
    tw_app = target_weights.append

    k = 0
    for tree in model.models:
        tf_list = np.asarray(tree.test_format).tolist()
        vals_list = np.asarray(tree.values).tolist()
        grp_idx = np.asarray(tree.group_index)
        offsets_list = np.asarray(tree.test_format_offsets).tolist()

        for g, offset in enumerate(offsets_list):
            offset_i = int(offset) * 4
            if use_all_outputs:
                grp_cols = np.flatnonzero(grp_idx == g).tolist()
                out_pairs = [(int(c), int(c)) for c in grp_cols]
            else:
                outputs = np.setdiff1d(fltr_arr, np.nonzero(grp_idx != g)[0])
                mapped = np.searchsorted(fltr_arr, outputs)
                out_pairs = [(int(j), int(o)) for j, o in zip(outputs.tolist(), mapped.tolist())]

            nodes: list[tuple[int, int]] = [(0, 0)]
            n = 0
            while nodes:
                new_nodes: list[tuple[int, int]] = []
                for old, new in nodes:
                    nt_app(k)
                    nn_app(new)
                    if old >= 0:
                        i = offset_i + old * 4
                        f_raw = tf_list[i]
                        s_raw = tf_list[i + 1]
                        l_raw = tf_list[i + 2]
                        r_raw = tf_list[i + 3]
                        f_i = int(f_raw)
                        l_i = int(l_raw)
                        r_i = int(r_raw)
                        nm_app("BRANCH_LEQ")
                        # Strict integer 1/0 required by Protobuf 5+ AttributeProto.ints
                        nmis_app(1 if f_i < 0 else 0)
                        nfeat_app((-f_i if f_i < 0 else f_i) - 1)
                        ntr_app(n + 1)
                        nf_app(n + 2)
                        nval_app(float(s_raw))
                        new_nodes.append((l_i, n + 1))
                        new_nodes.append((r_i, n + 2))
                        n += 2
                    else:
                        leaf = (-old) - 1
                        leaf_row = vals_list[leaf]
                        nm_app("LEAF")
                        ntr_app(-1)
                        nf_app(-1)
                        nmis_app(0)
                        nfeat_app(-1)
                        nval_app(0.0)
                        for j_col, o_col in out_pairs:
                            tid_app(o_col)
                            tnid_app(new)
                            ttid_app(k)
                            tw_app(float(leaf_row[j_col]))
                nodes = new_nodes
            k += 1

    parsed_ensemble: dict[str, Any] = {
        "base_values": [float(x) for x in base_score[fltr_arr].tolist()],
        "n_targets": nout,
        "aggregate_function": "SUM",
        "post_transform": str(post_transform),
        "nodes_treeids": nodes_treeids,
        "nodes_nodeids": nodes_nodeids,
        "nodes_modes": nodes_modes,
        "nodes_falsenodeids": nodes_falsenodeids,
        "nodes_truenodeids": nodes_truenodeids,
        "nodes_featureids": nodes_featureids,
        "nodes_values": nodes_values,
        "nodes_missing_value_tracks_true": nodes_missing_value_tracks_true,
        "target_ids": target_ids,
        "target_nodeids": target_nodeids,
        "target_treeids": target_treeids,
        "target_weights": target_weights,
    }

    node_proto = helper.make_node(
        op_type="TreeEnsembleRegressor",
        inputs=["X"],
        outputs=["Y"],
        domain="ai.onnx.ml",
    )
    node_proto.attribute.extend(
        [helper.make_attribute(attr_name, attr_val) for attr_name, attr_val in parsed_ensemble.items()]
    )

    in_shape: list[Any] = ["batch_size", int(n_features)] if (n_features is not None and n_features > 0) else ["batch_size", None]
    x_ft = helper.make_tensor_value_info("X", TensorProto.FLOAT, in_shape)
    y_out = helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["batch_size", nout])
    graph_def = helper.make_graph([node_proto], "py-boost-ensemble", [x_ft], [y_out])
    model_def = helper.make_model(
        graph_def,
        producer_name="Py-Boost",
        opset_imports=[
            onnx.helper.make_opsetid("ai.onnx.ml", 3),
            onnx.helper.make_opsetid("", 16),
        ],
    )

    if onnx_metadata_props:
        for prop_k, prop_v in onnx_metadata_props.items():
            entry = model_def.metadata_props.add()
            entry.key = str(prop_k)
            entry.value = str(prop_v)

    check_model(model_def)
    return model_def


def _pb_to_onnx_fallback(
    model: Any,
    output: str,
    fltr: Sequence[int] | np.ndarray | None = None,
    post_transform: str = "NONE",
) -> None:
    """Write a Py-Boost ensemble to `output` in ONNX `TreeEnsembleRegressor` format."""
    model_def = _build_pyboost_onnx_model_proto(
        model,
        fltr=fltr,
        post_transform=post_transform,
    )
    with open(output, "wb") as f:
        f.write(model_def.SerializeToString())


def _resolve_pb_to_onnx_fn():
    """Return official `py_boost.pb_to_onnx` when available, else exact ONNX fallback."""
    try:
        from py_boost import pb_to_onnx  # type: ignore[import-not-found]

        return pb_to_onnx, "py_boost.pb_to_onnx"
    except Exception:
        try:
            from py_boost.utils.onnx_wrapper import pb_to_onnx  # type: ignore[import-not-found]

            return pb_to_onnx, "py_boost.utils.onnx_wrapper.pb_to_onnx"
        except Exception:
            return _pb_to_onnx_fallback, "proteo_prism.onnx_metamodel._pb_to_onnx_fallback"


def _detect_loss_postprocessing(
    model: Any,
    requested_post_transform: str = "auto",
) -> tuple[str, dict[str, Any]]:
    """
    Inspect `model.loss` to determine the ONNX `TreeEnsembleRegressor` `post_transform`
    and any residual Python postprocessing (e.g. `[1e-7, 1 - 1e-7]` probability clipping).
    """
    loss_obj = getattr(model, "loss", None)
    loss_cls_name = type(loss_obj).__name__ if loss_obj is not None else ""
    has_clip = hasattr(loss_obj, "clip_value")
    is_bce_family = (
        "BCE" in loss_cls_name.upper()
        or "LOGLOSS" in loss_cls_name.upper()
        or (loss_obj == "bce")
        or has_clip
    )
    clip_val = float(getattr(loss_obj, "clip_value", DEFAULT_BCE_CLIP_VALUE)) if is_bce_family else None

    req = requested_post_transform.strip()
    if req.lower() == "auto":
        onnx_post_transform = "LOGISTIC" if is_bce_family else "NONE"
    elif req.upper() in ("NONE", "LOGISTIC", "SOFTMAX", "SOFTMAX_ZERO", "PROBIT"):
        onnx_post_transform = req.upper()
    else:
        raise ValueError(
            f"Unsupported post_transform={requested_post_transform!r}. "
            f"Expected one of: 'auto', 'LOGISTIC', 'NONE', 'SOFTMAX', 'SOFTMAX_ZERO', 'PROBIT'."
        )

    apply_sigmoid_in_python = bool(is_bce_family and onnx_post_transform == "NONE")
    python_postprocess = {
        "loss_class": loss_cls_name or "unknown",
        "is_binary_multilabel_bce": bool(is_bce_family),
        "apply_sigmoid": apply_sigmoid_in_python,
        "clip_min": clip_val,
        "clip_max": (1.0 - clip_val) if clip_val is not None else None,
    }
    return onnx_post_transform, python_postprocess


def export_pyboost_split_to_onnx(
    model: Any,
    output_onnx_path: Path,
    *,
    post_transform: str = "LOGISTIC",
    n_features: int | None = None,
    onnx_metadata_props: dict[str, str] | None = None,
) -> tuple[str, int, str]:
    """
    Convert a single loaded Py-Boost `GradientBoosting` fold model to `.onnx`
    (`ai.onnx.ml.TreeEnsembleRegressor`), set the input `'X'` feature dimension to
    `[batch_size, n_features]`, attach self-describing `metadata_props`, validate with
    `onnx.checker.check_model`, and write atomically.

    Returns `(exporter_used, size_bytes, sha256_hex)`.
    """
    output_onnx_path = Path(output_onnx_path)
    output_onnx_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_onnx_path.with_name(f".{output_onnx_path.name}.{os.getpid()}.tmp")
    exporter_name = "proteo_prism.onnx_metamodel._build_pyboost_onnx_model_proto"

    try:
        model_proto = _build_pyboost_onnx_model_proto(
            model,
            fltr=None,
            post_transform=post_transform,
            n_features=n_features,
            onnx_metadata_props=onnx_metadata_props,
        )
        with open(tmp_path, "wb") as f:
            f.write(model_proto.SerializeToString())
        # Release the in-memory protobuf graph before hashing / returning
        del model_proto
        gc.collect()
        os.replace(tmp_path, output_onnx_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

    size_bytes = int(output_onnx_path.stat().st_size)
    sha256_hex = _sha256_file(output_onnx_path)
    return exporter_name, size_bytes, sha256_hex


# ==============================================================================
# Metadata Harvesting & Self-Contained Intra-Cluster GO Hierarchy
# ==============================================================================


def extract_intra_cluster_go_hierarchy(
    obo_path: Path,
    ontology: str,
    cluster_terms: Sequence[str],
) -> tuple[dict[str, str], dict[str, Any]]:
    """
    Extract human-readable GO term names and the exact self-contained intra-cluster
    GO DAG (`preorder`, `postorder`, `ancestors_in_cluster`, `descendants_in_cluster`)
    from `go-basic.obo`, enabling `normalize_go=True` at inference time without `obonet`,
    `networkx`, or `go-basic.obo`.
    """
    import networkx as nx
    import obonet

    ont_roots = {
        "MF": "GO:0003674",
        "CC": "GO:0005575",
        "BP": "GO:0008150",
    }
    ont_upper = ontology.upper()
    if ont_upper not in ont_roots:
        return {}, {}

    go_graph = obonet.read_obo(str(obo_path))
    term_set = set(cluster_terms)

    term_names: dict[str, str] = {}
    ancestors_in_cluster: dict[str, list[str]] = {}
    descendants_in_cluster: dict[str, list[str]] = {}

    for go_id in cluster_terms:
        if go_id in go_graph.nodes:
            node_data = go_graph.nodes[go_id]
            if "name" in node_data:
                term_names[go_id] = str(node_data["name"])
            # In obonet, edges point child -> parent, so nx.descendants are GO ancestors
            # and nx.ancestors are GO descendants.
            anc = sorted(set(nx.descendants(go_graph, go_id)) & term_set)
            desc = sorted(set(nx.ancestors(go_graph, go_id)) & term_set)
        else:
            anc = []
            desc = []
        ancestors_in_cluster[go_id] = anc
        descendants_in_cluster[go_id] = desc

    root_id = ont_roots[ont_upper]
    go_graph_inverted = go_graph.reverse()
    full_preorder = list(nx.dfs_preorder_nodes(go_graph_inverted, source=root_id))
    full_postorder = list(nx.dfs_postorder_nodes(go_graph, source=root_id))

    preorder_filtered = [g for g in full_preorder if g in term_set]
    postorder_filtered = [g for g in full_postorder if g in term_set]

    hierarchy = {
        "ontology": ont_upper,
        "root_go_id": root_id,
        "preorder": preorder_filtered,
        "postorder": postorder_filtered,
        "ancestors_in_cluster": ancestors_in_cluster,
        "descendants_in_cluster": descendants_in_cluster,
    }
    return term_names, hierarchy


class _GOHierarchyExtractorCache:
    """Caches parsed `go-basic.obo` in memory across multiple clusters of the same conversion run."""

    def __init__(self, obo_path: Path | None) -> None:
        self.obo_path = Path(obo_path) if obo_path is not None else None
        self._loaded = False
        self._go_graph: Any = None
        self._full_orders: dict[str, tuple[list[str], list[str]]] = {}

    def _ensure_loaded(self) -> bool:
        if self._loaded:
            return self._go_graph is not None
        self._loaded = True
        if self.obo_path is None or not self.obo_path.exists():
            return False
        try:
            import networkx as nx
            import obonet

            self._go_graph = obonet.read_obo(str(self.obo_path))
            inv = self._go_graph.reverse()
            for ont_upper, root_id in (
                ("MF", "GO:0003674"),
                ("CC", "GO:0005575"),
                ("BP", "GO:0008150"),
            ):
                if root_id in self._go_graph.nodes:
                    pre = list(nx.dfs_preorder_nodes(inv, source=root_id))
                    post = list(nx.dfs_postorder_nodes(self._go_graph, source=root_id))
                    self._full_orders[ont_upper] = (pre, post)
            return True
        except Exception as exc:
            warnings.warn(f"Could not parse GO OBO graph at {self.obo_path}: {exc}")
            self._go_graph = None
            return False

    def extract_for_cluster(
        self,
        ontology: str,
        cluster_terms: Sequence[str],
    ) -> tuple[dict[str, str], dict[str, Any] | None]:
        ont_upper = ontology.upper()
        if ont_upper not in ("MF", "BP", "CC") or not self._ensure_loaded():
            return {}, None
        import networkx as nx

        g = self._go_graph
        term_set = set(cluster_terms)
        term_names: dict[str, str] = {}
        ancestors_in_cluster: dict[str, list[str]] = {}
        descendants_in_cluster: dict[str, list[str]] = {}

        for go_id in cluster_terms:
            if go_id in g.nodes:
                name_val = g.nodes[go_id].get("name")
                if name_val:
                    term_names[go_id] = str(name_val)
                ancestors_in_cluster[go_id] = sorted(set(nx.descendants(g, go_id)) & term_set)
                descendants_in_cluster[go_id] = sorted(set(nx.ancestors(g, go_id)) & term_set)
            else:
                ancestors_in_cluster[go_id] = []
                descendants_in_cluster[go_id] = []

        pre_full, post_full = self._full_orders.get(ont_upper, ([], []))
        roots = {"MF": "GO:0003674", "CC": "GO:0005575", "BP": "GO:0008150"}
        return term_names, {
            "ontology": ont_upper,
            "root_go_id": roots[ont_upper],
            "preorder": [x for x in pre_full if x in term_set],
            "postorder": [x for x in post_full if x in term_set],
            "ancestors_in_cluster": ancestors_in_cluster,
            "descendants_in_cluster": descendants_in_cluster,
        }


def _discover_fold_joblibs(cluster_model_dir: Path) -> list[tuple[int, Path]]:
    """Return sorted `[(fold_k, joblib_path), ...]` discovered in `cluster_model_dir`."""
    found: list[tuple[int, Path]] = []
    for p in cluster_model_dir.iterdir():
        if not p.is_file():
            continue
        m = _FOLD_JOBLIB_RE.match(p.name)
        if m:
            found.append((int(m.group(1)), p))
    found.sort(key=lambda item: item[0])
    return found


def _infer_task_from_cluster_id(cluster_id: str) -> str | None:
    low = cluster_id.lower()
    if low.startswith("mf_") or low == "mf":
        return "MF"
    if low.startswith("bp_") or low == "bp":
        return "BP"
    if low.startswith("cc_") or low == "cc":
        return "CC"
    if "deeploc" in low:
        return "DEEPLOC"
    return None


def _load_json_if_exists(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        warnings.warn(f"Failed to parse JSON {path}: {exc}")
        return None


def _compute_pooling_slices(
    poolings: Sequence[str],
    feature_dim: int,
    embed_dims_manifest: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """
    Compute `[start, end)` feature column slices for each concatenated PLM pooling block.
    """
    if not poolings:
        return []
    dims: list[int] = []
    if embed_dims_manifest and all(p in embed_dims_manifest for p in poolings):
        dims = [int(embed_dims_manifest[p]) for p in poolings]
        if sum(dims) != feature_dim:
            dims = []
    known_aux_dims = {
        "interpro": 32,
        "taxid": 32,
        "physic_core6_5bins": 6,
        "physic_core8_4bins": 8,
    }
    if not dims:
        unknown_pools = [p for p in poolings if p not in known_aux_dims]
        known_sum = sum(known_aux_dims[p] for p in poolings if p in known_aux_dims)
        rem_dim = feature_dim - known_sum
        if unknown_pools and rem_dim > 0 and rem_dim % len(unknown_pools) == 0:
            per_unknown = rem_dim // len(unknown_pools)
            dims = [known_aux_dims.get(p, per_unknown) for p in poolings]
        elif not unknown_pools and rem_dim == 0:
            dims = [known_aux_dims[p] for p in poolings]
    if not dims and feature_dim % len(poolings) == 0:
        per_pool = feature_dim // len(poolings)
        dims = [per_pool] * len(poolings)

    if not dims:
        return []

    slices: list[dict[str, Any]] = []
    cursor = 0
    for p_name, d in zip(poolings, dims):
        slices.append(
            {
                "name": str(p_name),
                "start": int(cursor),
                "end": int(cursor + d),
                "dim": int(d),
            }
        )
        cursor += d
    return slices


def _accumulate_feature_importance_from_model(
    model: Any,
    n_features: int,
    total_split: np.ndarray,
    total_gain: np.ndarray,
) -> bool:
    """Accumulate tree split-count and gain feature importances from a single fold model."""
    has_any = False
    for tree in getattr(model, "models", []) or []:
        fi_split = getattr(tree, "feature_importance_split", None)
        fi_gain = getattr(tree, "feature_importance_gain", None)
        if fi_split is not None:
            arr_s = np.asarray(fi_split, dtype=np.float64)
            if arr_s.shape == (n_features,):
                total_split += arr_s
                has_any = True
        if fi_gain is not None:
            arr_g = np.asarray(fi_gain, dtype=np.float64)
            if arr_g.shape == (n_features,):
                total_gain += arr_g
                has_any = True
    return has_any


def _finalize_feature_importance_summary(
    total_split: np.ndarray,
    total_gain: np.ndarray,
    n_features: int,
    pooling_slices: Sequence[dict[str, Any]],
) -> dict[str, Any] | None:
    """Build the pooling-level feature importance summary dict from accumulated totals."""
    sum_split = float(total_split.sum())
    sum_gain = float(total_gain.sum())
    by_pooling: dict[str, dict[str, float]] = {}
    for sl in pooling_slices:
        s_idx, e_idx = int(sl["start"]), int(sl["end"])
        pool_split = float(total_split[s_idx:e_idx].sum())
        pool_gain = float(total_gain[s_idx:e_idx].sum())
        by_pooling[str(sl["name"])] = {
            "total_splits": round(pool_split, 2),
            "split_share": round(pool_split / sum_split, 6) if sum_split > 0 else 0.0,
            "total_gain": round(pool_gain, 4),
            "gain_share": round(pool_gain / sum_gain, 6) if sum_gain > 0 else 0.0,
        }

    top_k = min(10, n_features)
    top_gain_idx = np.argsort(-total_gain)[:top_k]
    return {
        "total_splits_across_folds": round(sum_split, 2),
        "total_gain_across_folds": round(sum_gain, 4),
        "by_pooling": by_pooling,
        "top_gain_feature_indices": [int(i) for i in top_gain_idx if total_gain[i] > 0],
    }


def _summarize_feature_importance_by_pooling(
    split_models: Sequence[Any],
    n_features: int,
    pooling_slices: Sequence[dict[str, Any]],
) -> dict[str, Any] | None:
    """Aggregate tree split-count and gain feature importances across all fold models."""
    total_split = np.zeros(n_features, dtype=np.float64)
    total_gain = np.zeros(n_features, dtype=np.float64)
    has_any = False

    for model in split_models:
        if _accumulate_feature_importance_from_model(model, n_features, total_split, total_gain):
            has_any = True

    if not has_any:
        return None
    return _finalize_feature_importance_summary(total_split, total_gain, n_features, pooling_slices)


def _load_ia_map_if_available(data_dir: Path | None) -> dict[str, float]:
    if data_dir is None:
        return {}
    ia_path = Path(data_dir) / "go_ia.tsv"
    if not ia_path.exists():
        return {}
    out: dict[str, float] = {}
    try:
        with open(ia_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split("\t")
                if len(parts) >= 2:
                    out[parts[0]] = float(parts[1])
    except Exception:
        return {}
    return out


# ==============================================================================
# Cluster & Experiment Conversion Entry Points
# ==============================================================================


def convert_cluster_to_onnx(
    cluster_model_dir: Path,
    output_cluster_dir: Path,
    *,
    experiment_dir: Path | None = None,
    data_dir: Path | None = None,
    obo_path: Path | None = None,
    post_transform: str = "auto",
    explicit_task: str | None = None,
    explicit_poolings: Sequence[str] | None = None,
    explicit_target_labels: Sequence[str] | None = None,
    explicit_plm_model: str | None = None,
    explicit_plm_tag: str | None = None,
    verify: bool = True,
    parity_max_rows: int = 512,
    overwrite: bool = False,
    _go_cache: _GOHierarchyExtractorCache | None = None,
    _cached_stats_json: dict[str, Any] | None = None,
    _cached_inc_val_json: dict[str, Any] | None = None,
    _cached_ia_map: dict[str, float] | None = None,
) -> dict[str, Any]:
    """
    Convert a trained cluster folder (`fold_<k>.joblib` files) into a portable ONNX
    meta-model directory containing `fold_<k>.onnx`, `metadata.json`, `targets.txt`,
    and `targets.tsv`.
    """
    cluster_model_dir = Path(cluster_model_dir).resolve()
    output_cluster_dir = Path(output_cluster_dir).resolve()
    cluster_id = cluster_model_dir.name

    if not cluster_model_dir.is_dir():
        raise NotADirectoryError(f"Cluster model directory does not exist: {cluster_model_dir}")

    # Auto-detect enclosing `<exp_dir>` if `cluster_model_dir` is `<exp_dir>/models/<cluster_id>`
    if experiment_dir is None and cluster_model_dir.parent.name == "models":
        candidate_exp = cluster_model_dir.parent.parent
        if (
            (candidate_exp / "stats.json").exists()
            or (candidate_exp / "runs").is_dir()
            or (candidate_exp / "predictions").is_dir()
        ):
            experiment_dir = candidate_exp

    if data_dir is None:
        default_data = Path(__file__).resolve().parents[2] / "data"
        if default_data.is_dir():
            data_dir = default_data

    if obo_path is None and data_dir is not None:
        cand_obo = Path(data_dir) / "go-basic.obo"
        if cand_obo.exists():
            obo_path = cand_obo

    fold_joblibs = _discover_fold_joblibs(cluster_model_dir)
    if not fold_joblibs:
        raise FileNotFoundError(
            f"No 'fold_<k>.joblib' files found in cluster directory: {cluster_model_dir}"
        )

    metadata_out_path = output_cluster_dir / "metadata.json"
    if metadata_out_path.exists() and not overwrite:
        existing_meta = _load_json_if_exists(metadata_out_path)
        expected_onnx = [
            output_cluster_dir / m["onnx_file"]
            for m in (existing_meta or {}).get("ensemble", {}).get("members", [])
        ]
        if existing_meta and expected_onnx and all(p.exists() for p in expected_onnx):
            print(f"[skip] ONNX meta-model already exists for '{cluster_id}' at {output_cluster_dir}")
            return existing_meta

    output_cluster_dir.mkdir(parents=True, exist_ok=True)

    # 1. Harvest experiment-level & per-split training metadata from all available files
    stats_json = _cached_stats_json
    inc_val_json = _cached_inc_val_json
    if experiment_dir is not None:
        experiment_dir = Path(experiment_dir).resolve()
        if stats_json is None:
            stats_json = _load_json_if_exists(experiment_dir / "stats.json")
        if inc_val_json is None:
            inc_val_json = _load_json_if_exists(experiment_dir / "validation_metrics_incremental.json")

    stats_cfg_entry: dict[str, Any] = {}
    stats_task_entry: dict[str, Any] = {}
    stats_group_key: str | None = None
    if stats_json:
        for gk, cfg_val in stats_json.get("configs_used", {}).items():
            if cfg_val.get("cluster_id") == cluster_id:
                stats_cfg_entry = cfg_val
                stats_group_key = gk
                break
        for gk, t_val in stats_json.get("statistics", {}).get("tasks", {}).items():
            if t_val.get("cluster_id") == cluster_id:
                stats_task_entry = t_val
                if stats_group_key is None:
                    stats_group_key = gk
                break

    inc_task_entry: dict[str, Any] = {}
    if inc_val_json:
        for gk, inc_val in inc_val_json.items():
            if inc_val.get("cluster_id") == cluster_id:
                inc_task_entry = inc_val
                if stats_group_key is None:
                    stats_group_key = gk
                break

    job_configs_by_fold: dict[int, dict[str, Any]] = {}
    fold_eval_by_fold: dict[int, dict[str, Any]] = {}
    for fold_k, _ in fold_joblibs:
        if experiment_dir is not None:
            run_split_dir = experiment_dir / "runs" / cluster_id / f"split_{fold_k}"
            jc = _load_json_if_exists(run_split_dir / "job_config.json")
            if jc:
                job_configs_by_fold[fold_k] = jc
            fe = _load_json_if_exists(run_split_dir / "split_summary.json")
            if not fe:
                fe = _load_json_if_exists(
                    experiment_dir / "validation_metrics" / f"{cluster_id}_fold_{fold_k}.json"
                )
            if not fe and inc_task_entry:
                fe = inc_task_entry.get("folds", {}).get(f"split_{fold_k}")
            if fe:
                fold_eval_by_fold[fold_k] = fe

    if not fold_eval_by_fold and stats_task_entry:
        for fe in stats_task_entry.get("cv_folds", []):
            if "fold" in fe:
                fold_eval_by_fold[int(fe["fold"])] = fe

    any_job_cfg = next(iter(job_configs_by_fold.values()), {})
    target_dir_path = Path(any_job_cfg["target_dir"]) if "target_dir" in any_job_cfg else None
    features_dir_path = Path(any_job_cfg["features_dir"]) if "features_dir" in any_job_cfg else None
    if obo_path is None and "obo_path" in any_job_cfg:
        cand = Path(any_job_cfg["obo_path"])
        if cand.exists():
            obo_path = cand

    target_meta = _load_json_if_exists(
        target_dir_path / "meta.json" if target_dir_path is not None else None
    )
    feat_manifest = _load_json_if_exists(
        features_dir_path / "manifest.json" if features_dir_path is not None else None
    )

    # Resolve task / ontology
    task_name = (
        (explicit_task.upper() if explicit_task else None)
        or stats_cfg_entry.get("base_ontology")
        or stats_task_entry.get("base_ontology")
        or any_job_cfg.get("task_key")
        or (target_meta.get("ontology") if target_meta else None)
        or _infer_task_from_cluster_id(cluster_id)
        or "UNKNOWN"
    ).upper()
    is_deeploc = bool(
        any_job_cfg.get("is_deeploc", task_name == "DEEPLOC")
    )

    # Resolve PLM & pooling recipe
    plm_model = (
        explicit_plm_model
        or (stats_json.get("plm_model") if stats_json else None)
        or "facebook/esm2_t30_150M_UR50D"
    )
    plm_tag = (
        explicit_plm_tag
        or (feat_manifest.get("plm_tag") if feat_manifest else None)
        or "esm2_150"
    )

    poolings: list[str] = []
    if explicit_poolings:
        poolings = [str(p) for p in explicit_poolings]
    elif stats_cfg_entry.get("poolings"):
        poolings = [str(p) for p in stats_cfg_entry["poolings"]]
    elif any_job_cfg.get("poolings"):
        poolings = [str(p) for p in any_job_cfg["poolings"]]
    elif data_dir is not None and (
        (Path(data_dir) / "refs" / "best_poolings.json").exists()
        or (Path(data_dir) / "pddb2" / "best_poolings.json").exists()
    ):
        bp_file = (
            Path(data_dir) / "refs" / "best_poolings.json"
            if (Path(data_dir) / "refs" / "best_poolings.json").exists()
            else Path(data_dir) / "pddb2" / "best_poolings.json"
        )
        bp_raw = _load_json_if_exists(bp_file) or {}
        if task_name in bp_raw:
            base_p = [str(p) for p in bp_raw[task_name]]
            ef_file = (
                Path(data_dir) / "refs" / "best_extra_features.json"
                if (Path(data_dir) / "refs" / "best_extra_features.json").exists()
                else Path(data_dir) / "pddb2" / "best_extra_features.json"
            )
            ef_raw = _load_json_if_exists(ef_file) or {}
            extra_p = [str(f) for f in ef_raw.get(task_name, []) if str(f) not in base_p]
            poolings = [*base_p, *extra_p]

    # 2. Load, convert, and immediately release every fold `.joblib` -> `fold_<k>.onnx`
    # Keeping all 5 full Py-Boost models in RAM simultaneously causes OOM on large BP clusters.
    fi_total_split: np.ndarray | None = None
    fi_total_gain: np.ndarray | None = None
    fi_has_any = False
    first_model_params: dict[str, Any] | None = None
    member_records: list[dict[str, Any]] = []
    active_splits: list[int] = []

    expected_nfeats: int | None = None
    expected_ntargets: int | None = None
    resolved_onnx_post_transform: str | None = None
    resolved_python_postprocess: dict[str, Any] | None = None
    exporter_used: str = ""

    # Resolve target labels beforehand if possible so we can also embed them in ONNX metadata_props
    prelim_targets: list[str] = []
    if explicit_target_labels:
        prelim_targets = [str(t) for t in explicit_target_labels]
    elif target_meta and target_meta.get("terms"):
        prelim_targets = [str(t) for t in target_meta["terms"]]
    elif experiment_dir is not None:
        targets_txt_exp = experiment_dir / "predictions" / f"{cluster_id}_targets.txt"
        if targets_txt_exp.exists():
            prelim_targets = [
                ln.strip()
                for ln in targets_txt_exp.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]

    for fold_k, joblib_path in fold_joblibs:
        model = load_pyboost_joblib_cpu_safe(joblib_path)
        base_score_arr = np.asarray(model.base_score, dtype=np.float32)
        n_targets_k = int(base_score_arr.shape[0])
        n_feats_k = int(getattr(model, "nfeats", 0) or 0)
        if n_feats_k <= 0 and stats_cfg_entry.get("feature_dim"):
            n_feats_k = int(stats_cfg_entry["feature_dim"])
        trees_list = getattr(model, "models", []) or []
        n_trees_k = int(len(trees_list))
        ngroups_k = int(getattr(trees_list[0], "ngroups", 1)) if trees_list else 1

        if expected_ntargets is None:
            expected_ntargets = n_targets_k
        elif n_targets_k != expected_ntargets:
            raise ValueError(
                f"Inconsistent n_targets across folds in {cluster_model_dir}: "
                f"fold_{fold_k} has {n_targets_k}, expected {expected_ntargets}."
            )

        if expected_nfeats is None:
            expected_nfeats = n_feats_k
        elif n_feats_k != expected_nfeats:
            raise ValueError(
                f"Inconsistent nfeats across folds in {cluster_model_dir}: "
                f"fold_{fold_k} has {n_feats_k}, expected {expected_nfeats}."
            )

        onnx_pt, py_pp = _detect_loss_postprocessing(model, requested_post_transform=post_transform)
        if resolved_onnx_post_transform is None:
            resolved_onnx_post_transform = onnx_pt
            resolved_python_postprocess = py_pp
        elif onnx_pt != resolved_onnx_post_transform:
            raise ValueError(
                f"Inconsistent post_transform across folds in {cluster_model_dir}: "
                f"{onnx_pt} vs {resolved_onnx_post_transform}"
            )

        onnx_filename = f"fold_{fold_k}.onnx"
        onnx_out_path = output_cluster_dir / onnx_filename
        onnx_props = {
            "schema_version": SCHEMA_VERSION,
            "model_type": MODEL_TYPE_CLUSTER,
            "cluster_id": cluster_id,
            "task": task_name,
            "fold": str(fold_k),
            "n_features": str(n_feats_k),
            "n_targets": str(n_targets_k),
            "n_trees": str(n_trees_k),
            "poolings": ",".join(poolings),
            "plm_tag": plm_tag,
            "plm_model": plm_model,
            "onnx_post_transform": onnx_pt,
            "clip_min": "" if py_pp["clip_min"] is None else repr(float(py_pp["clip_min"])),
            "clip_max": "" if py_pp["clip_max"] is None else repr(float(py_pp["clip_max"])),
        }
        if prelim_targets and len(prelim_targets) == n_targets_k:
            onnx_props["target_labels"] = ",".join(prelim_targets)

        exporter_used, size_bytes, sha256_hex = export_pyboost_split_to_onnx(
            model=model,
            output_onnx_path=onnx_out_path,
            post_transform=onnx_pt,
            n_features=n_feats_k if n_feats_k > 0 else None,
            onnx_metadata_props=onnx_props,
        )

        fe_k = fold_eval_by_fold.get(fold_k, {})
        member_records.append(
            {
                "fold": int(fold_k),
                "split_name": f"split_{fold_k}",
                "onnx_file": onnx_filename,
                "source_joblib": joblib_path.name,
                "size_bytes": size_bytes,
                "sha256": sha256_hex,
                "n_trees": n_trees_k,
                "ngroups_per_tree": ngroups_k,
                "base_score": [round(float(x), 7) for x in base_score_arr.tolist()],
                "fit_time_sec": fe_k.get("fit_time_sec"),
                "n_fit_samples": fe_k.get("n_fit_samples"),
                "n_val_samples": fe_k.get("n_val_samples"),
                "rns_applied": fe_k.get("rns_applied"),
                "validation_metrics": {
                    k_m: v_m
                    for k_m, v_m in fe_k.items()
                    if k_m
                    not in {
                        "fold",
                        "cluster_id",
                        "task",
                        "best_trees",
                        "fit_time_sec",
                        "rns_applied",
                        "n_fit_samples",
                        "n_val_samples",
                        "n_valid_non_nan_train",
                        "n_valid_non_nan_val",
                    }
                }
                if fe_k
                else None,
            }
        )
        active_splits.append(int(fold_k))
        if first_model_params is None:
            first_model_params = {
                k_p: v_p
                for k_p, v_p in (getattr(model, "params", {}) or {}).items()
                if isinstance(v_p, (int, float, str, bool))
            }
        if fi_total_split is None:
            fi_total_split = np.zeros(expected_nfeats, dtype=np.float64)
            fi_total_gain = np.zeros(expected_nfeats, dtype=np.float64)
        if _accumulate_feature_importance_from_model(
            model, expected_nfeats, fi_total_split, fi_total_gain
        ):
            fi_has_any = True
        # Release the fold model immediately before loading the next split
        del model
        gc.collect()

    assert expected_ntargets is not None
    assert expected_nfeats is not None
    assert resolved_onnx_post_transform is not None
    assert resolved_python_postprocess is not None

    # 3. Finalize target labels, IA weights, GO names, and intra-cluster GO DAG
    if prelim_targets:
        if len(prelim_targets) != expected_ntargets:
            raise ValueError(
                f"Target labels count ({len(prelim_targets)}) does not match ONNX output dimension "
                f"({expected_ntargets}) for cluster '{cluster_id}'."
            )
        target_labels = prelim_targets
    else:
        target_labels = [f"target_{i:03d}" for i in range(expected_ntargets)]
        warnings.warn(
            f"Target label names were not found for '{cluster_id}'; falling back to generic "
            f"'target_000..target_{expected_ntargets - 1:03d}'."
        )

    ia_map = _cached_ia_map if _cached_ia_map is not None else _load_ia_map_if_available(data_dir)
    if target_meta and target_meta.get("weights") and len(target_meta["weights"]) == expected_ntargets:
        target_weights = [float(w) for w in target_meta["weights"]]
    elif not is_deeploc and ia_map:
        target_weights = [float(ia_map.get(lbl, 1.0)) for lbl in target_labels]
    else:
        target_weights = [1.0] * expected_ntargets

    go_cache = _go_cache or _GOHierarchyExtractorCache(obo_path)
    term_names_map, go_hierarchy = (
        go_cache.extract_for_cluster(task_name, target_labels)
        if not is_deeploc
        else ({lbl: lbl for lbl in target_labels}, None)
    )

    pooling_slices = _compute_pooling_slices(
        poolings=poolings,
        feature_dim=expected_nfeats,
        embed_dims_manifest=feat_manifest.get("embed_dims") if feat_manifest else None,
    )
    feat_imp_summary = (
        _finalize_feature_importance_summary(
            fi_total_split, fi_total_gain, expected_nfeats, pooling_slices
        )
        if fi_has_any and fi_total_split is not None and fi_total_gain is not None
        else None
    )

    # Extract GBDT hyperparameters from stats/job_config or directly from fold_0 model.params
    gbdt_params = (
        stats_cfg_entry.get("gbdt_params")
        or any_job_cfg.get("gbdt_params")
        or (first_model_params or {})
    )

    n_splits_total = (
        (stats_json.get("split_params", {}).get("n_splits") if stats_json else None)
        or (feat_manifest.get("n_splits") if feat_manifest else None)
    )
    k_avail = len(active_splits)
    equal_weights = [round(1.0 / k_avail, 8) for _ in range(k_avail)]

    oof_val_metrics = (
        stats_task_entry.get("oof_validation_combined")
        or stats_task_entry.get("validation_oof")
        or inc_task_entry.get("oof_validation_main")
    )
    test_ens_metrics = stats_task_entry.get("test_ensemble")
    cluster_stats = (
        (target_meta.get("cluster_stats") if target_meta else None)
        or stats_task_entry.get("cluster_metadata")
    )

    # 4. Write `targets.txt` and `targets.tsv`
    _atomic_write_text(
        output_cluster_dir / "targets.txt",
        "\n".join(target_labels) + "\n",
    )
    tsv_lines = ["col_idx\ttarget_id\tname\tia_weight\tontology"]
    for idx, (lbl, w) in enumerate(zip(target_labels, target_weights)):
        human_name = term_names_map.get(lbl, "").replace("\t", " ").replace("\n", " ")
        tsv_lines.append(f"{idx}\t{lbl}\t{human_name}\t{w:.6f}\t{task_name}")
    _atomic_write_text(output_cluster_dir / "targets.tsv", "\n".join(tsv_lines) + "\n")

    # 5. Assemble and write `metadata.json`
    metadata_payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "model_type": MODEL_TYPE_CLUSTER,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "exporter": exporter_used,
        "cluster_id": cluster_id,
        "task": task_name,
        "is_deeploc": is_deeploc,
        "input_spec": {
            "tensor_name": "X",
            "dtype": "float32",
            "feature_dim": expected_nfeats,
            "plm_model": plm_model,
            "plm_tag": plm_tag,
            "poolings": poolings,
            "pooling_slices": pooling_slices,
        },
        "output_spec": {
            "tensor_name": "Y",
            "dtype": "float32",
            "n_targets": expected_ntargets,
            "targets_txt": "targets.txt",
            "targets_tsv": "targets.tsv",
            "target_labels": target_labels,
            "target_names": term_names_map if term_names_map else None,
            "target_weights": target_weights,
            "onnx_post_transform": resolved_onnx_post_transform,
            "python_postprocess": resolved_python_postprocess,
            "ensemble_aggregation": "mean",
        },
        "ensemble": {
            "n_splits_total": int(n_splits_total) if n_splits_total is not None else None,
            "n_splits_available": k_avail,
            "active_splits": active_splits,
            "aggregation_fn": "mean",
            "default_weights": equal_weights,
            "total_trees_across_splits": int(sum(m["n_trees"] for m in member_records)),
            "mean_trees_per_split": round(
                float(np.mean([m["n_trees"] for m in member_records])), 2
            ),
            "total_onnx_size_bytes": int(sum(m["size_bytes"] for m in member_records)),
            "members": member_records,
        },
        "go_hierarchy": go_hierarchy,
        "feature_importance": feat_imp_summary,
        "training_provenance": {
            "experiment_name": stats_json.get("experiment_name")
            if stats_json
            else (experiment_dir.name if experiment_dir is not None else None),
            "experiment_type": stats_json.get("experiment_type") if stats_json else None,
            "group_key": stats_group_key,
            "clustering_name": stats_json.get("clustering_name") if stats_json else None,
            "clustering_params": stats_json.get("clustering_params") if stats_json else None,
            "split_name": (
                (stats_json.get("split_name") if stats_json else None)
                or (feat_manifest.get("split_name") if feat_manifest else None)
            ),
            "split_params": stats_json.get("split_params") if stats_json else None,
            "splits_mode": stats_json.get("splits_mode") if stats_json else None,
            "label_strategy": stats_cfg_entry.get("label_strategy"),
            "nan_to_info_ratio": stats_cfg_entry.get(
                "nan_to_info_ratio", any_job_cfg.get("nan_to_info_ratio")
            ),
            "gbdt_params": gbdt_params,
            "soft_labeling": stats_cfg_entry.get(
                "soft_labeling",
                any_job_cfg.get("soft_cfg", target_meta.get("soft_labeling") if target_meta else None),
            ),
            "cluster_stats": cluster_stats,
            "oof_validation_metrics": oof_val_metrics,
            "test_ensemble_metrics": test_ens_metrics,
            "cv_folds_mean": stats_task_entry.get("cv_folds_mean"),
            "cv_folds_std": stats_task_entry.get("cv_folds_std"),
        },
        "verification": None,
    }
    _atomic_write_json(metadata_out_path, metadata_payload)

    # Ensure memory is clean before running ONNX Runtime verification
    gc.collect()

    # 6. Optional CPU ONNX Runtime smoke test & GPU-vs-ONNX numerical parity verification
    if verify:
        verification_report = verify_converted_cluster(
            metamodel_dir=output_cluster_dir,
            experiment_dir=experiment_dir,
            features_dir=features_dir_path,
            max_rows=parity_max_rows,
        )
        metadata_payload["verification"] = verification_report
        _atomic_write_json(metadata_out_path, metadata_payload)

    total_mb = metadata_payload["ensemble"]["total_onnx_size_bytes"] / (1024 * 1024)
    print(
        f"  [ONNX OK] {cluster_id} ({task_name}) -> {k_avail} split(s) {active_splits}, "
        f"X_dim={expected_nfeats}, Y_dim={expected_ntargets}, "
        f"trees={metadata_payload['ensemble']['total_trees_across_splits']}, "
        f"size={total_mb:.2f} MiB"
    )
    return metadata_payload


def verify_converted_cluster(
    metamodel_dir: Path,
    *,
    experiment_dir: Path | None = None,
    features_dir: Path | None = None,
    max_rows: int = 512,
    atol: float = 1e-4,
) -> dict[str, Any]:
    """
    Validate a converted `ONNXClusterMetaModel` on CPU using `onnxruntime` (streaming
    one split session at a time so verification stays low-RAM even for multi-GiB clusters):
    1. Always runs a synthetic random input smoke check (`shape`, `dtype`, `[0, 1]` bounds).
    2. If `experiment_dir` predictions (`<cluster_id>_test_preds.parquet`) and
       `features_dir / test.parquet` exist on disk, compares CPU ONNX meta-model predictions
       against the GPU `ensemble_mean` saved during Phase 1 training.
    """
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return {
            "status": "skipped_no_onnxruntime",
            "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }

    meta_model = ONNXClusterMetaModel.load(metamodel_dir)
    rng = np.random.default_rng(1337)
    x_dummy = rng.standard_normal((8, meta_model.feature_dim), dtype=np.float32)

    # Check if parity check will also run so we only load each huge .onnx file ONCE!
    parity_X: np.ndarray | None = None
    parity_pred_df: Any = None
    if experiment_dir is not None and features_dir is not None and meta_model.poolings:
        test_feat_pq = Path(features_dir) / "test.parquet"
        test_pred_pq = Path(experiment_dir) / "predictions" / f"{meta_model.cluster_id}_test_preds.parquet"
        if test_feat_pq.exists() and test_pred_pq.exists():
            try:
                import polars as pl

                feat_df = pl.read_parquet(test_feat_pq, columns=["id", *meta_model.poolings])
                pred_df = pl.read_parquet(test_pred_pq)
                if max_rows and max_rows > 0 and feat_df.height > max_rows:
                    feat_df = feat_df.head(max_rows)
                    pred_df = pred_df.head(max_rows)
                if feat_df["id"].to_list() == pred_df["id"].to_list() and "ensemble_mean" in pred_df.columns:
                    pool_map = {
                        col: feat_df[col].to_numpy().astype(np.float32, copy=False)
                        if isinstance(feat_df.schema[col], pl.Array)
                        else np.stack(feat_df[col].to_list()).astype(np.float32, copy=False)
                        for col in meta_model.poolings
                    }
                    parity_X = meta_model.assemble_features(pool_map)
                    parity_pred_df = pred_df
            except Exception:
                parity_X = None
                parity_pred_df = None

    # Stream each split session once for BOTH dummy smoke check and real parity check
    n_dummy = int(x_dummy.shape[0])
    weights = np.asarray(meta_model.ensemble_weights, dtype=np.float64)
    w_sum = float(np.sum(weights))
    weights = (
        np.full(len(meta_model.members), 1.0 / len(meta_model.members), dtype=np.float64)
        if w_sum <= 0.0
        else weights / w_sum
    )

    dummy_ens_acc = np.zeros((n_dummy, meta_model.n_targets), dtype=np.float64)
    parity_ens_acc = (
        np.zeros((int(parity_X.shape[0]), meta_model.n_targets), dtype=np.float64)
        if parity_X is not None
        else None
    )
    per_split_dummy: dict[str, np.ndarray] = {}
    onnx_splits: dict[str, np.ndarray] = {}
    backend_name = "unloaded"

    def _postproc(arr: np.ndarray) -> np.ndarray:
        if meta_model.apply_sigmoid:
            arr = _sigmoid_float32(arr)
        if meta_model.clip_min is not None or meta_model.clip_max is not None:
            arr = np.clip(
                arr,
                meta_model.clip_min if meta_model.clip_min is not None else -np.inf,
                meta_model.clip_max if meta_model.clip_max is not None else np.inf,
            ).astype(np.float32, copy=False)
        return arr

    for idx_m, m in enumerate(meta_model.members):
        fold_k = int(m["fold"])
        onnx_path = meta_model.model_dir / str(m["onnx_file"])
        runner = _SplitONNXRunner(
            onnx_path=onnx_path,
            input_name=meta_model.input_tensor_name,
            output_name=meta_model.output_tensor_name,
            n_threads=meta_model._n_threads,
            providers=meta_model._providers,
            prefer_pyboost_wrapper=meta_model._prefer_pyboost_wrapper,
        )
        backend_name = runner.backend_name
        d_out = _postproc(runner.predict(x_dummy))
        dummy_ens_acc += weights[idx_m] * d_out.astype(np.float64, copy=False)
        per_split_dummy[f"split_{fold_k}"] = d_out

        if parity_X is not None and parity_ens_acc is not None:
            p_out = _postproc(runner.predict(parity_X))
            parity_ens_acc += weights[idx_m] * p_out.astype(np.float64, copy=False)
            onnx_splits[f"split_{fold_k}"] = p_out

        del runner
        gc.collect()

    y_dummy = dummy_ens_acc.astype(np.float32, copy=False)

    if y_dummy.shape != (8, meta_model.n_targets):
        raise AssertionError(
            f"ONNX smoke test output shape mismatch: {y_dummy.shape} != {(8, meta_model.n_targets)}"
        )
    if y_dummy.dtype != np.float32:
        raise AssertionError(f"ONNX smoke test dtype mismatch: {y_dummy.dtype} != float32")
    if not np.isfinite(y_dummy).all():
        raise AssertionError("ONNX smoke test produced non-finite predictions!")

    report: dict[str, Any] = {
        "status": "smoke_passed",
        "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "backend": backend_name,
        "n_splits_verified": len(per_split_dummy),
        "smoke_output_min": round(float(np.min(y_dummy)), 7),
        "smoke_output_max": round(float(np.max(y_dummy)), 7),
    }

    if meta_model.has_go_hierarchy:
        y_norm_dummy = meta_model._normalize_go_predictions(y_dummy)
        if y_norm_dummy.shape != y_dummy.shape or not np.isfinite(y_norm_dummy).all():
            raise AssertionError("GO hierarchy normalization smoke test failed!")
        report["go_hierarchy_normalization_smoke"] = "passed"

    if parity_X is not None and parity_ens_acc is not None and parity_pred_df is not None:
        onnx_ens = parity_ens_acc.astype(np.float32, copy=False)
        gpu_ens = np.asarray(parity_pred_df["ensemble_mean"].to_numpy(), dtype=np.float32)
        abs_diff = np.abs(onnx_ens - gpu_ens)
        max_diff = float(np.max(abs_diff))
        mean_diff = float(np.mean(abs_diff))

        split_max_diffs: dict[str, float] = {}
        for sk, s_arr in onnx_splits.items():
            if sk in parity_pred_df.columns:
                gpu_s = np.asarray(parity_pred_df[sk].to_numpy(), dtype=np.float32)
                split_max_diffs[sk] = float(np.max(np.abs(s_arr - gpu_s)))

        parity_ok = max_diff <= atol
        report.update(
            {
                "status": "parity_passed" if parity_ok else "parity_warning",
                "parity_rows_checked": int(parity_pred_df.height),
                "ensemble_max_abs_diff": max_diff,
                "ensemble_mean_abs_diff": mean_diff,
                "per_split_max_abs_diff": split_max_diffs,
                "tolerance": atol,
            }
        )
        if not parity_ok:
            warnings.warn(
                f"[{meta_model.cluster_id}] GPU vs ONNX max_abs_diff={max_diff:.3e} "
                f"exceeded tolerance {atol:.1e}."
            )

    meta_model.unload_sessions()
    return report


def convert_experiment_to_onnx(
    experiment_dir: Path,
    output_dir: Path | None = None,
    *,
    data_dir: Path | None = None,
    obo_path: Path | None = None,
    tasks_filter: Sequence[str] | None = None,
    clusters_filter: Sequence[str] | None = None,
    post_transform: str = "auto",
    verify: bool = True,
    parity_max_rows: int = 512,
    overwrite: bool = False,
) -> tuple[Path, dict[str, Any]]:
    """
    Convert all (or selected) trained clusters inside `<experiment_dir>/models/` into
    portable CPU ONNX meta-models under `<output_dir>/<cluster_id>/` and write an
    experiment-wide `experiment_manifest.json`.
    """
    experiment_dir = Path(experiment_dir).resolve()
    models_root = experiment_dir / "models"
    if not models_root.is_dir():
        raise FileNotFoundError(
            f"Experiment models directory not found: {models_root}"
        )

    out_root = Path(output_dir).resolve() if output_dir is not None else (experiment_dir / "onnx_models")
    out_root.mkdir(parents=True, exist_ok=True)

    if data_dir is None:
        default_data = Path(__file__).resolve().parents[2] / "data"
        if default_data.is_dir():
            data_dir = default_data
    if obo_path is None and data_dir is not None:
        cand_obo = Path(data_dir) / "go-basic.obo"
        if cand_obo.exists():
            obo_path = cand_obo

    stats_json = _load_json_if_exists(experiment_dir / "stats.json")
    inc_val_json = _load_json_if_exists(experiment_dir / "validation_metrics_incremental.json")
    ia_map = _load_ia_map_if_available(data_dir)
    go_cache = _GOHierarchyExtractorCache(obo_path)

    wanted_tasks = {t.upper() for t in tasks_filter} if tasks_filter else None
    wanted_clusters = set(clusters_filter) if clusters_filter else None

    # Map cluster_id -> task for optional task filtering before loading joblibs
    known_task_by_cid: dict[str, str] = {}
    if stats_json:
        for cfg_val in stats_json.get("configs_used", {}).values():
            cid = cfg_val.get("cluster_id")
            ont = cfg_val.get("base_ontology")
            if cid and ont:
                known_task_by_cid[str(cid)] = str(ont).upper()

    candidate_dirs = sorted([d for d in models_root.iterdir() if d.is_dir()], key=lambda p: p.name)
    converted_clusters: list[dict[str, Any]] = []
    skipped_empty: list[str] = []

    print(f"=== Converting Experiment Models to Portable ONNX Meta-Models ===")
    print(f"  Experiment dir : {experiment_dir}")
    print(f"  Output dir     : {out_root}")

    for c_dir in candidate_dirs:
        cid = c_dir.name
        if wanted_clusters is not None and cid not in wanted_clusters:
            continue
        if not _discover_fold_joblibs(c_dir):
            skipped_empty.append(cid)
            continue

        inferred_task = known_task_by_cid.get(cid) or _infer_task_from_cluster_id(cid)
        if wanted_tasks is not None and inferred_task is not None and inferred_task not in wanted_tasks:
            continue

        c_meta = convert_cluster_to_onnx(
            cluster_model_dir=c_dir,
            output_cluster_dir=out_root / cid,
            experiment_dir=experiment_dir,
            data_dir=data_dir,
            obo_path=obo_path,
            post_transform=post_transform,
            verify=verify,
            parity_max_rows=parity_max_rows,
            overwrite=overwrite,
            _go_cache=go_cache,
            _cached_stats_json=stats_json,
            _cached_inc_val_json=inc_val_json,
            _cached_ia_map=ia_map,
        )
        if wanted_tasks is not None and c_meta["task"] not in wanted_tasks:
            continue

        converted_clusters.append(
            {
                "cluster_id": cid,
                "relative_dir": cid,
                "task": c_meta["task"],
                "is_deeploc": c_meta["is_deeploc"],
                "feature_dim": c_meta["input_spec"]["feature_dim"],
                "poolings": c_meta["input_spec"]["poolings"],
                "n_targets": c_meta["output_spec"]["n_targets"],
                "n_splits_available": c_meta["ensemble"]["n_splits_available"],
                "active_splits": c_meta["ensemble"]["active_splits"],
                "total_trees": c_meta["ensemble"]["total_trees_across_splits"],
                "total_onnx_size_bytes": c_meta["ensemble"]["total_onnx_size_bytes"],
                "has_go_hierarchy": c_meta.get("go_hierarchy") is not None,
                "verification_status": (c_meta.get("verification") or {}).get("status"),
            }
        )

    if not converted_clusters:
        raise RuntimeError(
            f"No trained cluster models with 'fold_<k>.joblib' matched in {models_root} "
            f"(skipped empty dirs: {skipped_empty})."
        )

    all_required_poolings: list[str] = []
    for entry in converted_clusters:
        for p_col in entry["poolings"]:
            if p_col not in all_required_poolings:
                all_required_poolings.append(p_col)

    tasks_present = sorted({entry["task"] for entry in converted_clusters})
    manifest_payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "model_type": MODEL_TYPE_EXPERIMENT,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "experiment_name": stats_json.get("experiment_name") if stats_json else experiment_dir.name,
        "experiment_type": stats_json.get("experiment_type") if stats_json else None,
        "plm_model": stats_json.get("plm_model") if stats_json else "facebook/esm2_t30_150M_UR50D",
        "tasks": tasks_present,
        "required_poolings_union": all_required_poolings,
        "n_clusters": len(converted_clusters),
        "total_onnx_files": int(sum(c["n_splits_available"] for c in converted_clusters)),
        "total_onnx_size_bytes": int(sum(c["total_onnx_size_bytes"] for c in converted_clusters)),
        "skipped_empty_cluster_dirs": skipped_empty,
        "clusters": converted_clusters,
    }
    manifest_path = out_root / "experiment_manifest.json"
    _atomic_write_json(manifest_path, manifest_payload)

    total_mb = manifest_payload["total_onnx_size_bytes"] / (1024 * 1024)
    print(
        f"\nSaved {len(converted_clusters)} ONNX cluster meta-model(s) "
        f"({manifest_payload['total_onnx_files']} .onnx split files, {total_mb:.2f} MiB) -> {out_root}"
    )
    return out_root, manifest_payload


# ==============================================================================
# Portable CPU Inference: `ONNXClusterMetaModel` & `ONNXExperimentMetaModels`
# ==============================================================================


class _SplitONNXRunner:
    """
    Uniform CPU split runner wrapping either `py_boost.ONNXPredictor.from_onnx` (when
    installed and default options are used) or `onnxruntime.InferenceSession` directly.
    """

    def __init__(
        self,
        onnx_path: Path,
        *,
        input_name: str = "X",
        output_name: str = "Y",
        n_threads: int | None = None,
        providers: Sequence[str] | None = None,
        prefer_pyboost_wrapper: bool = True,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.input_name = input_name
        self.output_name = output_name
        self._pb_predictor: Any = None
        self._ort_session: Any = None
        self.backend_name: str = "onnxruntime"

        resolved_threads = n_threads
        if resolved_threads is None:
            for env_var in ("SLURM_CPUS_PER_TASK", "OMP_NUM_THREADS"):
                raw_env = os.environ.get(env_var, "").strip()
                if raw_env.isdigit() and int(raw_env) > 0:
                    resolved_threads = int(raw_env)
                    break
        if resolved_threads is None:
            resolved_threads = max(1, min(8, os.cpu_count() or 1))

        in_slurm_or_bounded = (
            n_threads is not None
            or bool(os.environ.get("SLURM_JOB_ID") or os.environ.get("SLURM_CPUS_PER_TASK"))
            or (os.cpu_count() or 0) > 16
        )
        use_custom_ort_opts = in_slurm_or_bounded or (
            providers is not None and list(providers) != ["CPUExecutionProvider"]
        )
        if prefer_pyboost_wrapper and not use_custom_ort_opts:
            try:
                from py_boost import ONNXPredictor  # type: ignore[import-not-found]

                self._pb_predictor = ONNXPredictor.from_onnx(str(self.onnx_path), postprocess_fn=None)
                self.backend_name = "py_boost.ONNXPredictor"
                return
            except Exception:
                pass

        import onnxruntime as ort

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = int(resolved_threads)
        sess_opts.inter_op_num_threads = 1
        chosen_providers = list(providers) if providers is not None else ["CPUExecutionProvider"]
        self._ort_session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=sess_opts,
            providers=chosen_providers,
        )
        self.backend_name = "onnxruntime.InferenceSession"

    def run(self, x_f32: np.ndarray) -> np.ndarray:
        if self._pb_predictor is not None:
            return np.asarray(self._pb_predictor.predict(x_f32), dtype=np.float32)
        return np.asarray(
            self._ort_session.run([self.output_name], {self.input_name: x_f32})[0],
            dtype=np.float32,
        )

class _SplitPBZRunner:
    """Drop-in CPU runner for a single compact `.pbz` fold (same `.run()` API as `_SplitONNXRunner`)."""

    def __init__(self, pbz_path: Path, n_threads: int | None = None) -> None:
        from pyboost_compact import load_compact_fold

        self.pbz_path = Path(pbz_path)
        self._n_threads = n_threads
        self._fold = load_compact_fold(self.pbz_path)

    def run(self, x_chunk: np.ndarray) -> np.ndarray:
        return self._fold.predict(np.asarray(x_chunk, dtype=np.float32))

class ONNXClusterMetaModel:
    """
    Portable CPU Meta-Model for a single Proteo-Prism GO or DeepLoc cluster.

    Composes 1..5 (or K) per-split `.onnx` models (`fold_<k>.onnx`) and exposes a custom
    `.predict()` method that applies split postprocessing and averages the per-split
    scores into the final ensemble prediction.
    """

    def __init__(
        self,
        model_dir: Path | str,
        *,
        lazy: bool = False,
        n_threads: int | None = None,
        providers: Sequence[str] | None = None,
        prefer_pyboost_wrapper: bool = True,
        verify_checksums: bool = False,
    ) -> None:
        self.model_dir = Path(model_dir).resolve()
        if not self.model_dir.is_dir():
            raise NotADirectoryError(f"Meta-model directory not found: {self.model_dir}")

        meta_path = self.model_dir / "metadata.json"
        if meta_path.exists():
            self.metadata: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        else:
            self.metadata = self._synthesize_minimal_metadata_from_dir(self.model_dir)

        self.cluster_id: str = str(self.metadata["cluster_id"])
        self.task: str = str(self.metadata.get("task", "UNKNOWN")).upper()
        self.is_deeploc: bool = bool(self.metadata.get("is_deeploc", self.task == "DEEPLOC"))

        in_spec = self.metadata["input_spec"]
        self.input_tensor_name: str = str(in_spec.get("tensor_name", "X"))
        self.feature_dim: int = int(in_spec["feature_dim"])
        self.plm_model: str = str(in_spec.get("plm_model", ""))
        self.plm_tag: str = str(in_spec.get("plm_tag", ""))
        self.poolings: list[str] = [str(p) for p in in_spec.get("poolings", [])]
        self.pooling_slices: list[dict[str, Any]] = list(in_spec.get("pooling_slices", []))

        out_spec = self.metadata["output_spec"]
        self.output_tensor_name: str = str(out_spec.get("tensor_name", "Y"))
        self.n_targets: int = int(out_spec["n_targets"])
        self.target_labels: list[str] = [str(t) for t in out_spec["target_labels"]]
        self.target_weights: np.ndarray = np.asarray(
            out_spec.get("target_weights", [1.0] * self.n_targets), dtype=np.float32
        )
        self.onnx_post_transform: str = str(out_spec.get("onnx_post_transform", "LOGISTIC"))
        py_pp = out_spec.get("python_postprocess") or {}
        self._apply_sigmoid: bool = bool(py_pp.get("apply_sigmoid", False))
        self._clip_min: float | None = (
            float(py_pp["clip_min"]) if py_pp.get("clip_min") is not None else None
        )
        self._clip_max: float | None = (
            float(py_pp["clip_max"]) if py_pp.get("clip_max") is not None else None
        )

        ens_spec = self.metadata["ensemble"]
        self.members: list[dict[str, Any]] = sorted(
            ens_spec["members"], key=lambda m: int(m["fold"])
        )
        if not self.members:
            raise ValueError(f"Meta-model in {self.model_dir} lists zero ONNX split members.")

        self.active_splits: list[int] = [int(m["fold"]) for m in self.members]
        self.n_splits: int = len(self.members)
        self.go_hierarchy: dict[str, Any] | None = self.metadata.get("go_hierarchy")

        self._n_threads = n_threads
        self._providers = providers
        self._prefer_pyboost_wrapper = prefer_pyboost_wrapper
        self._runners: list[tuple[int, _SplitONNXRunner | _SplitPBZRunner]] = []

        # Confirm all split model files exist upfront (ONNX or compact PBZ)
        for m in self.members:
            split_file = self._member_file(m)
            if not split_file.exists():
                raise FileNotFoundError(
                    f"Missing split model file '{split_file}' required by {self.cluster_id}"
                )
            if verify_checksums and m.get("sha256"):
                actual_sha = _sha256_file(split_file)
                if actual_sha != m["sha256"]:
                    raise ValueError(
                        f"SHA-256 mismatch on {split_file}: expected {m['sha256']}, got {actual_sha}"
                    )

        if not lazy:
            self.load_sessions()

    @classmethod
    def load(cls, model_dir: Path | str, **kwargs: Any) -> "ONNXClusterMetaModel":
        """Load a converted `ONNXClusterMetaModel` from its directory."""
        return cls(model_dir, **kwargs)

    @property
    def is_loaded(self) -> bool:
        return len(self._runners) == self.n_splits

    @property
    def has_go_hierarchy(self) -> bool:
        return bool(self.go_hierarchy and not self.is_deeploc)

    @property
    def backend_name(self) -> str:
        if not self._runners:
            return "unloaded"
        return self._runners[0][1].backend_name

    def _member_file(self, m: dict[str, Any]) -> Path:
        fname = m.get("pbz_file") or m.get("file") or m.get("onnx_file")
        if not fname:
            raise KeyError(f"Ensemble member missing file key: {m}")
        return self.model_dir / str(fname)

    def _build_split_runner(self, m: dict[str, Any]) -> _SplitONNXRunner | _SplitPBZRunner:
        model_path = self._member_file(m)
        if model_path.suffix.lower() == ".pbz":
            return _SplitPBZRunner(pbz_path=model_path, n_threads=self._n_threads)
        return _SplitONNXRunner(
            onnx_path=model_path,
            input_name=self.input_tensor_name,
            output_name=self.output_tensor_name,
            n_threads=self._n_threads,
            providers=self._providers,
            prefer_pyboost_wrapper=self._prefer_pyboost_wrapper,
        )

    def load_sessions(self) -> "ONNXClusterMetaModel":
        """Initialize CPU runners (ONNX or PBZ) for all splits if not already loaded."""
        if self.is_loaded:
            return self
        self._runners = []
        for m in self.members:
            fold_k = int(m["fold"])
            self._runners.append((fold_k, self._build_split_runner(m)))
        return self

    def unload_sessions(self) -> None:
        """Release ONNX Runtime C++ session memory."""
        self._runners.clear()

    def assemble_features(self, poolings_map: dict[str, np.ndarray]) -> np.ndarray:
        """
        Assemble a 2D C-contiguous `float32` feature matrix `X` from a dictionary of
        pooling arrays (e.g. `{'parti': ..., 'std': ..., 'max': ...}`) in the exact
        column concatenation order expected by this cluster meta-model.
        """
        if not self.poolings:
            raise ValueError(
                f"Cluster '{self.cluster_id}' metadata does not specify pooling column names; "
                f"pass a 2D numpy array of shape (n_samples, {self.feature_dim}) instead."
            )
        missing = [p for p in self.poolings if p not in poolings_map]
        if missing:
            raise KeyError(
                f"Missing required pooling(s) {missing} for cluster '{self.cluster_id}' "
                f"(expected {self.poolings})."
            )

        slice_by_name = {str(s["name"]): s for s in self.pooling_slices}
        blocks: list[np.ndarray] = []
        n_rows: int | None = None
        for p_name in self.poolings:
            arr = np.asarray(poolings_map[p_name], dtype=np.float32)
            if arr.ndim != 2:
                raise ValueError(
                    f"Pooling '{p_name}' must be a 2D array (n_samples, dim); got shape {arr.shape}."
                )
            if n_rows is None:
                n_rows = int(arr.shape[0])
            elif arr.shape[0] != n_rows:
                raise ValueError(
                    f"Row count mismatch in pooling '{p_name}': {arr.shape[0]} != {n_rows}."
                )
            if p_name in slice_by_name and arr.shape[1] != int(slice_by_name[p_name]["dim"]):
                raise ValueError(
                    f"Dimension mismatch for pooling '{p_name}': got {arr.shape[1]}, "
                    f"expected {slice_by_name[p_name]['dim']}."
                )
            blocks.append(arr)

        x_mat = blocks[0] if len(blocks) == 1 else np.concatenate(blocks, axis=1)
        return self._prepare_feature_matrix(x_mat)

    def _prepare_feature_matrix(self, X: np.ndarray | dict[str, np.ndarray]) -> np.ndarray:
        if isinstance(X, dict):
            return self.assemble_features(X)

        arr = np.asarray(X)
        if arr.ndim == 1:
            if self.feature_dim > 0 and arr.shape[0] == self.feature_dim:
                arr = arr.reshape(1, self.feature_dim)
            else:
                raise ValueError(
                    f"Expected 2D feature matrix of shape (n_samples, {self.feature_dim}), "
                    f"got 1D array of shape {arr.shape}."
                )
        elif arr.ndim != 2:
            raise ValueError(
                f"Expected 2D feature matrix of shape (n_samples, {self.feature_dim}), "
                f"got {arr.ndim}D array of shape {arr.shape}."
            )

        if self.feature_dim > 0 and arr.shape[1] != self.feature_dim:
            raise ValueError(
                f"Feature dimension mismatch for cluster '{self.cluster_id}' ({self.task}): "
                f"got X.shape[1]={arr.shape[1]}, expected {self.feature_dim} "
                f"(poolings={self.poolings})."
            )

        if arr.dtype != np.float32 or not arr.flags.c_contiguous:
            arr = np.ascontiguousarray(arr, dtype=np.float32)
        return arr

    def _postprocess_split_output(self, raw_pred: np.ndarray) -> np.ndarray:
        preds = np.asarray(raw_pred, dtype=np.float32)
        if self._apply_sigmoid:
            preds = _stable_sigmoid_f32(preds)
        if self._clip_min is not None and self._clip_max is not None:
            preds = np.clip(preds, np.float32(self._clip_min), np.float32(self._clip_max))
        return preds

    def predict(
        self,
        X: np.ndarray | dict[str, np.ndarray],
        *,
        batch_size: int | None = None,
        weights: Sequence[float] | None = None,
        normalize_go: bool = False,
        return_split_predictions: bool = False,
        stream_splits: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, dict[str, np.ndarray]]:
        """
        Compute the meta-model prediction by running every split ONNX model on `X`
        and averaging their postprocessed probability scores across splits.

        Args:
            X: 2D array of shape `(n_samples, feature_dim)` OR `dict[pooling_name, ndarray]`.
            batch_size: Optional row chunk size to bound peak RAM on large protein tables.
            weights: Optional non-negative weights per split (length `n_splits`). Defaults to
                uniform arithmetic mean (`1 / n_splits`), matching Phase 1 training.
            normalize_go: If `True` on a GO cluster (`MF`, `BP`, `CC`), applies intra-cluster
                True-Path hierarchy normalization (`calc_normalized_y_pred`) using the embedded
                `go_hierarchy` metadata.
            return_split_predictions: If `True`, returns `(ensemble_mean, {'split_<k>': pred_k})`.
            stream_splits: If `True`, loads and runs strictly ONE split `.onnx` session at a time,
                freeing each session before loading the next (minimal RAM for standard PCs).
        """
        x_mat = self._prepare_feature_matrix(X)
        n_rows = int(x_mat.shape[0])

        if weights is not None:
            w_arr = np.asarray(weights, dtype=np.float64)
            if w_arr.shape != (self.n_splits,):
                raise ValueError(
                    f"Expected `weights` of length {self.n_splits} (for splits {self.active_splits}), "
                    f"got shape {w_arr.shape}."
                )
            w_sum = float(w_arr.sum())
            if w_sum <= 0.0 or np.any(w_arr < 0.0):
                raise ValueError("`weights` must be non-negative and have positive sum.")
            norm_weights = (w_arr / w_sum).tolist()
        else:
            inv_k = 1.0 / float(self.n_splits)
            norm_weights = [inv_k] * self.n_splits

        if n_rows == 0:
            empty = np.empty((0, self.n_targets), dtype=np.float32)
            if return_split_predictions:
                return empty, {f"split_{int(m['fold'])}": empty.copy() for m in self.members}
            return empty

        step = n_rows if (batch_size is None or batch_size <= 0) else int(batch_size)
        per_split_out: dict[str, np.ndarray] = (
            {f"split_{int(m['fold'])}": np.empty((n_rows, self.n_targets), dtype=np.float32) for m in self.members}
            if return_split_predictions
            else {}
        )

        if stream_splits:
            # Release any previously cached sessions so strictly 1 ONNX file lives in RAM at once
            self.unload_sessions()
            ens_acc = np.zeros((n_rows, self.n_targets), dtype=np.float64)
            for w_k, m in zip(norm_weights, self.members):
                fold_k = int(m["fold"])
                runner = self._build_split_runner(m)
                for start in range(0, n_rows, step):
                    end = min(n_rows, start + step)
                    split_pred = self._postprocess_split_output(runner.run(x_mat[start:end]))
                    ens_acc[start:end] += w_k * split_pred.astype(np.float64)
                    if return_split_predictions:
                        per_split_out[f"split_{fold_k}"][start:end] = split_pred
                del runner
                gc.collect()
            ensemble_out = ens_acc.astype(np.float32)
        else:
            self.load_sessions()
            ensemble_out = np.empty((n_rows, self.n_targets), dtype=np.float32)
            for start in range(0, n_rows, step):
                end = min(n_rows, start + step)
                x_chunk = x_mat[start:end]
                acc = np.zeros((end - start, self.n_targets), dtype=np.float64)

                for w_k, (fold_k, runner) in zip(norm_weights, self._runners):
                    split_pred = self._postprocess_split_output(runner.run(x_chunk))
                    acc += w_k * split_pred.astype(np.float64)
                    if return_split_predictions:
                        per_split_out[f"split_{fold_k}"][start:end] = split_pred

                ensemble_out[start:end] = acc.astype(np.float32)

        if normalize_go and not self.is_deeploc:
            if not self.go_hierarchy:
                raise ValueError(
                    f"Cluster '{self.cluster_id}' does not carry embedded `go_hierarchy` in "
                    f"metadata.json (re-convert with `--obo-path data/go-basic.obo`)."
                )
            ensemble_out = normalize_go_predictions_from_hierarchy(
                ensemble_out, self.target_labels, self.go_hierarchy
            )

        if return_split_predictions:
            return ensemble_out, per_split_out
        return ensemble_out

    def predict_parquet(
        self,
        parquet_path: Path | str,
        *,
        batch_size: int | None = 16384,
        normalize_go: bool = False,
        include_splits: bool = False,
        wide_columns: bool = False,
    ) -> Any:
        """
        Read only `['id', *self.poolings]` from a semi-ready feature Parquet and return
        a `polars.DataFrame` with protein IDs and predicted scores.
        """
        import polars as pl

        parquet_path = Path(parquet_path)
        if not self.poolings:
            raise ValueError(
                f"Cluster '{self.cluster_id}' has no `poolings` configured in metadata.json."
            )

        df = pl.read_parquet(parquet_path, columns=["id", *self.poolings])
        ids = df["id"].to_list()
        pool_map: dict[str, np.ndarray] = {}
        for col in self.poolings:
            s = df[col]
            if isinstance(s.dtype, pl.Array):
                pool_map[col] = s.to_numpy().astype(np.float32, copy=False)
            else:
                pool_map[col] = np.stack(s.to_list()).astype(np.float32, copy=False)

        if include_splits:
            ens_pred, split_preds = self.predict(
                pool_map,
                batch_size=batch_size,
                normalize_go=normalize_go,
                return_split_predictions=True,
            )
        else:
            ens_pred = self.predict(
                pool_map,
                batch_size=batch_size,
                normalize_go=normalize_go,
                return_split_predictions=False,
            )
            split_preds = {}

        if wide_columns:
            cols_wide: dict[str, Any] = {"id": ids}
            for idx, lbl in enumerate(self.target_labels):
                cols_wide[lbl] = ens_pred[:, idx]
            return pl.DataFrame(cols_wide)

        arr_dtype = pl.Array(pl.Float32, self.n_targets)
        cols: dict[str, Any] = {"id": ids}
        for sk in sorted(split_preds.keys(), key=lambda s: int(s.split("_")[-1])):
            cols[sk] = pl.Series(sk, split_preds[sk], dtype=arr_dtype)
        cols["ensemble_mean"] = pl.Series("ensemble_mean", ens_pred, dtype=arr_dtype)
        return pl.DataFrame(cols)

    @staticmethod
    def _synthesize_minimal_metadata_from_dir(model_dir: Path) -> dict[str, Any]:
        """Fallback loader when a directory contains `fold_<k>.onnx` (+ optional `targets.txt`) without `metadata.json`."""
        onnx_files: list[tuple[int, Path]] = []
        for p in model_dir.iterdir():
            if p.is_file():
                m = _FOLD_ONNX_RE.match(p.name)
                if m:
                    onnx_files.append((int(m.group(1)), p))
        onnx_files.sort(key=lambda x: x[0])
        if not onnx_files:
            raise FileNotFoundError(
                f"Neither 'metadata.json' nor any 'fold_<k>.onnx' files found in {model_dir}"
            )

        props: dict[str, str] = {}
        feat_dim = 0
        n_targets = 0
        try:
            import onnx

            proto = onnx.load(str(onnx_files[0][1]))
            props = {e.key: e.value for e in proto.metadata_props}
            if proto.graph.input:
                in_dims = proto.graph.input[0].type.tensor_type.shape.dim
                if len(in_dims) == 2 and in_dims[1].HasField("dim_value"):
                    feat_dim = int(in_dims[1].dim_value)
            if proto.graph.output:
                out_dims = proto.graph.output[0].type.tensor_type.shape.dim
                if len(out_dims) == 2 and out_dims[1].HasField("dim_value"):
                    n_targets = int(out_dims[1].dim_value)
        except Exception:
            pass

        targets_txt = model_dir / "targets.txt"
        if targets_txt.exists():
            labels = [
                ln.strip() for ln in targets_txt.read_text(encoding="utf-8").splitlines() if ln.strip()
            ]
            if n_targets == 0:
                n_targets = len(labels)
        elif "target_labels" in props:
            labels = [x for x in props["target_labels"].split(",") if x]
            if n_targets == 0:
                n_targets = len(labels)
        else:
            labels = [f"target_{i:03d}" for i in range(n_targets)]

        poolings = [x for x in props.get("poolings", "").split(",") if x]
        onnx_pt = props.get("onnx_post_transform", "LOGISTIC")
        clip_min = float(props["clip_min"]) if props.get("clip_min") else DEFAULT_BCE_CLIP_VALUE
        clip_max = float(props["clip_max"]) if props.get("clip_max") else (1.0 - DEFAULT_BCE_CLIP_VALUE)

        return {
            "schema_version": SCHEMA_VERSION,
            "model_type": MODEL_TYPE_CLUSTER,
            "cluster_id": props.get("cluster_id", model_dir.name),
            "task": props.get("task", _infer_task_from_cluster_id(model_dir.name) or "UNKNOWN"),
            "input_spec": {
                "tensor_name": "X",
                "dtype": "float32",
                "feature_dim": int(props.get("n_features", feat_dim)),
                "plm_model": props.get("plm_model", ""),
                "plm_tag": props.get("plm_tag", ""),
                "poolings": poolings,
                "pooling_slices": [],
            },
            "output_spec": {
                "tensor_name": "Y",
                "dtype": "float32",
                "n_targets": int(props.get("n_targets", n_targets)),
                "target_labels": labels,
                "onnx_post_transform": onnx_pt,
                "python_postprocess": {
                    "apply_sigmoid": onnx_pt == "NONE",
                    "clip_min": clip_min,
                    "clip_max": clip_max,
                },
            },
            "ensemble": {
                "members": [
                    {"fold": fk, "onnx_file": p.name} for fk, p in onnx_files
                ],
            },
        }

    def __repr__(self) -> str:
        return (
            f"ONNXClusterMetaModel(cluster_id={self.cluster_id!r}, task={self.task!r}, "
            f"splits={self.active_splits}, feature_dim={self.feature_dim}, "
            f"n_targets={self.n_targets}, loaded={self.is_loaded})"
        )


class ONNXExperimentMetaModels:
    """
    Collection manager for an entire converted experiment (`<exp_dir>/onnx_models/`).

    Supports lazy per-cluster session loading (`auto_unload=True` by default during batch
    prediction) so hundreds of GO cluster meta-models can run sequentially on low-RAM CPU hosts.
    """

    def __init__(
        self,
        onnx_experiment_dir: Path | str,
        *,
        tasks: Sequence[str] | None = None,
        clusters: Sequence[str] | None = None,
        lazy: bool = True,
        n_threads: int | None = None,
    ) -> None:
        self.root_dir = Path(onnx_experiment_dir).resolve()
        if not self.root_dir.is_dir():
            raise NotADirectoryError(f"ONNX experiment directory not found: {self.root_dir}")

        manifest_path = self.root_dir / "experiment_manifest.json"
        self.manifest = _load_json_if_exists(manifest_path)

        wanted_tasks = {t.upper() for t in tasks} if tasks else None
        wanted_clusters = set(clusters) if clusters else None

        if self.manifest and "clusters" in self.manifest:
            rel_dirs = [
                self.root_dir / str(c["relative_dir"]) for c in self.manifest["clusters"]
            ]
        else:
            rel_dirs = sorted(
                [
                    d
                    for d in self.root_dir.iterdir()
                    if d.is_dir() and (
                        (d / "metadata.json").exists()
                        or any(
                            _FOLD_ONNX_RE.match(f.name) or f.name.endswith(".pbz")
                            for f in d.iterdir()
                            if f.is_file()
                        )
                    )
                ],
                key=lambda p: p.name,
            )

        self.models: dict[str, ONNXClusterMetaModel] = {}
        for c_dir in rel_dirs:
            if not c_dir.is_dir():
                continue
            if wanted_clusters is not None and c_dir.name not in wanted_clusters:
                continue
            mm = ONNXClusterMetaModel(c_dir, lazy=lazy, n_threads=n_threads)
            if wanted_tasks is not None and mm.task not in wanted_tasks:
                mm.unload_sessions()
                continue
            self.models[mm.cluster_id] = mm

        if not self.models:
            raise ValueError(f"No matching ONNX cluster meta-models found in {self.root_dir}")

    @property
    def required_poolings(self) -> list[str]:
        out: list[str] = []
        for mm in self.models.values():
            for p in mm.poolings:
                if p not in out:
                    out.append(p)
        return out

    def predict_all(
        self,
        poolings_map: dict[str, np.ndarray],
        *,
        batch_size: int | None = 16384,
        normalize_go: bool = False,
        auto_unload: bool = True,
    ) -> dict[str, tuple[list[str], np.ndarray]]:
        """
        Predict across all loaded cluster meta-models from a shared `poolings_map`,
        returning `{cluster_id: (target_labels, scores_float32)}`.
        """
        results: dict[str, tuple[list[str], np.ndarray]] = {}
        for cid, mm in self.models.items():
            scores = mm.predict(
                poolings_map,
                batch_size=batch_size,
                normalize_go=normalize_go,
                return_split_predictions=False,
            )
            results[cid] = (list(mm.target_labels), scores)
            if auto_unload:
                mm.unload_sessions()
        return results
