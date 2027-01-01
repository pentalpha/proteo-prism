#!/usr/bin/env python3
"""
pyboost_compact.py — Compactación, auditoria e inferência CPU-safe de folds Py-Boost (.joblib -> .pbz).

Projetado para modelos multi-output do Py-Boost (target_splitter='Single', ex.: ProteoPrism / Gene Ontology)
sem necessidade de retreino nem de abrir mão do 5-fold CV.

Principais ganhos estruturais sem retreino:
  1. Remove arrays `feature_importance_gain` e `feature_importance_split` duplicados em cada árvore
     (inúteis na inferência; opcionalmente agrega em 2 vetores globais de poucos KB).
  2. Dobra árvores constantes de 1 folha diretamente em `base_score` (100% sem perda matemática).
  3. Compacta `test_format` (4×float32 por nó) para `int16`/`int32` nos índices + `float32` nos limiares.
  4. Armazena `values` das folhas em `float32` (lossless), `float16` (quase lossless) ou `int8` por árvore,
     com byte-shuffle + Zstandard (`zstandard` ou `cramjam`, fallback para `zlib`).
  5. Permite inferência direta em CPU (NumPy puro), reconstrução de objeto Py-Boost (compatível com
     `py_boost.TLPredictor` ou GPU) e conversão direta para `treelite.Model` (`treelite.gtil.predict`).

Uso via CLI:
    python pyboost_compact.py audit fold_0.joblib
    python pyboost_compact.py deflate fold_0.joblib --out fold_0.pbz --precision float16
    python pyboost_compact.py verify fold_0.joblib fold_0.pbz
    python pyboost_compact.py batch-deflate models/ --out-dir compact_models/ --precision float16 --workers 8
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import pickle
import shutil
import struct
import sys
import time
import types
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

MAGIC = b"PBZ1"


# ---------------------------------------------------------------------------
# Compression helpers (zstandard -> cramjam.zstd -> zlib)
# ---------------------------------------------------------------------------


def _resolve_compression(compression: str) -> str:
    if compression == "auto":
        for mod_name in ("zstandard", "cramjam"):
            try:
                __import__(mod_name)
                return "zstd"
            except ImportError:
                continue
        return "zlib"
    if compression not in ("zstd", "zlib", "none"):
        raise ValueError(f"Compressão não suportada: {compression!r}. Use 'auto', 'zstd', 'zlib' ou 'none'.")
    return compression


def _compress_bytes(raw: bytes, compression: str, level: int = 3) -> bytes:
    if compression == "none":
        return raw
    if compression == "zstd":
        try:
            import zstandard as zstd  # type: ignore

            return zstd.ZstdCompressor(level=level).compress(raw)
        except ImportError:
            pass
        try:
            import cramjam  # type: ignore

            return bytes(cramjam.zstd.compress(raw, level=level))
        except ImportError as exc:
            raise ImportError(
                "Compressão 'zstd' requer `zstandard` ou `cramjam` instalado "
                "(ex.: `pip install zstandard`), ou use `--compression zlib`."
            ) from exc
    if compression == "zlib":
        return zlib.compress(raw, level=min(max(level, 1), 9))
    raise ValueError(f"Compressão desconhecida: {compression!r}")


def _decompress_bytes(data: bytes, compression: str) -> bytes:
    if compression == "none":
        return data
    if compression == "zstd":
        try:
            import zstandard as zstd  # type: ignore

            return zstd.ZstdDecompressor().decompress(data)
        except ImportError:
            pass
        try:
            import cramjam  # type: ignore

            return bytes(cramjam.zstd.decompress(data))
        except ImportError as exc:
            raise ImportError(
                "Descompressão 'zstd' requer `zstandard` ou `cramjam` instalado "
                "(ex.: `pip install zstandard`)."
            ) from exc
    if compression == "zlib":
        return zlib.decompress(data)
    raise ValueError(f"Compressão desconhecida: {compression!r}")


def _byte_shuffle(arr: np.ndarray) -> bytes:
    itemsize = arr.dtype.itemsize
    raw = np.ascontiguousarray(arr).view(np.uint8)
    if itemsize <= 1 or raw.size == 0:
        return raw.tobytes()
    return np.ascontiguousarray(raw.reshape(-1, itemsize).T).tobytes()


def _byte_unshuffle(buf: bytes, dtype: np.dtype, count: int) -> np.ndarray:
    dt = np.dtype(dtype)
    itemsize = dt.itemsize
    if count == 0:
        return np.empty(0, dtype=dt)
    raw = np.frombuffer(buf, dtype=np.uint8)
    if itemsize <= 1:
        return raw.view(dt).copy()
    unshuffled = np.ascontiguousarray(raw.reshape(itemsize, count).T)
    return unshuffled.reshape(-1).view(dt).copy()


# ---------------------------------------------------------------------------
# CPU-safe Py-Boost .joblib loader (adapted from proteo_prism/onnx_metamodel.py)
# ---------------------------------------------------------------------------


class _DummyPyBoostObj:
    """Stub leve para objetos Py-Boost/ProteoPrism ao carregar sem GPU/CuPy."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def __setstate__(self, state: Any) -> None:
        if isinstance(state, dict):
            self.__dict__.update(state)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return lambda *args, **kwargs: None


class _JoblibNumpyArrayWrapper:
    """Leitor mínimo de joblib.numpy_pickle.NumpyArrayWrapper sem dependência de joblib."""

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)

    def read(self, unpickler: pickle._Unpickler) -> np.ndarray:
        if getattr(self, "numpy_array_alignment_bytes", None) is not None:
            pad_len = unpickler.read(1)[0]
            if pad_len:
                unpickler.read(pad_len)
        dt = np.dtype(self.dtype)
        count = int(np.prod(self.shape))
        raw = unpickler.read(count * dt.itemsize)
        arr = np.frombuffer(raw, dtype=dt)
        order = getattr(self, "order", "C")
        return arr.reshape(self.shape, order=order).copy()


class _PurePythonJoblibUnpickler(pickle._Unpickler):
    """Fallback puro em Python para ler .joblib não comprimidos caso `joblib` não esteja instalado."""

    def find_class(self, module: str, name: str) -> Any:
        if module == "joblib.numpy_pickle" and name == "NumpyArrayWrapper":
            return _JoblibNumpyArrayWrapper
        if module.startswith(("py_boost", "proteo_prism", "cupy")):
            return type(name, (_DummyPyBoostObj,), {"__module__": module})
        return super().find_class(module, name)

    def load_build(self) -> None:
        super().load_build()
        if isinstance(self.stack[-1], _JoblibNumpyArrayWrapper):
            self.stack[-1] = self.stack[-1].read(self)

    dispatch = pickle._Unpickler.dispatch.copy()
    dispatch[pickle.BUILD[0]] = load_build


class _DynamicStubModule(types.ModuleType):
    """Módulo stub que gera dinamicamente qualquer classe ausente durante o unpickle."""

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        cls = type(name, (_DummyPyBoostObj,), {"__module__": self.__name__})
        setattr(self, name, cls)
        return cls


def _install_training_stub() -> Dict[str, Optional[types.ModuleType]]:
    """
    Instala stubs dinâmicos para `proteo_prism.training` (sem importar `cupy`).
    Resolve automaticamente `BCEWithNaNLoss`, `BCEwithNaNMetric` e quaisquer outras
    classes customizadas serializadas no .joblib.
    """
    saved: Dict[str, Optional[types.ModuleType]] = {}

    if "proteo_prism" not in sys.modules:
        saved["proteo_prism"] = None
        pkg = _DynamicStubModule("proteo_prism")
        pkg.__path__ = []  # type: ignore[attr-defined]
        sys.modules["proteo_prism"] = pkg

    if "proteo_prism.training" not in sys.modules:
        saved["proteo_prism.training"] = None
        mod = _DynamicStubModule("proteo_prism.training")

        class BCEWithNaNLoss(_DummyPyBoostObj):
            def postprocess_output(self, pred: np.ndarray) -> np.ndarray:
                return 1.0 / (1.0 + np.exp(-np.clip(pred, -88.0, 88.0)))

        mod.BCEWithNaNLoss = BCEWithNaNLoss  # type: ignore[attr-defined]
        sys.modules["proteo_prism.training"] = mod

    return saved


def _install_cpu_stubs() -> Dict[str, Optional[types.ModuleType]]:
    """Instala stubs dinâmicos de `cupy`, `py_boost` e `proteo_prism` para unpickle em CPU."""
    stub_prefixes = (
        "cupy",
        "cupy.cuda",
        "cupy._core",
        "cupy._core.core",
        "proteo_prism",
        "proteo_prism.training",
        "py_boost",
        "py_boost.gpu",
        "py_boost.gpu.boosting",
        "py_boost.gpu.tree",
        "py_boost.gpu.losses",
        "py_boost.gpu.losses.losses",
        "py_boost.gpu.losses.metrics",
        "py_boost.multioutput",
        "py_boost.multioutput.target_splitter",
        "py_boost.multioutput.sketching",
        "py_boost.callbacks",
        "py_boost.callbacks.callback",
    )
    saved: Dict[str, Optional[types.ModuleType]] = {}

    class BCEWithNaNLoss(_DummyPyBoostObj):
        def postprocess_output(self, pred: np.ndarray) -> np.ndarray:
            return 1.0 / (1.0 + np.exp(-np.clip(pred, -88.0, 88.0)))

    for mod_name in stub_prefixes:
        saved[mod_name] = sys.modules.get(mod_name)
        m = _DynamicStubModule(mod_name)
        m.__path__ = []  # type: ignore[attr-defined]
        if mod_name == "proteo_prism.training":
            m.BCEWithNaNLoss = BCEWithNaNLoss  # type: ignore[attr-defined]
        sys.modules[mod_name] = m

    return saved


def _restore_modules(saved: Dict[str, Optional[types.ModuleType]]) -> None:
    for mod_name, prev in saved.items():
        if prev is None:
            sys.modules.pop(mod_name, None)
        else:
            sys.modules[mod_name] = prev


def load_pyboost_joblib_cpu_safe(joblib_path: str | Path) -> Any:
    """
    Carrega um único fold Py-Boost (.joblib) de forma segura em CPU (sem GPU/CuPy).

    Estratégia em 3 camadas:
      1. `joblib.load` padrão (com stub dinâmico de `proteo_prism.training`, sem importar `cupy`).
      2. `joblib.load` com stubs dinâmicos de `cupy`, `py_boost` e `proteo_prism`.
      3. Unpickler puro em Python (caso `joblib` não esteja instalado ou `joblib.load` falhe).
    """
    path = Path(joblib_path)
    if not path.is_file():
        raise FileNotFoundError(f"Arquivo não encontrado: {path}")

    saved_training = _install_training_stub()
    try:
        try:
            import joblib  # type: ignore
        except ImportError:
            joblib = None

        if joblib is not None:
            try:
                return joblib.load(path)
            except Exception:
                saved_cpu = _install_cpu_stubs()
                try:
                    return joblib.load(path)
                except Exception:
                    pass
                finally:
                    _restore_modules(saved_cpu)

        with path.open("rb") as fh:
            return _PurePythonJoblibUnpickler(fh).load()
    finally:
        _restore_modules(saved_training)


# ---------------------------------------------------------------------------
# Audit
# ---------------------------------------------------------------------------


def _detect_postprocess(model: Any) -> Tuple[str, str]:
    loss_obj = getattr(model, "loss", None)
    loss_name = type(loss_obj).__name__ if loss_obj is not None else "Unknown"
    if any(tok in loss_name.lower() for tok in ("bce", "logloss", "binary")):
        return "sigmoid", loss_name
    return "identity", loss_name


def audit_fold(joblib_path: str | Path, verbose: bool = True) -> Dict[str, Any]:
    """Inspeciona a composição interna de um fold .joblib do Py-Boost."""
    path = Path(joblib_path)
    file_bytes = path.stat().st_size
    model = load_pyboost_joblib_cpu_safe(path)

    trees = list(getattr(model, "models", []))
    n_trees = len(trees)
    n_feats = int(getattr(model, "nfeats", 0))
    base_score = np.asarray(model.base_score, dtype=np.float32)
    n_outputs = int(base_score.shape[0])
    postprocess, loss_name = _detect_postprocess(model)

    bytes_by_attr: Dict[str, int] = {}
    n_const_trees = 0
    total_nodes_real = 0
    total_leaves_real = 0
    max_nodes_per_tree = 0
    max_leaves_per_tree = 0
    ngroups_set = set()

    for t in trees:
        ngroups_set.add(int(getattr(t, "ngroups", 1)))
        for attr in (
            "feature_importance_gain",
            "feature_importance_split",
            "values",
            "test_format",
            "group_index",
            "test_format_offsets",
        ):
            arr = getattr(t, attr, None)
            if isinstance(arr, np.ndarray):
                bytes_by_attr[attr] = bytes_by_attr.get(attr, 0) + arr.nbytes

        vals = np.asarray(t.values)
        if vals.shape[0] == 1:
            n_const_trees += 1
        else:
            tf = np.asarray(t.test_format).reshape(-1, 4)
            n_nodes = int(tf.shape[0])
            n_leaves = int(vals.shape[0])
            total_nodes_real += n_nodes
            total_leaves_real += n_leaves
            if n_nodes > max_nodes_per_tree:
                max_nodes_per_tree = n_nodes
            if n_leaves > max_leaves_per_tree:
                max_leaves_per_tree = n_leaves

    dead_imp_bytes = (
        bytes_by_attr.get("feature_importance_gain", 0)
        + bytes_by_attr.get("feature_importance_split", 0)
    )
    est_f32_raw = total_leaves_real * n_outputs * 4 + total_nodes_real * 10
    est_f16_raw = total_leaves_real * n_outputs * 2 + total_nodes_real * 10
    est_i8_raw = total_leaves_real * n_outputs * 1 + total_nodes_real * 10

    report = {
        "file": str(path),
        "file_bytes": file_bytes,
        "n_features": n_feats,
        "n_outputs": n_outputs,
        "loss": loss_name,
        "postprocess": postprocess,
        "best_round": int(getattr(model, "best_round", n_trees)),
        "ntrees_config": int(getattr(model, "ntrees", n_trees)),
        "n_trees_total": n_trees,
        "n_trees_constant_1leaf": n_const_trees,
        "n_trees_real": n_trees - n_const_trees,
        "total_nodes_real": total_nodes_real,
        "total_leaves_real": total_leaves_real,
        "max_nodes_per_tree": max_nodes_per_tree,
        "max_leaves_per_tree": max_leaves_per_tree,
        "ngroups_values": sorted(ngroups_set),
        "bytes_by_attr": bytes_by_attr,
        "dead_importance_bytes": dead_imp_bytes,
        "dead_importance_pct": (100.0 * dead_imp_bytes / file_bytes) if file_bytes else 0.0,
        "est_uncompressed_pbz_bytes": {
            "float32": est_f32_raw,
            "float16": est_f16_raw,
            "int8": est_i8_raw,
        },
    }

    if verbose:
        mb = 1024.0 * 1024.0
        print(f"=== Auditoria: {path.name} ({file_bytes / mb:.2f} MB) ===")
        print(
            f"  Features: {n_feats} | Outputs (GO): {n_outputs} | Loss: {loss_name} ({postprocess})"
        )
        print(
            f"  Árvores: {n_trees} total | {n_const_trees} constantes de 1 folha "
            f"({100.0 * n_const_trees / max(n_trees, 1):.1f}%) | {n_trees - n_const_trees} reais"
        )
        print(
            f"  Árvores reais: {total_nodes_real:,} nós internos | {total_leaves_real:,} folhas "
            f"(máx {max_nodes_per_tree} nós / {max_leaves_per_tree} folhas por árvore)"
        )
        print("  Composição dos arrays no .joblib:")
        for k, v in sorted(bytes_by_attr.items(), key=lambda kv: -kv[1]):
            print(f"    - {k:28s}: {v / mb:8.2f} MB ({100.0 * v / file_bytes:5.1f}%)")
        print(
            f"  Peso morto (feature_importance_*): {dead_imp_bytes / mb:.2f} MB "
            f"({report['dead_importance_pct']:.1f}% do arquivo)"
        )
        print(
            f"  Tamanho bruto estimado sem zstd -> "
            f"float32: {est_f32_raw / mb:.2f} MB | "
            f"float16: {est_f16_raw / mb:.2f} MB | "
            f"int8: {est_i8_raw / mb:.2f} MB"
        )

    return report


# ---------------------------------------------------------------------------
# Compact model representation + CPU inference + Py-Boost / Treelite export
# ---------------------------------------------------------------------------


class CompactPyBoostFold:
    """
    Representação compacta em memória de um único fold Py-Boost (target_splitter='Single').

    Suporta:
      - `predict_raw(X)` e `predict(X)` em CPU com NumPy puro (sem GPU/CuPy/Py-Boost).
      - `to_pyboost_model()` para reconstruir um objeto compatível com `py_boost.TLPredictor` ou GPU.
      - `to_treelite_model()` para rodar inferência multi-thread em C++ via `treelite.gtil.predict`.
    """

    def __init__(
        self,
        metadata: Dict[str, Any],
        base_score: np.ndarray,
        tree_node_offsets: np.ndarray,
        tree_leaf_offsets: np.ndarray,
        node_feat: np.ndarray,
        node_thresh: np.ndarray,
        node_left: np.ndarray,
        node_right: np.ndarray,
        leaf_values: np.ndarray,
        leaf_scales: Optional[np.ndarray] = None,
        global_imp_gain: Optional[np.ndarray] = None,
        global_imp_split: Optional[np.ndarray] = None,
    ) -> None:
        self.metadata = metadata
        self.base_score = np.ascontiguousarray(base_score, dtype=np.float32)
        self.tree_node_offsets = np.ascontiguousarray(tree_node_offsets, dtype=np.int32)
        self.tree_leaf_offsets = np.ascontiguousarray(tree_leaf_offsets, dtype=np.int32)
        self.node_feat = np.ascontiguousarray(node_feat)
        self.node_thresh = np.ascontiguousarray(node_thresh, dtype=np.float32)
        self.node_left = np.ascontiguousarray(node_left)
        self.node_right = np.ascontiguousarray(node_right)
        self.leaf_values = np.ascontiguousarray(leaf_values)
        self.leaf_scales = None if leaf_scales is None else np.ascontiguousarray(leaf_scales, dtype=np.float32)
        self.global_imp_gain = global_imp_gain
        self.global_imp_split = global_imp_split

    @property
    def n_trees(self) -> int:
        return int(self.tree_node_offsets.shape[0] - 1)

    @property
    def n_features(self) -> int:
        return int(self.metadata["n_features"])

    @property
    def n_outputs(self) -> int:
        return int(self.metadata["n_outputs"])

    @property
    def precision(self) -> str:
        return str(self.metadata["precision"])

    @property
    def postprocess(self) -> str:
        return str(self.metadata.get("postprocess", "sigmoid"))

    def _tree_leaf_values_f32(self, tree_idx: int) -> np.ndarray:
        l0 = int(self.tree_leaf_offsets[tree_idx])
        l1 = int(self.tree_leaf_offsets[tree_idx + 1])
        vals = self.leaf_values[l0:l1]
        if self.precision == "int8":
            assert self.leaf_scales is not None
            return vals.astype(np.float32) * self.leaf_scales[tree_idx]
        if vals.dtype != np.float32:
            return vals.astype(np.float32)
        return vals

    def predict_raw(self, X: np.ndarray, batch_size: Optional[int] = None) -> np.ndarray:
        """
        Calcula os logits brutos (antes da sigmoide) em CPU com NumPy puro.

        Para grandes volumes de proteínas, informe `batch_size` (ex.: 4096) para manter
        o uso de RAM baixo e melhorar localidade de cache.
        """
        X_arr = np.asarray(X, dtype=np.float32)
        if X_arr.ndim == 1:
            X_arr = X_arr[None, :]
        n_samples = X_arr.shape[0]

        if batch_size is not None and n_samples > batch_size:
            out = np.empty((n_samples, self.n_outputs), dtype=np.float32)
            for start in range(0, n_samples, batch_size):
                end = min(start + batch_size, n_samples)
                out[start:end] = self.predict_raw(X_arr[start:end], batch_size=None)
            return out

        out = np.broadcast_to(self.base_score, (n_samples, self.n_outputs)).astype(np.float32, copy=True)
        if self.n_trees == 0:
            return out

        sample_idx = np.arange(n_samples, dtype=np.int32)
        for t_idx in range(self.n_trees):
            n0 = int(self.tree_node_offsets[t_idx])
            n1 = int(self.tree_node_offsets[t_idx + 1])
            feats = self.node_feat[n0:n1]
            thresh = self.node_thresh[n0:n1]
            left = self.node_left[n0:n1]
            right = self.node_right[n0:n1]

            cur = np.zeros(n_samples, dtype=np.int32)
            active = np.ones(n_samples, dtype=bool)
            while True:
                act_idx = sample_idx[active]
                if act_idx.size == 0:
                    break
                nodes = cur[act_idx]
                f_raw = feats[nodes]
                nan_left = f_raw < 0
                f_idx = np.abs(f_raw) - 1
                x_val = X_arr[act_idx, f_idx]
                t_val = thresh[nodes]

                is_nan = np.isnan(x_val)
                go_left = np.where(is_nan, nan_left, x_val <= t_val)
                nxt = np.where(go_left, left[nodes], right[nodes])
                cur[act_idx] = nxt
                active[act_idx] = nxt >= 0

            leaf_ids = -cur - 1
            vals = self._tree_leaf_values_f32(t_idx)
            out += vals[leaf_ids]

        return out

    def predict(self, X: np.ndarray, batch_size: Optional[int] = None) -> np.ndarray:
        """Retorna probabilidades (sigmoide) para perdas binárias ou logits brutos."""
        raw = self.predict_raw(X, batch_size=batch_size)
        if self.postprocess == "sigmoid":
            return (1.0 / (1.0 + np.exp(-np.clip(raw, -88.0, 88.0)))).astype(np.float32)
        return raw

    def to_pyboost_model(self) -> Any:
        """
        Reconstrói um objeto Py-Boost `GradientBoosting` leve (sem feature_importance_* por árvore
        e já com árvores constantes dobradas em `base_score`), pronto para `TLPredictor(model)`
        ou `model.predict(X)` na GPU.
        """
        try:
            from py_boost.gpu.boosting import GradientBoosting  # type: ignore
            from py_boost.gpu.tree import Tree  # type: ignore

            model = object.__new__(GradientBoosting)
            tree_cls = Tree
        except ImportError:
            model = _DummyPyBoostObj()
            tree_cls = _DummyPyBoostObj

        model.nfeats = self.n_features
        model.ntrees = self.n_trees
        model.best_round = self.n_trees
        model.lr = float(self.metadata.get("lr", 0.1))
        model.max_depth = int(self.metadata.get("max_depth", 8))
        model.base_score = self.base_score.copy()
        model._on_device = False

        if self.postprocess == "sigmoid":
            model.postprocess_fn = lambda pred: 1.0 / (1.0 + np.exp(-np.clip(pred, -88.0, 88.0)))
        else:
            model.postprocess_fn = lambda pred: pred

        group_index = np.zeros(self.n_outputs, dtype=np.uint64)
        offsets = np.zeros(1, dtype=np.int32)
        rebuilt_trees = []

        for t_idx in range(self.n_trees):
            n0 = int(self.tree_node_offsets[t_idx])
            n1 = int(self.tree_node_offsets[t_idx + 1])
            n_nodes = n1 - n0

            tf = np.empty((n_nodes, 4), dtype=np.float32)
            tf[:, 0] = self.node_feat[n0:n1].astype(np.float32)
            tf[:, 1] = self.node_thresh[n0:n1]
            tf[:, 2] = self.node_left[n0:n1].astype(np.float32)
            tf[:, 3] = self.node_right[n0:n1].astype(np.float32)

            tree = object.__new__(tree_cls)
            tree.nout = self.n_outputs
            tree.ngroups = 1
            tree.group_index = group_index
            tree.test_format_offsets = offsets
            tree.test_format = tf.reshape(-1)
            tree.values = self._tree_leaf_values_f32(t_idx).copy()
            rebuilt_trees.append(tree)

        model.models = rebuilt_trees
        return model

    def to_treelite_model(self) -> Any:
        """
        Constrói um `treelite.Model` diretamente em memória (Treelite >= 4.0) para inferência
        multi-thread em C++ via `treelite.gtil.predict(tl_model, X, nthread=...)` sem `py_boost`.
        """
        try:
            import treelite  # type: ignore
            import treelite.model_builder as mb  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "Para converter para Treelite, instale `treelite` (ex.: `pip install treelite>=4.0`)."
            ) from exc

        builder = mb.ModelBuilder(
            threshold_type="float32",
            leaf_output_type="float32",
            metadata=mb.Metadata(
                num_feature=self.n_features,
                task_type="kMultiClf",
                average_tree_output=False,
                num_target=self.n_outputs,
                num_class=[1] * self.n_outputs,
                leaf_vector_shape=(self.n_outputs, 1),
            ),
            tree_annotation=mb.TreeAnnotation(
                num_tree=max(self.n_trees, 1),
                target_id=[-1] * max(self.n_trees, 1),
                class_id=[-1] * max(self.n_trees, 1),
            ),
            postprocessor=mb.PostProcessorFunc(
                name="sigmoid" if self.postprocess == "sigmoid" else "identity"
            ),
            base_scores=self.base_score.astype(np.float64).tolist(),
        )

        if self.n_trees == 0:
            builder.start_tree()
            builder.start_node(0)
            builder.leaf(np.zeros(self.n_outputs, dtype=np.float32).tolist())
            builder.end_node()
            builder.end_tree()
            return builder.commit()

        for t_idx in range(self.n_trees):
            n0 = int(self.tree_node_offsets[t_idx])
            n1 = int(self.tree_node_offsets[t_idx + 1])
            n_nodes = n1 - n0
            feats = self.node_feat[n0:n1]
            thresh = self.node_thresh[n0:n1]
            left = self.node_left[n0:n1]
            right = self.node_right[n0:n1]
            vals = self._tree_leaf_values_f32(t_idx)
            n_leaves = vals.shape[0]

            builder.start_tree()
            for node_id in range(n_nodes):
                f_raw = int(feats[node_id])
                default_left = f_raw < 0
                feat_idx = abs(f_raw) - 1
                l_raw = int(left[node_id])
                r_raw = int(right[node_id])
                left_id = l_raw if l_raw >= 0 else n_nodes + (-l_raw - 1)
                right_id = r_raw if r_raw >= 0 else n_nodes + (-r_raw - 1)

                builder.start_node(node_id)
                builder.numerical_test(
                    feature_id=feat_idx,
                    threshold=float(thresh[node_id]),
                    default_left=default_left,
                    opname="<=",
                    left_child_key=left_id,
                    right_child_key=right_id,
                )
                builder.end_node()

            for leaf_idx in range(n_leaves):
                builder.start_node(n_nodes + leaf_idx)
                builder.leaf(vals[leaf_idx].tolist())
                builder.end_node()

            builder.end_tree()

        return builder.commit()


# ---------------------------------------------------------------------------
# Deflate / Load
# ---------------------------------------------------------------------------


def deflate_fold(
    joblib_path: str | Path,
    out_path: str | Path,
    precision: str = "float16",
    compression: str = "auto",
    level: int = 3,
    byte_shuffle: bool = True,
    prune_tol: float = 0.0,
    keep_global_importance: bool = False,
) -> Dict[str, Any]:
    """
    Compacta um único fold Py-Boost (.joblib) para o formato denso `.pbz`.

    Parâmetros:
      - precision: 'float32' (100% lossless), 'float16' (recomendado; ~2x menor, erro ~1e-4),
                   ou 'int8' (quantização simétrica por árvore; ~4x menor, testar impacto em Fmax).
      - compression: 'auto' (usa zstd se disponível, senão zlib), 'zstd', 'zlib', ou 'none'.
      - level: nível de compressão (padrão 3 para zstd — rápido e eficiente).
      - byte_shuffle: reorganiza bytes por significância antes do zstd (ganho extra em floats).
      - prune_tol: opcionalmente zera pesos de folha com |w| < prune_tol antes de comprimir.
      - keep_global_importance: se True, salva apenas a soma global de gain/split (poucos KB).
    """
    if precision not in ("float32", "float16", "int8"):
        raise ValueError(f"Precisão inválida: {precision!r}. Use 'float32', 'float16' ou 'int8'.")

    t0 = time.perf_counter()
    in_path = Path(joblib_path)
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    orig_bytes = in_path.stat().st_size
    comp = _resolve_compression(compression)
    model = load_pyboost_joblib_cpu_safe(in_path)

    trees = list(getattr(model, "models", []))
    n_trees_orig = len(trees)
    n_feats = int(getattr(model, "nfeats", 0))
    base_score_f64 = np.asarray(model.base_score, dtype=np.float64).copy()
    n_outputs = int(base_score_f64.shape[0])
    postprocess, loss_name = _detect_postprocess(model)

    global_gain = np.zeros(n_feats, dtype=np.float64) if keep_global_importance else None
    global_split = np.zeros(n_feats, dtype=np.float64) if keep_global_importance else None

    feat_list: List[np.ndarray] = []
    thresh_list: List[np.ndarray] = []
    left_list: List[np.ndarray] = []
    right_list: List[np.ndarray] = []
    val_list: List[np.ndarray] = []
    scale_list: List[float] = []

    node_offsets = [0]
    leaf_offsets = [0]
    n_folded = 0
    max_abs_idx = max(n_feats, 1)

    for t in trees:
        if int(getattr(t, "ngroups", 1)) != 1:
            raise NotImplementedError(
                f"Árvore com ngroups={t.ngroups} não suportada (esperado target_splitter='Single')."
            )

        if keep_global_importance:
            g = getattr(t, "feature_importance_gain", None)
            s = getattr(t, "feature_importance_split", None)
            if isinstance(g, np.ndarray) and g.shape == (n_feats,):
                global_gain += g
            if isinstance(s, np.ndarray) and s.shape == (n_feats,):
                global_split += s

        vals = np.asarray(t.values, dtype=np.float32)
        if vals.shape[0] == 1:
            base_score_f64 += vals[0].astype(np.float64)
            n_folded += 1
            continue

        tf = np.asarray(t.test_format, dtype=np.float32).reshape(-1, 4)
        f_col = np.rint(tf[:, 0]).astype(np.int32)
        t_col = tf[:, 1].astype(np.float32)
        l_col = np.rint(tf[:, 2]).astype(np.int32)
        r_col = np.rint(tf[:, 3]).astype(np.int32)

        cur_max = max(
            int(np.max(np.abs(f_col))),
            int(np.max(np.abs(l_col))),
            int(np.max(np.abs(r_col))),
        )
        if cur_max > max_abs_idx:
            max_abs_idx = cur_max

        if prune_tol > 0.0:
            vals = vals.copy()
            vals[np.abs(vals) < prune_tol] = 0.0

        if precision == "float32":
            val_list.append(vals)
        elif precision == "float16":
            val_list.append(vals.astype(np.float16))
        else:  # int8 per-tree symmetric quantization
            max_abs = float(np.max(np.abs(vals)))
            scale = (max_abs / 127.0) if max_abs > 0.0 else 1.0
            q = np.clip(np.rint(vals / scale), -127, 127).astype(np.int8)
            val_list.append(q)
            scale_list.append(scale)

        feat_list.append(f_col)
        thresh_list.append(t_col)
        left_list.append(l_col)
        right_list.append(r_col)

        node_offsets.append(node_offsets[-1] + f_col.shape[0])
        leaf_offsets.append(leaf_offsets[-1] + vals.shape[0])

    idx_dtype_name = "int16" if max_abs_idx <= 32767 else "int32"
    idx_dtype = np.dtype(idx_dtype_name)

    base_score_f32 = base_score_f64.astype(np.float32)
    tree_node_offsets = np.asarray(node_offsets, dtype=np.int32)
    tree_leaf_offsets = np.asarray(leaf_offsets, dtype=np.int32)
    total_nodes = int(tree_node_offsets[-1])
    total_leaves = int(tree_leaf_offsets[-1])
    n_trees_kept = len(feat_list)

    if n_trees_kept > 0:
        node_feat = np.concatenate(feat_list).astype(idx_dtype, copy=False)
        node_thresh = np.concatenate(thresh_list).astype(np.float32, copy=False)
        node_left = np.concatenate(left_list).astype(idx_dtype, copy=False)
        node_right = np.concatenate(right_list).astype(idx_dtype, copy=False)
        leaf_values = np.concatenate(val_list, axis=0)
    else:
        node_feat = np.empty(0, dtype=idx_dtype)
        node_thresh = np.empty(0, dtype=np.float32)
        node_left = np.empty(0, dtype=idx_dtype)
        node_right = np.empty(0, dtype=idx_dtype)
        val_dt = {"float32": np.float32, "float16": np.float16, "int8": np.int8}[precision]
        leaf_values = np.empty((0, n_outputs), dtype=val_dt)

    leaf_scales = np.asarray(scale_list, dtype=np.float32) if precision == "int8" else None

    use_shuffle = bool(byte_shuffle and precision in ("float32", "float16"))

    def _pack_arr(arr: np.ndarray, shuffle: bool) -> bytes:
        return _byte_shuffle(arr) if shuffle else np.ascontiguousarray(arr).tobytes()

    chunks: List[bytes] = [
        _pack_arr(base_score_f32, False),
        _pack_arr(tree_node_offsets, False),
        _pack_arr(tree_leaf_offsets, False),
        _pack_arr(node_feat, False),
        _pack_arr(node_thresh, use_shuffle),
        _pack_arr(node_left, False),
        _pack_arr(node_right, False),
        _pack_arr(leaf_values, use_shuffle),
    ]
    if leaf_scales is not None:
        chunks.append(_pack_arr(leaf_scales, False))
    if keep_global_importance and global_gain is not None and global_split is not None:
        chunks.append(_pack_arr(global_gain.astype(np.float32), False))
        chunks.append(_pack_arr(global_split.astype(np.float32), False))

    payload_raw = b"".join(chunks)
    payload_comp = _compress_bytes(payload_raw, comp, level=level)

    meta = {
        "version": 1,
        "compression": comp,
        "precision": precision,
        "byte_shuffle": use_shuffle,
        "prune_tol": float(prune_tol),
        "index_dtype": idx_dtype_name,
        "n_features": n_feats,
        "n_outputs": n_outputs,
        "n_trees_original": n_trees_orig,
        "n_trees_kept": n_trees_kept,
        "n_constant_trees_folded": n_folded,
        "total_nodes": total_nodes,
        "total_leaves": total_leaves,
        "loss": loss_name,
        "postprocess": postprocess,
        "best_round": int(getattr(model, "best_round", n_trees_orig)),
        "lr": float(getattr(model, "lr", 0.1)),
        "max_depth": int(getattr(model, "max_depth", 8)),
        "has_global_importance": bool(keep_global_importance),
    }
    header_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")

    with out_file.open("wb") as fh:
        fh.write(MAGIC)
        fh.write(struct.pack("<I", len(header_bytes)))
        fh.write(header_bytes)
        fh.write(payload_comp)

    compact_bytes = out_file.stat().st_size
    elapsed = time.perf_counter() - t0
    return {
        "input": str(in_path),
        "output": str(out_file),
        "precision": precision,
        "compression": comp,
        "original_bytes": orig_bytes,
        "compact_bytes": compact_bytes,
        "ratio": (orig_bytes / compact_bytes) if compact_bytes else 0.0,
        "n_trees_original": n_trees_orig,
        "n_trees_kept": n_trees_kept,
        "n_constant_trees_folded": n_folded,
        "elapsed_s": elapsed,
    }


def load_compact_fold(pbz_path: str | Path) -> CompactPyBoostFold:
    """Carrega um fold compactado `.pbz` diretamente na RAM."""
    path = Path(pbz_path)
    with path.open("rb") as fh:
        magic = fh.read(4)
        if magic != MAGIC:
            raise ValueError(f"Arquivo inválido ({path}): cabeçalho {magic!r} != {MAGIC!r}")
        header_len = struct.unpack("<I", fh.read(4))[0]
        meta = json.loads(fh.read(header_len).decode("utf-8"))
        payload_comp = fh.read()

    raw = _decompress_bytes(payload_comp, meta["compression"])
    mv = memoryview(raw)
    pos = 0

    def _read_arr(dtype: Any, count: int, shuffle: bool = False) -> np.ndarray:
        nonlocal pos
        dt = np.dtype(dtype)
        nbytes = count * dt.itemsize
        chunk = mv[pos : pos + nbytes]
        pos += nbytes
        if shuffle:
            return _byte_unshuffle(chunk.tobytes(), dt, count)
        return np.frombuffer(chunk, dtype=dt).copy()

    n_outputs = int(meta["n_outputs"])
    n_trees = int(meta["n_trees_kept"])
    total_nodes = int(meta["total_nodes"])
    total_leaves = int(meta["total_leaves"])
    idx_dt = np.dtype(meta["index_dtype"])
    precision = meta["precision"]
    use_shuffle = bool(meta.get("byte_shuffle", False))
    val_dt = {"float32": np.float32, "float16": np.float16, "int8": np.int8}[precision]

    base_score = _read_arr(np.float32, n_outputs, False)
    tree_node_offsets = _read_arr(np.int32, n_trees + 1, False)
    tree_leaf_offsets = _read_arr(np.int32, n_trees + 1, False)
    node_feat = _read_arr(idx_dt, total_nodes, False)
    node_thresh = _read_arr(np.float32, total_nodes, use_shuffle)
    node_left = _read_arr(idx_dt, total_nodes, False)
    node_right = _read_arr(idx_dt, total_nodes, False)
    leaf_values = _read_arr(val_dt, total_leaves * n_outputs, use_shuffle).reshape(total_leaves, n_outputs)

    leaf_scales = None
    if precision == "int8":
        leaf_scales = _read_arr(np.float32, n_trees, False)

    global_gain = None
    global_split = None
    if meta.get("has_global_importance", False):
        n_feats = int(meta["n_features"])
        global_gain = _read_arr(np.float32, n_feats, False)
        global_split = _read_arr(np.float32, n_feats, False)

    return CompactPyBoostFold(
        metadata=meta,
        base_score=base_score,
        tree_node_offsets=tree_node_offsets,
        tree_leaf_offsets=tree_leaf_offsets,
        node_feat=node_feat,
        node_thresh=node_thresh,
        node_left=node_left,
        node_right=node_right,
        leaf_values=leaf_values,
        leaf_scales=leaf_scales,
        global_imp_gain=global_gain,
        global_imp_split=global_split,
    )


# ---------------------------------------------------------------------------
# Verification (original .joblib vs .pbz)
# ---------------------------------------------------------------------------


def _predict_raw_pyboost_cpu(model: Any, X: np.ndarray) -> np.ndarray:
    """Referência exata em float32 para o modelo Py-Boost original em CPU."""
    X_arr = np.asarray(X, dtype=np.float32)
    n_samples = X_arr.shape[0]
    base = np.asarray(model.base_score, dtype=np.float32)
    out = np.broadcast_to(base, (n_samples, base.shape[0])).astype(np.float32, copy=True)
    sample_idx = np.arange(n_samples, dtype=np.int32)

    for t in model.models:
        vals = np.asarray(t.values, dtype=np.float32)
        if vals.shape[0] == 1:
            out += vals[0]
            continue
        tf = np.asarray(t.test_format, dtype=np.float32).reshape(-1, 4)
        feats = np.rint(tf[:, 0]).astype(np.int32)
        thresh = tf[:, 1]
        left = np.rint(tf[:, 2]).astype(np.int32)
        right = np.rint(tf[:, 3]).astype(np.int32)

        cur = np.zeros(n_samples, dtype=np.int32)
        active = np.ones(n_samples, dtype=bool)
        while True:
            act_idx = sample_idx[active]
            if act_idx.size == 0:
                break
            nodes = cur[act_idx]
            f_raw = feats[nodes]
            nan_left = f_raw < 0
            f_idx = np.abs(f_raw) - 1
            x_val = X_arr[act_idx, f_idx]
            t_val = thresh[nodes]
            go_left = np.where(np.isnan(x_val), nan_left, x_val <= t_val)
            nxt = np.where(go_left, left[nodes], right[nodes])
            cur[act_idx] = nxt
            active[act_idx] = nxt >= 0
        out += vals[-cur - 1]
    return out


def verify_fold(
    joblib_path: str | Path,
    pbz_path: str | Path,
    n_samples: int = 512,
    seed: int = 42,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Valida a equivalência numérica entre o `.joblib` original e o `.pbz` compactado."""
    orig_model = load_pyboost_joblib_cpu_safe(joblib_path)
    t0 = time.perf_counter()
    compact = load_compact_fold(pbz_path)
    load_ms = (time.perf_counter() - t0) * 1000.0

    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 0.5, size=(n_samples, compact.n_features)).astype(np.float32)
    # Injeta alguns NaNs para testar a direção de missing values
    X[rng.random(X.shape) < 0.01] = np.nan

    ref_raw = _predict_raw_pyboost_cpu(orig_model, X)
    cmp_raw = compact.predict_raw(X)
    rebuilt_raw = _predict_raw_pyboost_cpu(compact.to_pyboost_model(), X)

    ref_prob = 1.0 / (1.0 + np.exp(-np.clip(ref_raw, -88.0, 88.0)))
    cmp_prob = compact.predict(X) if compact.postprocess == "sigmoid" else cmp_raw

    logit_diff = np.abs(ref_raw - cmp_raw)
    prob_diff = np.abs(ref_prob - cmp_prob)
    rebuilt_diff = np.abs(cmp_raw - rebuilt_raw)

    stats = {
        "precision": compact.precision,
        "load_ms": load_ms,
        "logit_max_abs_err": float(logit_diff.max()),
        "logit_mean_abs_err": float(logit_diff.mean()),
        "prob_max_abs_err": float(prob_diff.max()),
        "prob_mean_abs_err": float(prob_diff.mean()),
        "to_pyboost_max_abs_err": float(rebuilt_diff.max()),
    }

    if verbose:
        print(
            f"=== Verificação ({Path(pbz_path).name} | {compact.precision} | load {load_ms:.2f} ms) ==="
        )
        print(
            f"  Logit err : max={stats['logit_max_abs_err']:.6e} | mean={stats['logit_mean_abs_err']:.6e}"
        )
        print(
            f"  Prob  err : max={stats['prob_max_abs_err']:.6e} | mean={stats['prob_mean_abs_err']:.6e}"
        )
        print(f"  Round-trip to_pyboost_model() max err: {stats['to_pyboost_max_abs_err']:.6e}")

    return stats


# ---------------------------------------------------------------------------
# Batch conversion for directory trees (e.g. 210 clusters × 5 folds)
# ---------------------------------------------------------------------------


def _deflate_worker(args: Tuple[str, str, str, str, int, bool, float, bool]) -> Dict[str, Any]:
    in_p, out_p, precision, compression, level, byte_shuffle, prune_tol, keep_imp = args
    return deflate_fold(
        in_p,
        out_p,
        precision=precision,
        compression=compression,
        level=level,
        byte_shuffle=byte_shuffle,
        prune_tol=prune_tol,
        keep_global_importance=keep_imp,
    )


def batch_deflate(
    in_dir: str | Path,
    out_dir: str | Path,
    pattern: str = "fold_*.joblib",
    precision: str = "float16",
    compression: str = "auto",
    level: int = 3,
    byte_shuffle: bool = True,
    prune_tol: float = 0.0,
    keep_global_importance: bool = False,
    workers: int = 1,
) -> Dict[str, Any]:
    src_root = Path(in_dir)
    dst_root = Path(out_dir)
    files = sorted(src_root.rglob(pattern))
    if not files:
        raise FileNotFoundError(f"Nenhum arquivo correspondente a {pattern!r} em {src_root}")

    tasks = []
    for f in files:
        rel = f.relative_to(src_root).with_suffix(".pbz")
        tasks.append(
            (
                str(f),
                str(dst_root / rel),
                precision,
                compression,
                level,
                byte_shuffle,
                prune_tol,
                keep_global_importance,
            )
        )

    t0 = time.perf_counter()
    results: List[Dict[str, Any]] = []
    if workers <= 1:
        for task in tasks:
            res = _deflate_worker(task)
            results.append(res)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            for res in ex.map(_deflate_worker, tasks):
                results.append(res)

    tot_orig = sum(r["original_bytes"] for r in results)
    tot_comp = sum(r["compact_bytes"] for r in results)
    elapsed = time.perf_counter() - t0
    gb = 1024.0**3
    print(
        f"Concluído: {len(results)} folds em {elapsed:.1f}s | "
        f"{tot_orig / gb:.3f} GB -> {tot_comp / gb:.3f} GB "
        f"({tot_orig / max(tot_comp, 1):.2f}x menor)"
    )
    return {
        "n_files": len(results),
        "total_original_bytes": tot_orig,
        "total_compact_bytes": tot_comp,
        "ratio": tot_orig / max(tot_comp, 1),
        "elapsed_s": elapsed,
    }




# ---------------------------------------------------------------------------
# ProteoPrism pddb2 feature loading & full-cluster benchmark (original vs .pbz)
# ---------------------------------------------------------------------------

TASK_FEATURE_CONFIG: Dict[str, Dict[str, List[str]]] = {
    "BP": {"poolings": ["parti"], "extra_features": ["interpro", "taxid"]},
    "MF": {"poolings": ["parti", "std", "max"], "extra_features": ["interpro", "taxid"]},
    "CC": {"poolings": ["parti"], "extra_features": ["interpro", "taxid", "physic_core6_5bins"]},
    "DEEPLOC": {"poolings": ["parti", "std", "max"], "extra_features": []},
}

EXTRA_FEATURE_FILES: Dict[str, str] = {
    "interpro": "emb.interpro_autoencoded.parquet",
    "taxid": "emb.taxid_autoencoded.parquet",
    "physic_core6_5bins": "emb.physic_features.parquet",
}

_ID_COL_CANDIDATES = (
    "entry",
    "Entry",
    "protein_id",
    "uniprot_id",
    "accession",
    "id",
    "ID",
    "__index_level_0__",
)


def _extract_ids_and_matrix_from_table(table: Any) -> Tuple[List[str], np.ndarray]:
    """
    Extrai `(protein_ids, X_float32)` de uma `pyarrow.Table`, suportando:
      - Layout A: coluna de ID + 1 coluna vetorial (list / fixed_size_list)
      - Layout B: coluna de ID + N colunas numéricas escalares
    """
    import pyarrow as pa  # type: ignore

    col_names = list(table.column_names)
    schema = table.schema

    id_col: Optional[str] = None
    for cand in _ID_COL_CANDIDATES:
        if cand in col_names:
            id_col = cand
            break
    if id_col is None:
        for field in schema:
            if pa.types.is_string(field.type) or pa.types.is_large_string(field.type):
                id_col = field.name
                break

    if id_col is not None:
        ids = [str(v) for v in table[id_col].to_pylist()]
    else:
        ids = [str(i) for i in range(table.num_rows)]

    feat_fields = [f for f in schema if f.name != id_col]

    # Layout A: single list / fixed_size_list column
    list_fields = [
        f
        for f in feat_fields
        if pa.types.is_list(f.type)
        or pa.types.is_large_list(f.type)
        or pa.types.is_fixed_size_list(f.type)
    ]
    if len(list_fields) == 1:
        col_list = table[list_fields[0].name].to_pylist()
        mat = np.asarray(col_list, dtype=np.float32)
        if mat.ndim == 1:
            mat = mat[:, None]
        return ids, np.ascontiguousarray(mat, dtype=np.float32)

    # Layout B: multiple scalar numeric columns
    num_fields = [
        f
        for f in feat_fields
        if pa.types.is_floating(f.type) or pa.types.is_integer(f.type) or pa.types.is_boolean(f.type)
    ]
    if not num_fields:
        raise ValueError(
            f"Não foi possível detectar colunas numéricas/vetoriais no parquet. Colunas: {col_names}"
        )

    cols = [
        table[f.name].to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
        for f in num_fields
    ]
    mat = np.column_stack(cols).astype(np.float32, copy=False)
    return ids, np.ascontiguousarray(mat, dtype=np.float32)


def _read_parquet_head(parquet_path: Path, max_rows: Optional[int] = None) -> Tuple[List[str], np.ndarray]:
    """Lê apenas os row groups necessários de um `.parquet` grande (baixo uso de RAM)."""
    import pyarrow as pa  # type: ignore
    import pyarrow.parquet as pq  # type: ignore

    pf = pq.ParquetFile(parquet_path)
    if max_rows is None or max_rows <= 0 or pf.metadata.num_rows <= max_rows:
        table = pf.read()
    else:
        batches = []
        n_read = 0
        for rg_idx in range(pf.num_row_groups):
            t_rg = pf.read_row_group(rg_idx)
            batches.append(t_rg)
            n_read += t_rg.num_rows
            if n_read >= max_rows:
                break
        table = pa.concat_tables(batches).slice(0, max_rows)
    return _extract_ids_and_matrix_from_table(table)


def _align_feature_block(
    target_ids: List[str],
    src_ids: List[str],
    src_mat: np.ndarray,
    missing_fill: float = np.nan,
) -> Tuple[np.ndarray, int]:
    """Alinha `src_mat` à ordem exata de `target_ids`, preenchendo ausentes com `missing_fill`."""
    idx_map = {pid: i for i, pid in enumerate(src_ids)}
    n_rows = len(target_ids)
    n_cols = src_mat.shape[1]
    out = np.full((n_rows, n_cols), missing_fill, dtype=np.float32)
    matched = 0
    for row_i, pid in enumerate(target_ids):
        src_i = idx_map.get(pid)
        if src_i is not None:
            out[row_i] = src_mat[src_i]
            matched += 1
    return out, matched


def load_task_features_from_pddb2(
    data_dir: str | Path,
    task: str = "BP",
    plm_tag: str = "esm2_150",
    n_samples: int = 1000,
    missing_fill: float = np.nan,
    expected_n_features: Optional[int] = None,
    verbose: bool = True,
) -> Tuple[List[str], np.ndarray]:
    """
    Carrega e concatena a matriz de features `X` para uma task do ProteoPrism (`BP`, `MF`, `CC`, `DEEPLOC`)
    diretamente do diretório `data/pddb2`, seguindo a ordem `[poolings PLM..., extra_features...]`.
    """
    task_key = task.upper()
    if task_key not in TASK_FEATURE_CONFIG:
        raise ValueError(f"Task desconhecida: {task!r}. Use uma de {list(TASK_FEATURE_CONFIG)}.")

    base_dir = Path(data_dir)
    if (base_dir / "pddb2").is_dir() and not (base_dir / f"{plm_tag}.parti.parquet").is_file():
        base_dir = base_dir / "pddb2"

    cfg = TASK_FEATURE_CONFIG[task_key]
    poolings = cfg["poolings"]
    extras = cfg["extra_features"]

    first_pool_path = base_dir / f"{plm_tag}.{poolings[0]}.parquet"
    if not first_pool_path.is_file():
        raise FileNotFoundError(f"Arquivo PLM não encontrado: {first_pool_path}")

    target_ids, first_mat = _read_parquet_head(first_pool_path, max_rows=n_samples if n_samples > 0 else None)
    blocks: List[np.ndarray] = [first_mat]
    block_desc: List[str] = [f"{poolings[0]}:{first_mat.shape[1]}"]

    for pool in poolings[1:]:
        p_path = base_dir / f"{plm_tag}.{pool}.parquet"
        if not p_path.is_file():
            raise FileNotFoundError(f"Arquivo PLM não encontrado: {p_path}")
        p_ids, p_mat = _read_parquet_head(p_path, max_rows=None)
        aligned, matched = _align_feature_block(target_ids, p_ids, p_mat, missing_fill=missing_fill)
        blocks.append(aligned)
        block_desc.append(f"{pool}:{aligned.shape[1]} ({matched}/{len(target_ids)})")

    for ext in extras:
        fname = EXTRA_FEATURE_FILES.get(ext)
        if fname is None:
            raise ValueError(f"Feature extra sem mapeamento de arquivo: {ext!r}")
        e_path = base_dir / fname
        if not e_path.is_file():
            raise FileNotFoundError(f"Arquivo de feature extra não encontrado: {e_path}")
        e_ids, e_mat = _read_parquet_head(e_path, max_rows=None)
        aligned, matched = _align_feature_block(target_ids, e_ids, e_mat, missing_fill=missing_fill)
        blocks.append(aligned)
        block_desc.append(f"{ext}:{aligned.shape[1]} ({matched}/{len(target_ids)})")

    X = np.ascontiguousarray(np.hstack(blocks), dtype=np.float32)
    if verbose:
        print(
            f"Features ({task_key} | {base_dir}): {X.shape[0]} proteínas × {X.shape[1]} dims "
            f"[{' + '.join(block_desc)}]"
        )
    if expected_n_features is not None and X.shape[1] != expected_n_features:
        raise ValueError(
            f"Dimensão incompatível: X tem {X.shape[1]} colunas ({' + '.join(block_desc)}), "
            f"mas o modelo espera {expected_n_features}."
        )
    return target_ids, X


def _ensure_probabilities(pred: np.ndarray, postprocess: str) -> np.ndarray:
    arr = np.asarray(pred, dtype=np.float32)
    if postprocess == "sigmoid":
        if arr.size > 0 and (float(np.nanmin(arr)) < -1e-4 or float(np.nanmax(arr)) > 1.0 + 1e-4):
            return (1.0 / (1.0 + np.exp(-np.clip(arr, -88.0, 88.0)))).astype(np.float32)
    return arr


def _predict_orig_fold(
    orig_model: Any,
    X: np.ndarray,
    postprocess: str,
    engine: str = "auto",
    nthread: int = 0,
) -> Tuple[np.ndarray, str]:
    """Roda inferência no fold `.joblib` original usando `TLPredictor` (se disponível) ou CPU NumPy."""
    if engine in ("auto", "tlpredictor"):
        try:
            from py_boost import TLPredictor  # type: ignore

            tlp = TLPredictor(orig_model)
            pred = tlp.predict(X)
            return _ensure_probabilities(pred, postprocess), "TLPredictor"
        except Exception:
            if engine == "tlpredictor":
                raise
    raw = _predict_raw_pyboost_cpu(orig_model, X)
    if postprocess == "sigmoid":
        return (1.0 / (1.0 + np.exp(-np.clip(raw, -88.0, 88.0)))).astype(np.float32), "numpy"
    return raw, "numpy"


def _predict_compact_fold(
    compact: CompactPyBoostFold,
    X: np.ndarray,
    engine: str = "auto",
    nthread: int = 0,
    batch_size: Optional[int] = 4096,
) -> Tuple[np.ndarray, str]:
    """Roda inferência no fold `.pbz` via `TLPredictor`, `treelite.gtil` ou NumPy puro."""
    if engine in ("auto", "tlpredictor"):
        try:
            from py_boost import TLPredictor  # type: ignore

            tlp = TLPredictor(compact.to_pyboost_model())
            pred = tlp.predict(X)
            return _ensure_probabilities(pred, compact.postprocess), "TLPredictor"
        except Exception:
            if engine == "tlpredictor":
                raise
    if engine in ("auto", "treelite"):
        try:
            import treelite.gtil  # type: ignore

            tl_model = compact.to_treelite_model()
            kwargs = {"nthread": nthread} if nthread > 0 else {}
            pred = treelite.gtil.predict(tl_model, X, **kwargs)
            if pred.ndim == 3 and pred.shape[-1] == 1:
                pred = pred[..., 0]
            return _ensure_probabilities(pred, compact.postprocess), "treelite.gtil"
        except Exception:
            if engine == "treelite":
                raise
    return compact.predict(X, batch_size=batch_size), "numpy"


def _compute_pred_comparison(p_ref: np.ndarray, p_cmp: np.ndarray) -> Dict[str, Any]:
    ref = np.asarray(p_ref, dtype=np.float64).ravel()
    cmp_ = np.asarray(p_cmp, dtype=np.float64).ravel()
    diff = np.abs(ref - cmp_)

    ref_c = ref - ref.mean()
    cmp_c = cmp_ - cmp_.mean()
    denom = float(np.sqrt(np.sum(ref_c * ref_c) * np.sum(cmp_c * cmp_c)))
    pearson_r = float(np.sum(ref_c * cmp_c) / denom) if denom > 0.0 else 1.0

    thresholds: Dict[str, Dict[str, float]] = {}
    for thr in (0.1, 0.3, 0.5, 0.7):
        b_ref = ref >= thr
        b_cmp = cmp_ >= thr
        tp = int(np.sum(b_ref & b_cmp))
        fp = int(np.sum((~b_ref) & b_cmp))
        fn = int(np.sum(b_ref & (~b_cmp)))
        agree = float(np.mean(b_ref == b_cmp))
        f1 = (2.0 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 1.0
        thresholds[f"{thr:.1f}"] = {"agreement": agree, "f1_vs_orig": f1, "n_pos_orig": int(np.sum(b_ref))}

    return {
        "max_abs_err": float(diff.max()) if diff.size else 0.0,
        "mean_abs_err": float(diff.mean()) if diff.size else 0.0,
        "p99_abs_err": float(np.quantile(diff, 0.99)) if diff.size else 0.0,
        "rmse": float(np.sqrt(np.mean((ref - cmp_) ** 2))) if diff.size else 0.0,
        "pearson_r": pearson_r,
        "thresholds": thresholds,
    }


def benchmark_cluster(
    cluster_dir: str | Path,
    out_dir: Optional[str | Path] = None,
    data_dir: Optional[str | Path] = None,
    task: str = "BP",
    plm_tag: str = "esm2_150",
    precision: str = "float16",
    compression: str = "auto",
    level: int = 3,
    byte_shuffle: bool = True,
    prune_tol: float = 0.0,
    keep_global_importance: bool = False,
    n_samples: int = 1000,
    missing_fill: float = np.nan,
    engine: str = "auto",
    nthread: int = 0,
    json_out: Optional[str | Path] = None,
    seed: int = 42,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Carrega um cluster inteiro (todos os folds `fold_*.joblib`), converte cada fold para `.pbz`
    (padrão `float16`) e executa predição em streaming fold-a-fold comparando os modelos originais
    contra os compactados (por fold e no ensemble médio de 5 folds).
    """
    c_dir = Path(cluster_dir)
    if not c_dir.is_dir():
        raise FileNotFoundError(f"Diretório do cluster não encontrado: {c_dir}")

    fold_paths = sorted(c_dir.glob("fold_*.joblib"))
    if not fold_paths:
        raise FileNotFoundError(f"Nenhum arquivo `fold_*.joblib` encontrado em {c_dir}")

    pbz_dir = Path(out_dir) if out_dir is not None else c_dir.parent / f"{c_dir.name}_pbz_{precision}"
    pbz_dir.mkdir(parents=True, exist_ok=True)

    # Descobre n_features / n_outputs a partir do primeiro fold antes de carregar features
    first_meta_model = load_pyboost_joblib_cpu_safe(fold_paths[0])
    n_feats = int(getattr(first_meta_model, "nfeats", 0))
    n_outputs = int(np.asarray(first_meta_model.base_score).shape[0])
    postprocess, loss_name = _detect_postprocess(first_meta_model)
    del first_meta_model

    if data_dir is not None:
        protein_ids, X = load_task_features_from_pddb2(
            data_dir=data_dir,
            task=task,
            plm_tag=plm_tag,
            n_samples=n_samples,
            missing_fill=missing_fill,
            expected_n_features=n_feats,
            verbose=verbose,
        )
        feature_source = str(Path(data_dir))
    else:
        rng = np.random.default_rng(seed)
        n_eff = n_samples if n_samples > 0 else 512
        X = rng.normal(0.0, 0.5, size=(n_eff, n_feats)).astype(np.float32)
        X[rng.random(X.shape) < 0.01] = np.nan
        protein_ids = [f"SYNTH_{i:05d}" for i in range(n_eff)]
        feature_source = "synthetic"
        if verbose:
            print(f"Features (sintéticas): {X.shape[0]} amostras × {X.shape[1]} dims")

    n_folds = len(fold_paths)
    ens_orig = np.zeros((X.shape[0], n_outputs), dtype=np.float64)
    ens_pbz = np.zeros((X.shape[0], n_outputs), dtype=np.float64)

    fold_reports: List[Dict[str, Any]] = []
    tot_orig_bytes = 0
    tot_pbz_bytes = 0
    tot_trees_orig = 0
    tot_trees_kept = 0
    tot_orig_load_s = 0.0
    tot_orig_pred_s = 0.0
    tot_pbz_load_s = 0.0
    tot_pbz_pred_s = 0.0
    tot_deflate_s = 0.0

    mb = 1024.0 * 1024.0
    if verbose:
        print(
            f"\n=== Benchmark Cluster: {c_dir.name} ({n_folds} folds | {n_outputs} termos {task.upper()} | "
            f"loss={loss_name} | precisão={precision}) ==="
        )

    for f_path in fold_paths:
        pbz_path = pbz_dir / f"{f_path.stem}.pbz"

        # 1. Compactação (.joblib -> .pbz)
        def_stats = deflate_fold(
            f_path,
            pbz_path,
            precision=precision,
            compression=compression,
            level=level,
            byte_shuffle=byte_shuffle,
            prune_tol=prune_tol,
            keep_global_importance=keep_global_importance,
        )
        tot_deflate_s += def_stats["elapsed_s"]
        tot_orig_bytes += def_stats["original_bytes"]
        tot_pbz_bytes += def_stats["compact_bytes"]
        tot_trees_orig += def_stats["n_trees_original"]
        tot_trees_kept += def_stats["n_trees_kept"]

        # 2. Load + predição do modelo ORIGINAL (.joblib)
        t0 = time.perf_counter()
        orig_model = load_pyboost_joblib_cpu_safe(f_path)
        orig_load_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        p_orig, orig_eng = _predict_orig_fold(
            orig_model, X, postprocess=postprocess, engine=engine, nthread=nthread
        )
        orig_pred_s = time.perf_counter() - t1
        del orig_model

        # 3. Load + predição do modelo COMPACTADO (.pbz)
        t2 = time.perf_counter()
        compact_model = load_compact_fold(pbz_path)
        pbz_load_s = time.perf_counter() - t2

        t3 = time.perf_counter()
        p_pbz, pbz_eng = _predict_compact_fold(
            compact_model, X, engine=engine, nthread=nthread
        )
        pbz_pred_s = time.perf_counter() - t3
        del compact_model

        tot_orig_load_s += orig_load_s
        tot_orig_pred_s += orig_pred_s
        tot_pbz_load_s += pbz_load_s
        tot_pbz_pred_s += pbz_pred_s

        ens_orig += p_orig.astype(np.float64)
        ens_pbz += p_pbz.astype(np.float64)

        cmp_metrics = _compute_pred_comparison(p_orig, p_pbz)
        f_rep = {
            "fold": f_path.name,
            "pbz_file": str(pbz_path),
            "original_bytes": def_stats["original_bytes"],
            "compact_bytes": def_stats["compact_bytes"],
            "ratio": def_stats["ratio"],
            "n_trees_original": def_stats["n_trees_original"],
            "n_trees_kept": def_stats["n_trees_kept"],
            "n_constant_trees_folded": def_stats["n_constant_trees_folded"],
            "deflate_s": def_stats["elapsed_s"],
            "orig_engine": orig_eng,
            "pbz_engine": pbz_eng,
            "orig_load_s": orig_load_s,
            "orig_pred_s": orig_pred_s,
            "pbz_load_s": pbz_load_s,
            "pbz_pred_s": pbz_pred_s,
            "metrics": cmp_metrics,
        }
        fold_reports.append(f_rep)

        if verbose:
            print(
                f"  [{f_path.name}] "
                f"{def_stats['original_bytes'] / mb:6.1f} MB -> {def_stats['compact_bytes'] / mb:5.1f} MB "
                f"({def_stats['ratio']:4.1f}x) | "
                f"árvores {def_stats['n_trees_original']}->{def_stats['n_trees_kept']} | "
                f"load {orig_load_s:.2f}s->{pbz_load_s:.2f}s | "
                f"pred ({orig_eng}/{pbz_eng}) {orig_pred_s:.2f}s->{pbz_pred_s:.2f}s | "
                f"max_err={cmp_metrics['max_abs_err']:.2e} mae={cmp_metrics['mean_abs_err']:.2e}"
            )

    ens_orig /= n_folds
    ens_pbz /= n_folds
    ens_metrics = _compute_pred_comparison(ens_orig, ens_pbz)

    summary = {
        "cluster": c_dir.name,
        "task": task.upper(),
        "feature_source": feature_source,
        "n_samples": int(X.shape[0]),
        "n_features": n_feats,
        "n_outputs": n_outputs,
        "n_folds": n_folds,
        "precision": precision,
        "compression": compression,
        "pbz_dir": str(pbz_dir),
        "total_original_bytes": tot_orig_bytes,
        "total_compact_bytes": tot_pbz_bytes,
        "total_ratio": tot_orig_bytes / max(tot_pbz_bytes, 1),
        "total_trees_original": tot_trees_orig,
        "total_trees_kept": tot_trees_kept,
        "total_deflate_s": tot_deflate_s,
        "total_orig_load_s": tot_orig_load_s,
        "total_orig_pred_s": tot_orig_pred_s,
        "total_pbz_load_s": tot_pbz_load_s,
        "total_pbz_pred_s": tot_pbz_pred_s,
        "ensemble_metrics": ens_metrics,
        "folds": fold_reports,
    }

    if verbose:
        print("\n--- Resumo Comparativo do Cluster (Ensemble médio dos folds) ---")
        print(
            f"  Tamanho total : {tot_orig_bytes / mb:.2f} MB -> {tot_pbz_bytes / mb:.2f} MB "
            f"({summary['total_ratio']:.2f}x menor) | pbz em: {pbz_dir}"
        )
        print(
            f"  Árvores totais: {tot_trees_orig:,} -> {tot_trees_kept:,} "
            f"({tot_trees_orig - tot_trees_kept:,} constantes dobradas)"
        )
        print(
            f"  Tempo Load    : original {tot_orig_load_s:.2f}s vs pbz {tot_pbz_load_s:.2f}s "
            f"({tot_orig_load_s / max(tot_pbz_load_s, 1e-9):.2f}x)"
        )
        print(
            f"  Tempo Pred    : original {tot_orig_pred_s:.2f}s vs pbz {tot_pbz_pred_s:.2f}s "
            f"({tot_orig_pred_s / max(tot_pbz_pred_s, 1e-9):.2f}x)"
        )
        print(
            f"  Erro Ensemble : max={ens_metrics['max_abs_err']:.6e} | "
            f"p99={ens_metrics['p99_abs_err']:.6e} | "
            f"MAE={ens_metrics['mean_abs_err']:.6e} | "
            f"RMSE={ens_metrics['rmse']:.6e} | "
            f"Pearson r={ens_metrics['pearson_r']:.8f}"
        )
        print("  Concordância por limiar de probabilidade (pbz vs original):")
        for thr, tstats in ens_metrics["thresholds"].items():
            print(
                f"    p >= {thr}: agreement={100.0 * tstats['agreement']:.4f}% | "
                f"F1={tstats['f1_vs_orig']:.6f} (positivos originais: {tstats['n_pos_orig']:,})"
            )

    if json_out is not None:
        out_json = Path(json_out)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if verbose:
            print(f"  Relatório JSON salvo em: {out_json}")

    return summary



# ---------------------------------------------------------------------------
# Full-experiment export (mirrors bin/convert_models_to_onnx.py conventions)
# ---------------------------------------------------------------------------


def _find_latest_experiment(experiments_root: Path) -> Path:
    if not experiments_root.is_dir():
        raise FileNotFoundError(f"Diretório de experimentos não encontrado: {experiments_root}")
    candidates = [
        d
        for d in sorted(experiments_root.iterdir())
        if d.is_dir() and any((d / "models").glob("*/fold_*.joblib"))
    ]
    if not candidates:
        raise FileNotFoundError(
            f"Nenhum experimento com `models/*/fold_*.joblib` encontrado em {experiments_root}"
        )
    return candidates[-1]


def _cluster_matches_tasks(cluster_name: str, tasks: Optional[List[str]]) -> bool:
    if not tasks:
        return True
    low = cluster_name.lower()
    for t in tasks:
        tl = t.lower()
        if low.startswith(f"{tl}_") or low == tl:
            return True
    return False


def _export_fold_worker(
    args: Tuple[str, str, str, str, int, bool, float, bool, bool, bool]
) -> Dict[str, Any]:
    in_p, out_p, precision, compression, level, byte_shuffle, prune_tol, keep_imp, overwrite, verify = args
    in_path = Path(in_p)
    out_path = Path(out_p)
    if out_path.is_file() and not overwrite:
        orig_b = in_path.stat().st_size
        comp_b = out_path.stat().st_size
        return {
            "input": in_p,
            "output": out_p,
            "skipped": True,
            "original_bytes": orig_b,
            "compact_bytes": comp_b,
            "ratio": orig_b / max(comp_b, 1),
            "elapsed_s": 0.0,
        }
    res = deflate_fold(
        in_path,
        out_path,
        precision=precision,
        compression=compression,
        level=level,
        byte_shuffle=byte_shuffle,
        prune_tol=prune_tol,
        keep_global_importance=keep_imp,
    )
    res["skipped"] = False
    if verify:
        ver = verify_fold(in_path, out_path, n_samples=128, verbose=False)
        res["verify_prob_max_err"] = ver["prob_max_abs_err"]
    return res


def export_experiment_to_pbz(
    experiment_dir: Optional[str | Path] = None,
    latest_experiment: bool = False,
    experiments_root: Optional[str | Path] = None,
    output_dir: Optional[str | Path] = None,
    tasks: Optional[List[str]] = None,
    clusters: Optional[List[str]] = None,
    precision: str = "float16",
    compression: str = "auto",
    level: int = 3,
    byte_shuffle: bool = True,
    prune_tol: float = 0.0,
    keep_global_importance: bool = False,
    workers: int = 1,
    overwrite: bool = False,
    verify: bool = False,
    remove_joblib_after_export: bool = False,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Exporta um experimento ProteoPrism já treinado (`<exp_dir>/models/<cluster>/fold_*.joblib`)
    para `<output_dir>/<cluster>/fold_*.pbz` (padrão: `<exp_dir>/compact_models`).

    Seguro para retomar após interrupção no Slurm: pula `.pbz` já existentes quando `overwrite=False`.
    Copia arquivos auxiliares de metadados (`targets.txt`, `targets.tsv`, `metadata.json`) se existirem
    e salva `<output_dir>/export_summary.json`.
    """
    if experiment_dir is None and not latest_experiment:
        raise ValueError("Informe `experiment_dir` ou `latest_experiment=True`.")

    if experiment_dir is not None:
        exp_dir = Path(experiment_dir).resolve()
    else:
        default_root = Path(__file__).resolve().parent.parent / "outputs" / "experiments"
        exp_root = Path(experiments_root).resolve() if experiments_root is not None else default_root
        exp_dir = _find_latest_experiment(exp_root)

    models_dir = exp_dir / "models"
    if not models_dir.is_dir():
        raise FileNotFoundError(f"Diretório `models/` não encontrado em {exp_dir}")

    out_root = Path(output_dir).resolve() if output_dir is not None else (exp_dir / "compact_models")
    out_root.mkdir(parents=True, exist_ok=True)

    cluster_filter = set(clusters) if clusters else None
    cluster_dirs = sorted(
        d
        for d in models_dir.iterdir()
        if d.is_dir()
        and any(d.glob("fold_*.joblib"))
        and _cluster_matches_tasks(d.name, tasks)
        and (cluster_filter is None or d.name in cluster_filter)
    )
    if not cluster_dirs:
        raise FileNotFoundError(
            f"Nenhum cluster correspondente encontrado em {models_dir} "
            f"(tasks={tasks}, clusters={clusters})."
        )

    fold_tasks: List[Tuple[str, str, str, str, int, bool, float, bool, bool, bool]] = []
    for c_dir in cluster_dirs:
        dst_c_dir = out_root / c_dir.name
        dst_c_dir.mkdir(parents=True, exist_ok=True)
        for aux_name in ("targets.txt", "targets.tsv", "metadata.json"):
            aux_src = c_dir / aux_name
            aux_dst = dst_c_dir / aux_name
            if aux_src.is_file() and (overwrite or not aux_dst.is_file()):
                shutil.copy2(aux_src, aux_dst)
        for f_path in sorted(c_dir.glob("fold_*.joblib")):
            out_pbz = dst_c_dir / f"{f_path.stem}.pbz"
            fold_tasks.append(
                (
                    str(f_path),
                    str(out_pbz),
                    precision,
                    compression,
                    level,
                    byte_shuffle,
                    prune_tol,
                    keep_global_importance,
                    overwrite,
                    verify,
                )
            )

    if verbose:
        print(
            f"=== Exportando experimento: {exp_dir.name} ===\n"
            f"  Origem   : {models_dir}\n"
            f"  Destino  : {out_root}\n"
            f"  Clusters : {len(cluster_dirs)} | Folds: {len(fold_tasks)} | "
            f"Precisão: {precision} | Workers: {workers} | Overwrite: {overwrite}"
        )

    t0 = time.perf_counter()
    results: List[Dict[str, Any]] = []
    if workers <= 1:
        for idx, task in enumerate(fold_tasks, 1):
            res = _export_fold_worker(task)
            results.append(res)
            if verbose and (idx % 25 == 0 or idx == len(fold_tasks)):
                print(f"  Progresso: {idx}/{len(fold_tasks)} folds")
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            for idx, res in enumerate(ex.map(_export_fold_worker, fold_tasks), 1):
                results.append(res)
                if verbose and (idx % 25 == 0 or idx == len(fold_tasks)):
                    print(f"  Progresso: {idx}/{len(fold_tasks)} folds")

    joblib_removed = 0
    if remove_joblib_after_export:
        for res in results:
            if Path(res["output"]).is_file() and Path(res["input"]).is_file():
                Path(res["input"]).unlink()
                joblib_removed += 1

    elapsed = time.perf_counter() - t0
    tot_orig = sum(int(r["original_bytes"]) for r in results)
    tot_comp = sum(int(r["compact_bytes"]) for r in results)
    n_skipped = sum(1 for r in results if r.get("skipped"))
    n_converted = len(results) - n_skipped
    max_verify_err = max((float(r.get("verify_prob_max_err", 0.0)) for r in results), default=0.0)

    summary = {
        "experiment_dir": str(exp_dir),
        "output_dir": str(out_root),
        "precision": precision,
        "compression": compression,
        "n_clusters": len(cluster_dirs),
        "total_pbz_files": len(results),
        "n_converted": n_converted,
        "n_skipped_existing": n_skipped,
        "total_original_size_bytes": tot_orig,
        "total_pbz_size_bytes": tot_comp,
        "compression_ratio": tot_orig / max(tot_comp, 1),
        "elapsed_s": elapsed,
        "verified": bool(verify),
        "max_verify_prob_err": max_verify_err if verify else None,
        "joblib_removed": joblib_removed,
    }
    (out_root / "export_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if verbose:
        gb = 1024.0**3
        print(
            f"Concluído em {elapsed:.1f}s: {len(cluster_dirs)} clusters / {len(results)} folds "
            f"({n_converted} convertidos, {n_skipped} pulados) | "
            f"{tot_orig / gb:.2f} GB -> {tot_comp / gb:.2f} GB ({summary['compression_ratio']:.2f}x menor)"
        )
        if verify:
            print(f"  Erro máx. de probabilidade verificado: {max_verify_err:.6e}")
        if joblib_removed:
            print(f"  Arquivos .joblib removidos após exportação: {joblib_removed}")

    return summary

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Audita, compacta (.joblib -> .pbz) e valida folds Py-Boost em CPU."
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    p_aud = sub.add_parser("audit", help="Inspeciona o peso interno de um fold .joblib")
    p_aud.add_argument("joblib_path", help="Caminho para fold_X.joblib")

    p_def = sub.add_parser("deflate", help="Compacta um único fold .joblib para .pbz")
    p_def.add_argument("joblib_path", help="Caminho para fold_X.joblib")
    p_def.add_argument("--out", "-o", required=True, help="Caminho de saída .pbz")
    p_def.add_argument("--precision", choices=("float32", "float16", "int8"), default="float16")
    p_def.add_argument("--compression", choices=("auto", "zstd", "zlib", "none"), default="auto")
    p_def.add_argument("--level", type=int, default=3)
    p_def.add_argument("--no-shuffle", action="store_true")
    p_def.add_argument("--prune-tol", type=float, default=0.0)
    p_def.add_argument("--keep-global-importance", action="store_true")

    p_ver = sub.add_parser("verify", help="Valida precisão numérica entre .joblib e .pbz")
    p_ver.add_argument("joblib_path")
    p_ver.add_argument("pbz_path")
    p_ver.add_argument("--samples", type=int, default=512)

    p_bat = sub.add_parser("batch-deflate", help="Compacta recursivamente uma pasta de folds .joblib")
    p_bat.add_argument("in_dir")
    p_bat.add_argument("--out-dir", required=True)
    p_bat.add_argument("--pattern", default="fold_*.joblib")
    p_bat.add_argument("--precision", choices=("float32", "float16", "int8"), default="float16")
    p_bat.add_argument("--compression", choices=("auto", "zstd", "zlib", "none"), default="auto")
    p_bat.add_argument("--level", type=int, default=3)
    p_bat.add_argument("--no-shuffle", action="store_true")
    p_bat.add_argument("--prune-tol", type=float, default=0.0)
    p_bat.add_argument("--keep-global-importance", action="store_true")
    p_bat.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))

    p_cls = sub.add_parser(
        "benchmark-cluster",
        help="Converte um cluster inteiro (.joblib -> .pbz) e compara predições originais vs compactadas",
    )
    p_cls.add_argument("cluster_dir", help="Pasta do cluster (ex.: models/bp_c000)")
    p_cls.add_argument(
        "--data-dir",
        default=None,
        help="Pasta `data/` ou `data/pddb2/` com os parquets de features (se omitido, usa dados sintéticos)",
    )
    p_cls.add_argument(
        "--out-dir",
        default=None,
        help="Pasta de saída dos .pbz (padrão: <cluster_dir>_pbz_<precision>)",
    )
    p_cls.add_argument("--task", choices=("BP", "MF", "CC", "DEEPLOC"), default="BP")
    p_cls.add_argument("--plm-tag", default="esm2_150")
    p_cls.add_argument("--precision", choices=("float32", "float16", "int8"), default="float16")
    p_cls.add_argument("--compression", choices=("auto", "zstd", "zlib", "none"), default="auto")
    p_cls.add_argument("--level", type=int, default=3)
    p_cls.add_argument("--no-shuffle", action="store_true")
    p_cls.add_argument("--prune-tol", type=float, default=0.0)
    p_cls.add_argument("--keep-global-importance", action="store_true")
    p_cls.add_argument(
        "--n-samples",
        type=int,
        default=1000,
        help="Número de proteínas a avaliar (0 = todas do parquet; padrão: 1000)",
    )
    p_cls.add_argument(
        "--missing-fill",
        choices=("nan", "zero"),
        default="nan",
        help="Valor para proteínas ausentes em interpro/taxid (padrão: nan)",
    )
    p_cls.add_argument(
        "--engine",
        choices=("auto", "tlpredictor", "treelite", "numpy"),
        default="auto",
        help="Motor de inferência (auto usa TLPredictor se disponível, senão treelite/numpy)",
    )
    p_cls.add_argument("--nthread", type=int, default=0, help="Threads para Treelite (0 = padrão)")
    p_cls.add_argument("--json-out", default=None, help="Salva o relatório detalhado em JSON")

    p_exp = sub.add_parser(
        "export-experiment",
        help="Exporta um experimento ProteoPrism já treinado (models/*/fold_*.joblib -> compact_models/)",
    )
    src_grp = p_exp.add_mutually_exclusive_group(required=True)
    src_grp.add_argument("--experiment-dir", default=None, help="Diretório do experimento (ex.: outputs/experiments/<exp>)")
    src_grp.add_argument("--latest-experiment", action="store_true", help="Seleciona automaticamente o experimento mais recente")
    p_exp.add_argument("--experiments-root", default=None, help="Raiz de experimentos (padrão: <projeto>/outputs/experiments)")
    p_exp.add_argument("--output-dir", default=None, help="Diretório de saída (padrão: <experiment_dir>/compact_models)")
    p_exp.add_argument("--tasks", nargs="+", choices=("MF", "BP", "CC", "DEEPLOC"), default=None)
    p_exp.add_argument("--clusters", nargs="+", default=None, help="Subconjunto de clusters (ex.: bp_c000 bp_c082)")
    p_exp.add_argument("--precision", choices=("float32", "float16", "int8"), default="float16")
    p_exp.add_argument("--compression", choices=("auto", "zstd", "zlib", "none"), default="auto")
    p_exp.add_argument("--level", type=int, default=3)
    p_exp.add_argument("--no-shuffle", action="store_true")
    p_exp.add_argument("--prune-tol", type=float, default=0.0)
    p_exp.add_argument("--keep-global-importance", action="store_true")
    p_exp.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    p_exp.add_argument("--overwrite", action="store_true", help="Sobrescreve .pbz já existentes")
    p_exp.add_argument("--verify", action="store_true", help="Valida erro numérico de cada fold após converter")
    p_exp.add_argument(
        "--remove-joblib-after-export",
        action="store_true",
        help="Remove os fold_*.joblib originais após exportação bem-sucedida",
    )

    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.cmd == "audit":
        audit_fold(args.joblib_path, verbose=True)
    elif args.cmd == "deflate":
        res = deflate_fold(
            args.joblib_path,
            args.out,
            precision=args.precision,
            compression=args.compression,
            level=args.level,
            byte_shuffle=not args.no_shuffle,
            prune_tol=args.prune_tol,
            keep_global_importance=args.keep_global_importance,
        )
        mb = 1024.0 * 1024.0
        print(
            f"Compactado ({res['precision']}, {res['compression']}): "
            f"{res['original_bytes'] / mb:.2f} MB -> {res['compact_bytes'] / mb:.2f} MB "
            f"({res['ratio']:.1f}x menor) em {res['elapsed_s']:.2f}s | "
            f"{res['n_trees_original']} -> {res['n_trees_kept']} árvores "
            f"({res['n_constant_trees_folded']} constantes dobradas)"
        )
    elif args.cmd == "verify":
        verify_fold(args.joblib_path, args.pbz_path, n_samples=args.samples, verbose=True)
    elif args.cmd == "batch-deflate":
        batch_deflate(
            args.in_dir,
            args.out_dir,
            pattern=args.pattern,
            precision=args.precision,
            compression=args.compression,
            level=args.level,
            byte_shuffle=not args.no_shuffle,
            prune_tol=args.prune_tol,
            keep_global_importance=args.keep_global_importance,
            workers=args.workers,
        )
    elif args.cmd == "benchmark-cluster":
        benchmark_cluster(
            cluster_dir=args.cluster_dir,
            out_dir=args.out_dir,
            data_dir=args.data_dir,
            task=args.task,
            plm_tag=args.plm_tag,
            precision=args.precision,
            compression=args.compression,
            level=args.level,
            byte_shuffle=not args.no_shuffle,
            prune_tol=args.prune_tol,
            keep_global_importance=args.keep_global_importance,
            n_samples=args.n_samples,
            missing_fill=np.nan if args.missing_fill == "nan" else 0.0,
            engine=args.engine,
            nthread=args.nthread,
            json_out=args.json_out,
        )
    elif args.cmd == "export-experiment":
        export_experiment_to_pbz(
            experiment_dir=args.experiment_dir,
            latest_experiment=args.latest_experiment,
            experiments_root=args.experiments_root,
            output_dir=args.output_dir,
            tasks=args.tasks,
            clusters=args.clusters,
            precision=args.precision,
            compression=args.compression,
            level=args.level,
            byte_shuffle=not args.no_shuffle,
            prune_tol=args.prune_tol,
            keep_global_importance=args.keep_global_importance,
            workers=args.workers,
            overwrite=args.overwrite,
            verify=args.verify,
            remove_joblib_after_export=args.remove_joblib_after_export,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())