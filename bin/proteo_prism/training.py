
import cupy as cp
# ==========================================
# ATIVAÇÃO DA UNIFIED MEMORY (CUDA MANAGED)
# ==========================================
# Permite que alocações acima do limite da VRAM (16GB) transbordem para a RAM do host.
cp.cuda.set_allocator(cp.cuda.MemoryPool(cp.cuda.malloc_managed).malloc)
# ==========================================

from copy import copy
from random import sample

try:
    from py_boost import Callback
except ImportError as err:
    print(err)
    print("No CUDA device available, canceling training")
    quit(1)

from py_boost.gpu.losses import BCELoss, BCEMetric
from py_boost import GradientBoosting
from py_boost.multioutput.sketching import RandomSamplingSketch
import numpy as np
import networkx as nx
import obonet

from proteo_prism.custom_statistics import fmax, fmax_dual, macro_fmax_dual

def to_float32(arr):
    """Garante que o array seja float32, C-contíguo e gravável (exigido pelo Numba do Py-Boost)."""
    if arr is None:
        return None
    if isinstance(arr, np.ndarray):
        if arr.dtype != np.float32 or not arr.flags.writeable or not arr.flags.c_contiguous:
            return np.array(arr, dtype=np.float32, copy=True, order="C")
        return arr
    elif isinstance(arr, cp.ndarray) and arr.dtype != cp.float32:
        return arr.astype(np.float32)
    return arr

class BCEWithNaNLoss(BCELoss):

    def base_score(self, y_true):
        # Replace .mean with nanmean function to calc base score
        means = cp.nanmean(y_true, axis=0)
        means = cp.where(cp.isnan(means), 0, means)
        means = cp.clip(means, self.clip_value, 1 - self.clip_value)

        return cp.log(means / (1 - means))

    def get_grad_hess(self, y_true, y_pred):
        # first, get nan mask for y_true
        mask = cp.isnan(y_true)
        # then, compute loss with any values at nan places just to prevent the exception
        grad, hess = super().get_grad_hess(cp.where(mask, 0, y_true), y_pred)
        # invert mask
        mask = (~mask).astype(cp.float32)
        # multiply grad and hess on inverted mask
        # now grad and hess eq. 0 on NaN points
        # that actually means that prediction on that place should not be updated
        grad = grad * mask
        hess = hess * mask

        return grad, hess


class BCEwithNaNMetric(BCEMetric):

    def __call__(self, y_true, y_pred, sample_weight=None):
        mask = ~cp.isnan(y_true)

        err = super().error(cp.where(mask, y_true, 0), y_pred)
        err = err * mask

        if sample_weight is not None:
            err = err * sample_weight
            mask = mask * sample_weight

        return float(err.sum() / mask.sum())


class WarmStart(Callback):

    def __init__(self, model):
        model.to_cpu()
        self.model = copy(model)
        self.model.postprocess_fn = lambda x: x

    def before_train(self, build_info):
        build_info["model"].base_score = cp.asarray(self.model.base_score)

        train = build_info["data"]["train"]
        train["ensemble"] = cp.asarray(self.model.predict(train["features_cpu"]))

        valid = build_info["data"]["valid"]
        valid["ensemble"] = [
            cp.asarray(self.model.predict(x)) for x in valid["features_cpu"]
        ]

        self.model.to_cpu()

        return

    def after_train(self, build_info):
        build_info["model"].models = self.model.models + build_info["model"].models
        # update the actual iteration
        build_info["num_iter"] = build_info["num_iter"] + len(self.model.models)
        # update the actual best round
        early_stop = build_info["model"].callbacks.callbacks[-1]
        early_stop.best_round = early_stop.best_round + len(self.model.models)

        # not to store old trees multiple times
        self.model = None

        return

def eval_param_comb(params_dict, train_x, test_x, train_y, test_y, mask_nan=True):
    train_x = to_float32(train_x)
    train_y = to_float32(train_y)
    test_x = to_float32(test_x)
    test_y = to_float32(test_y)

    try:
        if mask_nan:
            model = GradientBoosting(
                # "bce",
                BCEWithNaNLoss(),
                BCEwithNaNMetric(),
                ntrees=params_dict["ntrees"],
                lr=params_dict["lr"],
                min_gain_to_split=params_dict["min_gain_to_split"],
                es=params_dict["es"],
                lambda_l2=params_dict["lambda_l2"],
                gd_steps=params_dict["gd_steps"],
                subsample=params_dict["subsample"],
                colsample=params_dict["colsample"],
                min_data_in_leaf=params_dict["min_data_in_leaf"],
                use_hess=params_dict["use_hess"],
                max_bin=params_dict["max_bin"],
                max_depth=params_dict["max_depth"],
            )
        else:
            model = GradientBoosting(
                "bce",
                ntrees=params_dict["ntrees"],
                lr=params_dict["lr"],
                min_gain_to_split=params_dict["min_gain_to_split"],
                es=params_dict["es"],
                lambda_l2=params_dict["lambda_l2"],
                gd_steps=params_dict["gd_steps"],
                subsample=params_dict["subsample"],
                colsample=params_dict["colsample"],
                min_data_in_leaf=params_dict["min_data_in_leaf"],
                use_hess=params_dict["use_hess"],
                max_bin=params_dict["max_bin"],
                max_depth=params_dict["max_depth"],
            )

        model.fit(train_x, train_y, eval_sets=[{"X": test_x, "y": test_y}])

        y_pred = model.predict(test_x)

        # fmax_fuzzy, fmax_cafa = fmax_dual(test_y, y_pred)
        fmax_fuzzy, _, fmax_fuzzy_all, _ = macro_fmax_dual(test_y, y_pred)
        print(f"All FMAX values:")
        print(f"Fuzzy: {fmax_fuzzy_all}")

        del model
        import gc

        gc.collect()

        return fmax_fuzzy, fmax_fuzzy_all, True
    except Exception as e:
        print(f"Error in param combination {params_dict}: {e}")
        return -1, -1, False


def train_param_comb(params_dict, train_x, test_x, train_y, test_y):
    train_x = to_float32(train_x)
    train_y = to_float32(train_y)
    test_x = to_float32(test_x)
    test_y = to_float32(test_y)
    
    try:
        model = GradientBoosting(
            # "bce",
            BCEWithNaNLoss(),
            BCEwithNaNMetric(),
            ntrees=params_dict["ntrees"],
            lr=params_dict["lr"],
            min_gain_to_split=params_dict["min_gain_to_split"],
            es=params_dict["es"],
            lambda_l2=params_dict["lambda_l2"],
            gd_steps=params_dict["gd_steps"],
            subsample=params_dict["subsample"],
            colsample=params_dict["colsample"],
            min_data_in_leaf=params_dict["min_data_in_leaf"],
            use_hess=params_dict["use_hess"],
            max_bin=params_dict["max_bin"],
            max_depth=params_dict["max_depth"],
        )

        model.fit(train_x, train_y, eval_sets=[{"X": test_x, "y": test_y}])

        y_pred_train = model.predict(train_x)
        y_pred_test = model.predict(test_x)

        del model
        import gc

        gc.collect()

        return y_pred_test, y_pred_train, True
    except Exception as e:
        print(f"Error in param combination {params_dict}: {e}")
        return None, None, False

def reduce_train_negatives_to(train_x, train_y, target_ratio, use_nan=True):
    """
    Em modo OWA (`use_nan=True`), detecta linhas onde TODOS os alvos são `NaN`
    (`np.isnan(train_y).all(axis=1)`) e reduz apenas essas linhas totalmente sem evidência
    para `target_ratio` do conjunto final. Linhas que possuem apenas anotações negativas
    explícitas ou condicionais (`0.0` ou soft negatives) têm evidência real e são 100% mantidas.
    """
    print("Train_x shape: ", train_x.shape)
    print("Train_y shape: ", train_y.shape)
    if use_nan:
        is_all_nan = np.isnan(train_y).all(axis=1)
        empty_label = "all-NaN rows"
        info_label = "informative rows (pos and/or neg)"
    else:
        is_all_nan = (train_y == 0).all(axis=1)
        empty_label = "all-zero rows"
        info_label = "positive rows"

    empty_indices = np.where(is_all_nan)[0]
    with_info = np.where(~is_all_nan)[0]

    n_empty = len(empty_indices)
    n_with_info = len(with_info)

    max_empty = 0 if target_ratio <= 0.0 else round(n_with_info * (target_ratio / (1 - target_ratio)))

    if n_empty > max_empty:
        print(
            f"Reducing {empty_label} from {n_empty} to {max_empty} "
            f"(keeping all {n_with_info} {info_label}; target all-NaN share={target_ratio:.2f})."
        )
        if max_empty > 0:
            sampled_empty = np.random.choice(empty_indices, size=max_empty, replace=False)
            indexes_to_keep = np.concatenate((sampled_empty, with_info))
        else:
            indexes_to_keep = with_info.copy()

        np.random.shuffle(indexes_to_keep)
        train_x = train_x[indexes_to_keep]
        train_y = train_y[indexes_to_keep]
    else:
        print(
            f"No need to reduce {empty_label}: {n_empty} <= {max_empty} "
            f"({n_with_info} {info_label} kept)."
        )

    return train_x, train_y
    


def train_and_pred(train_x, train_y, test_x, test_y, params_dict, has_nan):
    train_x = to_float32(train_x)
    train_y = to_float32(train_y)
    test_x = to_float32(test_x)
    test_y = to_float32(test_y)
    
    ncols = train_y.shape[1]
    sketch_perc = 0.2
    sketch_size = round(ncols * sketch_perc)
    sketch_size = max(1, sketch_size)
    print(f"Sketching {sketch_size} out of {ncols} columns...")

    model = GradientBoosting(
        # "bce",
        BCEWithNaNLoss(),
        BCEwithNaNMetric(),
        ntrees=params_dict["ntrees"],
        lr=params_dict["lr"],
        min_gain_to_split=params_dict["min_gain_to_split"],
        es=params_dict["es"],
        lambda_l2=params_dict["lambda_l2"],
        gd_steps=params_dict["gd_steps"],
        subsample=params_dict["subsample"],
        colsample=params_dict["colsample"],
        min_data_in_leaf=params_dict["min_data_in_leaf"],
        use_hess=True,
        max_bin=params_dict["max_bin"],
        max_depth=params_dict["max_depth"],
        multioutput_sketch=RandomSamplingSketch(sketch_size)
    )

    print(params_dict)
    print(train_x.shape, test_x.shape, train_y.shape, test_y.shape)
    print("train_x: ", train_x)
    print("test_x: ", test_x)
    print("train_y: ", train_y)
    print("test_y: ", test_y)
    
    try:
        model.fit(train_x, train_y, eval_sets=[{"X": test_x, "y": test_y}])
    except Exception as e:
        print(f"Error with param combination {params_dict}: {e}")
        del model
        import gc
        gc.collect()
        raise e
    
    y_pred_test = model.predict(test_x)
    del model
    import gc
    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()

    return y_pred_test

def train_and_pred_failsafe(train_x, train_y, test_x, test_y, params_dict):
    try:
        return train_and_pred(train_x, train_y, test_x, test_y, params_dict, True)
    except Exception as e:
        print(f"Error with param combination {params_dict}: {e}")
        return None


def downsample_all_nan_rows(train_x, train_y, nan_to_info_ratio: float = 0.05):
    """
    Remove excess rows where ALL target columns are NaN (`np.isnan(train_y).all(axis=1)`),
    keeping 100% of informative rows (including negative-only rows where x < 0.5) plus
    at most `round(n_not_all_nan * nan_to_info_ratio)` all-NaN background rows.
    """
    is_all_nan = np.isnan(train_y).all(axis=1)
    all_nan_indices = np.where(is_all_nan)[0]
    not_all_nan_indices = np.where(~is_all_nan)[0]

    n_all_nan = len(all_nan_indices)
    n_not_all_nan = len(not_all_nan_indices)
    max_all_nan = max(0, int(round(n_not_all_nan * nan_to_info_ratio)))

    print(
        f"Train rows check: total={len(train_y):,} | "
        f"informative (not all-NaN)={n_not_all_nan:,} | all-NaN={n_all_nan:,}"
    )

    if n_all_nan > max_all_nan:
        print(
            f"Keeping all {n_not_all_nan:,} informative rows + "
            f"{max_all_nan:,} all-NaN rows ({nan_to_info_ratio:.2f} * n_not_all_nan; "
            f"dropped {n_all_nan - max_all_nan:,} all-NaN rows)."
        )
        if max_all_nan > 0:
            sampled_nan = np.random.choice(all_nan_indices, size=max_all_nan, replace=False)
            keep_idx = np.concatenate((not_all_nan_indices, sampled_nan))
        else:
            keep_idx = not_all_nan_indices.copy()
        np.random.shuffle(keep_idx)
        train_x = train_x[keep_idx]
        train_y = train_y[keep_idx]
    else:
        print(
            f"No excess all-NaN rows to drop ({n_all_nan:,} <= {max_all_nan:,})."
        )

    return train_x, train_y


def plot_cluster_loss_progress(
    loss_history_by_split: dict[str, list[tuple[int, float]]],
    task_label: str,
    cluster_id: str,
    out_path: str,
) -> None:
    """
    Atomically write live loss progress plot with one line per CV split.
    Uses Matplotlib's object-oriented Figure + FigureCanvasAgg API (no pyplot
    global state) so it is completely safe to call from a background thread.
    """
    import os
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    palette = ["#1d4e89", "#2a9d8f", "#e9c46a", "#f4a261", "#d94841", "#6d597a"]
    fig = Figure(figsize=(9.5, 5.2), facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)

    has_lines = False
    for idx, (split_name, pts) in enumerate(sorted(loss_history_by_split.items())):
        if not pts:
            continue
        has_lines = True
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        color = palette[idx % len(palette)]
        ax.plot(
            xs,
            ys,
            label=f"{split_name} (iter {xs[-1]}, loss={ys[-1]:.5f})",
            color=color,
            linewidth=1.8,
            alpha=0.92,
        )

    ax.set_xlabel("Boosting Iteration (Trees)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Validation Masked BCE Loss", fontsize=10.5, fontweight="bold")
    ax.set_title(
        f"Live Training Progress — {task_label} ({cluster_id})",
        fontsize=12,
        fontweight="bold",
    )
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if has_lines:
        ax.legend(loc="upper right", fontsize=8.5, framealpha=0.92)

    fig.tight_layout()
    tmp_path = f"{out_path}.tmp.png"
    fig.savefig(tmp_path, dpi=160)
    os.replace(tmp_path, out_path)


class LiveLossProgressCallback(Callback):
    """
    Lightweight Py-Boost callback paired with a concurrent daemon plotting thread.

    - On the main GPU training thread (`after_iteration`), it only appends new
      `(iteration, val_loss)` points from Py-Boost's `EvalHistory` into a
      lock-protected dictionary (microseconds, zero I/O or Matplotlib work).
    - A background `threading.Thread` sleeps for `plot_interval_sec` (default 60s)
      using `Event.wait()`, wakes up to snapshot the history, and renders the
      PNG + JSON atomically off the training thread.
    - When the split finishes (`after_train`), the thread is stopped cleanly and
      one final flush writes the completed curve immediately.
    """

    def __init__(
        self,
        split_label: str,
        loss_history_by_split: dict[str, list[tuple[int, float]]],
        plot_path: str,
        history_json_path: str,
        task_label: str,
        cluster_id: str,
        plot_interval_sec: float = 60.0,
        record_every: int = 10,
    ):
        import threading

        self.split_label = split_label
        self.loss_history_by_split = loss_history_by_split
        self.plot_path = plot_path
        self.history_json_path = history_json_path
        self.task_label = task_label
        self.cluster_id = cluster_id
        self.plot_interval_sec = max(1.0, float(plot_interval_sec))
        self.record_every = max(1, int(record_every))
        self._last_synced_len = 0
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._dirty = False

        with self._lock:
            self.loss_history_by_split[self.split_label] = []

    def _sync_from_eval_history(self, build_info) -> None:
        # Read EvalHistory without recomputing metric on GPU
        eval_hist = None
        for cb in build_info["model"].callbacks.callbacks:
            if hasattr(cb, "history") and isinstance(cb.history, list):
                eval_hist = cb.history
                break

        new_pts: list[tuple[int, float]] = []
        if eval_hist is not None and len(eval_hist) > self._last_synced_len:
            for it_idx in range(self._last_synced_len, len(eval_hist)):
                if it_idx == 0 or (it_idx % self.record_every == 0) or (it_idx == len(eval_hist) - 1):
                    val_list = eval_hist[it_idx]
                    if val_list:
                        new_pts.append((it_idx, float(val_list[-1])))
            self._last_synced_len = len(eval_hist)
        elif "iter_score" in build_info and build_info["iter_score"]:
            it_idx = int(build_info["num_iter"])
            if it_idx == 0 or (it_idx % self.record_every == 0):
                new_pts.append((it_idx, float(build_info["iter_score"][-1])))

        if new_pts:
            with self._lock:
                pts = self.loss_history_by_split[self.split_label]
                for it_idx, val_loss in new_pts:
                    if not pts or pts[-1][0] != it_idx:
                        pts.append((it_idx, val_loss))
                        self._dirty = True

    def _snapshot_and_flush(self, force: bool = False) -> None:
        import json
        import os

        with self._lock:
            if not force and not self._dirty:
                return
            snapshot = {k: list(v) for k, v in self.loss_history_by_split.items()}
            self._dirty = False

        if not any(snapshot.values()):
            return

        plot_cluster_loss_progress(
            snapshot,
            task_label=self.task_label,
            cluster_id=self.cluster_id,
            out_path=self.plot_path,
        )
        tmp_json = f"{self.history_json_path}.tmp"
        with open(tmp_json, "w", encoding="utf-8") as f:
            json.dump(snapshot, f)
        os.replace(tmp_json, self.history_json_path)

    def _plot_loop(self) -> None:
        # Sleeps until `plot_interval_sec` elapses or `_stop_event` is triggered
        while not self._stop_event.wait(timeout=self.plot_interval_sec):
            try:
                self._snapshot_and_flush(force=False)
            except Exception as exc:
                print(f"[warn] Live plot thread failed for {self.cluster_id}: {exc}")

    def before_train(self, build_info):
        import threading

        self._stop_event.clear()
        self._worker = threading.Thread(
            target=self._plot_loop,
            name=f"live-plot-{self.cluster_id}-{self.split_label}",
            daemon=True,
        )
        self._worker.start()

    def after_iteration(self, build_info):
        self._sync_from_eval_history(build_info)
        return False

    def stop(self) -> None:
        self._stop_event.set()
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=15.0)
        self._worker = None

    def after_train(self, build_info):
        self._sync_from_eval_history(build_info)
        self.stop()
        self._snapshot_and_flush(force=True)

    def __getstate__(self):
        # Exclude non-pickleable threading primitives when `joblib.dump(model)` serializes `model.callbacks`
        state = self.__dict__.copy()
        state["_lock"] = None
        state["_stop_event"] = None
        state["_worker"] = None
        return state

    def __setstate__(self, state):
        import threading

        self.__dict__.update(state)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._worker = None


def train_fold_gbdt(
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    test_x: np.ndarray | None,
    params_dict: dict,
    sketch_perc: float = 0.2,
    save_model_path: str | None = None,
    callbacks: list | None = None,
) -> dict:
    """
    Train a single Py-Boost GBDT fold model using `val_x, val_y` as the leave-out
    early-stopping validation set, returning out-of-fold validation predictions,
    optional held-out test set predictions, best iteration, and training time.
    """
    import gc
    import time
    import joblib

    train_x = to_float32(train_x)
    train_y = to_float32(train_y)
    val_x = to_float32(val_x)
    val_y = to_float32(val_y)
    if test_x is not None:
        test_x = to_float32(test_x)

    ncols = train_y.shape[1]
    sketch_size = max(1, round(ncols * sketch_perc))
    sketch = RandomSamplingSketch(sketch_size) if ncols > 1 and sketch_size < ncols else None

    model = GradientBoosting(
        BCEWithNaNLoss(),
        BCEwithNaNMetric(),
        ntrees=int(params_dict["ntrees"]),
        lr=float(params_dict["lr"]),
        min_gain_to_split=float(params_dict["min_gain_to_split"]),
        es=int(params_dict["es"]),
        lambda_l2=float(params_dict["lambda_l2"]),
        gd_steps=int(params_dict["gd_steps"]),
        subsample=float(params_dict["subsample"]),
        colsample=float(params_dict["colsample"]),
        min_data_in_leaf=int(params_dict["min_data_in_leaf"]),
        use_hess=bool(params_dict.get("use_hess", True)),
        max_bin=int(params_dict["max_bin"]),
        max_depth=int(params_dict["max_depth"]),
        multioutput_sketch=sketch,
        callbacks=callbacks,
        verbose=200,
    )

    t0 = time.time()
    try:
        model.fit(train_x, train_y, eval_sets=[{"X": val_x, "y": val_y}])
        fit_time_sec = time.time() - t0
        best_trees = len(model.models)

        val_pred = np.asarray(model.predict(val_x), dtype=np.float32)
        test_pred = (
            np.asarray(model.predict(test_x), dtype=np.float32)
            if test_x is not None
            else None
        )

        if save_model_path is not None:
            model.to_cpu()
            joblib.dump(model, save_model_path)
    finally:
        if callbacks:
            for cb in callbacks:
                if hasattr(cb, "stop"):
                    cb.stop()
        del model
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()

    return {
        "val_pred": val_pred,
        "test_pred": test_pred,
        "best_trees": int(best_trees),
        "fit_time_sec": round(float(fit_time_sec), 3),
    }
