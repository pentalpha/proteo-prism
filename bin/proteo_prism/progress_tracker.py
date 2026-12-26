"""
Real-time unbuffered experiment logging, subprocess stdout/stderr teeing, and
category-weighted overall training progress tracking (`overall_progress.json` +
`figures/overall_progress.png`).
"""
from __future__ import annotations

from datetime import datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import threading
import time
from typing import TextIO

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def _unique_tmp_path(path: Path, suffix_ext: str = "") -> Path:
    """Create a host/PID/thread-unique sibling temp file path for atomic `os.replace` on NFS/Lustre."""
    host = socket.gethostname().split(".")[0]
    tag = f"{host}.{os.getpid()}.{threading.get_ident()}"
    if suffix_ext:
        return path.with_name(f".{path.stem}.{tag}.tmp{suffix_ext}")
    return path.with_name(f".{path.name}.{tag}.tmp")


def _fmt_duration(seconds: float | None) -> str:
    if seconds is None or seconds < 0:
        return "estimating..."
    sec = int(round(seconds))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h {m:02d}m {s:02d}s"
    if m > 0:
        return f"{m}m {s:02d}s"
    return f"{s}s"


def _fmt_eta_short(seconds: float | None) -> str:
    if seconds is None or seconds < 0:
        return "unknown"
    sec = int(round(seconds))
    if sec >= 86400:
        d, rem = divmod(sec, 86400)
        h = rem // 3600
        return f"{d}d {h}h"
    if sec >= 3600:
        h, rem = divmod(sec, 3600)
        m = rem // 60
        return f"{h}h {m:02d}m"
    if sec >= 60:
        m, s = divmod(sec, 60)
        return f"{m}m {s:02d}s"
    return f"{sec}s"


def _slurm_job_name_for_task(experiment_name: str, task: str) -> str:
    digest = hashlib.sha1(experiment_name.encode("utf-8")).hexdigest()[:6]
    m = re.match(r"20(\d{2})-(\d{2})-(\d{2})_(\d{2})-(\d{2})", experiment_name)
    stamp = f"{m.group(1)}{m.group(2)}{m.group(3)}_{m.group(4)}{m.group(5)}" if m else "exp"
    return f"pprism_{stamp}_{digest}_{task.upper()}"


class _TeeStream:
    """Line-flushed tee writing simultaneously to terminal stream and experiment log file."""

    def __init__(self, primary: TextIO, log_file: TextIO, lock: threading.Lock):
        self._primary = primary
        self._log_file = log_file
        self._lock = lock

    def write(self, data: str) -> int:
        if not data:
            return 0
        with self._lock:
            self._primary.write(data)
            self._primary.flush()
            self._log_file.write(data)
            self._log_file.flush()
        return len(data)

    def flush(self) -> None:
        with self._lock:
            self._primary.flush()
            self._log_file.flush()

    def isatty(self) -> bool:
        return False


class RealTimeExperimentLogger:
    """Context manager that mirrors all stdout and stderr in real time to `<exp_dir>/training.log`."""

    def __init__(self, log_path: Path):
        self.log_path = log_path
        self._lock = threading.Lock()
        self._file: TextIO | None = None
        self._orig_stdout: TextIO | None = None
        self._orig_stderr: TextIO | None = None

    def __enter__(self) -> "RealTimeExperimentLogger":
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self.log_path, "a", encoding="utf-8", buffering=1)
        self._orig_stdout = sys.stdout
        self._orig_stderr = sys.stderr
        if hasattr(self._orig_stdout, "reconfigure"):
            self._orig_stdout.reconfigure(line_buffering=True, write_through=True)
        if hasattr(self._orig_stderr, "reconfigure"):
            self._orig_stderr.reconfigure(line_buffering=True, write_through=True)
        sys.stdout = _TeeStream(self._orig_stdout, self._file, self._lock)  # type: ignore[assignment]
        sys.stderr = _TeeStream(self._orig_stderr, self._file, self._lock)  # type: ignore[assignment]
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._orig_stdout is not None:
            sys.stdout = self._orig_stdout
        if self._orig_stderr is not None:
            sys.stderr = self._orig_stderr
        if self._file is not None:
            self._file.flush()
            self._file.close()
            self._file = None


def run_split_worker_unbuffered(
    cmd: list[str],
    stdout_log_path: Path,
    stderr_log_path: Path,
    cwd: Path | None = None,
) -> int:
    """
    Execute an isolated Py-Boost split worker with `PYTHONUNBUFFERED=1`, streaming
    stdout and stderr line-by-line in real time BOTH to dedicated GBDT log files
    (`stdout_log_path`, `stderr_log_path`) AND to the active experiment stdout/stderr.
    """
    stdout_log_path.parent.mkdir(parents=True, exist_ok=True)
    stderr_log_path.parent.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    with (
        open(stdout_log_path, "w", encoding="utf-8", buffering=1) as f_out,
        open(stderr_log_path, "w", encoding="utf-8", buffering=1) as f_err,
    ):
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd) if cwd is not None else None,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

        def _pump(pipe: TextIO | None, dedicated_file: TextIO, target_stream: TextIO, prefix: str = "") -> None:
            if pipe is None:
                return
            for line in iter(pipe.readline, ""):
                dedicated_file.write(line)
                dedicated_file.flush()
                target_stream.write(f"{prefix}{line}" if prefix else line)
                target_stream.flush()
            pipe.close()

        t_out = threading.Thread(
            target=_pump,
            args=(proc.stdout, f_out, sys.stdout, ""),
            daemon=True,
        )
        t_err = threading.Thread(
            target=_pump,
            args=(proc.stderr, f_err, sys.stderr, "[gbdt-stderr] "),
            daemon=True,
        )
        t_out.start()
        t_err.start()
        ret = proc.wait()
        t_out.join()
        t_err.join()

    if ret != 0:
        raise RuntimeError(
            f"Split worker failed with exit code {ret}. "
            f"Inspect logs: {stdout_log_path} and {stderr_log_path}"
        )
    return ret


SKETCH_FACTOR_DEFAULT = 0.2


def compute_model_duration_weight(
    n_valid_proteins: float | int,
    n_categories: int,
    sketch_factor: float = SKETCH_FACTOR_DEFAULT,
) -> float:
    """
    Compute the expected duration weight of a single Py-Boost GBDT split model:
        weight = n_valid_proteins * (n_categories * 0.2)
    accounting for both sample size (non-all-NaN proteins) and multi-output sketching (0.2).
    """
    return max(1e-6, float(n_valid_proteins) * (float(n_categories) * float(sketch_factor)))


class OverallProgressTracker:
    """
    Tracks category-weighted training progress across all scheduled tasks, clusters,
    and splits, updating `<exp_dir>/overall_progress.json` and
    `<exp_dir>/figures/overall_progress.png` immediately after every trained model.

    Because each cluster `c` has `M_c` target categories and is trained on `S` splits
    (e.g. `S = 2` for first & last split, or `S = 5` for all splits), each split model
    of cluster `c` contributes `M_c / S` effective categories toward the total planned
    categories (`sum_c M_c`), i.e., `M_c` category-split units out of `sum_c (M_c * S)`.
    """

    def __init__(
        self,
        experiment_name: str,
        planned_tasks: dict[str, list[dict]],
        active_splits: list[int],
        json_path: Path,
        plot_path: Path,
    ):
        self.experiment_name = experiment_name
        self.active_splits = list(active_splits)
        self.n_splits_per_cluster = max(1, len(self.active_splits))
        self.json_path = json_path
        self.plot_path = plot_path
        self.started_monotonic = time.monotonic()
        self.started_dt = datetime.now()

        # Detect whether this is a multi-round (Phase 2) plan or single-stage (Phase 1) plan
        has_explicit_rounds = any(
            "round" in c for cluster_list in planned_tasks.values() for c in cluster_list
        )
        max_round_seen = max(
            [1, *(int(c.get("round", 1)) for cluster_list in planned_tasks.values() for c in cluster_list)]
        )
        self.is_multi_round = bool(has_explicit_rounds or max_round_seen > 1)
        self.rounds_order: list[int] = (
            [1, 2, 3] if (self.is_multi_round and max_round_seen <= 3) else (
                list(range(1, max_round_seen + 1)) if self.is_multi_round else [1]
            )
        )

        # Build per-task plan supporting both Phase 1 (1 item = 1 cluster) and Phase 2
        # (1 item = 1 trial or Round 3 cluster, optionally with item-specific `active_splits`,
        # `runs_rel_dir`, `summary_rel_path`, and `valid_proteins_by_split` / `mean_valid_proteins`).
        self.tasks_order = list(planned_tasks.keys())
        self.task_state: dict[str, dict] = {}
        for task_key, cluster_list in planned_tasks.items():
            planned_cats = 0
            planned_models = 0
            planned_cat_units = 0
            planned_weight = 0.0
            rounds_init: dict[str, dict] = {
                str(r): {
                    "round": r,
                    "n_items_planned": 0,
                    "n_items_completed": 0,
                    "n_models_planned": 0,
                    "n_models_done": 0,
                    "cat_split_units_planned": 0,
                    "cat_split_units_done": 0,
                    "duration_weight_planned": 0.0,
                    "duration_weight_done": 0.0,
                    "elapsed_fit_sec": 0.0,
                    "progress_pct": 0.0,
                }
                for r in self.rounds_order
            }
            for c in cluster_list:
                r_key = str(int(c.get("round", 1)))
                if r_key not in rounds_init:
                    rounds_init[r_key] = {
                        "round": int(r_key),
                        "n_items_planned": 0,
                        "n_items_completed": 0,
                        "n_models_planned": 0,
                        "n_models_done": 0,
                        "cat_split_units_planned": 0,
                        "cat_split_units_done": 0,
                        "duration_weight_planned": 0.0,
                        "duration_weight_done": 0.0,
                        "elapsed_fit_sec": 0.0,
                        "progress_pct": 0.0,
                    }
                rb = rounds_init[r_key]
                n_terms_c = int(c["n_terms"])
                item_splits = [int(s) for s in c.get("active_splits", self.active_splits)]
                s_cnt = max(1, len(item_splits))
                count_in_cats = bool(c.get("count_in_categories", True))
                if count_in_cats:
                    planned_cats += n_terms_c
                planned_models += s_cnt
                planned_cat_units += n_terms_c * s_cnt
                rb["n_items_planned"] += 1
                rb["n_models_planned"] += s_cnt
                rb["cat_split_units_planned"] += n_terms_c * s_cnt
                vp_by_split = c.get("valid_proteins_by_split") or {}
                mean_vp = float(c.get("mean_valid_proteins", 1.0) or 1.0)
                item_w = 0.0
                for fk in item_splits:
                    vp_k = float(vp_by_split.get(str(fk), vp_by_split.get(fk, mean_vp)))
                    w_k = compute_model_duration_weight(vp_k, n_terms_c)
                    planned_weight += w_k
                    item_w += w_k
                rb["duration_weight_planned"] = round(float(rb["duration_weight_planned"]) + item_w, 3)

            self.task_state[task_key] = {
                "task": task_key,
                "n_clusters_planned": len(cluster_list),
                "n_clusters_completed": 0,
                "n_categories_planned": planned_cats,
                "n_categories_fully_completed": 0,
                "effective_categories_trained": 0.0,
                "cat_split_units_planned": planned_cat_units,
                "cat_split_units_done": 0,
                "duration_weight_planned": round(planned_weight, 3),
                "duration_weight_done": 0.0,
                "n_models_planned": planned_models,
                "n_models_done": 0,
                "elapsed_fit_sec": 0.0,
                "started_monotonic": None,
                "latest_oof_overall": None,
                "status": "pending",
                "rounds": rounds_init,
            }

        self.total_categories_planned = sum(
            t["n_categories_planned"] for t in self.task_state.values()
        )
        self.total_cat_units_planned = sum(
            t["cat_split_units_planned"] for t in self.task_state.values()
        )
        self.total_weight_planned = sum(
            float(t["duration_weight_planned"]) for t in self.task_state.values()
        )
        self.total_models_planned = sum(
            t["n_models_planned"] for t in self.task_state.values()
        )
        self.current_task: str | None = self.tasks_order[0] if self.tasks_order else None
        self.active_training_tasks_override: set[str] | None = None
        self.last_completed_desc: str = "Initializing..."

    def _detect_active_training_tasks(self) -> set[str]:
        """
        Return the set of task keys currently being trained (running on GPU).
        Uses Slurm `squeue` (`state == "R"`) when available, combined with `self.current_task`
        if a worker process itself is calling the tracker.
        """
        if self.active_training_tasks_override is not None:
            return {str(t).upper() for t in self.active_training_tasks_override}

        active: set[str] = set()
        if self.current_task is not None and self.current_task in self.task_state:
            st_cur = self.task_state[self.current_task]
            if st_cur["status"] != "completed" and st_cur["n_models_done"] < st_cur["n_models_planned"]:
                active.add(self.current_task)

        user = os.environ.get("USER") or ""
        if user:
            try:
                res = subprocess.run(
                    ["squeue", "-u", user, "-h", "-o", "%80j|%t"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    check=True,
                    timeout=3,
                )
                expected_by_jname = {
                    _slurm_job_name_for_task(self.experiment_name, t): t
                    for t in self.tasks_order
                }
                digest = hashlib.sha1(self.experiment_name.encode("utf-8")).hexdigest()[:6]
                for raw_line in res.stdout.splitlines():
                    parts = [p.strip() for p in raw_line.split("|")]
                    if len(parts) < 2 or parts[1] != "R":
                        continue
                    jname = parts[0]
                    if jname in expected_by_jname:
                        active.add(expected_by_jname[jname])
                    elif digest in jname:
                        for t in self.tasks_order:
                            if jname.endswith(f"_{t.upper()}"):
                                active.add(t)
            except Exception:
                pass

        return active

    def start_task(self, task_key: str) -> None:
        self.current_task = task_key
        st = self.task_state[task_key]
        if st["started_monotonic"] is None:
            st["started_monotonic"] = time.monotonic()
        st["status"] = "in_progress"
        self.save()

    def record_model_trained(
        self,
        task_key: str,
        cluster_id: str,
        fold_k: int,
        n_categories: int,
        fit_time_sec: float,
        cluster_completed: bool = False,
        oof_overall_score: float | None = None,
        n_valid_proteins: float | int = 1.0,
    ) -> dict:
        self.current_task = task_key
        st = self.task_state[task_key]
        if st["started_monotonic"] is None:
            st["started_monotonic"] = self.started_monotonic
        st["status"] = "in_progress"
        st["n_models_done"] += 1
        st["cat_split_units_done"] += int(n_categories)
        st["duration_weight_done"] = round(
            float(st["duration_weight_done"]) + compute_model_duration_weight(n_valid_proteins, n_categories),
            3,
        )
        st["effective_categories_trained"] = round(
            st["cat_split_units_done"] / self.n_splits_per_cluster, 2
        )
        st["elapsed_fit_sec"] = round(st["elapsed_fit_sec"] + float(fit_time_sec), 2)

        if cluster_completed:
            st["n_clusters_completed"] += 1
            st["n_categories_fully_completed"] += int(n_categories)
        if oof_overall_score is not None:
            st["latest_oof_overall"] = round(float(oof_overall_score), 6)
        if st["n_models_done"] >= st["n_models_planned"]:
            st["status"] = "completed"

        self.last_completed_desc = f"{task_key} / {cluster_id} / split_{fold_k}"
        return self.save()

    def sync_from_disk(
        self,
        runs_dir: Path,
        val_metrics_dir: Path,
        planned_tasks: dict[str, list[dict]],
        current_task: str | None = ...,  # type: ignore[assignment]
        last_event: str | None = None,
        save_after: bool = True,
        active_training_tasks: set[str] | None = None,
    ) -> dict:
        """
        Reconstruct per-task and overall progress counters directly from on-disk
        `runs/<cluster_id>/split_<k>/split_summary.json` and
        `validation_metrics/<cluster_id>_cluster_summary.json` files.

        This guarantees 100% consistency when resuming across multiple Slurm jobs
        (after wall-clock timeouts) and when multiple single-ontology Slurm workers
        run concurrently in the same `<exp_dir>`.
        """
        if current_task is not ...:
            self.current_task = current_task
        if active_training_tasks is not None:
            self.active_training_tasks_override = set(active_training_tasks)
        if last_event is not None:
            self.last_completed_desc = last_event

        for task_key, cluster_list in planned_tasks.items():
            if task_key not in self.task_state:
                continue
            st = self.task_state[task_key]
            models_done = 0
            cat_units_done = 0
            weight_done = 0.0
            eff_cats_accum = 0.0
            clusters_completed = 0
            cats_fully_completed = 0
            fit_sec_total = 0.0
            latest_oof: float | None = None
            latest_completed_ts: str = ""

            rounds_acc: dict[str, dict] = {
                r_key: {
                    **r_orig,
                    "n_items_completed": 0,
                    "n_models_done": 0,
                    "cat_split_units_done": 0,
                    "duration_weight_done": 0.0,
                    "elapsed_fit_sec": 0.0,
                    "progress_pct": 0.0,
                }
                for r_key, r_orig in (st.get("rounds") or {}).items()
            }

            for c_info in cluster_list:
                r_key = str(int(c_info.get("round", 1)))
                rb = rounds_acc.get(r_key)
                cid = str(c_info["cluster_id"])
                n_terms = int(c_info["n_terms"])
                item_splits = [int(s) for s in c_info.get("active_splits", self.active_splits)]
                s_cnt = max(1, len(item_splits))
                count_in_cats = bool(c_info.get("count_in_categories", True))
                runs_rel = c_info.get("runs_rel_dir")
                base_run_dir = (runs_dir / runs_rel) if runs_rel else (runs_dir / cid)
                vp_by_split = c_info.get("valid_proteins_by_split") or {}
                mean_vp = float(c_info.get("mean_valid_proteins", 1.0) or 1.0)

                splits_done_for_cluster = 0
                for fold_k in item_splits:
                    sp_path = base_run_dir / f"split_{fold_k}" / "split_summary.json"
                    expected_vp = float(vp_by_split.get(str(fold_k), vp_by_split.get(fold_k, mean_vp)))
                    if sp_path.is_file():
                        try:
                            sp_data = json.loads(sp_path.read_text(encoding="utf-8"))
                            f_sec = float(sp_data.get("fit_time_sec", 0.0) or 0.0)
                            w_split = compute_model_duration_weight(expected_vp, n_terms)
                            fit_sec_total += f_sec
                            models_done += 1
                            cat_units_done += n_terms
                            if count_in_cats:
                                eff_cats_accum += n_terms / s_cnt
                            weight_done += w_split
                            splits_done_for_cluster += 1
                            if rb is not None:
                                rb["n_models_done"] += 1
                                rb["cat_split_units_done"] += n_terms
                                rb["duration_weight_done"] += w_split
                                rb["elapsed_fit_sec"] += f_sec
                        except Exception:
                            pass

                summary_rel = c_info.get("summary_rel_path")
                cs_path = (
                    (val_metrics_dir.parent / summary_rel)
                    if summary_rel
                    else (val_metrics_dir / f"{cid}_cluster_summary.json")
                )
                is_cluster_done = False
                if cs_path.is_file():
                    try:
                        cs_data = json.loads(cs_path.read_text(encoding="utf-8"))
                        t_stats = cs_data.get("task_stats", cs_data)
                        rec_splits = t_stats.get("active_splits")
                        if rec_splits is None or list(rec_splits) == item_splits:
                            is_cluster_done = True
                            oof_m = (
                                t_stats.get("oof_validation_combined")
                                or t_stats.get("oof_validation")
                                or {}
                            )
                            oof_ov = oof_m.get("Overall Score")
                            comp_ts = str(cs_data.get("completed_at", ""))
                            if oof_ov is not None and comp_ts >= latest_completed_ts:
                                latest_completed_ts = comp_ts
                                latest_oof = round(float(oof_ov), 6)
                    except Exception:
                        pass
                elif splits_done_for_cluster >= s_cnt:
                    is_cluster_done = True

                if is_cluster_done:
                    clusters_completed += 1
                    if count_in_cats:
                        cats_fully_completed += n_terms
                    if rb is not None:
                        rb["n_items_completed"] += 1

            for rb in rounds_acc.values():
                rb["duration_weight_done"] = round(float(rb["duration_weight_done"]), 3)
                rb["elapsed_fit_sec"] = round(float(rb["elapsed_fit_sec"]), 2)
                rw_tot = float(rb.get("duration_weight_planned", 0.0) or 0.0)
                if rw_tot > 0:
                    rb["progress_pct"] = round(100.0 * float(rb["duration_weight_done"]) / rw_tot, 2)
                elif int(rb.get("n_models_planned", 0)) > 0:
                    rb["progress_pct"] = round(
                        100.0 * int(rb["n_models_done"]) / int(rb["n_models_planned"]), 2
                    )
                else:
                    rb["progress_pct"] = 0.0
            st["rounds"] = rounds_acc

            st["n_models_done"] = models_done
            st["cat_split_units_done"] = cat_units_done
            st["duration_weight_done"] = round(weight_done, 3)
            st["effective_categories_trained"] = round(eff_cats_accum, 2)
            st["n_clusters_completed"] = clusters_completed
            st["n_categories_fully_completed"] = cats_fully_completed
            st["elapsed_fit_sec"] = round(fit_sec_total, 2)
            if latest_oof is not None:
                st["latest_oof_overall"] = latest_oof

            if st["n_clusters_planned"] > 0 and clusters_completed >= st["n_clusters_planned"]:
                st["status"] = "completed"
            elif models_done > 0 or task_key == self.current_task:
                st["status"] = "in_progress"
                if st["started_monotonic"] is None:
                    st["started_monotonic"] = self.started_monotonic
            else:
                st["status"] = "pending"

        if all(
            st["n_clusters_planned"] == 0 or st["n_clusters_completed"] >= st["n_clusters_planned"]
            for st in self.task_state.values()
        ):
            self.current_task = None

        if save_after:
            return self.save()
        return self._build_snapshot()

    def mark_all_finished(self) -> None:
        self.current_task = None
        for st in self.task_state.values():
            if st["n_models_done"] >= st["n_models_planned"]:
                st["status"] = "completed"
        self.last_completed_desc = "All scheduled models completed"
        self.save()

    def _build_snapshot(self) -> dict:
        now_mono = time.monotonic()
        now_dt = datetime.now()
        local_wall_sec = max(0.0, now_mono - self.started_monotonic)
        total_fit_sec = sum(float(t["elapsed_fit_sec"]) for t in self.task_state.values())
        elapsed_wall_sec = max(local_wall_sec, total_fit_sec)

        done_cat_units = sum(t["cat_split_units_done"] for t in self.task_state.values())
        done_weight = sum(float(t["duration_weight_done"]) for t in self.task_state.values())
        done_models = sum(t["n_models_done"] for t in self.task_state.values())
        eff_cats_done = round(
            sum(float(t["effective_categories_trained"]) for t in self.task_state.values()), 2
        )
        full_cats_done = sum(t["n_categories_fully_completed"] for t in self.task_state.values())

        overall_pct = (
            100.0 * done_weight / self.total_weight_planned
            if self.total_weight_planned > 0
            else 100.0
        )

        # Global empirical throughput using `weight = n_valid_proteins * (n_categories * 0.2)`
        global_sec_per_weight = (
            elapsed_wall_sec / done_weight if done_weight > 0 else None
        )

        # Compute per-task ETA ONLY for tasks actively being trained right now
        active_tasks = self._detect_active_training_tasks()
        tasks_payload: dict[str, dict] = {}
        active_task_etas: list[float] = []
        paused_incomplete_tasks: list[str] = []

        for t_name, st in self.task_state.items():
            t_entry = {kk: vv for kk, vv in st.items() if kk != "started_monotonic"}
            t_done_w = float(st["duration_weight_done"])
            t_total_w = float(st["duration_weight_planned"])
            t_rem_w = max(0.0, t_total_w - t_done_w)
            is_complete = (
                st["status"] == "completed"
                or st["n_models_planned"] == 0
                or st["n_models_done"] >= st["n_models_planned"]
                or t_rem_w <= 1e-6
            )
            is_training_now = (not is_complete) and (t_name in active_tasks)

            if is_complete:
                t_eta_sec: float | None = 0.0
                t_eta_human = "Done"
                t_finish_iso: str | None = None
            elif is_training_now:
                t_fit_sec = float(st["elapsed_fit_sec"])
                t_local_wall = (
                    max(0.0, now_mono - st["started_monotonic"])
                    if st["started_monotonic"] is not None
                    else 0.0
                )
                t_elapsed = max(t_fit_sec, t_local_wall)
                if t_done_w > 0 and t_elapsed > 0:
                    t_eta_sec = t_rem_w * (t_elapsed / t_done_w)
                elif global_sec_per_weight is not None:
                    t_eta_sec = t_rem_w * global_sec_per_weight
                else:
                    t_eta_sec = None
                if t_eta_sec is not None:
                    active_task_etas.append(t_eta_sec)
                    t_eta_human = _fmt_eta_short(t_eta_sec)
                    t_finish_iso = (now_dt + timedelta(seconds=t_eta_sec)).isoformat(timespec="seconds")
                else:
                    t_eta_human = "estimating..."
                    t_finish_iso = None
            else:
                paused_incomplete_tasks.append(t_name)
                t_eta_sec = None
                t_eta_human = "unknown"
                t_finish_iso = None

            t_entry["is_actively_training"] = is_training_now
            t_entry["eta_remaining_sec"] = round(t_eta_sec, 1) if t_eta_sec is not None else None
            t_entry["eta_remaining_human"] = t_eta_human
            t_entry["estimated_completion_at"] = t_finish_iso
            tasks_payload[t_name] = t_entry

        rem_weight_total = max(0.0, self.total_weight_planned - done_weight)
        if rem_weight_total <= 1e-6 or done_models >= self.total_models_planned:
            overall_eta_sec: float | None = 0.0
            overall_eta_human = "Done"
        elif paused_incomplete_tasks:
            overall_eta_sec = None
            overall_eta_human = "unknown"
        elif active_task_etas:
            overall_eta_sec = max(active_task_etas)
            overall_eta_human = _fmt_eta_short(overall_eta_sec)
        else:
            overall_eta_sec = None
            overall_eta_human = "unknown"

        overall_finish_iso = (
            (now_dt + timedelta(seconds=overall_eta_sec)).isoformat(timespec="seconds")
            if overall_eta_sec is not None and overall_eta_sec > 0
            else None
        )

        # Current task progress & ETA (kept in JSON for backwards-compatible worker log lines)
        cur_task_payload: dict | None = None
        if self.current_task is not None and self.current_task in tasks_payload:
            ct = self.task_state[self.current_task]
            ct_snap = tasks_payload[self.current_task]
            ct_done_w = float(ct["duration_weight_done"])
            ct_total_w = float(ct["duration_weight_planned"])
            ct_pct = 100.0 * ct_done_w / ct_total_w if ct_total_w > 0 else 100.0
            cur_task_payload = {
                "task": self.current_task,
                "progress_pct": round(ct_pct, 2),
                "effective_categories_trained": ct["effective_categories_trained"],
                "n_categories_fully_completed": ct["n_categories_fully_completed"],
                "n_categories_planned": ct["n_categories_planned"],
                "n_models_done": ct["n_models_done"],
                "n_models_planned": ct["n_models_planned"],
                "elapsed_sec": round(float(ct["elapsed_fit_sec"]), 1),
                "eta_remaining_sec": ct_snap["eta_remaining_sec"],
                "eta_remaining_human": ct_snap["eta_remaining_human"],
                "estimated_completion_at": ct_snap["estimated_completion_at"],
            }

        return {
            "experiment_name": self.experiment_name,
            "updated_at": now_dt.isoformat(timespec="seconds"),
            "active_splits": self.active_splits,
            "active_training_tasks": sorted(active_tasks),
            "last_event": self.last_completed_desc,
            "overall": {
                "progress_pct": round(overall_pct, 2),
                "effective_categories_trained": eff_cats_done,
                "n_categories_fully_completed": full_cats_done,
                "n_categories_planned": self.total_categories_planned,
                "cat_split_units_done": done_cat_units,
                "cat_split_units_planned": self.total_cat_units_planned,
                "duration_weight_done": round(done_weight, 3),
                "duration_weight_planned": round(self.total_weight_planned, 3),
                "n_models_done": done_models,
                "n_models_planned": self.total_models_planned,
                "elapsed_sec": round(elapsed_wall_sec, 1),
                "elapsed_human": _fmt_duration(elapsed_wall_sec),
                "eta_remaining_sec": round(overall_eta_sec, 1) if overall_eta_sec is not None else None,
                "eta_remaining_human": overall_eta_human,
                "estimated_completion_at": overall_finish_iso,
            },
            "current_task": cur_task_payload,
            "tasks": tasks_payload,
        }

    def _render_plot(self, snap: dict) -> None:
        self.plot_path.parent.mkdir(parents=True, exist_ok=True)
        ov = snap["overall"]
        tasks = snap["tasks"]
        t_names = list(tasks.keys())
        n_tasks = max(1, len(t_names))

        palette = {
            "MF": "#1f77b4",
            "BP": "#2a9d8f",
            "CC": "#e76f51",
            "DEEPLOC": "#7c3aed",
        }
        t_display = {
            "MF": "MF",
            "BP": "BP",
            "CC": "CC",
            "DEEPLOC": "DeepLoc",
        }

        fig_w = 14.2 if self.is_multi_round else 11.4
        fig_h = max(4.6, 2.3 + 0.70 * n_tasks)
        fig = Figure(figsize=(fig_w, fig_h), dpi=165, facecolor="#fbfaf8")
        FigureCanvasAgg(fig)
        gs = fig.add_gridspec(
            2,
            1,
            left=0.078,
            right=0.980,
            top=0.84,
            bottom=0.12,
            height_ratios=[0.85, max(1.4, 0.48 * n_tasks)],
            hspace=0.58,
        )

        # Panel 1: Overall Experiment Progress (parallel across all tasks)
        ax_ov = fig.add_subplot(gs[0])
        ax_ov.set_facecolor("#fbfaf8")
        pct_ov = float(ov["progress_pct"])
        ax_ov.barh([0], [100.0], height=0.56, color="#e2e8f0", edgecolor="#cbd5e1", linewidth=1.0)
        if pct_ov > 0:
            ax_ov.barh([0], [min(100.0, pct_ov)], height=0.56, color="#1d4e89", edgecolor="none")
        ax_ov.text(
            50.0,
            0.0,
            f"{pct_ov:.1f}%",
            ha="center",
            va="center",
            fontsize=11.2,
            fontweight="bold",
            color="#0f172a" if pct_ov < 54 else "white",
        )
        ax_ov.set_xlim(0, 100)
        ax_ov.set_ylim(-0.48, 0.48)
        ax_ov.set_yticks([])
        ax_ov.set_xticks([0, 25, 50, 75, 100])
        ax_ov.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=8.6, color="#334155")
        ax_ov.spines["top"].set_visible(False)
        ax_ov.spines["right"].set_visible(False)
        ax_ov.spines["left"].set_visible(False)
        ax_ov.spines["bottom"].set_color("#64748b")

        active_list = snap.get("active_training_tasks") or []
        active_str = ", ".join(active_list) if active_list else "none"
        ov_eta_str = ov.get("eta_remaining_human") or "unknown"
        ov_sub = (
            f"Models: {ov['n_models_done']} / {ov['n_models_planned']}  ·  "
            f"Categories: {ov['effective_categories_trained']:g} / {ov['n_categories_planned']} "
            f"(full clusters: {ov['n_categories_fully_completed']})  ·  "
            f"Active: {active_str}  ·  "
            f"Overall ETA: {ov_eta_str}  ·  "
            f"Updated: {snap['updated_at'].replace('T', ' ')}"
        )
        ax_ov.set_title(
            f"Overall Parallel Progress — {self.experiment_name}\n{ov_sub}",
            loc="left",
            fontsize=9.8,
            fontweight="bold",
            color="#0f172a",
            pad=8,
        )

        # Panel 2: Per-Task Breakdown (3 side-by-side 0-100% bars for Rounds 1..3 + Task ETA column)
        y_pos = list(range(n_tasks - 1, -1, -1))
        if self.is_multi_round:
            n_r_cols = len(self.rounds_order)
            gs_rounds = gs[1].subgridspec(1, n_r_cols + 1, width_ratios=[1.0] * n_r_cols + [0.40], wspace=0.10)
            round_titles = {
                1: "Round 1 — Exploration (0–100%)",
                2: "Round 2 — Refined Space (0–100%)",
                3: "Round 3 — Full 5-Split (0–100%)",
            }

            for col_idx, r_num in enumerate(self.rounds_order):
                ax_r = fig.add_subplot(gs_rounds[0, col_idx])
                ax_r.set_facecolor("#ffffff")
                ax_r.barh(y_pos, [100.0] * n_tasks, height=0.58, color="#f1f5f9", edgecolor="#cbd5e1", linewidth=0.9)

                for yp, t_name in zip(y_pos, t_names):
                    st = tasks[t_name]
                    rb = (st.get("rounds") or {}).get(str(r_num)) or {}
                    n_it_tot = int(rb.get("n_items_planned", 0))
                    n_it_done = int(rb.get("n_items_completed", 0))
                    n_m_tot = int(rb.get("n_models_planned", 0))
                    n_m_done = int(rb.get("n_models_done", 0))
                    r_pct = float(rb.get("progress_pct", 0.0))

                    if n_m_tot == 0 and n_it_tot == 0:
                        lbl = "Not scheduled"
                    else:
                        if r_pct > 0:
                            ax_r.barh(
                                [yp],
                                [min(100.0, r_pct)],
                                height=0.58,
                                color=palette.get(t_name, "#4a7c9b"),
                                alpha=0.92,
                                edgecolor="none",
                            )
                        unit_lbl = "clust" if r_num == 3 else "trials"
                        lbl = f"{r_pct:5.1f}%  ({n_it_done}/{n_it_tot} {unit_lbl} · {n_m_done}/{n_m_tot} splits)"

                    ax_r.text(
                        2.0,
                        yp,
                        lbl,
                        va="center",
                        ha="left",
                        fontsize=8.0,
                        fontweight="bold",
                        color="#0f172a",
                        bbox=dict(
                            boxstyle="round,pad=0.20",
                            facecolor="white",
                            edgecolor="none",
                            alpha=0.88,
                        ),
                    )

                if col_idx == 0:
                    ax_r.set_yticks(y_pos)
                    ax_r.set_yticklabels(
                        [t_display.get(t, t) for t in t_names],
                        fontsize=10.4,
                        fontweight="bold",
                        color="#0f172a",
                    )
                else:
                    ax_r.set_yticks(y_pos)
                    ax_r.set_yticklabels([])
                    ax_r.tick_params(axis="y", left=False)

                ax_r.set_xlim(0, 100)
                ax_r.set_xticks([0, 25, 50, 75, 100])
                ax_r.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=8.2, color="#475569")
                ax_r.set_title(
                    round_titles.get(r_num, f"Round {r_num} (0–100%)"),
                    loc="left",
                    fontsize=9.8,
                    fontweight="bold",
                    color="#0f172a",
                    pad=7,
                )
                ax_r.spines["top"].set_visible(False)
                ax_r.spines["right"].set_visible(False)
                ax_r.spines["left"].set_color("#94a3b8")
                ax_r.spines["bottom"].set_color("#94a3b8")
                ax_r.grid(True, axis="x", linestyle="--", alpha=0.28)

            ax_eta = fig.add_subplot(gs_rounds[0, n_r_cols])
            ax_eta.set_facecolor("#fbfaf8")
            for sp_name in ("top", "right", "bottom", "left"):
                ax_eta.spines[sp_name].set_visible(False)
            ax_eta.set_xlim(0, 1)
            ax_eta.set_ylim(-0.5, n_tasks - 0.5)
            ax_eta.set_xticks([])
            ax_eta.set_yticks([])
            ax_eta.set_title("Task ETA", loc="left", fontsize=9.8, fontweight="bold", color="#0f172a", pad=7)

            for yp, t_name in zip(y_pos, t_names):
                st = tasks[t_name]
                eta_h = str(st.get("eta_remaining_human") or "unknown")
                est_at = st.get("estimated_completion_at")
                if eta_h == "Done":
                    ax_eta.text(
                        0.04,
                        yp,
                        "Done",
                        va="center",
                        ha="left",
                        fontsize=9.4,
                        fontweight="bold",
                        color="#15803d",
                    )
                elif st.get("is_actively_training"):
                    fin_short = ""
                    if est_at:
                        try:
                            fin_dt = datetime.fromisoformat(str(est_at))
                            fin_short = f"\n(~{fin_dt.strftime('%b %d %H:%M')})"
                        except Exception:
                            fin_short = ""
                    ax_eta.text(
                        0.04,
                        yp,
                        f"~{eta_h}{fin_short}",
                        va="center",
                        ha="left",
                        fontsize=8.6,
                        fontweight="bold",
                        color=palette.get(t_name, "#0f172a"),
                        linespacing=1.18,
                    )
                else:
                    ax_eta.text(
                        0.04,
                        yp,
                        "unknown",
                        va="center",
                        ha="left",
                        fontsize=9.0,
                        style="italic",
                        color="#94a3b8",
                    )
        else:
            gs_single = gs[1].subgridspec(1, 2, width_ratios=[1.0, 0.22], wspace=0.06)
            ax_tk = fig.add_subplot(gs_single[0, 0])
            ax_tk.set_facecolor("#ffffff")
            ax_tk.barh(y_pos, [100.0] * n_tasks, height=0.56, color="#f1f5f9", edgecolor="#cbd5e1")
            for yp, t_name in zip(y_pos, t_names):
                st = tasks[t_name]
                w_tot = float(st.get("duration_weight_planned", 0.0) or 0.0)
                w_done = float(st.get("duration_weight_done", 0.0) or 0.0)
                t_pct = (
                    100.0 * w_done / w_tot
                    if w_tot > 0
                    else (
                        100.0 * st["cat_split_units_done"] / st["cat_split_units_planned"]
                        if st["cat_split_units_planned"] > 0
                        else 100.0
                    )
                )
                if t_pct > 0:
                    ax_tk.barh(
                        [yp],
                        [min(100.0, t_pct)],
                        height=0.56,
                        color=palette.get(t_name, "#4a7c9b"),
                    )
                oof_str = (
                    f" | Latest OOF={100 * st['latest_oof_overall']:.2f}%"
                    if st["latest_oof_overall"] is not None
                    else ""
                )
                label_txt = (
                    f"{t_pct:5.1f}%  —  {st['effective_categories_trained']:g}/{st['n_categories_planned']} cats "
                    f"({st['n_models_done']}/{st['n_models_planned']} models, {st['elapsed_fit_sec']:.0f}s fit{oof_str})"
                )
                ax_tk.text(
                    1.5,
                    yp,
                    label_txt,
                    va="center",
                    ha="left",
                    fontsize=8.6,
                    fontweight="bold",
                    color="#0f172a",
                    bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="none", alpha=0.88),
                )

            ax_tk.set_yticks(y_pos)
            ax_tk.set_yticklabels([t_display.get(t, t) for t in t_names], fontsize=10.2, fontweight="bold")
            ax_tk.set_xlim(0, 100)
            ax_tk.set_xlabel("Duration-Weighted Task Completion (%)", fontsize=9.2, fontweight="bold")
            ax_tk.set_title(
                "Per-Task Parallel Breakdown (Active Splits: " + ", ".join(map(str, self.active_splits)) + ")",
                loc="left",
                fontsize=9.8,
                fontweight="bold",
            )
            ax_tk.spines["top"].set_visible(False)
            ax_tk.spines["right"].set_visible(False)
            ax_tk.grid(True, axis="x", linestyle="--", alpha=0.3)

            ax_eta = fig.add_subplot(gs_single[0, 1])
            ax_eta.set_facecolor("#fbfaf8")
            for sp_name in ("top", "right", "bottom", "left"):
                ax_eta.spines[sp_name].set_visible(False)
            ax_eta.set_xlim(0, 1)
            ax_eta.set_ylim(-0.5, n_tasks - 0.5)
            ax_eta.set_xticks([])
            ax_eta.set_yticks([])
            ax_eta.set_title("Task ETA", loc="left", fontsize=9.8, fontweight="bold", color="#0f172a", pad=7)
            for yp, t_name in zip(y_pos, t_names):
                st = tasks[t_name]
                eta_h = str(st.get("eta_remaining_human") or "unknown")
                color = "#15803d" if eta_h == "Done" else (palette.get(t_name, "#0f172a") if st.get("is_actively_training") else "#94a3b8")
                ax_eta.text(
                    0.04,
                    yp,
                    eta_h if eta_h in ("Done", "unknown") else f"~{eta_h}",
                    va="center",
                    ha="left",
                    fontsize=9.0,
                    fontweight="bold" if eta_h != "unknown" else "normal",
                    style="italic" if eta_h == "unknown" else "normal",
                    color=color,
                )

        tmp_png = _unique_tmp_path(self.plot_path, suffix_ext=".png")
        fig.savefig(tmp_png, dpi=165)
        os.replace(tmp_png, self.plot_path)

    @staticmethod
    def _ascii_bar(pct: float, width: int = 32) -> str:
        clamped = max(0.0, min(100.0, float(pct)))
        filled = int(round((clamped / 100.0) * width))
        return "[" + ("#" * filled) + ("-" * (width - filled)) + f"] {clamped:5.1f}%"

    def _format_text_report(self, snap: dict) -> str:
        ov = snap["overall"]
        lines = [
            f"Experiment       : {snap['experiment_name']}",
            f"Updated At       : {snap['updated_at'].replace('T', ' ')}",
            f"Active Splits    : {snap['active_splits']}",
            f"Last Event       : {snap['last_event']}",
            "",
            "=== OVERALL PARALLEL PROGRESS ===",
            f"Progress         : {self._ascii_bar(ov['progress_pct'])}",
            f"Categories       : {ov['effective_categories_trained']:g} / {ov['n_categories_planned']} "
            f"(full clusters done: {ov['n_categories_fully_completed']} categories)",
            f"Models Trained   : {ov['n_models_done']} / {ov['n_models_planned']}",
            f"Cumul. GPU Fit   : {ov['elapsed_human']}",
            "",
            "=== PER-TASK BREAKDOWN ===",
        ]
        for t_name, st in snap["tasks"].items():
            w_tot = float(st.get("duration_weight_planned", 0.0) or 0.0)
            w_done = float(st.get("duration_weight_done", 0.0) or 0.0)
            t_pct = (
                100.0 * w_done / w_tot
                if w_tot > 0
                else (
                    100.0 * st["cat_split_units_done"] / st["cat_split_units_planned"]
                    if st["cat_split_units_planned"] > 0
                    else 100.0
                )
            )
            oof_note = (
                f" | Latest OOF={100 * st['latest_oof_overall']:.2f}%"
                if st["latest_oof_overall"] is not None
                else ""
            )
            eta_note = f" | ETA: {st.get('eta_remaining_human', 'unknown')}"
            lines.append(
                f"  {t_name:<8} {self._ascii_bar(t_pct, width=20)}  "
                f"{st['effective_categories_trained']:g}/{st['n_categories_planned']} cats | "
                f"{st['n_models_done']}/{st['n_models_planned']} models | "
                f"{st['elapsed_fit_sec']:.0f}s fit{eta_note}{oof_note}"
            )
            if self.is_multi_round and st.get("rounds"):
                r_parts = []
                for r_num in self.rounds_order:
                    rb = st["rounds"].get(str(r_num)) or {}
                    r_parts.append(
                        f"R{r_num}: {float(rb.get('progress_pct', 0.0)):5.1f}% "
                        f"({rb.get('n_items_completed', 0)}/{rb.get('n_items_planned', 0)})"
                    )
                lines.append("           " + " | ".join(r_parts))
        return "\n".join(lines) + "\n"

    def _refresh_companion_phase2_plots(self) -> None:
        """
        When tracking a Phase 2 optimization experiment (`<exp_dir>/optimization/trials/`),
        keep `phase2_optimization_progression.png` and `phase2_hyperparameter_spaces.png`
        auto-updated together with `overall_progress.png`.
        """
        exp_dir = self.json_path.parent
        if not (exp_dir / "optimization" / "trials").is_dir():
            return
        try:
            import importlib
            import proteo_prism.phase2_optimization as _p2_opt_mod

            try:
                cur_mtime = Path(_p2_opt_mod.__file__).stat().st_mtime_ns
                if getattr(_p2_opt_mod, "_LOADED_MTIME_NS", None) != cur_mtime:
                    _p2_opt_mod = importlib.reload(_p2_opt_mod)
                    setattr(_p2_opt_mod, "_LOADED_MTIME_NS", cur_mtime)
            except Exception:
                pass

            figs_dir = self.plot_path.parent
            _p2_opt_mod.plot_phase2_optimization_timeline(
                exp_dir=exp_dir,
                planned_tasks=self.tasks_order,
                out_path=figs_dir / "phase2_optimization_progression.png",
            )
            _p2_opt_mod.plot_final_qualities(
                exp_dir=exp_dir,
                planned_tasks=self.tasks_order,
                out_path=figs_dir / "final_qualities.png",
            )
            _p2_opt_mod.plot_phase2_hyperparameter_spaces(
                exp_dir=exp_dir,
                planned_tasks=self.tasks_order,
                out_path=figs_dir / "phase2_hyperparameter_spaces.png",
            )
        except Exception as exc:
            sys.stderr.write(
                f"[progress-tracker warning] Non-fatal Phase 2 companion plot error: {exc}\n"
            )

    def save(self) -> dict:
        snap = self._build_snapshot()
        try:
            self.json_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_json = _unique_tmp_path(self.json_path, suffix_ext=".json")
            tmp_json.write_text(json.dumps(snap, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            os.replace(tmp_json, self.json_path)

            txt_path = self.json_path.with_suffix(".txt")
            tmp_txt = _unique_tmp_path(txt_path, suffix_ext=".txt")
            tmp_txt.write_text(self._format_text_report(snap), encoding="utf-8")
            os.replace(tmp_txt, txt_path)

            self._render_plot(snap)
            self._refresh_companion_phase2_plots()
        except OSError as exc:
            sys.stderr.write(f"[progress-tracker warning] Non-fatal dashboard write error: {exc}\n")
        return snap
