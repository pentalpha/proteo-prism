"""
Real-time unbuffered experiment logging, subprocess stdout/stderr teeing, and
category-weighted overall training progress tracking (`overall_progress.json` +
`figures/overall_progress.png`).
"""
from __future__ import annotations

from datetime import datetime, timedelta
import json
import os
from pathlib import Path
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

        # Build per-task plan
        self.tasks_order = list(planned_tasks.keys())
        self.task_state: dict[str, dict] = {}
        for task_key, cluster_list in planned_tasks.items():
            planned_cats = sum(int(c["n_terms"]) for c in cluster_list)
            planned_models = len(cluster_list) * self.n_splits_per_cluster
            planned_cat_units = planned_cats * self.n_splits_per_cluster
            self.task_state[task_key] = {
                "task": task_key,
                "n_clusters_planned": len(cluster_list),
                "n_clusters_completed": 0,
                "n_categories_planned": planned_cats,
                "n_categories_fully_completed": 0,
                "effective_categories_trained": 0.0,
                "cat_split_units_planned": planned_cat_units,
                "cat_split_units_done": 0,
                "n_models_planned": planned_models,
                "n_models_done": 0,
                "elapsed_fit_sec": 0.0,
                "started_monotonic": None,
                "latest_oof_overall": None,
                "status": "pending",
            }

        self.total_categories_planned = sum(
            t["n_categories_planned"] for t in self.task_state.values()
        )
        self.total_cat_units_planned = sum(
            t["cat_split_units_planned"] for t in self.task_state.values()
        )
        self.total_models_planned = sum(
            t["n_models_planned"] for t in self.task_state.values()
        )
        self.current_task: str | None = self.tasks_order[0] if self.tasks_order else None
        self.last_completed_desc: str = "Initializing..."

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
    ) -> dict:
        self.current_task = task_key
        st = self.task_state[task_key]
        if st["started_monotonic"] is None:
            st["started_monotonic"] = self.started_monotonic
        st["status"] = "in_progress"
        st["n_models_done"] += 1
        st["cat_split_units_done"] += int(n_categories)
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
        if last_event is not None:
            self.last_completed_desc = last_event

        for task_key, cluster_list in planned_tasks.items():
            if task_key not in self.task_state:
                continue
            st = self.task_state[task_key]
            models_done = 0
            cat_units_done = 0
            clusters_completed = 0
            cats_fully_completed = 0
            fit_sec_total = 0.0
            latest_oof: float | None = None
            latest_completed_ts: str = ""

            for c_info in cluster_list:
                cid = str(c_info["cluster_id"])
                n_terms = int(c_info["n_terms"])
                splits_done_for_cluster = 0
                for fold_k in self.active_splits:
                    sp_path = runs_dir / cid / f"split_{fold_k}" / "split_summary.json"
                    if sp_path.is_file():
                        try:
                            sp_data = json.loads(sp_path.read_text(encoding="utf-8"))
                            fit_sec_total += float(sp_data.get("fit_time_sec", 0.0) or 0.0)
                            models_done += 1
                            cat_units_done += n_terms
                            splits_done_for_cluster += 1
                        except Exception:
                            pass

                cs_path = val_metrics_dir / f"{cid}_cluster_summary.json"
                is_cluster_done = False
                if cs_path.is_file():
                    try:
                        cs_data = json.loads(cs_path.read_text(encoding="utf-8"))
                        t_stats = cs_data.get("task_stats", {})
                        if t_stats.get("active_splits") == self.active_splits:
                            is_cluster_done = True
                            oof_m = t_stats.get("oof_validation_combined") or {}
                            oof_ov = oof_m.get("Overall Score")
                            comp_ts = str(cs_data.get("completed_at", ""))
                            if oof_ov is not None and comp_ts >= latest_completed_ts:
                                latest_completed_ts = comp_ts
                                latest_oof = round(float(oof_ov), 6)
                    except Exception:
                        pass
                elif splits_done_for_cluster >= self.n_splits_per_cluster:
                    is_cluster_done = True

                if is_cluster_done:
                    clusters_completed += 1
                    cats_fully_completed += n_terms

            st["n_models_done"] = models_done
            st["cat_split_units_done"] = cat_units_done
            st["effective_categories_trained"] = round(
                cat_units_done / self.n_splits_per_cluster, 2
            )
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
        done_models = sum(t["n_models_done"] for t in self.task_state.values())
        eff_cats_done = round(done_cat_units / self.n_splits_per_cluster, 2)
        full_cats_done = sum(t["n_categories_fully_completed"] for t in self.task_state.values())

        overall_pct = (
            100.0 * done_cat_units / self.total_cat_units_planned
            if self.total_cat_units_planned > 0
            else 100.0
        )

        # Global empirical throughput (wall seconds per category-split unit)
        global_sec_per_unit = (
            elapsed_wall_sec / done_cat_units if done_cat_units > 0 else None
        )
        rem_cat_units_total = max(0, self.total_cat_units_planned - done_cat_units)
        if rem_cat_units_total == 0:
            overall_eta_sec: float | None = 0.0
        elif global_sec_per_unit is not None:
            overall_eta_sec = rem_cat_units_total * global_sec_per_unit
        else:
            overall_eta_sec = None

        overall_finish_iso = (
            (now_dt + timedelta(seconds=overall_eta_sec)).isoformat(timespec="seconds")
            if overall_eta_sec is not None
            else None
        )

        # Current task progress & ETA
        cur_task_payload: dict | None = None
        if self.current_task is not None and self.current_task in self.task_state:
            ct = self.task_state[self.current_task]
            ct_done_units = ct["cat_split_units_done"]
            ct_total_units = ct["cat_split_units_planned"]
            ct_rem_units = max(0, ct_total_units - ct_done_units)
            ct_pct = 100.0 * ct_done_units / ct_total_units if ct_total_units > 0 else 100.0
            ct_local_wall = (
                max(0.0, now_mono - ct["started_monotonic"])
                if ct["started_monotonic"] is not None
                else 0.0
            )
            ct_elapsed_wall = max(ct_local_wall, float(ct["elapsed_fit_sec"]))
            if ct_rem_units == 0:
                ct_eta_sec: float | None = 0.0
            elif ct_done_units > 0:
                ct_eta_sec = ct_rem_units * (ct_elapsed_wall / ct_done_units)
            elif global_sec_per_unit is not None:
                ct_eta_sec = ct_rem_units * global_sec_per_unit
            else:
                ct_eta_sec = None

            ct_finish_iso = (
                (now_dt + timedelta(seconds=ct_eta_sec)).isoformat(timespec="seconds")
                if ct_eta_sec is not None
                else None
            )
            cur_task_payload = {
                "task": self.current_task,
                "progress_pct": round(ct_pct, 2),
                "effective_categories_trained": ct["effective_categories_trained"],
                "n_categories_fully_completed": ct["n_categories_fully_completed"],
                "n_categories_planned": ct["n_categories_planned"],
                "n_models_done": ct["n_models_done"],
                "n_models_planned": ct["n_models_planned"],
                "elapsed_sec": round(ct_elapsed_wall, 1),
                "eta_remaining_sec": round(ct_eta_sec, 1) if ct_eta_sec is not None else None,
                "eta_remaining_human": _fmt_duration(ct_eta_sec),
                "estimated_completion_at": ct_finish_iso,
            }

        return {
            "experiment_name": self.experiment_name,
            "updated_at": now_dt.isoformat(timespec="seconds"),
            "active_splits": self.active_splits,
            "last_event": self.last_completed_desc,
            "overall": {
                "progress_pct": round(overall_pct, 2),
                "effective_categories_trained": eff_cats_done,
                "n_categories_fully_completed": full_cats_done,
                "n_categories_planned": self.total_categories_planned,
                "cat_split_units_done": done_cat_units,
                "cat_split_units_planned": self.total_cat_units_planned,
                "n_models_done": done_models,
                "n_models_planned": self.total_models_planned,
                "elapsed_sec": round(elapsed_wall_sec, 1),
                "elapsed_human": _fmt_duration(elapsed_wall_sec),
                "eta_remaining_sec": round(overall_eta_sec, 1) if overall_eta_sec is not None else None,
                "eta_remaining_human": _fmt_duration(overall_eta_sec),
                "estimated_completion_at": overall_finish_iso,
            },
            "current_task": cur_task_payload,
            "tasks": {
                k: {
                    kk: vv
                    for kk, vv in v.items()
                    if kk != "started_monotonic"
                }
                for k, v in self.task_state.items()
            },
        }

    def _render_plot(self, snap: dict) -> None:
        self.plot_path.parent.mkdir(parents=True, exist_ok=True)
        ov = snap["overall"]
        ct = snap["current_task"]
        tasks = snap["tasks"]

        fig = Figure(figsize=(10.5, 5.8), facecolor="white")
        FigureCanvasAgg(fig)
        gs = fig.add_gridspec(3, 1, height_ratios=[1.15, 1.15, 1.8], hspace=0.65)

        def _draw_progress_bar(ax, pct: float, title: str, subtitle: str, fill_color: str) -> None:
            ax.barh([0], [100.0], height=0.52, color="#e9ecef", edgecolor="#cbd5e1", linewidth=1.0)
            if pct > 0:
                ax.barh([0], [min(100.0, pct)], height=0.52, color=fill_color, edgecolor="none")
            ax.text(
                50.0,
                0.0,
                f"{pct:.1f}%",
                ha="center",
                va="center",
                fontsize=11,
                fontweight="bold",
                color="#111827" if pct < 55 else "white",
            )
            ax.set_xlim(0, 100)
            ax.set_ylim(-0.48, 0.48)
            ax.set_yticks([])
            ax.set_xticks([0, 25, 50, 75, 100])
            ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=8.5)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_visible(False)
            ax.set_title(f"{title}\n{subtitle}", loc="left", fontsize=9.8, fontweight="bold", pad=6)

        # Panel 1: Overall Progress
        ax_ov = fig.add_subplot(gs[0])
        ov_finish = ov["estimated_completion_at"].replace("T", " ") if ov["estimated_completion_at"] else "—"
        ov_sub = (
            f"Categories: {ov['effective_categories_trained']:g} / {ov['n_categories_planned']} "
            f"(full clusters: {ov['n_categories_fully_completed']} cats)  |  "
            f"Models: {ov['n_models_done']} / {ov['n_models_planned']}  |  "
            f"Elapsed: {ov['elapsed_human']}  |  ETA: {ov['eta_remaining_human']} (finish: {ov_finish})"
        )
        _draw_progress_bar(
            ax_ov,
            pct=float(ov["progress_pct"]),
            title=f"Overall Experiment Progress — {self.experiment_name}",
            subtitle=ov_sub,
            fill_color="#1d4e89",
        )

        # Panel 2: Current Task Progress
        ax_ct = fig.add_subplot(gs[1])
        if ct is not None:
            ct_finish = ct["estimated_completion_at"].replace("T", " ") if ct["estimated_completion_at"] else "—"
            ct_sub = (
                f"Task Categories: {ct['effective_categories_trained']:g} / {ct['n_categories_planned']}  |  "
                f"Models: {ct['n_models_done']} / {ct['n_models_planned']}  |  "
                f"Task ETA: {ct['eta_remaining_human']} (finish: {ct_finish})"
            )
            _draw_progress_bar(
                ax_ct,
                pct=float(ct["progress_pct"]),
                title=f"Current Task: {ct['task']}  (Last event: {snap['last_event']})",
                subtitle=ct_sub,
                fill_color="#2a9d8f",
            )
        else:
            _draw_progress_bar(
                ax_ct,
                pct=100.0,
                title="Current Task: Completed",
                subtitle=f"All {ov['n_models_planned']} scheduled models finished ({ov['elapsed_human']} total)",
                fill_color="#2a9d8f",
            )

        # Panel 3: Per-Task Breakdown
        ax_tk = fig.add_subplot(gs[2])
        t_names = list(tasks.keys())
        y_pos = list(range(len(t_names) - 1, -1, -1))
        ax_tk.barh(y_pos, [100.0] * len(t_names), height=0.55, color="#f1f5f9", edgecolor="#cbd5e1")
        palette = {"MF": "#1d4e89", "BP": "#2a9d8f", "CC": "#e9c46a", "DEEPLOC": "#d94841"}

        for yp, t_name in zip(y_pos, t_names):
            st = tasks[t_name]
            t_pct = (
                100.0 * st["cat_split_units_done"] / st["cat_split_units_planned"]
                if st["cat_split_units_planned"] > 0
                else 100.0
            )
            if t_pct > 0:
                ax_tk.barh(
                    [yp],
                    [min(100.0, t_pct)],
                    height=0.55,
                    color=palette.get(t_name, "#4a7c9b"),
                )
            oof_str = (
                f" | Latest OOF={100 * st['latest_oof_overall']:.2f}%"
                if st["latest_oof_overall"] is not None
                else ""
            )
            label_txt = (
                f"  {t_pct:5.1f}%  —  {st['effective_categories_trained']:g}/{st['n_categories_planned']} cats "
                f"({st['n_models_done']}/{st['n_models_planned']} models, {st['elapsed_fit_sec']:.0f}s fit{oof_str})"
            )
            ax_tk.text(
                1.5,
                yp,
                label_txt.strip(),
                va="center",
                ha="left",
                fontsize=8.6,
                fontweight="bold",
                color="#0f172a",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="none", alpha=0.88),
            )

        ax_tk.set_yticks(y_pos)
        ax_tk.set_yticklabels(t_names, fontsize=9.8, fontweight="bold")
        ax_tk.set_xlim(0, 100)
        ax_tk.set_xlabel("Category-Weighted Task Completion (%)", fontsize=9.2, fontweight="bold")
        ax_tk.set_title("Per-Task Breakdown (Active Splits: " + ", ".join(map(str, self.active_splits)) + ")", loc="left", fontsize=9.8, fontweight="bold")
        ax_tk.spines["top"].set_visible(False)
        ax_tk.spines["right"].set_visible(False)
        ax_tk.grid(True, axis="x", linestyle="--", alpha=0.3)

        fig.subplots_adjust(left=0.09, right=0.98, top=0.90, bottom=0.10)
        tmp_png = _unique_tmp_path(self.plot_path, suffix_ext=".png")
        fig.savefig(tmp_png, dpi=160)
        os.replace(tmp_png, self.plot_path)

    @staticmethod
    def _ascii_bar(pct: float, width: int = 32) -> str:
        clamped = max(0.0, min(100.0, float(pct)))
        filled = int(round((clamped / 100.0) * width))
        return "[" + ("#" * filled) + ("-" * (width - filled)) + f"] {clamped:5.1f}%"

    def _format_text_report(self, snap: dict) -> str:
        ov = snap["overall"]
        ct = snap["current_task"]
        ov_fin = ov["estimated_completion_at"].replace("T", " ") if ov["estimated_completion_at"] else "estimating..."
        lines = [
            f"Experiment       : {snap['experiment_name']}",
            f"Updated At       : {snap['updated_at'].replace('T', ' ')}",
            f"Active Splits    : {snap['active_splits']}",
            f"Last Event       : {snap['last_event']}",
            "",
            "=== OVERALL PROGRESS ===",
            f"Progress         : {self._ascii_bar(ov['progress_pct'])}",
            f"Categories       : {ov['effective_categories_trained']:g} / {ov['n_categories_planned']} "
            f"(full clusters done: {ov['n_categories_fully_completed']} categories)",
            f"Models Trained   : {ov['n_models_done']} / {ov['n_models_planned']}",
            f"Elapsed Time     : {ov['elapsed_human']}",
            f"Total ETA        : {ov['eta_remaining_human']} (est. finish: {ov_fin})",
            "",
            "=== CURRENT TASK ===",
        ]
        if ct is not None:
            ct_fin = ct["estimated_completion_at"].replace("T", " ") if ct["estimated_completion_at"] else "estimating..."
            lines.extend(
                [
                    f"Task             : {ct['task']}",
                    f"Task Progress    : {self._ascii_bar(ct['progress_pct'])}",
                    f"Task Categories  : {ct['effective_categories_trained']:g} / {ct['n_categories_planned']}",
                    f"Task Models      : {ct['n_models_done']} / {ct['n_models_planned']}",
                    f"Task ETA         : {ct['eta_remaining_human']} (est. finish: {ct_fin})",
                ]
            )
        else:
            lines.append("Status           : ALL SCHEDULED TASKS COMPLETED")

        lines.extend(["", "=== PER-TASK BREAKDOWN ==="])
        for t_name, st in snap["tasks"].items():
            t_pct = (
                100.0 * st["cat_split_units_done"] / st["cat_split_units_planned"]
                if st["cat_split_units_planned"] > 0
                else 100.0
            )
            oof_note = (
                f" | Latest OOF={100 * st['latest_oof_overall']:.2f}%"
                if st["latest_oof_overall"] is not None
                else ""
            )
            lines.append(
                f"  {t_name:<8} {self._ascii_bar(t_pct, width=20)}  "
                f"{st['effective_categories_trained']:g}/{st['n_categories_planned']} cats | "
                f"{st['n_models_done']}/{st['n_models_planned']} models | "
                f"{st['elapsed_fit_sec']:.0f}s fit{oof_note}"
            )
        return "\n".join(lines) + "\n"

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
        except OSError as exc:
            sys.stderr.write(f"[progress-tracker warning] Non-fatal dashboard write error: {exc}\n")
        return snap
