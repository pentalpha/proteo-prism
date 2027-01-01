"""
NPAD Slurm Orchestrator for Proteo-PRISM Phase 1 Training.

Runs on the NPAD login node (recommended inside `tmux` or `screen`), modeled after
`plm_benchmarking`'s `launch_npad.py` and adapted to Proteo-PRISM's multi-ontology
parallel GPU workflow:

1. Prepares (or auto-resumes) ONE shared experiment directory via
   `train_phase1_classifiers.py --prepare-only` on the login node so all data,
   `emb.physic_features.parquet`, splits, GO clusterings, semi-ready Parquets,
   and `experiment_config.json` exist before any GPU compute job starts.
2. Submits one independent Slurm job per unfinished ontology (`MF`, `BP`, `CC`,
   `DEEPLOC`) on 16GB GPU nodes (`gpu-8-v100` by default), so up to 4 GPUs train
   concurrently while safely sharing the same `<exp_dir>`.
3. Polls `squeue` and inspects real on-disk cluster/split completion every
   `--check-interval-sec` seconds:
   - **Fast failure (`nvidia-smi` / CuPy broken V100 node):** applies exponential
     cooldown (`--retry-cooldown-sec` up to `--max-cooldown-sec`) and optionally
     passes `--exclude=<recent_bad_nodes>` (capped at `--max-excluded-nodes`) before
     re-queueing that ontology so Slurm allocates a healthy node.
   - **Wall-clock timeout (e.g. 10h limit):** immediately re-submits that ontology
     pointing to the exact same `--experiment-dir` so training resumes from the
     exact unfinished split/cluster.
4. Once 100% of planned ontologies finish, invokes `--finalize-only` on the login
   node to guarantee unified `stats.json`, figures, and automated Markdown report.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

BIN_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BIN_DIR.parent
if str(BIN_DIR) not in sys.path:
    sys.path.insert(0, str(BIN_DIR))

from train_phase1_classifiers import (
    _build_experiment_signature,
    _resolve_active_splits,
    find_matching_incomplete_experiment,
    is_cluster_completed_on_disk,
    run_phase1_experiment,
)
from train_phase2_classifiers import (
    build_phase2_experiment_signature,
    find_matching_incomplete_phase2_experiment,
    run_phase2_experiment,
)
from proteo_prism.phase1_data import load_best_extra_features, resolve_ref_config_path

DEFAULT_WORKER_TEMPLATE = (
    PROJECT_ROOT / "experiment_scripts" / "npad" / "phase1_ontology_worker.slurm"
)
DEFAULT_PHASE2_WORKER_TEMPLATE = (
    PROJECT_ROOT / "experiment_scripts" / "npad" / "phase2_ontology_worker.slurm"
)


@dataclass
class TaskProgress:
    task: str
    clusters_done: int
    clusters_total: int
    splits_done: int
    splits_total: int

    @property
    def is_complete(self) -> bool:
        return self.clusters_total > 0 and self.clusters_done >= self.clusters_total

    @property
    def pct(self) -> float:
        if self.splits_total <= 0:
            return 100.0
        return 100.0 * self.splits_done / self.splits_total


@dataclass
class TaskSupervisorState:
    task: str
    job_name: str
    last_job_id: str | None = None
    last_submit_ts: float | None = None
    last_seen_in_queue_ts: float | None = None
    last_splits_done_at_submit: int = 0
    fast_fail_streak: int = 0
    total_submissions: int = 0
    next_eligible_submit_ts: float = 0.0
    normal_eligible_submit_ts: float = 0.0
    last_fail_ts: float | None = None
    halted_reason: str | None = None


@dataclass
class OrchestratorConfig:
    phase: int = 1
    worker_template: Path = DEFAULT_WORKER_TEMPLATE
    partition: str = "gpu-8-v100"
    gpus_per_node: int = 1
    cpus_per_task: int = 10
    mem: str = "42G"
    time_limit: str = "06:00:00"
    check_interval_sec: int = 60
    fast_fail_threshold_sec: int = 120
    retry_cooldown_sec: int = 120
    max_cooldown_sec: int = 600
    busy_running_threshold: int = 2
    busy_retry_cooldown_sec: int = 7200
    max_fast_fails_per_task: int = 15
    exclude_bad_nodes: bool = False
    max_excluded_nodes: int = 3
    extra_exclude_nodes: list[str] = field(default_factory=list)
    user: str = field(default_factory=lambda: os.environ.get("USER", "pdaasobrinho"))
    data_dir: Path = PROJECT_ROOT / "data"
    prepared_targets_root: Path = PROJECT_ROOT / "outputs" / "prepared_targets"
    save_models: bool = True
    export_onnx: bool = False
    remove_joblib_after_onnx: bool = False
    offload_cpu_steps: bool = False
    cpu_runner_cpus: int = 8
    cpu_runner_mem: str = "64G"
    cpu_runner_time: str = "04:00:00"
    dry_run: bool = False


def make_slurm_job_name(experiment_name: str, task: str) -> str:
    """Build a short (<36 char), deterministic Slurm job name unique to `(experiment, task)`."""
    digest = hashlib.sha1(experiment_name.encode("utf-8")).hexdigest()[:6]
    # Extract compact date-time prefix if present (YYYY-MM-DD_HH-MM-SS -> YYMMDD_HHMM)
    m = re.match(r"20(\d{2})-(\d{2})-(\d{2})_(\d{2})-(\d{2})", experiment_name)
    stamp = f"{m.group(1)}{m.group(2)}{m.group(3)}_{m.group(4)}{m.group(5)}" if m else "exp"
    return f"pprism_{stamp}_{digest}_{task.upper()}"


def parse_squeue_output(stdout: str) -> dict[str, dict[str, str]]:
    """
    Parse `squeue -u <user> -h -o "%80j|%i|%t|%M|%R"` output into:
    `{job_name: {"job_id": ..., "state": ..., "elapsed": ..., "reason_or_node": ...}}`.
    """
    active: dict[str, dict[str, str]] = {}
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 3:
            continue
        j_name = parts[0]
        active[j_name] = {
            "job_id": parts[1],
            "state": parts[2],
            "elapsed": parts[3] if len(parts) > 3 else "",
            "reason_or_node": parts[4] if len(parts) > 4 else "",
        }
    return active


def get_squeue_jobs(user: str) -> dict[str, dict[str, str]] | None:
    """Query Slurm `squeue` for active/pending jobs of `user`. Returns `None` on transient error."""
    try:
        res = subprocess.run(
            ["squeue", "-u", user, "-h", "-o", "%80j|%i|%t|%M|%R"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
            timeout=30,
        )
        return parse_squeue_output(res.stdout)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError) as exc:
        print(f"[squeue warning] Failed to query squeue: {exc}", flush=True)
        return None


def get_usable_partition_nodes(partition: str) -> list[str]:
    """Return unique node names in `partition` currently in `idle`, `mix`, or `alloc` states."""
    try:
        res = subprocess.run(
            ["sinfo", "-p", partition, "-N", "-h", "-o", "%N|%t"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
            timeout=15,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError):
        return []
    nodes: list[str] = []
    for raw in res.stdout.splitlines():
        parts = [p.strip() for p in raw.strip().split("|")]
        if len(parts) < 2 or not parts[0]:
            continue
        node_name, st_low = parts[0], parts[1].lower()
        if any(tok in st_low for tok in ("idle", "mix", "alloc")) and node_name not in nodes:
            nodes.append(node_name)
    return nodes


def read_bad_nodes_records(exp_dir: Path) -> list[dict]:
    """Read structured fast-fail GPU node records written by `phase1_ontology_worker.slurm`."""
    jsonl_path = exp_dir / "bad_nodes.jsonl"
    records: list[dict] = []
    if not jsonl_path.is_file():
        return records
    for line in jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            if isinstance(rec, dict) and rec.get("node"):
                records.append(rec)
        except json.JSONDecodeError:
            continue
    return records


def select_excluded_nodes(
    exp_dir: Path,
    max_excluded_nodes: int = 3,
    extra_exclude_nodes: list[str] | None = None,
) -> list[str]:
    """
    Return a bounded list of unique broken nodes to pass to `sbatch --exclude=...`,
    keeping the most recently failed nodes up to `max_excluded_nodes` (so transient
    glitches never starve an entire Slurm partition).
    """
    ordered_recent: list[str] = []
    for rec in reversed(read_bad_nodes_records(exp_dir)):
        node = str(rec.get("node", "")).strip()
        if node and node not in ordered_recent:
            ordered_recent.append(node)
        if len(ordered_recent) >= max(0, int(max_excluded_nodes)):
            break

    combined: list[str] = []
    for node in [*(extra_exclude_nodes or []), *ordered_recent]:
        n = str(node).strip()
        if n and n not in combined:
            combined.append(n)
    return combined


def inspect_experiment_progress(
    exp_dir: Path,
    exp_cfg: dict,
    save_models: bool = True,
) -> dict[str, TaskProgress]:
    """Inspect real on-disk cluster/trial and split completion for every planned task (Phase 1 & Phase 2)."""
    val_metrics_dir = exp_dir / "validation_metrics"
    preds_dir = exp_dir / "predictions"
    models_dir = exp_dir / "models"
    runs_dir = exp_dir / "runs"

    default_active_splits = [int(s) for s in exp_cfg["active_splits"]]
    planned_by_task: dict[str, list[dict]] = exp_cfg["planned_clusters_by_task"]

    progress: dict[str, TaskProgress] = {}
    for task_key in exp_cfg["planned_tasks"]:
        clusters = planned_by_task.get(task_key, [])
        c_total = len(clusters)
        s_total = 0
        c_done = 0
        s_done = 0
        for c_info in clusters:
            cid = str(c_info["cluster_id"])
            item_splits = [int(s) for s in c_info.get("active_splits", default_active_splits)]
            s_total += len(item_splits)
            runs_rel = c_info.get("runs_rel_dir")
            base_run_dir = (runs_dir / str(runs_rel)) if runs_rel else (runs_dir / cid)
            rnd = int(c_info.get("round", 0) or 0)

            if rnd in (1, 2) and c_info.get("summary_rel_path"):
                is_item_done = (exp_dir / str(c_info["summary_rel_path"])).is_file()
            else:
                is_item_done = is_cluster_completed_on_disk(
                    cluster_id=cid,
                    active_splits=item_splits,
                    val_metrics_dir=val_metrics_dir,
                    preds_dir=preds_dir,
                    models_dir=models_dir,
                    save_models=save_models,
                )

            if is_item_done:
                c_done += 1
                s_done += len(item_splits)
            else:
                for fold_k in item_splits:
                    if (base_run_dir / f"split_{fold_k}" / "split_summary.json").is_file():
                        s_done += 1
        progress[task_key] = TaskProgress(
            task=task_key,
            clusters_done=c_done,
            clusters_total=c_total,
            splits_done=s_done,
            splits_total=s_total,
        )
    return progress


def build_sbatch_command(
    exp_dir: Path,
    task: str,
    job_name: str,
    cfg: OrchestratorConfig,
    exclude_nodes: list[str] | None = None,
) -> list[str]:
    """Build the exact `sbatch` command for one single-ontology Phase 1 GPU worker."""
    cmd = [
        "sbatch",
        f"--job-name={job_name}",
        f"--partition={cfg.partition}",
        f"--gpus-per-node={cfg.gpus_per_node}",
        f"--cpus-per-task={cfg.cpus_per_task}",
        f"--mem={cfg.mem}",
        f"--time={cfg.time_limit}",
        "--output=logs/%x_%j.out",
    ]
    if exclude_nodes:
        cmd.append(f"--exclude={','.join(exclude_nodes)}")

    cmd.extend(
        [
            str(cfg.worker_template),
            str(exp_dir),
            task.upper(),
            "--data-dir",
            str(cfg.data_dir),
            "--prepared-targets-root",
            str(cfg.prepared_targets_root),
        ]
    )
    if not cfg.save_models:
        cmd.append("--no-save-models")
    return cmd


def submit_slurm_job(
    cmd: list[str],
    dry_run: bool = False,
) -> tuple[bool, str | None, str]:
    """Execute `sbatch` and parse the submitted Slurm Job ID (`Submitted batch job <ID>`)."""
    if dry_run:
        return True, "DRYRUN", f"[dry-run] {' '.join(cmd)}"
    try:
        res = subprocess.run(
            cmd,
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
            timeout=30,
        )
        out = res.stdout.strip()
        m = re.search(r"Submitted batch job\s+(\d+)", out)
        job_id = m.group(1) if m else None
        return True, job_id, out
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError) as exc:
        err_msg = getattr(exc, "stderr", "") or str(exc)
        return False, None, err_msg.strip()


def _format_cooldown_human(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    if s >= 3600:
        h, rem = divmod(s, 3600)
        m = rem // 60
        return f"{h}h{m:02d}m"
    if s >= 60:
        m, rem = divmod(s, 60)
        return f"{m}m{rem:02d}s"
    return f"{s}s"


def evaluate_task_action(
    state: TaskSupervisorState,
    prog: TaskProgress,
    active_job: dict[str, str] | None,
    bad_node_job_ids: set[str],
    now_ts: float,
    cfg: OrchestratorConfig,
    n_running_tasks: int = 0,
) -> tuple[str, str]:
    """
    Decide the next supervisor action for one ontology task:
    Returns `(action, status_label)` where `action` is one of:
    `"done"`, `"active"`, `"cooldown"`, `"halted"`, `"submit"`.

    When `n_running_tasks >= cfg.busy_running_threshold` (default 2), retries for
    fast-failing tasks are throttled to `cfg.busy_retry_cooldown_sec` (default 2h)
    to avoid repeatedly hitting broken GPU slots while healthy slots are already in use;
    as soon as `n_running_tasks` drops below the threshold, normal cooldown applies again.
    """
    if prog.is_complete:
        state.fast_fail_streak = 0
        state.last_fail_ts = None
        state.normal_eligible_submit_ts = 0.0
        state.next_eligible_submit_ts = 0.0
        state.halted_reason = None
        return "done", "Concluído"

    if active_job is not None:
        state.last_seen_in_queue_ts = now_ts
        if active_job.get("job_id"):
            state.last_job_id = active_job["job_id"]
        st = active_job.get("state", "?")
        node_or_reason = active_job.get("reason_or_node", "")
        elapsed = active_job.get("elapsed", "")
        if st == "R":
            return "active", f"Em Execução ({node_or_reason}, {elapsed})"
        if st == "PD":
            return "active", f"Na Fila ({node_or_reason})"
        if st == "CG":
            return "active", f"Finalizando ({node_or_reason})"
        return "active", f"Status {st} ({node_or_reason})"

    if state.halted_reason is not None:
        return "halted", f"Pausado ({state.halted_reason})"

    cluster_busy = (
        cfg.busy_running_threshold > 0 and n_running_tasks >= cfg.busy_running_threshold
    )

    # Task is NOT in squeue and NOT complete.
    # If we previously submitted a job, classify whether it exited via fast-fail or timeout.
    if state.last_submit_ts is not None and state.next_eligible_submit_ts <= 0.0:
        made_progress = prog.splits_done > state.last_splits_done_at_submit
        elapsed_since_submit = now_ts - state.last_submit_ts
        flagged_bad_node = (
            state.last_job_id is not None and state.last_job_id in bad_node_job_ids
        )
        is_fast_fail = flagged_bad_node or (
            not made_progress and elapsed_since_submit < cfg.fast_fail_threshold_sec
        )

        if is_fast_fail:
            state.fast_fail_streak += 1
            state.last_fail_ts = now_ts
            if not (cluster_busy and flagged_bad_node) and (
                state.fast_fail_streak >= cfg.max_fast_fails_per_task
            ):
                state.halted_reason = (
                    f"{state.fast_fail_streak} falhas rápidas seguidas — verifique logs/{state.job_name}_{state.last_job_id or '*'}.out"
                )
                return "halted", f"Pausado ({state.halted_reason})"

            normal_cooldown = min(
                float(cfg.max_cooldown_sec),
                float(cfg.retry_cooldown_sec) * (1.5 ** (state.fast_fail_streak - 1)),
            )
            state.normal_eligible_submit_ts = now_ts + normal_cooldown
            cause = "nvidia-smi/GPU" if flagged_bad_node else "falha rápida"
            if cluster_busy:
                busy_cooldown = max(normal_cooldown, float(cfg.busy_retry_cooldown_sec))
                state.next_eligible_submit_ts = now_ts + busy_cooldown
                return (
                    "cooldown",
                    f"Cooldown {_format_cooldown_human(busy_cooldown)} após {cause} "
                    f"({n_running_tasks} tarefas rodando, tentativa #{state.fast_fail_streak})",
                )
            state.next_eligible_submit_ts = now_ts + normal_cooldown
            rem = int(round(normal_cooldown))
            return "cooldown", f"Cooldown {rem}s após {cause} (tentativa #{state.fast_fail_streak})"

        # Normal wall-clock timeout or progress-bearing exit -> reset fast-fail streak & re-queue
        state.fast_fail_streak = 0
        state.last_fail_ts = None
        state.normal_eligible_submit_ts = 0.0
        state.last_submit_ts = None
        return "submit", "Re-submetendo (retomada pós-timeout)"

    if state.fast_fail_streak > 0:
        if cluster_busy:
            base_fail_ts = (
                state.last_fail_ts
                if state.last_fail_ts is not None
                else (state.last_submit_ts if state.last_submit_ts is not None else now_ts)
            )
            busy_eligible = base_fail_ts + float(cfg.busy_retry_cooldown_sec)
            effective_eligible = max(
                state.next_eligible_submit_ts,
                state.normal_eligible_submit_ts,
                busy_eligible,
            )
            state.next_eligible_submit_ts = effective_eligible
            if effective_eligible > now_ts:
                rem_str = _format_cooldown_human(effective_eligible - now_ts)
                return (
                    "cooldown",
                    f"Cooldown ({rem_str} restantes, {n_running_tasks} tarefas rodando, streak={state.fast_fail_streak})",
                )
        else:
            effective_eligible = (
                state.normal_eligible_submit_ts
                if state.normal_eligible_submit_ts > 0.0
                else state.next_eligible_submit_ts
            )
            if effective_eligible > now_ts:
                rem = int(round(effective_eligible - now_ts))
                return "cooldown", f"Cooldown ({rem}s restantes, streak={state.fast_fail_streak})"
    elif state.next_eligible_submit_ts > now_ts:
        rem = int(round(state.next_eligible_submit_ts - now_ts))
        return "cooldown", f"Cooldown ({rem}s restantes, streak={state.fast_fail_streak})"

    # Ready for initial submission or cooldown expired
    return "submit", "Pronto p/ Submissão"


def run_orchestrator_loop(
    exp_dir: Path,
    cfg: OrchestratorConfig,
    max_cycles: int | None = None,
) -> bool:
    """
    Supervise parallel per-ontology Slurm jobs for `exp_dir` until all planned tasks
    reach 100%, then invoke `--finalize-only`.
    """
    exp_cfg_path = exp_dir / "experiment_config.json"
    if not exp_cfg_path.is_file():
        raise FileNotFoundError(
            f"Missing {exp_cfg_path}. Run `train_phase1_classifiers.py --prepare-only` first."
        )
    exp_cfg = json.loads(exp_cfg_path.read_text(encoding="utf-8"))
    exp_name = str(exp_cfg["experiment_name"])
    planned_tasks: list[str] = [str(t).upper() for t in exp_cfg["planned_tasks"]]

    (PROJECT_ROOT / "logs").mkdir(parents=True, exist_ok=True)

    states: dict[str, TaskSupervisorState] = {
        t: TaskSupervisorState(task=t, job_name=make_slurm_job_name(exp_name, t))
        for t in planned_tasks
    }

    cycle = 0
    while True:
        cycle += 1
        now_ts = time.time()
        progress_map = inspect_experiment_progress(exp_dir, exp_cfg, save_models=cfg.save_models)

        if cfg.dry_run:
            active_jobs: dict[str, dict[str, str]] | None = {}
        else:
            active_jobs = get_squeue_jobs(cfg.user)
            if active_jobs is None:
                print("❌ Erro temporário ao consultar squeue. Tentando novamente em 15s...", flush=True)
                time.sleep(15)
                continue

        bad_records = read_bad_nodes_records(exp_dir)
        bad_job_ids = {str(r.get("job_id")) for r in bad_records if r.get("job_id")}
        bad_node_by_job_id = {
            str(r.get("job_id")): str(r.get("node")).strip()
            for r in bad_records
            if r.get("job_id") and r.get("node")
        }
        last_bad_node_by_task: dict[str, str] = {}
        for r in bad_records:
            r_task = str(r.get("task", "")).strip().upper()
            r_node = str(r.get("node", "")).strip()
            if r_task and r_node:
                last_bad_node_by_task[r_task] = r_node
        usable_part_nodes = [] if cfg.dry_run else get_usable_partition_nodes(cfg.partition)
        excluded_nodes = (
            select_excluded_nodes(
                exp_dir,
                max_excluded_nodes=cfg.max_excluded_nodes,
                extra_exclude_nodes=cfg.extra_exclude_nodes,
            )
            if cfg.exclude_bad_nodes
            else list(cfg.extra_exclude_nodes)
        )

        n_running_tasks = sum(
            1
            for t in planned_tasks
            if (active_jobs.get(states[t].job_name) or {}).get("state") == "R"
        )

        print("\n" + "=" * 82)
        print(f"📊 STATUS DO TREINAMENTO NPAD — {exp_name} ({time.strftime('%Y-%m-%d %H:%M:%S')})")
        print(f"   Pasta: {exp_dir} | Partição: {cfg.partition} | Time: {cfg.time_limit}")
        if cfg.busy_running_threshold > 0 and n_running_tasks >= cfg.busy_running_threshold:
            print(
                f"   Retry throttle ativo: {n_running_tasks} tarefas em execução "
                f"(>= {cfg.busy_running_threshold} -> cooldown de {_format_cooldown_human(cfg.busy_retry_cooldown_sec)} entre retentativas)"
            )
        if excluded_nodes:
            print(f"   Nós com falha excluídos (--exclude): {','.join(excluded_nodes)}")
        print("=" * 82)

        all_done = True
        any_halted_only = True
        tasks_to_submit: list[str] = []

        for t in planned_tasks:
            st = states[t]
            prog = progress_map[t]
            active_j = active_jobs.get(st.job_name)
            action, label = evaluate_task_action(
                state=st,
                prog=prog,
                active_job=active_j,
                bad_node_job_ids=bad_job_ids,
                now_ts=now_ts,
                cfg=cfg,
                n_running_tasks=n_running_tasks,
            )

            if action != "done":
                all_done = False
            if action not in ("done", "halted"):
                any_halted_only = False

            icon = {
                "done": "[✓]",
                "active": "[▶]",
                "cooldown": "[⏱]",
                "halted": "[✗]",
                "submit": "[⏳]",
            }[action]
            prog_str = (
                f"clusters {prog.clusters_done:02d}/{prog.clusters_total:02d} | "
                f"splits {prog.splits_done:02d}/{prog.splits_total:02d} ({prog.pct:5.1f}%)"
            )
            print(f"{icon} {t:<8} | {prog_str} | {label}")

            if action == "submit":
                tasks_to_submit.append(t)

        print("=" * 82, flush=True)

        if all_done:
            print("\n🎉 Todas as ontologias/tarefas planejadas foram concluídas no disco!")
            exp_phase = int(exp_cfg.get("phase", cfg.phase))
            train_script = (
                "bin/train_phase2_classifiers.py"
                if exp_phase == 2
                else "bin/train_phase1_classifiers.py"
            )
            if cfg.dry_run:
                print(
                    f"[dry-run] Executaria finalização: python -u {train_script} "
                    f"--experiment-dir {exp_dir} --finalize-only"
                    + (" --export-onnx" if cfg.export_onnx else "")
                )
                return True

            if cfg.offload_cpu_steps:
                print(
                    "📦 Offloading finalização unificada (`--finalize-only`) para nó de CPU via `npad_cpu_runner.py`...",
                    flush=True,
                )
                fin_cmd = [
                    sys.executable,
                    "-u",
                    str(BIN_DIR / "npad_cpu_runner.py"),
                    "--cpus",
                    str(cfg.cpu_runner_cpus),
                    "--mem",
                    cfg.cpu_runner_mem,
                    "--time",
                    cfg.cpu_runner_time,
                    "--job-name",
                    f"pprism_fin_{exp_name[:18]}",
                    "--wait",
                    "--",
                    sys.executable,
                    "-u",
                    str(PROJECT_ROOT / train_script),
                    "--experiment-dir",
                    str(exp_dir),
                    "--data-dir",
                    str(cfg.data_dir),
                    "--prepared-targets-root",
                    str(cfg.prepared_targets_root),
                    "--finalize-only",
                    "--skip-download",
                ]
                if not cfg.save_models:
                    fin_cmd.append("--no-save-models")
                if cfg.export_onnx:
                    fin_cmd.append("--export-onnx")
                if cfg.remove_joblib_after_onnx:
                    fin_cmd.append("--remove-joblib-after-onnx")
                subprocess.run(fin_cmd, cwd=str(PROJECT_ROOT), check=True)
            else:
                print("📦 Executando finalização unificada (`--finalize-only`) no nó local...", flush=True)
                runner_fn = run_phase2_experiment if exp_phase == 2 else run_phase1_experiment
                runner_fn(
                    data_dir=cfg.data_dir,
                    prepared_targets_root=cfg.prepared_targets_root,
                    experiment_dir=exp_dir,
                    finalize_only=True,
                    skip_download=True,
                    save_models=cfg.save_models,
                    export_onnx=cfg.export_onnx,
                    remove_joblib_after_onnx=cfg.remove_joblib_after_onnx,
                    export_compact=cfg.export_compact,
                    remove_joblib_after_compact=cfg.remove_joblib_after_compact,

                )
            print("✅ Experimento finalizado com sucesso (stats.json, figuras e relatório prontos)!\n")
            return True

        if tasks_to_submit:
            print(f"🔄 Submetendo {len(tasks_to_submit)} job(s) Slurm em paralelo:", flush=True)
            for t in tasks_to_submit:
                st = states[t]
                prog = progress_map[t]
                task_excluded = list(excluded_nodes)
                bounce_note = ""
                if not task_excluded and len(usable_part_nodes) >= 2:
                    candidate_bad: str | None = None
                    if st.fast_fail_streak > 0 and st.fast_fail_streak % 2 == 1:
                        candidate_bad = bad_node_by_job_id.get(st.last_job_id or "")
                    elif st.total_submissions == 0:
                        candidate_bad = last_bad_node_by_task.get(t.upper())
                    if (
                        candidate_bad
                        and candidate_bad in usable_part_nodes
                        and any(n != candidate_bad for n in usable_part_nodes)
                    ):
                        task_excluded = [candidate_bad]
                        bounce_note = f" [bounce --exclude={candidate_bad}]"

                cmd = build_sbatch_command(
                    exp_dir=exp_dir,
                    task=t,
                    job_name=st.job_name,
                    cfg=cfg,
                    exclude_nodes=task_excluded,
                )
                ok, job_id, msg = submit_slurm_job(cmd, dry_run=cfg.dry_run)
                if not ok and task_excluded and not excluded_nodes:
                    # Fallback without single-node bounce if Slurm rejected --exclude
                    bounce_note = ""
                    cmd = build_sbatch_command(
                        exp_dir=exp_dir,
                        task=t,
                        job_name=st.job_name,
                        cfg=cfg,
                        exclude_nodes=excluded_nodes,
                    )
                    ok, job_id, msg = submit_slurm_job(cmd, dry_run=cfg.dry_run)
                if ok:
                    st.last_job_id = job_id
                    st.last_submit_ts = time.time()
                    st.last_splits_done_at_submit = prog.splits_done
                    st.next_eligible_submit_ts = 0.0
                    st.normal_eligible_submit_ts = 0.0
                    st.total_submissions += 1
                    print(f"    ↳ 🚀 Submetido {t:<8} ({st.job_name}){bounce_note} -> {msg}", flush=True)
                else:
                    # Back off briefly if sbatch itself rejected the submission (e.g. QOS/queue limit)
                    st.next_eligible_submit_ts = time.time() + max(60, cfg.retry_cooldown_sec)
                    print(f"    ↳ ❌ Falha ao submeter {t:<8}: {msg}", flush=True)

        if cfg.dry_run:
            print("\n[dry-run] Simulação concluída (nenhum job real foi submetido ao Slurm).")
            return True

        if any_halted_only:
            print(
                "\n⚠️ Todas as tarefas incompletas atingiram o limite de falhas rápidas consecutivas. "
                "Encerrando orquestrador para inspeção manual dos logs em `logs/`.",
                flush=True,
            )
            return False

        if max_cycles is not None and cycle >= max_cycles:
            print(f"\n[info] Limite `--max-cycles {max_cycles}` atingido; encerrando supervisão.")
            return False

        print(f"💤 Aguardando {cfg.check_interval_sec}s até a próxima checagem...", flush=True)
        time.sleep(cfg.check_interval_sec)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="NPAD login-node Slurm supervisor for parallel per-ontology Proteo-PRISM Phase 1 training.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # Experiment resolution / preparation options
    parser.add_argument("--phase", type=int, choices=[1, 2], default=1, help="Training pipeline phase (1 = baseline representative classifiers, 2 = multi-round hyperparameter optimization)")
    parser.add_argument("--n-rounds", type=int, choices=[1, 2, 3], default=3, help="[Phase 2] Number of rounds to execute (full all-splits training only runs when --n-rounds 3)")
    parser.add_argument("--n-random-configs", type=int, default=32, help="[Phase 2] Number of random hyperparameter configurations in Round 1 (Round 2 uses n_random_configs // 2)")
    parser.add_argument("--experiment-dir", type=Path, default=None, help="Existing (or named) experiment directory to resume/supervise")
    parser.add_argument("--fresh", action="store_true", default=False, help="Force creating a brand-new experiment instead of auto-resuming an incomplete matching one")
    parser.add_argument("--skip-prepare", action="store_true", default=False, help="Skip `--prepare-only` when `--experiment-dir` already contains `experiment_config.json`")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data", help="Path to ./data directory")
    parser.add_argument("--prepared-targets-root", type=Path, default=PROJECT_ROOT / "outputs" / "prepared_targets", help="Root for semi-ready target Parquets")
    parser.add_argument("--planned-tasks", nargs="+", choices=["MF", "BP", "CC", "DEEPLOC"], default=["MF", "BP", "CC", "DEEPLOC"], help="All ontologies/tasks to run as separate parallel Slurm GPU jobs")
    parser.add_argument("--test-perc", type=float, default=0.08)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--min-proteins", type=int, default=40)
    parser.add_argument("--min-cluster-size", type=int, default=24)
    parser.add_argument("--max-cluster-size", type=int, default=48)
    parser.add_argument("--rep-perc", type=float, default=0.08)
    parser.add_argument("--significant-k", type=int, default=None)
    parser.add_argument("--splits-mode", choices=["first_last", "all"], default="first_last")
    parser.add_argument("--active-splits", type=int, nargs="+", default=None)
    parser.add_argument("--plm-tag", type=str, default="esm2_150")
    parser.add_argument("--plm-model", type=str, default="facebook/esm2_t30_150M_UR50D")
    parser.add_argument("--extra-features", nargs="*", default=None, help="Optional override for all tasks (default: per-task data/refs/best_extra_features.json)")
    parser.add_argument("--no-extra-features", action="store_true", default=False)
    parser.add_argument("--experiment-type", type=str, default="phase1_npad_24_48_best_features")
    parser.add_argument("--nan-to-info-ratio", type=float, default=0.05)
    parser.add_argument("--min-eval-positives", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--no-save-models", action="store_true", default=False)
    parser.add_argument("--export-onnx", action="store_true", default=False)
    parser.add_argument("--remove-joblib-after-onnx", action="store_true", default=False)

    # Slurm scheduling & retry options
    parser.add_argument("--worker-template", type=Path, default=None, help="Path to ontology GPU worker .slurm script (auto-selected from --phase when omitted)")
    parser.add_argument("--offload-cpu-steps", action="store_true", default=False, help="Offload heavy CPU steps (--prepare-only and --finalize-only / ONNX export) to the least-used NPAD CPU partition via npad_cpu_runner.py")
    parser.add_argument("--cpu-runner-cpus", type=int, default=8, help="CPUs requested when --offload-cpu-steps is enabled")
    parser.add_argument("--cpu-runner-mem", type=str, default="64G", help="Memory requested when --offload-cpu-steps is enabled")
    parser.add_argument("--cpu-runner-time", type=str, default="04:00:00", help="Walltime requested when --offload-cpu-steps is enabled")
    parser.add_argument("--partition", type=str, default="gpu-8-v100")
    parser.add_argument("--gpus-per-node", type=int, default=1)
    parser.add_argument("--cpus-per-task", type=int, default=10)
    parser.add_argument("--mem", type=str, default="42G")
    parser.add_argument("--time-limit", type=str, default="06:00:00")
    parser.add_argument("--check-interval-sec", type=int, default=60)
    parser.add_argument("--fast-fail-threshold-sec", type=int, default=120)
    parser.add_argument("--retry-cooldown-sec", type=int, default=120)
    parser.add_argument("--max-cooldown-sec", type=int, default=600)
    parser.add_argument("--busy-running-threshold", type=int, default=2, help="When at least this many tasks are actively running (R), throttle fast-fail retries to --busy-retry-cooldown-sec")
    parser.add_argument("--busy-retry-cooldown-sec", type=int, default=7200, help="Retry cooldown in seconds (default 7200 = 2h) applied to failing tasks while >= --busy-running-threshold tasks are running")
    parser.add_argument("--max-fast-fails-per-task", type=int, default=15)
    parser.add_argument("--exclude-bad-nodes", action="store_true", default=False, help="Enable whole-node Slurm --exclude from bad_nodes.jsonl (disabled by default since NPAD V100 faults are per-GPU inside multi-GPU nodes)")
    parser.add_argument("--no-exclude-bad-nodes", action="store_true", default=False, help="Deprecated no-op; whole-node exclusion is already disabled by default")
    parser.add_argument("--max-excluded-nodes", type=int, default=3)
    parser.add_argument("--exclude-nodes", type=str, default="", help="Optional comma-separated extra Slurm nodes to exclude")
    parser.add_argument("--user", type=str, default=os.environ.get("USER", "pdaasobrinho"))
    parser.add_argument("--dry-run", action="store_true", default=False, help="Prepare/inspect experiment and print sbatch commands without submitting")
    parser.add_argument("--max-cycles", type=int, default=None, help="Optional maximum polling cycles before exiting")
    parser.add_argument("--export-compact", action="store_true", default=False)
    parser.add_argument("--remove-joblib-after-compact", action="store_true", default=False)
    
    return parser.parse_args()


def _resolve_or_create_exp_dir_for_cpu_offload(args: argparse.Namespace) -> Path:
    """Lightweight login-node lookup/creation of `<exp_dir>` before offloading `--prepare-only` to a CPU node."""
    if args.experiment_dir is not None:
        return args.experiment_dir.resolve()

    exp_root = PROJECT_ROOT / "outputs" / "experiments"
    exp_root.mkdir(parents=True, exist_ok=True)
    extra_opt = [] if args.no_extra_features else args.extra_features
    if extra_opt is None:
        default_ef = load_best_extra_features(
            resolve_ref_config_path(args.data_dir, "best_extra_features.json")
        )
        extra_by_task = {t: list(default_ef.get(t, [])) for t in args.planned_tasks}
    else:
        clean_ef = [str(f).strip() for f in extra_opt if str(f).strip()]
        extra_by_task = {t: list(clean_ef) for t in args.planned_tasks}

    active_sp = _resolve_active_splits(args.n_splits, args.splits_mode, args.active_splits)
    if not args.fresh:
        if args.phase == 2:
            sig = build_phase2_experiment_signature(
                n_rounds=args.n_rounds,
                n_random_configs=args.n_random_configs,
                plm_tag=args.plm_tag,
                plm_model=args.plm_model,
                test_perc=args.test_perc,
                n_splits_param=args.n_splits,
                opt_active_splits=active_sp,
                min_proteins=args.min_proteins,
                min_cluster_size=args.min_cluster_size,
                max_cluster_size=args.max_cluster_size,
                explicit_split_dir=None,
                explicit_clustering_dir=None,
                rep_perc=args.rep_perc,
                significant_k=args.significant_k,
                min_eval_positives=args.min_eval_positives,
                nan_to_info_ratio=args.nan_to_info_ratio,
                seed=args.seed,
                extra_by_task=extra_by_task,
            )
            found = find_matching_incomplete_phase2_experiment(exp_root, sig, args.planned_tasks)
        else:
            sig = _build_experiment_signature(
                plm_tag=args.plm_tag,
                plm_model=args.plm_model,
                test_perc=args.test_perc,
                n_splits_param=args.n_splits,
                active_splits=active_sp,
                min_proteins=args.min_proteins,
                min_cluster_size=args.min_cluster_size,
                max_cluster_size=args.max_cluster_size,
                explicit_split_dir=None,
                explicit_clustering_dir=None,
                rep_perc=args.rep_perc,
                significant_k=args.significant_k,
                min_eval_positives=args.min_eval_positives,
                nan_to_info_ratio=args.nan_to_info_ratio,
                seed=args.seed,
                extra_by_task=extra_by_task,
            )
            found = find_matching_incomplete_experiment(exp_root, sig, args.planned_tasks)
        if found is not None:
            return found

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return exp_root / f"{stamp}_{args.experiment_type}"


def main() -> None:
    args = parse_args()
    phase = int(args.phase)
    if args.experiment_dir is not None and (args.experiment_dir / "experiment_config.json").is_file():
        saved = json.loads((args.experiment_dir / "experiment_config.json").read_text(encoding="utf-8"))
        phase = int(saved.get("phase", phase))

    worker_tpl = args.worker_template or (
        DEFAULT_PHASE2_WORKER_TEMPLATE if phase == 2 else DEFAULT_WORKER_TEMPLATE
    )

    # Step 1: Prepare or resume shared experiment workspace (either locally or offloaded to an NPAD CPU node)
    if args.experiment_dir is not None and args.skip_prepare and (args.experiment_dir / "experiment_config.json").is_file():
        exp_dir = args.experiment_dir.resolve()
        print(f"[skip-prepare] Using prepared experiment workspace: {exp_dir}", flush=True)
    elif args.offload_cpu_steps and not args.dry_run:
        exp_dir = _resolve_or_create_exp_dir_for_cpu_offload(args)
        if (exp_dir / "experiment_config.json").is_file():
            print(f"[prepare-resume] Found existing prepared workspace: {exp_dir}", flush=True)
        else:
            train_script = "bin/train_phase2_classifiers.py" if phase == 2 else "bin/train_phase1_classifiers.py"
            print(f"📦 Offloading `--prepare-only` ({exp_dir.name}) para nó de CPU via `npad_cpu_runner.py`...", flush=True)
            prep_cmd = [
                sys.executable,
                "-u",
                str(BIN_DIR / "npad_cpu_runner.py"),
                "--cpus",
                str(args.cpu_runner_cpus),
                "--mem",
                args.cpu_runner_mem,
                "--time",
                args.cpu_runner_time,
                "--job-name",
                f"pprism_prep_{exp_dir.name[:16]}",
                "--wait",
                "--",
                sys.executable,
                "-u",
                str(PROJECT_ROOT / train_script),
                "--experiment-dir",
                str(exp_dir),
                "--data-dir",
                str(args.data_dir),
                "--prepared-targets-root",
                str(args.prepared_targets_root),
                "--tasks",
                *args.planned_tasks,
                "--planned-tasks",
                *args.planned_tasks,
                "--test-perc",
                str(args.test_perc),
                "--n-splits",
                str(args.n_splits),
                "--min-proteins",
                str(args.min_proteins),
                "--min-cluster-size",
                str(args.min_cluster_size),
                "--max-cluster-size",
                str(args.max_cluster_size),
                "--rep-perc",
                str(args.rep_perc),
                "--plm-tag",
                args.plm_tag,
                "--plm-model",
                args.plm_model,
                "--experiment-type",
                args.experiment_type,
                "--nan-to-info-ratio",
                str(args.nan_to_info_ratio),
                "--min-eval-positives",
                str(args.min_eval_positives),
                "--seed",
                str(args.seed),
                "--prepare-only",
                "--skip-download",
            ]
            if args.significant_k is not None:
                prep_cmd.extend(["--significant-k", str(args.significant_k)])
            if phase == 2:
                prep_cmd.extend(
                    [
                        "--n-rounds",
                        str(args.n_rounds),
                        "--n-random-configs",
                        str(args.n_random_configs),
                        "--opt-splits-mode",
                        args.splits_mode,
                    ]
                )
                if args.active_splits is not None:
                    prep_cmd.extend(["--opt-active-splits", *[str(s) for s in args.active_splits]])
            else:
                prep_cmd.extend(["--splits-mode", args.splits_mode])
                if args.active_splits is not None:
                    prep_cmd.extend(["--active-splits", *[str(s) for s in args.active_splits]])
            if args.no_extra_features:
                prep_cmd.append("--no-extra-features")
            elif args.extra_features is not None:
                prep_cmd.extend(["--extra-features", *args.extra_features])
            if args.no_save_models:
                prep_cmd.append("--no-save-models")

            subprocess.run(prep_cmd, cwd=str(PROJECT_ROOT), check=True)
    elif phase == 2:
        exp_dir, _ = run_phase2_experiment(
            data_dir=args.data_dir,
            prepared_targets_root=args.prepared_targets_root,
            n_rounds=args.n_rounds,
            n_random_configs=args.n_random_configs,
            test_perc=args.test_perc,
            n_splits_param=args.n_splits,
            min_proteins=args.min_proteins,
            min_cluster_size=args.min_cluster_size,
            max_cluster_size=args.max_cluster_size,
            tasks=args.planned_tasks,
            planned_tasks=args.planned_tasks,
            rep_perc=args.rep_perc,
            significant_k=args.significant_k,
            opt_splits_mode=args.splits_mode,
            explicit_opt_splits=args.active_splits,
            plm_tag=args.plm_tag,
            plm_model=args.plm_model,
            extra_features=[] if args.no_extra_features else args.extra_features,
            experiment_type=args.experiment_type,
            experiment_dir=args.experiment_dir,
            resume=not args.fresh,
            prepare_only=True,
            min_eval_positives=args.min_eval_positives,
            nan_to_info_ratio=args.nan_to_info_ratio,
            save_models=not args.no_save_models,
            seed=args.seed,
        )
    else:
        exp_dir, _ = run_phase1_experiment(
            data_dir=args.data_dir,
            prepared_targets_root=args.prepared_targets_root,
            test_perc=args.test_perc,
            n_splits_param=args.n_splits,
            min_proteins=args.min_proteins,
            min_cluster_size=args.min_cluster_size,
            max_cluster_size=args.max_cluster_size,
            tasks=args.planned_tasks,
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
            resume=not args.fresh,
            prepare_only=True,
            min_eval_positives=args.min_eval_positives,
            nan_to_info_ratio=args.nan_to_info_ratio,
            save_models=not args.no_save_models,
            seed=args.seed,
        )

    extra_excl = [n.strip() for n in args.exclude_nodes.split(",") if n.strip()]
    cfg = OrchestratorConfig(
        phase=phase,
        worker_template=worker_tpl,
        partition=args.partition,
        gpus_per_node=args.gpus_per_node,
        cpus_per_task=args.cpus_per_task,
        mem=args.mem,
        time_limit=args.time_limit,
        check_interval_sec=args.check_interval_sec,
        fast_fail_threshold_sec=args.fast_fail_threshold_sec,
        retry_cooldown_sec=args.retry_cooldown_sec,
        max_cooldown_sec=args.max_cooldown_sec,
        busy_running_threshold=args.busy_running_threshold,
        busy_retry_cooldown_sec=args.busy_retry_cooldown_sec,
        max_fast_fails_per_task=args.max_fast_fails_per_task,
        exclude_bad_nodes=bool(args.exclude_bad_nodes and not args.no_exclude_bad_nodes),
        max_excluded_nodes=args.max_excluded_nodes,
        extra_exclude_nodes=extra_excl,
        user=args.user,
        data_dir=args.data_dir,
        prepared_targets_root=args.prepared_targets_root,
        save_models=not args.no_save_models,
        export_onnx=args.export_onnx,
        remove_joblib_after_onnx=args.remove_joblib_after_onnx,
        offload_cpu_steps=args.offload_cpu_steps,
        cpu_runner_cpus=args.cpu_runner_cpus,
        cpu_runner_mem=args.cpu_runner_mem,
        cpu_runner_time=args.cpu_runner_time,
        dry_run=args.dry_run,
    )

    ok = run_orchestrator_loop(exp_dir=exp_dir, cfg=cfg, max_cycles=args.max_cycles)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

