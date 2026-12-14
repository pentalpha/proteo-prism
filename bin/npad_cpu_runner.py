"""
NPAD Runtime CPU-Partition Selector & Slurm Runner for Proteo-PRISM.

Queries Slurm (`sinfo` + `squeue`) at runtime to determine the least-used,
best-suited CPU partition on NPAD (excluding GPU partitions), then submits
any command or test script via `experiment_scripts/npad/cpu_runner.slurm`.

Examples:
    # List live CPU partition utilization ranking without submitting
    ./env/bin/python bin/npad_cpu_runner.py --list-partitions

    # Preview the selected partition and sbatch command
    ./env/bin/python bin/npad_cpu_runner.py --dry-run --cpus 8 --mem 32G -- \
        python -u bin/train_phase1_classifiers.py --prepare-only --tasks BP DEEPLOC

    # Submit to the least-used CPU partition and wait for completion (streaming log)
    ./env/bin/python bin/npad_cpu_runner.py --wait --job-name pprism_prep -- \
        python -u bin/train_phase1_classifiers.py --prepare-only --tasks BP DEEPLOC
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

BIN_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BIN_DIR.parent
DEFAULT_CPU_TEMPLATE = PROJECT_ROOT / "experiment_scripts" / "npad" / "cpu_runner.slurm"

# Default patterns identifying GPU or specialized fat-memory partitions to skip for normal CPU jobs
DEFAULT_EXCLUDE_REGEX = r"(?i)(gpu|v100|a100|h100|h200|rtx|cuda|3tb)"


@dataclass
class PartitionStats:
    name: str
    is_default: bool
    avail: str
    time_limit_str: str
    time_limit_sec: int | None  # None = infinite
    cpus_allocated: int = 0
    cpus_idle: int = 0
    cpus_other: int = 0
    cpus_total: int = 0
    nodes_idle_or_mix: int = 0
    nodes_total: int = 0
    max_node_mem_mb: int = 0
    max_node_cpus: int = 0
    pending_jobs: int = 0

    @property
    def usable_cpus(self) -> int:
        return self.cpus_allocated + self.cpus_idle

    @property
    def utilization(self) -> float:
        denom = self.usable_cpus
        if denom <= 0:
            return 1.0
        return self.cpus_allocated / denom

    @property
    def score_tuple(self) -> tuple:
        """
        Lower is better:
        1. Must have at least 1 idle CPU (0 if idle > 0 else 1)
        2. Fewer pending jobs in squeue
        3. Lower CPU utilization ratio
        4. More idle CPUs available (negated)
        5. More idle/mix nodes (negated)
        """
        has_idle_flag = 0 if self.cpus_idle > 0 else 1
        return (
            has_idle_flag,
            self.pending_jobs,
            round(self.utilization, 4),
            -self.cpus_idle,
            -self.nodes_idle_or_mix,
            self.name,
        )


def parse_slurm_time_to_sec(raw: str) -> int | None:
    """Parse Slurm time format (`D-HH:MM:SS`, `HH:MM:SS`, `MM:SS`, `infinite`) to seconds."""
    s = raw.strip().lower()
    if not s or s in ("infinite", "unlimited", "n/a"):
        return None
    days = 0
    if "-" in s:
        d_part, s = s.split("-", 1)
        days = int(d_part)
    parts = [int(p) for p in s.split(":")]
    if len(parts) == 3:
        h, m, sec = parts
    elif len(parts) == 2:
        h, m, sec = 0, parts[0], parts[1]
    elif len(parts) == 1:
        h, m, sec = 0, parts[0], 0
    else:
        return None
    return days * 86400 + h * 3600 + m * 60 + sec


def parse_mem_to_mb(raw: str) -> int:
    """Parse Slurm memory string (`32G`, `4096M`, `128000+`, `64000`) to integer MiB."""
    s = raw.strip().rstrip("+").upper()
    if not s or s == "N/A":
        return 0
    m = re.match(r"^(\d+(?:\.\d+)?)([KMGT]?)$", s)
    if not m:
        return 0
    val = float(m.group(1))
    unit = m.group(2)
    mult = {"": 1.0, "K": 1.0 / 1024.0, "M": 1.0, "G": 1024.0, "T": 1024.0 * 1024.0}[unit]
    return int(round(val * mult))


def query_pending_jobs_by_partition() -> dict[str, int]:
    """Return `{partition_name: n_pending_jobs}` from `squeue`."""
    counts: dict[str, int] = {}
    try:
        res = subprocess.run(
            ["squeue", "-h", "-t", "PD", "-o", "%P"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
            timeout=20,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError):
        return counts
    for line in res.stdout.splitlines():
        p = line.strip().rstrip("*")
        if p:
            counts[p] = counts.get(p, 0) + 1
    return counts


def query_slurm_partitions() -> list[PartitionStats]:
    """Query `sinfo` and aggregate live CPU/memory/node statistics per partition."""
    # Format: partition | avail | timelimit | nodes | state | A/I/O/T cpus | min_mem_mb | cpus_per_node
    res = subprocess.run(
        ["sinfo", "-h", "-o", "%P|%a|%l|%D|%t|%C|%m|%c"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
        timeout=20,
    )
    pending_map = query_pending_jobs_by_partition()
    by_name: dict[str, PartitionStats] = {}

    for raw_line in res.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 8:
            continue
        raw_name, avail, tl_str, nodes_str, state, cpus_aiot, mem_str, cpn_str = parts[:8]
        is_default = raw_name.endswith("*")
        name = raw_name.rstrip("*")

        try:
            n_nodes = int(nodes_str)
        except ValueError:
            n_nodes = 0

        try:
            a_c, i_c, o_c, t_c = (int(x) for x in cpus_aiot.split("/"))
        except ValueError:
            a_c = i_c = o_c = t_c = 0

        mem_mb = parse_mem_to_mb(mem_str)
        try:
            cpn = int(cpn_str.rstrip("+"))
        except ValueError:
            cpn = 0

        st_low = state.lower()
        is_usable_node = any(tok in st_low for tok in ("idle", "mix"))

        if name not in by_name:
            by_name[name] = PartitionStats(
                name=name,
                is_default=is_default,
                avail=avail.lower(),
                time_limit_str=tl_str,
                time_limit_sec=parse_slurm_time_to_sec(tl_str),
                pending_jobs=pending_map.get(name, 0),
            )

        ps = by_name[name]
        ps.cpus_allocated += a_c
        ps.cpus_idle += i_c
        ps.cpus_other += o_c
        ps.cpus_total += t_c
        ps.nodes_total += n_nodes
        if is_usable_node:
            ps.nodes_idle_or_mix += n_nodes
        if mem_mb > ps.max_node_mem_mb:
            ps.max_node_mem_mb = mem_mb
        if cpn > ps.max_node_cpus:
            ps.max_node_cpus = cpn

    return list(by_name.values())


def select_best_cpu_partition(
    cpus_requested: int = 8,
    mem_requested: str = "32G",
    time_requested: str = "02:00:00",
    exclude_regex: str = DEFAULT_EXCLUDE_REGEX,
    include_partitions: list[str] | None = None,
    exclude_partitions: list[str] | None = None,
) -> tuple[PartitionStats, list[PartitionStats]]:
    """
    Filter and rank eligible CPU partitions at runtime.
    Returns `(best_partition, ranked_candidates)`.
    """
    all_parts = query_slurm_partitions()
    req_mem_mb = parse_mem_to_mb(mem_requested)
    req_time_sec = parse_slurm_time_to_sec(time_requested)
    inc_set = {p.strip() for p in (include_partitions or []) if p.strip()}
    exc_set = {p.strip() for p in (exclude_partitions or []) if p.strip()}
    exc_pat = re.compile(exclude_regex) if exclude_regex else None

    eligible: list[PartitionStats] = []
    for ps in all_parts:
        if ps.avail != "up":
            continue
        if inc_set and ps.name not in inc_set:
            continue
        if ps.name in exc_set:
            continue
        if not inc_set and exc_pat and exc_pat.search(ps.name):
            continue
        if ps.usable_cpus <= 0:
            continue
        if ps.max_node_cpus > 0 and cpus_requested > ps.max_node_cpus:
            continue
        if req_mem_mb > 0 and ps.max_node_mem_mb > 0 and req_mem_mb > ps.max_node_mem_mb:
            continue
        if req_time_sec is not None and ps.time_limit_sec is not None and req_time_sec > ps.time_limit_sec:
            continue
        eligible.append(ps)

    if not eligible:
        avail_names = [f"{p.name}(avail={p.avail},idle={p.cpus_idle},mem={p.max_node_mem_mb}M,tl={p.time_limit_str})" for p in all_parts]
        raise RuntimeError(
            f"No eligible CPU partition found for cpus={cpus_requested}, mem={mem_requested}, time={time_requested}. "
            f"Discovered partitions: {', '.join(avail_names)}"
        )

    eligible.sort(key=lambda p: p.score_tuple)
    return eligible[0], eligible


def format_partition_table(ranked: list[PartitionStats], selected_name: str | None = None) -> str:
    lines = [
        f"{'SEL':<3} {'PARTITION':<20} {'UTIL':>7} {'IDLE/TOT CPUS':>15} {'PD_JOBS':>7} {'MAX_MEM':>9} {'MAX_CPU':>7} {'TIMELIMIT':>12}"
    ]
    lines.append("-" * len(lines[0]))
    for ps in ranked:
        mark = "-->" if selected_name and ps.name == selected_name else "   "
        mem_gb = f"{ps.max_node_mem_mb / 1024.0:.0f}G" if ps.max_node_mem_mb else "?"
        lines.append(
            f"{mark} {ps.name:<20} {100.0 * ps.utilization:6.1f}% "
            f"{ps.cpus_idle:>7}/{ps.cpus_total:<7} {ps.pending_jobs:>7} "
            f"{mem_gb:>9} {ps.max_node_cpus:>7} {ps.time_limit_str:>12}"
        )
    return "\n".join(lines)


def wait_for_slurm_job(job_id: str, log_path: Path, poll_sec: int = 10) -> int:
    """Poll `squeue` until `job_id` exits, printing incremental log output and returning its exit code."""
    print(f"[wait] Waiting for Slurm job {job_id} (log: {log_path}) ...", flush=True)
    last_pos = 0
    while True:
        if log_path.is_file():
            with log_path.open("r", encoding="utf-8", errors="replace") as fh:
                fh.seek(last_pos)
                chunk = fh.read()
                if chunk:
                    sys.stdout.write(chunk)
                    sys.stdout.flush()
                    last_pos = fh.tell()

        res = subprocess.run(
            ["squeue", "-j", job_id, "-h", "-o", "%t|%R|%M"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=20,
        )
        if not res.stdout.strip():
            break
        time.sleep(poll_sec)

    # Flush any final log lines written right as the job finished
    time.sleep(2)
    if log_path.is_file():
        with log_path.open("r", encoding="utf-8", errors="replace") as fh:
            fh.seek(last_pos)
            chunk = fh.read()
            if chunk:
                sys.stdout.write(chunk)
                sys.stdout.flush()

    # Check exit code via sacct if available
    try:
        sacct = subprocess.run(
            ["sacct", "-j", job_id, "-n", "-X", "-o", "State,ExitCode"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=20,
        )
        for line in sacct.stdout.splitlines():
            parts = line.strip().split()
            if len(parts) >= 2 and ":" in parts[1]:
                state_str = parts[0].upper()
                rc = int(parts[1].split(":")[0])
                print(f"[wait] Job {job_id} final status: {state_str} (exit={parts[1]})", flush=True)
                if rc != 0:
                    return rc
                if state_str not in ("COMPLETED", "COMPLETING"):
                    return 1
                return 0
    except Exception:
        pass
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Select the least-used NPAD CPU Slurm partition at runtime and submit a CPU job.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--cpus", type=int, default=8, help="Number of CPU cores (--cpus-per-task)")
    parser.add_argument("--mem", type=str, default="32G", help="Memory request (--mem)")
    parser.add_argument("--time", type=str, default="02:00:00", help="Wall-clock time limit (--time)")
    parser.add_argument("--job-name", type=str, default="pprism_cpu", help="Slurm job name (--job-name)")
    parser.add_argument("--partition", type=str, default=None, help="Optional explicit partition override (skips auto-selection)")
    parser.add_argument("--include-partitions", nargs="*", default=None, help="Restrict auto-selection to these partitions")
    parser.add_argument("--exclude-partitions", nargs="*", default=None, help="Exclude specific partitions from auto-selection")
    parser.add_argument("--exclude-regex", type=str, default=DEFAULT_EXCLUDE_REGEX, help="Regex for partitions to exclude (e.g. GPU partitions)")
    parser.add_argument("--exclude-nodes", type=str, default="", help="Optional comma-separated node names to pass to sbatch --exclude")
    parser.add_argument("--template", type=Path, default=DEFAULT_CPU_TEMPLATE, help="Path to cpu_runner.slurm template")
    parser.add_argument("--list-partitions", action="store_true", default=False, help="Only print ranked eligible CPU partitions and exit")
    parser.add_argument("--dry-run", action="store_true", default=False, help="Print selected partition and sbatch command without submitting")
    parser.add_argument("--wait", action="store_true", default=False, help="Wait for job completion and stream its log file")
    parser.add_argument("--poll-sec", type=int, default=10, help="Polling interval when --wait is enabled")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="Command to execute on the CPU compute node (pass after `--`)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cmd_args = list(args.command)
    if cmd_args and cmd_args[0] == "--":
        cmd_args = cmd_args[1:]

    if args.partition:
        selected_partition = args.partition
        print(f"[cpu-runner] Using explicit partition override: {selected_partition}", flush=True)
    else:
        best, ranked = select_best_cpu_partition(
            cpus_requested=args.cpus,
            mem_requested=args.mem,
            time_requested=args.time,
            exclude_regex=args.exclude_regex,
            include_partitions=args.include_partitions,
            exclude_partitions=args.exclude_partitions,
        )
        selected_partition = best.name
        print("\n=== NPAD Live CPU Partition Ranking ===")
        print(format_partition_table(ranked, selected_name=selected_partition))
        print(
            f"\n[cpu-runner] Selected least-used CPU partition: '{selected_partition}' "
            f"(util={100.0 * best.utilization:.1f}%, idle_cpus={best.cpus_idle}, pending={best.pending_jobs})",
            flush=True,
        )

    if args.list_partitions:
        return

    if not cmd_args:
        print("[ERROR] No command specified. Pass the command after `--`, e.g.: -- python -u bin/...", file=sys.stderr)
        sys.exit(2)

    (PROJECT_ROOT / "logs").mkdir(parents=True, exist_ok=True)
    sbatch_cmd = [
        "sbatch",
        f"--job-name={args.job_name}",
        f"--partition={selected_partition}",
        f"--cpus-per-task={args.cpus}",
        f"--mem={args.mem}",
        f"--time={args.time}",
        "--output=logs/%x_%j.out",
    ]
    if args.exclude_nodes.strip():
        sbatch_cmd.append(f"--exclude={args.exclude_nodes.strip()}")
    sbatch_cmd.extend([str(args.template), *cmd_args])

    print(f"[cpu-runner] sbatch command:\n  {' '.join(shlex.quote(c) for c in sbatch_cmd)}", flush=True)
    if args.dry_run:
        return

    res = subprocess.run(
        sbatch_cmd,
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=30,
    )
    if res.returncode != 0:
        print(f"[ERROR] sbatch failed (rc={res.returncode}): {res.stderr.strip()}", file=sys.stderr)
        sys.exit(res.returncode)

    out = res.stdout.strip()
    print(f"[cpu-runner] {out}", flush=True)
    m = re.search(r"Submitted batch job\s+(\d+)", out)
    if not m:
        return
    job_id = m.group(1)
    log_path = PROJECT_ROOT / "logs" / f"{args.job_name}_{job_id}.out"
    print(f"[cpu-runner] Job log will be written to: {log_path}", flush=True)

    if args.wait:
        rc = wait_for_slurm_job(job_id=job_id, log_path=log_path, poll_sec=args.poll_sec)
        sys.exit(rc)


if __name__ == "__main__":
    main()

