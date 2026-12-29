#!/usr/bin/env python3
"""
Chunked, Resumable, Multi-Worker CPU PLM Embedding Pipeline & Chunk-Weight Benchmark
for Proteo-PRISM (`data/pddb2_recalc/`).

Recalculates `parti`, `std`, and `max` PLM embeddings (starting with `esm2_150`)
100% on CPU (`float32`) for all train/val + test proteins in a Proteo-PRISM split
directory (`outputs/splits/protein_split-test_perc=0.08-splits=5-2026-12-03`),
eliminating any GPU-FP16 vs. CPU-FP32 drift between training and end-user inference.

Key properties:
  1. Chunk weight formula: `weight = n_proteins * len_of_longest_protein` (used for
     both forward padded tensor batching `--forward-chunk-weight` and disk checkpoint
     chunks `--save-chunk-weight`, with `--max-proteins-per-save-chunk` ensuring disk
     checkpoints happen every few thousand proteins even for short peptides).
  2. Separate Parquet files per pooling (`parti`, `std`, `max`), both at the chunk
     level (`data/pddb2_recalc/chunks/<plm_tag>/chunk_XXXX.<pooling>.parquet`) and
     after final merge (`data/pddb2_recalc/<plm_tag>.<pooling>.parquet`).
  3. Lock-free POSIX atomic directory claiming (`chunk_XXXX.claim`) across both
     intra-node multi-process workers (`--workers-per-job`) and multi-node Slurm
     CPU jobs (`--slurm-jobs`), strictly avoiding GPU partitions and `amd-3tb`.
  4. Built-in `--benchmark` mode to empirically test different forward chunk weights,
     save chunk weights, and intra-node process x thread layouts on NPAD CPU nodes
     before launching the full 157k-protein recalculation.
"""
from __future__ import annotations

import argparse
import errno
import gc
import json
import multiprocessing as mp
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from typing import Sequence

import numpy as np
import polars as pl

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True, write_through=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(line_buffering=True, write_through=True)

BIN_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BIN_DIR.parent
if str(BIN_DIR) not in sys.path:
    sys.path.insert(0, str(BIN_DIR))

from proteo_prism.plm_cpu_runner import (
    DEFAULT_MAX_PROTEIN_LEN,
    DEFAULT_MODELS_DIR,
    POOLERS,
    load_cpu_plm,
    partition_by_max_len_weight,
    read_and_prepare_fasta,
    resolve_plm_spec,
)

DEFAULT_SPLIT_DIR = (
    PROJECT_ROOT / "outputs" / "splits" / "protein_split-test_perc=0.08-splits=5-2026-12-03"
)
DEFAULT_FASTA_PATH = PROJECT_ROOT / "data" / "pddb2" / "uniprot_sprot.fasta.gz"
DEFAULT_BASE_DIR = PROJECT_ROOT / "data" / "pddb2_recalc"
DEFAULT_RECALC_POOLINGS: tuple[str, ...] = ("parti", "std", "max")
DEFAULT_CPU_SLURM_TEMPLATE = PROJECT_ROOT / "experiment_scripts" / "npad" / "cpu_runner.slurm"
FORBIDDEN_PARTITION_TOKENS = ("gpu", "v100", "a100", "h100", "h200", "rtx", "cuda", "fpga")


def load_split_protein_ids(split_dir: Path) -> list[str]:
    """Load the union of train/val + test protein IDs from `split_dir`."""
    train_txt = split_dir / "train_ids.txt"
    test_txt = split_dir / "test_ids.txt"
    splits_pq = split_dir / "protein_splits.parquet"

    if train_txt.is_file() and test_txt.is_file():
        ids: list[str] = []
        for p in (train_txt, test_txt):
            for ln in p.read_text(encoding="utf-8").splitlines():
                tok = ln.strip()
                if tok:
                    ids.append(tok)
        return list(dict.fromkeys(ids))

    if splits_pq.is_file():
        return pl.read_parquet(splits_pq, columns=["id"])["id"].unique(maintain_order=True).to_list()

    raise FileNotFoundError(
        f"Could not find `train_ids.txt`+`test_ids.txt` or `protein_splits.parquet` in {split_dir}"
    )


def _chunk_prefix(chunks_dir: Path, chunk_idx: int) -> Path:
    return chunks_dir / f"chunk_{chunk_idx:04d}"


def is_chunk_complete(chunks_dir: Path, chunk_idx: int, poolings: Sequence[str]) -> bool:
    pref = _chunk_prefix(chunks_dir, chunk_idx)
    if not (pref.parent / f"{pref.name}.done.json").is_file():
        return False
    return all((pref.parent / f"{pref.name}.{p}.parquet").is_file() for p in poolings)


def _is_slurm_job_alive(job_id: str | None) -> bool:
    if not job_id or job_id.startswith("local"):
        return False
    try:
        res = subprocess.run(
            ["squeue", "-j", str(job_id), "-h", "-o", "%t"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=10,
        )
        return bool(res.stdout.strip())
    except Exception:
        return True


def try_claim_chunk(
    chunks_dir: Path,
    chunk_idx: int,
    worker_tag: str,
    stale_sec: int = 7200,
) -> Path | None:
    """
    Atomically claim `chunk_XXXX` using POSIX `os.mkdir` (atomic across local processes
    and BeeGFS/NFS compute nodes). Recovers stale locks from dead Slurm jobs.
    """
    claim_dir = chunks_dir / f"chunk_{chunk_idx:04d}.claim"
    info_file = claim_dir / "owner.json"
    slurm_job_id = os.environ.get("SLURM_JOB_ID", f"local_{os.getpid()}")

    for _attempt in range(2):
        try:
            os.mkdir(claim_dir)
            payload = {
                "worker_tag": worker_tag,
                "host": socket.gethostname(),
                "pid": os.getpid(),
                "slurm_job_id": slurm_job_id,
                "claimed_at": time.time(),
            }
            info_file.write_text(json.dumps(payload), encoding="utf-8")
            return claim_dir
        except FileExistsError:
            # Check if existing lock is stale from a terminated Slurm job
            try:
                age = time.time() - claim_dir.stat().st_mtime
                old_job = None
                if info_file.is_file():
                    old_meta = json.loads(info_file.read_text(encoding="utf-8"))
                    old_job = str(old_meta.get("slurm_job_id", ""))
                    age = time.time() - info_file.stat().st_mtime  # heartbeat mtime
                dead_slurm = bool(old_job and not old_job.startswith("local") and not _is_slurm_job_alive(old_job))
                if (dead_slurm and age > 60) or age > stale_sec:
                    for child in claim_dir.glob("*"):
                        child.unlink(missing_ok=True)
                    os.rmdir(claim_dir)
                    continue
            except OSError:
                pass
            return None
        except OSError as exc:
            if exc.errno == errno.EEXIST:
                return None
            raise
    return None


def heartbeat_claim(claim_dir: Path | None) -> None:
    """Refresh the claim's heartbeat (mtime) so live long-running workers are never treated as stale."""
    if claim_dir is None:
        return
    try:
        os.utime(claim_dir / "owner.json", None)
    except OSError:
        pass


def load_partial_checkpoint(path: Path, poolings: Sequence[str]) -> dict[str, dict[str, np.ndarray]]:
    """Load per-unique-sequence partial results saved by a time-based checkpoint (empty if none/corrupt)."""
    if not path.is_file():
        return {}
    try:
        df = pl.read_parquet(path)
        if not all(p in df.columns for p in poolings):
            return {}
        seqs = df["seq"].to_list()
        mats = {p: df[p].to_numpy().astype(np.float32, copy=False) for p in poolings}
        return {s: {p: mats[p][i] for p in poolings} for i, s in enumerate(seqs)}
    except Exception as exc:  # corrupt/partially written -> recompute
        print(f"[partial-warn] Ignoring unreadable partial checkpoint {path.name}: {exc}", flush=True)
        return {}


def save_partial_checkpoint(
    path: Path,
    results: dict[str, dict[str, np.ndarray]],
    poolings: Sequence[str],
) -> None:
    seqs = list(results.keys())
    cols: dict[str, pl.Series] = {"seq": pl.Series("seq", seqs, dtype=pl.String)}
    for p in poolings:
        mat = np.ascontiguousarray(np.stack([results[s][p] for s in seqs]), dtype=np.float32)
        cols[p] = pl.Series(p, mat, dtype=pl.Array(pl.Float32, int(mat.shape[1])))
    tmp_p = path.parent / f".{path.name}.{socket.gethostname()}.{os.getpid()}.tmp"
    pl.DataFrame(cols).write_parquet(tmp_p)
    os.replace(tmp_p, path)


def release_claim(claim_dir: Path | None) -> None:
    if claim_dir is None:
        return
    try:
        for child in claim_dir.glob("*"):
            child.unlink(missing_ok=True)
        os.rmdir(claim_dir)
    except OSError:
        pass


def prepare_weighted_chunks(
    split_dir: Path,
    fasta_path: Path,
    base_dir: Path,
    plm_tag: str,
    save_chunk_weight: int = 1_800_000,
    max_proteins_per_save_chunk: int = 4_000,
    max_protein_len: int = DEFAULT_MAX_PROTEIN_LEN,
    overwrite: bool = False,
) -> tuple[Path, dict]:
    """
    Build or load the frozen weighted-chunk manifest for `plm_tag` in
    `<base_dir>/chunks/<plm_tag>/`:
      - Sorts proteins by `(len(seq), seq, id)` so sequences within each chunk have
        nearly identical lengths AND duplicate sequences sit in the same chunk.
      - Partitions into chunks where `weight = n_proteins * len_of_longest_protein <= save_chunk_weight`
        and `n_proteins <= max_proteins_per_save_chunk`.
    """
    chunks_dir = base_dir / "chunks" / plm_tag
    chunks_dir.mkdir(parents=True, exist_ok=True)
    plan_json = chunks_dir / "chunks_plan.json"
    manifest_pq = chunks_dir / "chunks_manifest.parquet"

    if plan_json.is_file() and manifest_pq.is_file() and not overwrite:
        plan = json.loads(plan_json.read_text(encoding="utf-8"))
        if (
            int(plan.get("save_chunk_weight", -1)) == int(save_chunk_weight)
            and int(plan.get("max_proteins_per_save_chunk", -1)) == int(max_proteins_per_save_chunk)
            and int(plan.get("max_protein_len", -1)) == int(max_protein_len)
        ):
            return chunks_dir, plan
        print(
            f"[re-plan] Chunk weight config changed ({plan.get('save_chunk_weight')} -> {save_chunk_weight}); "
            f"Verify no conflicting partial chunks exist ...",
            flush=True,
        )

    t0 = time.time()
    wanted_ids = load_split_protein_ids(split_dir)
    records = read_and_prepare_fasta(
        fasta_path=fasta_path,
        protein_ids=wanted_ids,
        max_protein_len=max_protein_len,
    )
    # Sort ascending by sequence length, then sequence string (groups duplicates together), then ID
    records.sort(key=lambda r: (len(r[1]), r[1], r[0]))

    grouped = partition_by_max_len_weight(
        records,
        max_weight=save_chunk_weight,
        len_fn=lambda r: len(r[1]),
        max_items_per_chunk=max_proteins_per_save_chunk,
    )

    manifest_rows_id: list[str] = []
    manifest_rows_seq: list[str] = []
    manifest_rows_len: list[int] = []
    manifest_rows_cid: list[int] = []
    chunk_summaries: list[dict] = []

    for c_idx, grp in enumerate(grouped):
        lens = [len(seq) for _, seq in grp]
        min_l = int(min(lens))
        max_l = int(max(lens))
        n_p = len(grp)
        weight = int(n_p * max_l)
        n_unique = len({seq for _, seq in grp})
        chunk_summaries.append(
            {
                "chunk_idx": c_idx,
                "chunk_name": f"chunk_{c_idx:04d}",
                "n_proteins": n_p,
                "n_unique_seqs": n_unique,
                "min_len": min_l,
                "max_len": max_l,
                "sum_residues": int(sum(lens)),
                "chunk_weight": weight,
            }
        )
        for pid, seq in grp:
            manifest_rows_id.append(pid)
            manifest_rows_seq.append(seq)
            manifest_rows_len.append(len(seq))
            manifest_rows_cid.append(c_idx)

    df_manifest = pl.DataFrame(
        {
            "chunk_idx": pl.Series("chunk_idx", manifest_rows_cid, dtype=pl.Int32),
            "id": pl.Series("id", manifest_rows_id, dtype=pl.String),
            "seq_len": pl.Series("seq_len", manifest_rows_len, dtype=pl.Int32),
            "seq": pl.Series("seq", manifest_rows_seq, dtype=pl.String),
        }
    )
    tmp_pq = chunks_dir / f".chunks_manifest.{os.getpid()}.tmp.parquet"
    df_manifest.write_parquet(tmp_pq)
    os.replace(tmp_pq, manifest_pq)

    weights = [c["chunk_weight"] for c in chunk_summaries]
    counts = [c["n_proteins"] for c in chunk_summaries]
    plan = {
        "plm_tag": plm_tag,
        "split_dir": str(split_dir.resolve()),
        "fasta_path": str(fasta_path.resolve()),
        "max_protein_len": int(max_protein_len),
        "save_chunk_weight": int(save_chunk_weight),
        "max_proteins_per_save_chunk": int(max_proteins_per_save_chunk),
        "total_requested_split_ids": len(wanted_ids),
        "total_matched_proteins": len(records),
        "total_unique_sequences": len(set(manifest_rows_seq)),
        "total_residues": int(sum(manifest_rows_len)),
        "n_chunks": len(chunk_summaries),
        "min_proteins_per_chunk": int(min(counts)),
        "mean_proteins_per_chunk": round(float(np.mean(counts)), 1),
        "max_proteins_per_chunk": int(max(counts)),
        "min_chunk_weight": int(min(weights)),
        "mean_chunk_weight": round(float(np.mean(weights)), 1),
        "max_chunk_weight": int(max(weights)),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "prep_elapsed_sec": round(time.time() - t0, 2),
        "chunks": chunk_summaries,
    }
    tmp_json = chunks_dir / f".chunks_plan.{os.getpid()}.tmp.json"
    tmp_json.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    os.replace(tmp_json, plan_json)

    print(
        f"[plan] Prepared {len(chunk_summaries)} weighted chunks for '{plm_tag}' "
        f"({len(records):,} proteins, {plan['total_unique_sequences']:,} unique seqs, "
        f"save_chunk_weight={save_chunk_weight:,}, proteins/chunk={min(counts):,}..{max(counts):,}, "
        f"mean={plan['mean_proteins_per_chunk']:,.0f}) -> {chunks_dir}",
        flush=True,
    )
    return chunks_dir, plan


def _write_atomic_pooling_parquet(
    out_path: Path,
    ids: list[str],
    pooling: str,
    mat: np.ndarray,
) -> None:
    mat_f32 = np.ascontiguousarray(mat, dtype=np.float32)
    if not np.isfinite(mat_f32).all():
        raise ValueError(f"Non-finite values found in {out_path.name}")
    hidden_dim = int(mat_f32.shape[1])
    df = pl.DataFrame(
        {
            "id": pl.Series("id", ids, dtype=pl.String),
            pooling: pl.Series(pooling, mat_f32, dtype=pl.Array(pl.Float32, hidden_dim)),
        }
    )
    tmp_p = out_path.parent / f".{out_path.name}.{socket.gethostname()}.{os.getpid()}.tmp"
    df.write_parquet(tmp_p)
    os.replace(tmp_p, out_path)


def _worker_process_loop(
    worker_rank: int,
    model_name_or_tag: str,
    models_dir: Path,
    chunks_dir: Path,
    poolings: tuple[str, ...],
    forward_chunk_weight: int,
    threads_per_worker: int,
    checkpoint_interval_sec: float = 3600.0,
) -> dict:
    """Single CPU worker loop claiming and saving disjoint chunks until none remain."""
    os.environ["OMP_NUM_THREADS"] = str(threads_per_worker)
    os.environ["MKL_NUM_THREADS"] = str(threads_per_worker)
    os.environ["OPENBLAS_NUM_THREADS"] = str(threads_per_worker)
    os.environ["NUMEXPR_NUM_THREADS"] = str(threads_per_worker)
    os.environ["POLARS_MAX_THREADS"] = str(max(1, min(4, threads_per_worker)))

    host = socket.gethostname()
    slurm_job = os.environ.get("SLURM_JOB_ID", "local")
    worker_tag = f"{host}_job{slurm_job}_w{worker_rank}_pid{os.getpid()}"

    plan = json.loads((chunks_dir / "chunks_plan.json").read_text(encoding="utf-8"))
    n_chunks = int(plan["n_chunks"])
    manifest_pq = chunks_dir / "chunks_manifest.parquet"

    # Quick pre-check before loading the PLM into RAM
    has_pending = any(
        not is_chunk_complete(chunks_dir, idx, poolings) for idx in range(n_chunks)
    )
    if not has_pending:
        return {"worker_tag": worker_tag, "chunks_processed": 0, "proteins_processed": 0}

    plm = load_cpu_plm(
        model_name_or_tag=model_name_or_tag,
        models_dir=models_dir,
        n_threads=threads_per_worker,
        local_files_only=True,
    )

    chunks_done = 0
    last_save = [time.time()]
    proteins_done = 0
    residues_done = 0
    t_worker_start = time.time()

    try:
        for chunk_idx in range(n_chunks):
            if is_chunk_complete(chunks_dir, chunk_idx, poolings):
                continue
            claim_dir = try_claim_chunk(chunks_dir, chunk_idx, worker_tag=worker_tag)
            if claim_dir is None:
                continue

            try:
                if is_chunk_complete(chunks_dir, chunk_idx, poolings):
                    continue
                t_c0 = time.time()
                sub_df = (
                    pl.scan_parquet(manifest_pq)
                    .filter(pl.col("chunk_idx") == chunk_idx)
                    .select(["id", "seq", "seq_len"])
                    .collect()
                )
                ids = sub_df["id"].to_list()
                seqs = sub_df["seq"].to_list()
                lens = sub_df["seq_len"].to_list()
                min_l = int(min(lens))
                max_l = int(max(lens))
                sum_res = int(sum(lens))
                c_weight = len(ids) * max_l

                partial_path = _chunk_prefix(chunks_dir, chunk_idx)
                partial_path = partial_path.parent / f"{partial_path.name}.partial.parquet"
                resumed = load_partial_checkpoint(partial_path, poolings)
                if resumed:
                    print(
                        f"[{worker_tag}] chunk_{chunk_idx:04d}: resuming from partial checkpoint "
                        f"({len(resumed):,} unique seqs already embedded)",
                        flush=True,
                    )
                last_save[0] = time.time()

                def _should_checkpoint() -> bool:
                    heartbeat_claim(claim_dir)
                    return (time.time() - last_save[0]) >= checkpoint_interval_sec

                def _checkpoint(res: dict[str, dict[str, np.ndarray]]) -> None:
                    save_partial_checkpoint(partial_path, res, poolings)
                    last_save[0] = time.time()
                    print(
                        f"[{worker_tag}] chunk_{chunk_idx:04d}: time-based partial checkpoint "
                        f"({len(res):,} unique seqs saved after >={checkpoint_interval_sec:.0f}s without a save)",
                        flush=True,
                    )

                pooled = plm.embed_sequences(
                    seqs=seqs,
                    poolings=poolings,
                    max_tokens_per_batch=forward_chunk_weight,
                    show_progress=False,
                    batch_weight_mode="max_len_product",
                    precomputed=resumed,
                    should_checkpoint=_should_checkpoint,
                    checkpoint_cb=_checkpoint,
                )

                pref = _chunk_prefix(chunks_dir, chunk_idx)
                for p in poolings:
                    out_pq = pref.parent / f"{pref.name}.{p}.parquet"
                    _write_atomic_pooling_parquet(out_pq, ids=ids, pooling=p, mat=pooled[p])

                elapsed_c = time.time() - t_c0
                done_meta = {
                    "chunk_idx": chunk_idx,
                    "chunk_name": pref.name,
                    "n_proteins": len(ids),
                    "min_len": min_l,
                    "max_len": max_l,
                    "sum_residues": sum_res,
                    "chunk_weight": c_weight,
                    "forward_chunk_weight": forward_chunk_weight,
                    "poolings": list(poolings),
                    "elapsed_sec": round(elapsed_c, 3),
                    "proteins_per_sec": round(len(ids) / max(elapsed_c, 1e-6), 2),
                    "residues_per_sec": round(sum_res / max(elapsed_c, 1e-6), 1),
                    "worker_tag": worker_tag,
                    "threads_per_worker": threads_per_worker,
                    "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                }
                done_path = pref.parent / f"{pref.name}.done.json"
                tmp_done = pref.parent / f".{pref.name}.done.{os.getpid()}.tmp.json"
                tmp_done.write_text(json.dumps(done_meta, indent=2), encoding="utf-8")
                os.replace(tmp_done, done_path)
                partial_path.unlink(missing_ok=True)
                last_save[0] = time.time()

                chunks_done += 1
                proteins_done += len(ids)
                residues_done += sum_res
                n_global_done = sum(
                    1 for k in range(n_chunks) if is_chunk_complete(chunks_dir, k, poolings)
                )
                print(
                    f"[{worker_tag}] Saved {pref.name} ({n_global_done}/{n_chunks}) | "
                    f"n={len(ids):,} len={min_l}..{max_l} weight={c_weight:,} | "
                    f"{elapsed_c:.1f}s ({done_meta['proteins_per_sec']:.1f} prot/s, "
                    f"{done_meta['residues_per_sec']:.0f} aa/s)",
                    flush=True,
                )
            finally:
                release_claim(claim_dir)
    finally:
        del plm
        gc.collect()

    return {
        "worker_tag": worker_tag,
        "chunks_processed": chunks_done,
        "proteins_processed": proteins_done,
        "residues_processed": residues_done,
        "elapsed_sec": round(time.time() - t_worker_start, 2),
    }


def merge_completed_chunks(
    base_dir: Path,
    plm_tag: str,
    poolings: Sequence[str] = DEFAULT_RECALC_POOLINGS,
    overwrite: bool = False,
) -> dict[str, Path]:
    """
    Once 100% of chunks in `<base_dir>/chunks/<plm_tag>/` are complete, concatenate
    them per pooling (sorted deterministically by `id`) into separate top-level files:
      - `<base_dir>/<plm_tag>.parti.parquet`
      - `<base_dir>/<plm_tag>.std.parquet`
      - `<base_dir>/<plm_tag>.max.parquet`
    """
    chunks_dir = base_dir / "chunks" / plm_tag
    plan = json.loads((chunks_dir / "chunks_plan.json").read_text(encoding="utf-8"))
    n_chunks = int(plan["n_chunks"])
    expected_rows = int(plan["total_matched_proteins"])

    incomplete = [
        idx for idx in range(n_chunks) if not is_chunk_complete(chunks_dir, idx, poolings)
    ]
    if incomplete:
        raise RuntimeError(
            f"Cannot merge '{plm_tag}': {len(incomplete)}/{n_chunks} chunk(s) still incomplete "
            f"(first incomplete: chunk_{incomplete[0]:04d})."
        )

    merge_lock = try_claim_chunk(chunks_dir, 999999, worker_tag="final_merger", stale_sec=1800)
    if merge_lock is None:
        print(f"[merge] Another worker is currently merging '{plm_tag}'; skipping duplicate merge.", flush=True)
        return {}

    written: dict[str, Path] = {}
    try:
        for p in poolings:
            out_pq = base_dir / f"{plm_tag}.{p}.parquet"
            if out_pq.is_file() and not overwrite:
                n_existing = pl.scan_parquet(out_pq).select(pl.len()).collect().item()
                if n_existing == expected_rows:
                    print(f"[merge-skip] {out_pq} already complete ({n_existing:,} rows).", flush=True)
                    written[p] = out_pq
                    continue

            t0 = time.time()
            chunk_files = [
                chunks_dir / f"chunk_{idx:04d}.{p}.parquet" for idx in range(n_chunks)
            ]
            df_merged = (
                pl.concat([pl.scan_parquet(cf) for cf in chunk_files], how="vertical")
                .collect()
                .unique(subset=["id"], keep="first")
                .sort("id")
            )
            if df_merged.height != expected_rows:
                raise RuntimeError(
                    f"Merged {out_pq.name} has {df_merged.height:,} rows, expected {expected_rows:,}!"
                )
            nulls = int(df_merged[p].null_count())
            if nulls != 0:
                raise RuntimeError(f"Merged {out_pq.name} contains {nulls} nulls!")

            tmp_out = base_dir / f".{out_pq.name}.{socket.gethostname()}.{os.getpid()}.tmp"
            df_merged.write_parquet(tmp_out)
            os.replace(tmp_out, out_pq)
            sz_mb = out_pq.stat().st_size / (1024 ** 2)
            print(
                f"[merged] {out_pq} ({df_merged.height:,} rows, schema={dict(df_merged.schema)}, "
                f"{sz_mb:.1f} MB in {time.time() - t0:.1f}s)",
                flush=True,
            )
            written[p] = out_pq
    finally:
        release_claim(merge_lock)

    return written


def run_job_workers(
    base_dir: Path,
    model_name_or_tag: str,
    models_dir: Path,
    poolings: Sequence[str],
    forward_chunk_weight: int,
    workers_per_job: int,
    threads_per_worker: int,
    auto_merge: bool = True,
    checkpoint_interval_sec: float = 3600.0,
) -> None:
    spec = resolve_plm_spec(model_name_or_tag)
    chunks_dir = base_dir / "chunks" / spec.plm_tag
    if not (chunks_dir / "chunks_plan.json").is_file():
        raise FileNotFoundError(
            f"Missing {chunks_dir / 'chunks_plan.json'}. Run `--prepare-only` first."
        )

    print(
        f"[job-start] Host={socket.gethostname()} | SlurmJob={os.environ.get('SLURM_JOB_ID', 'local')} | "
        f"Model={spec.plm_tag} | workers={workers_per_job} x threads={threads_per_worker} | "
        f"forward_chunk_weight={forward_chunk_weight:,}",
        flush=True,
    )

    if workers_per_job <= 1:
        res = _worker_process_loop(
            worker_rank=0,
            model_name_or_tag=spec.plm_tag,
            models_dir=models_dir,
            chunks_dir=chunks_dir,
            poolings=tuple(poolings),
            forward_chunk_weight=forward_chunk_weight,
            threads_per_worker=threads_per_worker,
            checkpoint_interval_sec=checkpoint_interval_sec,
        )
        print(f"[job-summary] {res}", flush=True)
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=workers_per_job) as pool:
            async_results = [
                pool.apply_async(
                    _worker_process_loop,
                    args=(
                        rank,
                        spec.plm_tag,
                        models_dir,
                        chunks_dir,
                        tuple(poolings),
                        forward_chunk_weight,
                        threads_per_worker,
                        checkpoint_interval_sec,
                    ),
                )
                for rank in range(workers_per_job)
            ]
            summaries = [ar.get() for ar in async_results]
        print(f"[job-summary] {json.dumps(summaries)}", flush=True)

    if auto_merge:
        plan = json.loads((chunks_dir / "chunks_plan.json").read_text(encoding="utf-8"))
        n_chunks = int(plan["n_chunks"])
        if all(is_chunk_complete(chunks_dir, k, poolings) for k in range(n_chunks)):
            print(f"[all-chunks-done] All {n_chunks} chunks finished! Merging final Parquets ...", flush=True)
            merge_completed_chunks(base_dir=base_dir, plm_tag=spec.plm_tag, poolings=poolings)


# ==============================================================================
# Empirical Chunk-Weight & Intra-Node Topology Benchmark
# ==============================================================================


def _build_stratified_benchmark_sample(
    split_dir: Path,
    fasta_path: Path,
    n_sample: int = 320,
    max_protein_len: int = DEFAULT_MAX_PROTEIN_LEN,
) -> list[tuple[str, str]]:
    """
    Deterministically select `n_sample` real split proteins stratified across the
    full length distribution (quantiles 0%..100%) so the benchmark's mean length
    and `O(L^2)` attention profile accurately mirror all 156,976 split proteins.
    """
    wanted_ids = load_split_protein_ids(split_dir)
    records = read_and_prepare_fasta(
        fasta_path=fasta_path,
        protein_ids=wanted_ids,
        max_protein_len=max_protein_len,
    )
    records.sort(key=lambda r: (len(r[1]), r[0]))
    idx = np.linspace(0, len(records) - 1, num=min(n_sample, len(records)), dtype=np.int64)
    return [records[int(i)] for i in idx]


def _detect_cpu_model_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines():
            if "model name" in line.lower():
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return "unknown"


def run_chunk_weight_benchmark(
    split_dir: Path,
    fasta_path: Path,
    base_dir: Path,
    model_name_or_tag: str = "esm2_150",
    models_dir: Path = DEFAULT_MODELS_DIR,
    poolings: Sequence[str] = DEFAULT_RECALC_POOLINGS,
    n_sample: int = 320,
    forward_weights: Sequence[int] = (1_800, 3_600, 7_200, 14_400, 28_800, 57_600),
    layouts: Sequence[str] | None = None,
    label: str | None = None,
) -> Path:
    """
    Benchmark on the current CPU compute node:
      1. Forward chunk weight sweep (`weight = n_proteins * len_of_longest_protein`)
         measuring `proteins/sec`, `residues/sec`, and batch count.
      2. Intra-node `workers x threads` layout + save-chunk disk checkpoint throughput
         using the fastest forward chunk weight.
    Writes structured results to `<base_dir>/benchmarks/benchmark_<label>.json`.
    """
    spec = resolve_plm_spec(model_name_or_tag)
    slurm_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 8))
    # NPAD nodes have ThreadsPerCore=2 (SMT); physical cores in allocation = slurm_cpus // 2
    phys_cores = max(1, slurm_cpus // 2)
    host = socket.gethostname()
    part = os.environ.get("SLURM_JOB_PARTITION", "local")
    cpu_model = _detect_cpu_model_name()
    bench_label = label or f"{part}_{host}_cpus{slurm_cpus}"

    print("=" * 78, flush=True)
    print(f"Proteo-PRISM CPU Chunk-Weight Benchmark — {spec.plm_tag}", flush=True)
    print(f"  Partition / Host : {part} / {host}", flush=True)
    print(f"  CPU Model        : {cpu_model}", flush=True)
    print(f"  Slurm CPUs       : {slurm_cpus} logical (~{phys_cores} physical cores @ SMT=2)", flush=True)
    print(f"  Poolings         : {list(poolings)}", flush=True)
    print("=" * 78, flush=True)

    sample_records = _build_stratified_benchmark_sample(
        split_dir=split_dir,
        fasta_path=fasta_path,
        n_sample=n_sample,
    )
    seqs = [s for _, s in sample_records]
    total_res = sum(len(s) for s in seqs)
    print(
        f"[sample] {len(seqs)} stratified split proteins | total_residues={total_res:,} | "
        f"mean_len={total_res / len(seqs):.1f} aa | range={len(seqs[0])}..{len(seqs[-1])} aa",
        flush=True,
    )

    # Stage 1: Sweep forward chunk weights `n_proteins * len_of_longest_protein`
    # using 1 process with `min(8, phys_cores)` physical threads so comparison is apples-to-apples
    sweep_threads = min(8, phys_cores)
    os.environ["OMP_NUM_THREADS"] = str(sweep_threads)
    os.environ["MKL_NUM_THREADS"] = str(sweep_threads)
    plm = load_cpu_plm(
        model_name_or_tag=spec.plm_tag,
        models_dir=models_dir,
        n_threads=sweep_threads,
        local_files_only=True,
    )
    # Warmup 2 short sequences so JIT/MKL one-time init does not skew the first weight
    _ = plm.embed_sequences(seqs[:4], poolings=poolings, max_tokens_per_batch=1800, show_progress=False)

    fwd_results: list[dict] = []
    print(f"\n--- Stage 1: Forward Chunk Weight Sweep (1 worker x {sweep_threads} threads) ---", flush=True)
    for w_fwd in forward_weights:
        batches = partition_by_max_len_weight(seqs, max_weight=int(w_fwd), len_fn=len)
        padded_slots = sum(len(b) * max(len(x) for x in b) for b in batches)
        pad_overhead_pct = 100.0 * (padded_slots - total_res) / max(1, total_res)

        t0 = time.perf_counter()
        _ = plm.embed_sequences(
            seqs=seqs,
            poolings=poolings,
            max_tokens_per_batch=int(w_fwd),
            show_progress=False,
            batch_weight_mode="max_len_product",
        )
        dt = time.perf_counter() - t0
        res_per_sec = total_res / dt
        prot_per_sec = len(seqs) / dt
        rec = {
            "forward_chunk_weight": int(w_fwd),
            "n_batches": len(batches),
            "padding_overhead_pct": round(pad_overhead_pct, 2),
            "elapsed_sec": round(dt, 3),
            "proteins_per_sec": round(prot_per_sec, 2),
            "residues_per_sec": round(res_per_sec, 1),
        }
        fwd_results.append(rec)
        print(
            f"  weight={w_fwd:>7,} | batches={len(batches):>3} | pad={pad_overhead_pct:5.1f}% | "
            f"time={dt:6.2f}s | {prot_per_sec:6.2f} prot/s | {res_per_sec:8.1f} aa/s",
            flush=True,
        )

    del plm
    gc.collect()

    best_fwd = max(fwd_results, key=lambda r: r["residues_per_sec"])
    best_w_fwd = int(best_fwd["forward_chunk_weight"])
    print(
        f"  --> Best forward_chunk_weight = {best_w_fwd:,} "
        f"({best_fwd['residues_per_sec']:.1f} aa/s, {best_fwd['proteins_per_sec']:.2f} prot/s)",
        flush=True,
    )

    # Stage 2: Intra-node process x thread topology + disk chunk write benchmark
    if not layouts:
        cand_layouts: list[tuple[int, int]] = []
        for w_cnt in (1, 2, 4, 8):
            if w_cnt <= phys_cores and phys_cores % w_cnt == 0:
                cand_layouts.append((w_cnt, phys_cores // w_cnt))
        # Also test using all logical threads for 1 or 2 workers to verify SMT impact
        if slurm_cpus > phys_cores:
            cand_layouts.append((2 if phys_cores >= 8 else 1, slurm_cpus // (2 if phys_cores >= 8 else 1)))
        parsed_layouts = list(dict.fromkeys(cand_layouts))
    else:
        parsed_layouts = []
        for spec_str in layouts:
            w_s, t_s = spec_str.lower().split("x")
            parsed_layouts.append((int(w_s), int(t_s)))

    layout_results: list[dict] = []
    print(
        f"\n--- Stage 2: Node Worker x Thread Layout + Parquet Chunk Save (W_fwd={best_w_fwd:,}) ---",
        flush=True,
    )
    # Partition the sample into 8 mini save-chunks (`n_proteins * max_len <= 45,000`) so up to 8 workers pull chunks
    mini_save_weight = max(18_000, int((total_res * 1.15) / 8))
    for n_workers, n_thr in parsed_layouts:
        with tempfile.TemporaryDirectory(dir=str(base_dir)) as tmp_bdir:
            tmp_base = Path(tmp_bdir)
            tmp_chunks_dir = tmp_base / "chunks" / spec.plm_tag
            tmp_chunks_dir.mkdir(parents=True, exist_ok=True)
            grouped = partition_by_max_len_weight(
                sample_records,
                max_weight=mini_save_weight,
                len_fn=lambda r: len(r[1]),
            )
            m_cid, m_id, m_len, m_seq = [], [], [], []
            for c_i, grp in enumerate(grouped):
                for pid, s in grp:
                    m_cid.append(c_i)
                    m_id.append(pid)
                    m_len.append(len(s))
                    m_seq.append(s)
            pl.DataFrame(
                {
                    "chunk_idx": pl.Series("chunk_idx", m_cid, dtype=pl.Int32),
                    "id": pl.Series("id", m_id, dtype=pl.String),
                    "seq_len": pl.Series("seq_len", m_len, dtype=pl.Int32),
                    "seq": pl.Series("seq", m_seq, dtype=pl.String),
                }
            ).write_parquet(tmp_chunks_dir / "chunks_manifest.parquet")
            (tmp_chunks_dir / "chunks_plan.json").write_text(
                json.dumps(
                    {
                        "plm_tag": spec.plm_tag,
                        "n_chunks": len(grouped),
                        "total_matched_proteins": len(sample_records),
                    }
                ),
                encoding="utf-8",
            )

            t0 = time.perf_counter()
            run_job_workers(
                base_dir=tmp_base,
                model_name_or_tag=spec.plm_tag,
                models_dir=models_dir,
                poolings=poolings,
                forward_chunk_weight=best_w_fwd,
                workers_per_job=n_workers,
                threads_per_worker=n_thr,
                auto_merge=True,
            )
            dt = time.perf_counter() - t0
            res_per_sec = total_res / dt
            prot_per_sec = len(sample_records) / dt
            est_1node_hours = (71_820_719.0 / res_per_sec) / 3600.0
            rec = {
                "layout": f"{n_workers}x{n_thr}",
                "workers_per_job": n_workers,
                "threads_per_worker": n_thr,
                "n_save_chunks": len(grouped),
                "elapsed_sec": round(dt, 3),
                "proteins_per_sec": round(prot_per_sec, 2),
                "residues_per_sec": round(res_per_sec, 1),
                "projected_full_157k_hours_1job": round(est_1node_hours, 2),
                "projected_full_157k_mins_6jobs": round((est_1node_hours * 60.0) / 6.0, 1),
            }
            layout_results.append(rec)
            print(
                f"  layout={n_workers}w x {n_thr:<2}t | time={dt:6.2f}s | "
                f"{prot_per_sec:6.2f} prot/s | {res_per_sec:8.1f} aa/s | "
                f"est full 157k: {est_1node_hours:.2f}h (1 job) / {rec['projected_full_157k_mins_6jobs']:.1f}m (6 jobs)",
                flush=True,
            )

    best_layout = max(layout_results, key=lambda r: r["residues_per_sec"])
    bench_dir = base_dir / "benchmarks"
    bench_dir.mkdir(parents=True, exist_ok=True)
    out_json = bench_dir / f"benchmark_{spec.plm_tag}_{bench_label}.json"
    report = {
        "plm_tag": spec.plm_tag,
        "partition": part,
        "host": host,
        "cpu_model": cpu_model,
        "slurm_cpus": slurm_cpus,
        "physical_cores_est": phys_cores,
        "n_sample_proteins": len(sample_records),
        "sample_total_residues": total_res,
        "poolings": list(poolings),
        "forward_weight_sweep": fwd_results,
        "best_forward_chunk_weight": best_w_fwd,
        "layout_sweep": layout_results,
        "best_layout": best_layout,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[benchmark-saved] {out_json}", flush=True)
    return out_json


def _validate_cpu_only_partition(partition: str) -> None:
    low = partition.strip().lower()
    for bad_tok in FORBIDDEN_PARTITION_TOKENS:
        if bad_tok in low:
            raise ValueError(
                f"Refusing partition '{partition}': GPU/FPGA/3TB partitions are forbidden for CPU recalculation!"
            )


def submit_slurm_recalc_workers(
    base_dir: Path,
    split_dir: Path,
    fasta_path: Path,
    model_name_or_tag: str,
    models_dir: Path,
    poolings: Sequence[str],
    save_chunk_weight: int,
    max_proteins_per_save_chunk: int,
    forward_chunk_weight: int,
    partition: str,
    n_jobs: int,
    cpus_per_job: int,
    mem_per_job: str,
    time_limit: str,
    workers_per_job: int,
    threads_per_worker: int,
    python_bin: Path,
    checkpoint_interval_sec: float = 3600.0,
) -> list[str]:
    """Prepare the frozen chunk plan once and submit `n_jobs` CPU-only Slurm workers."""
    _validate_cpu_only_partition(partition)
    spec = resolve_plm_spec(model_name_or_tag)
    prepare_weighted_chunks(
        split_dir=split_dir,
        fasta_path=fasta_path,
        base_dir=base_dir,
        plm_tag=spec.plm_tag,
        save_chunk_weight=save_chunk_weight,
        max_proteins_per_save_chunk=max_proteins_per_save_chunk,
    )

    (PROJECT_ROOT / "logs").mkdir(parents=True, exist_ok=True)
    job_ids: list[str] = []
    script_path = Path(__file__).resolve()

    for j_idx in range(n_jobs):
        job_name = f"pprism_recalc_{spec.plm_tag}_{j_idx:02d}"
        sbatch_cmd = [
            "sbatch",
            f"--job-name={job_name}",
            f"--partition={partition}",
            f"--cpus-per-task={cpus_per_job}",
            f"--mem={mem_per_job}",
            f"--time={time_limit}",
            "--output=logs/%x_%j.out",
            str(DEFAULT_CPU_SLURM_TEMPLATE),
            str(python_bin),
            "-u",
            str(script_path),
            "--run-worker",
            "--model",
            spec.plm_tag,
            "--base-dir",
            str(base_dir),
            "--models-dir",
            str(models_dir),
            "--poolings",
            *poolings,
            "--forward-chunk-weight",
            str(forward_chunk_weight),
            "--workers-per-job",
            str(workers_per_job),
            "--threads-per-worker",
            str(threads_per_worker),
            "--checkpoint-interval-sec",
            str(checkpoint_interval_sec),
        ]
        res = subprocess.run(
            sbatch_cmd,
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
            timeout=30,
        )
        out = res.stdout.strip()
        print(f"  [slurm {j_idx + 1}/{n_jobs}] ({partition}, {cpus_per_job} CPUs, {mem_per_job}) -> {out}", flush=True)
        for tok in out.split():
            if tok.isdigit():
                job_ids.append(tok)
    return job_ids


def print_recalc_status(base_dir: Path, plm_tag: str, poolings: Sequence[str]) -> None:
    chunks_dir = base_dir / "chunks" / plm_tag
    plan_json = chunks_dir / "chunks_plan.json"
    if not plan_json.is_file():
        print(f"[status] No chunk plan found at {plan_json}")
        return
    plan = json.loads(plan_json.read_text(encoding="utf-8"))
    n_chunks = int(plan["n_chunks"])
    total_prots = int(plan["total_matched_proteins"])

    done_chunks = 0
    done_prots = 0
    claimed_chunks = 0
    for c_info in plan["chunks"]:
        idx = int(c_info["chunk_idx"])
        if is_chunk_complete(chunks_dir, idx, poolings):
            done_chunks += 1
            done_prots += int(c_info["n_proteins"])
        elif (chunks_dir / f"chunk_{idx:04d}.claim").is_dir():
            claimed_chunks += 1

    pct = 100.0 * done_prots / max(1, total_prots)
    merged_status = {
        p: (base_dir / f"{plm_tag}.{p}.parquet").is_file() for p in poolings
    }
    print(
        f"[status {plm_tag}] chunks={done_chunks}/{n_chunks} (in_flight={claimed_chunks}) | "
        f"proteins={done_prots:,}/{total_prots:,} ({pct:.1f}%) | merged={merged_status}",
        flush=True,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chunked CPU PLM embedding recalculation & chunk-weight benchmark for Proteo-PRISM.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--benchmark", action="store_true", help="Run chunk-weight & intra-node topology benchmark on current CPU node")
    mode.add_argument("--prepare-only", action="store_true", help="Prepare frozen weighted-chunk manifest in <base-dir>/chunks/<plm>/")
    mode.add_argument("--run-worker", action="store_true", help="Run multi-process CPU chunk workers on current node")
    mode.add_argument("--merge-only", action="store_true", help="Merge completed per-chunk Parquets into <base-dir>/<plm>.<pooling>.parquet")
    mode.add_argument("--slurm-launch", action="store_true", help="Prepare chunks and submit parallel CPU-only Slurm worker jobs")
    mode.add_argument("--status", action="store_true", help="Print live chunk completion status for --model")

    parser.add_argument("--model", type=str, default="esm2_150", help="PLM tag (`esm2_150`, `esm2_650`, `ankh2_large`)")
    parser.add_argument("--split-dir", type=Path, default=DEFAULT_SPLIT_DIR, help="Split directory containing train_ids.txt + test_ids.txt / protein_splits.parquet")
    parser.add_argument("--fasta", type=Path, default=DEFAULT_FASTA_PATH, help="Source Swiss-Prot FASTA (.fasta or .fasta.gz)")
    parser.add_argument("--base-dir", type=Path, default=DEFAULT_BASE_DIR, help="Base output directory (`data/pddb2_recalc`)")
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR, help="Local PLM checkpoints directory (`data/plm_models`)")
    parser.add_argument("--poolings", nargs="+", choices=sorted(POOLERS.keys()), default=list(DEFAULT_RECALC_POOLINGS), help="Poolings to compute and save in separate files")
    parser.add_argument("--max-protein-len", type=int, default=DEFAULT_MAX_PROTEIN_LEN)

    # Chunk weights (`weight = n_proteins * len_of_longest_protein`)
    parser.add_argument("--save-chunk-weight", type=int, default=1_800_000, help="Disk checkpoint chunk weight (`n_proteins * len_of_longest_protein`)")
    parser.add_argument("--max-proteins-per-save-chunk", type=int, default=4_000, help="Maximum proteins per saved chunk (guarantees saving every few thousand proteins even for short peptides)")
    parser.add_argument("--forward-chunk-weight", type=int, default=14_400, help="PyTorch CPU forward batch weight (`n_proteins * len_of_longest_protein`)")

    # Worker & Slurm CPU options
    parser.add_argument("--checkpoint-interval-sec", type=float, default=3600.0, help="Time-based safety save: if no chunk/partial save happened for this many seconds, persist partial progress of the current chunk (so very long proteins never lose more than ~1h)")
    parser.add_argument("--workers-per-job", type=int, default=4, help="Independent Python PLM worker processes inside one Slurm CPU job")
    parser.add_argument("--threads-per-worker", type=int, default=8, help="PyTorch CPU threads per worker process")
    parser.add_argument("--partition", type=str, default="amd-512", help="CPU-only Slurm partition (GPU and 3TB partitions are strictly rejected)")
    parser.add_argument("--slurm-jobs", type=int, default=6, help="Number of parallel CPU Slurm jobs to submit (keep <= 7 so user MaxJobsPU=10 leaves slots for GPU training)")
    parser.add_argument("--cpus-per-job", type=int, default=64, help="Logical Slurm CPUs per job (`64` logical = `32` physical cores on SMT=2)")
    parser.add_argument("--mem-per-job", type=str, default="64G", help="RAM per Slurm CPU job")
    parser.add_argument("--time-limit", type=str, default="06:00:00", help="Walltime per Slurm CPU job")
    parser.add_argument("--python-bin", type=Path, default=Path(sys.executable), help="Python binary used by Slurm CPU workers")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing chunk plan or merged Parquets")

    # Benchmark tuning options
    parser.add_argument("--benchmark-sample-size", type=int, default=320, help="Number of stratified split proteins for --benchmark")
    parser.add_argument("--benchmark-forward-weights", type=int, nargs="+", default=[1_800, 3_600, 7_200, 14_400, 28_800, 57_600])
    parser.add_argument("--benchmark-layouts", type=str, nargs="*", default=None, help="Optional worker x thread layouts like `1x16 2x8 4x4`")
    parser.add_argument("--benchmark-label", type=str, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    spec = resolve_plm_spec(args.model)

    if args.status:
        print_recalc_status(args.base_dir, spec.plm_tag, args.poolings)
        return

    if args.benchmark:
        run_chunk_weight_benchmark(
            split_dir=args.split_dir,
            fasta_path=args.fasta,
            base_dir=args.base_dir,
            model_name_or_tag=spec.plm_tag,
            models_dir=args.models_dir,
            poolings=args.poolings,
            n_sample=args.benchmark_sample_size,
            forward_weights=args.benchmark_forward_weights,
            layouts=args.benchmark_layouts,
            label=args.benchmark_label,
        )
        return

    if args.prepare_only:
        prepare_weighted_chunks(
            split_dir=args.split_dir,
            fasta_path=args.fasta,
            base_dir=args.base_dir,
            plm_tag=spec.plm_tag,
            save_chunk_weight=args.save_chunk_weight,
            max_proteins_per_save_chunk=args.max_proteins_per_save_chunk,
            max_protein_len=args.max_protein_len,
            overwrite=args.overwrite,
        )
        return

    if args.run_worker:
        run_job_workers(
            base_dir=args.base_dir,
            model_name_or_tag=spec.plm_tag,
            models_dir=args.models_dir,
            poolings=args.poolings,
            forward_chunk_weight=args.forward_chunk_weight,
            workers_per_job=args.workers_per_job,
            threads_per_worker=args.threads_per_worker,
            auto_merge=True,
            checkpoint_interval_sec=args.checkpoint_interval_sec,
        )
        return

    if args.merge_only:
        merge_completed_chunks(
            base_dir=args.base_dir,
            plm_tag=spec.plm_tag,
            poolings=args.poolings,
            overwrite=args.overwrite,
        )
        return

    if args.slurm_launch:
        submit_slurm_recalc_workers(
            base_dir=args.base_dir,
            split_dir=args.split_dir,
            fasta_path=args.fasta,
            model_name_or_tag=spec.plm_tag,
            models_dir=args.models_dir,
            poolings=args.poolings,
            save_chunk_weight=args.save_chunk_weight,
            max_proteins_per_save_chunk=args.max_proteins_per_save_chunk,
            forward_chunk_weight=args.forward_chunk_weight,
            partition=args.partition,
            n_jobs=args.slurm_jobs,
            cpus_per_job=args.cpus_per_job,
            mem_per_job=args.mem_per_job,
            time_limit=args.time_limit,
            workers_per_job=args.workers_per_job,
            threads_per_worker=args.threads_per_worker,
            python_bin=args.python_bin,
            checkpoint_interval_sec=args.checkpoint_interval_sec,
        )
        return


if __name__ == "__main__":
    main()
