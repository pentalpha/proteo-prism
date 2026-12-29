"""
Physicochemical sequence feature extraction & quantile-discretized feature vectors
for all Swiss-Prot proteins (without sequence truncation!).

Implements the two recommended anti-overfitting coarsened regimes from
`knowledgebase/bin/physic_features.py`:
  1. `physic_core6_5bins` (Core-6 x 5 bins, values in {-2, -1, 0, +1, +2}):
       seq_length, isoelectric_point, gravy, max_gravy_w19, instability_index, frac_disorder
  2. `physic_core8_4bins` (Core-8 x 4 bins / quartiles, values in {-1.5, -0.5, +0.5, +1.5}):
       seq_length, isoelectric_point, gravy, max_gravy_w19, instability_index, frac_disorder,
       charge_density_ph74, aromaticity

Always computes features on the FULL, real amino acid sequence (never truncating at 1,800 aa).
Fits quantile bin edges ONLY on the training split proteins (zero test leakage) and
transforms all ~574k Swiss-Prot proteins into `data/pddb2/emb.physic_features.parquet`.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
from itertools import groupby
import json
import math
import os
from pathlib import Path
import time
from typing import Any

from Bio import SeqIO
from Bio.SeqUtils.ProtParam import ProteinAnalysis
from Bio.SeqUtils.ProtParamData import kd
import numpy as np
import polars as pl
import requests
from sklearn.preprocessing import KBinsDiscretizer

SWISSPROT_FASTA_URL = (
    "https://ucrania.imd.ufrn.br/~pitagoras/protein_dimension_db/"
    "release_2/raw_data/uniprot/uniprot_sprot.fasta.gz"
)

STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")
DISORDER_AA = set("PESQK")

CORE6_FEATURES: list[str] = [
    "seq_length",
    "isoelectric_point",
    "gravy",
    "max_gravy_w19",
    "instability_index",
    "frac_disorder",
]

CORE8_FEATURES: list[str] = [
    "seq_length",
    "isoelectric_point",
    "gravy",
    "max_gravy_w19",
    "instability_index",
    "frac_disorder",
    "charge_density_ph74",
    "aromaticity",
]


def parse_uniprot_accession(record_id: str) -> str:
    """Extract canonical UniProt accession from FASTA header (e.g. 'sp|P12345|NAME' -> 'P12345')."""
    if "|" in record_id:
        parts = record_id.split("|")
        if len(parts) >= 2 and parts[1]:
            return parts[1]
    return record_id.strip()


def sanitize_sequence(seq_str: str) -> str:
    """Map U->C and O->K and remove ambiguous letters (X, B, Z, *) that break ProtParam."""
    seq = seq_str.upper().replace("U", "C").replace("O", "K")
    return "".join(aa for aa in seq if aa in STANDARD_AA)


def max_sliding_gravy(seq: str, window: int = 19) -> float:
    """Maximum mean Kyte-Doolittle hydropathy in a sliding window (transmembrane proxy)."""
    vals = np.fromiter((kd[aa] for aa in seq), dtype=np.float64, count=len(seq))
    if len(vals) <= window:
        return float(vals.mean()) if len(vals) > 0 else 0.0
    csum = np.cumsum(np.insert(vals, 0, 0.0))
    window_means = (csum[window:] - csum[:-window]) / window
    return float(window_means.max())


def extract_core8_raw(raw_seq: str) -> tuple[float, ...]:
    """
    Extract the 8 raw physicochemical features (in CORE8_FEATURES order) on the FULL,
    UNTRUNCATED amino acid sequence (never cutting long proteins at 1,800 aa).
    """
    raw_len = len(raw_seq.strip().rstrip("*"))
    seq = sanitize_sequence(raw_seq)
    n = len(seq)
    if n < 2:
        return (float(raw_len), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    pa = ProteinAnalysis(seq)
    counts = Counter(seq)
    inv_n = 1.0 / n

    charge_74 = float(pa.charge_at_pH(7.4))
    frac_disorder = sum(counts[a] for a in DISORDER_AA) * inv_n

    return (
        float(raw_len),
        float(pa.isoelectric_point()),
        float(pa.gravy()),
        max_sliding_gravy(seq, window=19),
        float(pa.instability_index()),
        float(frac_disorder),
        float(charge_74 * inv_n),
        float(pa.aromaticity()),
    )


def _extract_chunk(chunk: list[tuple[str, str]]) -> tuple[list[str], np.ndarray]:
    """Worker function for parallel extraction over a chunk of (accession, raw_seq) pairs."""
    ids = [acc for acc, _ in chunk]
    mat = np.empty((len(chunk), len(CORE8_FEATURES)), dtype=np.float64)
    for i, (_, raw_seq) in enumerate(chunk):
        mat[i] = extract_core8_raw(raw_seq)
    return ids, mat


def download_swissprot_fasta(
    out_path: Path,
    url: str = SWISSPROT_FASTA_URL,
    overwrite: bool = False,
) -> Path:
    """Download `uniprot_sprot.fasta.gz` into `data/pddb2/` if missing."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and not overwrite:
        print(
            f"[skip] {out_path} already exists "
            f"({out_path.stat().st_size / (1024 * 1024):.2f} MB)"
        )
        return out_path

    tmp_path = out_path.with_suffix(".gz.tmp")
    print(f"Downloading {url} -> {out_path} ...")
    with requests.get(url, stream=True, timeout=300) as resp:
        resp.raise_for_status()
        with open(tmp_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=131072):
                if chunk:
                    f.write(chunk)
    os.replace(tmp_path, out_path)
    print(f"  Saved {out_path} ({out_path.stat().st_size / (1024 * 1024):.2f} MB)")
    return out_path


DEFAULT_PHYSIC_BINS_JSON = (
    Path(__file__).resolve().parents[2] / "data" / "refs" / "physic_features_bins.json"
)


def _apply_frozen_bin_edges(
    raw_mat: np.ndarray,
    block_meta: dict[str, Any],
) -> np.ndarray:
    """
    Apply frozen quantile `bin_edges` from `physic_features_bins.json` to raw features,
    producing zero-centered ordinal float32 bins identical to `KBinsDiscretizer.transform`.
    """
    features: list[str] = list(block_meta["features"])
    n_bins = int(block_meta["n_bins"])
    half = (n_bins - 1) / 2.0
    out = np.empty((raw_mat.shape[0], len(features)), dtype=np.float32)
    bin_edges_map: dict[str, list[float]] = block_meta["bin_edges"]
    for j, fname in enumerate(features):
        edges = np.asarray(bin_edges_map[fname], dtype=np.float64)
        out[:, j] = np.searchsorted(edges[1:-1], raw_mat[:, j], side="right") - half
    return out


def encode_physic_features_from_sequences(
    id_seq_records: list[tuple[str, str]],
    bins_json_path: Path | str = DEFAULT_PHYSIC_BINS_JSON,
    out_parquet_path: Path | str | None = None,
) -> dict[str, np.ndarray]:
    """
    Compute full-length (UNTRUNCATED) `physic_core6_5bins` and `physic_core8_4bins`
    vectors for `(protein_id, full_seq)` records using frozen training quantile bin edges.
    """
    bins_p = Path(bins_json_path)
    if not bins_p.is_file():
        alt_p = Path(__file__).resolve().parents[2] / "data" / "pddb2" / "emb.physic_features_bins.json"
        if alt_p.is_file():
            bins_p = alt_p
        else:
            raise FileNotFoundError(f"Missing physicochemical bin-edges JSON: {bins_p}")

    bins_meta = json.loads(bins_p.read_text(encoding="utf-8"))
    ids = [pid for pid, _ in id_seq_records]
    raw_core8 = np.empty((len(id_seq_records), len(CORE8_FEATURES)), dtype=np.float64)
    for i, (_, full_seq) in enumerate(id_seq_records):
        raw_core8[i] = extract_core8_raw(full_seq)

    vec_core6 = _apply_frozen_bin_edges(raw_core8[:, :6], bins_meta["physic_core6_5bins"])
    vec_core8 = _apply_frozen_bin_edges(raw_core8, bins_meta["physic_core8_4bins"])

    if out_parquet_path is not None:
        out_p = Path(out_parquet_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        df = pl.DataFrame(
            {
                "id": pl.Series("id", ids, dtype=pl.String),
                "physic_core6_5bins": pl.Series(
                    "physic_core6_5bins", vec_core6, dtype=pl.Array(pl.Float32, 6)
                ),
                "physic_core8_4bins": pl.Series(
                    "physic_core8_4bins", vec_core8, dtype=pl.Array(pl.Float32, 8)
                ),
            }
        )
        tmp_p = out_p.parent / f".{out_p.name}.{os.getpid()}.tmp"
        df.write_parquet(tmp_p)
        os.replace(tmp_p, out_p)

    return {
        "physic_core6_5bins": vec_core6,
        "physic_core8_4bins": vec_core8,
    }


def _apply_centered_discretizer(
    raw_mat: np.ndarray,
    disc: KBinsDiscretizer,
) -> np.ndarray:
    """Transform continuous features into zero-centered ordinal bins (e.g. -2..+2 or -1.5..+1.5)."""
    half = (disc.n_bins_ - 1) / 2.0
    binned = disc.transform(raw_mat) - half
    return binned.astype(np.float32)


def build_physic_features_parquet(
    fasta_gz_path: Path,
    out_parquet_path: Path,
    bins_json_path: Path,
    train_split_parquet: Path | None = None,
    n_workers: int | None = None,
    chunk_size: int = 4000,
    overwrite: bool = False,
) -> Path:
    """
    Extract full-length physicochemical features for all Swiss-Prot sequences in
    `fasta_gz_path`, fit quantile discretizers ONLY on training-split proteins (no leakage),
    and write `data/pddb2/emb.physic_features.parquet` with two columns:
      - `physic_core6_5bins`: Array(Float32, 6)
      - `physic_core8_4bins`: Array(Float32, 8)
    """
    if out_parquet_path.exists() and bins_json_path.exists() and not overwrite:
        n_rows = pl.scan_parquet(out_parquet_path).select(pl.len()).collect().item()
        print(f"[skip] {out_parquet_path} already exists ({n_rows:,} rows)")
        return out_parquet_path

    t0 = time.time()
    n_workers = n_workers or max(1, (os.cpu_count() or 4) - 1)
    print(f"Reading full-length Swiss-Prot sequences from {fasta_gz_path} ...")

    chunks: list[list[tuple[str, str]]] = []
    cur: list[tuple[str, str]] = []
    n_total = 0
    max_seq_len = 0
    with gzip.open(fasta_gz_path, "rt", encoding="utf-8") as fh:
        for rec in SeqIO.parse(fh, "fasta"):
            acc = parse_uniprot_accession(rec.id)
            seq_s = str(rec.seq)
            if len(seq_s) > max_seq_len:
                max_seq_len = len(seq_s)
            cur.append((acc, seq_s))
            n_total += 1
            if len(cur) >= chunk_size:
                chunks.append(cur)
                cur = []
        if cur:
            chunks.append(cur)

    print(
        f"  Loaded {n_total:,} sequences (max length = {max_seq_len:,} aa, untruncated). "
        f"Extracting Core-8 features with {n_workers} workers ..."
    )

    all_ids: list[str] = []
    mat_parts: list[np.ndarray] = []
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for idx, (c_ids, c_mat) in enumerate(pool.map(_extract_chunk, chunks), start=1):
            all_ids.extend(c_ids)
            mat_parts.append(c_mat)
            if idx % 25 == 0 or idx == len(chunks):
                print(
                    f"  Extracted {len(all_ids):,} / {n_total:,} proteins "
                    f"({time.time() - t0:.1f}s)"
                )

    raw_core8 = np.vstack(mat_parts)
    raw_core6 = raw_core8[:, :6]

    # Determine training indices for zero-leakage quantile fitting
    fit_mask = np.ones(len(all_ids), dtype=bool)
    fit_source = "all_swissprot"
    if train_split_parquet is not None and train_split_parquet.exists():
        train_ids = set(
            pl.read_parquet(train_split_parquet, columns=["id", "partition"])
            .filter(pl.col("partition") == "train")["id"]
            .to_list()
        )
        fit_mask = np.fromiter((pid in train_ids for pid in all_ids), dtype=bool, count=len(all_ids))
        fit_source = f"train_split_only ({int(fit_mask.sum()):,} proteins from {train_split_parquet.parent.name})"
    print(f"Fitting quantile discretizers on {fit_source} ...")

    disc_core6 = KBinsDiscretizer(
        n_bins=5, encode="ordinal", strategy="quantile", subsample=None
    )
    disc_core6.fit(raw_core6[fit_mask])
    vec_core6 = _apply_centered_discretizer(raw_core6, disc_core6)

    disc_core8 = KBinsDiscretizer(
        n_bins=4, encode="ordinal", strategy="quantile", subsample=None
    )
    disc_core8.fit(raw_core8[fit_mask])
    vec_core8 = _apply_centered_discretizer(raw_core8, disc_core8)

    # Deduplicate by id if any duplicate accession exists in FASTA
    df = pl.DataFrame(
        {
            "id": all_ids,
            "physic_core6_5bins": pl.Series(
                "physic_core6_5bins", vec_core6, dtype=pl.Array(pl.Float32, 6)
            ),
            "physic_core8_4bins": pl.Series(
                "physic_core8_4bins", vec_core8, dtype=pl.Array(pl.Float32, 8)
            ),
        }
    ).unique(subset=["id"], keep="first").sort("id")

    out_parquet_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_pq = out_parquet_path.with_suffix(".parquet.tmp")
    df.write_parquet(tmp_pq)
    os.replace(tmp_pq, out_parquet_path)

    # Save exact fitted bin edges for reproducible inference on unseen sequences
    bins_meta: dict[str, Any] = {
        "source_fasta": str(fasta_gz_path.name),
        "n_proteins": df.height,
        "max_sequence_length_aa": max_seq_len,
        "truncated": False,
        "fit_source": fit_source,
        "physic_core6_5bins": {
            "n_bins": 5,
            "features": CORE6_FEATURES,
            "n_bins_actual": [int(x) for x in disc_core6.n_bins_],
            "bin_edges": {
                fname: [float(v) for v in edges]
                for fname, edges in zip(CORE6_FEATURES, disc_core6.bin_edges_)
            },
        },
        "physic_core8_4bins": {
            "n_bins": 4,
            "features": CORE8_FEATURES,
            "n_bins_actual": [int(x) for x in disc_core8.n_bins_],
            "bin_edges": {
                fname: [float(v) for v in edges]
                for fname, edges in zip(CORE8_FEATURES, disc_core8.bin_edges_)
            },
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    bins_json_path.write_text(json.dumps(bins_meta, indent=2) + "\n", encoding="utf-8")

    # Quick signature cardinality sanity check
    uniq_c6 = len(set(map(tuple, vec_core6.tolist())))
    uniq_c8 = len(set(map(tuple, vec_core8.tolist())))
    print(
        f"Saved {out_parquet_path} ({df.height:,} rows, "
        f"{out_parquet_path.stat().st_size / (1024 * 1024):.2f} MB) in {bins_meta['elapsed_sec']}s"
    )
    print(f"  Core-6 x 5 bins: width=6, unique signatures={uniq_c6:,}")
    print(f"  Core-8 x 4 bins: width=8, unique signatures={uniq_c8:,}")
    return out_parquet_path

