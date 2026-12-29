"""
Non-redundant batched biological-context autoencoder inference (`interpro_encode.py`
and `taxo_encode.py` incorporated from PDDB and unified for Proteo-PRISM).

Supports:
  - Full-proteome or subset (`protein_ids`) encoding on CPU (or GPU)
  - Input tables in `.tsv`, `.tsv.gz`, `.csv`, `.csv.gz`, or `.parquet`, plus raw
    15-column InterProScan TSVs (`raw_interproscan=True`)
  - Exact PDDB output Parquet schemas & filenames (`emb.interpro_autoencoded.parquet`
    and `emb.taxid_autoencoded.parquet`) consumed directly by Proteo-PRISM training
    and ONNX CPU inference (`predict_onnx_metamodel.py`).
"""
from __future__ import annotations

import os
from pathlib import Path
import tempfile
import time
from typing import Iterable, Sequence

import numpy as np
import polars as pl

from proteo_prism.context_autoencoders.autoencoder import AutoEncoderWrapper
from proteo_prism.context_autoencoders.interpro_parsing import parse_interpro_raw

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INTERPRO_MODEL_DIR = PROJECT_ROOT / "models" / "interpro_autoencoder"
DEFAULT_TAXID_MODEL_DIR = PROJECT_ROOT / "models" / "taxid_autoencoder"


def _read_id_and_terms_columns(
    input_path: Path,
    id_col: str | None,
    terms_col: str | None,
    candidate_id_cols: Sequence[str],
    candidate_terms_cols: Sequence[str],
    protein_ids_filter: set[str] | None = None,
) -> tuple[list[str], list[str]]:
    """Read `(ids, semicolon_terms)` from `.tsv[.gz]`, `.csv[.gz]`, or `.parquet`."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input annotation table not found: {input_path}")

    name_low = input_path.name.lower()
    if name_low.endswith(".parquet"):
        schema_names = pl.scan_parquet(input_path).collect_schema().names()
        resolved_id = id_col or next((c for c in candidate_id_cols if c in schema_names), schema_names[0])
        resolved_terms = terms_col or next(
            (c for c in candidate_terms_cols if c in schema_names),
            schema_names[1],
        )
        lf = pl.scan_parquet(input_path).select(
            [
                pl.col(resolved_id).cast(pl.String).alias("_id"),
                pl.col(resolved_terms).cast(pl.String).fill_null("").alias("_terms"),
            ]
        )
        if protein_ids_filter is not None:
            lf = lf.filter(pl.col("_id").is_in(protein_ids_filter))
        df = lf.collect()
        return df["_id"].to_list(), df["_terms"].to_list()

    sep = "\t" if (".tsv" in name_low or ".tab" in name_low) else ","
    if not (".tsv" in name_low or ".tab" in name_low or ".csv" in name_low):
        raise ValueError(f"Unsupported annotation table format: {input_path}")

    # Peek header line to resolve column names
    df = pl.read_csv(
        input_path,
        separator=sep,
        infer_schema_length=0,
        null_values=[],
        quote_char=None if sep == "\t" else '"',
    )
    cols = df.columns
    resolved_id = id_col if (id_col and id_col in cols) else next(
        (c for c in candidate_id_cols if c in cols),
        cols[0],
    )
    resolved_terms = terms_col if (terms_col and terms_col in cols) else next(
        (c for c in candidate_terms_cols if c in cols),
        cols[1],
    )
    if id_col and id_col not in cols:
        raise KeyError(f"Requested id_col={id_col!r} not found in {input_path.name} columns {cols}")
    if terms_col and terms_col not in cols:
        raise KeyError(f"Requested terms_col={terms_col!r} not found in {input_path.name} columns {cols}")

    sub = df.select(
        [
            pl.col(resolved_id).cast(pl.String).alias("_id"),
            pl.col(resolved_terms).cast(pl.String).fill_null("").alias("_terms"),
        ]
    )
    if protein_ids_filter is not None:
        sub = sub.filter(pl.col("_id").is_in(protein_ids_filter))
    return sub["_id"].to_list(), sub["_terms"].to_list()


def encode_non_redundant_terms(
    wrapper: AutoEncoderWrapper,
    semicolon_terms: Sequence[str],
    adaptive_batching: bool = True,
    initial_batch_len: int = 50,
    max_batch_len: int = 10_000,
    predict_batch_size: int = 512,
    verbose: bool = True,
) -> np.ndarray:
    """
    Exact non-redundant deduplication + adaptive batching loop from PDDB's
    `taxo_encode.py` and `interpro_encode.py`, returning a `(N, embedding_dim)`
    float32 array aligned 1-to-1 with `semicolon_terms`.
    """
    if not semicolon_terms:
        return np.empty((0, wrapper.embedding_dim), dtype=np.float32)

    raw_data = [
        ";".join([tx.strip() for tx in (line if isinstance(line, str) else "").split(";")])
        for line in semicolon_terms
    ]

    original_index_to_nr_index = np.empty(len(raw_data), dtype=np.int64)
    non_redundant: list[str] = []
    nr_lookup: dict[str, int] = {}
    for idx, r in enumerate(raw_data):
        nr_idx = nr_lookup.get(r)
        if nr_idx is None:
            nr_idx = len(non_redundant)
            nr_lookup[r] = nr_idx
            non_redundant.append(r)
        original_index_to_nr_index[idx] = nr_idx

    clean_data = [line.split(";") for line in non_redundant]
    if verbose:
        print(
            f"Original rows: {len(raw_data):,} | Non-redundant term sets: {len(clean_data):,}",
            flush=True,
        )

    if not adaptive_batching or len(clean_data) <= max_batch_len:
        nr_encoded = wrapper.predict(
            clean_data,
            batch_size=predict_batch_size,
            verbose=False,
        ).astype(np.float32, copy=False)
    else:
        encoded_chunks: list[np.ndarray] = []
        batch_len = initial_batch_len
        last_prot_per_sec = 0.0
        last_batch_len = initial_batch_len
        keep_increasing = True
        batch_increase_factor = 1.33333
        next_batch_start_idx = 0
        round_idx = 0

        while next_batch_start_idx < len(clean_data):
            batch = clean_data[next_batch_start_idx : next_batch_start_idx + batch_len]
            t_b0 = time.perf_counter()
            encoded_chunks.append(
                wrapper.predict(batch, batch_size=predict_batch_size, verbose=False).astype(
                    np.float32, copy=False
                )
            )
            proc_secs = max(time.perf_counter() - t_b0, 1e-9)
            proteins_per_sec = len(batch) / proc_secs
            next_batch_start_idx += batch_len

            if keep_increasing:
                if proteins_per_sec > last_prot_per_sec:
                    batch_len = min(max_batch_len, int(batch_len * batch_increase_factor))
                else:
                    keep_increasing = False
                    batch_len = last_batch_len

            last_prot_per_sec = proteins_per_sec
            last_batch_len = batch_len
            round_idx += 1
            if verbose and (round_idx % 5 == 0 or next_batch_start_idx >= len(clean_data)):
                perc = min(100.0, next_batch_start_idx / len(clean_data) * 100.0)
                print(f"  Batch round {round_idx}: {perc:.1f}% ({proteins_per_sec:,.0f} sets/s)", flush=True)

        nr_encoded = np.vstack(encoded_chunks).astype(np.float32, copy=False)

    return nr_encoded[original_index_to_nr_index]


def encode_context_table(
    input_path: str | Path,
    output_parquet: str | Path,
    model_dir: str | Path,
    output_terms_col: str,
    id_col: str | None = None,
    terms_col: str | None = None,
    candidate_id_cols: Sequence[str] = ("id", "ids", "uniprot_id"),
    candidate_terms_cols: Sequence[str] = ("terms", "lineage", "interpros", "taxids"),
    protein_ids: Iterable[str] | None = None,
    fill_missing_ids_with_empty: bool = False,
    raw_interproscan: bool = False,
    device: str = "cpu",
    n_threads: int | None = None,
    emb_dtype: str = "float64",
    verbose: bool = True,
) -> Path:
    """
    Encode an InterPro or TaxID annotation table into a PDDB-compatible Parquet:
        `Schema({'id': String, 'emb': Array(Float64|Float32, shape=(32,)), '<output_terms_col>': String})`
    """
    t0 = time.time()
    in_path = Path(input_path)
    out_path = Path(output_parquet)

    wanted_list: list[str] | None = None
    wanted_set: set[str] | None = None
    if protein_ids is not None:
        wanted_list = [str(x).strip() for x in protein_ids if str(x).strip()]
        wanted_set = set(wanted_list)

    if raw_interproscan:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".tsv", delete=False) as tmp_f:
            tmp_tsv = Path(tmp_f.name)
        try:
            parse_interpro_raw(in_path, tmp_tsv, write_header=True)
            ids, terms = _read_id_and_terms_columns(
                input_path=tmp_tsv,
                id_col="ids",
                terms_col="terms",
                candidate_id_cols=("ids",),
                candidate_terms_cols=("terms",),
                protein_ids_filter=wanted_set,
            )
        finally:
            tmp_tsv.unlink(missing_ok=True)
    else:
        ids, terms = _read_id_and_terms_columns(
            input_path=in_path,
            id_col=id_col,
            terms_col=terms_col,
            candidate_id_cols=candidate_id_cols,
            candidate_terms_cols=candidate_terms_cols,
            protein_ids_filter=wanted_set,
        )

    if wanted_list is not None and fill_missing_ids_with_empty:
        present = set(ids)
        missing_ids = [pid for pid in wanted_list if pid not in present]
        if missing_ids:
            if verbose:
                print(
                    f"[fill-empty] Adding {len(missing_ids):,} protein(s) absent from {in_path.name} "
                    f"with empty {output_terms_col} ('')",
                    flush=True,
                )
            ids.extend(missing_ids)
            terms.extend([""] * len(missing_ids))

    if not ids:
        raise ValueError(f"Zero matching protein rows found in {in_path}.")

    wrapper = AutoEncoderWrapper.load(
        model_dir,
        device=device,
        n_threads=n_threads,
        verbose=verbose,
    )
    emb_f32 = encode_non_redundant_terms(
        wrapper=wrapper,
        semicolon_terms=terms,
        verbose=verbose,
    )
    emb_dim = int(emb_f32.shape[1])

    if emb_dtype == "float64":
        pl_elem = pl.Float64
        emb_arr = np.ascontiguousarray(emb_f32, dtype=np.float64)
    elif emb_dtype == "float32":
        pl_elem = pl.Float32
        emb_arr = np.ascontiguousarray(emb_f32, dtype=np.float32)
    else:
        raise ValueError(f"Unsupported `emb_dtype`: {emb_dtype!r} (expected 'float32' or 'float64')")

    df_out = pl.DataFrame(
        {
            "id": pl.Series("id", ids, dtype=pl.String),
            "emb": pl.Series("emb", emb_arr, dtype=pl.Array(pl_elem, emb_dim)),
            output_terms_col: pl.Series(output_terms_col, terms, dtype=pl.String),
        }
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.parent / f".{out_path.name}.{os.getpid()}.tmp"
    df_out.write_parquet(tmp_out)
    os.replace(tmp_out, out_path)

    if verbose:
        print(
            f"[done] Saved {out_path} ({df_out.height:,} proteins x {emb_dim}d on {wrapper.device}, "
            f"{time.time() - t0:.2f}s)",
            flush=True,
        )
    return out_path


def encode_interpro_table(
    input_path: str | Path,
    output_parquet: str | Path,
    model_dir: str | Path = DEFAULT_INTERPRO_MODEL_DIR,
    id_col: str | None = None,
    terms_col: str | None = None,
    protein_ids: Iterable[str] | None = None,
    fill_missing_ids_with_empty: bool = True,
    raw_interproscan: bool = False,
    device: str = "cpu",
    n_threads: int | None = None,
    emb_dtype: str = "float64",
    verbose: bool = True,
) -> Path:
    """Encode InterPro annotations (`ids`, `terms`) -> `emb.interpro_autoencoded.parquet`."""
    return encode_context_table(
        input_path=input_path,
        output_parquet=output_parquet,
        model_dir=model_dir,
        output_terms_col="interpros",
        id_col=id_col,
        terms_col=terms_col,
        candidate_id_cols=("ids", "id", "uniprot_id"),
        candidate_terms_cols=("terms", "interpros"),
        protein_ids=protein_ids,
        fill_missing_ids_with_empty=fill_missing_ids_with_empty,
        raw_interproscan=raw_interproscan,
        device=device,
        n_threads=n_threads,
        emb_dtype=emb_dtype,
        verbose=verbose,
    )


def encode_taxid_table(
    input_path: str | Path,
    output_parquet: str | Path,
    model_dir: str | Path = DEFAULT_TAXID_MODEL_DIR,
    id_col: str | None = None,
    lineage_col: str | None = None,
    protein_ids: Iterable[str] | None = None,
    fill_missing_ids_with_empty: bool = False,
    device: str = "cpu",
    n_threads: int | None = None,
    emb_dtype: str = "float64",
    verbose: bool = True,
) -> Path:
    """Encode Taxallnomy lineages (`uniprot_id`, `lineage`) -> `emb.taxid_autoencoded.parquet`."""
    return encode_context_table(
        input_path=input_path,
        output_parquet=output_parquet,
        model_dir=model_dir,
        output_terms_col="taxids",
        id_col=id_col,
        terms_col=lineage_col,
        candidate_id_cols=("uniprot_id", "id", "ids"),
        candidate_terms_cols=("lineage", "taxids", "terms"),
        protein_ids=protein_ids,
        fill_missing_ids_with_empty=fill_missing_ids_with_empty,
        raw_interproscan=False,
        device=device,
        n_threads=n_threads,
        emb_dtype=emb_dtype,
        verbose=verbose,
    )

