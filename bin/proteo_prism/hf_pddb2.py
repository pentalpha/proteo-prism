"""
Programmatic ID-filtered embedding retrieval from Protein Dimension DB 2 (PDDB 2)
hosted on Hugging Face Hub.

Designed to fetch embeddings ONLY for a requested subset of UniProt protein IDs and
ONLY for the required pooling columns (e.g. `['parti', 'std', 'max']`), leveraging
HTTP Range requests, Parquet row-group predicate pushdown (`id IN protein_ids`), and
column projection so gigabyte-scale shards never need to be downloaded in full.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any

import numpy as np

DEFAULT_PLM_TAG = "esm2_150"
HF_PDDB2_EMBEDDING_REPOS: dict[str, str] = {
    "esm2_150": "pitagoras-alves/esm2_150-embeddings-uniprot_swissprot-pddb2",
}

# Canonical reviewed Swiss-Prot proteins present across UniProtKB/Swiss-Prot releases
# (spanning diverse functional families & subcellular compartments for smoke/parity tests).
DEFAULT_TEST_PROTEIN_IDS: tuple[str, ...] = (
    "P04637",  # TP53_HUMAN (Cellular tumor antigen p53)
    "P00533",  # EGFR_HUMAN (Epidermal growth factor receptor)
    "P69905",  # HBA_HUMAN (Hemoglobin subunit alpha)
    "P68871",  # HBB_HUMAN (Hemoglobin subunit beta)
    "P01308",  # INS_HUMAN (Insulin)
    "P38398",  # BRCA1_HUMAN (Breast cancer type 1 susceptibility protein)
    "P04040",  # CATA_HUMAN (Catalase)
    "P60709",  # ACTB_HUMAN (Actin, cytoplasmic 1)
    "P61626",  # LYSC_HUMAN (Lysozyme C)
    "P02768",  # ALBU_HUMAN (Albumin)
    "P42212",  # GFP_AEQVI (Green fluorescent protein)
    "P00761",  # TRYP_PIG (Trypsin)
    "P00441",  # SODC_HUMAN (Superoxide dismutase [Cu-Zn])
    "P62987",  # RL40_HUMAN (Ubiquitin-60S ribosomal protein L40)
    "P11498",  # PYC_HUMAN (Pyruvate carboxylase, mitochondrial)
    "P08238",  # HS90B_HUMAN (Heat shock protein HSP 90-beta)
)


@dataclass
class HFEmbeddingBatch:
    """Aligned float32 pooling arrays retrieved from Hugging Face PDDB 2 for a protein list."""

    requested_ids: list[str]
    matched_ids: list[str]
    missing_ids: list[str]
    poolings: list[str]
    poolings_map: dict[str, np.ndarray]
    repo_id: str
    backend_used: str
    elapsed_sec: float

    @property
    def n_proteins(self) -> int:
        return len(self.matched_ids)

    def concatenated_matrix(self, poolings_order: Sequence[str] | None = None) -> np.ndarray:
        cols = [str(p) for p in (poolings_order or self.poolings)]
        blocks = [self.poolings_map[c] for c in cols]
        x = blocks[0] if len(blocks) == 1 else np.concatenate(blocks, axis=1)
        return np.ascontiguousarray(x, dtype=np.float32)


def resolve_hf_embedding_repo(
    plm_tag: str = DEFAULT_PLM_TAG,
    explicit_repo_id: str | None = None,
) -> str:
    """Resolve the Hugging Face PDDB 2 dataset repository ID for `plm_tag`."""
    if explicit_repo_id:
        return explicit_repo_id.strip()
    tag = (plm_tag or DEFAULT_PLM_TAG).strip()
    if "/" in tag:
        return tag
    return HF_PDDB2_EMBEDDING_REPOS.get(
        tag,
        f"pitagoras-alves/{tag}-embeddings-uniprot_swissprot-pddb2",
    )


def _normalize_requested_ids(protein_ids: Sequence[str]) -> list[str]:
    """Deduplicate protein IDs while preserving the exact caller sequence."""
    seen: set[str] = set()
    ordered: list[str] = []
    for raw in protein_ids:
        pid = str(raw).strip()
        if pid and pid not in seen:
            seen.add(pid)
            ordered.append(pid)
    if not ordered:
        raise ValueError("`protein_ids` must contain at least one non-empty UniProt accession.")
    return ordered


def _resolve_default_pddb2_dir(pddb2_dir: Path | str | None = None) -> Path | None:
    if pddb2_dir is not None:
        cand = Path(pddb2_dir).resolve()
        return cand if cand.is_dir() else None
    default_cand = Path(__file__).resolve().parents[2] / "data" / "pddb2"
    return default_cand if default_cand.is_dir() else None


AUX_LOCAL_FEATURE_FILES: dict[str, tuple[str, str]] = {
    "interpro": ("emb.interpro_autoencoded.parquet", "emb"),
    "taxid": ("emb.taxid_autoencoded.parquet", "emb"),
    "physic_core6_5bins": ("emb.physic_features.parquet", "physic_core6_5bins"),
    "physic_core8_4bins": ("emb.physic_features.parquet", "physic_core8_4bins"),
}


def _resolve_local_feature_parquet(pddb2_dir: Path, plm_tag: str, col: str) -> tuple[Path, str]:
    if col in AUX_LOCAL_FEATURE_FILES:
        fname, raw_col = AUX_LOCAL_FEATURE_FILES[col]
        cand = pddb2_dir / fname
        if not cand.is_file() and (pddb2_dir.parent / fname).is_file():
            cand = pddb2_dir.parent / fname
        return cand, raw_col
    for cand in (
        pddb2_dir / f"{plm_tag}.{col}.parquet",
        pddb2_dir / f"emb.{plm_tag}_{col}.parquet",
        pddb2_dir / f"emb.{plm_tag}.{col}.parquet",
    ):
        if cand.is_file():
            return cand, col
    return pddb2_dir / f"{plm_tag}.{col}.parquet", col


def _has_local_pddb2_parquets(pddb2_dir: Path | None, plm_tag: str, poolings: Sequence[str]) -> bool:
    if pddb2_dir is None:
        return False
    return all(_resolve_local_feature_parquet(pddb2_dir, plm_tag, col)[0].is_file() for col in poolings)


def _query_via_local_pddb2(
    pddb2_dir: Path,
    plm_tag: str,
    unique_ids: list[str],
    poolings: list[str],
) -> Any:
    """
    Tier 0 (instant local fast-path): Scan local `<pddb2_dir>/<plm_tag>.<pooling>.parquet`
    and `emb.{interpro,taxid}_autoencoded.parquet` files with `id IN unique_ids` predicate
    pushdown — zero network requests.
    """
    import polars as pl

    lf = None
    for col in poolings:
        pq_path, raw_col = _resolve_local_feature_parquet(pddb2_dir, plm_tag, col)
        if not pq_path.is_file():
            raise FileNotFoundError(f"Local embedding Parquet not found: {pq_path}")
        cur = (
            pl.scan_parquet(pq_path)
            .select(["id", pl.col(raw_col).alias(col)])
            .filter(pl.col("id").is_in(unique_ids))
        )
        lf = cur if lf is None else lf.join(cur, on="id", how="inner")

    assert lf is not None
    return lf.drop_nulls(subset=poolings).collect()


def _list_hf_dataset_parquet_files(repo_id: str, hf_token: str | None = None) -> list[str]:
    """Return all `.parquet` relative file paths inside a Hugging Face dataset repository."""
    from huggingface_hub import HfApi

    api = HfApi(token=hf_token)
    all_files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
    parquet_files = sorted([f for f in all_files if f.endswith(".parquet")])
    if not parquet_files:
        raise FileNotFoundError(f"No .parquet files listed in Hugging Face dataset repo '{repo_id}'.")
    return parquet_files


def _query_via_polars_hf(
    repo_id: str,
    unique_ids: list[str],
    poolings: list[str],
    hf_token: str | None = None,
) -> Any:
    """
    Tier 1: Native Polars `hf://` lazy Parquet scan with row-group predicate pushdown
    (`pl.col('id').is_in(unique_ids)`) and column projection (`['id', *poolings]`).
    """
    import polars as pl

    try:
        rel_files = _list_hf_dataset_parquet_files(repo_id, hf_token=hf_token)
        sources: str | list[str] = [f"hf://datasets/{repo_id}/{rel}" for rel in rel_files]
    except Exception:
        sources = f"hf://datasets/{repo_id}/**/*.parquet"

    storage_opts = {"token": hf_token} if hf_token else None
    scan_kwargs: dict[str, Any] = {}
    if storage_opts is not None:
        scan_kwargs["storage_options"] = storage_opts

    lf = (
        pl.scan_parquet(sources, **scan_kwargs)
        .select(["id", *poolings])
        .filter(pl.col("id").is_in(unique_ids))
        .drop_nulls(subset=poolings)
    )
    return lf.collect()


def _query_via_pyarrow_hffs(
    repo_id: str,
    unique_ids: list[str],
    poolings: list[str],
    hf_token: str | None = None,
) -> Any:
    """
    Tier 2: PyArrow Dataset over `huggingface_hub.HfFileSystem` using HTTP Range requests,
    Parquet row-group filter pushdown (`pc.field('id').isin(unique_ids)`), and column projection.
    """
    from huggingface_hub import HfFileSystem
    import polars as pl
    import pyarrow.dataset as pa_ds

    fs = HfFileSystem(token=hf_token)
    rel_files = _list_hf_dataset_parquet_files(repo_id, hf_token=hf_token)
    fs_paths = [f"datasets/{repo_id}/{rel}" for rel in rel_files]

    dataset = pa_ds.dataset(fs_paths, filesystem=fs, format="parquet")
    pa_table = dataset.to_table(
        columns=["id", *poolings],
        filter=pa_ds.field("id").isin(unique_ids),
    )
    df = pl.from_arrow(pa_table)
    assert isinstance(df, pl.DataFrame)
    return df.drop_nulls(subset=poolings)


def _query_via_hf_datasets(
    repo_id: str,
    unique_ids: list[str],
    poolings: list[str],
    hf_token: str | None = None,
) -> Any:
    """
    Tier 3: Official `datasets.load_dataset` fallback with PyArrow `filters` + `columns`
    (or streaming iteration if local shard caching is undesirable).
    """
    from datasets import load_dataset
    import polars as pl

    id_set = set(unique_ids)
    try:
        # Streaming mode with PyArrow predicate pushdown + column projection avoids full-shard downloads
        try:
            ds_stream = load_dataset(
                repo_id,
                split="train",
                streaming=True,
                columns=["id", *poolings],
                filters=[("id", "in", unique_ids)],
                token=hf_token,
            )
        except TypeError:
            ds_stream = load_dataset(
                repo_id,
                split="train",
                streaming=True,
                columns=["id", *poolings],
                token=hf_token,
            )
        rows: list[dict[str, Any]] = []
        found_now: set[str] = set()
        for row in ds_stream:
            pid = row.get("id")
            if pid in id_set and all(row.get(c) is not None for c in poolings):
                rows.append({k: row[k] for k in ("id", *poolings)})
                found_now.add(pid)
                if found_now >= id_set:
                    break
        if not rows:
            return pl.DataFrame({"id": [], **{c: [] for c in poolings}})
        return pl.DataFrame(rows)
    except TypeError:
        # Older `datasets` versions where `columns` is only accepted in non-streaming Parquet mode
        ds = load_dataset(
            repo_id,
            split="train",
            columns=["id", *poolings],
            filters=[("id", "in", unique_ids)],
            token=hf_token,
        )
        df = ds.to_polars()
        return df.filter(pl.col("id").is_in(unique_ids)).drop_nulls(subset=poolings)


def fetch_pddb2_embeddings_by_id(
    protein_ids: Sequence[str],
    poolings: Sequence[str],
    *,
    plm_tag: str = DEFAULT_PLM_TAG,
    pddb2_dir: Path | str | None = None,
    repo_id: str | None = None,
    hf_token: str | None = None,
    backend: str = "auto",
    strict: bool = False,
) -> HFEmbeddingBatch:
    """
    Query PDDB 2 embeddings filtered by `protein_ids` and projected onto `poolings`,
    reading local `data/pddb2/<plm_tag>.<pooling>.parquet` files first when available
    (zero network I/O) and falling back to Hugging Face Hub otherwise.

    Args:
        protein_ids: Sequence of UniProtKB accessions (e.g. `['P04637', 'P00533']`).
        poolings: Pooling columns to retrieve (e.g. `['parti', 'std', 'max']`).
        plm_tag: Embedding prefix tag (default `'esm2_150'`).
        pddb2_dir: Optional explicit local `data/pddb2` directory path.
        repo_id: Optional explicit Hugging Face dataset repo override.
        hf_token: Optional Hugging Face token (also respects `HF_TOKEN` env var).
        backend: `'auto'`, `'local_pddb2'`, `'polars_hf'`, `'pyarrow_hffs'`, or `'datasets'`.
        strict: If `True`, raise `KeyError` when any requested ID is absent from PDDB 2.
    """
    import polars as pl

    ordered_ids = _normalize_requested_ids(protein_ids)
    pool_cols = list(dict.fromkeys(str(p).strip() for p in poolings if str(p).strip()))
    if not pool_cols:
        raise ValueError("`poolings` must contain at least one pooling column name.")

    resolved_pddb2 = _resolve_default_pddb2_dir(pddb2_dir)
    resolved_repo = resolve_hf_embedding_repo(plm_tag=plm_tag, explicit_repo_id=repo_id)
    t0 = time.time()

    attempts: list[tuple[str, Any]] = []
    if backend == "auto":
        if _has_local_pddb2_parquets(resolved_pddb2, plm_tag, pool_cols):
            assert resolved_pddb2 is not None
            attempts.append(
                (
                    "local_pddb2",
                    lambda _r, uids, pcols, hf_token=None: _query_via_local_pddb2(
                        resolved_pddb2, plm_tag, uids, pcols
                    ),
                )
            )
        attempts.extend(
            [
                ("polars_hf", _query_via_polars_hf),
                ("pyarrow_hffs", _query_via_pyarrow_hffs),
                ("datasets", _query_via_hf_datasets),
            ]
        )
    elif backend == "local_pddb2":
        if resolved_pddb2 is None:
            raise FileNotFoundError("Local `data/pddb2` directory was not found.")
        attempts = [
            (
                "local_pddb2",
                lambda _r, uids, pcols, hf_token=None: _query_via_local_pddb2(
                    resolved_pddb2, plm_tag, uids, pcols
                ),
            )
        ]
    elif backend == "polars_hf":
        attempts = [("polars_hf", _query_via_polars_hf)]
    elif backend == "pyarrow_hffs":
        attempts = [("pyarrow_hffs", _query_via_pyarrow_hffs)]
    elif backend == "datasets":
        attempts = [("datasets", _query_via_hf_datasets)]
    else:
        raise ValueError(
            f"Unknown query backend {backend!r}. Expected 'auto', 'local_pddb2', 'polars_hf', 'pyarrow_hffs', or 'datasets'."
        )

    df: pl.DataFrame | None = None
    backend_used = ""
    errors: list[str] = []
    for b_name, fn in attempts:
        try:
            df = fn(resolved_repo, ordered_ids, pool_cols, hf_token=hf_token)
            backend_used = b_name
            break
        except Exception as exc:
            errors.append(f"{b_name}: {exc!r}")

    if df is None:
        joined_errs = "; ".join(errors)
        raise RuntimeError(
            f"Failed to query PDDB 2 embeddings from Hugging Face repo '{resolved_repo}' "
            f"for {len(ordered_ids)} protein IDs ({joined_errs})"
        )

    if df.height > 0:
        df = df.unique(subset=["id"], keep="first")

    found_set = set(df["id"].to_list()) if df.height > 0 else set()
    matched_ids = [pid for pid in ordered_ids if pid in found_set]
    missing_ids = [pid for pid in ordered_ids if pid not in found_set]

    if strict and missing_ids:
        raise KeyError(
            f"{len(missing_ids)} requested protein ID(s) were not found in '{resolved_repo}': "
            f"{missing_ids[:20]}"
        )
    if not matched_ids:
        raise LookupError(
            f"None of the {len(ordered_ids)} requested protein IDs were found in '{resolved_repo}'. "
            f"Sample requested IDs: {ordered_ids[:10]}"
        )

    # Align rows strictly to the caller's requested `matched_ids` sequence
    order_df = pl.DataFrame(
        {"id": matched_ids, "_req_ord": np.arange(len(matched_ids), dtype=np.int32)}
    )
    aligned = order_df.join(df, on="id", how="inner").sort("_req_ord")

    poolings_map: dict[str, np.ndarray] = {}
    for col in pool_cols:
        s = aligned[col]
        if isinstance(s.dtype, pl.Array):
            mat = s.to_numpy().astype(np.float32, copy=False)
        else:
            mat = np.stack(s.to_list()).astype(np.float32, copy=False)
        poolings_map[col] = np.ascontiguousarray(mat, dtype=np.float32)

    resolved_source = (
        str(resolved_pddb2)
        if backend_used == "local_pddb2" and resolved_pddb2 is not None
        else resolved_repo
    )
    elapsed = round(time.time() - t0, 3)
    return HFEmbeddingBatch(
        requested_ids=ordered_ids,
        matched_ids=matched_ids,
        missing_ids=missing_ids,
        poolings=pool_cols,
        poolings_map=poolings_map,
        repo_id=resolved_source,
        backend_used=backend_used,
        elapsed_sec=elapsed,
    )


def sample_pddb2_protein_ids_from_hf(
    n_proteins: int = 16,
    *,
    plm_tag: str = DEFAULT_PLM_TAG,
    pddb2_dir: Path | str | None = None,
    repo_id: str | None = None,
    hf_token: str | None = None,
) -> list[str]:
    """
    Fetch `n_proteins` valid UniProt IDs from local `data/pddb2/<plm_tag>.*.parquet`
    when available, otherwise from the first Parquet shard on Hugging Face.
    """
    import polars as pl

    if n_proteins <= 0:
        raise ValueError("`n_proteins` must be a positive integer.")
    resolved_pddb2 = _resolve_default_pddb2_dir(pddb2_dir)
    if resolved_pddb2 is not None:
        for col in ("parti", "mean", "std", "max"):
            local_pq = resolved_pddb2 / f"{plm_tag}.{col}.parquet"
            if local_pq.is_file():
                df = pl.scan_parquet(local_pq).select(["id"]).head(n_proteins).collect()
                return [str(x) for x in df["id"].to_list()]
    resolved_repo = resolve_hf_embedding_repo(plm_tag=plm_tag, explicit_repo_id=repo_id)
    rel_files = _list_hf_dataset_parquet_files(resolved_repo, hf_token=hf_token)
    first_uri = f"hf://datasets/{resolved_repo}/{rel_files[0]}"
    scan_kwargs: dict[str, Any] = {"storage_options": {"token": hf_token}} if hf_token else {}
    df = pl.scan_parquet(first_uri, **scan_kwargs).select(["id"]).head(n_proteins).collect()
    return [str(x) for x in df["id"].to_list()]
