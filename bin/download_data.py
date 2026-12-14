"""Download PDDB 2 annotation datasets from Hugging Face and the GO graph into ./data/."""
from pathlib import Path
import requests
from datasets import load_dataset, load_dataset_builder
import polars as pl

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
PDDB2_DIR = DATA_DIR / "pddb2"

HF_ANNOTATION_DATASETS = {
    "go.mf.parquet": "pitagoras-alves/molecular_function-uniprot_swissprot-pddb2",
    "go.bp.parquet": "pitagoras-alves/biological_process-uniprot_swissprot-pddb2",
    "go.cc.parquet": "pitagoras-alves/cellular_component-uniprot_swissprot-pddb2",
    "deeploc.parquet": "pitagoras-alves/deeploc_2.1-uniprot_swissprot-pddb2",
}

GO_OBO_URL = "https://release.geneontology.org/2026-03-25/ontology/go-basic.obo"
PDDB2_RELEASE2_BASE_URL = "https://ucrania.imd.ufrn.br/~pitagoras/protein_dimension_db/release_2"
PDDB2_AUTOENCODED_FILES = {
    "emb.interpro_autoencoded.parquet": f"{PDDB2_RELEASE2_BASE_URL}/emb.interpro_autoencoded.parquet",
    "emb.taxid_autoencoded.parquet": f"{PDDB2_RELEASE2_BASE_URL}/emb.taxid_autoencoded.parquet",
}


def _resolve_dirs(data_dir: Path | None = None) -> tuple[Path, Path]:
    d_dir = (data_dir or DATA_DIR).resolve()
    return d_dir, d_dir / "pddb2"


def download_annotations(overwrite: bool = False, data_dir: Path | None = None) -> None:
    _, pddb2_dir = _resolve_dirs(data_dir)
    pddb2_dir.mkdir(parents=True, exist_ok=True)
    for filename, repo_id in HF_ANNOTATION_DATASETS.items():
        out_path = pddb2_dir / filename
        if out_path.exists() and not overwrite:
            print(f"[skip] {out_path} already exists")
            continue
        print(f"Downloading {repo_id} -> {out_path}")
        ds = load_dataset(repo_id, split="train")
        df: pl.DataFrame = ds.to_polars()
        df.write_parquet(out_path)
        print(f"  Saved {df.shape[0]:,} rows x {df.shape[1]} cols")


def download_autoencoded_features(
    overwrite: bool = False,
    data_dir: Path | None = None,
) -> dict[str, Path]:
    """Download PDDB 2 InterPro and Taxallnomy autoencoded feature Parquets into `data/pddb2/`."""
    import os

    _, pddb2_dir = _resolve_dirs(data_dir)
    pddb2_dir.mkdir(parents=True, exist_ok=True)
    out_paths: dict[str, Path] = {}
    for filename, url in PDDB2_AUTOENCODED_FILES.items():
        out_path = pddb2_dir / filename
        out_paths[filename] = out_path
        if out_path.exists() and not overwrite:
            df_head = pl.scan_parquet(out_path).head(1).collect()
            n_rows = pl.scan_parquet(out_path).select(pl.len()).collect().item()
            emb_col = [c for c in df_head.columns if c != "id"][0]
            width = len(df_head[emb_col][0])
            print(
                f"[skip] {out_path} already exists "
                f"({n_rows:,} rows, col='{emb_col}', dtype={df_head.schema[emb_col]}, width={width})"
            )
            continue
        tmp_path = out_path.with_suffix(".parquet.tmp")
        print(f"Downloading {url} -> {out_path}")
        with requests.get(url, stream=True, timeout=180) as resp:
            resp.raise_for_status()
            with open(tmp_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=65536):
                    if chunk:
                        f.write(chunk)
        os.replace(tmp_path, out_path)
        df_head = pl.scan_parquet(out_path).head(1).collect()
        n_rows = pl.scan_parquet(out_path).select(pl.len()).collect().item()
        null_rows = pl.scan_parquet(out_path).select(pl.all().null_count()).collect()
        emb_col = [c for c in df_head.columns if c != "id"][0]
        width = len(df_head[emb_col][0])
        print(
            f"  Saved {out_path.name}: {n_rows:,} rows, col='{emb_col}', "
            f"dtype={df_head.schema[emb_col]}, width={width}, nulls={int(null_rows[emb_col][0])} "
            f"({out_path.stat().st_size / (1024 * 1024):.2f} MB)"
        )
    return out_paths


def download_go_obo(overwrite: bool = False, data_dir: Path | None = None) -> Path:
    d_dir, _ = _resolve_dirs(data_dir)
    d_dir.mkdir(parents=True, exist_ok=True)
    obo_path = d_dir / "go-basic.obo"
    if obo_path.exists() and not overwrite:
        print(f"[skip] {obo_path} already exists")
        return obo_path
    print(f"Downloading {GO_OBO_URL} -> {obo_path}")
    with requests.get(GO_OBO_URL, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        with open(obo_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=65536):
                f.write(chunk)
    print(f"  Saved {obo_path.stat().st_size / (1024 * 1024):.2f} MB")
    return obo_path


HF_EMBEDDING_REPO = "pitagoras-alves/esm2_150-embeddings-uniprot_swissprot-pddb2"
REQUIRED_POOLINGS = ["mean", "parti", "std", "max"]


def inspect_embedding_repo() -> None:
    builder = load_dataset_builder(HF_EMBEDDING_REPO)
    print(f"Repo: {HF_EMBEDDING_REPO}")
    print("Features:", builder.info.features)


def download_esm2_150_embeddings(
    poolings: list[str] | None = None,
    overwrite: bool = False,
    cleanup_hf_cache: bool = True,
    data_dir: Path | None = None,
) -> dict[str, Path]:
    import shutil

    d_dir, pddb2_dir = _resolve_dirs(data_dir)
    pddb2_dir.mkdir(parents=True, exist_ok=True)
    hf_cache_dir = d_dir / ".hf_cache"
    poolings = poolings or REQUIRED_POOLINGS
    out_paths: dict[str, Path] = {}
    for col in poolings:
        alt_npad = pddb2_dir / f"emb.esm2_150_{col}.parquet"
        alt_dot = pddb2_dir / f"emb.esm2_150.{col}.parquet"
        std_path = pddb2_dir / f"esm2_150.{col}.parquet"
        if not overwrite and not std_path.exists() and alt_npad.exists():
            out_paths[col] = alt_npad
        elif not overwrite and not std_path.exists() and alt_dot.exists():
            out_paths[col] = alt_dot
        else:
            out_paths[col] = std_path

    missing = [col for col, p in out_paths.items() if overwrite or not p.exists()]
    if not missing:
        for p in out_paths.values():
            print(f"[skip] {p} already exists")
        return out_paths

    hf_cache_dir.mkdir(parents=True, exist_ok=True)
    for col in poolings:
        out_path = out_paths[col]
        if out_path.exists() and not overwrite:
            print(f"[skip] {out_path} already exists")
            continue
        print(f"Loading column '{col}' from {HF_EMBEDDING_REPO} -> {out_path} ...")
        ds = load_dataset(
            HF_EMBEDDING_REPO,
            split="train",
            columns=["id", col],
            cache_dir=str(hf_cache_dir),
        )
        df: pl.DataFrame = ds.to_polars()
        col_dtype = df.schema[col]
        if isinstance(col_dtype, pl.Array):
            cast_expr = pl.col(col).cast(pl.Array(pl.Float32, col_dtype.size))
        else:
            cast_expr = pl.col(col).list.eval(pl.element().cast(pl.Float32))
        df = df.select(pl.col("id"), cast_expr.alias(col))
        df.write_parquet(out_path)
        print(
            f"  Saved {out_path.name}: {df.shape[0]:,} rows "
            f"({out_path.stat().st_size / (1024 ** 2):.1f} MB)"
        )
        del df, ds

    if cleanup_hf_cache and hf_cache_dir.exists():
        print(f"Cleaning temporary HF cache at {hf_cache_dir} ...")
        shutil.rmtree(hf_cache_dir, ignore_errors=True)

    return out_paths


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Download PDDB 2 annotations, GO OBO, and ESM2-150M embeddings.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="Target ./data directory")
    parser.add_argument("--inspect-embeddings", action="store_true", help="Inspect HF embedding dataset schema")
    parser.add_argument("--with-embeddings", action="store_true", help="Also download ESM2-150M mean,parti,std,max embeddings")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing files")
    args = parser.parse_args()

    if args.inspect_embeddings:
        inspect_embedding_repo()
    else:
        download_annotations(overwrite=args.overwrite, data_dir=args.data_dir)
        download_go_obo(overwrite=args.overwrite, data_dir=args.data_dir)
        download_autoencoded_features(overwrite=args.overwrite, data_dir=args.data_dir)
        if args.with_embeddings:
            download_esm2_150_embeddings(overwrite=args.overwrite, data_dir=args.data_dir)
