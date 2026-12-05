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


def download_annotations(overwrite: bool = False) -> None:
    PDDB2_DIR.mkdir(parents=True, exist_ok=True)
    for filename, repo_id in HF_ANNOTATION_DATASETS.items():
        out_path = PDDB2_DIR / filename
        if out_path.exists() and not overwrite:
            print(f"[skip] {out_path} already exists")
            continue
        print(f"Downloading {repo_id} -> {out_path}")
        ds = load_dataset(repo_id, split="train")
        df: pl.DataFrame = ds.to_polars()
        df.write_parquet(out_path)
        print(f"  Saved {df.shape[0]:,} rows x {df.shape[1]} cols")


def download_go_obo(overwrite: bool = False) -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    obo_path = DATA_DIR / "go-basic.obo"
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
) -> dict[str, Path]:
    import shutil

    PDDB2_DIR.mkdir(parents=True, exist_ok=True)
    hf_cache_dir = DATA_DIR / ".hf_cache"
    poolings = poolings or REQUIRED_POOLINGS
    out_paths: dict[str, Path] = {col: PDDB2_DIR / f"esm2_150.{col}.parquet" for col in poolings}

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
    parser.add_argument("--inspect-embeddings", action="store_true", help="Inspect HF embedding dataset schema")
    parser.add_argument("--with-embeddings", action="store_true", help="Also download ESM2-150M mean,parti,std,max embeddings")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing files")
    args = parser.parse_args()

    if args.inspect_embeddings:
        inspect_embedding_repo()
    else:
        download_annotations(overwrite=args.overwrite)
        download_go_obo(overwrite=args.overwrite)
        if args.with_embeddings:
            download_esm2_150_embeddings(overwrite=args.overwrite)
