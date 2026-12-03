"""Download PDDB 2 annotation datasets from Hugging Face and the GO graph into ./data/."""
from pathlib import Path
import requests
from datasets import load_dataset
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


if __name__ == "__main__":
    download_annotations()
    download_go_obo()
