"""
Download Swiss-Prot full-length FASTA (from PDDB 2 release_2) and build
`data/pddb2/emb.physic_features.parquet` with two quantile-discretized feature columns
for all Swiss-Prot proteins (without truncating long sequences):
  - `physic_core6_5bins` (Core-6 x 5 bins, width=6, values in {-2, -1, 0, +1, +2})
  - `physic_core8_4bins` (Core-8 x 4 bins / quartiles, width=8, values in {-1.5, -0.5, +0.5, +1.5})

Usage:
    ./env/bin/python bin/build_physic_features.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR / "bin") not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR / "bin"))

from proteo_prism.physic_features import (  # noqa: E402
    build_physic_features_parquet,
    download_swissprot_fasta,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build full-length Swiss-Prot physicochemical features Parquet (Core-6x5 and Core-8x4)."
    )
    parser.add_argument(
        "--pddb2-dir",
        type=Path,
        default=PROJECT_DIR / "data" / "pddb2",
        help="Directory for PDDB 2 parquet/fasta files.",
    )
    parser.add_argument(
        "--train-split-parquet",
        type=Path,
        default=PROJECT_DIR
        / "outputs"
        / "splits"
        / "protein_split-test_perc=0.08-splits=5-2026-12-03"
        / "protein_splits.parquet",
        help="Protein splits parquet used to fit quantile bin edges ONLY on train proteins (zero leakage).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of parallel worker processes (default: cpu_count - 1).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute parquet even if it already exists.",
    )
    args = parser.parse_args()

    fasta_gz = download_swissprot_fasta(args.pddb2_dir / "uniprot_sprot.fasta.gz", overwrite=False)
    build_physic_features_parquet(
        fasta_gz_path=fasta_gz,
        out_parquet_path=args.pddb2_dir / "emb.physic_features.parquet",
        bins_json_path=args.pddb2_dir / "emb.physic_features_bins.json",
        train_split_parquet=args.train_split_parquet,
        n_workers=args.workers,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()

