#!/usr/bin/env python3
"""
Standalone CPU CLI for generating `emb.interpro_autoencoded.parquet` and
`emb.taxid_autoencoded.parquet` using Proteo-PRISM's integrated PDDB context
autoencoder models (`models/interpro_autoencoder` and `models/taxid_autoencoder`).

Runs 100% on CPU (`~/.conda/envs/pprism_cpu/bin/python`).

Usage examples:
    # 1. Encode both InterPro and TaxID tables for all proteins into an output directory
    ~/.conda/envs/pprism_cpu/bin/python bin/encode_context_autoencoders_cpu.py \
        --interpro-input data/pddb2/interpro.tsv \
        --taxid-input data/pddb2/taxid.tsv \
        --output-dir data/pddb2_recalc

    # 2. Encode InterPro (from raw 15-col InterProScan TSV) and TaxID for a subset of protein IDs
    ~/.conda/envs/pprism_cpu/bin/python bin/encode_context_autoencoders_cpu.py \
        --protein-ids-file selected_ids.txt \
        --interpro-input my_interproscan.tsv --interpro-raw \
        --taxid-input my_taxid_lineages.tsv \
        --output-dir outputs/my_user_embs
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True, write_through=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(line_buffering=True, write_through=True)

BIN_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BIN_DIR.parent
if str(BIN_DIR) not in sys.path:
    sys.path.insert(0, str(BIN_DIR))

from proteo_prism.context_autoencoders import (
    DEFAULT_INTERPRO_MODEL_DIR,
    DEFAULT_TAXID_MODEL_DIR,
    encode_interpro_table,
    encode_taxid_table,
)


def _collect_protein_ids(
    inline_ids: list[str] | None,
    ids_file: Path | None,
) -> list[str] | None:
    collected: list[str] = []
    if inline_ids:
        for raw in inline_ids:
            for tok in raw.split(","):
                tok = tok.strip()
                if tok:
                    collected.append(tok)
    if ids_file is not None:
        if not ids_file.exists():
            raise FileNotFoundError(f"Protein IDs file not found: {ids_file}")
        for ln in ids_file.read_text(encoding="utf-8").splitlines():
            tok = ln.strip()
            if tok and not tok.startswith("#"):
                collected.append(tok.split()[0])
    return list(dict.fromkeys(collected)) if collected else None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Encode InterPro domain sets and/or Taxallnomy taxonomic lineages on CPU "
            "into PDDB-compatible autoencoded Parquet files."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--interpro-input",
        type=Path,
        default=None,
        help="Path to InterPro table (`ids\\tterms` .tsv/.csv/.parquet, or raw InterProScan TSV with --interpro-raw)",
    )
    parser.add_argument(
        "--interpro-raw",
        action="store_true",
        help="Treat --interpro-input as a raw 15-column InterProScan TSV output",
    )
    parser.add_argument(
        "--interpro-model",
        type=Path,
        default=DEFAULT_INTERPRO_MODEL_DIR,
        help="Directory containing `models/interpro_autoencoder`",
    )
    parser.add_argument(
        "--interpro-id-col",
        type=str,
        default=None,
        help="Optional explicit ID column override for --interpro-input",
    )
    parser.add_argument(
        "--interpro-terms-col",
        type=str,
        default=None,
        help="Optional explicit semicolon-terms column override for --interpro-input",
    )
    parser.add_argument(
        "--interpro-output",
        type=Path,
        default=None,
        help="Explicit output Parquet path for InterPro (defaults to <output-dir>/emb.interpro_autoencoded.parquet)",
    )

    parser.add_argument(
        "--taxid-input",
        type=Path,
        default=None,
        help="Path to TaxID lineage table (`uniprot_id\\ttaxid\\tlineage` .tsv/.csv/.parquet)",
    )
    parser.add_argument(
        "--taxid-model",
        type=Path,
        default=DEFAULT_TAXID_MODEL_DIR,
        help="Directory containing `models/taxid_autoencoder`",
    )
    parser.add_argument(
        "--taxid-id-col",
        type=str,
        default=None,
        help="Optional explicit ID column override for --taxid-input",
    )
    parser.add_argument(
        "--taxid-lineage-col",
        type=str,
        default=None,
        help="Optional explicit semicolon-lineage column override for --taxid-input",
    )
    parser.add_argument(
        "--taxid-output",
        type=Path,
        default=None,
        help="Explicit output Parquet path for TaxID (defaults to <output-dir>/emb.taxid_autoencoded.parquet)",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for `emb.interpro_autoencoded.parquet` and `emb.taxid_autoencoded.parquet`",
    )
    parser.add_argument(
        "--protein-ids",
        nargs="+",
        default=None,
        help="Optional subset of protein IDs to encode",
    )
    parser.add_argument(
        "--protein-ids-file",
        type=Path,
        default=None,
        help="Optional newline-separated file of protein IDs to encode",
    )
    parser.add_argument(
        "--no-fill-missing-interpro",
        action="store_true",
        help="Do not auto-fill requested protein IDs absent from --interpro-input with empty '' terms",
    )
    parser.add_argument(
        "--fill-missing-taxid",
        action="store_true",
        help="Auto-fill requested protein IDs absent from --taxid-input with empty '' lineage",
    )
    parser.add_argument(
        "--emb-dtype",
        choices=["float64", "float32"],
        default="float64",
        help="Element dtype for `emb` Array column (`float64` matches original PDDB 2 schema; `float32` halves size)",
    )
    parser.add_argument(
        "--n-threads",
        type=int,
        default=None,
        help="Optional PyTorch CPU thread count",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Torch device (`cpu` by default)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.interpro_input is None and args.taxid_input is None:
        raise ValueError("Provide at least one of `--interpro-input` or `--taxid-input`.")

    wanted_ids = _collect_protein_ids(args.protein_ids, args.protein_ids_file)

    if args.interpro_input is not None:
        ipr_out = args.interpro_output
        if ipr_out is None:
            if args.output_dir is None:
                raise ValueError("Provide `--output-dir` or `--interpro-output`.")
            ipr_out = args.output_dir / "emb.interpro_autoencoded.parquet"
        encode_interpro_table(
            input_path=args.interpro_input,
            output_parquet=ipr_out,
            model_dir=args.interpro_model,
            id_col=args.interpro_id_col,
            terms_col=args.interpro_terms_col,
            protein_ids=wanted_ids,
            fill_missing_ids_with_empty=not args.no_fill_missing_interpro,
            raw_interproscan=args.interpro_raw,
            device=args.device,
            n_threads=args.n_threads,
            emb_dtype=args.emb_dtype,
        )

    if args.taxid_input is not None:
        tax_out = args.taxid_output
        if tax_out is None:
            if args.output_dir is None:
                raise ValueError("Provide `--output-dir` or `--taxid-output`.")
            tax_out = args.output_dir / "emb.taxid_autoencoded.parquet"
        encode_taxid_table(
            input_path=args.taxid_input,
            output_parquet=tax_out,
            model_dir=args.taxid_model,
            id_col=args.taxid_id_col,
            lineage_col=args.taxid_lineage_col,
            protein_ids=wanted_ids,
            fill_missing_ids_with_empty=args.fill_missing_taxid,
            device=args.device,
            n_threads=args.n_threads,
            emb_dtype=args.emb_dtype,
        )


if __name__ == "__main__":
    main()

