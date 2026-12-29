#!/usr/bin/env python3
"""
Standalone CPU CLI for downloading `ESM2` / `Ankh2` PLMs from Hugging Face Hub and
extracting PDDB 2-compatible per-pooling Parquet files (`<plm_tag>.<pooling>.parquet`)
for user protein FASTA files.

Runs 100% on CPU (`torch.device("cpu")`) — designed for `~/.conda/envs/pprism_cpu/bin/python`.

Usage examples:
    # 1. Pre-download ESM2-150M and Ankh2-Large weights on a host with internet access
    ~/.conda/envs/pprism_cpu/bin/python bin/extract_plm_embeddings_cpu.py \
        --download-only --models esm2_150 ankh2_large

    # 2. Extract mean, parti, std, max Parquets for a user's FASTA file on CPU
    ~/.conda/envs/pprism_cpu/bin/python bin/extract_plm_embeddings_cpu.py \
        --fasta my_proteins.fasta \
        --models esm2_150 ankh2_large \
        --output-dir outputs/user_embeddings

    # 3. Extract embeddings for a select few protein IDs from a larger FASTA
    ~/.conda/envs/pprism_cpu/bin/python bin/extract_plm_embeddings_cpu.py \
        --fasta data/pddb2/uniprot_sprot.fasta.gz \
        --protein-ids P01308 P69905 P04637 P38398 \
        --models esm2_150 \
        --output-dir outputs/selected_embeddings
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
if str(BIN_DIR) not in sys.path:
    sys.path.insert(0, str(BIN_DIR))

from proteo_prism.plm_cpu_runner import (
    DEFAULT_MAX_PROTEIN_LEN,
    DEFAULT_MAX_TOKENS_PER_BATCH,
    DEFAULT_MODELS_DIR,
    DEFAULT_POOLINGS,
    POOLERS,
    ensure_plm_downloaded,
    extract_fasta_to_pddb2_parquets,
)


def _load_requested_ids(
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
        for line in ids_file.read_text(encoding="utf-8").splitlines():
            tok = line.strip()
            if tok and not tok.startswith("#"):
                collected.append(tok.split()[0])
    return list(dict.fromkeys(collected)) if collected else None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Download ESM2 / Ankh2 PLMs and extract PDDB 2-formatted pooling Parquets "
            "(<plm_tag>.<pooling>.parquet) on CPU."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--models",
        "--plm",
        dest="models",
        nargs="+",
        default=["esm2_150"],
        help=(
            "One or more PLM tags or Hugging Face repo IDs to run "
            "(e.g. esm2_150, esm2_650, ankh2_large, esm2, ankh2)"
        ),
    )
    parser.add_argument(
        "--download-only",
        action="store_true",
        help="Download model weights & tokenizers into --models-dir and exit without running inference",
    )
    parser.add_argument(
        "--fasta",
        type=Path,
        default=None,
        help="Input protein FASTA file (.fasta, .fa, .faa, or .gz)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory where <plm_tag>.<pooling>.parquet files will be written",
    )
    parser.add_argument(
        "--combined-parquet",
        type=Path,
        default=None,
        help="Optional additional combined Parquet containing `id` + all requested pooling columns (single model only)",
    )
    parser.add_argument(
        "--poolings",
        nargs="+",
        choices=sorted(POOLERS.keys()),
        default=list(DEFAULT_POOLINGS),
        help="PDDB 2 pooling representations to compute",
    )
    parser.add_argument(
        "--protein-ids",
        nargs="+",
        default=None,
        help="Optional subset of protein IDs to extract from --fasta",
    )
    parser.add_argument(
        "--protein-ids-file",
        type=Path,
        default=None,
        help="Optional newline-separated file of protein IDs to extract from --fasta",
    )
    parser.add_argument(
        "--max-proteins",
        type=int,
        default=None,
        help="Optional cap on the number of proteins read from --fasta",
    )
    parser.add_argument(
        "--max-protein-len",
        type=int,
        default=DEFAULT_MAX_PROTEIN_LEN,
        help="PDDB 2 maximum sequence length (sequences > maxlen use N-half + C-half concatenation)",
    )
    parser.add_argument(
        "--max-tokens-per-batch",
        type=int,
        default=DEFAULT_MAX_TOKENS_PER_BATCH,
        help="Maximum padded residue token budget per CPU forward batch",
    )
    parser.add_argument(
        "--n-threads",
        type=int,
        default=None,
        help="Optional PyTorch CPU intra-op thread count",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help="Directory used to store/load downloaded PLM checkpoints",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Require models to already exist in --models-dir without contacting Hugging Face Hub",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Force re-downloading model files when used with --download-only",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable tqdm batch progress bar",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    if args.download_only:
        for model_spec in args.models:
            spec, local_dir = ensure_plm_downloaded(
                model_name_or_tag=model_spec,
                models_dir=args.models_dir,
                force_download=args.force_download,
                local_files_only=args.local_files_only,
            )
            print(f"  [{spec.plm_tag}] ({spec.hf_repo_id}) -> {local_dir}")
        return

    if args.fasta is None:
        raise ValueError("`--fasta` is required unless `--download-only` is set.")
    if args.output_dir is None:
        raise ValueError("`--output-dir` is required unless `--download-only` is set.")
    if args.combined_parquet is not None and len(args.models) > 1:
        raise ValueError("`--combined-parquet` can only be used when extracting a single model.")

    wanted_ids = _load_requested_ids(args.protein_ids, args.protein_ids_file)

    for model_spec in args.models:
        written = extract_fasta_to_pddb2_parquets(
            fasta_path=args.fasta,
            output_dir=args.output_dir,
            model_name_or_tag=model_spec,
            poolings=args.poolings,
            protein_ids=wanted_ids,
            max_proteins=args.max_proteins,
            max_protein_len=args.max_protein_len,
            max_tokens_per_batch=args.max_tokens_per_batch,
            models_dir=args.models_dir,
            n_threads=args.n_threads,
            local_files_only=args.local_files_only,
            combined_parquet=args.combined_parquet,
            show_progress=not args.no_progress,
        )
        for pool_name, pq_path in written.items():
            print(f"  [{pool_name:<6}] {pq_path}")


if __name__ == "__main__":
    main()
