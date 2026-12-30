#!/usr/bin/env python3
"""
Central CPU Inference CLI for Proteo-PRISM (`bin/predict.py`).

Uses the single-source inference modules (`proteo_prism.inference_pipeline`) so the exact
same script runs both inside the development repository and inside an auto-encapsulated
Model Release (`outputs/releases/<release_name>/`).

Usage (inside a Model Release):
    python bin/predict.py \
        --fasta examples/proteins.fasta \
        --interpro-input examples/interproscan.tsv \
        --taxid-input examples/taxids.tsv \
        --output-dir examples_output \
        --min-overall-score 0.50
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

from proteo_prism.inference_pipeline import (
    ALL_PROPAGATION_METHODS,
    DEFAULT_CLASS_SCORES_TSV,
    DEFAULT_GO_FULL_OBO_PATH,
    DEFAULT_GO_OBO_PATH,
    DEFAULT_INTERPRO_MODEL_DIR,
    DEFAULT_ONNX_MODELS_DIR,
    DEFAULT_PHYSIC_BINS_JSON,
    DEFAULT_PLM_MODELS_DIR,
    DEFAULT_TAXID_MODEL_DIR,
    DEFAULT_TAXID_REF_PATH,
    STAGE2_INTEGRATIVE_METHOD,
    run_end_to_end_cpu_inference,
)
from proteo_prism.plm_cpu_runner import (
    DEFAULT_MAX_PROTEIN_LEN,
    DEFAULT_MAX_TOKENS_PER_BATCH,
)


def _load_protein_ids(
    inline_ids: list[str] | None,
    ids_file: Path | None,
) -> list[str] | None:
    out: list[str] = []
    if inline_ids:
        for raw in inline_ids:
            for tok in raw.split(","):
                if tok.strip():
                    out.append(tok.strip())
    if ids_file is not None:
        for ln in ids_file.read_text(encoding="utf-8").splitlines():
            tok = ln.strip()
            if tok and not tok.startswith("#"):
                out.append(tok.split()[0])
    return list(dict.fromkeys(out)) if out else None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    default_onnx = DEFAULT_ONNX_MODELS_DIR if DEFAULT_ONNX_MODELS_DIR.is_dir() else None
    parser = argparse.ArgumentParser(
        description="Proteo-PRISM end-to-end CPU preprocessing, ONNX prediction, and GO hierarchical propagation.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--fasta", type=Path, required=True, help="Input protein FASTA file (.fasta, .fa, .faa, or .gz)")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for `predictions.tsv`, `predictions/*.parquet`, and `features/*.parquet`")
    parser.add_argument("--output-tsv", type=Path, default=None, help="Optional explicit output TSV path (defaults to `<output-dir>/predictions.tsv`)")
    parser.add_argument("--onnx-models-dir", type=Path, default=default_onnx, required=(default_onnx is None), help="Directory of converted ONNX cluster meta-models")

    # Biological context annotation inputs
    parser.add_argument("--interpro-input", type=Path, default=None, help="InterPro table (`ids\\tterms` .tsv/.csv/.parquet) or raw 15-col InterProScan TSV (auto-detected)")
    parser.add_argument("--interpro-raw", action="store_true", default=None, help="Force treating --interpro-input as raw 15-col InterProScan TSV")
    parser.add_argument("--taxid-input", type=Path, default=None, help="TaxID lineage or `id\\ttaxid` table (.tsv/.csv/.parquet)")
    parser.add_argument("--default-taxid", type=str, default=None, help="Default NCBI TaxID (e.g. '9606') for proteins without a row in --taxid-input or `OX=` in FASTA header")
    parser.add_argument("--default-lineage", type=str, default=None, help="Default semicolon Taxallnomy lineage fallback")
    parser.add_argument("--taxid-lineage-ref", type=Path, default=DEFAULT_TAXID_REF_PATH, help="Reference `taxid -> lineage` table (.parquet or .tsv)")
    parser.add_argument("--allow-empty-context", action="store_true", help="Allow running without InterPro/TaxID inputs by encoding empty '' context vectors")

    # Filtering & TSV thresholding (`AGENTS.md` Output Formats -> TSV)
    parser.add_argument("--min-overall-score", type=float, default=0.0, help="Minimum Overall Score (0.0-1.0, or 0-100%%) of the predicted class required to include rows in output TSV")
    parser.add_argument("--min-score", "--tsv-min-score", dest="tsv_min_score", type=float, default=0.01, help="Minimum normalized prediction score (0.0-1.0) required to include rows in output TSV")
    parser.add_argument("--class-scores-tsv", type=Path, default=(DEFAULT_CLASS_SCORES_TSV if DEFAULT_CLASS_SCORES_TSV.is_file() else None), help="Per-class benchmark scores TSV (`overall_score`, `owa_score`, `cwa_score`)")

    # Subset & task selection
    parser.add_argument("--protein-ids", nargs="+", default=None, help="Optional subset of protein IDs to process from --fasta")
    parser.add_argument("--protein-ids-file", type=Path, default=None, help="Optional newline-separated file of protein IDs to process")
    parser.add_argument("--tasks", nargs="+", choices=["MF", "BP", "CC", "DEEPLOC"], default=None, help="Optional subset of tasks to predict")
    parser.add_argument("--clusters", nargs="+", default=None, help="Optional subset of cluster IDs to run")

    # Model & reference resource locations
    parser.add_argument("--plm-model", type=str, default=None, help="Optional PLM tag override (auto-detected from ONNX metadata by default)")
    parser.add_argument("--plm-models-dir", type=Path, default=DEFAULT_PLM_MODELS_DIR, help="Local PLM encoder checkpoints directory")
    parser.add_argument("--interpro-model", type=Path, default=DEFAULT_INTERPRO_MODEL_DIR, help="Path to `interpro_autoencoder` directory")
    parser.add_argument("--taxid-model", type=Path, default=DEFAULT_TAXID_MODEL_DIR, help="Path to `taxid_autoencoder` directory")
    parser.add_argument("--physic-bins-json", type=Path, default=DEFAULT_PHYSIC_BINS_JSON, help="Frozen quantile bin edges JSON for physicochemical features")
    parser.add_argument("--obo-path", type=Path, default=DEFAULT_GO_OBO_PATH, help="GO OBO ontology file (`go-basic.obo`) for intra-ontology hierarchical propagation")
    parser.add_argument("--go-full-obo-path", type=Path, default=DEFAULT_GO_FULL_OBO_PATH, help="Full GO OBO ontology file (`go.obo`) for Stage 2 cross-ontology propagation")

    # Hierarchical propagation & runtime tuning
    parser.add_argument("--propagation-method", choices=list(ALL_PROPAGATION_METHODS), default=STAGE2_INTEGRATIVE_METHOD, help="Global GO hierarchical propagation method (`stage2_integrative` default; pass `pure_minmax_triple` for Stage 1 only)")
    parser.add_argument("--no-missing-ancestors", action="store_true", help="Disable propagating probabilities onto unmodeled ancestor GO terms")
    parser.add_argument("--max-protein-len", type=int, default=DEFAULT_MAX_PROTEIN_LEN, help="Max sequence length for PLM extraction (physicochemical features always use full untruncated sequences)")
    parser.add_argument("--forward-chunk-weight", type=int, default=DEFAULT_MAX_TOKENS_PER_BATCH, help="PLM CPU forward batch weight (`n_proteins * len_of_longest_protein`)")
    parser.add_argument("--onnx-batch-size", type=int, default=16384, help="Row batch size for ONNX cluster inference")
    parser.add_argument("--n-threads", type=int, default=None, help="CPU intra-op thread count for PyTorch and ONNX Runtime")
    parser.add_argument("--local-files-only", action="store_true", help="Require PLM weights to exist locally without contacting Hugging Face Hub")
    parser.add_argument("--no-reuse-features", action="store_true", help="Recompute features even if matching cached Parquets exist in `<output-dir>/features/`")
    parser.add_argument("--no-progress", action="store_true", help="Disable tqdm PLM progress bar")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    wanted_ids = _load_protein_ids(args.protein_ids, args.protein_ids_file)

    return run_end_to_end_cpu_inference(
        fasta_path=args.fasta,
        onnx_models_dir=args.onnx_models_dir,
        output_dir=args.output_dir,
        output_tsv=args.output_tsv,
        interpro_input=args.interpro_input,
        interpro_raw=args.interpro_raw,
        taxid_input=args.taxid_input,
        default_taxid=args.default_taxid,
        default_lineage=args.default_lineage,
        taxid_lineage_ref=args.taxid_lineage_ref,
        allow_empty_context=args.allow_empty_context,
        tasks=args.tasks,
        clusters=args.clusters,
        protein_ids=wanted_ids,
        plm_model_override=args.plm_model,
        plm_models_dir=args.plm_models_dir,
        interpro_model_dir=args.interpro_model,
        taxid_model_dir=args.taxid_model,
        physic_bins_json=args.physic_bins_json,
        obo_path=args.obo_path,
        go_full_obo_path=args.go_full_obo_path,
        class_scores_tsv=args.class_scores_tsv,
        propagation_method=args.propagation_method,
        propagate_missing_ancestors=not args.no_missing_ancestors,
        min_overall_score=args.min_overall_score,
        tsv_min_score=args.tsv_min_score,
        max_protein_len=args.max_protein_len,
        forward_chunk_weight=args.forward_chunk_weight,
        onnx_batch_size=args.onnx_batch_size,
        n_threads=args.n_threads,
        local_files_only=args.local_files_only,
        reuse_features=not args.no_reuse_features,
        show_progress=not args.no_progress,
    )


if __name__ == "__main__":
    main()
