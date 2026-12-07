"""
CLI utility to convert trained Proteo-Prism Phase 1 Py-Boost clusters (`fold_<k>.joblib`)
into self-contained, CPU-portable ONNX meta-models (`fold_<k>.onnx` + `metadata.json` +
`targets.txt` + `targets.tsv`).

Usage examples:
    # 1. Convert the most recent Phase 1 experiment in outputs/experiments/
    ./env/bin/python bin/convert_models_to_onnx.py --latest-experiment

    # 2. Convert a specific experiment directory into a custom standalone folder
    ./env/bin/python bin/convert_models_to_onnx.py \
        --experiment-dir outputs/experiments/2026-12-07_10-00-00_phase1_mf_bp_20_30 \
        --output-dir outputs/onnx_releases/phase1_mf_bp_20_30

    # 3. Convert a single cluster folder (with 5 or fewer fold_<k>.joblib splits)
    ./env/bin/python bin/convert_models_to_onnx.py \
        --cluster-model-dir outputs/experiments/<exp_name>/models/mf_c001 \
        --output-dir outputs/onnx_releases/mf_c001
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

from proteo_prism.onnx_metamodel import (
    convert_cluster_to_onnx,
    convert_experiment_to_onnx,
)


def _find_latest_experiment_with_models(experiments_root: Path) -> Path:
    if not experiments_root.is_dir():
        raise FileNotFoundError(
            f"Experiments root directory does not exist: {experiments_root}"
        )
    candidates: list[Path] = []
    for exp_dir in sorted(experiments_root.iterdir(), key=lambda p: p.name):
        models_dir = exp_dir / "models"
        if exp_dir.is_dir() and models_dir.is_dir():
            has_joblibs = any(models_dir.glob("*/fold_*.joblib"))
            if has_joblibs:
                candidates.append(exp_dir)
    if not candidates:
        raise FileNotFoundError(
            f"No experiment containing 'models/*/fold_*.joblib' found under {experiments_root}"
        )
    return candidates[-1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert trained Py-Boost cluster folds (.joblib) into portable CPU ONNX "
            "meta-models (1..5 .onnx files + metadata.json + targets.txt + targets.tsv)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument(
        "--experiment-dir",
        type=Path,
        default=None,
        help="Path to a Phase 1 experiment directory (`outputs/experiments/<exp_name>`)",
    )
    src_group.add_argument(
        "--latest-experiment",
        action="store_true",
        help="Automatically select the latest experiment in `outputs/experiments/` with saved `.joblib` models",
    )
    src_group.add_argument(
        "--cluster-model-dir",
        type=Path,
        default=None,
        help="Path to a single cluster directory containing `fold_<k>.joblib` files",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Destination directory. Defaults to `<experiment_dir>/onnx_models` for an experiment, "
            "or `<cluster_model_dir>_onnx` for a single cluster."
        ),
    )
    parser.add_argument(
        "--experiments-root",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "experiments",
        help="Root folder searched when `--latest-experiment` is used",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data",
        help="Path to `./data` directory (used for `go-basic.obo`, `go_ia.tsv`, `best_poolings.json`)",
    )
    parser.add_argument(
        "--obo-path",
        type=Path,
        default=None,
        help="Optional explicit path to `go-basic.obo` for embedding intra-cluster GO hierarchy",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=["MF", "BP", "CC", "DEEPLOC"],
        default=None,
        help="Optional subset of tasks to convert (when converting an experiment)",
    )
    parser.add_argument(
        "--clusters",
        nargs="+",
        default=None,
        help="Optional explicit list of cluster IDs to convert (e.g. `mf_c001 bp_c004`)",
    )
    parser.add_argument(
        "--post-transform",
        choices=["auto", "LOGISTIC", "NONE", "SOFTMAX", "SOFTMAX_ZERO", "PROBIT"],
        default="auto",
        help=(
            "ONNX TreeEnsembleRegressor `post_transform`. 'auto' selects 'LOGISTIC' for "
            "BCE/BCEWithNaNLoss models so `.onnx` files directly emit probabilities in [0, 1]."
        ),
    )

    # Single-cluster metadata overrides (useful when converting an isolated folder outside an experiment)
    parser.add_argument(
        "--task-override",
        choices=["MF", "BP", "CC", "DEEPLOC"],
        default=None,
        help="Explicit task name override when converting a standalone `--cluster-model-dir`",
    )
    parser.add_argument(
        "--poolings-override",
        nargs="+",
        default=None,
        help="Explicit ordered pooling names override (e.g. `parti std max`) for standalone cluster conversion",
    )
    parser.add_argument(
        "--targets-file",
        type=Path,
        default=None,
        help="Optional newline-separated target labels file override for standalone cluster conversion",
    )
    parser.add_argument(
        "--plm-model",
        type=str,
        default=None,
        help="Optional PLM HuggingFace identifier override (e.g. `facebook/esm2_t30_150M_UR50D`)",
    )
    parser.add_argument(
        "--plm-tag",
        type=str,
        default=None,
        help="Optional PLM file prefix override (e.g. `esm2_150`)",
    )

    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip ONNX Runtime CPU smoke test and GPU-vs-ONNX parity check after conversion",
    )
    parser.add_argument(
        "--parity-max-rows",
        type=int,
        default=512,
        help="Maximum rows from `test.parquet` checked for GPU-vs-ONNX parity (`0` = all rows)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing converted ONNX meta-model directories",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    verify = not args.no_verify

    if args.cluster_model_dir is not None:
        cluster_dir = args.cluster_model_dir.resolve()
        out_dir = (
            args.output_dir.resolve()
            if args.output_dir is not None
            else cluster_dir.parent / f"{cluster_dir.name}_onnx"
        )
        explicit_targets: list[str] | None = None
        if args.targets_file is not None:
            explicit_targets = [
                ln.strip()
                for ln in args.targets_file.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]

        convert_cluster_to_onnx(
            cluster_model_dir=cluster_dir,
            output_cluster_dir=out_dir,
            data_dir=args.data_dir,
            obo_path=args.obo_path,
            post_transform=args.post_transform,
            explicit_task=args.task_override,
            explicit_poolings=args.poolings_override,
            explicit_target_labels=explicit_targets,
            explicit_plm_model=args.plm_model,
            explicit_plm_tag=args.plm_tag,
            verify=verify,
            parity_max_rows=args.parity_max_rows,
            overwrite=args.overwrite,
        )
        return

    exp_dir = (
        _find_latest_experiment_with_models(args.experiments_root)
        if args.latest_experiment
        else args.experiment_dir.resolve()
    )
    convert_experiment_to_onnx(
        experiment_dir=exp_dir,
        output_dir=args.output_dir,
        data_dir=args.data_dir,
        obo_path=args.obo_path,
        tasks_filter=args.tasks,
        clusters_filter=args.clusters,
        post_transform=args.post_transform,
        verify=verify,
        parity_max_rows=args.parity_max_rows,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
