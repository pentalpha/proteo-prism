"""
End-to-end parity test comparing the reference GPU Python Meta-Model
(`PyBoostGPUClusterMetaModel`, backed by `fold_<k>.joblib` on CUDA) against the converted
portable CPU ONNX Meta-Model (`ONNXClusterMetaModel`, backed by `fold_<k>.onnx` on
`CPUExecutionProvider`).

Workflow:
1. Receives a list of UniProt protein IDs (via `--proteins`, `--proteins-file`,
   `--sample-from-hf`, or a curated default Swiss-Prot list).
2. Programmatically queries Protein Dimension DB 2 (PDDB 2) on Hugging Face Hub with ID
   filtering (`id IN protein_ids`) and column projection (`['id', *required_poolings]`),
   downloading ONLY the embeddings of the requested proteins.
3. Converts the target `.joblib` cluster(s) to ONNX on-the-fly if not already converted.
4. Executes inference on BOTH models and asserts close numerical agreement (`atol`,
   `rtol`, Pearson correlation, and cosine similarity):
     - Per-split post-processed probabilities (`sigmoid` + `clip(1e-7, 1 - 1e-7)`)
     - Meta-model ensemble mean (`predict(..., normalize_go=False)`)
     - Final GO True-Path hierarchy post-processed scores (`predict(..., normalize_go=True)`)
       for GO ontologies (`MF`, `BP`, `CC`).

Usage examples:
    # Test latest experiment across a custom list of UniProt proteins:
    ./env/bin/python bin/test_onnx_vs_gpu_metamodel.py \
        --latest-experiment \
        --proteins P04637 P00533 P69905 P01308 P38398

    # Test a specific cluster with protein IDs read from a file:
    ./env/bin/python bin/test_onnx_vs_gpu_metamodel.py \
        --cluster-model-dir outputs/experiments/<exp>/models/mf_c001 \
        --proteins-file my_proteins.txt
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True, write_through=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(line_buffering=True, write_through=True)

BIN_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BIN_DIR.parent
if str(BIN_DIR) not in sys.path:
    sys.path.insert(0, str(BIN_DIR))

from proteo_prism.gpu_metamodel import PyBoostGPUClusterMetaModel
from proteo_prism.hf_pddb2 import (
    DEFAULT_TEST_PROTEIN_IDS,
    HFEmbeddingBatch,
    fetch_pddb2_embeddings_by_id,
    sample_pddb2_protein_ids_from_hf,
)
from proteo_prism.onnx_metamodel import (
    ONNXClusterMetaModel,
    convert_cluster_to_onnx,
)


@dataclass
class ArrayParityMetrics:
    """Numerical similarity metrics between two prediction matrices `(n_proteins, n_targets)`."""

    stage: str
    shape: tuple[int, int]
    max_abs_diff: float
    mean_abs_diff: float
    p99_abs_diff: float
    rmse: float
    pearson_r: float
    cosine_similarity: float
    allclose_passed: bool
    passed: bool


@dataclass
class ClusterParityResult:
    """Full GPU-vs-ONNX parity report for one trained cluster meta-model."""

    cluster_id: str
    task: str
    active_splits: list[int]
    n_proteins: int
    feature_dim: int
    n_targets: int
    poolings: list[str]
    onnx_backend: str
    gpu_time_sec: float
    onnx_cpu_time_sec: float
    per_split_metrics: dict[str, ArrayParityMetrics]
    ensemble_mean_metrics: ArrayParityMetrics
    go_postprocessed_metrics: ArrayParityMetrics | None
    passed: bool


def compute_array_parity_metrics(
    stage: str,
    y_gpu: np.ndarray,
    y_onnx: np.ndarray,
    *,
    atol: float = 1e-4,
    rtol: float = 1e-4,
    min_pearson: float = 0.99999,
) -> ArrayParityMetrics:
    """Compare GPU reference predictions vs CPU ONNX predictions."""
    if y_gpu.shape != y_onnx.shape:
        raise AssertionError(
            f"[{stage}] Shape mismatch: GPU {y_gpu.shape} != ONNX {y_onnx.shape}"
        )
    if not np.isfinite(y_gpu).all():
        raise AssertionError(f"[{stage}] GPU output contains non-finite values (NaN/Inf).")
    if not np.isfinite(y_onnx).all():
        raise AssertionError(f"[{stage}] ONNX output contains non-finite values (NaN/Inf).")

    g64 = y_gpu.astype(np.float64).ravel()
    o64 = y_onnx.astype(np.float64).ravel()
    abs_diff = np.abs(g64 - o64)

    max_abs = float(np.max(abs_diff)) if abs_diff.size else 0.0
    mean_abs = float(np.mean(abs_diff)) if abs_diff.size else 0.0
    p99_abs = float(np.percentile(abs_diff, 99.0)) if abs_diff.size else 0.0
    rmse = float(np.sqrt(np.mean((g64 - o64) ** 2))) if abs_diff.size else 0.0

    # Pearson r (guard against constant zero-variance vectors on tiny inputs)
    if g64.size >= 2 and float(np.std(g64)) > 1e-12 and float(np.std(o64)) > 1e-12:
        pearson_r = float(np.corrcoef(g64, o64)[0, 1])
    else:
        pearson_r = 1.0 if max_abs <= atol else 0.0

    denom = float(np.linalg.norm(g64) * np.linalg.norm(o64))
    cosine_sim = float(np.dot(g64, o64) / denom) if denom > 0.0 else 1.0

    is_close = bool(np.allclose(y_onnx, y_gpu, rtol=rtol, atol=atol))
    passed = bool(is_close and pearson_r >= min_pearson)

    return ArrayParityMetrics(
        stage=stage,
        shape=(int(y_gpu.shape[0]), int(y_gpu.shape[1])),
        max_abs_diff=max_abs,
        mean_abs_diff=mean_abs,
        p99_abs_diff=p99_abs,
        rmse=rmse,
        pearson_r=pearson_r,
        cosine_similarity=cosine_sim,
        allclose_passed=is_close,
        passed=passed,
    )


def _find_latest_experiment_dir(experiments_root: Path) -> Path:
    if not experiments_root.is_dir():
        raise FileNotFoundError(f"Experiments root not found: {experiments_root}")
    candidates = [
        d
        for d in sorted(experiments_root.iterdir(), key=lambda p: p.name)
        if d.is_dir() and (d / "models").is_dir() and any((d / "models").glob("*/fold_*.joblib"))
    ]
    if not candidates:
        raise FileNotFoundError(
            f"No trained experiment with 'models/*/fold_*.joblib' found in {experiments_root}"
        )
    return candidates[-1]


def _ensure_obo_if_needed(
    needs_go: bool,
    obo_path: Path | None,
    data_dir: Path,
    allow_download_obo: bool,
) -> Path | None:
    if not needs_go:
        return obo_path
    if obo_path is not None and obo_path.exists():
        return obo_path
    default_obo = data_dir / "go-basic.obo"
    if default_obo.exists():
        return default_obo
    if allow_download_obo:
        from download_data import download_go_obo

        return download_go_obo(overwrite=False)
    return None


def run_gpu_vs_onnx_parity_test(
    protein_ids: Sequence[str],
    *,
    cluster_model_dirs: Sequence[Path | str],
    onnx_root_dir: Path | str | None = None,
    use_temp_onnx_dir: bool = False,
    reconvert_onnx: bool = False,
    data_dir: Path | str | None = None,
    obo_path: Path | str | None = None,
    allow_download_obo: bool = True,
    hf_repo_id: str | None = None,
    hf_token: str | None = None,
    hf_backend: str = "auto",
    strict_protein_ids: bool = False,
    atol: float = 1e-4,
    rtol: float = 1e-4,
    min_pearson: float = 0.99999,
) -> tuple[HFEmbeddingBatch, list[ClusterParityResult]]:
    """
    Execute the full GPU Python Meta-Model vs CPU ONNX Meta-Model parity test across
    one or more trained cluster directories using live ID-filtered embeddings downloaded
    from Hugging Face PDDB 2.

    Raises `AssertionError` if any cluster or post-processing stage violates `(atol, rtol, min_pearson)`.
    """
    resolved_data_dir = Path(data_dir).resolve() if data_dir is not None else (PROJECT_ROOT / "data")
    resolved_cluster_dirs = [Path(d).resolve() for d in cluster_model_dirs]
    if not resolved_cluster_dirs:
        raise ValueError("`cluster_model_dirs` must contain at least one cluster folder.")

    # 1. Instantiate GPU reference meta-models and collect union of required poolings
    print(f"=== Loading {len(resolved_cluster_dirs)} GPU Python Meta-Model(s) ===")
    gpu_models: list[PyBoostGPUClusterMetaModel] = []
    required_poolings: list[str] = []
    plm_tag = "esm2_150"
    any_go_cluster = False

    for c_dir in resolved_cluster_dirs:
        gm = PyBoostGPUClusterMetaModel.load(
            c_dir,
            data_dir=resolved_data_dir,
            obo_path=obo_path,
        )
        if not gm.poolings:
            raise ValueError(
                f"Could not determine required pooling columns for cluster '{gm.cluster_id}'."
            )
        for p_col in gm.poolings:
            if p_col not in required_poolings:
                required_poolings.append(p_col)
        if gm.plm_tag:
            plm_tag = gm.plm_tag
        if not gm.is_deeploc:
            any_go_cluster = True
        gpu_models.append(gm)

    resolved_obo = _ensure_obo_if_needed(
        needs_go=any_go_cluster,
        obo_path=Path(obo_path).resolve() if obo_path is not None else None,
        data_dir=resolved_data_dir,
        allow_download_obo=allow_download_obo,
    )
    if resolved_obo is not None:
        for gm in gpu_models:
            if gm.obo_path is None:
                gm.obo_path = resolved_obo

    # 2. Fetch embeddings for the requested protein list (local `data/pddb2` first, HF fallback)
    print(
        f"\n=== Loading PDDB 2 Embeddings by ID "
        f"({len(protein_ids)} requested IDs, poolings={required_poolings}) ==="
    )
    emb_batch = fetch_pddb2_embeddings_by_id(
        protein_ids=protein_ids,
        poolings=required_poolings,
        plm_tag=plm_tag,
        pddb2_dir=resolved_data_dir / "pddb2",
        repo_id=hf_repo_id,
        hf_token=hf_token,
        backend=hf_backend,
        strict=strict_protein_ids,
    )
    print(
        f"  [HF OK] backend={emb_batch.backend_used} | repo={emb_batch.repo_id} | "
        f"matched={emb_batch.n_proteins}/{len(emb_batch.requested_ids)} proteins "
        f"in {emb_batch.elapsed_sec:.2f}s"
    )
    if emb_batch.missing_ids:
        print(f"  [Note] {len(emb_batch.missing_ids)} ID(s) not in Swiss-Prot PDDB 2: {emb_batch.missing_ids}")

    # 3. Convert (if needed) and compare GPU vs CPU ONNX predictions per cluster
    temp_ctx = tempfile.TemporaryDirectory(prefix="proteo_prism_onnx_test_") if use_temp_onnx_dir else None
    try:
        results: list[ClusterParityResult] = []
        failures: list[str] = []

        for gm in gpu_models:
            print(f"\n--- Testing Cluster: {gm.cluster_id} ({gm.task}, splits={gm.active_splits}) ---")

            if temp_ctx is not None:
                target_onnx_dir = Path(temp_ctx.name) / gm.cluster_id
            elif onnx_root_dir is not None:
                cand = Path(onnx_root_dir).resolve()
                # Handle passing either `<onnx_models>/<cluster_id>` directly or `<onnx_models>/`
                if (cand / "metadata.json").exists() and len(gpu_models) == 1:
                    target_onnx_dir = cand
                else:
                    target_onnx_dir = cand / gm.cluster_id
            elif gm.experiment_dir is not None:
                target_onnx_dir = gm.experiment_dir / "onnx_models" / gm.cluster_id
            else:
                target_onnx_dir = gm.cluster_model_dir.parent / f"{gm.cluster_id}_onnx"

            if reconvert_onnx or not (target_onnx_dir / "metadata.json").exists():
                convert_cluster_to_onnx(
                    cluster_model_dir=gm.cluster_model_dir,
                    output_cluster_dir=target_onnx_dir,
                    experiment_dir=gm.experiment_dir,
                    data_dir=resolved_data_dir,
                    obo_path=resolved_obo,
                    verify=False,
                    overwrite=True,
                )

            om = ONNXClusterMetaModel.load(
                target_onnx_dir,
                providers=["CPUExecutionProvider"],
                verify_checksums=True,
            )

            # Structural metadata assertions
            if om.active_splits != gm.active_splits:
                raise AssertionError(
                    f"[{gm.cluster_id}] Split mismatch: GPU {gm.active_splits} != ONNX {om.active_splits}"
                )
            if om.feature_dim != gm.feature_dim or om.n_targets != gm.n_targets:
                raise AssertionError(
                    f"[{gm.cluster_id}] Dimension mismatch: GPU ({gm.feature_dim} -> {gm.n_targets}) "
                    f"!= ONNX ({om.feature_dim} -> {om.n_targets})"
                )
            if om.target_labels != gm.target_labels:
                raise AssertionError(
                    f"[{gm.cluster_id}] Target label sequence mismatch between GPU and ONNX meta-models."
                )

            # A. GPU inference (post-sigmoid + clip + split mean)
            t_gpu0 = time.perf_counter()
            gpu_ens, gpu_splits = gm.predict(
                emb_batch.poolings_map,
                normalize_go=False,
                return_split_predictions=True,
            )
            gpu_elapsed = round(time.perf_counter() - t_gpu0, 4)

            # B. CPU ONNX inference (post-sigmoid + clip + split mean)
            t_onnx0 = time.perf_counter()
            onnx_ens, onnx_splits = om.predict(
                emb_batch.poolings_map,
                normalize_go=False,
                return_split_predictions=True,
            )
            onnx_elapsed = round(time.perf_counter() - t_onnx0, 4)

            per_split_metrics: dict[str, ArrayParityMetrics] = {}
            for fk in gm.active_splits:
                sk = f"split_{fk}"
                m_split = compute_array_parity_metrics(
                    stage=f"{gm.cluster_id}:{sk}",
                    y_gpu=gpu_splits[sk],
                    y_onnx=onnx_splits[sk],
                    atol=atol,
                    rtol=rtol,
                    min_pearson=min_pearson,
                )
                per_split_metrics[sk] = m_split
                print(
                    f"  [{sk}] max_diff={m_split.max_abs_diff:.3e} | "
                    f"mean_diff={m_split.mean_abs_diff:.3e} | "
                    f"pearson={m_split.pearson_r:.8f} | {'PASS' if m_split.passed else 'FAIL'}"
                )
                if not m_split.passed:
                    failures.append(f"{gm.cluster_id}:{sk} (max_abs_diff={m_split.max_abs_diff:.3e})")

            ens_metrics = compute_array_parity_metrics(
                stage=f"{gm.cluster_id}:ensemble_mean",
                y_gpu=gpu_ens,
                y_onnx=onnx_ens,
                atol=atol,
                rtol=rtol,
                min_pearson=min_pearson,
            )
            print(
                f"  [ensemble_mean] max_diff={ens_metrics.max_abs_diff:.3e} | "
                f"mean_diff={ens_metrics.mean_abs_diff:.3e} | "
                f"pearson={ens_metrics.pearson_r:.8f} | "
                f"GPU={gpu_elapsed:.3f}s vs CPU_ONNX={onnx_elapsed:.3f}s | "
                f"{'PASS' if ens_metrics.passed else 'FAIL'}"
            )
            if not ens_metrics.passed:
                failures.append(
                    f"{gm.cluster_id}:ensemble_mean (max_abs_diff={ens_metrics.max_abs_diff:.3e})"
                )

            # C. Post-GO-Hierarchy Normalization parity (True-Path 3-way CAFA blend)
            go_norm_metrics: ArrayParityMetrics | None = None
            if not gm.is_deeploc and resolved_obo is not None and om.has_go_hierarchy:
                gpu_go_norm = gm.predict(emb_batch.poolings_map, normalize_go=True)
                onnx_go_norm = om.predict(emb_batch.poolings_map, normalize_go=True)
                go_norm_metrics = compute_array_parity_metrics(
                    stage=f"{gm.cluster_id}:post_go_hierarchy_norm",
                    y_gpu=gpu_go_norm,
                    y_onnx=onnx_go_norm,
                    atol=atol,
                    rtol=rtol,
                    min_pearson=min_pearson,
                )
                print(
                    f"  [post_go_norm]  max_diff={go_norm_metrics.max_abs_diff:.3e} | "
                    f"mean_diff={go_norm_metrics.mean_abs_diff:.3e} | "
                    f"pearson={go_norm_metrics.pearson_r:.8f} | "
                    f"{'PASS' if go_norm_metrics.passed else 'FAIL'}"
                )
                if not go_norm_metrics.passed:
                    failures.append(
                        f"{gm.cluster_id}:post_go_hierarchy_norm "
                        f"(max_abs_diff={go_norm_metrics.max_abs_diff:.3e})"
                    )

            cluster_passed = (
                all(m.passed for m in per_split_metrics.values())
                and ens_metrics.passed
                and (go_norm_metrics.passed if go_norm_metrics is not None else True)
            )
            results.append(
                ClusterParityResult(
                    cluster_id=gm.cluster_id,
                    task=gm.task,
                    active_splits=list(gm.active_splits),
                    n_proteins=emb_batch.n_proteins,
                    feature_dim=gm.feature_dim,
                    n_targets=gm.n_targets,
                    poolings=list(gm.poolings),
                    onnx_backend=om.backend_name,
                    gpu_time_sec=gpu_elapsed,
                    onnx_cpu_time_sec=onnx_elapsed,
                    per_split_metrics=per_split_metrics,
                    ensemble_mean_metrics=ens_metrics,
                    go_postprocessed_metrics=go_norm_metrics,
                    passed=cluster_passed,
                )
            )

            om.unload_sessions()
            gm.offload_to_cpu()

        if failures:
            raise AssertionError(
                f"GPU vs ONNX parity check failed on {len(failures)} stage(s) "
                f"(atol={atol:.1e}, rtol={rtol:.1e}): {', '.join(failures)}"
            )

        print(
            f"\n=== ALL PARITY CHECKS PASSED ({len(results)} cluster(s), "
            f"{emb_batch.n_proteins} HF proteins, atol={atol:.1e}) ==="
        )
        return emb_batch, results
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Test numerical parity between the GPU Python Py-Boost Meta-Model and the "
            "converted CPU ONNX Meta-Model using ID-filtered embeddings from Hugging Face PDDB 2."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    target_grp = parser.add_mutually_exclusive_group(required=False)
    target_grp.add_argument(
        "--cluster-model-dir",
        type=Path,
        default=None,
        help="Path to a single trained cluster directory (`<exp>/models/<cluster_id>`)",
    )
    target_grp.add_argument(
        "--experiment-dir",
        type=Path,
        default=None,
        help="Path to a Phase 1 experiment directory (`outputs/experiments/<exp_name>`)",
    )
    target_grp.add_argument(
        "--latest-experiment",
        action="store_true",
        help="Automatically test the most recent experiment under `outputs/experiments/` (default if none specified)",
    )

    prot_grp = parser.add_mutually_exclusive_group(required=False)
    prot_grp.add_argument(
        "--proteins",
        nargs="+",
        default=None,
        help="Explicit list of UniProtKB accessions to fetch from Hugging Face PDDB 2",
    )
    prot_grp.add_argument(
        "--proteins-file",
        type=Path,
        default=None,
        help="Path to a text file with one UniProtKB accession per line",
    )
    prot_grp.add_argument(
        "--sample-from-hf",
        type=int,
        default=None,
        help="Sample N valid protein IDs directly from Hugging Face PDDB 2 before running parity inference",
    )

    parser.add_argument(
        "--clusters",
        nargs="+",
        default=None,
        help="Optional subset of cluster IDs to test when `--experiment-dir` or `--latest-experiment` is used",
    )
    parser.add_argument(
        "--max-clusters",
        type=int,
        default=None,
        help="Optional cap on the number of clusters tested from an experiment",
    )
    parser.add_argument(
        "--onnx-dir",
        type=Path,
        default=None,
        help="Optional directory of pre-converted ONNX meta-model(s)",
    )
    parser.add_argument(
        "--temp-onnx",
        action="store_true",
        help="Always convert `.joblib` models into a fresh temporary ONNX folder for isolated testing",
    )
    parser.add_argument(
        "--reconvert",
        action="store_true",
        help="Force re-converting `.joblib` models to `.onnx` before running parity comparisons",
    )
    parser.add_argument(
        "--hf-repo",
        type=str,
        default=None,
        help="Optional explicit Hugging Face dataset repo (default: `pitagoras-alves/esm2_150-embeddings-uniprot_swissprot-pddb2`)",
    )
    parser.add_argument(
        "--hf-backend",
        choices=["auto", "local_pddb2", "polars_hf", "pyarrow_hffs", "datasets"],
        default="auto",
        help="Backend used for ID-filtered PDDB 2 Parquet querying ('auto' uses local data/pddb2/*.parquet first)",
    )
    parser.add_argument(
        "--strict-ids",
        action="store_true",
        help="Fail immediately if any requested UniProt ID is absent from PDDB 2",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data",
        help="Path to `./data` directory",
    )
    parser.add_argument(
        "--obo-path",
        type=Path,
        default=None,
        help="Optional explicit path to `go-basic.obo`",
    )
    parser.add_argument(
        "--no-download-obo",
        action="store_true",
        help="Do not automatically download `go-basic.obo` if missing locally",
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=1e-4,
        help="Maximum allowed absolute difference (`np.allclose` atol) between GPU and CPU ONNX scores",
    )
    parser.add_argument(
        "--rtol",
        type=float,
        default=1e-4,
        help="Relative tolerance (`np.allclose` rtol) between GPU and CPU ONNX scores",
    )
    parser.add_argument(
        "--min-pearson",
        type=float,
        default=0.99999,
        help="Minimum required Pearson correlation between flattened GPU and CPU ONNX score matrices",
    )
    parser.add_argument(
        "--save-report",
        type=Path,
        default=None,
        help="Optional path to save the detailed parity report as JSON",
    )
    return parser.parse_args()


def _resolve_protein_ids_from_args(args: argparse.Namespace) -> list[str]:
    if args.proteins:
        return [p.strip() for part in args.proteins for p in part.split(",") if p.strip()]
    if args.proteins_file is not None:
        return [
            ln.strip()
            for ln in args.proteins_file.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.lstrip().startswith("#")
        ]
    if args.sample_from_hf is not None:
        return sample_pddb2_protein_ids_from_hf(
            n_proteins=args.sample_from_hf,
            repo_id=args.hf_repo,
        )
    return list(DEFAULT_TEST_PROTEIN_IDS)


def _resolve_cluster_dirs_from_args(args: argparse.Namespace) -> list[Path]:
    if args.cluster_model_dir is not None:
        return [args.cluster_model_dir.resolve()]

    exp_dir = (
        args.experiment_dir.resolve()
        if args.experiment_dir is not None
        else _find_latest_experiment_dir(PROJECT_ROOT / "outputs" / "experiments")
    )
    models_root = exp_dir / "models"
    wanted = set(args.clusters) if args.clusters else None
    dirs = [
        d
        for d in sorted(models_root.iterdir(), key=lambda p: p.name)
        if d.is_dir()
        and any(d.glob("fold_*.joblib"))
        and (wanted is None or d.name in wanted)
    ]
    if args.max_clusters is not None and args.max_clusters > 0:
        dirs = dirs[: args.max_clusters]
    if not dirs:
        raise FileNotFoundError(f"No matching trained cluster folders found in {models_root}")
    return dirs


def main() -> None:
    args = parse_args()
    protein_ids = _resolve_protein_ids_from_args(args)
    cluster_dirs = _resolve_cluster_dirs_from_args(args)

    emb_batch, results = run_gpu_vs_onnx_parity_test(
        protein_ids=protein_ids,
        cluster_model_dirs=cluster_dirs,
        onnx_root_dir=args.onnx_dir,
        use_temp_onnx_dir=args.temp_onnx,
        reconvert_onnx=args.reconvert,
        data_dir=args.data_dir,
        obo_path=args.obo_path,
        allow_download_obo=not args.no_download_obo,
        hf_repo_id=args.hf_repo,
        hf_backend=args.hf_backend,
        strict_protein_ids=args.strict_ids,
        atol=args.atol,
        rtol=args.rtol,
        min_pearson=args.min_pearson,
    )

    if args.save_report is not None:
        payload: dict[str, Any] = {
            "hf_query": {
                "repo_id": emb_batch.repo_id,
                "backend_used": emb_batch.backend_used,
                "elapsed_sec": emb_batch.elapsed_sec,
                "requested_ids": emb_batch.requested_ids,
                "matched_ids": emb_batch.matched_ids,
                "missing_ids": emb_batch.missing_ids,
                "poolings": emb_batch.poolings,
            },
            "tolerances": {
                "atol": args.atol,
                "rtol": args.rtol,
                "min_pearson": args.min_pearson,
            },
            "clusters": [asdict(r) for r in results],
        }
        args.save_report.parent.mkdir(parents=True, exist_ok=True)
        args.save_report.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"Saved JSON parity report -> {args.save_report}")


if __name__ == "__main__":
    main()
