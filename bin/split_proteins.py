"""
Funcb CLI: Chronological Swiss-Prot Train/Test split + UniRef90-disjoint
StratifiedGroupKFold cross-validation splits + Mosaic overview figure.

Usage example:
    env/bin/python bin/split_proteins.py --test-perc 0.10 --n-splits 5
"""
import argparse
from datetime import date
import json
from pathlib import Path
import sys

import polars as pl

BIN_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BIN_DIR.parent
if str(BIN_DIR) not in sys.path:
    sys.path.insert(0, str(BIN_DIR))

from proteo_prism.go_data import VALID_EVIDENCE_COLS
from proteo_prism.split_plotting import plot_split_mosaic
from proteo_prism.splitting import SplitResult, build_protein_splits


def _write_id_list(path: Path, ids: list[str]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(ids) + ("\n" if ids else ""))


def _summarize_partition(sub_df: pl.DataFrame) -> dict:
    n = sub_df.height
    return {
        "n_proteins": n,
        "n_uniref90_clusters": int(sub_df["uniref90_id"].n_unique()) if n else 0,
        "date_min": sub_df["date_created"].min().isoformat() if n else None,
        "date_max": sub_df["date_created"].max().isoformat() if n else None,
        "n_mf": int(sub_df["has_mf"].sum()) if n else 0,
        "n_bp": int(sub_df["has_bp"].sum()) if n else 0,
        "n_cc": int(sub_df["has_cc"].sum()) if n else 0,
        "n_deeploc": int(sub_df["has_deeploc"].sum()) if n else 0,
        "n_explicit_neg": int(sub_df["has_any_neg"].sum()) if n else 0,
    }


def save_split_outputs(
    split_res: SplitResult,
    out_dir: Path,
    run_date: str,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    df = split_res.proteins_df

    parquet_path = out_dir / "protein_splits.parquet"
    df.write_parquet(parquet_path)

    train_df = df.filter(pl.col("partition") == "train").sort("id")
    test_df = df.filter(pl.col("partition") == "test").sort("id")

    _write_id_list(out_dir / "train_ids.txt", train_df["id"].to_list())
    _write_id_list(out_dir / "test_ids.txt", test_df["id"].to_list())

    folds_summary: dict[str, dict] = {}
    for k in range(split_res.n_splits):
        fold_df = train_df.filter(pl.col("split_id") == k).sort("id")
        _write_id_list(out_dir / f"split_{k}_ids.txt", fold_df["id"].to_list())
        folds_summary[f"split_{k}"] = _summarize_partition(fold_df)

    mosaic_path = out_dir / "split_mosaic.png"
    plot_split_mosaic(split_res, mosaic_path)

    summary = {
        "parameters": {
            "test_perc_requested": split_res.test_perc_requested,
            "test_perc_actual": round(split_res.test_perc_actual, 6),
            "n_splits": split_res.n_splits,
            "seed": split_res.seed,
            "date": run_date,
            "include_deeploc": split_res.include_deeploc,
            "evidence_cols": split_res.evidence_cols,
            "fold_algorithm": split_res.algorithm_name,
            "time_cutoff_date": split_res.cutoff_date,
            "time_cutoff_is_pure_date": split_res.cutoff_is_exact_date,
        },
        "integrity_checks": {
            "inter_fold_uniref90_overlap": split_res.inter_fold_uniref_overlap,
            "excluded_missing_date_proteins": split_res.excluded_missing_date_count,
            "train_max_date_le_test_min_date": bool(
                train_df["date_created"].max() <= test_df["date_created"].min()
            ),
            "test_novel_uniref90_proteins": split_res.test_novel_uniref_proteins,
            "test_shared_uniref90_proteins": split_res.test_shared_uniref_proteins,
            "test_novel_uniref90_rate": round(
                split_res.test_novel_uniref_proteins / test_df.height, 6
            )
            if test_df.height
            else 0.0,
        },
        "totals": _summarize_partition(df),
        "train": _summarize_partition(train_df),
        "test": _summarize_partition(test_df),
        "train_splits": folds_summary,
    }

    summary_path = out_dir / "split_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Funcb chronological Train/Test split and UniRef90-disjoint folds.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--test-perc",
        type=float,
        default=0.10,
        help="Target fraction of proteins in the chronological Test set (recommended: 0.05 to 0.15)",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=5,
        help="Number of UniRef90-disjoint cross-validation splits within Train",
    )
    parser.add_argument(
        "--date",
        type=str,
        default=date.today().isoformat(),
        help="Date tag (YYYY-MM-DD) used in output directory name",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for StratifiedGroupKFold shuffling",
    )
    parser.add_argument(
        "--evidence-cols",
        nargs="+",
        default=VALID_EVIDENCE_COLS,
        help="PDDB 2 GO evidence columns considered valid for protein eligibility",
    )
    parser.add_argument(
        "--no-deeploc",
        action="store_true",
        help="Exclude DeepLoc-only proteins when collecting the eligible protein universe",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data",
        help="Path to data directory containing pddb2/, swissprot_dates.parquet, and uniref90_clusters.parquet",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Explicit output directory "
            "(defaults to outputs/splits/protein_split-test_perc={TEST_PERC}-splits={N_SPLITS}-{DATE})"
        ),
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    test_perc_tag = f"{args.test_perc:.2f}"
    out_dir = args.output_dir or (
        PROJECT_ROOT
        / "outputs"
        / "splits"
        / f"protein_split-test_perc={test_perc_tag}-splits={args.n_splits}-{args.date}"
    )

    print(
        f"Building protein split (test_perc={args.test_perc:.2f}, n_splits={args.n_splits}, "
        f"include_deeploc={not args.no_deeploc}) ..."
    )
    split_res = build_protein_splits(
        data_dir=args.data_dir,
        test_perc=args.test_perc,
        n_splits=args.n_splits,
        seed=args.seed,
        evidence_cols=args.evidence_cols,
        include_deeploc=not args.no_deeploc,
    )
    summary = save_split_outputs(split_res, out_dir=out_dir, run_date=args.date)

    print(f"\nSaved split outputs to: {out_dir}")
    print(f"  Total eligible proteins : {summary['totals']['n_proteins']:,}")
    print(
        f"  Train proteins          : {summary['train']['n_proteins']:,} "
        f"({summary['train']['n_uniref90_clusters']:,} UniRef90 clusters)"
    )
    print(
        f"  Test proteins           : {summary['test']['n_proteins']:,} "
        f"({100.0 * summary['parameters']['test_perc_actual']:.2f}%, cutoff >= {summary['parameters']['time_cutoff_date']})"
    )
    print(
        f"  Inter-fold UniRef90 leak: {summary['integrity_checks']['inter_fold_uniref90_overlap']} clusters"
    )
    for k, f_stats in summary["train_splits"].items():
        print(
            f"    {k}: {f_stats['n_proteins']:,} proteins | "
            f"{f_stats['n_uniref90_clusters']:,} UniRef90 clusters"
        )

