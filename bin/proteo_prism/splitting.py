"""
Funcb: Chronological Swiss-Prot Train/Test splitting and homology-disjoint
UniRef90 cross-validation fold assignment via StratifiedGroupKFold.
"""
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

from proteo_prism.go_data import (
    NEGATIVE_EVIDENCE_COLS,
    POSITIVE_EVIDENCE_COLS,
    VALID_EVIDENCE_COLS,
)


@dataclass
class SplitResult:
    proteins_df: pl.DataFrame
    test_perc_requested: float
    test_perc_actual: float
    n_splits: int
    cutoff_date: str
    cutoff_is_exact_date: bool
    algorithm_name: str
    seed: int
    include_deeploc: bool
    evidence_cols: list[str]
    excluded_missing_date_count: int
    inter_fold_uniref_overlap: int
    test_novel_uniref_proteins: int
    test_shared_uniref_proteins: int


def _load_ontology_presence(
    parquet_path: Path,
    ont_prefix: str,
    pos_cols: list[str],
    neg_cols: list[str],
) -> pl.DataFrame:
    """Return protein IDs that have >=1 valid annotation in `parquet_path` with pos/neg flags."""
    use_cols = ["id", *pos_cols, *neg_cols]
    df = pl.read_parquet(parquet_path, columns=use_cols)

    pos_expr = (
        pl.any_horizontal([pl.col(c).list.len() > 0 for c in pos_cols])
        if pos_cols
        else pl.lit(False)
    )
    neg_expr = (
        pl.any_horizontal([pl.col(c).list.len() > 0 for c in neg_cols])
        if neg_cols
        else pl.lit(False)
    )

    return (
        df.select(
            pl.col("id"),
            pos_expr.alias(f"has_{ont_prefix}_pos"),
            neg_expr.alias(f"has_{ont_prefix}_neg"),
        )
        .with_columns(
            (pl.col(f"has_{ont_prefix}_pos") | pl.col(f"has_{ont_prefix}_neg")).alias(
                f"has_{ont_prefix}"
            )
        )
        .filter(pl.col(f"has_{ont_prefix}"))
    )


def collect_eligible_proteins(
    pddb2_dir: Path,
    evidence_cols: list[str] | None = None,
    include_deeploc: bool = True,
) -> pl.DataFrame:
    """
    Extract all Swiss-Prot proteins with >=1 valid annotation across MF, BP, CC
    (and DeepLoc when `include_deeploc=True`), recording per-task boolean flags.
    """
    evi_cols = evidence_cols or VALID_EVIDENCE_COLS
    pos_cols = [c for c in evi_cols if c in POSITIVE_EVIDENCE_COLS or not c.endswith("_not")]
    neg_cols = [c for c in evi_cols if c not in pos_cols]

    mf_df = _load_ontology_presence(pddb2_dir / "go.mf.parquet", "mf", pos_cols, neg_cols)
    bp_df = _load_ontology_presence(pddb2_dir / "go.bp.parquet", "bp", pos_cols, neg_cols)
    cc_df = _load_ontology_presence(pddb2_dir / "go.cc.parquet", "cc", pos_cols, neg_cols)

    merged = (
        mf_df.join(bp_df, on="id", how="full", coalesce=True)
        .join(cc_df, on="id", how="full", coalesce=True)
    )

    if include_deeploc:
        dl_path = pddb2_dir / "deeploc.parquet"
        dl_df = pl.read_parquet(dl_path, columns=["id"]).unique().with_columns(
            pl.lit(True).alias("has_deeploc")
        )
        merged = merged.join(dl_df, on="id", how="full", coalesce=True)
    else:
        merged = merged.with_columns(pl.lit(False).alias("has_deeploc"))

    bool_cols = [
        "has_mf_pos",
        "has_mf_neg",
        "has_mf",
        "has_bp_pos",
        "has_bp_neg",
        "has_bp",
        "has_cc_pos",
        "has_cc_neg",
        "has_cc",
        "has_deeploc",
    ]
    merged = (
        merged.with_columns([pl.col(c).fill_null(False) for c in bool_cols])
        .with_columns(
            (
                pl.col("has_mf_neg") | pl.col("has_bp_neg") | pl.col("has_cc_neg")
            ).alias("has_any_neg"),
            (
                pl.when(pl.col("has_mf") & pl.col("has_bp") & pl.col("has_cc"))
                .then(pl.lit("MF + BP + CC"))
                .when(pl.col("has_bp") & pl.col("has_cc"))
                .then(pl.lit("BP + CC"))
                .when(pl.col("has_mf") & pl.col("has_bp"))
                .then(pl.lit("MF + BP"))
                .when(pl.col("has_mf") & pl.col("has_cc"))
                .then(pl.lit("MF + CC"))
                .when(pl.col("has_bp"))
                .then(pl.lit("BP only"))
                .when(pl.col("has_cc"))
                .then(pl.lit("CC only"))
                .when(pl.col("has_mf"))
                .then(pl.lit("MF only"))
                .otherwise(pl.lit("DeepLoc only"))
            ).alias("ontology_profile"),
        )
        .sort("id")
    )
    return merged


def _select_time_cutoff(
    df: pl.DataFrame,
    test_perc: float,
    exact_date_tolerance: float = 0.0075,
) -> tuple[pl.Series, date, bool]:
    """
    Partition sorted eligible proteins chronologically into Train and Test.

    If a discrete Swiss-Prot release date `D` yields a test fraction within
    `±exact_date_tolerance` of `test_perc`, use the pure date rule `date_created >= D`.
    Otherwise, cut at the boundary release date `D_cut` and keep UniRef90 clusters
    on `D_cut` together until reaching `round(N * test_perc)`.
    """
    n_total = df.height
    target_n_test = int(round(n_total * test_perc))
    if target_n_test <= 0 or target_n_test >= n_total:
        raise ValueError(f"Invalid target test size {target_n_test} for {n_total} proteins.")

    # Aggregate counts per date_created in descending chronological order
    date_counts = (
        df.group_by("date_created")
        .len()
        .sort("date_created", descending=True)
        .with_columns(pl.col("len").cum_sum().alias("cum_test"))
    )

    dates_list = date_counts["date_created"].to_list()
    cum_list = date_counts["cum_test"].to_list()

    best_idx = int(np.argmin([abs(c - target_n_test) for c in cum_list]))
    best_date = dates_list[best_idx]
    best_cum = cum_list[best_idx]

    if abs((best_cum / n_total) - test_perc) <= exact_date_tolerance:
        is_test = df["date_created"] >= best_date
        return is_test, best_date, True

    # Find the boundary date where cumulative count crosses target_n_test
    cross_idx = next(i for i, c in enumerate(cum_list) if c >= target_n_test)
    boundary_date = dates_list[cross_idx]
    strictly_newer_mask = df["date_created"] > boundary_date
    n_strictly_newer = int(strictly_newer_mask.sum())
    needed_from_boundary = target_n_test - n_strictly_newer

    boundary_df = (
        df.filter(pl.col("date_created") == boundary_date)
        .group_by("uniref90_id")
        .agg(pl.len().alias("c_len"), pl.col("id").min().alias("min_id"))
        .sort(["min_id"], descending=True)
    )

    chosen_clusters: set[str] = set()
    acc = 0
    for cid, c_len, _ in boundary_df.iter_rows():
        if acc + c_len <= needed_from_boundary or acc == 0:
            chosen_clusters.add(cid)
            acc += c_len
        if acc >= needed_from_boundary:
            break

    is_test = strictly_newer_mask | (
        (df["date_created"] == boundary_date) & df["uniref90_id"].is_in(chosen_clusters)
    )
    return is_test, boundary_date, False


def build_protein_splits(
    data_dir: Path,
    test_perc: float = 0.10,
    n_splits: int = 5,
    seed: int = 42,
    evidence_cols: list[str] | None = None,
    include_deeploc: bool = True,
) -> SplitResult:
    """
    Build the complete Funcb protein split:
      1. Extract eligible proteins across PDDB 2 MF, BP, CC (7 valid evidence columns) + DeepLoc.
      2. Join Swiss-Prot `date_created` and `UniRef90` cluster memberships.
      3. Perform chronological Train/Test split (`test_perc`).
      4. Partition Train into `n_splits` UniRef90-disjoint splits via `StratifiedGroupKFold`.
    """
    if not (0.01 <= test_perc <= 0.50):
        raise ValueError(f"test_perc must be in [0.01, 0.50], got {test_perc}")
    if n_splits < 2:
        raise ValueError(f"n_splits must be >= 2, got {n_splits}")

    pddb2_dir = data_dir / "pddb2"
    dates_path = data_dir / "swissprot_dates.parquet"
    uniref_path = data_dir / "uniref90_clusters.parquet"

    if not dates_path.exists() or not uniref_path.exists():
        raise FileNotFoundError(
            f"Missing {dates_path} or {uniref_path}. Run bin/download_protein_metadata.py first."
        )

    evi_cols = evidence_cols or VALID_EVIDENCE_COLS
    eligible_df = collect_eligible_proteins(
        pddb2_dir=pddb2_dir,
        evidence_cols=evi_cols,
        include_deeploc=include_deeploc,
    )

    dates_df = pl.read_parquet(dates_path, columns=["id", "date_created", "reviewed"])
    uniref_exploded = (
        pl.read_parquet(
            uniref_path,
            columns=["cluster_id", "member_ids", "n_swissprot_members"],
        )
        .explode("member_ids")
        .rename({"member_ids": "id", "cluster_id": "uniref90_id"})
    )

    joined = eligible_df.join(dates_df, on="id", how="left").join(
        uniref_exploded, on="id", how="left"
    )

    # Fill any rare unmapped UniRef90 ID deterministically as singleton
    joined = joined.with_columns(
        pl.coalesce([pl.col("uniref90_id"), pl.lit("UniRef90_") + pl.col("id")]).alias(
            "uniref90_id"
        ),
        pl.col("n_swissprot_members").fill_null(1),
    )

    excluded_missing_date_count = int(joined["date_created"].is_null().sum())
    if excluded_missing_date_count > 0:
        joined = joined.filter(pl.col("date_created").is_not_null())

    # Recompute exact UniRef90 cluster size within the eligible dataset as well
    eligible_cluster_sizes = joined.group_by("uniref90_id").agg(
        pl.len().cast(pl.UInt32).alias("n_eligible_cluster_members")
    )
    joined = joined.join(eligible_cluster_sizes, on="uniref90_id", how="left").sort(
        ["date_created", "uniref90_id", "id"]
    )

    is_test_series, cutoff_date, cutoff_is_exact = _select_time_cutoff(joined, test_perc=test_perc)
    joined = joined.with_columns(
        pl.when(is_test_series).then(pl.lit("test")).otherwise(pl.lit("train")).alias("partition")
    )

    train_df = joined.filter(pl.col("partition") == "train").sort("id")
    test_df = joined.filter(pl.col("partition") == "test").sort("id")

    # Build multi-task stratification target for StratifiedGroupKFold
    raw_strata = (
        train_df.select(
            (
                pl.col("ontology_profile")
                + pl.when(pl.col("has_deeploc")).then(pl.lit("|DL")).otherwise(pl.lit(""))
                + pl.when(pl.col("has_any_neg")).then(pl.lit("|NEG")).otherwise(pl.lit(""))
            ).alias("stratum")
        )["stratum"]
        .to_list()
    )

    # Merge any ultra-rare stratum with fewer than n_splits distinct groups into the mode stratum
    stratum_groups: dict[str, set[str]] = {}
    groups_list = train_df["uniref90_id"].to_list()
    for s_label, g_id in zip(raw_strata, groups_list):
        stratum_groups.setdefault(s_label, set()).add(g_id)

    largest_stratum = max(stratum_groups, key=lambda k: len(stratum_groups[k]))
    clean_strata = np.array(
        [s if len(stratum_groups[s]) >= n_splits else largest_stratum for s in raw_strata]
    )
    groups_arr = np.array(groups_list)
    dummy_x = np.zeros((train_df.height, 1), dtype=np.int8)

    unique_strata = set(clean_strata.tolist())
    if len(unique_strata) >= 2:
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        algorithm_name = "StratifiedGroupKFold (scikit-learn)"
        split_iter = splitter.split(dummy_x, clean_strata, groups=groups_arr)
    else:
        splitter = GroupKFold(n_splits=n_splits)
        algorithm_name = "GroupKFold (scikit-learn)"
        split_iter = splitter.split(dummy_x, groups=groups_arr)

    fold_assignments = np.full(train_df.height, -1, dtype=np.int32)
    for fold_idx, (_, val_idx) in enumerate(split_iter):
        fold_assignments[val_idx] = fold_idx

    if np.any(fold_assignments < 0):
        raise RuntimeError("Some training proteins were not assigned to any split!")

    # Verify mathematically that 0 UniRef90 clusters overlap across any pair of train splits
    clusters_per_fold: list[set[str]] = [set() for _ in range(n_splits)]
    for g_id, f_idx in zip(groups_list, fold_assignments.tolist()):
        clusters_per_fold[f_idx].add(g_id)

    inter_fold_overlap = 0
    for i in range(n_splits):
        for j in range(i + 1, n_splits):
            inter_fold_overlap += len(clusters_per_fold[i] & clusters_per_fold[j])
    if inter_fold_overlap != 0:
        raise AssertionError(
            f"UniRef90 group leakage detected across train splits: {inter_fold_overlap} shared clusters!"
        )

    train_uniref_set = set(groups_list)
    train_df = train_df.with_columns(
        pl.Series("split_id", fold_assignments, dtype=pl.Int32),
        (pl.lit("split_") + pl.Series(fold_assignments).cast(pl.String)).alias("split_label"),
        pl.lit(False).alias("is_novel_uniref90_vs_train"),
    )

    test_df = test_df.with_columns(
        pl.lit(-1, dtype=pl.Int32).alias("split_id"),
        pl.lit("test").alias("split_label"),
        (~pl.col("uniref90_id").is_in(train_uniref_set)).alias("is_novel_uniref90_vs_train"),
    )

    test_novel_count = int(test_df["is_novel_uniref90_vs_train"].sum())
    test_shared_count = test_df.height - test_novel_count

    full_df = pl.concat([train_df, test_df]).sort("id")
    actual_test_perc = test_df.height / full_df.height

    return SplitResult(
        proteins_df=full_df,
        test_perc_requested=test_perc,
        test_perc_actual=actual_test_perc,
        n_splits=n_splits,
        cutoff_date=cutoff_date.isoformat(),
        cutoff_is_exact_date=cutoff_is_exact,
        algorithm_name=algorithm_name,
        seed=seed,
        include_deeploc=include_deeploc,
        evidence_cols=evi_cols,
        excluded_missing_date_count=excluded_missing_date_count,
        inter_fold_uniref_overlap=inter_fold_overlap,
        test_novel_uniref_proteins=test_novel_count,
        test_shared_uniref_proteins=test_shared_count,
    )

