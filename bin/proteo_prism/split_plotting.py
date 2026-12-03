"""
Mosaic (Marimekko) and diagnostic figure explaining the Funcb protein split:
  - Panel A: Variable-width Mosaic Map of all partitions (Train Splits 0..K-1 + Test)
             by functional ontology coverage (MF, BP, CC, DeepLoc).
  - Panel B: Swiss-Prot chronological publication timeline & Train/Test cutoff.
  - Panel C: Variable-width Mosaic Map of UniRef90 homology cluster size regimes
             across partitions + verified 0% inter-fold leakage summary.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from proteo_prism.splitting import SplitResult

ONTOLOGY_PROFILE_ORDER = [
    ("MF + BP + CC", "#1d4e89", "white"),
    ("BP + CC", "#337ca0", "white"),
    ("MF + BP", "#2a9d8f", "white"),
    ("MF + CC", "#68b684", "#18221f"),
    ("BP only", "#e9c46a", "#222222"),
    ("MF only", "#f4a261", "#222222"),
    ("CC only", "#e76f51", "white"),
    ("DeepLoc only", "#8d6a9f", "white"),
]

HOMOLOGY_TIER_ORDER = [
    ("Singleton (1 member)", "#264653", "white"),
    ("Small cluster (2–4)", "#2a9d8f", "white"),
    ("Medium cluster (5–19)", "#e9c46a", "#222222"),
    ("Large family (≥ 20)", "#e76f51", "white"),
]


def _compute_mosaic_x_spans(
    counts: list[int],
    inner_gap: float = 0.007,
    train_test_gap: float = 0.026,
) -> tuple[list[tuple[float, float]], float]:
    """
    Compute [x0, x1] intervals in [0, 1] proportional to `counts`, where the last
    element is `Test` separated by `train_test_gap` from the `N_SPLITS` train splits.
    Returns `(spans, divider_x)`.
    """
    n_cols = len(counts)
    total_count = sum(counts)
    total_gap = inner_gap * max(0, n_cols - 2) + train_test_gap
    usable_width = 1.0 - total_gap

    spans: list[tuple[float, float]] = []
    cursor = 0.0
    divider_x = 0.0
    for idx, c in enumerate(counts):
        w = usable_width * (c / total_count) if total_count > 0 else usable_width / n_cols
        spans.append((cursor, cursor + w))
        cursor += w
        if idx == n_cols - 2:
            divider_x = cursor + train_test_gap / 2.0
            cursor += train_test_gap
        elif idx < n_cols - 2:
            cursor += inner_gap
    return spans, divider_x


def _draw_mosaic_panel(
    ax: plt.Axes,
    partition_keys: list[str],
    partition_titles: list[str],
    partition_counts: list[int],
    category_specs: list[tuple[str, str, str]],
    counts_matrix: dict[str, dict[str, int]],
    min_inline_pct: float = 6.5,
    show_col_totals: bool = True,
    inline_fontsize: float = 8.5,
) -> tuple[list[Patch], float, list[tuple[float, float]]]:
    total_proteins = sum(partition_counts)
    spans, divider_x = _compute_mosaic_x_spans(partition_counts)

    # Filter out categories that have 0 proteins across the entire dataset
    active_specs = [
        spec
        for spec in category_specs
        if sum(counts_matrix[p].get(spec[0], 0) for p in partition_keys) > 0
    ]

    for col_idx, p_key in enumerate(partition_keys):
        x0, x1 = spans[col_idx]
        width = x1 - x0
        col_total = partition_counts[col_idx]
        if col_total == 0:
            continue

        y_cursor = 0.0
        for cat_name, face_color, text_color in active_specs:
            cat_count = counts_matrix[p_key].get(cat_name, 0)
            if cat_count <= 0:
                continue
            pct = 100.0 * cat_count / col_total
            rect = Rectangle(
                (x0, y_cursor),
                width,
                pct,
                facecolor=face_color,
                edgecolor="white",
                linewidth=1.6,
                zorder=2,
            )
            ax.add_patch(rect)

            if pct >= min_inline_pct and width >= 0.055:
                ax.text(
                    x0 + width / 2.0,
                    y_cursor + pct / 2.0,
                    f"{pct:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=inline_fontsize,
                    fontweight="bold",
                    color=text_color,
                    zorder=4,
                )
            y_cursor += pct

        if show_col_totals:
            share_pct = 100.0 * col_total / total_proteins
            ax.text(
                x0 + width / 2.0,
                101.6,
                f"{partition_titles[col_idx]}\n{col_total:,} ({share_pct:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=8.8,
                fontweight="bold",
                color="#1f2421" if p_key != "test" else "#9e2a2b",
            )
        else:
            ax.text(
                x0 + width / 2.0,
                101.4,
                partition_titles[col_idx],
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color="#1f2421" if p_key != "test" else "#9e2a2b",
            )

    # Vertical dashed divider separating Train splits from Test
    ax.plot(
        [divider_x, divider_x],
        [0, 106],
        color="#555555",
        linestyle="--",
        linewidth=1.3,
        zorder=5,
        clip_on=False,
    )

    ax.set_xlim(-0.005, 1.005)
    ax.set_ylim(0, 100)
    ax.set_xticks([])
    ax.set_ylabel("Composition (%)", fontsize=10.5, fontweight="bold", color="#222222")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_color("#444444")

    legend_handles: list[Patch] = []
    for cat_name, face_color, _ in reversed(active_specs):
        cat_sum = sum(counts_matrix[p].get(cat_name, 0) for p in partition_keys)
        cat_pct = 100.0 * cat_sum / total_proteins if total_proteins else 0.0
        legend_handles.append(
            Patch(
                facecolor=face_color,
                edgecolor="white",
                linewidth=0.8,
                label=f"{cat_name} ({cat_pct:.1f}%)",
            )
        )

    return legend_handles, divider_x, spans


def plot_split_mosaic(split_res: SplitResult, out_path: Path) -> None:
    """Render the multi-panel Mosaic & Diagnostic Figure explaining the Funcb split."""
    df = split_res.proteins_df
    n_splits = split_res.n_splits
    total_n = df.height
    train_n = int((df["partition"] == "train").sum())
    test_n = int((df["partition"] == "test").sum())

    partition_keys = [f"split_{i}" for i in range(n_splits)] + ["test"]
    partition_titles = [f"Split {i}" for i in range(n_splits)] + ["Test"]
    partition_counts = [
        int((df["split_label"] == k).sum()) for k in partition_keys
    ]

    # 1. Build counts matrix for Panel A (Functional Ontology Mosaic)
    ont_counts_df = (
        df.group_by(["split_label", "ontology_profile"]).len()
    )
    ont_matrix: dict[str, dict[str, int]] = {k: {} for k in partition_keys}
    for s_lbl, ont_prof, cnt in ont_counts_df.iter_rows():
        if s_lbl in ont_matrix:
            ont_matrix[s_lbl][ont_prof] = int(cnt)

    # 2. Build counts matrix for Panel C (UniRef90 Homology Cluster Size Mosaic)
    df_with_tier = df.with_columns(
        pl.when(pl.col("n_eligible_cluster_members") == 1)
        .then(pl.lit("Singleton (1 member)"))
        .when(pl.col("n_eligible_cluster_members") <= 4)
        .then(pl.lit("Small cluster (2–4)"))
        .when(pl.col("n_eligible_cluster_members") <= 19)
        .then(pl.lit("Medium cluster (5–19)"))
        .otherwise(pl.lit("Large family (≥ 20)"))
        .alias("homology_tier")
    )
    hom_counts_df = df_with_tier.group_by(["split_label", "homology_tier"]).len()
    hom_matrix: dict[str, dict[str, int]] = {k: {} for k in partition_keys}
    for s_lbl, h_tier, cnt in hom_counts_df.iter_rows():
        if s_lbl in hom_matrix:
            hom_matrix[s_lbl][h_tier] = int(cnt)

    fig = plt.figure(figsize=(16.5, 11.8), facecolor="white")
    gs = gridspec.GridSpec(
        2,
        2,
        height_ratios=[1.25, 1.0],
        width_ratios=[1.08, 1.0],
        top=0.84,
        bottom=0.06,
        hspace=0.40,
        wspace=0.25,
    )

    # =========================================================================
    # PANEL A: Main Mosaic Map (Ontology Coverage across All 6 Partitions)
    # =========================================================================
    ax_a = fig.add_subplot(gs[0, :])
    handles_a, _, spans_a = _draw_mosaic_panel(
        ax=ax_a,
        partition_keys=partition_keys,
        partition_titles=partition_titles,
        partition_counts=partition_counts,
        category_specs=ONTOLOGY_PROFILE_ORDER,
        counts_matrix=ont_matrix,
        min_inline_pct=5.8,
        show_col_totals=True,
        inline_fontsize=8.8,
    )

    # Group header banners above Train Splits (0..K-1) and Test
    train_x0 = spans_a[0][0]
    train_x1 = spans_a[-2][1]
    test_x0, test_x1 = spans_a[-1]

    train_banner = FancyBboxPatch(
        (train_x0, 111.5),
        train_x1 - train_x0,
        7.5,
        boxstyle="round,pad=0.002,rounding_size=0.008",
        facecolor="#e8f0f8",
        edgecolor="#2b5c8f",
        linewidth=1.1,
        clip_on=False,
    )
    ax_a.add_patch(train_banner)
    ax_a.text(
        (train_x0 + train_x1) / 2.0,
        115.25,
        f"Training Pool — {n_splits} UniRef90-Disjoint Folds via {split_res.algorithm_name} "
        f"({train_n:,} proteins, {100.0 * train_n / total_n:.1f}%)",
        ha="center",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        color="#183a5a",
        clip_on=False,
    )

    test_banner = FancyBboxPatch(
        (test_x0, 111.5),
        test_x1 - test_x0,
        7.5,
        boxstyle="round,pad=0.002,rounding_size=0.008",
        facecolor="#fdeaea",
        edgecolor="#b23a3a",
        linewidth=1.1,
        clip_on=False,
    )
    ax_a.add_patch(test_banner)
    ax_a.text(
        (test_x0 + test_x1) / 2.0,
        115.25,
        f"Time-Split\n(≥ {split_res.cutoff_date})",
        ha="center",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color="#8c1d1d",
        clip_on=False,
    )

    deeploc_total = int(df["has_deeploc"].sum())
    neg_total = int(df["has_any_neg"].sum())
    ax_a.set_title(
        f"A. Functional Task Mosaic Across Partitions "
        f"(N = {total_n:,} Swiss-Prot proteins | DeepLoc: {deeploc_total:,} | Explicit NOTs: {neg_total:,})",
        fontsize=12,
        fontweight="bold",
        loc="left",
        y=1.23,
        color="#111111",
    )
    ax_a.legend(
        handles=handles_a,
        title="Annotation Profile\n(Global Share)",
        title_fontsize=8.8,
        fontsize=8.3,
        loc="center left",
        bbox_to_anchor=(1.008, 0.5),
        frameon=True,
        facecolor="#fafafa",
        edgecolor="#dcdcdc",
    )

    # =========================================================================
    # PANEL B: Chronological Time-Split (Swiss-Prot Publication Year)
    # =========================================================================
    ax_b = fig.add_subplot(gs[1, 0])
    yearly = (
        df.with_columns(pl.col("date_created").dt.year().alias("pub_year"))
        .group_by(["pub_year", "partition"])
        .len()
    )
    all_years = sorted(df["date_created"].dt.year().unique().to_list())
    min_year, max_year = min(all_years), max(all_years)
    year_grid = np.arange(min_year, max_year + 1)

    train_by_year = {y: 0 for y in year_grid}
    test_by_year = {y: 0 for y in year_grid}
    for yr, part, cnt in yearly.iter_rows():
        if part == "train":
            train_by_year[int(yr)] = int(cnt)
        else:
            test_by_year[int(yr)] = int(cnt)

    tr_vals = np.array([train_by_year[y] for y in year_grid], dtype=float)
    te_vals = np.array([test_by_year[y] for y in year_grid], dtype=float)

    ax_b.bar(
        year_grid,
        tr_vals,
        color="#2b5c8f",
        alpha=0.88,
        width=0.82,
        label=f"Train ({train_n:,} proteins)",
        zorder=2,
    )
    ax_b.bar(
        year_grid,
        te_vals,
        bottom=tr_vals,
        color="#d94841",
        alpha=0.92,
        width=0.82,
        label=f"Test ({test_n:,} proteins)",
        zorder=3,
    )

    cutoff_year_float = (
        int(split_res.cutoff_date[:4])
        + (int(split_res.cutoff_date[5:7]) - 1) / 12.0
        + (int(split_res.cutoff_date[8:10]) - 1) / 365.25
    )
    ax_b.axvline(
        cutoff_year_float,
        color="#8c1d1d",
        linestyle="--",
        linewidth=1.6,
        zorder=5,
    )

    # Cumulative % curve on secondary axis
    ax_b_cum = ax_b.twinx()
    cum_pct = 100.0 * np.cumsum(tr_vals + te_vals) / total_n
    ax_b_cum.plot(
        year_grid,
        cum_pct,
        color="#222222",
        linewidth=1.5,
        linestyle="-",
        alpha=0.75,
        label="Cumulative proteins (%)",
        zorder=4,
    )
    ax_b_cum.axhline(
        100.0 * train_n / total_n,
        color="#8c1d1d",
        linestyle=":",
        linewidth=1.0,
        alpha=0.65,
    )
    ax_b_cum.set_ylim(0, 105)
    ax_b_cum.set_ylabel("Cumulative Share (%)", fontsize=9.5, fontweight="bold", color="#333333")
    ax_b_cum.spines["top"].set_visible(False)

    ax_b.set_xlabel("Swiss-Prot Creation / Publication Year", fontsize=10, fontweight="bold")
    ax_b.set_ylabel("Annotated Proteins per Year", fontsize=10, fontweight="bold")
    ax_b.set_title(
        f"B. Chronological Train / Test Cutoff ({split_res.cutoff_date})",
        fontsize=11.5,
        fontweight="bold",
        loc="left",
        pad=10,
    )
    ax_b.grid(True, axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax_b.spines["top"].set_visible(False)

    # Callout box in upper-left of Panel B
    h1, l1 = ax_b.get_legend_handles_labels()
    h2, l2 = ax_b_cum.get_legend_handles_labels()
    ax_b.legend(
        h1 + h2,
        l1 + l2,
        loc="upper left",
        fontsize=8.3,
        framealpha=0.92,
        facecolor="white",
        edgecolor="#cccccc",
    )

    # =========================================================================
    # PANEL C: UniRef90 Homology Cluster Mosaic & Zero-Leakage Verification
    # =========================================================================
    ax_c = fig.add_subplot(gs[1, 1])
    handles_c, _, _ = _draw_mosaic_panel(
        ax=ax_c,
        partition_keys=partition_keys,
        partition_titles=partition_titles,
        partition_counts=partition_counts,
        category_specs=HOMOLOGY_TIER_ORDER,
        counts_matrix=hom_matrix,
        min_inline_pct=7.0,
        show_col_totals=False,
        inline_fontsize=8.2,
    )

    n_train_clusters = int(
        df.filter(pl.col("partition") == "train")["uniref90_id"].n_unique()
    )
    novel_pct = (
        100.0 * split_res.test_novel_uniref_proteins / test_n if test_n > 0 else 0.0
    )
    ax_c.set_title(
        f"C. UniRef90 Cluster Size Mosaic\n"
        f"({n_train_clusters:,} Train clusters | Inter-fold overlap: {split_res.inter_fold_uniref_overlap} | "
        f"Test novel UniRef90: {novel_pct:.1f}%)",
        fontsize=11.0,
        fontweight="bold",
        loc="left",
        pad=22,
    )
    ax_c.legend(
        handles=handles_c,
        title="UniRef90 Cluster Size\n(in Eligible Set)",
        title_fontsize=8.5,
        fontsize=8.0,
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        frameon=True,
        facecolor="#fafafa",
        edgecolor="#dcdcdc",
    )

    fig.suptitle(
        f"Proteo-Prism Protein Sampling & Split Overview  "
        f"[test_perc={split_res.test_perc_requested:g} (actual {100.0 * split_res.test_perc_actual:.2f}%), "
        f"n_splits={n_splits}]",
        fontsize=14.0,
        fontweight="bold",
        y=0.985,
        color="#111111",
    )

    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

