"""Visualization of Freq x IA GO term clusterings."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np
from scipy.spatial import ConvexHull, QhullError

from proteo_prism.clustering import GOCluster
from proteo_prism.go_data import ONTOLOGY_CONFIG, OntologyTermData


def _distinct_colors(n: int) -> list:
    if n <= 20:
        cmap = plt.get_cmap("tab20")
        return [cmap(i % 20) for i in range(n)]
    cmap = plt.get_cmap("turbo")
    # Shuffle golden-ratio steps so spatially adjacent cluster indices contrast strongly
    indices = [(i * 0.618033988749895) % 1.0 for i in range(n)]
    return [cmap(0.06 + 0.88 * v) for v in indices]


def _draw_freq_ia_scatter(
    ax: plt.Axes,
    ont_data: OntologyTermData,
    clusters: list[GOCluster],
    min_c_size: int,
    max_c_size: int,
    annotate_ids: bool = True,
) -> None:
    colors = _distinct_colors(len(clusters))
    label_title = ONTOLOGY_CONFIG[ont_data.ontology]["label"]

    for idx, cluster in enumerate(clusters):
        color = colors[idx]
        xs = np.array([ont_data.term_freqs[t] for t in cluster.terms], dtype=float)
        ys = np.array([ont_data.term_ias[t] for t in cluster.terms], dtype=float)
        log_xs = np.log10(xs)

        ax.scatter(
            xs,
            ys,
            s=22 if len(ont_data.eligible_terms) < 2500 else 12,
            color=color,
            alpha=0.82,
            edgecolors="black",
            linewidths=0.25,
            zorder=3,
        )

        # Draw convex hull polygon in (log10(freq), ia) space converted back to data coords
        if len(xs) >= 3:
            pts = np.column_stack([log_xs, ys])
            try:
                hull = ConvexHull(pts)
                hull_pts = pts[hull.vertices]
                poly_xy = np.column_stack([10.0 ** hull_pts[:, 0], hull_pts[:, 1]])
                poly = Polygon(
                    poly_xy,
                    closed=True,
                    facecolor=color,
                    edgecolor=color,
                    alpha=0.14,
                    linewidth=1.0,
                    zorder=2,
                )
                ax.add_patch(poly)
            except QhullError:
                pass

        if annotate_ids and len(clusters) <= 60:
            cx = 10.0 ** float(np.mean(log_xs))
            cy = float(np.mean(ys))
            short_id = cluster.cluster_id.split("_")[-1]
            ax.text(
                cx,
                cy,
                short_id,
                fontsize=7.5 if len(clusters) <= 35 else 6.5,
                fontweight="bold",
                ha="center",
                va="center",
                color="#111111",
                bbox={
                    "boxstyle": "round,pad=0.18",
                    "facecolor": "white",
                    "edgecolor": color,
                    "alpha": 0.82,
                    "lw": 0.8,
                },
                zorder=4,
            )

    ax.set_xscale("log")
    ax.set_xlabel("Annotation Frequency in Swiss-Prot (log scale)", fontsize=11)
    ax.set_ylabel("Information Accretion — IA (bits)", fontsize=11)
    ax.set_title(
        f"{label_title}\n"
        f"{len(ont_data.eligible_terms):,} terms in {len(clusters)} clusters "
        f"(size bounds [{min_c_size}, {max_c_size}])",
        fontsize=12,
        fontweight="bold",
    )
    ax.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.35, zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_ontology_clustering(
    ont_data: OntologyTermData,
    clusters: list[GOCluster],
    min_proteins: int,
    min_c_size: int,
    max_c_size: int,
    out_path: Path,
) -> None:
    """Save a 2-panel diagnostic figure (Freq x IA map + cluster size & IA profile) for one ontology."""
    fig, (ax_map, ax_bar) = plt.subplots(
        1, 2, figsize=(15, 6.5), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )

    _draw_freq_ia_scatter(
        ax=ax_map,
        ont_data=ont_data,
        clusters=clusters,
        min_c_size=min_c_size,
        max_c_size=max_c_size,
        annotate_ids=True,
    )

    # Right panel: IA min-mean-max range & term counts across ordered clusters
    n_c = len(clusters)
    x_idx = np.arange(n_c)
    ia_means = np.array([c.ia_mean for c in clusters])
    ia_mins = np.array([c.ia_min for c in clusters])
    ia_maxs = np.array([c.ia_max for c in clusters])
    sizes = np.array([c.n_terms for c in clusters])

    ax_bar.vlines(x_idx, ia_mins, ia_maxs, color="#2b5c8f", alpha=0.55, linewidth=2.0, label="Cluster IA [min, max]")
    ax_bar.scatter(x_idx, ia_means, color="#d95f02", s=26, zorder=4, label="Cluster Mean IA")
    ax_bar.set_xlabel("Clusters (ordered by Mean IA)", fontsize=11)
    ax_bar.set_ylabel("Information Accretion (bits)", fontsize=11, color="#1f4e78")
    ax_bar.tick_params(axis="y", labelcolor="#1f4e78")
    ax_bar.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.35)
    ax_bar.spines["top"].set_visible(False)

    if n_c <= 35:
        ax_bar.set_xticks(x_idx)
        ax_bar.set_xticklabels([c.cluster_id.split("_")[-1] for c in clusters], rotation=60, fontsize=8)
    else:
        step = max(1, n_c // 15)
        ticks = x_idx[::step]
        ax_bar.set_xticks(ticks)
        ax_bar.set_xticklabels([clusters[i].cluster_id.split("_")[-1] for i in ticks], rotation=45, fontsize=8)

    ax_size = ax_bar.twinx()
    ax_size.bar(x_idx, sizes, color="#66a61e", alpha=0.22, width=0.75, label="Terms per cluster")
    ax_size.axhline(min_c_size, color="#3b6e0c", linestyle="--", alpha=0.65, linewidth=1.1, label=f"Size bounds [{min_c_size}, {max_c_size}]")
    ax_size.axhline(max_c_size, color="#3b6e0c", linestyle="--", alpha=0.65, linewidth=1.1)
    ax_size.set_ylabel("Number of GO Terms", fontsize=11, color="#3b6e0c")
    ax_size.tick_params(axis="y", labelcolor="#3b6e0c")
    ax_size.set_ylim(0, max(max_c_size * 1.25, float(np.max(sizes)) * 1.2 if len(sizes) else 10))
    ax_size.spines["top"].set_visible(False)

    ax_bar.set_title(
        f"Cluster IA Distribution & Size Balance (min_proteins ≥ {min_proteins})",
        fontsize=12,
        fontweight="bold",
    )

    lines1, labels1 = ax_bar.get_legend_handles_labels()
    lines2, labels2 = ax_size.get_legend_handles_labels()
    ax_bar.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8.5, framealpha=0.9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_combined_overview(
    results_by_ont: list[tuple[OntologyTermData, list[GOCluster]]],
    min_proteins: int,
    min_c_size: int,
    max_c_size: int,
    out_path: Path,
) -> None:
    """Save a multi-ontology overview figure showing the Freq x IA clustering maps side by side."""
    n_panels = len(results_by_ont)
    if n_panels == 0:
        return
    fig, axes = plt.subplots(1, n_panels, figsize=(6.6 * n_panels, 6.2), squeeze=False)
    for col_idx, (ont_data, clusters) in enumerate(results_by_ont):
        _draw_freq_ia_scatter(
            ax=axes[0, col_idx],
            ont_data=ont_data,
            clusters=clusters,
            min_c_size=min_c_size,
            max_c_size=max_c_size,
            annotate_ids=(len(clusters) <= 50),
        )

    fig.suptitle(
        f"Proteo-Prism GO Term Clustering (min_proteins={min_proteins}, "
        f"min_cluster_size={min_c_size}, max_cluster_size={max_c_size})",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_all_nan_profile(
    clusters_by_ont: dict[str, list[GOCluster]],
    min_c_size: int,
    max_c_size: int,
    out_path: Path,
) -> None:
    """Plot the percentage of all-NaN rows in Y across clusters (Train folds vs Test) for each ontology."""
    onts = [o for o, clist in clusters_by_ont.items() if clist and clist[0].all_nan_y_pct is not None]
    if not onts:
        return

    fig, axes = plt.subplots(1, len(onts), figsize=(6.3 * len(onts), 5.4), squeeze=False)
    for col_idx, ont in enumerate(onts):
        ax = axes[0, col_idx]
        clusters = clusters_by_ont[ont]
        x = np.arange(len(clusters))

        fold_keys = [k for k in clusters[0].all_nan_y_pct.keys() if k.startswith("split_")]
        owa_train_mean = np.array([
            float(np.mean([c.all_nan_y_pct[k] for k in fold_keys])) for c in clusters
        ])
        owa_test = np.array([float(c.all_nan_y_pct.get("test", np.nan)) for c in clusters])

        ax.plot(x, owa_train_mean, color="#1d4e89", linewidth=1.8, marker="o", markersize=3.5, label="Y_owa All-NaN % (Train Splits Mean)")
        ax.plot(x, owa_test, color="#d94841", linewidth=1.4, linestyle="--", marker="s", markersize=3.0, alpha=0.85, label="Y_owa All-NaN % (Test)")

        if clusters[0].all_nan_y_with_cond_pct is not None:
            soft_train_mean = np.array([
                float(np.mean([c.all_nan_y_with_cond_pct[k] for k in fold_keys])) for c in clusters
            ])
            ax.plot(x, soft_train_mean, color="#2a9d8f", linewidth=1.6, marker="^", markersize=3.2, label="Y_soft (+Cond NOT) All-NaN % (Train)")

        ax.set_ylim(0, 102)
        ax.set_xlabel("Clusters (ordered by Mean IA)", fontsize=10, fontweight="bold")
        ax.set_ylabel("All-NaN Rows in Y (%)", fontsize=10, fontweight="bold")
        ax.set_title(
            f"{ONTOLOGY_CONFIG[ont]['label']}\n"
            f"{len(clusters)} clusters ([{min_c_size}, {max_c_size}] terms) | "
            f"Median OWA All-NaN: {float(np.median(owa_train_mean)):.1f}%",
            fontsize=10.8,
            fontweight="bold",
        )
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="lower right", fontsize=8.0, framealpha=0.92)

    fig.suptitle(
        f"Share of Uninformative (100% NaN) Protein Rows per Cluster  "
        f"[cluster bounds: {min_c_size}–{max_c_size} terms]",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
