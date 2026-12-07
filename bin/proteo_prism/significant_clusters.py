"""
Subtarefa: Clusters Significativos.

Selects the most representative subset of `n_select` GO term clusters from an ontology's
cluster universe on the standardized `log10(freq_mean) x ia_mean` plane using exact
PAM k-Medoids (Partitioning Around Medoids).

Key properties:
  - When `n_select == 1` (and no fixed clusters), selects the global central cluster
    closest to the ontology centroid in standardized `(log10(freq_mean), ia_mean)` space.
  - When `n_select >= 2`, partitions the cluster space into `n_select` balanced regions
    via deterministic farthest-first initialization + exact PAM medoid swaps.
  - Supports `fixed_cluster_ids` for multi-stage hyperparameter optimization: locks
    previously optimized clusters and selects `n_select` additional clusters that
    jointly minimize representation distance across all remaining clusters.
  - Maps every cluster in the ontology to its nearest selected representative cluster
    (`nearest_selected_map`), enabling hyperparameter transfer to unoptimized clusters.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import cdist


@dataclass
class OntologyClusterSelection:
    ontology: str
    n_total_clusters: int
    n_selected: int
    selected_cluster_ids: list[str]
    selected_clusters: list[dict]
    nearest_selected_map: dict[str, str]
    distance_to_nearest: dict[str, float]
    distance_to_centroid: dict[str, float]
    standardized_coords: dict[str, tuple[float, float]]
    mean_representation_distance: float

    def to_dict(self) -> dict:
        return {
            "ontology": self.ontology,
            "n_total_clusters": self.n_total_clusters,
            "n_selected": self.n_selected,
            "selected_cluster_ids": self.selected_cluster_ids,
            "mean_representation_distance": round(self.mean_representation_distance, 6),
            "nearest_selected_map": self.nearest_selected_map,
            "distance_to_nearest": {
                k: round(v, 6) for k, v in self.distance_to_nearest.items()
            },
            "distance_to_centroid": {
                k: round(v, 6) for k, v in self.distance_to_centroid.items()
            },
            "selected_clusters_summary": [
                {
                    "cluster_id": c["cluster_id"],
                    "n_terms": c["n_terms"],
                    "n_proteins": c.get("n_proteins"),
                    "ia_mean": c["ia_mean"],
                    "freq_mean": c["freq_mean"],
                }
                for c in self.selected_clusters
            ],
        }


def _standardize_cluster_coords(clusters: list[dict]) -> np.ndarray:
    """Compute standardized (z_log10_freq, z_ia) coordinates across `clusters`."""
    log_freqs = np.array([np.log10(max(float(c["freq_mean"]), 1e-9)) for c in clusters], dtype=float)
    ias = np.array([float(c["ia_mean"]) for c in clusters], dtype=float)
    raw = np.column_stack([log_freqs, ias])

    means = raw.mean(axis=0, keepdims=True)
    stds = raw.std(axis=0, keepdims=True)
    stds = np.where(stds > 1e-12, stds, 1.0)
    return (raw - means) / stds


def select_significant_clusters_for_ontology(
    ontology: str,
    clusters: list[dict],
    n_select: int = 1,
    fixed_cluster_ids: list[str] | None = None,
) -> OntologyClusterSelection:
    """
    Select `n_select` new representative clusters (plus any `fixed_cluster_ids`)
    from `clusters` in standardized `log10(freq_mean) x ia_mean` space.
    """
    m = len(clusters)
    if m == 0:
        raise ValueError(f"Ontology '{ontology}' has zero clusters.")
    if n_select < 0:
        raise ValueError(f"n_select must be >= 0, got {n_select}")

    id_to_idx = {c["cluster_id"]: idx for idx, c in enumerate(clusters)}
    fixed_indices: list[int] = []
    if fixed_cluster_ids:
        for cid in fixed_cluster_ids:
            if cid not in id_to_idx:
                raise ValueError(f"Fixed cluster '{cid}' not found in ontology '{ontology}'.")
            if id_to_idx[cid] not in fixed_indices:
                fixed_indices.append(id_to_idx[cid])

    total_target = min(m, len(fixed_indices) + n_select)
    if total_target == 0:
        raise ValueError("Total selected clusters must be >= 1.")

    z_coords = _standardize_cluster_coords(clusters)
    centroid_dists = np.linalg.norm(z_coords, axis=1)  # Origin (0,0) is exact mean
    pairwise_dists = cdist(z_coords, z_coords, metric="euclidean")
    medoid_1_scores = pairwise_dists.mean(axis=1)

    if total_target == 1 and not fixed_indices:
        # Select the single most central cluster on the Freq x IA map
        # Primary criterion: closest to the standardized centroid (0, 0); tie-breaker: 1-medoid mean distance
        order = np.lexsort((np.arange(m), medoid_1_scores, centroid_dists))
        medoid_indices = [int(order[0])]
    elif total_target == m:
        medoid_indices = list(range(m))
    else:
        medoid_set = list(fixed_indices)
        if not medoid_set:
            # Start deterministic farthest-first traversal from the central cluster
            first_idx = int(np.lexsort((np.arange(m), medoid_1_scores, centroid_dists))[0])
            medoid_set.append(first_idx)

        while len(medoid_set) < total_target:
            min_d_to_current = pairwise_dists[:, medoid_set].min(axis=1)
            min_d_to_current[medoid_set] = -1.0
            next_idx = int(np.argmax(min_d_to_current))
            medoid_set.append(next_idx)

        # Exact PAM swap refinement (keeping fixed_indices locked)
        fixed_set = set(fixed_indices)
        current_cost = float(pairwise_dists[:, medoid_set].min(axis=1).sum())

        improved = True
        while improved:
            improved = False
            best_cost = current_cost
            best_swap: tuple[int, int] | None = None

            non_medoids = [idx for idx in range(m) if idx not in medoid_set]
            for pos, med_idx in enumerate(medoid_set):
                if med_idx in fixed_set:
                    continue
                for cand_idx in non_medoids:
                    trial = list(medoid_set)
                    trial[pos] = cand_idx
                    trial_cost = float(pairwise_dists[:, trial].min(axis=1).sum())
                    if trial_cost < best_cost - 1e-9:
                        best_cost = trial_cost
                        best_swap = (pos, cand_idx)

            if best_swap is not None:
                pos, cand_idx = best_swap
                medoid_set[pos] = cand_idx
                current_cost = best_cost
                improved = True

        medoid_indices = sorted(medoid_set)

    # Map every cluster to its nearest selected medoid
    dists_to_selected = pairwise_dists[:, medoid_indices]
    nearest_local_pos = np.argmin(dists_to_selected, axis=1)
    min_dists = dists_to_selected[np.arange(m), nearest_local_pos]

    selected_ids = [clusters[i]["cluster_id"] for i in medoid_indices]
    selected_objs = [clusters[i] for i in medoid_indices]

    nearest_map = {
        clusters[i]["cluster_id"]: clusters[medoid_indices[int(nearest_local_pos[i])]]["cluster_id"]
        for i in range(m)
    }
    dist_nearest_dict = {
        clusters[i]["cluster_id"]: float(min_dists[i]) for i in range(m)
    }
    dist_centroid_dict = {
        clusters[i]["cluster_id"]: float(centroid_dists[i]) for i in range(m)
    }
    coords_dict = {
        clusters[i]["cluster_id"]: (float(z_coords[i, 0]), float(z_coords[i, 1]))
        for i in range(m)
    }

    return OntologyClusterSelection(
        ontology=ontology,
        n_total_clusters=m,
        n_selected=len(medoid_indices),
        selected_cluster_ids=selected_ids,
        selected_clusters=selected_objs,
        nearest_selected_map=nearest_map,
        distance_to_nearest=dist_nearest_dict,
        distance_to_centroid=dist_centroid_dict,
        standardized_coords=coords_dict,
        mean_representation_distance=float(np.mean(min_dists)),
    )


def select_significant_clusters(
    clusters_json: dict,
    n_select: int | dict[str, int] = 1,
    rep_perc: float | None = None,
    ontologies: list[str] | None = None,
    fixed_by_ontology: dict[str, list[str]] | None = None,
) -> dict[str, OntologyClusterSelection]:
    """
    Run representative cluster selection across all requested GO ontologies.
    If `rep_perc` is provided (e.g. `0.08` for 8%, `0.005` for 0.5%), selects
    `max(1, ceil(n_clusters * rep_perc))` representative clusters per ontology.
    """
    import math

    if rep_perc is not None and not (0.0 < rep_perc <= 1.0):
        raise ValueError(f"rep_perc must be in (0, 1], got {rep_perc}")

    ont_payloads = clusters_json["ontologies"]
    ont_list = ontologies or [o for o in ["mf", "bp", "cc"] if o in ont_payloads]
    results: dict[str, OntologyClusterSelection] = {}

    for ont in ont_list:
        ont_clusters = ont_payloads[ont]["clusters"]
        if rep_perc is not None:
            k = max(1, min(len(ont_clusters), int(math.ceil(len(ont_clusters) * rep_perc))))
        else:
            k = n_select[ont] if isinstance(n_select, dict) else int(n_select)
        fixed = (fixed_by_ontology or {}).get(ont)
        results[ont] = select_significant_clusters_for_ontology(
            ontology=ont,
            clusters=ont_clusters,
            n_select=k,
            fixed_cluster_ids=fixed,
        )
    return results


def plot_significant_clusters(
    clusters_json: dict,
    selections: dict[str, OntologyClusterSelection],
    out_path: Path,
) -> None:
    """Plot the Freq x IA cluster centroids and highlight the selected representative clusters."""
    onts = list(selections.keys())
    fig, axes = plt.subplots(1, len(onts), figsize=(6.2 * len(onts), 5.6), squeeze=False)

    for col_idx, ont in enumerate(onts):
        ax = axes[0, col_idx]
        ont_info = clusters_json["ontologies"][ont]
        clusters = ont_info["clusters"]
        sel = selections[ont]
        selected_set = set(sel.selected_cluster_ids)

        id_to_cluster = {c["cluster_id"]: c for c in clusters}
        freqs = np.array([float(c["freq_mean"]) for c in clusters])
        ias = np.array([float(c["ia_mean"]) for c in clusters])

        # Draw assignment lines from each non-selected cluster to its nearest selected medoid
        for c in clusters:
            cid = c["cluster_id"]
            target_cid = sel.nearest_selected_map[cid]
            if cid != target_cid:
                tc = id_to_cluster[target_cid]
                ax.plot(
                    [c["freq_mean"], tc["freq_mean"]],
                    [c["ia_mean"], tc["ia_mean"]],
                    color="#9aa5b1",
                    linestyle="--",
                    linewidth=0.85,
                    alpha=0.55,
                    zorder=1,
                )

        non_sel_mask = np.array([c["cluster_id"] not in selected_set for c in clusters])
        sel_mask = ~non_sel_mask

        if np.any(non_sel_mask):
            ax.scatter(
                freqs[non_sel_mask],
                ias[non_sel_mask],
                s=65,
                color="#4a7c9b",
                alpha=0.75,
                edgecolors="white",
                linewidths=0.8,
                label=f"Other clusters ({int(np.sum(non_sel_mask))})",
                zorder=3,
            )

        if np.any(sel_mask):
            ax.scatter(
                freqs[sel_mask],
                ias[sel_mask],
                s=220,
                marker="*",
                color="#d94841",
                edgecolors="#111111",
                linewidths=1.1,
                label=f"Selected ({int(np.sum(sel_mask))})",
                zorder=5,
            )

        # Geometric mean of freq & arithmetic mean of IA (= standardized origin back-projected)
        center_freq = 10.0 ** float(np.mean(np.log10(np.maximum(freqs, 1e-9))))
        center_ia = float(np.mean(ias))
        ax.scatter(
            [center_freq],
            [center_ia],
            s=80,
            marker="+",
            color="#222222",
            linewidths=1.6,
            label="Space centroid",
            zorder=4,
        )

        for c in clusters:
            cid = c["cluster_id"]
            is_sel = cid in selected_set
            ax.annotate(
                cid if is_sel else cid.split("_")[-1],
                (c["freq_mean"], c["ia_mean"]),
                xytext=(0, 8 if is_sel else 5),
                textcoords="offset points",
                ha="center",
                fontsize=8.8 if is_sel else 7.2,
                fontweight="bold" if is_sel else "normal",
                color="#8c1d1d" if is_sel else "#333333",
                zorder=6 if is_sel else 3,
            )

        ax.set_xscale("log")
        ax.set_xlabel("Cluster Mean Frequency (log scale)", fontsize=10, fontweight="bold")
        ax.set_ylabel("Cluster Mean IA (bits)", fontsize=10, fontweight="bold")
        ax.set_title(
            f"{ont_info.get('label', ont.upper())}\n"
            f"Selected: {', '.join(sel.selected_cluster_ids)}",
            fontsize=11,
            fontweight="bold",
        )
        ax.grid(True, which="both", linestyle="--", alpha=0.35, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="best", fontsize=8.2, framealpha=0.9)

    fig.suptitle(
        "Representative GO Cluster Selection on Mean Frequency × Mean IA Space",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

