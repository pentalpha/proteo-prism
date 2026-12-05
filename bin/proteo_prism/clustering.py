"""Bounded 2D clustering of GO terms on the log10(Frequency) x IA space."""
from dataclasses import dataclass
import math
import warnings

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import StandardScaler


@dataclass
class GOCluster:
    cluster_id: str
    terms: list[str]
    n_terms: int
    n_proteins: int
    ia_min: float
    ia_mean: float
    ia_max: float
    ia_std: float
    freq_min: int
    freq_mean: float
    freq_max: int
    all_nan_y_pct: dict[str, float] | None = None
    all_nan_y_with_cond_pct: dict[str, float] | None = None

    def to_dict(self) -> dict:
        out = {
            "cluster_id": self.cluster_id,
            "n_terms": self.n_terms,
            "n_proteins": self.n_proteins,
            "ia_min": round(self.ia_min, 6),
            "ia_mean": round(self.ia_mean, 6),
            "ia_max": round(self.ia_max, 6),
            "ia_std": round(self.ia_std, 6),
            "freq_min": self.freq_min,
            "freq_mean": round(self.freq_mean, 2),
            "freq_max": self.freq_max,
        }
        if self.all_nan_y_pct is not None:
            out["all_nan_y_pct"] = {k: round(v, 4) for k, v in self.all_nan_y_pct.items()}
        if self.all_nan_y_with_cond_pct is not None:
            out["all_nan_y_with_cond_pct"] = {
                k: round(v, 4) for k, v in self.all_nan_y_with_cond_pct.items()
            }
        out["terms"] = self.terms
        return out


def _wcss_optimal_1d_cut(
    coords_sub: np.ndarray,
    order: np.ndarray,
    low_size: int,
    high_size: int,
) -> tuple[np.ndarray, float]:
    """
    Find the cut index s in [low_size, high_size] along `order` that minimizes
    total 2D within-cluster sum of squares (Ward inertia).
    Returns boolean mask (True for right side) and optimal WCSS.
    """
    ordered = coords_sub[order]
    n = len(ordered)
    # Prefix sums for O(n) exact WCSS computation
    csum = np.vstack([np.zeros((1, ordered.shape[1])), np.cumsum(ordered, axis=0)])
    csum_sq = np.concatenate([[0.0], np.cumsum(np.sum(ordered ** 2, axis=1))])

    best_s = low_size
    best_wcss = float("inf")
    for s in range(low_size, high_size + 1):
        n1 = s
        n2 = n - s
        sum1 = csum[s]
        sum2 = csum[n] - csum[s]
        wcss1 = csum_sq[s] - float(np.dot(sum1, sum1)) / n1
        wcss2 = (csum_sq[n] - csum_sq[s]) - float(np.dot(sum2, sum2)) / n2
        total_wcss = wcss1 + wcss2
        if total_wcss < best_wcss:
            best_wcss = total_wcss
            best_s = s

    right_mask = np.zeros(n, dtype=bool)
    right_mask[order[best_s:]] = True
    return right_mask, best_wcss


def _principal_axis_order(coords_sub: np.ndarray, tie_keys: list[str]) -> np.ndarray:
    """Order points deterministically along their first principal component."""
    centered = coords_sub - coords_sub.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    axis = vt[0]
    # Canonical sign for determinism
    if axis[0] < 0 or (axis[0] == 0 and axis[1] < 0):
        axis = -axis
    proj = centered @ axis
    return np.lexsort((np.array(tie_keys), coords_sub[:, 1], coords_sub[:, 0], proj))


def _partition_into_k_bounded(
    coords_sub: np.ndarray,
    tie_keys: list[str],
    k: int,
    min_size: int,
    max_size: int,
) -> np.ndarray:
    """
    Partition `M` points into `k` clusters where k * min_size <= M <= k * max_size,
    guaranteeing every resulting cluster has size in [min_size, max_size].
    """
    m = len(coords_sub)
    if k == 1:
        return np.zeros(m, dtype=int)

    low_first = max(min_size, m - (k - 1) * max_size)
    high_first = min(max_size, m - (k - 1) * min_size)

    # Try unconstrained 2-way Ward when k == 2 and check if it already satisfies bounds
    if k == 2:
        ward_sub = AgglomerativeClustering(n_clusters=2, linkage="ward").fit_predict(coords_sub)
        c0 = int(np.sum(ward_sub == 0))
        if low_first <= c0 <= high_first:
            return ward_sub

    order = _principal_axis_order(coords_sub, tie_keys)
    right_mask, _ = _wcss_optimal_1d_cut(coords_sub, order, low_first, high_first)
    left_mask = ~right_mask

    out = np.zeros(m, dtype=int)
    if k == 2:
        out[right_mask] = 1
        return out

    right_idx = np.where(right_mask)[0]
    right_keys = [tie_keys[i] for i in right_idx]
    sub_labels = _partition_into_k_bounded(
        coords_sub[right_idx],
        right_keys,
        k=k - 1,
        min_size=min_size,
        max_size=max_size,
    )
    out[left_mask] = 0
    out[right_idx] = sub_labels + 1
    return out


def assign_bounded_freq_ia_clusters(
    terms: list[str],
    freqs: np.ndarray,
    ias: np.ndarray,
    min_size: int,
    max_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Cluster GO terms in standardized (log10(freq), ia) space with size bounds [min_size, max_size]:
    1. Initial Ward hierarchical clustering with target size (min_size + max_size) / 2.
    2. Recursively split oversized clusters (> max_size) into 2 or more clusters.
    3. Greedily merge undersized clusters (< min_size) with their nearest cluster
       (re-splitting locally if the combined size exceeds max_size).

    Returns (cluster_labels, standardized_coords).
    """
    if min_size < 1 or max_size < min_size:
        raise ValueError(f"Invalid cluster size bounds: min_size={min_size}, max_size={max_size}")

    n = len(terms)
    if n == 0:
        return np.array([], dtype=int), np.empty((0, 2), dtype=float)

    raw_coords = np.column_stack([np.log10(freqs.astype(float)), ias.astype(float)])
    coords = StandardScaler().fit_transform(raw_coords)

    if n <= max_size:
        if n < min_size:
            warnings.warn(
                f"Total eligible terms ({n}) < min_cluster_size ({min_size}); returning a single cluster of size {n}."
            )
        return np.zeros(n, dtype=int), coords

    k_min_global = math.ceil(n / max_size)
    k_max_global = n // min_size
    feasible = k_min_global <= k_max_global
    if not feasible:
        warnings.warn(
            f"Exact bounds [{min_size}, {max_size}] are arithmetically infeasible for N={n} "
            f"(ceil(N/max)={k_min_global} > floor(N/min)={k_max_global}); relaxing min_size locally if needed."
        )

    target_size = 0.5 * (min_size + max_size)
    init_k = max(2, int(round(n / target_size)))
    if feasible:
        init_k = min(max(init_k, k_min_global), max(2, k_max_global))

    labels = AgglomerativeClustering(n_clusters=init_k, linkage="ward").fit_predict(coords)
    next_label = int(labels.max()) + 1

    # Phase 1: Split any oversized clusters (> max_size)
    while True:
        unique_labels, counts = np.unique(labels, return_counts=True)
        oversized = unique_labels[counts > max_size]
        if len(oversized) == 0:
            break
        for cid in oversized:
            idx = np.where(labels == cid)[0]
            m = len(idx)
            sub_coords = coords[idx]
            sub_keys = [terms[i] for i in idx]

            ward_sub = AgglomerativeClustering(n_clusters=2, linkage="ward").fit_predict(sub_coords)
            c0 = int(np.sum(ward_sub == 0))
            c1 = m - c0
            min_req = min_size if m >= 2 * min_size else 1

            if c0 >= min_req and c1 >= min_req:
                split_mask = ward_sub == 1
            else:
                low_cut = max(min_req, m - max_size) if m <= 2 * max_size else min_req
                high_cut = m - low_cut
                if low_cut > high_cut:
                    low_cut = m // 2
                    high_cut = m - low_cut
                order = _principal_axis_order(sub_coords, sub_keys)
                split_mask, _ = _wcss_optimal_1d_cut(sub_coords, order, low_cut, high_cut)

            labels[idx[split_mask]] = next_label
            next_label += 1

    # Phase 2: Merge any undersized clusters (< min_size) with nearest neighbors
    effective_min = min_size if feasible else max(1, n // k_min_global)
    while True:
        unique_labels, counts = np.unique(labels, return_counts=True)
        if len(unique_labels) <= 1:
            break
        undersized_pos = np.where(counts < effective_min)[0]
        if len(undersized_pos) == 0:
            break

        # Process the smallest undersized cluster first
        pos_small = undersized_pos[int(np.argmin(counts[undersized_pos]))]
        cid_small = unique_labels[pos_small]
        n_small = int(counts[pos_small])

        centroids = np.array([coords[labels == c].mean(axis=0) for c in unique_labels])
        dists = cdist(centroids[[pos_small]], centroids)[0]
        dists[pos_small] = float("inf")
        neighbor_order = np.argsort(dists)

        pos_near = int(neighbor_order[0])
        cid_near = unique_labels[pos_near]
        n_near = int(counts[pos_near])
        combined = n_small + n_near

        if combined <= max_size:
            # Direct merge into nearest neighbor
            labels[labels == cid_small] = cid_near
        elif combined >= 2 * effective_min:
            # Merge with nearest neighbor and split cleanly into 2 balanced clusters in [effective_min, max_size]
            idx = np.where((labels == cid_small) | (labels == cid_near))[0]
            sub_coords = coords[idx]
            sub_keys = [terms[i] for i in idx]

            # Compare centroid-axis ordering vs PC1 ordering and pick lower 2D WCSS
            low_cut = max(effective_min, combined - max_size)
            high_cut = min(max_size, combined - effective_min)

            vec = centroids[pos_near] - centroids[pos_small]
            proj_c = sub_coords @ vec
            order_c = np.lexsort((np.array(sub_keys), sub_coords[:, 1], sub_coords[:, 0], proj_c))
            mask_c, wcss_c = _wcss_optimal_1d_cut(sub_coords, order_c, low_cut, high_cut)

            order_pc = _principal_axis_order(sub_coords, sub_keys)
            mask_pc, wcss_pc = _wcss_optimal_1d_cut(sub_coords, order_pc, low_cut, high_cut)

            best_mask = mask_c if wcss_c <= wcss_pc else mask_pc
            labels[idx[~best_mask]] = cid_small
            labels[idx[best_mask]] = cid_near
        else:
            # Rare case when max_size < 2 * min_size - 1: grow local neighborhood until k * min <= M <= k * max
            group_cids = [cid_small, cid_near]
            total_m = combined
            for next_pos in neighbor_order[1:]:
                total_m += int(counts[int(next_pos)])
                group_cids.append(unique_labels[int(next_pos)])
                k_low = math.ceil(total_m / max_size)
                k_high = total_m // effective_min
                if k_low <= k_high:
                    break

            idx = np.where(np.isin(labels, group_cids))[0]
            sub_coords = coords[idx]
            sub_keys = [terms[i] for i in idx]
            k_target = math.ceil(len(idx) / max_size)
            new_sub = _partition_into_k_bounded(
                sub_coords,
                sub_keys,
                k=k_target,
                min_size=effective_min,
                max_size=max_size,
            )
            for sub_id in range(k_target):
                labels[idx[new_sub == sub_id]] = next_label
                next_label += 1

    return labels, coords


def build_ontology_clusters(
    ontology: str,
    eligible_terms: list[str],
    term_freqs: dict[str, int],
    term_ias: dict[str, float],
    protein_to_terms: dict[str, set[str]],
    min_cluster_size: int,
    max_cluster_size: int,
) -> tuple[list[GOCluster], dict[str, str]]:
    """
    Cluster eligible terms of a GO ontology and compute per-cluster IA, frequency,
    and protein coverage statistics. Returns ordered clusters and term->cluster_id map.
    """
    if not eligible_terms:
        return [], {}

    freqs = np.array([term_freqs[t] for t in eligible_terms], dtype=int)
    ias = np.array([term_ias[t] for t in eligible_terms], dtype=float)

    raw_labels, _ = assign_bounded_freq_ia_clusters(
        terms=eligible_terms,
        freqs=freqs,
        ias=ias,
        min_size=min_cluster_size,
        max_size=max_cluster_size,
    )

    # Invert protein_to_terms -> term_to_proteins for fast per-cluster protein count
    term_to_proteins: dict[str, set[str]] = {t: set() for t in eligible_terms}
    for prot_id, tset in protein_to_terms.items():
        for t in tset:
            if t in term_to_proteins:
                term_to_proteins[t].add(prot_id)

    raw_groups: list[tuple[float, float, list[int]]] = []
    for raw_cid in np.unique(raw_labels):
        idx = np.where(raw_labels == raw_cid)[0].tolist()
        mean_ia = float(np.mean(ias[idx]))
        mean_freq = float(np.mean(freqs[idx]))
        raw_groups.append((mean_ia, -mean_freq, idx))

    # Order clusters from lowest mean IA (general) to highest mean IA (specific)
    raw_groups.sort(key=lambda item: (item[0], item[1]))

    clusters: list[GOCluster] = []
    term_to_cluster: dict[str, str] = {}
    width = max(2, len(str(len(raw_groups) - 1)))

    for order_idx, (_, _, idx) in enumerate(raw_groups):
        cid = f"{ontology}_c{order_idx:0{width}d}"
        # Sort terms inside cluster by frequency descending, then IA ascending, then GO ID
        idx_sorted = sorted(idx, key=lambda i: (-int(freqs[i]), float(ias[i]), eligible_terms[i]))
        c_terms = [eligible_terms[i] for i in idx_sorted]
        c_ias = ias[idx_sorted]
        c_freqs = freqs[idx_sorted]

        c_prots: set[str] = set()
        for t in c_terms:
            c_prots.update(term_to_proteins[t])

        for t in c_terms:
            term_to_cluster[t] = cid

        clusters.append(
            GOCluster(
                cluster_id=cid,
                terms=c_terms,
                n_terms=len(c_terms),
                n_proteins=len(c_prots),
                ia_min=float(np.min(c_ias)),
                ia_mean=float(np.mean(c_ias)),
                ia_max=float(np.max(c_ias)),
                ia_std=float(np.std(c_ias)),
                freq_min=int(np.min(c_freqs)),
                freq_mean=float(np.mean(c_freqs)),
                freq_max=int(np.max(c_freqs)),
            )
        )

    return clusters, term_to_cluster

