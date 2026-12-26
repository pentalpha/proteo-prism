"""
Hierarchical GO Probability Regularization & Benchmark Utilities for Proteo-PRISM.

Implements the pure `.obo + networkx + numpy` hierarchical post-processing methods
synthesized in `knowledgebase/hierarchical_prop.md` (Section 5.1) — requiring zero
additional model training or external priors:

  1. `raw`                   : Baseline unmodified test predictions.
  2. `max_up`                : Pure bottom-up cumulative max (children -> parents).
  3. `min_down`              : Pure top-down cumulative min (parents -> children).
  4. `cafa_fill`             : Official CAFA `fill` mode (bottom-up max only on zero/missing cells).
  5. `cafa6_postproc_lr01`   : CAFA 6 2nd-place real code blend (`0.90*raw + 0.05*max_up + 0.05*min_down`).
  6. `pure_minmax_triple`    : CAFA 6 2nd-place writeup prose (`(raw + max_up + min_down) / 3`).
  7. `hybrid_damped_triple`  : Unilateral 0.7/0.3 damped max_up & min_down + triple average (`calc_normalized_y_pred`).
  8. `weighted_inplace_07_03`: Unrestricted 0.7/0.3 in-place top-down & bottom-up + 1/2 average (CAFA 6 diagram).
  9. `simultaneous_1step`    : Non-in-place 1-step Jacobi 0.7/0.3 average.

Also provides vectorized single-column OOF quality scoring (`CWA AUPRC`, `CWA Fmax`,
`CWA MCC`, and their mean `col_quality_score` — guaranteed finite for every column
with `>= min_positives`) for leak-free category subset selection at multiple thresholds.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import obonet
from sklearn.metrics import average_precision_score

ONTOLOGY_ROOTS: dict[str, str] = {
    "MF": "GO:0003674",
    "CC": "GO:0005575",
    "BP": "GO:0008150",
}

PURE_HIERARCHICAL_METHODS: tuple[str, ...] = (
    "raw",
    "max_up",
    "min_down",
    "cafa_fill",
    "cafa6_postproc_lr01",
    "pure_minmax_triple",
    "hybrid_damped_triple",
    "weighted_inplace_07_03",
    "simultaneous_1step",
)

METHOD_DESCRIPTIONS: dict[str, str] = {
    "raw": "Raw test ensemble scores (baseline, no propagation)",
    "max_up": "Pure bottom-up max (children -> parents, 100% TPR)",
    "min_down": "Pure top-down min (parents -> children, 100% TPR)",
    "cafa_fill": "CAFA fill mode (bottom-up max only where P(N)==0)",
    "cafa6_postproc_lr01": "CAFA 6 code blend (0.90*raw + 0.05*max_up + 0.05*min_down)",
    "pure_minmax_triple": "Pure limits + triple average ((raw + max_up + min_down)/3)",
    "hybrid_damped_triple": "Unilateral 0.7/0.3 damped limits + triple average (current)",
    "weighted_inplace_07_03": "Unrestricted 0.7/0.3 in-place top-down/bottom-up + 1/2 avg",
    "simultaneous_1step": "Simultaneous 1-step Jacobi 0.7/0.3 average (non-in-place)",
}


@dataclass(frozen=True)
class OntologyDAGIndex:
    """Precomputed topological orders and index adjacency lists for a list of GO terms."""

    ontology: str
    terms: tuple[str, ...]
    topdown_indices: tuple[int, ...]     # root -> leaves (every ancestor before descendant)
    bottomup_indices: tuple[int, ...]    # leaves -> root (every descendant before ancestor)
    parents_by_idx: tuple[tuple[int, ...], ...]     # transitive ancestors present in `terms`
    children_by_idx: tuple[tuple[int, ...], ...]    # transitive descendants present in `terms`
    direct_edges: tuple[tuple[int, int], ...]       # (child_idx, parent_idx) for TPR auditing


_OBO_CACHE: dict[str, nx.MultiDiGraph] = {}


def _load_obo_cached(obo_path: Path) -> nx.MultiDiGraph:
    key = str(Path(obo_path).resolve())
    if key not in _OBO_CACHE:
        _OBO_CACHE[key] = obonet.read_obo(key)
    return _OBO_CACHE[key]


def build_ontology_dag_index(
    obo_path: Path | str,
    ontology: str,
    terms: list[str],
) -> OntologyDAGIndex:
    """
    Build exact topological traversal orders and transitive ancestor/descendant index
    maps restricted to `terms` from `obo_path`.

    In `obonet`, edges are directed `child -> parent`. Reversing the graph yields
    `parent -> child`, so `nx.topological_sort` on the reversed DAG strictly guarantees
    every ancestor is visited before every descendant (even on diamond subgraphs).
    """
    ont_upper = str(ontology).upper()
    go_graph = _load_obo_cached(Path(obo_path))
    term_to_idx = {str(t): idx for idx, t in enumerate(terms)}
    present_nodes = [t for t in terms if t in go_graph]

    # Build induced DAG (`parent -> child`) over the ontology component so topological sort is exact
    root_id = ONTOLOGY_ROOTS.get(ont_upper)
    if root_id is not None and root_id in go_graph:
        ont_nodes = nx.ancestors(go_graph, root_id) | {root_id}
        sub_c2p = go_graph.subgraph(ont_nodes)
    else:
        sub_c2p = go_graph

    sub_p2c = nx.DiGraph()
    sub_p2c.add_nodes_from(sub_c2p.nodes())
    for u, v in sub_c2p.edges():
        if u != v:
            sub_p2c.add_edge(v, u)  # parent -> child

    topo_nodes = list(nx.topological_sort(sub_p2c))
    topdown_indices = [term_to_idx[n] for n in topo_nodes if n in term_to_idx]
    # Include any terms missing from the OBO subgraph deterministically at the end
    seen_td = set(topdown_indices)
    for idx in range(len(terms)):
        if idx not in seen_td:
            topdown_indices.append(idx)
    bottomup_indices = list(reversed(topdown_indices))

    parents_by_idx: list[tuple[int, ...]] = [() for _ in range(len(terms))]
    children_by_idx: list[tuple[int, ...]] = [() for _ in range(len(terms))]
    direct_edges: list[tuple[int, int]] = []

    present_set = set(present_nodes)
    for t in present_nodes:
        i = term_to_idx[t]
        anc_in_terms = sorted(
            term_to_idx[a]
            for a in (nx.descendants(go_graph, t) & present_set)
            if a != t
        )
        desc_in_terms = sorted(
            term_to_idx[d]
            for d in (nx.ancestors(go_graph, t) & present_set)
            if d != t
        )
        parents_by_idx[i] = tuple(anc_in_terms)
        children_by_idx[i] = tuple(desc_in_terms)
        for p_idx in anc_in_terms:
            direct_edges.append((i, p_idx))

    return OntologyDAGIndex(
        ontology=ont_upper,
        terms=tuple(str(t) for t in terms),
        topdown_indices=tuple(topdown_indices),
        bottomup_indices=tuple(bottomup_indices),
        parents_by_idx=tuple(parents_by_idx),
        children_by_idx=tuple(children_by_idx),
        direct_edges=tuple(direct_edges),
    )


def get_missing_ancestor_terms(
    obo_path: Path | str,
    ontology: str,
    selected_terms: list[str],
) -> list[str]:
    """
    Return all ontology-valid ancestor GO terms of `selected_terms` that are NOT in
    `selected_terms` (excluding the trivial ontology root node), sorted deterministically.
    """
    ont_upper = str(ontology).upper()
    go_graph = _load_obo_cached(Path(obo_path))
    root_id = ONTOLOGY_ROOTS.get(ont_upper)
    if root_id is not None and root_id in go_graph:
        ont_nodes = nx.ancestors(go_graph, root_id)  # excludes root_id itself
    else:
        ont_nodes = set(go_graph.nodes())

    selected_set = set(selected_terms)
    extra: set[str] = set()
    for t in selected_terms:
        if t in go_graph:
            anc = nx.descendants(go_graph, t) & ont_nodes
            extra.update(anc - selected_set)
    return sorted(extra)


def _propagate_max_up_pure(y_pred: np.ndarray, dag: OntologyDAGIndex) -> np.ndarray:
    y_out = np.array(y_pred, dtype=np.float32, copy=True)
    for i in dag.bottomup_indices:
        ch = dag.children_by_idx[i]
        if ch:
            max_ch = np.max(y_out[:, ch], axis=1)
            np.maximum(y_out[:, i], max_ch, out=y_out[:, i])
    return y_out


def _propagate_min_down_pure(
    y_pred: np.ndarray,
    dag: OntologyDAGIndex,
    observed_mask: np.ndarray | None = None,
) -> np.ndarray:
    y_out = np.array(y_pred, dtype=np.float32, copy=True)
    for i in dag.topdown_indices:
        if observed_mask is not None and not observed_mask[i]:
            continue
        pa = dag.parents_by_idx[i]
        if observed_mask is not None:
            pa = tuple(p for p in pa if observed_mask[p])
        if pa:
            min_pa = np.min(y_out[:, pa], axis=1)
            np.minimum(y_out[:, i], min_pa, out=y_out[:, i])
    return y_out


def _propagate_cafa_fill(y_pred: np.ndarray, dag: OntologyDAGIndex) -> np.ndarray:
    y_out = np.array(y_pred, dtype=np.float32, copy=True)
    for i in dag.bottomup_indices:
        ch = dag.children_by_idx[i]
        if not ch:
            continue
        zero_mask = y_out[:, i] <= 0.0
        if np.any(zero_mask):
            y_out[zero_mask, i] = np.max(y_out[zero_mask][:, ch], axis=1)
    return y_out


def _propagate_hybrid_damped_triple(
    y_pred: np.ndarray,
    dag: OntologyDAGIndex,
    neighbor_weight: float = 0.7,
    observed_mask: np.ndarray | None = None,
) -> np.ndarray:
    self_weight = 1.0 - neighbor_weight
    y_max = np.array(y_pred, dtype=np.float32, copy=True)
    for i in dag.bottomup_indices:
        ch = dag.children_by_idx[i]
        if ch:
            max_ch = np.max(y_max[:, ch], axis=1)
            if observed_mask is not None and not observed_mask[i]:
                # Unpredicted ancestor: receive full unattenuated upward max
                np.maximum(y_max[:, i], max_ch, out=y_max[:, i])
            else:
                prop_v = neighbor_weight * max_ch + self_weight * y_max[:, i]
                np.maximum(y_max[:, i], prop_v, out=y_max[:, i])

    y_min = np.array(y_pred, dtype=np.float32, copy=True)
    for i in dag.topdown_indices:
        if observed_mask is not None and not observed_mask[i]:
            continue
        pa = dag.parents_by_idx[i]
        if observed_mask is not None:
            pa = tuple(p for p in pa if observed_mask[p])
        if pa:
            min_pa = np.min(y_min[:, pa], axis=1)
            prop_v = neighbor_weight * min_pa + self_weight * y_min[:, i]
            np.minimum(y_min[:, i], prop_v, out=y_min[:, i])

    out = ((y_pred + y_max + y_min) / 3.0).astype(np.float32, copy=False)
    if observed_mask is not None and not np.all(observed_mask):
        out[:, ~observed_mask] = y_max[:, ~observed_mask]
    return out


def _propagate_weighted_inplace_07_03(
    y_pred: np.ndarray,
    dag: OntologyDAGIndex,
    neighbor_weight: float = 0.7,
    observed_mask: np.ndarray | None = None,
) -> np.ndarray:
    self_weight = 1.0 - neighbor_weight
    y_min = np.array(y_pred, dtype=np.float32, copy=True)
    for i in dag.topdown_indices:
        if observed_mask is not None and not observed_mask[i]:
            continue
        pa = dag.parents_by_idx[i]
        if observed_mask is not None:
            pa = tuple(p for p in pa if observed_mask[p])
        if pa:
            min_pa = np.min(y_min[:, pa], axis=1)
            y_min[:, i] = neighbor_weight * min_pa + self_weight * y_pred[:, i]

    y_max = np.array(y_pred, dtype=np.float32, copy=True)
    for i in dag.bottomup_indices:
        ch = dag.children_by_idx[i]
        if ch:
            max_ch = np.max(y_max[:, ch], axis=1)
            if observed_mask is not None and not observed_mask[i]:
                y_max[:, i] = max_ch
            else:
                y_max[:, i] = neighbor_weight * max_ch + self_weight * y_pred[:, i]

    out = (0.5 * (y_min + y_max)).astype(np.float32, copy=False)
    if observed_mask is not None and not np.all(observed_mask):
        out[:, ~observed_mask] = y_max[:, ~observed_mask]
    return out


def _propagate_simultaneous_1step(
    y_pred: np.ndarray,
    dag: OntologyDAGIndex,
    neighbor_weight: float = 0.7,
    observed_mask: np.ndarray | None = None,
) -> np.ndarray:
    self_weight = 1.0 - neighbor_weight
    y_min = np.array(y_pred, dtype=np.float32, copy=True)
    y_max = np.array(y_pred, dtype=np.float32, copy=True)

    for i in range(y_pred.shape[1]):
        if observed_mask is None or observed_mask[i]:
            pa = dag.parents_by_idx[i]
            if observed_mask is not None:
                pa = tuple(p for p in pa if observed_mask[p])
            if pa:
                y_min[:, i] = neighbor_weight * np.min(y_pred[:, pa], axis=1) + self_weight * y_pred[:, i]
        ch = dag.children_by_idx[i]
        if ch:
            if observed_mask is not None and not observed_mask[i]:
                y_max[:, i] = np.max(y_pred[:, ch], axis=1)
            else:
                y_max[:, i] = neighbor_weight * np.max(y_pred[:, ch], axis=1) + self_weight * y_pred[:, i]

    out = (0.5 * (y_min + y_max)).astype(np.float32, copy=False)
    if observed_mask is not None and not np.all(observed_mask):
        out[:, ~observed_mask] = y_max[:, ~observed_mask]
    return out


def apply_hierarchical_method(
    y_pred: np.ndarray,
    method: str,
    dag: OntologyDAGIndex | None,
    observed_mask: np.ndarray | None = None,
) -> np.ndarray:
    """
    Apply a named hierarchical regularization method from `PURE_HIERARCHICAL_METHODS`
    to `y_pred` (`(n_samples, n_terms)`).

    If `observed_mask` (`(n_terms,)` bool) is provided, `False` entries represent
    unpredicted ancestor terms initialized to `0.0` that receive full unattenuated
    upward propagation from predicted descendants (without `/3` or `/2` dilution and
    without acting as artificial `0.0` caps during top-down `min_down` passes).
    """
    y_in = np.asarray(y_pred, dtype=np.float32)
    obs = np.asarray(observed_mask, dtype=bool) if observed_mask is not None else None
    if method == "raw" or dag is None:
        return y_in.copy()
    if method == "max_up":
        return _propagate_max_up_pure(y_in, dag)
    if method == "min_down":
        return _propagate_min_down_pure(y_in, dag, observed_mask=obs)
    if method == "cafa_fill":
        return _propagate_cafa_fill(y_in, dag)
    if method == "cafa6_postproc_lr01":
        y_max = _propagate_max_up_pure(y_in, dag)
        y_min = _propagate_min_down_pure(y_in, dag, observed_mask=obs)
        out = (0.90 * y_in + 0.05 * y_max + 0.05 * y_min).astype(np.float32, copy=False)
        if obs is not None and not np.all(obs):
            out[:, ~obs] = y_max[:, ~obs]
        return out
    if method == "pure_minmax_triple":
        y_max = _propagate_max_up_pure(y_in, dag)
        y_min = _propagate_min_down_pure(y_in, dag, observed_mask=obs)
        out = ((y_in + y_max + y_min) / 3.0).astype(np.float32, copy=False)
        if obs is not None and not np.all(obs):
            out[:, ~obs] = y_max[:, ~obs]
        return out
    if method == "hybrid_damped_triple":
        return _propagate_hybrid_damped_triple(y_in, dag, neighbor_weight=0.7, observed_mask=obs)
    if method == "weighted_inplace_07_03":
        return _propagate_weighted_inplace_07_03(y_in, dag, neighbor_weight=0.7, observed_mask=obs)
    if method == "simultaneous_1step":
        return _propagate_simultaneous_1step(y_in, dag, neighbor_weight=0.7, observed_mask=obs)
    raise ValueError(
        f"Unknown hierarchical regularization method '{method}'. "
        f"Expected one of: {list(PURE_HIERARCHICAL_METHODS)}"
    )


def compute_tpr_violation_rate(
    y_pred: np.ndarray,
    dag: OntologyDAGIndex | None,
    eps: float = 1e-6,
) -> float:
    """
    Compute the fraction (%) of `(protein, child -> ancestor)` pairs violating the
    True Path Rule (`y_pred[protein, child] > y_pred[protein, ancestor] + eps`).
    """
    if dag is None or not dag.direct_edges or y_pred.shape[0] == 0:
        return 0.0
    total_pairs = 0
    violations = 0
    for c_idx, p_idx in dag.direct_edges:
        diff = y_pred[:, c_idx] - y_pred[:, p_idx]
        violations += int(np.sum(diff > eps))
        total_pairs += y_pred.shape[0]
    return (100.0 * violations / total_pairs) if total_pairs > 0 else 0.0


def compute_per_column_oof_quality(
    y_pred_oof: np.ndarray,
    y_true_cwa: np.ndarray,
    y_true_owa: np.ndarray | None = None,
    *,
    is_deeploc: bool = False,
    min_positives: int = 5,
    n_thresholds: int = 65,
) -> dict[str, np.ndarray]:
    """
    Compute leak-free single-column OOF Validation quality metrics for every target column:
      - `cwa_auprc`: Average Precision (always finite when `pos >= min_positives`)
      - `cwa_fmax` : Maximum F1 across thresholds (always finite when `pos >= min_positives`)
      - `cwa_mcc`  : Maximum MCC across thresholds (always finite when `pos >= min_positives`)
      - `quality_score`: Mean of `(cwa_auprc, cwa_fmax, cwa_mcc)` in `[0, 1]` (never `None`
                         on evaluated columns; for DeepLoc computed over listed `in_deeploc` rows
                         so unlisted Swiss-Prot proteins do not distort category quality ranking).
    """
    y_p = np.asarray(y_pred_oof, dtype=np.float32)
    y_c = np.asarray(y_true_cwa, dtype=np.float32)

    if is_deeploc and y_true_owa is not None:
        in_dl = ~np.isnan(y_true_owa).all(axis=1)
        if np.any(in_dl):
            y_p = y_p[in_dl]
            y_c = y_c[in_dl]

    n_samples, n_cols = y_c.shape
    auprc_arr = np.full(n_cols, np.nan, dtype=np.float64)
    fmax_arr = np.full(n_cols, np.nan, dtype=np.float64)
    mcc_arr = np.full(n_cols, np.nan, dtype=np.float64)
    qual_arr = np.full(n_cols, np.nan, dtype=np.float64)
    pos_counts = np.sum(y_c >= 1.0, axis=0).astype(np.int64)

    thresholds = np.linspace(0.02, 0.98, n_thresholds, dtype=np.float32)

    for j in range(n_cols):
        n_pos = int(pos_counts[j])
        if n_pos < min_positives or n_pos >= n_samples:
            continue
        yt = (y_c[:, j] >= 1.0)
        yp = y_p[:, j]

        ap = float(average_precision_score(yt, yp))

        # Vectorized threshold sweep for single-column Fmax and Max-MCC
        preds = yp[:, None] >= thresholds[None, :]  # (n_samples, n_thr)
        tp = np.sum(preds & yt[:, None], axis=0, dtype=np.float64)
        fp = np.sum(preds & (~yt[:, None]), axis=0, dtype=np.float64)
        fn = float(n_pos) - tp
        tn = float(n_samples - n_pos) - fp

        f1_den = 2.0 * tp + fp + fn
        f1 = np.divide(2.0 * tp, f1_den, out=np.zeros_like(tp), where=f1_den > 0)
        col_fmax = float(np.max(f1))

        mcc_den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        mcc = np.divide(tp * tn - fp * fn, mcc_den, out=np.zeros_like(tp), where=mcc_den > 0)
        col_mcc = float(np.max(np.clip(mcc, 0.0, 1.0)))

        auprc_arr[j] = ap
        fmax_arr[j] = col_fmax
        mcc_arr[j] = col_mcc
        qual_arr[j] = (ap + col_fmax + col_mcc) / 3.0

    return {
        "pos_counts": pos_counts,
        "cwa_auprc": auprc_arr,
        "cwa_fmax": fmax_arr,
        "cwa_mcc": mcc_arr,
        "quality_score": qual_arr,
    }

