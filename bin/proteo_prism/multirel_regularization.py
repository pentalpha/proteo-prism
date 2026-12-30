"""
Stage 2 Integrative & Multi-Relational Hierarchical GO Regularization for Proteo-PRISM.

Implements all graph sanitization, weighted asymmetric multi-relational operators,
leak-free OOF quality-conditioned propagation, DeepLoc -> GO-CC anchoring & OOF
calibration, and memory-safe exact metric evaluation for `knowledgebase/hierarchical_prop.md`
Section 6 (HP1, HP1.9, HP2, HP3, HP4, and full integrative synergy):

Graph Directionality Convention (CRITICAL — `.obo` / `obonet` inversion guard):
  In Gene Ontology `.obo` files parsed by `obonet.read_obo`, every edge `(u, v, rel)`
  points from the stanza term `u` (`child` / `part` / `occurring_process` / `regulator`)
  to the referenced target `v` (`parent` / `whole` / `compartment` / `regulated_target`):
    - `u --[is_a]--> v`       : `u` is a subtype of `v`          (Bottom-Up: `u -> v`, Top-Down: `v -> u`)
    - `u --[part_of]--> v`    : `u` is part of `v` (e.g. MF->BP) (Bottom-Up: `u -> v`, Top-Down: `v -> u`)
    - `u --[occurs_in]--> v`  : `u` (BP/MF) occurs in `v` (CC)   (Bottom-Up: `u -> v`, Top-Down: `v -> u`)
    - `u --[regulates*]--> v` : `u` modulates `v`                (Bottom-Up: `u -> v`, Top-Down: disabled/weak)
    - `u --[*_during]--> v`   : `u` co-occurs temporally with `v`(Bottom-Up: `u -> v`, Top-Down: disabled)

  Consequently, in `G_c2p` (where directed edges are `u -> v`):
    - `nx.topological_sort(G_c2p)` visits every `u` (child) STRICTLY BEFORE `v` (parent) -> `bottomup_order`!
    - `reversed(bottomup_order)` visits every `v` (parent) STRICTLY BEFORE `u` (child) -> `topdown_order`!
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import obonet

ONTOLOGY_ROOTS: dict[str, str] = {
    "MF": "GO:0003674",
    "CC": "GO:0005575",
    "BP": "GO:0008150",
}
ROOT_TERMS_SET: frozenset[str] = frozenset(ONTOLOGY_ROOTS.values())

NAMESPACE_TO_TASK: dict[str, str] = {
    "molecular_function": "MF",
    "biological_process": "BP",
    "cellular_component": "CC",
}

# Permanently excluded relations per Section 6.2 (metadata + cycle-inducing inverse `has_part`)
PERMANENTLY_EXCLUDED_RELATIONS: frozenset[str] = frozenset(
    {
        "has_ontology_root_term",
        "term_tracker_item",
        "has_part",
    }
)

BACKBONE_RELATIONS: frozenset[str] = frozenset({"is_a", "part_of"})
SPATIAL_RELATIONS: frozenset[str] = frozenset({"occurs_in"})
REGULATES_POS_RELATIONS: frozenset[str] = frozenset({"regulates", "positively_regulates"})
REGULATES_NEG_RELATIONS: frozenset[str] = frozenset({"negatively_regulates"})
REGULATES_ALL_RELATIONS: frozenset[str] = REGULATES_POS_RELATIONS | REGULATES_NEG_RELATIONS
TEMPORAL_RELATIONS: frozenset[str] = frozenset({"happens_during", "starts_during", "ends_during"})

ALL_VALID_RELATIONS: frozenset[str] = (
    BACKBONE_RELATIONS | SPATIAL_RELATIONS | REGULATES_ALL_RELATIONS | TEMPORAL_RELATIONS
)

# Canonical HP2 Relational Weight Profiles (Section 6.3)
CANONICAL_WEIGHT_PROFILES: dict[str, dict[str, float]] = {
    "W_backbone_only": {
        "is_a": 1.0,
        "part_of": 1.0,
        "occurs_in": 0.0,
        "regulates": 0.0,
        "positively_regulates": 0.0,
        "negatively_regulates": 0.0,
        "happens_during": 0.0,
        "starts_during": 0.0,
        "ends_during": 0.0,
    },
    "W_uniform": {
        "is_a": 1.0,
        "part_of": 1.0,
        "occurs_in": 1.0,
        "regulates": 1.0,
        "positively_regulates": 1.0,
        "negatively_regulates": 1.0,
        "happens_during": 1.0,
        "starts_during": 1.0,
        "ends_during": 1.0,
    },
    "W_compressed_05": {
        "is_a": 1.0,
        "part_of": 1.0,
        "occurs_in": 0.90,
        "regulates": 0.75,
        "positively_regulates": 0.75,
        "negatively_regulates": 0.65,
        "happens_during": 0.50,
        "starts_during": 0.50,
        "ends_during": 0.50,
    },
    "W_wide": {
        "is_a": 1.0,
        "part_of": 1.0,
        "occurs_in": 0.85,
        "regulates": 0.50,
        "positively_regulates": 0.50,
        "negatively_regulates": 0.40,
        "happens_during": 0.25,
        "starts_during": 0.25,
        "ends_during": 0.25,
    },
    "W_conservative": {
        "is_a": 1.0,
        "part_of": 1.0,
        "occurs_in": 0.60,
        "regulates": 0.30,
        "positively_regulates": 0.30,
        "negatively_regulates": 0.20,
        "happens_during": 0.10,
        "starts_during": 0.10,
        "ends_during": 0.10,
    },
}


def make_weight_profile(
    *,
    w_backbone: float = 1.0,
    w_occurs: float = 0.0,
    w_reg_pos: float = 0.0,
    w_reg_neg: float = 0.0,
    w_temporal: float = 0.0,
) -> dict[str, float]:
    return {
        "is_a": float(w_backbone),
        "part_of": float(w_backbone),
        "occurs_in": float(w_occurs),
        "regulates": float(w_reg_pos),
        "positively_regulates": float(w_reg_pos),
        "negatively_regulates": float(w_reg_neg),
        "happens_during": float(w_temporal),
        "starts_during": float(w_temporal),
        "ends_during": float(w_temporal),
    }


def make_asymmetric_down_weights(
    up_weights: dict[str, float],
    *,
    allow_regulates_down: bool = False,
    allow_temporal_down: bool = False,
    occurs_down_scale: float = 1.0,
) -> dict[str, float]:
    """
    Build top-down (`weighted_min_down`) relational weights following Section 6.3:
      - `is_a`, `part_of`: full weight from `up_weights`
      - `occurs_in`: `up_weights['occurs_in'] * occurs_down_scale`
      - `regulates*`: `0.0` by default (non-execution of P does NOT forbid regulating P)
      - `*_during`: `0.0` by default (absence of P does NOT forbid temporal co-occurrence)
    """
    dn: dict[str, float] = {}
    for rel, w in up_weights.items():
        if rel in BACKBONE_RELATIONS:
            dn[rel] = float(w)
        elif rel in SPATIAL_RELATIONS:
            dn[rel] = float(w) * float(occurs_down_scale)
        elif rel in REGULATES_ALL_RELATIONS:
            dn[rel] = float(w) if allow_regulates_down else 0.0
        elif rel in TEMPORAL_RELATIONS:
            dn[rel] = float(w) if allow_temporal_down else 0.0
        else:
            dn[rel] = 0.0
    return dn


# Canonical DeepLoc -> UniProt SL -> GO-CC Reference Mapping Variants (Section 6.4)
# Note: In GO-CC (2026-03-25), GO:0005764 (lysosome) is_a GO:0000323 (lytic vacuole) is_a GO:0005773 (vacuole),
# so GO:0005773 (vacuole) is the exact Least Common Ancestor (LCA) of {lysosome, vacuole}.
DEEPLOC_MAPPING_VARIANTS: dict[str, list[dict[str, Any]]] = {
    # Variant 1: Official uniprotkb_sl2go 11-class mapping (with safe LCA GO:0005773 for Lysosome/Vacuole)
    "DL_Strict11": [
        {"deeploc_class": "Cytoplasm", "sl_codes": ["SL-0086"], "go_id": "GO:0005737", "go_name": "cytoplasm", "weight": 1.0},
        {"deeploc_class": "Nucleus", "sl_codes": ["SL-0191"], "go_id": "GO:0005634", "go_name": "nucleus", "weight": 1.0},
        {"deeploc_class": "Extracellular", "sl_codes": ["SL-0243", "SL-0112"], "go_id": "GO:0005576", "go_name": "extracellular region", "weight": 1.0},
        {"deeploc_class": "Cell membrane", "sl_codes": ["SL-0039"], "go_id": "GO:0005886", "go_name": "plasma membrane", "weight": 1.0},
        {"deeploc_class": "Mitochondrion", "sl_codes": ["SL-0173"], "go_id": "GO:0005739", "go_name": "mitochondrion", "weight": 1.0},
        {"deeploc_class": "Plastid", "sl_codes": ["SL-0209"], "go_id": "GO:0009536", "go_name": "plastid", "weight": 1.0},
        {"deeploc_class": "Endoplasmic reticulum", "sl_codes": ["SL-0095"], "go_id": "GO:0005783", "go_name": "endoplasmic reticulum", "weight": 1.0},
        {"deeploc_class": "Lysosome/Vacuole", "sl_codes": ["SL-0158", "SL-0272"], "go_id": "GO:0005773", "go_name": "vacuole (LCA of lysosome+vacuole)", "weight": 1.0},
        {"deeploc_class": "Golgi apparatus", "sl_codes": ["SL-0132"], "go_id": "GO:0005794", "go_name": "Golgi apparatus", "weight": 1.0},
        {"deeploc_class": "Peroxisome", "sl_codes": ["SL-0204"], "go_id": "GO:0005777", "go_name": "peroxisome", "weight": 1.0},
        {"deeploc_class": "Membrane", "sl_codes": ["SL-0162"], "go_id": "GO:0016020", "go_name": "membrane", "weight": 1.0},
    ],
    # Variant 2: Resolves Section 6.4 Point 1 semantic leakage by mapping DeepLoc Cytoplasm -> GO:0005829 (cytosol)
    # so organelle proteins (Mito, ER, Golgi) are NOT penalized by low DeepLoc Cytoplasm scores!
    "DL_Cytosol11": [
        {"deeploc_class": "Cytoplasm", "sl_codes": ["SL-0091"], "go_id": "GO:0005829", "go_name": "cytosol", "weight": 1.0},
        {"deeploc_class": "Nucleus", "sl_codes": ["SL-0191"], "go_id": "GO:0005634", "go_name": "nucleus", "weight": 1.0},
        {"deeploc_class": "Extracellular", "sl_codes": ["SL-0243", "SL-0112"], "go_id": "GO:0005576", "go_name": "extracellular region", "weight": 1.0},
        {"deeploc_class": "Cell membrane", "sl_codes": ["SL-0039"], "go_id": "GO:0005886", "go_name": "plasma membrane", "weight": 1.0},
        {"deeploc_class": "Mitochondrion", "sl_codes": ["SL-0173"], "go_id": "GO:0005739", "go_name": "mitochondrion", "weight": 1.0},
        {"deeploc_class": "Plastid", "sl_codes": ["SL-0209"], "go_id": "GO:0009536", "go_name": "plastid", "weight": 1.0},
        {"deeploc_class": "Endoplasmic reticulum", "sl_codes": ["SL-0095"], "go_id": "GO:0005783", "go_name": "endoplasmic reticulum", "weight": 1.0},
        {"deeploc_class": "Lysosome/Vacuole", "sl_codes": ["SL-0158", "SL-0272"], "go_id": "GO:0005773", "go_name": "vacuole (LCA of lysosome+vacuole)", "weight": 1.0},
        {"deeploc_class": "Golgi apparatus", "sl_codes": ["SL-0132"], "go_id": "GO:0005794", "go_name": "Golgi apparatus", "weight": 1.0},
        {"deeploc_class": "Peroxisome", "sl_codes": ["SL-0204"], "go_id": "GO:0005777", "go_name": "peroxisome", "weight": 1.0},
        {"deeploc_class": "Membrane", "sl_codes": ["SL-0162"], "go_id": "GO:0016020", "go_name": "membrane", "weight": 1.0},
    ],
    # Variant 3: Omits Cytoplasm altogether (10 unambiguous non-leaking compartment/membrane anchors)
    "DL_NoCyto10": [
        {"deeploc_class": "Nucleus", "sl_codes": ["SL-0191"], "go_id": "GO:0005634", "go_name": "nucleus", "weight": 1.0},
        {"deeploc_class": "Extracellular", "sl_codes": ["SL-0243", "SL-0112"], "go_id": "GO:0005576", "go_name": "extracellular region", "weight": 1.0},
        {"deeploc_class": "Cell membrane", "sl_codes": ["SL-0039"], "go_id": "GO:0005886", "go_name": "plasma membrane", "weight": 1.0},
        {"deeploc_class": "Mitochondrion", "sl_codes": ["SL-0173"], "go_id": "GO:0005739", "go_name": "mitochondrion", "weight": 1.0},
        {"deeploc_class": "Plastid", "sl_codes": ["SL-0209"], "go_id": "GO:0009536", "go_name": "plastid", "weight": 1.0},
        {"deeploc_class": "Endoplasmic reticulum", "sl_codes": ["SL-0095"], "go_id": "GO:0005783", "go_name": "endoplasmic reticulum", "weight": 1.0},
        {"deeploc_class": "Lysosome/Vacuole", "sl_codes": ["SL-0158", "SL-0272"], "go_id": "GO:0005773", "go_name": "vacuole (LCA of lysosome+vacuole)", "weight": 1.0},
        {"deeploc_class": "Golgi apparatus", "sl_codes": ["SL-0132"], "go_id": "GO:0005794", "go_name": "Golgi apparatus", "weight": 1.0},
        {"deeploc_class": "Peroxisome", "sl_codes": ["SL-0204"], "go_id": "GO:0005777", "go_name": "peroxisome", "weight": 1.0},
        {"deeploc_class": "Membrane", "sl_codes": ["SL-0162"], "go_id": "GO:0016020", "go_name": "membrane", "weight": 1.0},
    ],
    # Variant 4: Dual attenuated 1:N Lysosome (0.5) + Vacuole (1.0) + Cytosol (1.0) + Peripheral -> GO:0019898
    "DL_CytosolDualLysoTopo": [
        {"deeploc_class": "Cytoplasm", "sl_codes": ["SL-0091"], "go_id": "GO:0005829", "go_name": "cytosol", "weight": 1.0},
        {"deeploc_class": "Nucleus", "sl_codes": ["SL-0191"], "go_id": "GO:0005634", "go_name": "nucleus", "weight": 1.0},
        {"deeploc_class": "Extracellular", "sl_codes": ["SL-0243", "SL-0112"], "go_id": "GO:0005576", "go_name": "extracellular region", "weight": 1.0},
        {"deeploc_class": "Cell membrane", "sl_codes": ["SL-0039"], "go_id": "GO:0005886", "go_name": "plasma membrane", "weight": 1.0},
        {"deeploc_class": "Mitochondrion", "sl_codes": ["SL-0173"], "go_id": "GO:0005739", "go_name": "mitochondrion", "weight": 1.0},
        {"deeploc_class": "Plastid", "sl_codes": ["SL-0209"], "go_id": "GO:0009536", "go_name": "plastid", "weight": 1.0},
        {"deeploc_class": "Endoplasmic reticulum", "sl_codes": ["SL-0095"], "go_id": "GO:0005783", "go_name": "endoplasmic reticulum", "weight": 1.0},
        {"deeploc_class": "Lysosome/Vacuole", "sl_codes": ["SL-0272"], "go_id": "GO:0005773", "go_name": "vacuole", "weight": 1.0},
        {"deeploc_class": "Lysosome/Vacuole", "sl_codes": ["SL-0158"], "go_id": "GO:0005764", "go_name": "lysosome", "weight": 0.5},
        {"deeploc_class": "Golgi apparatus", "sl_codes": ["SL-0132"], "go_id": "GO:0005794", "go_name": "Golgi apparatus", "weight": 1.0},
        {"deeploc_class": "Peroxisome", "sl_codes": ["SL-0204"], "go_id": "GO:0005777", "go_name": "peroxisome", "weight": 1.0},
        {"deeploc_class": "Membrane", "sl_codes": ["SL-0162"], "go_id": "GO:0016020", "go_name": "membrane", "weight": 1.0},
        {"deeploc_class": "Transmembrane", "sl_codes": ["KW-0812"], "go_id": "GO:0016020", "go_name": "membrane", "weight": 1.0},
        {"deeploc_class": "Peripheral", "sl_codes": ["SL-9903"], "go_id": "GO:0019898", "go_name": "extrinsic component of membrane", "weight": 0.75},
    ],
}

_OBO_MULTIGRAPH_CACHE: dict[str, nx.MultiDiGraph] = {}


def load_obo_multigraph_cached(obo_path: Path | str) -> nx.MultiDiGraph:
    key = str(Path(obo_path).resolve())
    if key not in _OBO_MULTIGRAPH_CACHE:
        _OBO_MULTIGRAPH_CACHE[key] = obonet.read_obo(key)
    return _OBO_MULTIGRAPH_CACHE[key]


def get_term_task(go_graph: nx.MultiDiGraph, term: str) -> str:
    if term not in go_graph:
        return "UNKNOWN"
    ns = go_graph.nodes[term].get("namespace", "")
    return NAMESPACE_TO_TASK.get(ns, "UNKNOWN")


def audit_relation_subset_acyclicity(
    obo_path: Path | str,
    allowed_relations: set[str] | frozenset[str],
    *,
    allow_cross_ontology: bool = True,
) -> dict[str, Any]:
    """
    Formal Section 6.2 DAG verification on `obo_path` restricted to `allowed_relations`
    (always excluding `PERMANENTLY_EXCLUDED_RELATIONS` and trivial roots).
    """
    g_raw = load_obo_multigraph_cached(obo_path)
    dg = nx.DiGraph()
    edge_counts = Counter()
    cross_counts = Counter()

    for n in g_raw.nodes():
        if n not in ROOT_TERMS_SET:
            dg.add_node(n)

    for u, v, rel in g_raw.edges(keys=True):
        if u == v or u in ROOT_TERMS_SET or v in ROOT_TERMS_SET:
            continue
        if rel in PERMANENTLY_EXCLUDED_RELATIONS or rel not in allowed_relations:
            continue
        tu = get_term_task(g_raw, u)
        tv = get_term_task(g_raw, v)
        if not allow_cross_ontology and tu != tv:
            continue
        dg.add_edge(u, v, rel=rel)
        edge_counts[rel] += 1
        if tu != tv:
            cross_counts[f"{tu}->{tv}:{rel}"] += 1

    is_dag = nx.is_directed_acyclic_graph(dg)
    sccs = [sorted(c) for c in nx.strongly_connected_components(dg) if len(c) > 1]
    scc_rel_types: Counter[str] = Counter()
    if sccs:
        for comp in sccs:
            cset = set(comp)
            for u in comp:
                for v, kd in g_raw[u].items():
                    if v in cset:
                        for rel in kd:
                            if rel in allowed_relations and rel not in PERMANENTLY_EXCLUDED_RELATIONS:
                                scc_rel_types[rel] += 1

    return {
        "obo_path": str(Path(obo_path).name),
        "allowed_relations": sorted(allowed_relations - PERMANENTLY_EXCLUDED_RELATIONS),
        "allow_cross_ontology": allow_cross_ontology,
        "n_nodes": dg.number_of_nodes(),
        "n_edges": dg.number_of_edges(),
        "edge_counts_by_rel": dict(edge_counts),
        "cross_ontology_edges": dict(cross_counts),
        "is_dag": bool(is_dag),
        "n_non_trivial_sccs": len(sccs),
        "max_scc_size": max((len(c) for c in sccs), default=0),
        "scc_closing_relations": dict(scc_rel_types),
        "sample_sccs": sccs[:5],
    }


@dataclass(frozen=True)
class MultiRelDAGIndex:
    """
    Active-node pruned multi-relational DAG index over `go.obo` or `go-basic.obo`.

    Preserves 100% of multi-hop paths through unmodeled intermediate GO terms (`< 40`
    proteins or filtered out by threshold) while keeping arrays compact and fast.

    In all index lists:
      - Indices `0 .. n_eval - 1` correspond 1-to-1 in exact order to `eval_terms`!
      - Indices `n_eval .. n_active - 1` are unmodeled intermediate bridge GO terms.
      - `bottomup_order` visits every `u` (child) STRICTLY BEFORE `v` (parent).
      - `topdown_order` visits every `v` (parent) STRICTLY BEFORE `u` (child).
    """

    eval_terms: tuple[str, ...]
    eval_tasks: tuple[str, ...]
    active_terms: tuple[str, ...]
    active_tasks: tuple[str, ...]
    n_eval: int
    n_active: int
    bottomup_order: tuple[int, ...]
    topdown_order: tuple[int, ...]
    # Direct active-DAG incoming children `u -> i` with `(u_indices, rel_types)`
    in_children_idx: tuple[np.ndarray, ...]
    in_children_rels: tuple[tuple[str, ...], ...]
    in_children_src_tasks: tuple[tuple[str, ...], ...]
    # Direct active-DAG outgoing parents `i -> v` with `(v_indices, rel_types)`
    out_parents_idx: tuple[np.ndarray, ...]
    out_parents_rels: tuple[tuple[str, ...], ...]
    out_parents_dst_tasks: tuple[tuple[str, ...], ...]
    # Strict intra-ontology `{is_a, part_of}` ancestor pairs `(child_eval_idx, parent_eval_idx)` for Section 6.6 TPR audit
    strict_backbone_tpr_pairs: tuple[tuple[int, int], ...]


def build_multirel_dag_index(
    obo_path: Path | str,
    eval_terms: list[str],
    allowed_relations: set[str] | frozenset[str] = ALL_VALID_RELATIONS,
    *,
    allow_cross_ontology: bool = True,
    allowed_cross_pairs: set[tuple[str, str]] | None = None,
) -> MultiRelDAGIndex:
    """
    Construct a sanitized, verified-acyclic `MultiRelDAGIndex` from `obo_path`.

    Parameters
    ----------
    eval_terms : list[str]
        Ordered list of evaluated GO columns (placed at indices `0 .. len(eval_terms)-1`).
    allowed_relations : set[str]
        Subset of relations to include (`PERMANENTLY_EXCLUDED_RELATIONS` are always dropped).
    allow_cross_ontology : bool
        If False, drops any edge `(u -> v)` where `task(u) != task(v)`.
    allowed_cross_pairs : set[tuple[str, str]] | None
        Optional whitelist of `(task_u, task_v)` cross-ontology pairs (e.g. `{('MF','BP'), ('MF','CC')}`
        for HP1.9). Intra-ontology edges `(t, t)` are always kept.
    """
    g_raw = load_obo_multigraph_cached(obo_path)
    valid_rels = set(allowed_relations) - PERMANENTLY_EXCLUDED_RELATIONS

    # Step 1: Build full filtered MultiDiGraph (storing all valid parallel relation tags per `(u, v)`)
    edge_rels_map: dict[tuple[str, str], set[str]] = defaultdict(set)
    dg_full = nx.DiGraph()
    for n in g_raw.nodes():
        if n not in ROOT_TERMS_SET:
            dg_full.add_node(n)

    for u, v, rel in g_raw.edges(keys=True):
        if u == v or u in ROOT_TERMS_SET or v in ROOT_TERMS_SET:
            continue
        if rel not in valid_rels:
            continue
        tu = get_term_task(g_raw, u)
        tv = get_term_task(g_raw, v)
        if tu != tv:
            if not allow_cross_ontology:
                continue
            if allowed_cross_pairs is not None and (tu, tv) not in allowed_cross_pairs:
                continue
        dg_full.add_edge(u, v)
        edge_rels_map[(u, v)].add(rel)

    if not nx.is_directed_acyclic_graph(dg_full):
        sccs = [sorted(c) for c in nx.strongly_connected_components(dg_full) if len(c) > 1]
        raise ValueError(
            f"Graph from {Path(obo_path).name} with relations {sorted(valid_rels)} is NOT a DAG! "
            f"Found {len(sccs)} non-trivial SCCs (sample: {sccs[:2]})."
        )

    # Step 2: Prune to `eval_terms` + unmodeled bridge nodes lying strictly between two `eval_terms`
    eval_present = [t for t in eval_terms if t in dg_full]
    eval_set = set(eval_terms)

    # Forward reachability from `eval_present` (`u -> ... -> x`, so `x` has an evaluated descendant `u`)
    has_eval_desc: set[str] = set(eval_present)
    frontier = list(eval_present)
    while frontier:
        curr = frontier.pop()
        for nxt in dg_full.successors(curr):
            if nxt not in has_eval_desc:
                has_eval_desc.add(nxt)
                frontier.append(nxt)

    # Backward reachability from `eval_present` (`x -> ... -> v`, so `x` has an evaluated ancestor `v`)
    has_eval_anc: set[str] = set(eval_present)
    frontier = list(eval_present)
    while frontier:
        curr = frontier.pop()
        for prv in dg_full.predecessors(curr):
            if prv not in has_eval_anc:
                has_eval_anc.add(prv)
                frontier.append(prv)

    bridge_nodes = sorted((has_eval_desc & has_eval_anc) - eval_set)
    active_terms = list(eval_terms) + bridge_nodes
    term_to_idx = {t: i for i, t in enumerate(active_terms)}
    n_eval = len(eval_terms)
    n_active = len(active_terms)

    active_tasks = [get_term_task(g_raw, t) for t in active_terms]
    eval_tasks = active_tasks[:n_eval]

    # Step 3: Build active induced DAG `dg_active` (edges `u -> v`, child -> parent)
    dg_active = nx.DiGraph()
    dg_active.add_nodes_from(range(n_active))
    in_ch_lists: list[list[tuple[int, str, str]]] = [[] for _ in range(n_active)]
    out_pa_lists: list[list[tuple[int, str, str]]] = [[] for _ in range(n_active)]

    active_present_set = set(active_terms) & set(dg_full.nodes())
    for u in active_terms:
        if u not in active_present_set:
            continue
        ui = term_to_idx[u]
        tu = active_tasks[ui]
        for v in dg_full.successors(u):
            if v not in term_to_idx:
                continue
            vi = term_to_idx[v]
            tv = active_tasks[vi]
            dg_active.add_edge(ui, vi)
            # Keep every distinct relation on `(u, v)` as separate parallel entries so weight lookup
            # naturally takes `max` over parallel relations at runtime!
            for rel in sorted(edge_rels_map[(u, v)]):
                in_ch_lists[vi].append((ui, rel, tu))
                out_pa_lists[ui].append((vi, rel, tv))

    # CRITICAL `.obo` orientation check:
    # Since edges in `dg_active` are `child (ui) -> parent (vi)`, `nx.topological_sort(dg_active)`
    # places every `ui` (child) STRICTLY BEFORE `vi` (parent) -> exact `bottomup_order`!
    bottomup_order = tuple(nx.topological_sort(dg_active))
    topdown_order = tuple(reversed(bottomup_order))

    in_children_idx = tuple(
        np.array([x[0] for x in lst], dtype=np.int64) for lst in in_ch_lists
    )
    in_children_rels = tuple(tuple(x[1] for x in lst) for lst in in_ch_lists)
    in_children_src_tasks = tuple(tuple(x[2] for x in lst) for lst in in_ch_lists)

    out_parents_idx = tuple(
        np.array([x[0] for x in lst], dtype=np.int64) for lst in out_pa_lists
    )
    out_parents_rels = tuple(tuple(x[1] for x in lst) for lst in out_pa_lists)
    out_parents_dst_tasks = tuple(tuple(x[2] for x in lst) for lst in out_pa_lists)

    # Step 4: Build strict intra-ontology `{is_a, part_of}` transitive ancestor pairs for Section 6.6 TPR audit
    dg_strict = nx.DiGraph()
    for n in g_raw.nodes():
        if n not in ROOT_TERMS_SET:
            dg_strict.add_node(n)
    for u, v, rel in g_raw.edges(keys=True):
        if u == v or u in ROOT_TERMS_SET or v in ROOT_TERMS_SET:
            continue
        if rel in BACKBONE_RELATIONS and get_term_task(g_raw, u) == get_term_task(g_raw, v):
            dg_strict.add_edge(u, v)

    eval_only_map = {t: i for i, t in enumerate(eval_terms)}
    eval_in_strict = set(eval_terms) & set(dg_strict.nodes())
    tpr_pairs: list[tuple[int, int]] = []
    for t in eval_terms:
        if t not in eval_in_strict:
            continue
        ci = eval_only_map[t]
        for anc in sorted(nx.descendants(dg_strict, t) & eval_in_strict):
            if anc != t:
                tpr_pairs.append((ci, eval_only_map[anc]))

    return MultiRelDAGIndex(
        eval_terms=tuple(eval_terms),
        eval_tasks=tuple(eval_tasks),
        active_terms=tuple(active_terms),
        active_tasks=tuple(active_tasks),
        n_eval=n_eval,
        n_active=n_active,
        bottomup_order=bottomup_order,
        topdown_order=topdown_order,
        in_children_idx=in_children_idx,
        in_children_rels=in_children_rels,
        in_children_src_tasks=in_children_src_tasks,
        out_parents_idx=out_parents_idx,
        out_parents_rels=out_parents_rels,
        out_parents_dst_tasks=out_parents_dst_tasks,
        strict_backbone_tpr_pairs=tuple(tpr_pairs),
    )


def compute_strict_tpr_violation_pct(
    y_pred: np.ndarray,
    dag: MultiRelDAGIndex,
    eps: float = 1e-6,
) -> float:
    """
    Section 6.6 Criterion 2: fraction (%) of `(protein, child -> ancestor)` pairs
    violating the True Path Rule strictly on intra-ontology `{is_a, part_of}` edges.
    """
    if not dag.strict_backbone_tpr_pairs or y_pred.shape[0] == 0:
        return 0.0
    n_samples = y_pred.shape[0]
    c_arr = np.array([p[0] for p in dag.strict_backbone_tpr_pairs], dtype=np.int64)
    p_arr = np.array([p[1] for p in dag.strict_backbone_tpr_pairs], dtype=np.int64)
    # Chunk pairs by 2048 to stay tiny in memory
    violations = 0
    for s in range(0, len(c_arr), 2048):
        cs = c_arr[s : s + 2048]
        ps = p_arr[s : s + 2048]
        violations += int(np.sum((y_pred[:, cs] - y_pred[:, ps]) > eps))
    total_pairs = n_samples * len(c_arr)
    return (100.0 * violations / total_pairs) if total_pairs > 0 else 0.0


def _compute_bridged_1hop_neighbors(
    dag: MultiRelDAGIndex,
    edge_weights_by_node: list[np.ndarray],
    *,
    is_bottom_up: bool,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """
    Compute 1-evaluated-hop adjacency across unmodeled bridge nodes (`>= dag.n_eval`).

    If `u` (evaluated) connects to `v` (evaluated) either directly OR solely through
    unmodeled intermediate ontology nodes (`x >= n_eval`), collapse the unmodeled
    chain into its maximum path product weight `W(u, v)` so 1-Hop Jacobi reads strictly
    from `P_base` without losing relationships bridged by `< 40`-protein GO terms!
    """
    n_eval = dag.n_eval
    n_active = dag.n_active

    if is_bottom_up:
        # Traverse bottom-up (`u -> v`); each node maintains `{eval_src_idx: max_weight}`
        # Evaluated nodes emit themselves (`{i: 1.0}`) to outgoing edges, and do NOT
        # forward ancestors' signals across themselves (stopping at 1 evaluated hop!).
        reach_from_eval: list[dict[int, float]] = [{} for _ in range(n_active)]
        out_idx_list: list[np.ndarray] = [np.empty(0, dtype=np.int64) for _ in range(n_eval)]
        out_w_list: list[np.ndarray] = [np.empty(0, dtype=np.float32) for _ in range(n_eval)]

        for node in dag.bottomup_order:
            ch_arr = dag.in_children_idx[node]
            w_arr = edge_weights_by_node[node]
            acc: dict[int, float] = {}
            for k in range(len(ch_arr)):
                w_e = float(w_arr[k])
                if w_e <= 0.0:
                    continue
                u = int(ch_arr[k])
                if u < n_eval:
                    if w_e > acc.get(u, 0.0):
                        acc[u] = w_e
                else:
                    for src_eval, w_prev in reach_from_eval[u].items():
                        w_tot = w_prev * w_e
                        if w_tot > acc.get(src_eval, 0.0):
                            acc[src_eval] = w_tot
            if node < n_eval:
                if acc:
                    items = sorted(acc.items())
                    out_idx_list[node] = np.array([it[0] for it in items], dtype=np.int64)
                    out_w_list[node] = np.array([it[1] for it in items], dtype=np.float32)
            else:
                reach_from_eval[node] = acc
        return out_idx_list, out_w_list

    # Top-down (`v -> u` via `out_parents_idx`): evaluated parents emit themselves, unmodeled bridges forward
    reach_from_parent: list[dict[int, float]] = [{} for _ in range(n_active)]
    pa_idx_list: list[np.ndarray] = [np.empty(0, dtype=np.int64) for _ in range(n_eval)]
    pa_w_list: list[np.ndarray] = [np.empty(0, dtype=np.float32) for _ in range(n_eval)]

    for node in dag.topdown_order:
        pa_arr = dag.out_parents_idx[node]
        w_arr = edge_weights_by_node[node]
        acc = {}
        for k in range(len(pa_arr)):
            w_e = float(w_arr[k])
            if w_e <= 0.0:
                continue
            v = int(pa_arr[k])
            if v < n_eval:
                if w_e > acc.get(v, 0.0):
                    acc[v] = w_e
            else:
                for dst_eval, w_prev in reach_from_parent[v].items():
                    w_tot = w_prev * w_e
                    if w_tot > acc.get(dst_eval, 0.0):
                        acc[dst_eval] = w_tot
        if node < n_eval:
            if acc:
                items = sorted(acc.items())
                pa_idx_list[node] = np.array([it[0] for it in items], dtype=np.int64)
                pa_w_list[node] = np.array([it[1] for it in items], dtype=np.float32)
        else:
            reach_from_parent[node] = acc
    return pa_idx_list, pa_w_list


def weighted_max_up(
    y_base: np.ndarray,
    dag: MultiRelDAGIndex,
    up_weights: dict[str, float],
    *,
    cascade: bool = True,
    source_term_gates: np.ndarray | None = None,
    frozen_tasks: set[str] | None = None,
) -> np.ndarray:
    """
    Section 6.3 / HP3 Attenuated Bottom-Up Reinforcement (`weighted_max_up`):
      `P_max^(w)(N) = max(P_base(N), max_{(m -> N)} (w_r * g(q_m) * P_src(m)))`

    - Unmodeled bridge nodes (`>= dag.n_eval`) initialize to neutral `0.0`.
    - `source_term_gates` (`(n_eval,)` in `[0, 1]`): optional leak-free OOF quality gate
      attenuating outgoing signals from poorly-classified evaluated source terms `m`.
    - `frozen_tasks` (e.g. `{"MF"}` for HP1.9): tasks whose own output columns are locked
      to `y_base` (`read-only donors`).
    """
    n_samples, n_eval = y_base.shape
    assert n_eval == dag.n_eval

    src_gate_active = np.ones(dag.n_active, dtype=np.float32)
    if source_term_gates is not None:
        src_gate_active[:n_eval] = np.clip(np.asarray(source_term_gates, dtype=np.float32), 0.0, 1.0)

    # Precompute effective edge weight array per active node
    eff_w_by_node: list[np.ndarray] = []
    for node in range(dag.n_active):
        ch_arr = dag.in_children_idx[node]
        if len(ch_arr) == 0:
            eff_w_by_node.append(np.empty(0, dtype=np.float32))
            continue
        rels = dag.in_children_rels[node]
        w_e = np.array(
            [float(up_weights.get(r, 0.0)) for r in rels],
            dtype=np.float32,
        ) * src_gate_active[ch_arr]
        eff_w_by_node.append(w_e)

    if not cascade:
        # 1-evaluated-hop Jacobi (collapsing only unmodeled intermediate ontology bridges)
        hop_ch, hop_w = _compute_bridged_1hop_neighbors(dag, eff_w_by_node, is_bottom_up=True)
        y_out = np.array(y_base, dtype=np.float32, copy=True)
        for i in range(n_eval):
            if frozen_tasks and dag.eval_tasks[i] in frozen_tasks:
                continue
            ch = hop_ch[i]
            if len(ch) > 0:
                cand = y_base[:, ch] * hop_w[i][None, :]
                np.maximum(y_out[:, i], np.max(cand, axis=1), out=y_out[:, i])
        return y_out

    # Full DAG cascade in-place (`bottomup_order` visits every child strictly before parent)
    buf = np.zeros((n_samples, dag.n_active), dtype=np.float32)
    buf[:, :n_eval] = y_base

    for node in dag.bottomup_order:
        if node < n_eval and frozen_tasks and dag.eval_tasks[node] in frozen_tasks:
            continue
        ch_arr = dag.in_children_idx[node]
        if len(ch_arr) == 0:
            continue
        w_e = eff_w_by_node[node]
        pos_mask = w_e > 0.0
        if not np.any(pos_mask):
            continue
        ch_pos = ch_arr[pos_mask]
        w_pos = w_e[pos_mask]
        if len(ch_pos) == 1:
            np.maximum(buf[:, node], buf[:, ch_pos[0]] * w_pos[0], out=buf[:, node])
        else:
            cand = buf[:, ch_pos] * w_pos[None, :]
            np.maximum(buf[:, node], np.max(cand, axis=1), out=buf[:, node])

    return np.ascontiguousarray(buf[:, :n_eval], dtype=np.float32)


def weighted_min_down(
    y_base: np.ndarray,
    dag: MultiRelDAGIndex,
    down_weights: dict[str, float],
    *,
    observed_mask: np.ndarray | None = None,
    cascade: bool = True,
    parent_term_gates: np.ndarray | None = None,
    frozen_tasks: set[str] | None = None,
) -> np.ndarray:
    """
    Section 6.3 / HP3 Fuzzy-Implication Relaxed Top-Down Cap (`weighted_min_down`):
      `c_down(N -> k) = 1 - w_eff * (1 - P_src(k)) = (1 - w_eff) + w_eff * P_src(k)`
      `P_min^(w)(N)   = min(P_base(N), min_{(N -> k)} c_down(N -> k))`

    Boundary check:
      - `w_eff = 1.0` -> `c_down = P_src(k)` (exact `min_down` cap)
      - `w_eff = 0.0` -> `c_down = 1.0`      (strictly neutral, zero cap!)
    - Unobserved extra-ancestor columns (`observed_mask[k] == False`) and unmodeled bridge
      nodes (`k >= dag.n_eval`) act as neutral `1.0` pass-throughs (never capping descendants
      with artificial zeros!).
    """
    n_samples, n_eval = y_base.shape
    assert n_eval == dag.n_eval

    obs_eval = (
        np.asarray(observed_mask, dtype=bool)
        if observed_mask is not None
        else np.ones(n_eval, dtype=bool)
    )
    pa_gate_active = np.ones(dag.n_active, dtype=np.float32)
    if parent_term_gates is not None:
        pa_gate_active[:n_eval] = np.clip(np.asarray(parent_term_gates, dtype=np.float32), 0.0, 1.0)
    # Unobserved evaluated columns (e.g. extra ancestors initialized at 0 in Stage 1) cannot initiate caps,
    # though in cascade mode they CAN forward a cap from higher observed ancestors if initialized to 1.0!
    eff_w_by_node: list[np.ndarray] = []
    for node in range(dag.n_active):
        pa_arr = dag.out_parents_idx[node]
        if len(pa_arr) == 0:
            eff_w_by_node.append(np.empty(0, dtype=np.float32))
            continue
        rels = dag.out_parents_rels[node]
        w_e = np.array(
            [float(down_weights.get(r, 0.0)) for r in rels],
            dtype=np.float32,
        ) * pa_gate_active[pa_arr]
        eff_w_by_node.append(w_e)

    if not cascade:
        # Zero out direct cap initiation from unobserved evaluated columns in 1-hop Jacobi
        obs_active = np.ones(dag.n_active, dtype=bool)
        obs_active[:n_eval] = obs_eval
        for node in range(dag.n_active):
            pa_arr = dag.out_parents_idx[node]
            if len(pa_arr) > 0:
                unobs_pa = (pa_arr < n_eval) & (~obs_active[pa_arr])
                if np.any(unobs_pa):
                    eff_w_by_node[node] = eff_w_by_node[node].copy()
                    eff_w_by_node[node][unobs_pa] = 0.0

        hop_pa, hop_w = _compute_bridged_1hop_neighbors(dag, eff_w_by_node, is_bottom_up=False)
        y_out = np.array(y_base, dtype=np.float32, copy=True)
        for i in range(n_eval):
            if not obs_eval[i]:
                continue
            if frozen_tasks and dag.eval_tasks[i] in frozen_tasks:
                continue
            pa = hop_pa[i]
            if len(pa) > 0:
                w_p = hop_w[i][None, :]
                cand = (1.0 - w_p) + y_base[:, pa] * w_p
                np.minimum(y_out[:, i], np.min(cand, axis=1), out=y_out[:, i])
        return y_out

    # Full DAG cascade in-place (`topdown_order` visits every parent strictly before child)
    buf = np.ones((n_samples, dag.n_active), dtype=np.float32)
    eval_obs_cols = np.flatnonzero(obs_eval)
    buf[:, eval_obs_cols] = y_base[:, eval_obs_cols]

    for node in dag.topdown_order:
        if node < n_eval and frozen_tasks and dag.eval_tasks[node] in frozen_tasks:
            continue
        pa_arr = dag.out_parents_idx[node]
        if len(pa_arr) == 0:
            continue
        w_e = eff_w_by_node[node]
        pos_mask = w_e > 0.0
        if not np.any(pos_mask):
            continue
        pa_pos = pa_arr[pos_mask]
        w_pos = w_e[pos_mask]
        if len(pa_pos) == 1:
            wp = float(w_pos[0])
            cand_1 = (1.0 - wp) + buf[:, pa_pos[0]] * wp
            np.minimum(buf[:, node], cand_1, out=buf[:, node])
        else:
            wp = w_pos[None, :]
            cand = (1.0 - wp) + buf[:, pa_pos] * wp
            np.minimum(buf[:, node], np.min(cand, axis=1), out=buf[:, node])

    y_out = np.array(y_base, dtype=np.float32, copy=True)
    y_out[:, eval_obs_cols] = buf[:, eval_obs_cols]
    return y_out


def apply_stage1_intra_regularization(
    y_raw: np.ndarray,
    dag_intra: MultiRelDAGIndex,
    observed_mask: np.ndarray | None = None,
    *,
    source_term_gates_up: np.ndarray | None = None,
    parent_term_gates_down: np.ndarray | None = None,
    target_self_weights: np.ndarray | None = None,
    rel_weights: dict[str, float] | None = None,
) -> np.ndarray:
    """
    Generalized Stage 1 `pure_minmax_triple` (`P_raw -> P^{(1)}`), optionally conditioned
    on leak-free OOF term quality gates/weights (HP3):
      - Default (`gates=None, target_self_weights=None`): exact `(raw + max_up + min_down) / 3`
        with full unattenuated `max_up` on unobserved extra ancestors (`~observed_mask`).
      - When `target_self_weights` (`w_self` in `(0, 1)`, shape `(n_eval,)`) is given:
        `w_self * raw + 0.5*(1 - w_self) * max_up + 0.5*(1 - w_self) * min_down`.
    """
    w_up = rel_weights if rel_weights is not None else CANONICAL_WEIGHT_PROFILES["W_uniform"]
    w_dn = rel_weights if rel_weights is not None else CANONICAL_WEIGHT_PROFILES["W_uniform"]
    obs = np.asarray(observed_mask, dtype=bool) if observed_mask is not None else None

    y_max = weighted_max_up(
        y_raw,
        dag_intra,
        w_up,
        cascade=True,
        source_term_gates=source_term_gates_up,
    )
    y_min = weighted_min_down(
        y_raw,
        dag_intra,
        w_dn,
        observed_mask=obs,
        cascade=True,
        parent_term_gates=parent_term_gates_down,
    )

    if target_self_weights is None:
        out = ((y_raw + y_max + y_min) / 3.0).astype(np.float32, copy=False)
    else:
        ws = np.clip(np.asarray(target_self_weights, dtype=np.float32), 0.0, 1.0)[None, :]
        wn = 0.5 * (1.0 - ws)
        out = (ws * y_raw + wn * y_max + wn * y_min).astype(np.float32, copy=False)

    if obs is not None and not np.all(obs):
        out[:, ~obs] = y_max[:, ~obs]
    return out


def apply_stage2_multirel_regularization(
    y_s1: np.ndarray,
    dag_multi: MultiRelDAGIndex,
    up_weights: dict[str, float],
    *,
    down_weights: dict[str, float] | None = None,
    mode: str = "bidir",
    gamma: float = 1.0,
    cascade: bool = True,
    observed_mask: np.ndarray | None = None,
    source_term_gates_up: np.ndarray | None = None,
    parent_term_gates_down: np.ndarray | None = None,
    frozen_tasks: set[str] | None = None,
    dag_stage3_intra: MultiRelDAGIndex | None = None,
    stage3_method: str = "none",
) -> np.ndarray:
    """
    Section 6.1 / 6.3 Two-Stage Integrative Post-Processing (`P^{(1)} -> P^{(2)} -> P^{(3)}`):
      - `mode == 'up_only'`:
          `P^{(2)} = (1 - gamma) * P^{(1)} + gamma * P_max^(w)`
      - `mode == 'bidir'`:
          `P^{(2)} = (1 - gamma) * P^{(1)} + (gamma / 2) * P_max^(w) + (gamma / 2) * P_min^(w)`
      - `mode == 'triple_direct'` (Single-stage control directly on `y_raw`):
          `P^{(2)} = (y_s1 + P_max^(w) + P_min^(w)) / 3` (with `~observed_mask` assigned `P_max^(w)`)
      - Optional Stage 3 (`stage3_method` in `{'none', 'pure_minmax_triple', 'max_up'}`):
          Re-projects `P^{(2)}` onto the intra-ontology backbone DAG `dag_stage3_intra`.
    """
    y_in = np.asarray(y_s1, dtype=np.float32)
    dn_w = down_weights if down_weights is not None else make_asymmetric_down_weights(up_weights)

    y_max = weighted_max_up(
        y_in,
        dag_multi,
        up_weights,
        cascade=cascade,
        source_term_gates=source_term_gates_up,
        frozen_tasks=frozen_tasks,
    )

    if mode == "up_only":
        y_s2 = ((1.0 - gamma) * y_in + gamma * y_max).astype(np.float32, copy=False)
    elif mode == "bidir":
        # Note: on `y_s1`, extra ancestors from Stage 1 already hold propagated probabilities > 0,
        # so if `observed_mask` is None all columns participate; if provided, unmodeled zeros don't cap.
        y_min = weighted_min_down(
            y_in,
            dag_multi,
            dn_w,
            observed_mask=observed_mask,
            cascade=cascade,
            parent_term_gates=parent_term_gates_down,
            frozen_tasks=frozen_tasks,
        )
        half_g = 0.5 * float(gamma)
        y_s2 = ((1.0 - float(gamma)) * y_in + half_g * y_max + half_g * y_min).astype(
            np.float32, copy=False
        )
    elif mode == "triple_direct":
        obs = np.asarray(observed_mask, dtype=bool) if observed_mask is not None else None
        y_min = weighted_min_down(
            y_in,
            dag_multi,
            dn_w,
            observed_mask=obs,
            cascade=cascade,
            parent_term_gates=parent_term_gates_down,
            frozen_tasks=frozen_tasks,
        )
        y_s2 = ((y_in + y_max + y_min) / 3.0).astype(np.float32, copy=False)
        if obs is not None and not np.all(obs):
            y_s2[:, ~obs] = y_max[:, ~obs]
    else:
        raise ValueError(f"Unknown Stage 2 mode '{mode}'. Expected 'up_only', 'bidir', or 'triple_direct'.")

    if frozen_tasks:
        frz_mask = np.array([t in frozen_tasks for t in dag_multi.eval_tasks], dtype=bool)
        if np.any(frz_mask):
            y_s2 = y_s2.copy()
            y_s2[:, frz_mask] = y_in[:, frz_mask]

    if stage3_method == "none" or dag_stage3_intra is None:
        return y_s2

    if stage3_method == "max_up":
        y_s3 = weighted_max_up(
            y_s2,
            dag_stage3_intra,
            CANONICAL_WEIGHT_PROFILES["W_backbone_only"],
            cascade=True,
            frozen_tasks=frozen_tasks,
        )
    elif stage3_method == "pure_minmax_triple":
        # On Stage 3 input `y_s2`, extra ancestors already carry real scores, so pass `observed_mask=None`
        # unless a column is identically 0 across all samples
        nonzero_obs = np.any(y_s2 > 0.0, axis=0)
        y_s3 = apply_stage1_intra_regularization(
            y_s2,
            dag_stage3_intra,
            observed_mask=nonzero_obs,
            rel_weights=CANONICAL_WEIGHT_PROFILES["W_uniform"],
        )
        if frozen_tasks:
            frz_mask = np.array([t in frozen_tasks for t in dag_stage3_intra.eval_tasks], dtype=bool)
            y_s3[:, frz_mask] = y_in[:, frz_mask]
    else:
        raise ValueError(f"Unknown stage3_method '{stage3_method}'.")
    return y_s3


# ==============================================================================
# HP4: DeepLoc -> GO-CC Calibration & Virtual-Node Anchoring (Section 6.4)
# ==============================================================================


def fit_deeploc_to_cc_oof_calibrators(
    y_dl_oof: np.ndarray,
    dl_terms: list[str],
    y_cc_cwa_oof: np.ndarray,
    cc_terms: list[str],
    mapping_entries: list[dict[str, Any]],
    *,
    calibration: str = "isotonic",
) -> dict[tuple[str, str], Any]:
    """
    Fit leak-free 1D probability calibrators `f_{(dl_cls, go_id)}(P_DL) -> P(Y_CC_cwa = 1)`
    STRICTLY on Validation OOF predictions (`y_dl_oof` -> `y_cc_cwa_oof`).

    Resolves scale, base-rate, and semantic shift between DeepLoc compartments and
    Swiss-Prot GO-CC annotations without touching the Test set!
    """
    if calibration == "none":
        return {}
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression

    dl_idx_map = {t: i for i, t in enumerate(dl_terms)}
    cc_idx_map = {t: i for i, t in enumerate(cc_terms)}
    calibrators: dict[tuple[str, str], Any] = {}

    for entry in mapping_entries:
        d_cls = entry["deeploc_class"]
        g_id = entry["go_id"]
        if d_cls not in dl_idx_map or g_id not in cc_idx_map:
            continue
        x_oof = np.asarray(y_dl_oof[:, dl_idx_map[d_cls]], dtype=np.float64)
        y_oof = (np.asarray(y_cc_cwa_oof[:, cc_idx_map[g_id]], dtype=np.float32) >= 1.0).astype(np.int32)
        if np.sum(y_oof) < 5 or np.sum(1 - y_oof) < 5:
            continue
        if calibration == "isotonic":
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            iso.fit(x_oof, y_oof)
            calibrators[(d_cls, g_id)] = ("isotonic", iso)
        elif calibration == "platt":
            # Feed log-odds of P_DL for smooth temperature/intercept Platt calibration
            eps = 1e-6
            p_clip = np.clip(x_oof, eps, 1.0 - eps)
            logit_x = np.log(p_clip / (1.0 - p_clip))[:, None]
            lr = LogisticRegression(C=1.0, solver="lbfgs")
            lr.fit(logit_x, y_oof)
            calibrators[(d_cls, g_id)] = ("platt", lr)
        else:
            raise ValueError(f"Unknown DeepLoc calibration mode '{calibration}'.")
    return calibrators


def apply_deeploc_cc_anchoring(
    y_cc_s1: np.ndarray,
    cc_terms: list[str],
    y_dl: np.ndarray,
    dl_terms: list[str],
    mapping_entries: list[dict[str, Any]],
    dag_cc_intra: MultiRelDAGIndex | None,
    *,
    mode: str = "dl_blend_reprop",
    w_up: float = 0.25,
    w_down: float = 0.25,
    calibrators: dict[tuple[str, str], Any] | None = None,
    n_to_1_agg: str = "max",
    reprop_method: str = "pure_minmax_triple",
) -> np.ndarray:
    """
    Section 6.4 Virtual-Node DeepLoc -> GO-CC Integration:
      - `dl_boost_up`    : `P_CC^(2)(C) = max(P_CC^(1)(C), w_up * P_DL_agg(C))` + optional intra-CC reprop.
      - `dl_blend_reprop`: `P_CC^anchor(C) = (1 - w_up) * P_CC^(1)(C) + w_up * P_DL_agg(C)` on anchor nodes
                           + intra-CC reprop.
      - `dl_bidir_cap`   : applies both `dl_boost_up` (`w_up`) on anchors AND top-down fuzzy cap
                           `c_down = 1 - w_down * (1 - P_DL_agg(C))` onto anchor `C` and its intra-CC
                           descendants via `reprop_method`.
    """
    y_out = np.array(y_cc_s1, dtype=np.float32, copy=True)
    dl_idx_map = {t: i for i, t in enumerate(dl_terms)}
    cc_idx_map = {t: i for i, t in enumerate(cc_terms)}

    # Group incoming DeepLoc signals per target GO-CC term (handling N:1 via `max` or `noisy_or`)
    by_go: dict[int, list[tuple[np.ndarray, float]]] = defaultdict(list)
    for entry in mapping_entries:
        d_cls = entry["deeploc_class"]
        g_id = entry["go_id"]
        ew = float(entry.get("weight", 1.0))
        if d_cls not in dl_idx_map or g_id not in cc_idx_map or ew <= 0.0:
            continue
        raw_p = np.asarray(y_dl[:, dl_idx_map[d_cls]], dtype=np.float64)
        if calibrators and (d_cls, g_id) in calibrators:
            kind, model = calibrators[(d_cls, g_id)]
            if kind == "isotonic":
                cal_p = model.predict(raw_p)
            else:
                p_clip = np.clip(raw_p, 1e-6, 1.0 - 1e-6)
                logit_x = np.log(p_clip / (1.0 - p_clip))[:, None]
                cal_p = model.predict_proba(logit_x)[:, 1]
            p_sig = cal_p.astype(np.float32)
        else:
            p_sig = raw_p.astype(np.float32)
        by_go[cc_idx_map[g_id]].append((p_sig, ew))

    if not by_go:
        return y_out

    for c_idx, sig_list in by_go.items():
        if len(sig_list) == 1:
            p_dl_c, ew_c = sig_list[0]
        elif n_to_1_agg == "noisy_or":
            prod_comp = np.ones(y_out.shape[0], dtype=np.float32)
            ew_c = max(s[1] for s in sig_list)
            for ps, ew_i in sig_list:
                prod_comp *= 1.0 - np.clip(ps * (ew_i / max(ew_c, 1e-6)), 0.0, 1.0)
            p_dl_c = 1.0 - prod_comp
        else:
            ew_c = max(s[1] for s in sig_list)
            scaled = [ps * (ew_i / max(ew_c, 1e-6)) for ps, ew_i in sig_list]
            p_dl_c = np.max(np.stack(scaled, axis=1), axis=1)

        eff_up = float(w_up) * float(ew_c)
        eff_dn = float(w_down) * float(ew_c)

        if mode == "dl_boost_up":
            np.maximum(y_out[:, c_idx], eff_up * p_dl_c, out=y_out[:, c_idx])
        elif mode == "dl_blend_reprop":
            lam = np.clip(eff_up, 0.0, 1.0)
            y_out[:, c_idx] = (1.0 - lam) * y_out[:, c_idx] + lam * p_dl_c
        elif mode == "dl_bidir_cap":
            if eff_up > 0.0:
                np.maximum(y_out[:, c_idx], eff_up * p_dl_c, out=y_out[:, c_idx])
            if eff_dn > 0.0:
                cap_c = (1.0 - eff_dn) + eff_dn * p_dl_c
                np.minimum(y_out[:, c_idx], cap_c, out=y_out[:, c_idx])
        else:
            raise ValueError(f"Unknown DeepLoc anchoring mode '{mode}'.")

    if dag_cc_intra is None or reprop_method == "none":
        return y_out
    if reprop_method == "max_up":
        return weighted_max_up(
            y_out,
            dag_cc_intra,
            CANONICAL_WEIGHT_PROFILES["W_uniform"],
            cascade=True,
        )
    if reprop_method == "min_down_then_triple":
        y_capped = weighted_min_down(
            y_out,
            dag_cc_intra,
            CANONICAL_WEIGHT_PROFILES["W_uniform"],
            cascade=True,
        )
        nonzero_obs = np.any(y_capped > 0.0, axis=0)
        return apply_stage1_intra_regularization(
            y_capped,
            dag_cc_intra,
            observed_mask=nonzero_obs,
        )
    if reprop_method == "pure_minmax_triple":
        nonzero_obs = np.any(y_out > 0.0, axis=0)
        return apply_stage1_intra_regularization(
            y_out,
            dag_cc_intra,
            observed_mask=nonzero_obs,
        )
    raise ValueError(f"Unknown reprop_method '{reprop_method}'.")


# ==============================================================================
# Memory-Safe Exact Metric Evaluator (Bit-for-Bit Parity with custom_statistics)
# ==============================================================================


def _faster_fmax_weighted_chunked(
    pred_scores: np.ndarray,
    truth_set: np.ndarray,
    weights: np.ndarray,
    *,
    n_ths: int = 120,
    col_chunk: int = 512,
) -> float:
    """
    Exact O(N * C) histogram + suffix-cumsum equivalent of `custom_statistics.faster_fmax_weighted`.

    Because `thresholds = np.linspace(0, 1, n_ths)` is strictly increasing, `p > thresholds[k]`
    holds iff `k < searchsorted(thresholds, p, side='left')`. Accumulating weights per
    `(threshold_bin, sample)` via `np.bincount` in 1 single pass over columns and taking a
    reverse `cumsum` eliminates all 120 threshold passes (~200x speedup, <150 MB RAM) while
    preserving exact parity!
    """
    thresholds = np.linspace(0, 1, n_ths)
    has_positives = np.any(truth_set, axis=1)
    pred_s = pred_scores[has_positives]
    truth_s = truth_set[has_positives]
    n_samples, n_labels = pred_s.shape
    if n_samples == 0:
        return 0.0

    w = np.array(weights, dtype=np.float64).flatten()
    truth_sum_weighted = np.sum(truth_s * w, axis=1)
    pos_truth_mask = truth_sum_weighted > 0

    total_bins = (n_ths + 1) * n_samples
    diff_pred_flat = np.zeros(total_bins, dtype=np.float64)
    diff_tp_flat = np.zeros(total_bins, dtype=np.float64)
    row_arange = np.arange(n_samples, dtype=np.int64)[:, None]

    for c0 in range(0, n_labels, col_chunk):
        c1 = min(n_labels, c0 + col_chunk)
        ps_c = pred_s[:, c0:c1]
        ts_c = truth_s[:, c0:c1]
        w_c = w[c0:c1]

        k_idx = np.searchsorted(thresholds, ps_c, side="left")
        flat_idx = (k_idx * n_samples + row_arange).ravel()
        w_bcast = np.broadcast_to(w_c[None, :], ps_c.shape).ravel()
        diff_pred_flat += np.bincount(flat_idx, weights=w_bcast, minlength=total_bins)

        nz_r, nz_c = np.nonzero(ts_c)
        if len(nz_r) > 0:
            tp_flat = k_idx[nz_r, nz_c] * n_samples + nz_r
            tp_vals = ts_c[nz_r, nz_c].astype(np.float64) * w_c[nz_c]
            diff_tp_flat += np.bincount(tp_flat, weights=tp_vals, minlength=total_bins)

    diff_pred = diff_pred_flat.reshape(n_ths + 1, n_samples)
    diff_tp = diff_tp_flat.reshape(n_ths + 1, n_samples)

    pred_sum_w = np.cumsum(diff_pred[1:][::-1], axis=0)[::-1]
    tp_w = np.cumsum(diff_tp[1:][::-1], axis=0)[::-1]

    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(pred_sum_w > 0, tp_w / pred_sum_w, 0.0)
        rec = np.where(pos_truth_mask[None, :], tp_w / truth_sum_weighted[None, :], 0.0)

    prec_mean = np.mean(prec, axis=1)
    rec_mean = np.mean(rec, axis=1)

    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.where(
            prec_mean + rec_mean > 0,
            (2.0 * prec_mean * rec_mean) / (prec_mean + rec_mean),
            0.0,
        )

    best_idx = int(np.argmax(f))
    f1 = float(f[best_idx])
    tolerance = 0.005
    for idx, local_f1 in enumerate(f):
        if local_f1 >= f1 - tolerance and local_f1 <= f1 + tolerance:
            if prec_mean[idx] > prec_mean[best_idx]:
                best_idx = idx
                f1 = float(local_f1)
    return f1


def _mcc_bycol_weighted_masked_chunked(
    pred_scores: np.ndarray,
    truth_set: np.ndarray,
    weights: np.ndarray,
    *,
    n_ths: int = 120,
    col_chunk: int = 512,
) -> float:
    """
    Exact O(nnz_valid) histogram + suffix-cumsum equivalent of `custom_statistics.mcc_bycol_weighted_masked`.
    Produces bit-for-bit identical integer `tp, fp, fn, tn` counts across all 120 thresholds
    in a single pass while skipping all `NaN` cells directly.
    """
    thresholds = np.linspace(0, 1, n_ths)
    n_cols = truth_set.shape[1]
    max_mcc_per_col = np.zeros(n_cols, dtype=np.float64)

    for c0 in range(0, n_cols, col_chunk):
        c1 = min(n_cols, c0 + col_chunk)
        chunk = c1 - c0
        ts_sub = truth_set[:, c0:c1]
        ps_sub = pred_scores[:, c0:c1]

        valid_mask = ~np.isnan(ts_sub)
        pos_mask = valid_mask & (ts_sub >= 0.5)
        neg_mask = valid_mask & (~pos_mask)

        n_pos = pos_mask.sum(axis=0).astype(np.float64)
        n_neg = neg_mask.sum(axis=0).astype(np.float64)
        tot_bins = (n_ths + 1) * chunk

        pos_r, pos_c = np.nonzero(pos_mask)
        if len(pos_r) > 0:
            k_pos = np.searchsorted(thresholds, ps_sub[pos_r, pos_c], side="left")
            cnt_pos = np.bincount(k_pos * chunk + pos_c, minlength=tot_bins).reshape(n_ths + 1, chunk)
            tp = np.cumsum(cnt_pos[1:][::-1], axis=0)[::-1].astype(np.float64)
        else:
            tp = np.zeros((n_ths, chunk), dtype=np.float64)

        neg_r, neg_c = np.nonzero(neg_mask)
        if len(neg_r) > 0:
            k_neg = np.searchsorted(thresholds, ps_sub[neg_r, neg_c], side="left")
            cnt_neg = np.bincount(k_neg * chunk + neg_c, minlength=tot_bins).reshape(n_ths + 1, chunk)
            fp = np.cumsum(cnt_neg[1:][::-1], axis=0)[::-1].astype(np.float64)
        else:
            fp = np.zeros((n_ths, chunk), dtype=np.float64)

        fn = n_pos[None, :] - tp
        tn = n_neg[None, :] - fp

        num = (tp * tn) - (fp * fn)
        denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        with np.errstate(divide="ignore", invalid="ignore"):
            mcc_mat = np.where(denom > 0, num / denom, 0.0)
        max_mcc_per_col[c0:c1] = np.max(mcc_mat, axis=0)

    w = np.array(weights, dtype=np.float64).flatten()
    if np.sum(w) > 0:
        return float(np.average(max_mcc_per_col, weights=w))
    return 0.0


def _inverse_weighted_micro_fmax_fast(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    n_thresholds: int = 100,
    col_chunk: int = 512,
) -> float:
    """Exact O(nnz_valid) histogram + suffix-cumsum equivalent of `calculate_weighted_micro_fmax`[1]."""
    thresholds = np.linspace(0.01, 0.99, n_thresholds)
    n_cols = y_true.shape[1]
    mask_full = ~np.isnan(y_true)
    valid_counts = mask_full.sum(axis=0)
    inv_weights = np.where(valid_counts > 0, 1.0 / valid_counts, 0.0)
    s_inv = inv_weights.sum()
    if s_inv > 0:
        inv_weights = inv_weights / s_inv

    tp_mat = np.zeros((n_thresholds, n_cols), dtype=np.float64)
    fp_mat = np.zeros((n_thresholds, n_cols), dtype=np.float64)
    fn_mat = np.zeros((n_thresholds, n_cols), dtype=np.float64)

    for c0 in range(0, n_cols, col_chunk):
        c1 = min(n_cols, c0 + col_chunk)
        chunk = c1 - c0
        yt_sub = y_true[:, c0:c1]
        yp_sub = y_pred[:, c0:c1]
        m_sub = mask_full[:, c0:c1]
        pos_valid = (yt_sub == 1.0) & m_sub
        neg_valid = (yt_sub != 1.0) & m_sub

        n_pos = pos_valid.sum(axis=0).astype(np.float64)
        tot_bins = (n_thresholds + 1) * chunk

        pr, pc = np.nonzero(pos_valid)
        if len(pr) > 0:
            kp = np.searchsorted(thresholds, yp_sub[pr, pc], side="left")
            cp = np.bincount(kp * chunk + pc, minlength=tot_bins).reshape(n_thresholds + 1, chunk)
            tp = np.cumsum(cp[1:][::-1], axis=0)[::-1].astype(np.float64)
        else:
            tp = np.zeros((n_thresholds, chunk), dtype=np.float64)

        nr, nc = np.nonzero(neg_valid)
        if len(nr) > 0:
            kn = np.searchsorted(thresholds, yp_sub[nr, nc], side="left")
            cn = np.bincount(kn * chunk + nc, minlength=tot_bins).reshape(n_thresholds + 1, chunk)
            fp = np.cumsum(cn[1:][::-1], axis=0)[::-1].astype(np.float64)
        else:
            fp = np.zeros((n_thresholds, chunk), dtype=np.float64)

        tp_mat[:, c0:c1] = tp
        fp_mat[:, c0:c1] = fp
        fn_mat[:, c0:c1] = n_pos[None, :] - tp

    tp_w = (tp_mat * inv_weights[None, :]).sum(axis=1)
    fp_w = (fp_mat * inv_weights[None, :]).sum(axis=1)
    fn_w = (fn_mat * inv_weights[None, :]).sum(axis=1)

    with np.errstate(divide="ignore", invalid="ignore"):
        prec_w = np.where(tp_w + fp_w > 0, tp_w / (tp_w + fp_w), 0.0)
        rec_w = np.where(tp_w + fn_w > 0, tp_w / (tp_w + fn_w), 0.0)
        f1_w = np.where(prec_w + rec_w > 0, 2.0 * prec_w * rec_w / (prec_w + rec_w), 0.0)
    return float(f1_w.max())


def _fast_uninterpolated_ap_1d(y_true_bool: np.ndarray, y_score: np.ndarray, n_pos: int) -> float:
    """
    Exact pure-NumPy implementation of `sklearn.metrics.average_precision_score` for binary
    `y_true_bool` with `n_pos > 0`, handling tied `y_score` values identically to `_binary_clf_curve`
    without `sklearn` `type_of_target` / `check_array` validation overhead (~200x faster across 4,000+ cols).
    """
    n = y_score.shape[0]
    if n_pos <= 0:
        return 0.0
    if n_pos >= n:
        return 1.0
    order = np.argsort(y_score, kind="mergesort")[::-1]
    ys = y_score[order]
    yt = y_true_bool[order]
    distinct = np.flatnonzero(np.diff(ys))
    if distinct.shape[0] == n - 1:
        tps = np.cumsum(yt, dtype=np.float64)
        prec = tps / np.arange(1, n + 1, dtype=np.float64)
        return float(np.sum(prec[yt]) / float(n_pos))
    th_idx = np.empty(distinct.shape[0] + 1, dtype=np.int64)
    th_idx[:-1] = distinct
    th_idx[-1] = n - 1
    tps = np.cumsum(yt, dtype=np.float64)[th_idx]
    prec = tps / (1.0 + th_idx.astype(np.float64))
    dtps = np.empty_like(tps)
    dtps[0] = tps[0]
    dtps[1:] = np.diff(tps)
    return float(np.sum(dtps * prec) / float(n_pos))


def _fast_macro_cwa_auprc(y_cwa: np.ndarray, y_pred: np.ndarray) -> float:
    n_cols = y_cwa.shape[1]
    if n_cols == 0:
        return float("nan")
    pos_mat = y_cwa >= 0.5
    pos_counts = pos_mat.sum(axis=0)
    ap_sum = 0.0
    for j in range(n_cols):
        ap_sum += _fast_uninterpolated_ap_1d(pos_mat[:, j], y_pred[:, j], int(pos_counts[j]))
    return ap_sum / float(n_cols)


def _fast_nan_macro_owa_auprc(y_owa: np.ndarray, y_pred: np.ndarray, weights: np.ndarray) -> float:
    n_cols = y_owa.shape[1]
    w = np.asarray(weights, dtype=np.float64).flatten()
    ap_w_sum = 0.0
    w_sum = 0.0
    has_any = False
    for j in range(n_cols):
        col_t = y_owa[:, j]
        vm = ~np.isnan(col_t)
        n_val = int(vm.sum())
        if n_val < 2:
            continue
        yt_v = col_t[vm] >= 0.5
        n_pos = int(yt_v.sum())
        if 0 < n_pos < n_val:
            ap = _fast_uninterpolated_ap_1d(yt_v, y_pred[vm, j], n_pos)
            wj = float(w[j])
            ap_w_sum += ap * wj
            w_sum += wj
            has_any = True
    if not has_any or w_sum <= 0.0:
        return float("nan")
    return float(ap_w_sum / w_sum)


def apply_stage2_integrative_champion(
    raw_matrices_by_task: dict[str, tuple[list[str], np.ndarray]],
    *,
    gobasic_path: Path | str,
    go_obo_path: Path | str,
    deeploc_terms: list[str] | None = None,
    y_deeploc: np.ndarray | None = None,
    class_quality_map: dict[str, float] | None = None,
    propagate_missing_ancestors: bool = True,
    gamma: float = 0.50,
    dl_w_up: float = 1.00,
    dl_w_down: float = 0.25,
    self_trust_a: float = 0.20,
    self_trust_b: float = 0.25,
    self_trust_min: float = 0.10,
    self_trust_max: float = 0.75,
) -> tuple[dict[str, tuple[list[str], list[str], np.ndarray]], dict[str, Any]]:
    """
    Production implementation of the Stage 2 winning pipeline
    (`syn_full_dl_u100_d025_hp23_selftrust_wide_g050`):
      1. Stage 1 intra-ontology `pure_minmax_triple` on `go-basic.obo` with mild
         per-class self-trust `w_self = clip(0.20 + 0.25 * q, 0.10, 0.75)`.
         (Classes without a quality score default to exact `w_self = 1/3`.)
      2. HP4 decoupled `DeepLoc -> GO-CC` anchoring (`DL_Cytosol11`, `dl_bidir_cap`,
         `w_up=1.00`, `w_down=0.25`, `reprop_method="pure_minmax_triple"`) when both
         `DEEPLOC` and `CC` predictions are available.
      3. Stage 2 multi-relational asymmetric cascade on `go.obo` (`W_wide`, `gamma=0.50`,
         `min_down` restricted to `{is_a, part_of, occurs_in}`, excluding `has_part`
         and `*_during`), preserving unmodeled intermediate bridge GO terms.

    Returns `(results_by_task, info_dict)` where each entry of `results_by_task` is
    `(all_terms, extra_ancestors, y_final_float32)`.
    """
    from proteo_prism.hierarchical_regularization import get_missing_ancestor_terms

    go_tasks = [t for t in ("MF", "BP", "CC") if t in raw_matrices_by_task]
    if not go_tasks:
        return {}, {"applied_deeploc_cc": False, "applied_stage2_multirel": False}

    gobasic_p = Path(gobasic_path)
    go_obo_p = Path(go_obo_path)

    all_terms_concat: list[str] = []
    y_raw_blocks: list[np.ndarray] = []
    obs_blocks: list[np.ndarray] = []
    self_w_blocks: list[np.ndarray] = []
    task_slices: dict[str, tuple[int, int]] = {}
    modeled_and_extra: dict[str, tuple[list[str], list[str]]] = {}

    cursor = 0
    n_samples = int(next(iter(raw_matrices_by_task.values()))[1].shape[0])
    for t_u in go_tasks:
        modeled_terms, y_raw_t = raw_matrices_by_task[t_u]
        extra_anc = (
            get_missing_ancestor_terms(gobasic_p, t_u, modeled_terms)
            if propagate_missing_ancestors
            else []
        )
        t_terms = [*modeled_terms, *extra_anc]
        if extra_anc:
            y_t = np.hstack([y_raw_t, np.zeros((n_samples, len(extra_anc)), dtype=np.float32)])
            obs_t = np.zeros(len(t_terms), dtype=bool)
            obs_t[: len(modeled_terms)] = True
        else:
            y_t = np.asarray(y_raw_t, dtype=np.float32)
            obs_t = np.ones(len(t_terms), dtype=bool)

        ws_t = np.full(len(t_terms), 1.0 / 3.0, dtype=np.float32)
        if class_quality_map:
            for j, term in enumerate(modeled_terms):
                q_val = class_quality_map.get(term)
                if q_val is not None and math.isfinite(q_val):
                    ws_t[j] = float(
                        np.clip(
                            self_trust_a + self_trust_b * float(q_val),
                            self_trust_min,
                            self_trust_max,
                        )
                    )

        task_slices[t_u] = (cursor, cursor + len(t_terms))
        modeled_and_extra[t_u] = (modeled_terms, extra_anc)
        cursor += len(t_terms)
        all_terms_concat.extend(t_terms)
        y_raw_blocks.append(y_t)
        obs_blocks.append(obs_t)
        self_w_blocks.append(ws_t)

    y_raw_all = np.ascontiguousarray(np.concatenate(y_raw_blocks, axis=1), dtype=np.float32)
    obs_all = np.concatenate(obs_blocks, axis=0)
    self_w_all = np.concatenate(self_w_blocks, axis=0)

    # 1. Stage 1 intra-ontology `pure_minmax_triple` with mild self-trust
    dag_s1 = build_multirel_dag_index(
        gobasic_p,
        all_terms_concat,
        ALL_VALID_RELATIONS,
        allow_cross_ontology=False,
    )
    y_cur = apply_stage1_intra_regularization(
        y_raw_all,
        dag_s1,
        obs_all,
        target_self_weights=self_w_all,
    )

    # 2. HP4 decoupled DeepLoc -> GO-CC anchoring (when both CC and DEEPLOC are present)
    applied_dl_cc = False
    if "CC" in task_slices and deeploc_terms and y_deeploc is not None:
        c0, c1 = task_slices["CC"]
        cc_terms = all_terms_concat[c0:c1]
        dag_cc = build_multirel_dag_index(
            gobasic_p,
            cc_terms,
            ALL_VALID_RELATIONS,
            allow_cross_ontology=False,
        )
        y_cur = y_cur.copy()
        y_cur[:, c0:c1] = apply_deeploc_cc_anchoring(
            y_cur[:, c0:c1],
            cc_terms,
            y_deeploc,
            deeploc_terms,
            DEEPLOC_MAPPING_VARIANTS["DL_Cytosol11"],
            dag_cc,
            mode="dl_bidir_cap",
            w_up=dl_w_up,
            w_down=dl_w_down,
            reprop_method="pure_minmax_triple",
        )
        applied_dl_cc = True

    # 3. Stage 2 multi-relational asymmetric cascade on `go.obo` (`W_wide`, `gamma=0.50`)
    applied_s2 = False
    if go_obo_p.is_file():
        dag_m = build_multirel_dag_index(
            go_obo_p,
            all_terms_concat,
            ALL_VALID_RELATIONS,
            allow_cross_ontology=True,
        )
        s2_obs = np.any(y_cur > 0.0, axis=0)
        y_cur = apply_stage2_multirel_regularization(
            y_cur,
            dag_m,
            CANONICAL_WEIGHT_PROFILES["W_wide"],
            mode="bidir",
            gamma=gamma,
            cascade=True,
            observed_mask=s2_obs,
        )
        applied_s2 = True

    results: dict[str, tuple[list[str], list[str], np.ndarray]] = {}
    for t_u in go_tasks:
        c0, c1 = task_slices[t_u]
        modeled_terms, extra_anc = modeled_and_extra[t_u]
        results[t_u] = (
            [*modeled_terms, *extra_anc],
            extra_anc,
            np.clip(y_cur[:, c0:c1], np.float32(0.0), np.float32(1.0)),
        )

    return results, {
        "applied_deeploc_cc": applied_dl_cc,
        "applied_stage2_multirel": applied_s2,
        "go_obo_used": str(go_obo_p) if applied_s2 else None,
        "self_trust_terms_used": int(
            sum(1 for t in go_tasks for m in modeled_and_extra[t][0] if class_quality_map and m in class_quality_map)
        ),
    }


def evaluate_predictions_filtered_fast(
    y_pred: np.ndarray,
    labels: list[str],
    y_eval_cafa: np.ndarray,
    y_eval_owa: np.ndarray,
    weights: np.ndarray,
    *,
    min_positives: int = 5,
) -> dict[str, Any]:
    """
    Memory-safe (`< 0.5 GB` peak RAM even on `12,485 x 6,900` matrices), exact
    bit-for-bit equivalent of `evaluate_predictions_filtered(..., normalize_go=False)`.
    """
    pos_counts = np.sum(y_eval_cafa >= 1.0, axis=0)
    valid_col_mask = pos_counts >= min_positives
    n_total = len(labels)
    n_valid = int(np.sum(valid_col_mask))
    excluded_labels = [lbl for lbl, keep in zip(labels, valid_col_mask.tolist()) if not keep]

    if n_valid == 0:
        max_pos = int(np.max(pos_counts)) if n_total else 0
        return {
            "OWA MCC": None,
            "OWA AUPRC": None,
            "OWA Fmax": None,
            "CWA MCC": None,
            "CWA AUPRC": None,
            "CWA Fmax": None,
            "OWA Score": None,
            "CWA Score": None,
            "Overall Score": None,
            "n_total_columns": n_total,
            "n_evaluated_columns": 0,
            "n_excluded_columns": n_total,
            "excluded_columns": excluded_labels,
            "warning": f"Zero target columns met min_positives={min_positives} (max column positives={max_pos}).",
        }

    yp = y_pred[:, valid_col_mask]
    yc = y_eval_cafa[:, valid_col_mask]
    yo = y_eval_owa[:, valid_col_mask]
    w = weights[valid_col_mask]

    from proteo_prism.custom_statistics import get_sorting_score

    cwa_auprc = _fast_macro_cwa_auprc(yc, yp)
    owa_auprc = _fast_nan_macro_owa_auprc(yo, yp, w)
    cwa_fmax = _faster_fmax_weighted_chunked(yp, yc, w)
    owa_mcc = _mcc_bycol_weighted_masked_chunked(yp, yo, w)
    cwa_mcc = _mcc_bycol_weighted_masked_chunked(yp, yc, w)
    owa_fmax = _inverse_weighted_micro_fmax_fast(yo, yp)

    raw_stats = {
        "OWA Fmax (Inverse-Weighted)": owa_fmax,
        "OWA Weighted MCC": owa_mcc,
        "OWA Weighted AUPRC": owa_auprc,
        "CAFA Weighted Fmax": cwa_fmax,
        "CAFA Weighted MCC": cwa_mcc,
        "CAFA AUPRC": cwa_auprc,
    }
    overall_score = float(get_sorting_score(raw_stats))

    finite_vals = [v for v in [owa_mcc, owa_auprc, owa_fmax, cwa_mcc, cwa_auprc, cwa_fmax] if not math.isnan(v)]
    if math.isnan(overall_score) and finite_vals:
        overall_score = float(np.mean(finite_vals))

    owa_vals = [v for v in [owa_mcc, owa_auprc, owa_fmax] if not math.isnan(v)]
    cwa_vals = [v for v in [cwa_mcc, cwa_auprc, cwa_fmax] if not math.isnan(v)]

    return {
        "OWA MCC": round(owa_mcc, 6) if not math.isnan(owa_mcc) else None,
        "OWA AUPRC": round(owa_auprc, 6) if not math.isnan(owa_auprc) else None,
        "OWA Fmax": round(owa_fmax, 6) if not math.isnan(owa_fmax) else None,
        "CWA MCC": round(cwa_mcc, 6) if not math.isnan(cwa_mcc) else None,
        "CWA AUPRC": round(cwa_auprc, 6) if not math.isnan(cwa_auprc) else None,
        "CWA Fmax": round(cwa_fmax, 6) if not math.isnan(cwa_fmax) else None,
        "OWA Score": round(float(np.mean(owa_vals)), 6) if owa_vals else None,
        "CWA Score": round(float(np.mean(cwa_vals)), 6) if cwa_vals else None,
        "Overall Score": round(overall_score, 6),
        "n_total_columns": n_total,
        "n_evaluated_columns": n_valid,
        "n_excluded_columns": n_total - n_valid,
        "excluded_columns": excluded_labels,
    }
