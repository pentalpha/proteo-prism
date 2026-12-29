"""
Ontology clustering, similarity, and latent-space visualization utilities
(`bioinfo_utils/{using_torch,clustering,sim}.py` and `plotting_lib/scatter.py`)
incorporated from PDDB to keep `AutoEncoderWrapper.fit()` self-contained within
Proteo-PRISM. Heavy plotting packages (`matplotlib`, `PIL`) are imported lazily.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import glob
import os

import numpy as np
import torch
from tqdm import tqdm

TERM_FREQUENCY_RANGES = [(30, 90), (91, 400), (401, 3000)]

taxid_pca_labels = {
    "40674": {"name": "Mammals", "color": "darkred"},
    "7742": {"name": "Other Vertebrates", "color": "hotpink"},
    "6656": {"name": "Arthropods & Insects", "color": "#FF9A00"},
    "6231": {"name": "Nematodes", "color": "#E9C46A"},
    "4751": {"name": "Fungi", "color": "magenta"},
    "33090": {"name": "Plants & Algae", "color": "forestgreen"},
    "5794": {"name": "Apicomplexans", "color": "#A8DADC"},
    "3379134": {"name": "Bacteria - Pseudomonadati", "color": "cornflowerblue"},
    "1783272": {"name": "Bacteria - Bacillati", "color": "dodgerblue"},
    "201174": {"name": "Bacteria - Actinomycetota", "color": "midnightblue"},
    "2": {"name": "Bacteria - Others", "color": "#E0E1DD"},
    "2732396": {"name": "Viruses - RNA", "color": "#457B9D"},
    "10239": {"name": "Viruses - DNA & Others", "color": "#1D3557"},
    "other": {"name": "Other Organisms", "color": "silver"},
}


def embedding_neighborhood_score(
    eval_targets: torch.Tensor,
    eval_embeddings: torch.Tensor,
    k: int = 5,
    min_overlap_ratio: float = 0.6,
) -> float:
    normed_emb = eval_embeddings / (eval_embeddings.norm(dim=1, keepdim=True) + 1e-8)
    sim = torch.mm(normed_emb, normed_emb.t())
    sim.fill_diagonal_(-float("inf"))
    _, knn_indices = torch.topk(sim, k, dim=1)
    knn_targets = eval_targets[knn_indices]
    query_targets = eval_targets.unsqueeze(1)
    intersection_sizes = (query_targets * knn_targets).sum(dim=2)
    query_sizes = torch.clamp(query_targets.sum(dim=2), min=1.0)
    overlap_ratios = intersection_sizes / query_sizes
    matches = (overlap_ratios >= min_overlap_ratio).float()
    return matches.mean(dim=1).mean().item()


def prepare_pca_clusters_predef(eval_data, top_terms, include_unclustered: bool = False):
    target_indices = []
    cluster_labels = []
    cluster_multilabels = []

    for i, protein in enumerate(eval_data):
        prot_label = "Other"
        prot_mlabel = "Other"
        clusters_in_labels = [label for label in top_terms if label in protein]
        if clusters_in_labels:
            prot_label = clusters_in_labels[0]
            prot_mlabel = ";".join(clusters_in_labels) if len(clusters_in_labels) > 1 else prot_label

        if prot_label != "Other" or include_unclustered:
            target_indices.append(i)
            cluster_labels.append(prot_label)
            cluster_multilabels.append(prot_mlabel)

    return target_indices, cluster_labels, cluster_multilabels, list(top_terms)


def create_mutually_exclusive_clustering(label_options, term_freqs, clean_data):
    mutually_exclusive_labels = []
    label_options.sort(key=lambda x: term_freqs[x])
    while label_options:
        label = label_options[0]
        indexes_with_label = [i for i, x in enumerate(clean_data) if label in x]
        intersecting_labels_set = set()
        for i in indexes_with_label:
            for term in clean_data[i]:
                if term in label_options and term != label:
                    intersecting_labels_set.add(term)
        mutually_exclusive_labels.append(label)
        for term in [label, *intersecting_labels_set]:
            label_options.remove(term)
    return mutually_exclusive_labels


def find_intepro_clusterings(term_freqs, clean_data):
    cluster_lists = {}
    for min_freq, max_freq in TERM_FREQUENCY_RANGES:
        range_name = f"freq_{min_freq}_to_{max_freq}"
        label_options = [x for x, y in term_freqs.items() if min_freq <= y <= max_freq]
        cluster_lists[range_name] = create_mutually_exclusive_clustering(
            label_options.copy(), term_freqs, clean_data
        )
    return cluster_lists


class DictBasedTree:
    def __init__(self, obo_path: str):
        self.term_ancestors = defaultdict(set)
        self.term_descendants = defaultdict(set)
        self.parent_to_child = defaultdict(set)
        self.child_to_parents = defaultdict(set)
        self.id_to_names = defaultdict(list)
        self.all_ids: set[str] = set()
        self._load_obo(obo_path)

    def _load_obo(self, path: str) -> None:
        child_to_parents = defaultdict(set)
        parent_to_child = defaultdict(set)
        all_ids: set[str] = set()
        with open(path, "r", encoding="utf-8") as f:
            curr_id = None
            for line in f:
                if line.startswith("id: "):
                    curr_id = line.strip().split("id: ")[1]
                    all_ids.add(curr_id)
                elif line.startswith("name: "):
                    names = [n.strip() for n in line.strip().split("name: ")[1].split(",")]
                    self.id_to_names[curr_id] = names
                elif line.startswith("is_a: ") or line.startswith("parent: "):
                    parent = line.strip().split(": ")[1].split(" ! ")[0]
                    child_to_parents[curr_id].add(parent)
                    parent_to_child[parent].add(curr_id)

        def get_ancestors(tid, visited):
            if tid in self.term_ancestors:
                return self.term_ancestors[tid]
            anc = {tid}
            for p in child_to_parents.get(tid, []):
                if p not in visited:
                    anc.update(get_ancestors(p, visited | {p}))
            return anc

        def get_descendants(tid, visited):
            if tid in self.term_descendants:
                return self.term_descendants[tid]
            desc = {tid}
            for c in parent_to_child.get(tid, []):
                if c not in visited:
                    desc.update(get_descendants(c, visited | {c}))
            return desc

        for tid in all_ids:
            self.term_ancestors[tid] = get_ancestors(tid, set())
            self.term_descendants[tid] = get_descendants(tid, set())
        self.child_to_parents = child_to_parents
        self.parent_to_child = parent_to_child
        self.all_ids = all_ids

    def get_clusters_abrangentes(self, freq_dict: dict, vocab_list: list, n: int):
        vocab = sorted(vocab_list, key=lambda x: freq_dict.get(x, 0), reverse=True)
        vocab_set = set(vocab)
        to_ignore: set[str] = set()
        clusters = []
        for label in vocab:
            if label in to_ignore:
                continue
            clusters.append(label)
            for d in self.term_descendants.get(label, set()):
                if d in vocab_set:
                    to_ignore.add(d)
            if len(clusters) == n:
                break
        names = [self.id_to_names.get(t, [t])[0] for t in clusters]
        return clusters, names


def find_intersecting_terms(eval_data, vocab):
    intersections: dict[str, set[str]] = {}
    for terms in tqdm(eval_data):
        in_vocab = [t for t in terms if t in vocab]
        if len(in_vocab) > 1:
            for t in in_vocab:
                intersections.setdefault(t, set()).update(x for x in in_vocab if x != t)
    return intersections


def prepare_pca_clusters_taxo(eval_data, top_n: int = 16):
    target_indices = []
    cluster_labels = []
    for i, protein in enumerate(eval_data):
        label = "other"
        for taxid in taxid_pca_labels:
            if taxid in protein:
                label = taxid
                break
        cluster_labels.append(label)
        target_indices.append(i)
    return target_indices, cluster_labels, list(set(cluster_labels))


def plot_epoch_pca(eval_embeddings, target_indices, cluster_labels, top_terms, epoch, directory):
    import matplotlib.lines as mlines
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE

    X = eval_embeddings[target_indices]
    X_pca = TSNE(
        n_components=2, perplexity=30, learning_rate="auto", init="pca", random_state=42
    ).fit_transform(X)
    fig, ax = plt.subplots(figsize=(4.8, 4.5) if len(top_terms) <= 20 else (8, 7), dpi=180)
    is_taxid = all(t in taxid_pca_labels for t in cluster_labels)
    if is_taxid:
        colors = {term: taxid_pca_labels[term]["color"] for term in top_terms}
    else:
        cmap = plt.get_cmap("tab20" if len(top_terms) <= 20 else "hsv")
        colors = {
            term: cmap(int(i * cmap.N / max(1, len(top_terms))))
            for i, term in enumerate(top_terms)
        }
    for term in top_terms:
        mask = [lbl == term for lbl in cluster_labels]
        if any(mask):
            ax.scatter(X_pca[mask, 0], X_pca[mask, 1], color=colors[term], alpha=0.95, s=12, edgecolors="none")

    handles = []
    if is_taxid:
        for taxid, info in taxid_pca_labels.items():
            if taxid in top_terms or (taxid == "other" and "other" in cluster_labels):
                handles.append(
                    mlines.Line2D([], [], color=info["color"], marker="o", linestyle="None", markersize=9, label=info["name"])
                )
    else:
        for term in top_terms:
            handles.append(
                mlines.Line2D([], [], color=colors[term], marker="o", linestyle="None", markersize=6, label=term)
            )
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(handles=handles, fontsize=7 if is_taxid else 6, loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    os.makedirs(directory or ".", exist_ok=True)
    plt.savefig(os.path.join(directory or ".", f"pca_epoch_{epoch:03d}.png"), format="png", bbox_inches="tight")
    plt.close(fig)


def plot_tsne_scatter_multilabel_pies(
    eval_embeddings,
    target_indices,
    cluster_labels,
    top_terms,
    epoch,
    directory,
    pretty_names=None,
    max_other_points: int = 800,
):
    import matplotlib.lines as mlines
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE

    pretty_names = pretty_names or {}
    focal_idx, focal_lbl, other_idx, other_lbl = [], [], [], []
    for idx, lbl in zip(target_indices, cluster_labels):
        if lbl in ("Other", "other"):
            other_idx.append(idx)
            other_lbl.append(lbl)
        else:
            focal_idx.append(idx)
            focal_lbl.append(lbl)
    if len(other_idx) > max_other_points:
        rng = np.random.default_rng(42)
        pick = rng.choice(len(other_idx), max_other_points, replace=False)
        other_idx = [other_idx[i] for i in pick]
        other_lbl = [other_lbl[i] for i in pick]

    t_idx = focal_idx + other_idx
    c_lbl = focal_lbl + other_lbl
    X_pca = TSNE(
        n_components=2, perplexity=30, learning_rate="auto", init="pca", random_state=42, n_jobs=4
    ).fit_transform(eval_embeddings[t_idx])
    fig, ax = plt.subplots(figsize=(9, 6), dpi=180)
    cmap = plt.get_cmap("nipy_spectral")
    colors = {
        term: cmap(int(i * cmap.N / max(1, len(top_terms))))
        for i, term in enumerate(top_terms)
    }
    for term in top_terms:
        mask = [lbl == term for lbl in c_lbl]
        if any(mask):
            ax.scatter(X_pca[mask, 0], X_pca[mask, 1], color=colors[term], alpha=0.95, s=12, edgecolors="none")
    handles = [
        mlines.Line2D([], [], color=colors[t], marker="o", linestyle="None", markersize=6, label=pretty_names.get(t, t))
        for t in top_terms
    ]
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(handles=handles, fontsize=6, loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    os.makedirs(directory or ".", exist_ok=True)
    plt.savefig(os.path.join(directory or ".", f"pca_epoch_{epoch:03d}.png"), format="png", bbox_inches="tight")
    plt.close(fig)


def generate_pca_gif(directory: str | None, output_filename: str = "latent_evolution.gif", duration: int = 400):
    if directory is None:
        return
    from PIL import Image

    image_paths = sorted(glob.glob(os.path.join(directory, "pca_epoch_*.png")))
    if not image_paths:
        return
    frames = [Image.open(p) for p in image_paths]
    frames[0].save(
        os.path.join(directory, output_filename),
        format="GIF",
        append_images=frames[1:],
        save_all=True,
        duration=duration,
        loop=0,
    )

