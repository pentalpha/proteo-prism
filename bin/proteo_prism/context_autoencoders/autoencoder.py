"""
Original PDDB autoencoder architecture and wrapper (`data/interpro_api/encoding.py`),
modularized for Proteo-PRISM so pure-CPU inference runs cleanly without plotting/GUI
dependencies while preserving the complete training (`fit`), serialization (`save`/`load`),
and latent-space encoding (`predict`) implementation.
"""
from __future__ import annotations

from collections import Counter
import json
import multiprocessing
import os
import pickle
import sys
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

default_intermediary_len = 3600


def _resolve_default_torch_threads(explicit_threads: int | None = None) -> int:
    """Resolve a cgroup/Slurm-respecting CPU thread count when running on CPU."""
    if explicit_threads is not None and explicit_threads > 0:
        return int(explicit_threads)
    for env_key in ("SLURM_CPUS_PER_TASK", "OMP_NUM_THREADS"):
        raw = os.environ.get(env_key, "").strip()
        if raw.isdigit() and int(raw) > 0:
            return int(raw)
    return max(1, round((multiprocessing.cpu_count() or 2) * 0.6))


def plot_history(directory, history_list, output_filename, metric_keys=("fmax",)):
    import matplotlib.pyplot as plt

    x_value = "epoch"
    epochs = [hist[x_value] for hist in history_list]
    data_for_plot = {key: [hist[key] for hist in history_list] for key in metric_keys}

    fig, ax1 = plt.subplots(figsize=(12, 6))
    for key in metric_keys:
        ax1.plot(epochs, data_for_plot[key], "-o", label=key)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Metric")
    ax1.legend()
    plt.title("Training History")
    output_path = os.path.join(directory, output_filename)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"History plot saved to {output_path}")


def validate_clusters_in_vocab(clusterings, vocab_map):
    """
    Clusterings are given as a dictionary of lists of terms.
    Check if the terms exist in the vocab_map.
    """
    filtered_clusterings = {}
    for name, terms in clusterings.items():
        filtered_terms = [term for term in terms if term in vocab_map]
        print(f"Proposed list of labels had {len(terms)} terms")
        print(f"Filtered list of labels has {len(filtered_terms)} terms")

        if len(filtered_terms) > 0:
            filtered_clusterings[name] = filtered_terms
        else:
            print(f"No terms in {name} found in vocab_map")
    return filtered_clusterings


class InterProAutoencoder(nn.Module):
    """
    Feed-forward biological context autoencoder used for both InterPro domain sets
    and Taxallnomy taxonomic lineages (`input_dim -> intermediary_len -> embedding_dim`).
    """

    def __init__(
        self,
        input_dim: int,
        embedding_dim: int,
        dropout_rate: float = 0.1,
        intermediary_len: int = default_intermediary_len,
    ):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, intermediary_len),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(intermediary_len, embedding_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(embedding_dim, intermediary_len),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(intermediary_len, input_dim),
        )

    def forward(self, x: torch.Tensor):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded, encoded


class InterProDataset(Dataset):
    def __init__(self, family_lists: Sequence[Sequence[str]], vocab_map: dict[str, int], input_dim: int, verbose: bool = False):
        self.input_dim = input_dim
        if verbose:
            print("Pre-mapping dataset to integer indices...")
        self.data_indices = [
            [vocab_map[f] for f in fam_list if f in vocab_map]
            for fam_list in family_lists
        ]

    def __len__(self) -> int:
        return len(self.data_indices)

    def __getitem__(self, idx: int) -> torch.Tensor:
        vector = torch.zeros(self.input_dim, dtype=torch.float32)
        indices = self.data_indices[idx]
        if indices:
            vector[indices] = 1.0
        return vector


class AutoEncoderWrapper:
    def __init__(
        self,
        input_dim: int = 20000,
        embedding_dim: int = 2000,
        predefined_vocab: list[str] | None = None,
        intermediary_len: int = default_intermediary_len,
        data_family: str = "interpro",
        device: str | torch.device | None = None,
        n_threads: int | None = None,
        verbose: bool = True,
    ):
        self.data_family = data_family
        self.intermediary_len = intermediary_len
        self.input_dim = input_dim
        self.embedding_dim = embedding_dim
        self.vocab_map: dict[str, int] | None = None
        self.model: InterProAutoencoder | None = None
        self.metaparams_archive: dict = {}

        if predefined_vocab is not None and isinstance(predefined_vocab, list):
            self.vocab_map = {token: i for i, token in enumerate(predefined_vocab)}
        self.predefined_vocab = predefined_vocab

        if device is not None:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.using_cpu = self.device.type == "cpu"
        if verbose:
            print(f"Using device: {self.device}")

        self.history: list[dict] = []
        self.actual_input_dim: int | None = None

        self.processing_procs = _resolve_default_torch_threads(n_threads)
        self.loader_procs = max(1, self.processing_procs // 2)
        if n_threads is not None and n_threads > 0:
            torch.set_num_threads(int(n_threads))

    def _build_vocab(self, family_lists):
        """Creates a mapping for the top N most frequent InterPro/TaxID terms."""
        if self.vocab_map is None:
            print(f"Building vocabulary for top {self.input_dim} families...")
            all_fams = [f for sublist in family_lists for f in sublist]
            counter = Counter(all_fams)
            print(f"Found {len(counter)} unique families.")
            most_common = counter.most_common(self.input_dim)
            print(f"Using top {self.input_dim} families.")
            print(f"Top 5 families: {most_common[:5]}")
            print(f"Bottom 5 families: {most_common[-5:]}")
            self.vocab_map = {token: i for i, (token, _count) in enumerate(most_common)}
        fams_set = set(self.vocab_map.keys())
        fams_count = sum(
            1 for fam_list in family_lists if len(set(fam_list).intersection(fams_set)) > 0
        )
        perc = (fams_count / len(family_lists) * 100) if family_lists else 0.0
        print(
            f"Percentage of proteins with at least one family in the vocabulary: {perc:.2f}%"
        )
        self.actual_input_dim = len(self.vocab_map)

    def make_sillouette_labels(self, taxa_clusters_for_sillouette, eval_targets):
        """
        Receives taxids/terms of different levels and one-hot encoded samples,
        producing cluster labelings using PyTorch tensor operations.
        """
        if not taxa_clusters_for_sillouette:
            return []
        assert self.vocab_map is not None
        label_lists = []

        for level_name, cluster_taxids in taxa_clusters_for_sillouette.items():
            taxid_list = list(cluster_taxids)
            clusters_indexes = [self.vocab_map[taxid] for taxid in taxid_list]
            level_targets = eval_targets[:, clusters_indexes]
            max_vals, argmaxes = torch.max(level_targets, dim=1)

            current_labels = [None] * len(eval_targets)
            valid_mask = max_vals > 0
            valid_row_indices = torch.where(valid_mask)[0].tolist()
            valid_argmaxes = argmaxes[valid_mask].tolist()

            for row_idx, col_idx in zip(valid_row_indices, valid_argmaxes):
                current_labels[row_idx] = taxid_list[col_idx]

            label_lists.append((level_name, current_labels))

        return label_lists

    def fit(
        self,
        family_lists,
        ia_weights: dict,
        obo_path: str,
        epochs: int = 10,
        batch_size: int = 64,
        lr: float = 8e-4,
        max_epochs_no_improve: int = 4,
        directory: str | None = None,
        optimize_cpu: bool = False,
        eval_perc: float = 0.3333,
        taxa_clusters_for_sillouette=None,
    ):
        """Trains the autoencoder on a list of lists of InterPro families or TaxIDs."""
        from sklearn.metrics import (
            calinski_harabasz_score,
            davies_bouldin_score,
            silhouette_score,
        )
        from proteo_prism.context_autoencoders.training_utils import (
            DictBasedTree,
            generate_pca_gif,
            plot_epoch_pca,
            plot_tsne_scatter_multilabel_pies,
            prepare_pca_clusters_predef,
            prepare_pca_clusters_taxo,
        )

        assert eval_perc > 0
        pos_weight_value = 5.0
        dropout_rate = 0.2
        if optimize_cpu:
            os.environ["CXX"] = "/usr/bin/g++"
            os.environ["CC"] = "/usr/bin/gcc"

        self.metaparams_archive = {
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "max_epochs_no_improve": max_epochs_no_improve,
            "optimize_cpu": optimize_cpu,
            "pos_weight": pos_weight_value,
            "eval_perc": eval_perc,
            "intermediary_len": self.intermediary_len,
            "dropout_rate": dropout_rate,
        }
        print(f"Training params: {self.metaparams_archive}")

        bar = tqdm(total=epochs)
        print("Building Vocab")
        self._build_vocab(family_lists)
        assert self.actual_input_dim is not None and self.vocab_map is not None

        print("Initializing Model", file=sys.stderr)
        self.model = InterProAutoencoder(
            self.actual_input_dim,
            self.embedding_dim,
            dropout_rate=dropout_rate,
            intermediary_len=self.intermediary_len,
        ).to(self.device)

        n_eval = int(len(family_lists) * eval_perc)
        eval_indexes_tmp_file = (
            f"/tmp/eval_interpro_autoencoder_{n_eval}_of_{len(family_lists)}.json"
        )
        obo_tree = DictBasedTree(obo_path)

        if taxa_clusters_for_sillouette is not None:
            taxa_clusters_for_sillouette = validate_clusters_in_vocab(
                taxa_clusters_for_sillouette, self.vocab_map
            )

        if os.path.exists(eval_indexes_tmp_file):
            print(f"Using cached evaluation indexes from {eval_indexes_tmp_file}")
            with open(eval_indexes_tmp_file, "r") as fh:
                eval_indexes = json.load(fh)["indexes"]
            eval_data = [family_lists[i] for i in eval_indexes]
        else:
            print("Creating new evaluation indexes")
            eval_indexes = np.random.choice(len(family_lists), n_eval, replace=False)
            eval_data = [family_lists[i] for i in eval_indexes]
            with open(eval_indexes_tmp_file, "w") as fh:
                json.dump({"indexes": eval_indexes.tolist()}, fh)
        print(f"Loaded eval data: {len(eval_data)}")

        vocab_list = sorted(
            self.vocab_map.keys(), key=lambda x: ia_weights[x], reverse=True
        )
        list_for_counting = [item for sub in eval_data for item in sub]
        vocab_freqs = Counter(list_for_counting)

        if self.data_family == "interpro":
            cluster_ids, cluster_names_list = obo_tree.get_clusters_abrangentes(
                vocab_freqs, vocab_list, n=40
            )
            cluster_ids = sorted(
                cluster_ids, key=lambda x: vocab_freqs.get(x, 0), reverse=False
            )
            pca_indices, pca_labels, pca_mlabels, pca_terms = (
                prepare_pca_clusters_predef(
                    eval_data, cluster_ids, include_unclustered=True
                )
            )
            cluster_names = {x: y for x, y in zip(cluster_ids, cluster_names_list)}
            cluster_names["Other"] = "Other"
            pca_terms.append("Other")
            label_counts = Counter(pca_labels)
            pca_terms = sorted(pca_terms, key=lambda x: label_counts[x], reverse=True)
        elif self.data_family == "taxid":
            pca_indices, pca_labels, pca_terms = prepare_pca_clusters_taxo(eval_data)
            pca_mlabels = pca_labels
            cluster_names = {str(x): x for x in pca_terms}
        else:
            raise ValueError(f"Invalid data family: {self.data_family}")

        dataset = InterProDataset(family_lists, self.vocab_map, self.actual_input_dim, verbose=True)
        eval_dataset = InterProDataset(eval_data, self.vocab_map, self.actual_input_dim, verbose=True)

        if optimize_cpu or self.using_cpu:
            dataloader = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=True,
                num_workers=0,
                pin_memory=False,
            )
        else:
            dataloader = DataLoader(
                dataset, batch_size=batch_size, shuffle=True, pin_memory=True
            )

        eval_dataloader = DataLoader(
            eval_dataset,
            batch_size=1600,
            shuffle=False,
            num_workers=0,
            pin_memory=False,
        )

        pos_weight = torch.tensor([pos_weight_value]).to(self.device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = optim.Adam(self.model.parameters(), lr=lr)

        best_score = float("-inf")
        best_loss_epoch = 0

        plotting_metainfo = {
            "pca_indices": pca_indices,
            "pca_labels": pca_labels,
            "pca_mlabels": pca_mlabels,
            "pca_terms": pca_terms,
            "pretty_names": cluster_names,
            "eval_data": [";".join(x) for x in eval_data],
        }
        if directory is not None:
            os.makedirs(directory, exist_ok=True)
            with open(os.path.join(directory, "plotting_metainfo.json"), "w") as fh:
                json.dump(plotting_metainfo, fh, indent=2, ensure_ascii=False)

        for epoch in range(epochs):
            self.model.train()
            total_loss = 0.0
            for batch in dataloader:
                batch = batch.to(self.device)
                reconstruction, _ = self.model(batch)
                loss = criterion(reconstruction, batch)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            if self.device.type == "cuda":
                torch.cuda.empty_cache()

            self.model.eval()
            with torch.no_grad():
                num_thresholds = 30
                thresholds = torch.linspace(
                    0.05, 0.95, steps=num_thresholds, device=self.device
                )
                sum_precision = torch.zeros(num_thresholds, device=self.device)
                sum_recall = torch.zeros(num_thresholds, device=self.device)

                num_terms = self.actual_input_dim
                term_tp = torch.zeros((num_thresholds, num_terms), device=self.device)
                term_pred_pos = torch.zeros((num_thresholds, num_terms), device=self.device)
                term_actual_pos = torch.zeros(num_terms, device=self.device)

                epsilon = 1e-8
                all_embeddings = []
                all_targets = []

                for batch in eval_dataloader:
                    batch = batch.to(self.device)
                    raw_reconstruction, encoded = self.model(batch)
                    all_embeddings.append(encoded.cpu())
                    all_targets.append(batch.cpu())

                    probs = torch.sigmoid(raw_reconstruction)
                    actual_pos_inst = batch.sum(dim=1)
                    term_actual_pos += batch.sum(dim=0)

                    for i, thresh in enumerate(thresholds):
                        preds = (probs > thresh).float()
                        tp_inst = (preds * batch).sum(dim=1)
                        pred_pos_inst = preds.sum(dim=1)
                        sum_precision[i] += (tp_inst / (pred_pos_inst + epsilon)).mean()
                        sum_recall[i] += (tp_inst / (actual_pos_inst + epsilon)).mean()
                        term_tp[i] += (preds * batch).sum(dim=0)
                        term_pred_pos[i] += preds.sum(dim=0)

                avg_precision = sum_precision / max(1, len(eval_dataloader))
                avg_recall = sum_recall / max(1, len(eval_dataloader))
                f1_scores = (2 * avg_precision * avg_recall) / (
                    avg_precision + avg_recall + epsilon
                )
                best_idx = torch.argmax(f1_scores)
                best_f1 = float(f1_scores[best_idx].item())

                term_precision = term_tp / (term_pred_pos + epsilon)
                term_recall = term_tp / (term_actual_pos.unsqueeze(0) + epsilon)
                term_f1s = (2 * term_precision * term_recall) / (
                    term_precision + term_recall + epsilon
                )
                best_term_f1s, _ = torch.max(term_f1s, dim=0)
                valid_terms_mask = term_actual_pos > 0
                mean_term_fmax = (
                    best_term_f1s[valid_terms_mask].mean().item()
                    if valid_terms_mask.any()
                    else 0.0
                )

                eval_embeddings = torch.cat(all_embeddings, dim=0)
                eval_targets = torch.cat(all_targets, dim=0)
                eval_labels_list = self.make_sillouette_labels(
                    taxa_clusters_for_sillouette, eval_targets
                )

                silhouette_scores = {}
                calinski_scores = {}
                davies_scores = {}
                eval_embeddings_np = eval_embeddings.numpy()

                for tax_level, labeling in eval_labels_list:
                    non_null_indexes = [
                        i for i, lbl in enumerate(labeling) if lbl is not None
                    ]
                    if len(non_null_indexes) < 2:
                        silhouette_scores[tax_level] = 0.0
                        continue
                    eval_pos = eval_embeddings_np[non_null_indexes]
                    eval_labels = [labeling[i] for i in non_null_indexes]
                    if len(set(eval_labels)) > 1:
                        sil_score = (
                            1.0 + silhouette_score(eval_pos, eval_labels, metric="euclidean")
                        ) / 2.0
                        cal_score = calinski_harabasz_score(eval_pos, eval_labels) / 700.0
                        dav_score = 1.0 - np.log10(
                            davies_bouldin_score(eval_pos, eval_labels) + 1
                        )
                    else:
                        sil_score = cal_score = dav_score = 0.0
                    silhouette_scores[tax_level] = float(sil_score)
                    calinski_scores[tax_level] = float(cal_score)
                    davies_scores[tax_level] = float(dav_score)

                if silhouette_scores:
                    mean_silhouette = sum(silhouette_scores.values()) / len(silhouette_scores)
                    mean_calinski = sum(calinski_scores.values()) / max(1, len(calinski_scores))
                    mean_davies = sum(davies_scores.values()) / max(1, len(davies_scores))
                else:
                    mean_silhouette = mean_calinski = mean_davies = 0.0

                if directory:
                    eval_embs_data = torch.sigmoid(eval_embeddings).numpy()
                    np.save(f"{directory}/eval_embs_epoch_{epoch + 1}.npy", eval_embs_data)
                    if self.data_family == "interpro":
                        if (epoch + 1) % 2 == 0 or epoch == (epochs - 1):
                            plot_tsne_scatter_multilabel_pies(
                                eval_embs_data,
                                pca_indices,
                                pca_labels,
                                pca_terms,
                                epoch,
                                directory,
                                pretty_names=cluster_names,
                            )
                    else:
                        plot_epoch_pca(
                            eval_embs_data,
                            pca_indices,
                            pca_labels,
                            pca_terms,
                            epoch,
                            directory,
                        )
                    if (epoch + 1) % 6 == 0 or epoch == (epochs - 1):
                        generate_pca_gif(directory)

                loss_rounded = round(total_loss, 6)
                loss_norm = max(0.0, 1.0 - loss_rounded)
                epoch_score = float(
                    np.average(
                        [loss_norm, best_f1, mean_silhouette, mean_davies],
                        weights=[1, 2, 1, 1],
                    )
                )
                score_rounded = round(epoch_score, 4)

            self.history.append(
                {
                    "epoch": epoch,
                    "loss": loss_rounded,
                    "loss_norm": loss_norm,
                    "best_score": best_score,
                    "global_fmax": best_f1,
                    "term_fmax_mean": mean_term_fmax,
                    "mean_silhouette": mean_silhouette,
                    "mean_davies": mean_davies,
                    "mean_calinski": mean_calinski,
                    "score_rounded": score_rounded,
                }
            )

            if directory:
                plot_history(
                    directory,
                    self.history,
                    "history.png",
                    metric_keys=[
                        "loss_norm",
                        "global_fmax",
                        "score_rounded",
                        "mean_silhouette",
                        "mean_davies",
                        "mean_calinski",
                    ],
                )

            if score_rounded > best_score:
                best_score = score_rounded
                best_loss_epoch = epoch
                if directory and os.path.exists(directory):
                    self.save(directory)
            elif epoch - best_loss_epoch > max_epochs_no_improve:
                print(f"Early stopping at epoch {epoch + 1}")
                print(f"Last improvement: epoch {best_loss_epoch} with score {best_score}")
                break
            bar.update(1)

        bar.close()
        if directory:
            generate_pca_gif(directory)

    def predict(
        self,
        family_lists: Sequence[Sequence[str]],
        batch_size: int = 128,
        verbose: bool = False,
    ) -> np.ndarray:
        """Encodes a list of term/lineage lists into latent-space float32 embedding vectors."""
        if self.model is None or self.vocab_map is None or self.actual_input_dim is None:
            raise ValueError("Model not trained or loaded.")
        if len(family_lists) == 0:
            return np.empty((0, self.embedding_dim), dtype=np.float32)

        self.model.eval()
        dataset = InterProDataset(
            family_lists,
            self.vocab_map,
            self.actual_input_dim,
            verbose=verbose,
        )
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

        embeddings = []
        with torch.no_grad():
            for batch in dataloader:
                batch = batch.to(self.device)
                _, encoded = self.model(batch)
                embeddings.append(encoded.cpu().numpy())

        return np.vstack(embeddings)

    def save(self, directory: str | os.PathLike) -> None:
        """Saves both the model state and the vocabulary mapping."""
        assert self.model is not None
        os.makedirs(directory, exist_ok=True)
        torch.save(self.model.state_dict(), os.path.join(directory, "model.pth"))
        meta = {
            "input_dim": self.input_dim,
            "actual_input_dim": self.actual_input_dim,
            "embedding_dim": self.embedding_dim,
            "metaparams_archive": self.metaparams_archive,
            "vocab_map": self.vocab_map,
        }
        with open(os.path.join(directory, "metadata.pkl"), "wb") as f:
            pickle.dump(meta, f)
        with open(os.path.join(directory, "metadata.json"), "w") as f:
            json.dump(meta, f, indent=4)
        print(f"Model and metadata saved to {directory}")

        with open(os.path.join(directory, "history.json"), "w") as f:
            json.dump(self.history, f, indent=4)
        print(f"History saved to {directory}")

    @classmethod
    def load(
        cls,
        directory: str | os.PathLike,
        device: str | torch.device | None = None,
        n_threads: int | None = None,
        verbose: bool = True,
    ) -> "AutoEncoderWrapper":
        """
        Loads a saved PDDB autoencoder checkpoint (`metadata.pkl`/`metadata.json` + `model.pth`).
        """
        dir_str = os.fspath(directory)
        pkl_path = os.path.join(dir_str, "metadata.pkl")
        json_path = os.path.join(dir_str, "metadata.json")
        if os.path.isfile(pkl_path):
            with open(pkl_path, "rb") as f:
                meta = pickle.load(f)
        elif os.path.isfile(json_path):
            with open(json_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
        else:
            raise FileNotFoundError(
                f"Neither metadata.pkl nor metadata.json found in {dir_str}"
            )

        instance = cls(
            input_dim=meta["input_dim"],
            embedding_dim=meta["embedding_dim"],
            device=device,
            n_threads=n_threads,
            verbose=verbose,
        )
        instance.vocab_map = meta["vocab_map"]
        instance.actual_input_dim = meta["actual_input_dim"]
        instance.metaparams_archive = meta.get("metaparams_archive", {})

        pth_path = os.path.join(dir_str, "model.pth")
        raw_state_dict = torch.load(
            pth_path,
            map_location=instance.device,
            weights_only=True,
        )
        clean_state_dict = {
            key.replace("_orig_mod.", ""): value
            for key, value in raw_state_dict.items()
        }

        # Infer exact hidden bottleneck width directly from `encoder.0.weight` so models
        # saved with either default 3600 or custom `intermediary_len` always match.
        if "encoder.0.weight" in clean_state_dict:
            inter_len = int(clean_state_dict["encoder.0.weight"].shape[0])
        else:
            inter_len = int(
                instance.metaparams_archive.get("intermediary_len", default_intermediary_len)
            )
        instance.intermediary_len = inter_len

        instance.model = InterProAutoencoder(
            instance.actual_input_dim,
            instance.embedding_dim,
            intermediary_len=inter_len,
        )
        instance.model.load_state_dict(clean_state_dict)
        instance.model.to(instance.device)
        instance.model.eval()

        history_path = os.path.join(dir_str, "history.json")
        if os.path.isfile(history_path):
            with open(history_path, "r", encoding="utf-8") as f:
                instance.history = json.load(f)
        else:
            instance.history = []

        return instance

