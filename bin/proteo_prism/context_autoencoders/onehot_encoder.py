"""
Lightweight multi-hot vocabulary encoder (`data/interpro_api/onehot_encoder.py`)
incorporated from PDDB.
"""
from __future__ import annotations

from collections import Counter
import os
import numpy as np


class OneHotEncoder:
    """
    Builds a top-frequency vocabulary and encodes term lists into multi-hot float32 vectors
    without PyTorch dependencies.
    """

    def __init__(self, max_families: int = 10000, predefined_vocab: list[str] | None = None):
        self.max_families = max_families
        self.vocab_map: dict[str, int] | None = None
        if predefined_vocab is not None and isinstance(predefined_vocab, list):
            self.vocab_map = {token: i for i, token in enumerate(predefined_vocab)}

    def _build_vocab(self, family_lists):
        if self.vocab_map is None:
            print(f"Building vocabulary for top {self.max_families} families...")
            all_fams = [f for sublist in family_lists for f in sublist]
            counter = Counter(all_fams)
            print(f"Found {len(counter)} unique families.")
            most_common = counter.most_common(self.max_families)
            print(f"Using top {len(most_common)} families.")
            top_families = sorted([token for token, _count in most_common])
            self.vocab_map = {token: i for i, token in enumerate(top_families)}

        fams_set = set(self.vocab_map.keys())
        fams_count = sum(
            1 for fam_list in family_lists if len(set(fam_list).intersection(fams_set)) > 0
        )
        perc = (fams_count / len(family_lists) * 100) if len(family_lists) > 0 else 0.0
        print(
            f"Percentage of proteins with at least one family in the vocabulary: {perc:.2f}%"
        )

    def fit(self, family_lists):
        self._build_vocab(family_lists)
        return self

    def predict(self, family_lists) -> np.ndarray:
        if self.vocab_map is None:
            raise ValueError("Model not trained or loaded. Call fit() first.")
        vocab_size = len(self.vocab_map)
        result = np.zeros((len(family_lists), vocab_size), dtype=np.float32)
        for i, families in enumerate(family_lists):
            for f in families:
                if f in self.vocab_map:
                    result[i, self.vocab_map[f]] = 1.0
        return result

    def save(self, directory: str | os.PathLike) -> None:
        if self.vocab_map is None:
            raise ValueError("Model not trained or loaded. Call fit() first.")
        os.makedirs(directory, exist_ok=True)
        families = [
            token for token, _idx in sorted(self.vocab_map.items(), key=lambda x: x[1])
        ]
        vocab_path = os.path.join(directory, "vocab.txt")
        with open(vocab_path, "w", encoding="utf-8") as f:
            for fam in families:
                f.write(f"{fam}\n")
        print(f"Vocabulary saved to {vocab_path}")

    @classmethod
    def load(cls, directory: str | os.PathLike) -> "OneHotEncoder":
        vocab_path = os.path.join(directory, "vocab.txt")
        with open(vocab_path, "r", encoding="utf-8") as f:
            families = [line.strip() for line in f if line.strip()]
        instance = cls(max_families=len(families))
        instance.vocab_map = {token: i for i, token in enumerate(families)}
        return instance

