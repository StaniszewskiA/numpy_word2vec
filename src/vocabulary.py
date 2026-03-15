import random
from collections import Counter

import numpy as np


class Vocabulary:
    """
    Maps tokens to integers (both ways), stores corpus statistics.
    """
    def __init__(
        self,
        sentences: list[list[str]],
        min_freq: int = 5
    ):
        words = [word for sentence in sentences for word in sentence]
        self.counts = Counter(words)

        kept = {
            word for word, count in self.counts.items()
            if count >= min_freq
        }

        self.word2idx: dict[str, int] = {}
        self.idx2word: dict[int, str] = {}

        for word in sorted(kept):
            idx = len(self.word2idx)
            self.word2idx[word] = idx
            self.idx2word[idx] = word

        self.size = len(self.word2idx)

        # Negative sampling
        freq_75 = np.array(
            [self.counts[self.idx2word[i]] ** 0.75 for i in range(self.size)],
            dtype=np.float64,
        )
        self.neg_probas = freq_75 / freq_75.sum()

        # Subsampling
        # Discard common preposition with probability from the original Mikolov et al. paper
        # P(discard w) = 1 − sqrt(t / freq_w)
        total = sum(self.counts.values())
        t = 1e-4
        self.keep_probas: dict[str, float] = {}
        for word, idx in self.word2idx.items():
            freq = self.counts[word] / total
            keep_proba = min(
                (t / freq) ** 0.5,
                1.0
            )  # Keep in [0,1] range
            self.keep_probas[word] = keep_proba

    def encode(
        self,
        sentence: list[str],
        subsample: bool = True
    ) -> list[int]:
        """
        Convert tokens to indices, optionally drop frequent words.
        """
        out_idxs: list[int] = []

        for word in sentence:
            if word not in self.word2idx:
                continue
            if subsample and random.random() > self.keep_probas[word]:
                continue
            out_idxs.append(self.word2idx[word])

        return out_idxs
