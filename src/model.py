import random

import numpy as np

from .vocabulary import Vocabulary

EPSILON: float = 1e-10


class Word2Vec:
    """
    Skip-Gram with Negative Sampling.
    """
    def __init__(
        self,
        vocab: Vocabulary,
        embedding_dim: int = 5,
        window_size: int = 5,
        n_negatives: int = 5,
        lr: float = 0.025,
        min_lr: float = 0.0001
    ):
        self.vocab = vocab
        self.embedding_dim = embedding_dim
        self.window_size = window_size
        self.n_negatives = n_negatives
        self.lr0 = lr
        self.min_lr = min_lr

        V: int = vocab.size

        self.W_in = (
            np.random.rand(V, embedding_dim) - 0.5
        ) / embedding_dim
        self.W_out = np.zeros(
            (V, embedding_dim),
            dtype=np.float64
        )

    @staticmethod
    def _sigmoid(
        x: np.ndarray
    ) -> np.ndarray:
        """
        Numerically stable sigmoid.
        """
        return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))

    def _sample_negatives(
        self,
        exclude: int
    ) -> np.ndarray:
        """
        Draw negative sample indices, unless they are equal to `exclude`.
        """
        neg_samples: list[int] = []

        while len(neg_samples) < self.n_negatives:
            candidates = np.random.choice(
                self.vocab.size, size=self.n_negatives * 2, p=self.vocab.neg_probas
            )
            neg_samples.extend(int(cand) for cand in candidates if cand != exclude)

        return np.array(
            neg_samples[:self.n_negatives], dtype=np.int32
        )

    def _sgns_step(
        self,
        center_idx: int,
        context_idx: int,
        lr: float
    ) -> float:
        """
        One SGNS update.
        """
        neg_idx = self._sample_negatives(context_idx)

        # Forward pass
        v_c   = self.W_in[center_idx]
        u_o   = self.W_out[context_idx]
        u_neg = self.W_out[neg_idx]

        s_pos = float(u_o @ v_c)
        s_neg = u_neg @ v_c

        sig_pos = self._sigmoid(s_pos)
        sig_neg = self._sigmoid(s_neg)

        loss = -np.log(sig_pos + EPSILON) - np.sum(np.log(1 - sig_neg + EPSILON))

        # Backward pass
        delta_pos = sig_pos - 1.0
        delta_neg = sig_neg

        grad_v_c = delta_pos * u_o + delta_neg @ u_neg
        grad_u_o = delta_pos * v_c
        grad_u_neg = np.outer(delta_neg, v_c)

        # Parameter update with SGD
        self.W_in[center_idx] -= lr * grad_v_c
        self.W_out[context_idx] -= lr * grad_u_o
        self.W_out[neg_idx] -= lr * grad_u_neg

        return float(loss)

    def train(
        self,
        sentences: list[list[str]],
        epochs: int = 5
    ) -> None:
        """
        Iterate over the corpus for 'epochs' passes.
        """
        import logging
        logger = logging.getLogger(__name__)

        total_pairs = sum(
            max(0, len(sentence) - 1) * 2
            for sentence in sentences
        ) * epochs
        pairs_seen = 0

        for epoch in range(1, epochs + 1):
            epoch_loss = 0.0
            epoch_pairs = 0

            random.shuffle(sentences)

            for sentence in sentences:
                indices = self.vocab.encode(sentence, subsample=True)
                if len(indices) < 2:
                    continue

                for center_pos, center_idx in enumerate(indices):
                    curr_window = random.randint(1, self.window_size)
                    low = max(
                        0,
                        center_pos - curr_window
                    )
                    high = min(
                        len(indices),
                        center_pos + curr_window + 1
                    )

                    for ctx_pos in range(low, high):
                        if ctx_pos == center_pos:
                            continue
                        ctx_idx = indices[ctx_pos]

                        delta = pairs_seen / max(total_pairs, 1)
                        lr = self.lr0 * max(1.0 - delta, self.min_lr)

                        loss = self._sgns_step(center_idx, ctx_idx, lr)
                        epoch_loss += loss
                        epoch_pairs += 1
                        pairs_seen += 1

            avg_loss = epoch_loss / max(epoch_pairs, 1)
            logger.info(
                f"Epoch {epoch}/{epochs}  loss={avg_loss:.4f}  pairs={epoch_pairs:,}  lr={lr:.6f}"
            )

    def embedding(
        self,
        word: str
    ) -> np.ndarray:
        """
        Return normalized input embedding for a word.
        """
        val = self.W_in[self.vocab.word2idx[word]].copy()
        return val / (np.linalg.norm(val) + 1e-8)

    def nearest_neighbours(
        self,
        word: str,
        top_n: int = 10
    ) -> list[tuple[str, float]]:
        """
        Cosine similarity nearest neighbours.
        """
        if word not in self.vocab.word2idx:
            raise KeyError(f"'{word}' not in vocabulary")
        query = self.embedding(word)

        norms = np.linalg.norm(self.W_in, axis=1, keepdims=True)
        W_norm = self.W_in / norms
        sims = W_norm @ query
        sims[self.vocab.word2idx[word]] = -2.0  # Exclude self

        top_idx = np.argpartition(sims, -top_n)[-top_n:]
        top_idx = top_idx[np.argsort(sims[top_idx])[::-1]]

        return [(self.vocab.idx2word[i], float(sims[i])) for i in top_idx]
