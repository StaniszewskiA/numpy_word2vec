from typing import Optional

import nltk


def load_brown_corpus(
    n_samples: Optional[int] = None
) -> list[list[str]]:
    """
    Download and return the NLTK Brown corpus as sentences.
    Optionally limit it to `n_samples`.
    """
    nltk.download("brown", quiet=True)
    from nltk.corpus import brown
    sents = brown.sents()
    if n_samples is not None:
        sents = sents[:n_samples]
    return [[w.lower() for w in sent] for sent in sents]
