from typing import Optional

import nltk


def load_gutenberg_corpus(
    n_samples: Optional[int] = None
) -> list[list[str]]:
    """
    Download and return the NLTK Gutenberg corpus as sentences.
    Optionally limit it to `n_samples`.
    """
    nltk.download("gutenberg", quiet=True)
    from nltk.corpus import gutenberg

    sents = gutenberg.sents()
    if n_samples is not None:
        sents = sents[:n_samples]
        
    return [[w.lower() for w in sent] for sent in sents]
