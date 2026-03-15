import logging

from src import Vocabulary, Word2Vec, load_brown_corpus

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    logger.info("Loading Brown corpus")
    sentences: list[list[str]] = load_brown_corpus()
    logger.info(f"Loaded {len(sentences)} sentences")

    logger.info("Building vocabulary …")
    vocab = Vocabulary(sentences, min_freq=5)
    logger.info(f"  Vocabulary size: {vocab.size:,}")

    model = Word2Vec(
        vocab,
        embedding_dim=100,
        window_size=5,
        n_negatives=5,
        lr=0.025
    )
    model.train(sentences, epochs=5)

if __name__ == "__main__":
    main()
