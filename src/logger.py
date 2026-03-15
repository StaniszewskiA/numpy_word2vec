import logging
from typing import Optional

_logger: Optional[logging.Logger] = None


def get_logger() -> logging.Logger:
    """
    Return the logger singleton.
    """
    global _logger
    if _logger is None:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(message)s",
        )
        _logger = logging.getLogger("numpy_word2vec")
    return _logger
