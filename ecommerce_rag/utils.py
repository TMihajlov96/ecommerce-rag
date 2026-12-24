import sys
from datetime import datetime
from pathlib import Path

from loguru import logger


def timestamp() -> str:
    """Current time, for naming run folders."""
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def setup_logging(log_file: Path) -> None:
    """Log to the terminal and to a file.

    Args:
        log_file: File to write the log to.
    """
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    logger.add(log_file, level="INFO")
