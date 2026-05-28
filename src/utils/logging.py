# src/utils/logging.py
"""Lightweight logger wrapping loguru."""
from __future__ import annotations

import sys
from pathlib import Path

from loguru import logger


def setup_logger(log_file: str | Path | None = None, level: str = "INFO") -> None:
    """Configure loguru with optional file sink.

    Args:
        log_file: path to log file; if None, only stdout is used.
        level: minimum log level.
    """
    logger.remove()
    logger.add(sys.stdout, level=level, format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>")
    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        logger.add(log_file, level=level, rotation="10 MB")
