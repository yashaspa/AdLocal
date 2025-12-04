import logging
"""
Logging Utilities for AdLocal

Provides structured logging with both console (rich formatting) and file output.
Uses a LoggerMixin for easy logger access in any class.

Usage:
    from adlocal.core.logger import setup_logger, LoggerMixin
    
    # Standalone logger
    logger = setup_logger("my_module")
    
    # Or use mixin in a class
    class MyClass(LoggerMixin):
        def my_method(self):
            self.logger.info("Hello!")
"""
import sys
from pathlib import Path
from rich.logging import RichHandler
from .config import Config

def setup_logger(name: str = "adlocal") -> logging.Logger:
    config = Config()
    log_dir = Path(config.get("paths.logs_dir", "logs"))
    log_dir.mkdir(exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    # Clear existing handlers
    logger.handlers = []

    # Console Handler (Rich)
    console_handler = RichHandler(rich_tracebacks=True)
    console_handler.setLevel(logging.INFO)
    logger.addHandler(console_handler)

    # File Handler
    file_handler = logging.FileHandler(log_dir / "adlocal.log")
    file_handler.setLevel(logging.DEBUG)
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger

class LoggerMixin:
    """Mixin to add logger to a class"""
    @property
    def logger(self):
        if not hasattr(self, "_logger"):
            self._logger = setup_logger(self.__class__.__name__)
        return self._logger
