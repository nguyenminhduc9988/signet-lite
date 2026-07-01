"""Signet Lite — Lightweight persistent memory for CLI agents using SQLite + FTS5."""

from .config import SignetConfig
from .memory import Memory, MemoryType
from .store import SignetStore

__version__ = "0.1.0"
__all__ = ["Memory", "MemoryType", "SignetConfig", "SignetStore"]
