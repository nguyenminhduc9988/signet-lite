"""Memory dataclass and type definitions."""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


class MemoryType(str, enum.Enum):
    """Categories a memory can belong to."""

    FACT = "fact"
    PREFERENCE = "preference"
    DECISION = "decision"
    PROCEDURAL = "procedural"
    SEMANTIC = "semantic"


@dataclass
class Memory:
    """A single memory record.

    Parameters
    ----------
    id:
        Auto-generated row id (set by SQLite).
    content:
        The text content of the memory.
    type:
        Semantic category for the memory.
    tags:
        Arbitrary tag strings for filtering.
    importance:
        Explicit importance score in ``[0.0, 1.0]``.
    source:
        Optional provenance label.
    project:
        Optional project / namespace.
    created_at:
        Timestamp of creation (ISO-8601 string).
    updated_at:
        Timestamp of last update (ISO-8601 string).
    access_count:
        Number of times this memory was returned in search results.
    metadata:
        Arbitrary extra key-value data.
    score:
        Relevance score — only populated by search results.
    """

    content: str
    type: MemoryType = MemoryType.SEMANTIC
    tags: list[str] = field(default_factory=list)
    importance: float = 0.5
    source: str | None = None
    project: str | None = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    access_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)
    score: float = 0.0
    id: int | None = None
