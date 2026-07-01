"""Configuration for SignetStore."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Literal


@dataclass
class SignetConfig:
    """Configuration options for a :class:`SignetStore`.

    Parameters
    ----------
    db_path:
        Path to the SQLite database file, or ``":memory:"`` for an
        in-memory store.  Defaults to ``"~/.signet/signet.db"``.
    bm25_weights:
        Weights for the hybrid scoring formula.  Must sum to 1.0.
        The keys are:
        * ``text``  — BM25 full-text score
        * ``importance`` — explicit importance value (0–1)
        * ``recency`` — time-decay component
        * ``access`` — access-frequency component
    importance_decay_hours:
        Half-life (in hours) for the recency time-decay function.
    search_limit:
        Default maximum number of results returned by :meth:`SignetStore.search`.
    """

    db_path: str = os.path.expanduser("~/.signet/signet.db")
    bm25_weights: dict[Literal["text", "importance", "recency", "access"], float] = field(
        default_factory=lambda: {"text": 0.5, "importance": 0.2, "recency": 0.15, "access": 0.15},
    )
    importance_decay_hours: float = 168.0  # 7 days
    search_limit: int = 20

    def __post_init__(self) -> None:
        total = sum(self.bm25_weights.values())
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"bm25_weights must sum to 1.0, got {total}")
