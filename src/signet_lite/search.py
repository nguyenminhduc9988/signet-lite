"""FTS5 full-text search with hybrid scoring."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import sqlite3

    from .config import SignetConfig
    from .memory import Memory


def _time_decay(created_at: str, half_life_hours: float) -> float:
    """Exponential time-decay factor in [0, 1]."""
    try:
        created = datetime.fromisoformat(created_at)
    except (ValueError, TypeError):
        return 0.0
    if created.tzinfo is None:
        created = created.replace(tzinfo=timezone.utc)
    now = datetime.now(timezone.utc)
    age_hours = max(0.0, (now - created).total_seconds() / 3600.0)
    return math.exp(-0.693147 * age_hours / half_life_hours)


def _access_score(access_count: int) -> float:
    """Normalised access-frequency score in [0, 1]."""
    return min(1.0, math.log1p(access_count) / math.log1p(50))


def search(
    conn: sqlite3.Connection,
    *,
    config: SignetConfig,
    query: str,
    type_filter: str | None = None,
    tag_filter: list[str] | None = None,
    project_filter: str | None = None,
    limit: int | None = None,
) -> list[Memory]:
    """Execute a hybrid FTS5 search and return ranked :class:`Memory` objects.

    The final relevance score is a weighted combination of:

    * **BM25 text score** — from the FTS5 index
    * **importance** — explicit user-assigned importance
    * **recency** — exponential time-decay since creation
    * **access frequency** — log-normalised access count

    Parameters
    ----------
    conn:
        An open SQLite connection.
    config:
        Store configuration (weights, decay, limits).
    query:
        Free-text search query passed to FTS5.
    type_filter:
        Only return memories of this :class:`MemoryType` value.
    tag_filter:
        Only return memories that have *all* of the listed tags.
    project_filter:
        Only return memories belonging to this project.
    limit:
        Maximum results.  Falls back to ``config.search_limit``.
    """
    from .memory import Memory, MemoryType  # deferred import
    import json as _json

    if limit is None:
        limit = config.search_limit

    clauses: list[str] = []
    params: list[object] = []

    # Build filter clauses for the main query
    filter_clauses: list[str] = []
    filter_params: list[object] = []

    # -- Type filter --
    if type_filter is not None:
        filter_clauses.append("m.type = ?")
        filter_params.append(type_filter)

    # -- Tag filter (all tags must be present) --
    if tag_filter:
        for tag in tag_filter:
            filter_clauses.append(
                "EXISTS (SELECT 1 FROM json_each(m.tags) WHERE json_each.value = ?)"
            )
            filter_params.append(tag)

    # -- Project filter --
    if project_filter is not None:
        filter_clauses.append("m.project = ?")
        filter_params.append(project_filter)

    filter_where = (" AND " + " AND ".join(filter_clauses)) if filter_clauses else ""

    # Use JOIN with FTS5 to get BM25 rank directly
    sql = (
        "SELECT "
        "  m.id, m.content, m.type, m.tags, m.importance, "
        "  m.source, m.project, m.created_at, m.updated_at, "
        "  m.access_count, m.metadata, "
        "  f.rank "
        "FROM memories m "
        "JOIN memories_fts f ON m.id = f.rowid "
        "WHERE f.memories_fts MATCH ?"
        f"{filter_where} "
        "ORDER BY f.rank "
        "LIMIT ?"
    )
    params = [query] + filter_params + [limit]

    rows = conn.execute(sql, params).fetchall()

    memories: list[Memory] = []
    w = config.bm25_weights
    for row in rows:
        mem = Memory(
            id=row[0],
            content=row[1],
            type=MemoryType(row[2]),
            tags=_json.loads(row[3]) if isinstance(row[3], str) else (row[3] or []),
            importance=row[4],
            source=row[5],
            project=row[6],
            created_at=row[7],
            updated_at=row[8],
            access_count=row[9],
            metadata=_json.loads(row[10]) if isinstance(row[10], str) else (row[10] or {}),
        )
        # -- hybrid score --
        bm25_raw = row[11]  # negative BM25 rank (more negative = better match)
        # Normalise BM25: convert to [0, 1] via sigmoid-like transform
        bm25_norm = 1.0 - 1.0 / (1.0 + math.exp(-bm25_raw * 0.01)) if bm25_raw != 0 else 0.0
        recency = _time_decay(mem.created_at, config.importance_decay_hours)
        access = _access_score(mem.access_count)

        score = (
            w["text"] * bm25_norm
            + w["importance"] * mem.importance
            + w["recency"] * recency
            + w["access"] * access
        )
        mem.score = round(score, 6)
        memories.append(mem)

    # Update access counts
    if memories:
        ids = [m.id for m in memories if m.id is not None]
        if ids:
            placeholders = ",".join("?" * len(ids))
            conn.execute(
                f"UPDATE memories SET access_count = access_count + 1 WHERE id IN ({placeholders})",
                ids,
            )
            conn.commit()

    return memories
