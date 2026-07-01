"""SignetStore — main SQLite-backed memory store."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .config import SignetConfig
    from .memory import Memory, MemoryType

from .config import SignetConfig
from .memory import Memory, MemoryType
from .search import search


class SignetStore:
    """Persistent memory store backed by SQLite + FTS5.

    Parameters
    ----------
    db_path:
        Path to the SQLite database, or ``":memory:"``.
    config:
        Optional configuration.  Uses defaults when *None*.

    Example
    -------
    >>> store = SignetStore(":memory:")
    >>> store.store("User prefers dark mode", type="preference", tags=["ui", "theme"])
    >>> results = store.search("dark theme preferences")
    """

    def __init__(self, db_path: str = ":memory:", config: SignetConfig | None = None) -> None:
        self._config = config or SignetConfig()
        # Always use the provided db_path for the actual connection
        self._conn: sqlite3.Connection = sqlite3.connect(db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._init_tables()

    # ------------------------------------------------------------------
    # Schema
    # ------------------------------------------------------------------

    def _init_tables(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                content     TEXT NOT NULL,
                type        TEXT NOT NULL DEFAULT 'semantic',
                tags        TEXT NOT NULL DEFAULT '[]',
                importance  REAL NOT NULL DEFAULT 0.5,
                source      TEXT,
                project     TEXT,
                created_at  TEXT NOT NULL,
                updated_at  TEXT NOT NULL,
                access_count INTEGER NOT NULL DEFAULT 0,
                metadata    TEXT NOT NULL DEFAULT '{}'
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts
                USING fts5(content, type, tags, source, project, content=memories, content_rowid=id);

            CREATE TRIGGER IF NOT EXISTS memories_ai
            AFTER INSERT ON memories BEGIN
                INSERT INTO memories_fts(rowid, content, type, tags, source, project)
                VALUES (new.id, new.content, new.type, new.tags, COALESCE(new.source, ''), COALESCE(new.project, ''));
            END;

            CREATE TRIGGER IF NOT EXISTS memories_ad
            AFTER DELETE ON memories BEGIN
                INSERT INTO memories_fts(memories_fts, rowid, content, type, tags, source, project)
                VALUES ('delete', old.id, old.content, old.type, old.tags, COALESCE(old.source, ''), COALESCE(old.project, ''));
            END;

            CREATE TRIGGER IF NOT EXISTS memories_au
            AFTER UPDATE ON memories BEGIN
                INSERT INTO memories_fts(memories_fts, rowid, content, type, tags, source, project)
                VALUES ('delete', old.id, old.content, old.type, old.tags, COALESCE(old.source, ''), COALESCE(old.project, ''));
                INSERT INTO memories_fts(rowid, content, type, tags, source, project)
                VALUES (new.id, new.content, new.type, new.tags, COALESCE(new.source, ''), COALESCE(new.project, ''));
            END;
            """
        )
        self._conn.commit()

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    def store(
        self,
        content: str,
        *,
        type: str | MemoryType = MemoryType.SEMANTIC,
        tags: list[str] | None = None,
        importance: float = 0.5,
        source: str | None = None,
        project: str | None = None,
        metadata: dict | None = None,
    ) -> Memory:
        """Persist a new memory.

        Parameters
        ----------
        content:
            Text content of the memory.
        type:
            One of ``fact``, ``preference``, ``decision``, ``procedural``,
            ``semantic`` (or a :class:`MemoryType` enum member).
        tags:
            List of tag strings for filtering.
        importance:
            Explicit importance in ``[0.0, 1.0]``.
        source:
            Optional provenance label.
        project:
            Optional project / namespace.
        metadata:
            Arbitrary extra key-value pairs.

        Returns
        -------
        Memory
            The created memory (with ``id`` populated).
        """
        if isinstance(type, str):
            type = MemoryType(type.lower())
        tags = tags or []
        metadata = metadata or {}
        now = datetime.now(timezone.utc).isoformat()

        importance = max(0.0, min(1.0, importance))

        cur = self._conn.execute(
            """
            INSERT INTO memories (content, type, tags, importance, source, project, created_at, updated_at, metadata)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                content,
                type.value,
                json.dumps(tags),
                importance,
                source,
                project,
                now,
                now,
                json.dumps(metadata),
            ),
        )
        self._conn.commit()
        mem = Memory(
            id=cur.lastrowid,
            content=content,
            type=type,
            tags=tags,
            importance=importance,
            source=source,
            project=project,
            created_at=now,
            updated_at=now,
            metadata=metadata,
        )
        return mem

    def get(self, memory_id: int) -> Memory | None:
        """Retrieve a single memory by its row id."""
        row = self._conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
        if row is None:
            return None
        return self._row_to_memory(row)

    def update(
        self,
        memory_id: int,
        *,
        content: str | None = None,
        type: str | MemoryType | None = None,
        tags: list[str] | None = None,
        importance: float | None = None,
        source: str | None = None,
        project: str | None = None,
        metadata: dict | None = None,
    ) -> Memory | None:
        """Update fields of an existing memory.

        Only fields that are explicitly passed will be changed.
        Returns the updated :class:`Memory`, or ``None`` if the id
        does not exist.
        """
        existing = self.get(memory_id)
        if existing is None:
            return None

        if content is not None:
            existing.content = content
        if type is not None:
            if isinstance(type, str):
                type = MemoryType(type.lower())
            existing.type = type
        if tags is not None:
            existing.tags = tags
        if importance is not None:
            existing.importance = max(0.0, min(1.0, importance))
        if source is not None:
            existing.source = source
        if project is not None:
            existing.project = project
        if metadata is not None:
            existing.metadata = metadata

        existing.updated_at = datetime.now(timezone.utc).isoformat()

        self._conn.execute(
            """
            UPDATE memories SET content=?, type=?, tags=?, importance=?,
                               source=?, project=?, updated_at=?, metadata=?
            WHERE id = ?
            """,
            (
                existing.content,
                existing.type.value,
                json.dumps(existing.tags),
                existing.importance,
                existing.source,
                existing.project,
                existing.updated_at,
                json.dumps(existing.metadata),
                memory_id,
            ),
        )
        self._conn.commit()
        return existing

    def delete(self, memory_id: int) -> bool:
        """Delete a memory by id.  Returns ``True`` if a row was deleted."""
        cur = self._conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        self._conn.commit()
        return cur.rowcount > 0

    def search(
        self,
        query: str,
        *,
        type: str | MemoryType | None = None,
        tags: list[str] | None = None,
        project: str | None = None,
        limit: int | None = None,
    ) -> list[Memory]:
        """Search memories using FTS5 with hybrid scoring.

        Parameters
        ----------
        query:
            Free-text query (FTS5 syntax supported).
        type:
            Filter by memory type.
        tags:
            Only return memories that have *all* listed tags.
        project:
            Filter by project.
        limit:
            Max results (defaults to ``config.search_limit``).

        Returns
        -------
        list[Memory]
            Ranked results with ``score`` set.
        """
        type_str = type.value if isinstance(type, MemoryType) else type
        return search(
            self._conn,
            config=self._config,
            query=query,
            type_filter=type_str,
            tag_filter=tags,
            project_filter=project,
            limit=limit,
        )

    def consolidate(
        self,
        memory_ids: list[int],
        *,
        content: str | None = None,
        tags: list[str] | None = None,
        keep_first: bool = True,
    ) -> Memory | None:
        """Merge multiple memories into one.

        If *content* is not provided the content of the first memory in
        the list is used.  The merged memory replaces the first memory
        and deletes the rest.

        Returns the consolidated :class:`Memory`, or ``None`` if none
        of the ids exist.
        """
        if not memory_ids:
            return None

        memories = [self.get(mid) for mid in memory_ids]
        memories = [m for m in memories if m is not None]
        if not memories:
            return None

        primary = memories[0]
        rest_ids = [m.id for m in memories[1:] if m.id is not None]

        new_content = content if content is not None else primary.content

        # Merge tags
        all_tags = set(primary.tags)
        for m in memories[1:]:
            all_tags.update(m.tags)
        merged_tags = sorted(all_tags) if tags is None else tags

        # Average importance
        avg_importance = sum(m.importance for m in memories) / len(memories)

        # Merge metadata
        merged_meta: dict = {}
        for m in memories:
            merged_meta.update(m.metadata)

        result = self.update(
            primary.id,  # type: ignore[arg-type]
            content=new_content,
            tags=merged_tags,
            importance=avg_importance,
            metadata=merged_meta,
        )

        for rid in rest_ids:
            self.delete(rid)

        return result

    def list_all(
        self,
        *,
        type: str | MemoryType | None = None,
        project: str | None = None,
        limit: int | None = None,
    ) -> list[Memory]:
        """List all memories, optionally filtered, ordered by id desc."""
        clauses: list[str] = []
        params: list[object] = []

        if type is not None:
            type_str = type.value if isinstance(type, MemoryType) else type
            clauses.append("type = ?")
            params.append(type_str)

        if project is not None:
            clauses.append("project = ?")
            params.append(project)

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        lim = f"LIMIT {limit}" if limit else ""

        rows = self._conn.execute(
            f"SELECT * FROM memories {where} ORDER BY id DESC {lim}",
            params,
        ).fetchall()
        return [self._row_to_memory(r) for r in rows]

    def count(self) -> int:
        """Return total number of stored memories."""
        row = self._conn.execute("SELECT COUNT(*) FROM memories").fetchone()
        return row[0] if row else 0

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_memory(row: sqlite3.Row) -> Memory:
        d = dict(row)
        tags = json.loads(d.get("tags") or "[]")
        meta = json.loads(d.get("metadata") or "{}")
        return Memory(
            id=d["id"],
            content=d["content"],
            type=MemoryType(d["type"]),
            tags=tags,
            importance=d["importance"],
            source=d.get("source"),
            project=d.get("project"),
            created_at=d["created_at"],
            updated_at=d["updated_at"],
            access_count=d["access_count"],
            metadata=meta,
        )

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()

    def __enter__(self) -> "SignetStore":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
