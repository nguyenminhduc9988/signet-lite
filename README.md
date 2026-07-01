# signet-lite

> Lightweight persistent memory for CLI agents — SQLite + FTS5 full-text search, zero dependencies.

[![CI](https://github.com/nguyenminhduc9988/signet-lite/actions/workflows/ci.yml/badge.svg)](https://github.com/nguyenminhduc9988/signet-lite/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/badge/PyPI-0.1.0-blue.svg)](https://pypi.org/project/signet-lite/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**signet-lite** gives your AI agent a persistent memory layer with fast full-text recall — powered entirely by SQLite's built-in FTS5 engine and BM25 ranking. No vector databases, no embeddings, no external dependencies.

## Why?

AI agents lose context between sessions. signet-lite provides a **simple, fast, persistent** memory store that any CLI agent can use to recall past interactions, decisions, and user preferences — all with zero setup beyond Python's standard library.

## Install

```bash
pip install signet-lite
```

> **stdlib only** — uses Python's built-in `sqlite3`. No pip dependencies.

## Quick Start

```python
from signet_lite import SignetStore

store = SignetStore(":memory:")  # or "/path/to/signet.db"

# Store memories
store.store("User prefers dark mode in IDE", type="preference", tags=["ui", "theme"])
store.store("Project uses PostgreSQL", type="fact", tags=["database"])
store.store("Deploy with `git push heroku main`", type="procedural", importance=0.9)

# Search with hybrid BM25 scoring
results = store.search("dark theme preferences")
for mem in results:
    print(f"[{mem.score:.3f}] {mem.type.value}: {mem.content}")

# Update and delete
store.update(1, importance=0.8)
store.delete(2)

# Consolidate (merge) similar memories
store.consolidate([3, 4], content="Merged: PostgreSQL production database")

store.close()
```

## API Reference

### `SignetStore(db_path=":memory:", config=None)`

Main store class. Accepts a SQLite path or `":memory:"`.

| Method | Description |
|--------|-------------|
| `store(content, *, type, tags, importance, source, project, metadata)` | Persist a new memory. Returns `Memory`. |
| `search(query, *, type, tags, project, limit)` | FTS5 search with hybrid scoring. Returns `list[Memory]`. |
| `get(memory_id)` | Retrieve a single memory by ID. Returns `Memory \| None`. |
| `update(memory_id, **fields)` | Update fields on an existing memory. Returns `Memory \| None`. |
| `delete(memory_id)` | Delete a memory. Returns `bool`. |
| `consolidate(memory_ids, *, content, tags)` | Merge multiple memories into one. Returns `Memory \| None`. |
| `list_all(*, type, project, limit)` | List all memories, optionally filtered. |
| `count()` | Total number of stored memories. |
| `close()` | Close the database connection. |

### Memory Types

| Type | Description |
|------|-------------|
| `fact` | Objective information |
| `preference` | User preferences and settings |
| `decision` | Decisions made during a session |
| `procedural` | Step-by-step procedures |
| `semantic` | General knowledge (default) |

### Hybrid Scoring

Search results are ranked by a weighted combination:

```
score = 0.50 × BM25(text) + 0.20 × importance + 0.15 × recency + 0.15 × access_frequency
```

Weights are configurable via `SignetConfig`.

### Configuration

```python
from signet_lite import SignetConfig, SignetStore

config = SignetConfig(
    db_path="~/.myagent/memory.db",
    bm25_weights={"text": 0.6, "importance": 0.3, "recency": 0.05, "access": 0.05},
    search_limit=50,
)
store = SignetStore(config=config)
```

## Features

- 🚀 **Zero dependencies** — stdlib `sqlite3` only
- 🔍 **FTS5 full-text search** with BM25 ranking
- 🏷️ **Tag-based filtering** with multi-tag support
- 📊 **Hybrid scoring** — text relevance + importance + recency + access frequency
- 🔄 **Memory consolidation** — merge similar memories
- 💾 **Persistent or in-memory** — one-line switch
- 🧪 **>80% test coverage**

## Development

```bash
git clone https://github.com/nguyenminhduc9988/signet-lite.git
cd signet-lite
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"  # or: pip install pytest pytest-cov ruff
pytest --cov
```

## License

MIT — see [LICENSE](LICENSE).

---
Built by [BigWinner.work](https://bigwinner.work) — AI Tools & Tax Consulting
Join our [Discord](https://discord.gg/bigwinner) for community support
