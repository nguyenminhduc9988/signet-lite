"""Tests for signet_lite — targeting >80% coverage."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone

import pytest

from signet_lite.config import SignetConfig
from signet_lite.memory import Memory, MemoryType
from signet_lite.search import _access_score, _time_decay
from signet_lite.store import SignetStore


# ═══════════════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════════════

@pytest.fixture()
def store():
    """In-memory store for fast tests."""
    return SignetStore(":memory:")


@pytest.fixture()
def populated_store(store):
    """Store pre-loaded with sample memories."""
    store.store("User prefers dark mode in IDE", type="preference", tags=["ui", "theme"])
    store.store("Project uses PostgreSQL for production", type="fact", tags=["database", "backend"])
    store.store("Team decided to use pytest for testing", type="decision", tags=["testing"])
    store.store("Deploy with `git push heroku main`", type="procedural", tags=["deploy", "heroku"])
    store.store("API endpoint returns JSON with snake_case keys", type="semantic", tags=["api"])
    store.store("User likes Vim keybindings", type="preference", tags=["editor"])
    store.store("Database migrations run before app startup", type="procedural", tags=["database", "deploy"])
    return store


# ═══════════════════════════════════════════════════════════════════════
# Config tests
# ═══════════════════════════════════════════════════════════════════════

class TestSignetConfig:
    def test_default_weights_sum_to_one(self):
        config = SignetConfig()
        assert abs(sum(config.bm25_weights.values()) - 1.0) < 1e-6

    def test_custom_weights(self):
        config = SignetConfig(bm25_weights={"text": 0.6, "importance": 0.4, "recency": 0.0, "access": 0.0})
        assert config.bm25_weights["text"] == 0.6

    def test_invalid_weights_raises(self):
        with pytest.raises(ValueError, match="must sum to 1.0"):
            SignetConfig(bm25_weights={"text": 0.5, "importance": 0.5, "recency": 0.5, "access": 0.5})

    def test_default_search_limit(self):
        config = SignetConfig()
        assert config.search_limit == 20

    def test_custom_search_limit(self):
        config = SignetConfig(search_limit=5)
        assert config.search_limit == 5


# ═══════════════════════════════════════════════════════════════════════
# Memory dataclass tests
# ═══════════════════════════════════════════════════════════════════════

class TestMemory:
    def test_defaults(self):
        m = Memory(content="hello")
        assert m.content == "hello"
        assert m.type == MemoryType.SEMANTIC
        assert m.tags == []
        assert m.importance == 0.5
        assert m.score == 0.0
        assert m.id is None
        assert m.access_count == 0

    def test_all_fields(self):
        m = Memory(
            content="test",
            type=MemoryType.FACT,
            tags=["a", "b"],
            importance=0.9,
            source="cli",
            project="myapp",
            metadata={"key": "val"},
            score=0.75,
            id=42,
        )
        assert m.type == MemoryType.FACT
        assert m.importance == 0.9
        assert m.metadata["key"] == "val"

    def test_memory_type_values(self):
        assert MemoryType.FACT.value == "fact"
        assert MemoryType.PREFERENCE.value == "preference"
        assert MemoryType.DECISION.value == "decision"
        assert MemoryType.PROCEDURAL.value == "procedural"
        assert MemoryType.SEMANTIC.value == "semantic"


# ═══════════════════════════════════════════════════════════════════════
# Score helper tests
# ═══════════════════════════════════════════════════════════════════════

class TestScoreHelpers:
    def test_time_decay_recent(self):
        now = datetime.now(timezone.utc).isoformat()
        score = _time_decay(now, 168.0)
        assert score > 0.9

    def test_time_decay_old(self):
        old = "2020-01-01T00:00:00+00:00"
        score = _time_decay(old, 168.0)
        assert score < 0.01

    def test_time_decay_invalid(self):
        assert _time_decay("not-a-date", 168.0) == 0.0

    def test_time_decay_none(self):
        assert _time_decay(None, 168.0) == 0.0  # type: ignore[arg-type]

    def test_time_decay_no_tz(self):
        score = _time_decay("2025-01-01T00:00:00", 168.0)
        assert 0.0 <= score <= 1.0

    def test_access_score_zero(self):
        assert _access_score(0) == 0.0

    def test_access_score_increases(self):
        assert _access_score(10) > _access_score(1)
        assert _access_score(100) > _access_score(10)

    def test_access_score_capped(self):
        assert _access_score(9999) <= 1.0


# ═══════════════════════════════════════════════════════════════════════
# Store CRUD tests
# ═══════════════════════════════════════════════════════════════════════

class TestStoreBasics:
    def test_init_memory(self):
        store = SignetStore(":memory:")
        assert store.count() == 0

    def test_context_manager(self):
        with SignetStore(":memory:") as s:
            s.store("test")
            assert s.count() == 1

    def test_store_returns_memory_with_id(self, store):
        mem = store.store("hello world")
        assert mem.id is not None
        assert mem.content == "hello world"
        assert mem.created_at is not None

    def test_store_with_all_params(self, store):
        mem = store.store(
            "complex memory",
            type="fact",
            tags=["db", "sql"],
            importance=0.9,
            source="user-input",
            project="acme",
            metadata={"env": "prod"},
        )
        assert mem.type == MemoryType.FACT
        assert mem.tags == ["db", "sql"]
        assert mem.importance == 0.9
        assert mem.source == "user-input"
        assert mem.project == "acme"

    def test_store_importance_clamped(self, store):
        mem = store.store("clamp test", importance=2.0)
        assert mem.importance == 1.0
        mem2 = store.store("clamp low", importance=-1.0)
        assert mem2.importance == 0.0

    def test_store_string_type(self, store):
        mem = store.store("test", type="preference")
        assert mem.type == MemoryType.PREFERENCE

    def test_count(self, store):
        assert store.count() == 0
        store.store("a")
        store.store("b")
        assert store.count() == 2


# ═══════════════════════════════════════════════════════════════════════
# Get / Update / Delete
# ═══════════════════════════════════════════════════════════════════════

class TestGetUpdateDelete:
    def test_get_existing(self, store):
        mem = store.store("find me")
        fetched = store.get(mem.id)  # type: ignore[arg-type]
        assert fetched is not None
        assert fetched.content == "find me"
        assert fetched.id == mem.id

    def test_get_nonexistent(self, store):
        assert store.get(9999) is None

    def test_update_content(self, store):
        mem = store.store("original")
        updated = store.update(mem.id, content="changed")  # type: ignore[arg-type]
        assert updated is not None
        assert updated.content == "changed"
        assert updated.updated_at != mem.created_at

    def test_update_tags(self, store):
        mem = store.store("test", tags=["old"])
        updated = store.update(mem.id, tags=["new", "fresh"])  # type: ignore[arg-type]
        assert updated is not None
        assert updated.tags == ["new", "fresh"]

    def test_update_importance(self, store):
        mem = store.store("test")
        updated = store.update(mem.id, importance=1.0)  # type: ignore[arg-type]
        assert updated is not None
        assert updated.importance == 1.0

    def test_update_nonexistent(self, store):
        assert store.update(9999, content="ghost") is None

    def test_delete_existing(self, store):
        mem = store.store("bye")
        assert store.count() == 1
        assert store.delete(mem.id) is True  # type: ignore[arg-type]
        assert store.count() == 0

    def test_delete_nonexistent(self, store):
        assert store.delete(9999) is False


# ═══════════════════════════════════════════════════════════════════════
# Search tests
# ═══════════════════════════════════════════════════════════════════════

class TestSearch:
    def test_basic_search(self, populated_store):
        results = populated_store.search("dark mode")
        assert len(results) > 0
        assert any("dark" in r.content.lower() for r in results)
        assert all(r.score > 0 for r in results)

    def test_search_no_results(self, store):
        results = store.search("xyznonexistent")
        assert results == []

    def test_search_type_filter(self, populated_store):
        results = populated_store.search("database", type="fact")
        assert all(r.type == MemoryType.FACT for r in results)

    def test_search_tag_filter(self, populated_store):
        results = populated_store.search("deploy", tags=["deploy"])
        assert len(results) > 0
        # All should have the 'deploy' tag (set-based since stored as JSON)
        for r in results:
            assert "deploy" in r.tags

    def test_search_multiple_tags(self, populated_store):
        results = populated_store.search("database", tags=["database", "deploy"])
        assert len(results) > 0

    def test_search_project_filter(self, store):
        store.store("thing", project="alpha")
        store.store("other thing", project="beta")
        results = store.search("thing", project="alpha")
        assert all(r.project == "alpha" for r in results)

    def test_search_limit(self, populated_store):
        results = populated_store.search("the", limit=2)
        assert len(results) <= 2

    def test_search_updates_access_count(self, populated_store):
        mem = populated_store.store("unique search target")
        before = populated_store.get(mem.id)
        assert before is not None
        count_before = before.access_count
        populated_store.search("unique search target")
        after = populated_store.get(mem.id)
        assert after is not None
        assert after.access_count > count_before

    def test_search_memory_type_enum(self, populated_store):
        results = populated_store.search("dark", type=MemoryType.PREFERENCE)
        assert all(r.type == MemoryType.PREFERENCE for r in results)

    def test_search_result_ordering(self, populated_store):
        results = populated_store.search("dark mode")
        if len(results) > 1:
            # Results should be ordered by score descending (from SQL ORDER BY rank)
            scores = [r.score for r in results]
            for i in range(len(scores) - 1):
                assert scores[i] >= scores[i + 1]


# ═══════════════════════════════════════════════════════════════════════
# Consolidate tests
# ═══════════════════════════════════════════════════════════════════════

class TestConsolidate:
    def test_consolidate_basic(self, store):
        m1 = store.store("memory one", tags=["a"])
        m2 = store.store("memory two", tags=["b"])
        result = store.consolidate([m1.id, m2.id], content="merged")  # type: ignore[list-item]
        assert result is not None
        assert result.content == "merged"
        assert "a" in result.tags
        assert "b" in result.tags
        assert store.count() == 1

    def test_consolidate_auto_content(self, store):
        m1 = store.store("keep this", tags=["x"])
        m2 = store.store("drop this", tags=["y"])
        result = store.consolidate([m1.id, m2.id])  # type: ignore[list-item]
        assert result is not None
        assert result.content == "keep this"
        assert store.count() == 1

    def test_consolidate_empty_list(self, store):
        assert store.consolidate([]) is None

    def test_consolidate_nonexistent(self, store):
        assert store.consolidate([9999]) is None

    def test_consolidate_importance_averaged(self, store):
        m1 = store.store("a", importance=0.2)
        m2 = store.store("b", importance=0.8)
        result = store.consolidate([m1.id, m2.id])  # type: ignore[list-item]
        assert result is not None
        assert abs(result.importance - 0.5) < 1e-9

    def test_consolidate_metadata_merged(self, store):
        m1 = store.store("a", metadata={"x": 1})
        m2 = store.store("b", metadata={"y": 2})
        result = store.consolidate([m1.id, m2.id])  # type: ignore[list-item]
        assert result is not None
        assert result.metadata == {"x": 1, "y": 2}

    def test_consolidate_custom_tags(self, store):
        m1 = store.store("a", tags=["x", "y"])
        m2 = store.store("b", tags=["z"])
        result = store.consolidate([m1.id, m2.id], tags=["custom"])  # type: ignore[list-item]
        assert result is not None
        assert result.tags == ["custom"]


# ═══════════════════════════════════════════════════════════════════════
# list_all tests
# ═══════════════════════════════════════════════════════════════════════

class TestListAll:
    def test_list_all(self, populated_store):
        results = populated_store.list_all()
        assert len(results) == 7

    def test_list_all_type_filter(self, populated_store):
        results = populated_store.list_all(type="preference")
        assert all(r.type == MemoryType.PREFERENCE for r in results)

    def test_list_all_project_filter(self, store):
        store.store("a", project="x")
        store.store("b", project="y")
        store.store("c", project="x")
        results = store.list_all(project="x")
        assert len(results) == 2

    def test_list_all_limit(self, populated_store):
        results = populated_store.list_all(limit=3)
        assert len(results) == 3

    def test_list_all_empty(self, store):
        assert store.list_all() == []

    def test_list_all_ordered_desc(self, populated_store):
        results = populated_store.list_all()
        ids = [r.id for r in results]
        assert ids == sorted(ids, reverse=True)


# ═══════════════════════════════════════════════════════════════════════
# Edge cases and integration tests
# ═══════════════════════════════════════════════════════════════════════

class TestEdgeCases:
    def test_empty_content(self, store):
        mem = store.store("")
        assert mem.content == ""

    def test_unicode_content(self, store):
        mem = store.store("日本語テスト 🎌")
        assert mem.content == "日本語テスト 🎌"

    def test_fts5_special_chars(self, store):
        mem = store.store('Test with "quotes" and (parens)')
        results = store.store("search")
        assert results is not None

    def test_large_number_of_memories(self, store):
        for i in range(100):
            store.store(f"memory number {i} with some text content", tags=[f"tag-{i % 10}"])
        assert store.count() == 100
        results = store.search("memory number 42")
        assert len(results) > 0

    def test_close_and_reopen_file(self, tmp_path):
        db_path = str(tmp_path / "test.db")
        s1 = SignetStore(db_path)
        s1.store("persisted")
        s1.close()
        s2 = SignetStore(db_path)
        assert s2.count() == 1
        fetched = s2.get(1)
        assert fetched is not None
        assert fetched.content == "persisted"
        s2.close()

    def test_persistence_across_connections(self, tmp_path):
        db_path = str(tmp_path / "persist.db")
        with SignetStore(db_path) as s:
            s.store("hello", tags=["greeting"])
        with SignetStore(db_path) as s:
            results = s.search("hello", tags=["greeting"])
            assert len(results) == 1

    def test_update_string_type(self, store):
        mem = store.store("test", type="fact")
        updated = store.update(mem.id, type="preference")  # type: ignore[arg-type]
        assert updated is not None
        assert updated.type == MemoryType.PREFERENCE

    def test_search_with_no_matches_returns_empty(self, store):
        store.store("apple banana cherry")
        results = store.search("xyznonexistent query")
        assert results == []

    def test_consolidate_then_search(self, store):
        m1 = store.store("Python is great for scripting", tags=["python"])
        m2 = store.store("Python has great libraries", tags=["python", "libs"])
        store.consolidate([m1.id, m2.id], content="Python is great")  # type: ignore[list-item]
        results = store.search("Python")
        assert len(results) == 1
        assert results[0].content == "Python is great"

    def test_delete_then_search(self, store):
        mem = store.store("will be deleted")
        store.delete(mem.id)  # type: ignore[arg-type]
        results = store.store("deleted content test")
        # The deleted one shouldn't appear in searches
        results_search = store.search("deleted")
        # May match "deleted content test" but not "will be deleted"
        contents = [r.content for r in results_search]
        assert "will be deleted" not in contents

    def test_importance_weight_zero(self):
        """Search works when importance weight is 0."""
        config = SignetConfig(bm25_weights={"text": 0.7, "importance": 0.0, "recency": 0.3, "access": 0.0})
        store = SignetStore(":memory:", config=config)
        store.store("test content", importance=0.9)
        results = store.search("test")
        assert len(results) > 0

    def test_recency_decay_hours_custom(self):
        config = SignetConfig(importance_decay_hours=1.0)
        assert config.importance_decay_hours == 1.0
