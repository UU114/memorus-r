"""Synchronous Memory API compatibility tests.

Validates that memorus-r's Memory class is a drop-in replacement
for the Python memorus Memory class.
"""

import pytest
from memorus_r import Memory


class TestMemoryAdd:
    """Tests for Memory.add() behavior."""

    def test_add_returns_dict(self, memory):
        """add() should return a dict with 'results' key."""
        result = memory.add("test content")
        assert isinstance(result, dict)
        assert "results" in result

    def test_add_result_structure(self, memory):
        """add() result should contain id, memory, and event fields."""
        result = memory.add("hello world")
        results = result["results"]
        assert isinstance(results, list)
        assert len(results) == 1
        entry = results[0]
        assert "id" in entry
        assert "memory" in entry
        assert "event" in entry
        assert entry["event"] == "ADD"
        assert entry["memory"] == "hello world"

    def test_add_with_metadata(self, memory):
        """add() should accept optional metadata dict."""
        result = memory.add("tagged content", {
            "user_id": "test-user",
            "tags": ["alpha", "beta"],
        })
        assert isinstance(result, dict)
        assert "results" in result
        bid = result["results"][0]["id"]
        assert bid  # non-empty id

    def test_add_multiple_items(self, memory):
        """Multiple add() calls should accumulate entries."""
        memory.add("first item")
        memory.add("second item")
        memory.add("third item")
        all_items = memory.get_all()
        assert len(all_items) == 3


class TestMemorySearch:
    """Tests for Memory.search() behavior."""

    def test_search_returns_list(self, memory):
        """search() should return a list."""
        memory.add("Rust ownership model prevents data races")
        results = memory.search("ownership")
        assert isinstance(results, list)

    def test_search_finds_relevant_content(self, memory):
        """search() should return matching entries."""
        memory.add("Rust ownership model prevents data races")
        memory.add("Python uses garbage collection")
        results = memory.search("ownership")
        assert len(results) > 0

    def test_search_result_structure(self, memory):
        """Each search result should have id, memory, score, metadata."""
        memory.add("concurrency in Rust is safe by default")
        results = memory.search("concurrency")
        assert len(results) > 0
        entry = results[0]
        assert "id" in entry
        assert "memory" in entry
        assert "score" in entry
        assert "metadata" in entry
        assert isinstance(entry["score"], float)

    def test_search_score_is_normalized(self, memory):
        """Search scores should be between 0.0 and 1.0."""
        memory.add("machine learning fundamentals")
        results = memory.search("machine learning")
        for r in results:
            assert 0.0 <= r["score"] <= 1.0

    def test_search_empty_store(self, memory):
        """search() on empty store should return empty list."""
        results = memory.search("anything")
        assert isinstance(results, list)
        assert len(results) == 0

    def test_search_with_config(self, memory):
        """search() should accept optional config parameter."""
        memory.add("test content for config search")
        results = memory.search("test", {"user_id": "u1"})
        assert isinstance(results, list)


class TestMemoryGet:
    """Tests for Memory.get() behavior."""

    def test_get_existing_item(self, memory):
        """get() with valid id should return a dict."""
        result = memory.add("retrievable content")
        bid = result["results"][0]["id"]
        item = memory.get(bid)
        assert isinstance(item, dict)
        assert "content" in item
        assert item["content"] == "retrievable content"

    def test_get_returns_full_metadata(self, memory):
        """get() should return all BulletMetadata fields."""
        result = memory.add("full metadata test")
        bid = result["results"][0]["id"]
        item = memory.get(bid)
        # Verify key fields exist
        expected_keys = [
            "id", "content", "hash", "section", "knowledge_type",
            "created_at", "updated_at", "schema_version",
        ]
        for key in expected_keys:
            assert key in item, f"Missing key: {key}"

    def test_get_nonexistent_raises(self, memory):
        """get() with invalid id should raise RuntimeError."""
        with pytest.raises(RuntimeError):
            memory.get("nonexistent-id-12345")


class TestMemoryGetAll:
    """Tests for Memory.get_all() behavior."""

    def test_get_all_returns_list(self, memory):
        """get_all() should return a list."""
        result = memory.get_all()
        assert isinstance(result, list)

    def test_get_all_empty_store(self, memory):
        """get_all() on empty store should return empty list."""
        result = memory.get_all()
        assert len(result) == 0

    def test_get_all_with_entries(self, memory):
        """get_all() should return all stored items."""
        memory.add("item one")
        memory.add("item two")
        all_items = memory.get_all()
        assert len(all_items) == 2
        assert all(isinstance(item, dict) for item in all_items)

    def test_get_all_item_has_content(self, memory):
        """Each item from get_all() should have 'content' field."""
        memory.add("content check")
        items = memory.get_all()
        assert len(items) == 1
        assert "content" in items[0]
        assert items[0]["content"] == "content check"


class TestMemoryUpdate:
    """Tests for Memory.update() behavior."""

    def test_update_changes_content(self, memory):
        """update() should modify the stored content."""
        result = memory.add("original text")
        bid = result["results"][0]["id"]
        memory.update(bid, "updated text")
        item = memory.get(bid)
        assert item["content"] == "updated text"

    def test_update_preserves_id(self, memory):
        """update() should not change the item's logical id."""
        result = memory.add("before update")
        bid = result["results"][0]["id"]
        memory.update(bid, "after update")
        # Should still be retrievable with same id
        item = memory.get(bid)
        assert item is not None


class TestMemoryDelete:
    """Tests for Memory.delete() behavior."""

    def test_delete_removes_item(self, memory):
        """delete() should remove the item from the store."""
        result = memory.add("to be deleted")
        bid = result["results"][0]["id"]
        memory.delete(bid)
        all_items = memory.get_all()
        contents = [item["content"] for item in all_items]
        assert "to be deleted" not in contents

    def test_delete_then_get_raises(self, memory):
        """get() after delete() should raise RuntimeError."""
        result = memory.add("ephemeral content")
        bid = result["results"][0]["id"]
        memory.delete(bid)
        with pytest.raises(RuntimeError):
            memory.get(bid)

    def test_delete_does_not_affect_others(self, memory):
        """delete() should only remove the targeted item."""
        r1 = memory.add("keep this")
        r2 = memory.add("delete this")
        bid_keep = r1["results"][0]["id"]
        bid_del = r2["results"][0]["id"]
        memory.delete(bid_del)
        remaining = memory.get_all()
        assert len(remaining) == 1
        assert remaining[0]["content"] == "keep this"


class TestMemoryDeleteAll:
    """Tests for Memory.delete_all() behavior."""

    def test_delete_all_clears_store(self, memory):
        """delete_all() should remove all items."""
        memory.add("alpha")
        memory.add("beta")
        memory.add("gamma")
        assert len(memory.get_all()) == 3
        memory.delete_all()
        assert len(memory.get_all()) == 0

    def test_delete_all_on_empty_store(self, memory):
        """delete_all() on empty store should not raise."""
        memory.delete_all()  # Should not raise
        assert len(memory.get_all()) == 0


class TestMemoryHistory:
    """Tests for Memory.history() behavior."""

    def test_history_after_add(self, memory):
        """history() should show ADD event after initial add."""
        result = memory.add("version one")
        bid = result["results"][0]["id"]
        h = memory.history(bid)
        assert isinstance(h, list)
        assert len(h) >= 1
        assert h[0]["event"] == "ADD"

    def test_history_after_update(self, memory):
        """history() should show both ADD and UPDATE events."""
        result = memory.add("v1")
        bid = result["results"][0]["id"]
        memory.update(bid, "v2")
        h = memory.history(bid)
        assert len(h) >= 2
        events = [entry["event"] for entry in h]
        assert "ADD" in events
        assert "UPDATE" in events

    def test_history_contains_old_and_new_memory(self, memory):
        """History entries should track old and new content."""
        result = memory.add("original")
        bid = result["results"][0]["id"]
        memory.update(bid, "modified")
        h = memory.history(bid)
        # Find the UPDATE entry
        update_entry = [e for e in h if e["event"] == "UPDATE"][0]
        assert update_entry["old_memory"] == "original"
        assert update_entry["new_memory"] == "modified"


class TestMemoryReset:
    """Tests for Memory.reset() behavior."""

    def test_reset_clears_all(self, memory):
        """reset() should clear all stored items."""
        memory.add("will be reset")
        memory.add("also will be reset")
        memory.reset()
        assert len(memory.get_all()) == 0

    def test_reset_allows_reuse(self, memory):
        """After reset(), the Memory instance should still be usable."""
        memory.add("before reset")
        memory.reset()
        memory.add("after reset")
        items = memory.get_all()
        assert len(items) == 1
        assert items[0]["content"] == "after reset"


class TestMemoryEndToEnd:
    """End-to-end workflow tests mimicking real usage."""

    def test_add_search_get_workflow(self, memory):
        """Full workflow: add -> search -> get."""
        result = memory.add("Rust's borrow checker ensures memory safety")
        bid = result["results"][0]["id"]

        results = memory.search("borrow checker")
        assert len(results) > 0
        assert any("borrow" in r["memory"].lower() for r in results)

        item = memory.get(bid)
        assert "borrow checker" in item["content"].lower()

    def test_add_update_search_workflow(self, memory):
        """Workflow: add -> update -> search finds updated content."""
        result = memory.add("initial content about lifetimes")
        bid = result["results"][0]["id"]
        memory.update(bid, "Rust lifetimes ensure references are always valid")

        results = memory.search("lifetimes")
        assert len(results) > 0

    def test_multiple_items_search_returns_all(self, memory):
        """Search should return results from a multi-item store."""
        memory.add("Python is a dynamic language")
        memory.add("Rust provides zero-cost abstractions and memory safety")
        memory.add("JavaScript runs in the browser")

        results = memory.search("memory safety")
        assert len(results) > 0
        # All results should have required fields
        for r in results:
            assert "id" in r
            assert "memory" in r
            assert "score" in r
