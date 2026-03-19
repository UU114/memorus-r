"""Asynchronous AsyncMemory API compatibility tests.

Validates that memorus-r's AsyncMemory class works correctly
with Python's asyncio, matching the behavior of the sync Memory class.
"""

import asyncio
import pytest
import pytest_asyncio
from memorus_r import AsyncMemory


@pytest_asyncio.fixture
async def amemory():
    """Provide a fresh AsyncMemory instance, reset after each test."""
    m = AsyncMemory()
    yield m
    await m.reset()


class TestAsyncMemoryAdd:
    """Tests for AsyncMemory.add() behavior."""

    @pytest.mark.asyncio
    async def test_add_returns_dict(self, amemory):
        """add() should return a dict with 'results' key."""
        result = await amemory.add("async test content")
        assert isinstance(result, dict)
        assert "results" in result

    @pytest.mark.asyncio
    async def test_add_result_structure(self, amemory):
        """add() result should contain id, memory, and event fields."""
        result = await amemory.add("async hello")
        entry = result["results"][0]
        assert "id" in entry
        assert "memory" in entry
        assert entry["event"] == "ADD"

    @pytest.mark.asyncio
    async def test_add_with_metadata(self, amemory):
        """add() should accept optional metadata dict."""
        result = await amemory.add("tagged async", {
            "user_id": "async-user",
            "tags": ["async-tag"],
        })
        assert isinstance(result, dict)
        bid = result["results"][0]["id"]
        assert bid


class TestAsyncMemorySearch:
    """Tests for AsyncMemory.search() behavior."""

    @pytest.mark.asyncio
    async def test_search_returns_list(self, amemory):
        """search() should return a list."""
        await amemory.add("async ownership pattern")
        results = await amemory.search("ownership")
        assert isinstance(results, list)
        assert len(results) > 0

    @pytest.mark.asyncio
    async def test_search_result_has_score(self, amemory):
        """Each search result should have a score field."""
        await amemory.add("async concurrency model")
        results = await amemory.search("concurrency")
        assert len(results) > 0
        assert "score" in results[0]
        assert isinstance(results[0]["score"], float)

    @pytest.mark.asyncio
    async def test_search_empty_store(self, amemory):
        """search() on empty store should return empty list."""
        results = await amemory.search("nothing")
        assert results == []


class TestAsyncMemoryGet:
    """Tests for AsyncMemory.get() behavior."""

    @pytest.mark.asyncio
    async def test_get_existing(self, amemory):
        """get() with valid id should return the stored item."""
        result = await amemory.add("async get test")
        bid = result["results"][0]["id"]
        item = await amemory.get(bid)
        assert isinstance(item, dict)
        assert item["content"] == "async get test"

    @pytest.mark.asyncio
    async def test_get_nonexistent_raises(self, amemory):
        """get() with invalid id should raise RuntimeError."""
        with pytest.raises(RuntimeError):
            await amemory.get("nonexistent-async-id")


class TestAsyncMemoryGetAll:
    """Tests for AsyncMemory.get_all() behavior."""

    @pytest.mark.asyncio
    async def test_get_all_returns_list(self, amemory):
        """get_all() should return a list of dicts."""
        await amemory.add("async item 1")
        await amemory.add("async item 2")
        items = await amemory.get_all()
        assert isinstance(items, list)
        assert len(items) == 2

    @pytest.mark.asyncio
    async def test_get_all_empty(self, amemory):
        """get_all() on empty store should return empty list."""
        items = await amemory.get_all()
        assert items == []


class TestAsyncMemoryUpdate:
    """Tests for AsyncMemory.update() behavior."""

    @pytest.mark.asyncio
    async def test_update_changes_content(self, amemory):
        """update() should modify the stored content."""
        result = await amemory.add("async original")
        bid = result["results"][0]["id"]
        await amemory.update(bid, "async updated")
        item = await amemory.get(bid)
        assert item["content"] == "async updated"


class TestAsyncMemoryDelete:
    """Tests for AsyncMemory.delete() behavior."""

    @pytest.mark.asyncio
    async def test_delete_removes_item(self, amemory):
        """delete() should remove the item from the store."""
        result = await amemory.add("async to delete")
        bid = result["results"][0]["id"]
        await amemory.delete(bid)
        with pytest.raises(RuntimeError):
            await amemory.get(bid)

    @pytest.mark.asyncio
    async def test_delete_does_not_affect_others(self, amemory):
        """delete() should only remove the targeted item."""
        r1 = await amemory.add("async keep")
        r2 = await amemory.add("async remove")
        await amemory.delete(r2["results"][0]["id"])
        remaining = await amemory.get_all()
        assert len(remaining) == 1
        assert remaining[0]["content"] == "async keep"


class TestAsyncMemoryDeleteAll:
    """Tests for AsyncMemory.delete_all() behavior."""

    @pytest.mark.asyncio
    async def test_delete_all_clears_store(self, amemory):
        """delete_all() should remove all items."""
        await amemory.add("async a")
        await amemory.add("async b")
        await amemory.delete_all()
        items = await amemory.get_all()
        assert len(items) == 0


class TestAsyncMemoryHistory:
    """Tests for AsyncMemory.history() behavior."""

    @pytest.mark.asyncio
    async def test_history_tracks_changes(self, amemory):
        """history() should track ADD and UPDATE events."""
        result = await amemory.add("async v1")
        bid = result["results"][0]["id"]
        await amemory.update(bid, "async v2")
        h = await amemory.history(bid)
        assert isinstance(h, list)
        assert len(h) >= 2
        events = [entry["event"] for entry in h]
        assert "ADD" in events
        assert "UPDATE" in events


class TestAsyncMemoryReset:
    """Tests for AsyncMemory.reset() behavior."""

    @pytest.mark.asyncio
    async def test_reset_clears_all(self, amemory):
        """reset() should clear all stored items."""
        await amemory.add("async will be reset")
        await amemory.reset()
        items = await amemory.get_all()
        assert len(items) == 0

    @pytest.mark.asyncio
    async def test_reset_allows_reuse(self, amemory):
        """After reset(), the instance should still be usable."""
        await amemory.add("before async reset")
        await amemory.reset()
        await amemory.add("after async reset")
        items = await amemory.get_all()
        assert len(items) == 1
        assert items[0]["content"] == "after async reset"


class TestAsyncConcurrency:
    """Tests for concurrent async operations."""

    @pytest.mark.asyncio
    async def test_concurrent_adds(self, amemory):
        """Multiple concurrent add() calls should all succeed."""
        tasks = [
            amemory.add(f"concurrent item {i}")
            for i in range(5)
        ]
        results = await asyncio.gather(*tasks)
        assert len(results) == 5
        assert all(isinstance(r, dict) for r in results)

        items = await amemory.get_all()
        assert len(items) == 5

    @pytest.mark.asyncio
    async def test_concurrent_searches(self, amemory):
        """Multiple concurrent search() calls should all succeed."""
        await amemory.add("Rust type system")
        await amemory.add("Python dynamic typing")
        await amemory.add("Go interfaces")

        tasks = [
            amemory.search("type"),
            amemory.search("dynamic"),
            amemory.search("interface"),
        ]
        results = await asyncio.gather(*tasks)
        assert len(results) == 3
        assert all(isinstance(r, list) for r in results)

    @pytest.mark.asyncio
    async def test_add_then_search_concurrent(self, amemory):
        """Add items, then run concurrent searches."""
        for topic in ["algorithms", "databases", "networking"]:
            await amemory.add(f"Computer science topic: {topic}")

        tasks = [amemory.search(q) for q in ["algorithms", "databases"]]
        results = await asyncio.gather(*tasks)
        for r in results:
            assert isinstance(r, list)
            assert len(r) > 0
