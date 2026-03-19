"""API signature verification tests.

Ensures that memorus-r exposes the same public API surface
as the Python memorus package, enabling drop-in replacement.
"""

import inspect
import pytest
from memorus_r import Memory, AsyncMemory


# All public methods that must exist on both Memory and AsyncMemory
EXPECTED_METHODS = [
    "add",
    "search",
    "get",
    "get_all",
    "update",
    "delete",
    "delete_all",
    "history",
    "reset",
]


class TestMemoryMethodsExist:
    """Verify that all expected methods exist on Memory."""

    @pytest.mark.parametrize("method_name", EXPECTED_METHODS)
    def test_memory_has_method(self, method_name):
        """Memory class should have the expected method."""
        assert hasattr(Memory, method_name), f"Memory missing method: {method_name}"

    @pytest.mark.parametrize("method_name", EXPECTED_METHODS)
    def test_memory_method_is_callable(self, method_name):
        """Each Memory method should be callable."""
        method = getattr(Memory, method_name)
        assert callable(method), f"Memory.{method_name} is not callable"


class TestAsyncMemoryMethodsExist:
    """Verify that all expected methods exist on AsyncMemory."""

    @pytest.mark.parametrize("method_name", EXPECTED_METHODS)
    def test_async_memory_has_method(self, method_name):
        """AsyncMemory class should have the expected method."""
        assert hasattr(AsyncMemory, method_name), (
            f"AsyncMemory missing method: {method_name}"
        )

    @pytest.mark.parametrize("method_name", EXPECTED_METHODS)
    def test_async_memory_method_is_callable(self, method_name):
        """Each AsyncMemory method should be callable."""
        method = getattr(AsyncMemory, method_name)
        assert callable(method), f"AsyncMemory.{method_name} is not callable"


class TestMemorySignatures:
    """Verify method signatures match the expected API contract."""

    def test_add_signature(self):
        """add(content, metadata=None) — content required, metadata optional."""
        sig = inspect.signature(Memory.add)
        params = list(sig.parameters.keys())
        # 'self' may or may not be present depending on how PyO3 exposes it
        non_self = [p for p in params if p != "self"]
        assert "content" in non_self
        assert "metadata" in non_self
        # metadata should have a default of None
        meta_param = sig.parameters["metadata"]
        assert meta_param.default is None

    def test_search_signature(self):
        """search(query, config=None) — query required, config optional."""
        sig = inspect.signature(Memory.search)
        params = list(sig.parameters.keys())
        non_self = [p for p in params if p != "self"]
        assert "query" in non_self
        assert "config" in non_self
        config_param = sig.parameters["config"]
        assert config_param.default is None

    def test_get_signature(self):
        """get(id) — id required."""
        sig = inspect.signature(Memory.get)
        params = list(sig.parameters.keys())
        non_self = [p for p in params if p != "self"]
        assert "id" in non_self

    def test_update_signature(self):
        """update(id, content) — both required."""
        sig = inspect.signature(Memory.update)
        params = list(sig.parameters.keys())
        non_self = [p for p in params if p != "self"]
        assert "id" in non_self
        assert "content" in non_self

    def test_delete_signature(self):
        """delete(id) — id required."""
        sig = inspect.signature(Memory.delete)
        params = list(sig.parameters.keys())
        non_self = [p for p in params if p != "self"]
        assert "id" in non_self

    def test_get_all_signature(self):
        """get_all() — no parameters."""
        sig = inspect.signature(Memory.get_all)
        params = list(sig.parameters.keys())
        non_self = [p for p in params if p != "self"]
        assert len(non_self) == 0

    def test_delete_all_signature(self):
        """delete_all() — no parameters."""
        sig = inspect.signature(Memory.delete_all)
        params = list(sig.parameters.keys())
        non_self = [p for p in params if p != "self"]
        assert len(non_self) == 0

    def test_history_signature(self):
        """history(id) — id required."""
        sig = inspect.signature(Memory.history)
        params = list(sig.parameters.keys())
        non_self = [p for p in params if p != "self"]
        assert "id" in non_self

    def test_reset_signature(self):
        """reset() — no parameters."""
        sig = inspect.signature(Memory.reset)
        params = list(sig.parameters.keys())
        non_self = [p for p in params if p != "self"]
        assert len(non_self) == 0


class TestAsyncMemorySignatures:
    """Verify AsyncMemory has the same method signatures as Memory."""

    @pytest.mark.parametrize("method_name", EXPECTED_METHODS)
    def test_async_signatures_match_sync(self, method_name):
        """AsyncMemory methods should have the same parameter names as Memory."""
        sync_sig = inspect.signature(getattr(Memory, method_name))
        async_sig = inspect.signature(getattr(AsyncMemory, method_name))

        sync_params = [p for p in sync_sig.parameters.keys() if p != "self"]
        async_params = [p for p in async_sig.parameters.keys() if p != "self"]
        assert sync_params == async_params, (
            f"{method_name}: sync params {sync_params} != async params {async_params}"
        )


class TestConstructor:
    """Verify Memory and AsyncMemory constructors."""

    def test_memory_default_constructor(self):
        """Memory() with no args should work."""
        m = Memory()
        assert m is not None

    def test_async_memory_default_constructor(self):
        """AsyncMemory() with no args should work."""
        m = AsyncMemory()
        assert m is not None


class TestReturnTypes:
    """Verify that API methods return the expected Python types."""

    def test_add_returns_dict(self):
        """add() should return dict."""
        m = Memory()
        result = m.add("type check")
        assert isinstance(result, dict)
        m.reset()

    def test_search_returns_list_of_dicts(self):
        """search() should return list[dict]."""
        m = Memory()
        m.add("type check search")
        results = m.search("type")
        assert isinstance(results, list)
        if results:
            assert isinstance(results[0], dict)
        m.reset()

    def test_get_returns_dict(self):
        """get() should return dict."""
        m = Memory()
        result = m.add("type check get")
        bid = result["results"][0]["id"]
        item = m.get(bid)
        assert isinstance(item, dict)
        m.reset()

    def test_get_all_returns_list_of_dicts(self):
        """get_all() should return list[dict]."""
        m = Memory()
        m.add("type check get_all")
        items = m.get_all()
        assert isinstance(items, list)
        if items:
            assert isinstance(items[0], dict)
        m.reset()

    def test_history_returns_list_of_dicts(self):
        """history() should return list[dict]."""
        m = Memory()
        result = m.add("type check history")
        bid = result["results"][0]["id"]
        h = m.history(bid)
        assert isinstance(h, list)
        if h:
            assert isinstance(h[0], dict)
        m.reset()
