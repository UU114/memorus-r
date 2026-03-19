"""Shared fixtures for memorus-r Python binding compatibility tests."""

import pytest
from memorus_r import Memory, AsyncMemory


@pytest.fixture
def memory():
    """Provide a fresh Memory instance, reset after each test."""
    m = Memory()
    yield m
    m.reset()


@pytest.fixture
def async_memory():
    """Provide a fresh AsyncMemory instance for async tests."""
    m = AsyncMemory()
    yield m
    # Caller must handle async cleanup (await m.reset()) inside the test
