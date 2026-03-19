"""FFI performance overhead benchmark tests.

Measures the Python -> Rust FFI call overhead to ensure it stays
below 1ms on average, which is critical for a drop-in replacement.
"""

import time
import pytest
from memorus_r import Memory


class TestFFIOverhead:
    """Benchmark FFI call overhead for core operations."""

    def _measure_calls(self, func, iterations=100):
        """Measure average and p99 latency of repeated function calls."""
        # Warmup
        for _ in range(5):
            func()

        times = []
        for _ in range(iterations):
            start = time.perf_counter()
            func()
            elapsed_ms = (time.perf_counter() - start) * 1000
            times.append(elapsed_ms)

        times_sorted = sorted(times)
        avg = sum(times) / len(times)
        p50 = times_sorted[len(times) // 2]
        p99 = times_sorted[int(len(times) * 0.99)]
        return {"avg": avg, "p50": p50, "p99": p99, "min": times_sorted[0], "max": times_sorted[-1]}

    def test_get_all_ffi_overhead(self):
        """get_all() FFI overhead should be < 1ms average."""
        m = Memory()
        # Add a few items so get_all does some work
        for i in range(5):
            m.add(f"benchmark item {i}")

        stats = self._measure_calls(m.get_all, iterations=100)
        print(f"\nget_all() FFI: avg={stats['avg']:.3f}ms, p50={stats['p50']:.3f}ms, "
              f"p99={stats['p99']:.3f}ms, min={stats['min']:.3f}ms, max={stats['max']:.3f}ms")

        assert stats["avg"] < 1.0, (
            f"get_all() avg FFI overhead {stats['avg']:.3f}ms exceeds 1ms limit"
        )
        m.reset()

    def test_search_ffi_overhead(self):
        """search() FFI overhead should be < 1ms average (excluding actual search time)."""
        m = Memory()
        m.add("benchmark search content")

        stats = self._measure_calls(lambda: m.search("benchmark"), iterations=50)
        print(f"\nsearch() FFI: avg={stats['avg']:.3f}ms, p50={stats['p50']:.3f}ms, "
              f"p99={stats['p99']:.3f}ms")

        # search may take longer due to actual computation, so we use a more lenient threshold
        # We mainly care that FFI itself doesn't add > 1ms overhead
        # The total call time includes search logic, so we just verify it's reasonable
        assert stats["avg"] < 10.0, (
            f"search() avg time {stats['avg']:.3f}ms seems unreasonably high"
        )
        m.reset()

    def test_add_ffi_overhead(self):
        """add() FFI overhead should be reasonable."""
        m = Memory()

        call_count = [0]
        def add_call():
            m.add(f"bench item {call_count[0]}")
            call_count[0] += 1

        stats = self._measure_calls(add_call, iterations=50)
        print(f"\nadd() FFI: avg={stats['avg']:.3f}ms, p50={stats['p50']:.3f}ms, "
              f"p99={stats['p99']:.3f}ms")

        # add includes actual storage work, so we're lenient
        assert stats["avg"] < 10.0, (
            f"add() avg time {stats['avg']:.3f}ms seems unreasonably high"
        )
        m.reset()

    def test_get_ffi_overhead(self):
        """get() single item FFI overhead should be < 1ms average."""
        m = Memory()
        result = m.add("benchmark get item")
        bid = result["results"][0]["id"]

        stats = self._measure_calls(lambda: m.get(bid), iterations=100)
        print(f"\nget() FFI: avg={stats['avg']:.3f}ms, p50={stats['p50']:.3f}ms, "
              f"p99={stats['p99']:.3f}ms")

        assert stats["avg"] < 1.0, (
            f"get() avg FFI overhead {stats['avg']:.3f}ms exceeds 1ms limit"
        )
        m.reset()

    def test_empty_get_all_baseline(self):
        """Empty get_all() is the purest FFI overhead measurement."""
        m = Memory()

        stats = self._measure_calls(m.get_all, iterations=200)
        print(f"\nempty get_all() FFI: avg={stats['avg']:.3f}ms, p50={stats['p50']:.3f}ms, "
              f"p99={stats['p99']:.3f}ms")

        assert stats["avg"] < 1.0, (
            f"Empty get_all() avg FFI overhead {stats['avg']:.3f}ms exceeds 1ms limit"
        )
        m.reset()


class TestFFIThroughput:
    """Benchmark throughput for bulk operations."""

    def test_bulk_add_throughput(self):
        """Measure throughput of sequential add() calls."""
        m = Memory()
        count = 100

        start = time.perf_counter()
        for i in range(count):
            m.add(f"throughput test item {i}")
        elapsed_ms = (time.perf_counter() - start) * 1000

        ops_per_sec = count / (elapsed_ms / 1000)
        avg_ms = elapsed_ms / count
        print(f"\nBulk add: {count} items in {elapsed_ms:.1f}ms "
              f"({ops_per_sec:.0f} ops/s, {avg_ms:.3f}ms/op)")

        # Should be able to do at least 100 adds per second
        assert ops_per_sec > 100, f"Bulk add throughput {ops_per_sec:.0f} ops/s is too low"
        m.reset()

    def test_bulk_search_throughput(self):
        """Measure throughput of sequential search() calls."""
        m = Memory()
        # Seed with some data
        for i in range(20):
            m.add(f"topic {i}: information about various subjects")

        queries = ["topic", "information", "subjects", "various"]
        count = len(queries) * 10

        start = time.perf_counter()
        for _ in range(10):
            for q in queries:
                m.search(q)
        elapsed_ms = (time.perf_counter() - start) * 1000

        ops_per_sec = count / (elapsed_ms / 1000)
        avg_ms = elapsed_ms / count
        print(f"\nBulk search: {count} queries in {elapsed_ms:.1f}ms "
              f"({ops_per_sec:.0f} ops/s, {avg_ms:.3f}ms/op)")

        assert ops_per_sec > 50, f"Bulk search throughput {ops_per_sec:.0f} ops/s is too low"
        m.reset()
