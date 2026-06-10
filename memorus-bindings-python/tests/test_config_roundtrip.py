"""Round-trip test: Python-era flat dict -> Rust engine config.

Proves a flat Python-era config dict, translated by the Python shim, reaches
the engine config that the curator/decay engines are now constructed from
(config_bridge §4). Skipped when the compiled ``memorus_r`` extension is not
importable, matching the parity-test skip pattern.
"""

from __future__ import annotations

import json

import pytest

try:
    import memorus_r  # noqa: F401

    _RUST_AVAILABLE = True
    _RUST_SKIP_REASON = ""
except Exception as exc:  # pragma: no cover - exercised only without the wheel
    _RUST_AVAILABLE = False
    _RUST_SKIP_REASON = (
        f"memorus_r extension not importable ({exc!r}); "
        "build/install it to run the round-trip test"
    )

pytestmark = pytest.mark.skipif(not _RUST_AVAILABLE, reason=_RUST_SKIP_REASON)


def test_python_era_flat_dict_reaches_engine_config() -> None:
    from memorus.core._rust_backend import _translate_config

    flat = {
        "curator": {"similarity_threshold": 0.9},
        "decay": {"half_life_days": 45},
        "ace_enabled": True,
    }
    m = memorus_r.Memory(_translate_config(flat))
    cfg = json.loads(m.config_json())

    assert cfg["ace"]["enabled"] is True
    assert cfg["ace"]["curator"]["dedup_threshold"] == 0.9
    assert cfg["ace"]["decay"]["half_life"] == 45.0


def test_default_dict_uses_converged_defaults() -> None:
    from memorus.core._rust_backend import _translate_config

    m = memorus_r.Memory(_translate_config({}))
    cfg = json.loads(m.config_json())

    # Converged source-of-truth defaults flow through the translation.
    assert cfg["ace"]["enabled"] is True
    assert cfg["ace"]["curator"]["dedup_threshold"] == 0.9
    assert cfg["ace"]["retrieval"]["token_budget"] == 4096
    assert cfg["ace"]["retrieval"]["scope_boost"] == 1.5
