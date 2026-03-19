#!/bin/bash
# Check that all Cargo.toml and package.json files have the same version
set -euo pipefail

VERSION=$(grep '^version' memorus-core/Cargo.toml | head -1 | sed 's/.*= "//;s/"//')
echo "Expected version: $VERSION"

FAILED=0

# Check all crate Cargo.toml files
for f in */Cargo.toml; do
  V=$(grep '^version' "$f" | head -1 | sed 's/.*= "//;s/"//')
  # Skip crates that use workspace version inheritance
  if grep -q 'version.workspace' "$f"; then
    continue
  fi
  if [ "$V" != "$VERSION" ]; then
    echo "MISMATCH: $f has version $V"
    FAILED=1
  fi
done

# Check workspace Cargo.toml
if [ -f Cargo.toml ]; then
  WS_V=$(grep '^version' Cargo.toml | head -1 | sed 's/.*= "//;s/"//')
  if [ "$WS_V" != "$VERSION" ]; then
    echo "MISMATCH: Cargo.toml (workspace) has version $WS_V"
    FAILED=1
  fi
fi

# Check node package.json if it exists
if [ -f memorus-bindings-node/package.json ]; then
  NODE_V=$(python3 -c "import json; print(json.load(open('memorus-bindings-node/package.json'))['version'])")
  if [ "$NODE_V" != "$VERSION" ]; then
    echo "MISMATCH: memorus-bindings-node/package.json has version $NODE_V"
    FAILED=1
  fi
fi

# Check python pyproject.toml if it exists
if [ -f memorus-bindings-python/pyproject.toml ]; then
  PY_V=$(grep '^version' memorus-bindings-python/pyproject.toml | head -1 | sed 's/.*= "//;s/"//')
  if [ "$PY_V" != "$VERSION" ]; then
    echo "MISMATCH: memorus-bindings-python/pyproject.toml has version $PY_V"
    FAILED=1
  fi
fi

if [ "$FAILED" -eq 0 ]; then
  echo "All versions consistent: $VERSION"
else
  echo "Version mismatches detected!"
fi

exit $FAILED
