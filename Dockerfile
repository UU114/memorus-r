# memorus-server — production REST/MCP/daemon for the Memorus Rust core.
# Pure Rust binary: SQLite bundled, rustls TLS, no Python/OpenSSL at runtime.

# ---- build stage ----------------------------------------------------------
FROM rust:1-slim-bookworm AS builder
WORKDIR /src
COPY . .
RUN cargo build -p memorus-server --release --quiet

# ---- runtime stage --------------------------------------------------------
FROM debian:bookworm-slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /src/target/release/memorus-server /usr/local/bin/memorus-server

# Run as nobody; /data is the PVC mount for sqlite + history + .ace state.
# WORKDIR /data keeps relative paths (.ace/, history.db fallback) on the volume.
# HOME=/data keeps daemon ipc/pid defaults (~/.memorus-r) on the volume too.
ENV HOME=/data
WORKDIR /data
USER 65534:65534

EXPOSE 8080

# Auth: server refuses to start on a non-loopback bind without an API key.
# Provide MEMORUS_API_KEY via env (clap reads it for --api-key).
ENTRYPOINT ["memorus-server"]
CMD ["serve", "--bind", "0.0.0.0", "--port", "8080", "--config", "/etc/memorus/config.toml"]
