# syntax=docker/dockerfile:1

FROM rust:1.89-bookworm AS builder
WORKDIR /src

# Cache dependency layer first if Cargo.lock exists, then copy workspace
COPY Cargo.toml ./
COPY crates/miniai/Cargo.toml crates/miniai/Cargo.toml
COPY crates/miniai-cli/Cargo.toml crates/miniai-cli/Cargo.toml
COPY crates/miniai-server/Cargo.toml crates/miniai-server/Cargo.toml
COPY crates/miniai-ffi/Cargo.toml crates/miniai-ffi/Cargo.toml
COPY crates ./crates

RUN cargo build --release -p miniai-cli -p miniai-ffi

FROM debian:bookworm-slim AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 miniai \
    && mkdir -p /models \
    && chown miniai:miniai /models

COPY --from=builder /src/target/release/miniai /usr/local/bin/miniai
COPY --from=builder /src/target/release/libminiai.so /usr/local/lib/libminiai.so
COPY --from=builder /src/crates/miniai-ffi/include/miniai_ffi.h /usr/local/include/miniai_ffi.h
COPY web /usr/local/share/miniai/web
RUN ldconfig

ENV MINIAI_WEB_DIR=/usr/local/share/miniai/web

USER miniai
WORKDIR /models
EXPOSE 3141

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -fsS http://127.0.0.1:3141/health || exit 1

ENTRYPOINT ["miniai"]
CMD ["serve", "/models", "--host", "0.0.0.0", "--port", "3141"]
