FROM mcr.microsoft.com/devcontainers/rust:1-1.89-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    pkg-config \
    && rm -rf /var/lib/apt/lists/*

USER vscode
RUN rustup component add clippy rustfmt \
    && rustup target add wasm32-unknown-unknown
