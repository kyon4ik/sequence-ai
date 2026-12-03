FROM rust:1.99.1-bookworm AS build
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
RUN cargo build --release --locked -p sequence-server

FROM debian:bookworm-slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /src/target/release/sequence-server /usr/local/bin/sequence-server
USER 65532:65532
ENTRYPOINT ["sequence-server"]
CMD ["--config", "/config/server.json"]
