FROM ghcr.io/astral-sh/uv:0.13.9 AS uv
FROM python:3.12-slim
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
COPY src src
COPY benchmarks/demo.yaml benchmarks/demo.yaml
COPY benchmarks/grpc-demo.yaml benchmarks/grpc-demo.yaml
RUN uv sync --locked --no-dev
ENTRYPOINT ["/app/.venv/bin/orchestrator"]
