# syntax=docker/dockerfile:1

# Admin UI web assets (TypeScript/SCSS -> admin_ui/dist, copied by build.mjs to go/adminui/dist), embedded into the binary by the Go build below.
FROM node:22-bookworm-slim AS admin_ui
WORKDIR /src/admin_ui
COPY admin_ui/package.json admin_ui/package-lock.json ./
RUN npm ci
COPY admin_ui/ ./
RUN mkdir -p /src/go/adminui && npm run build

# Pure-Go build (no CGO): the binary is static, so the build image and a minimal runtime image need no matching libc.
FROM golang:1.26-bookworm AS build
WORKDIR /src/go
COPY VERSION /src/VERSION
COPY go/go.mod go/go.sum ./
RUN go mod download
COPY go/ ./
COPY --from=admin_ui /src/go/adminui/dist ./adminui/dist
# The TypeScript/JavaScript/CSS parsers (esbuild, typescript-go) are not in git: it is generated here, and the builds pass -tags tsjs_css (see
# go/internal/memory/memory_code/typescript.go).
RUN go run ./internal/memory/memory_code/gen_esbuild
RUN go run ./internal/memory/memory_code/gen_tsgo
RUN CGO_ENABLED=0 go build -tags tsjs_css -trimpath -ldflags="-s -w -X github.com/deepblue-phoenix/gligabao/go/internal/sys/buildinfo.stamped=$(tr -d '[:space:]' < ../VERSION)" -o /out/gligabao ./cmd/gligabao
# The research agent binary (Linux x86-64: what a Modal container runs), baked into the Modal app by the ML sidecar's "deploy" action.
RUN GOOS=linux GOARCH=amd64 CGO_ENABLED=0 go build -tags tsjs_css -trimpath -ldflags="-s -w -X main.version=$(tr -d '[:space:]' < ../VERSION)" \
    -o /out/gligabao_agent_linux_amd64 ./cmd/gligabao_agent

FROM debian:bookworm-slim
ARG MONTY_VERSION=0.0.21
# The ML sidecar (Python, ml_sidecar/): the server starts it itself in training mode (docs/training/ml_sidecar.md), so it is in this image too, with
# its own venv (ml_sidecar/.venv, the interpreter the server looks for). Its requirements are installed first, for the layer cache.
COPY ml_sidecar/requirements_ml_sidecar.txt /app/ml_sidecar/requirements_ml_sidecar.txt
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates python3 python3-venv \
    && python3 -m venv /opt/monty \
    && /opt/monty/bin/pip install --no-cache-dir "pydantic-monty==${MONTY_VERSION}" \
    && python3 -m venv /app/ml_sidecar/.venv \
    && /app/ml_sidecar/.venv/bin/pip install --no-cache-dir -r /app/ml_sidecar/requirements_ml_sidecar.txt \
    && apt-get purge -y --auto-remove python3-venv \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 10001 --no-create-home gligabao && mkdir /data && chown gligabao /data
WORKDIR /app
COPY --from=build /out/gligabao /app/gligabao
# Config is read from next to the binary by default.
COPY build/gligabao.toml /app/gligabao.toml
# The code of the ML sidecar (the venv and requirements are above); ai_train/ is what the "deploy" action uploads to Modal, and the agent binary
# goes next to it, where ai_train/config.py looks for it.
COPY ml_sidecar/main_ml_sidecar.py ml_sidecar/ml_sidecar_config.py ml_sidecar/routes.py /app/ml_sidecar/
COPY ml_sidecar/backends /app/ml_sidecar/backends
COPY ml_sidecar/ai_train /app/ml_sidecar/ai_train
COPY --from=build /out/gligabao_agent_linux_amd64 /app/ml_sidecar/gligabao_agent_linux_amd64
# The evals of trained models (static definitions), read from disk.
COPY build/evals_training /app/evals_training
# The ontology files that can be loaded by name (POST /v1/gb/ontologies with "file"; ontology_dirs of the config).
COPY build/ontology /app/ontology
# The definitions of the research agents (agent_defs next to the binary is where the server looks; docs/agents/agent-defs.md).
COPY build/agent_defs /app/agent_defs
# The code sandbox (Pydantic Monty, a venv with the Python bridge client and the monty worker binary): only used by the agents with [code] enabled
# in their definition (docs/agents/monty-code-execution.md); the server finds it through these two variables.
ENV GLIGABAO_MONTY_PYTHON=/opt/monty/bin/python MONTY_BIN=/opt/monty/bin/monty PYTHONDONTWRITEBYTECODE=1
USER gligabao
VOLUME /data
EXPOSE 7878
# Pass ANTHROPIC_API_KEY / OPENAI_API_KEY (and PINECONE_API_KEY if vector_store = "pinecone") as environment variables.
# The SQLite database (/data/gligabao.db), the chromem vector store (/data/gligabao.vectors/) and the image files
# (/data/gligabao.images/) all live in /data, and so does the training datasets directory (/data/datasets_training/: one
# subdirectory per dataset, with a dataset.toml manifest): --training-dataset-dir overrides datasets_training_dirs of the config,
# which would resolve to /app/datasets_training, not writable here.
ENTRYPOINT ["/app/gligabao"]
CMD ["serve", "--db", "/data/gligabao.db", "--training-dataset-dir", "/data/datasets_training", "--training-eval-dir", "/app/evals_training"]
