# gligabao
<img width="800" height="447" alt="image" src="https://github.com/user-attachments/assets/a4cf6b9f-2bdb-4c16-8ed4-558eca33e4a7" />

Minimal Knowledge engine for AI.

gligabao is a small, self-hosted MCP/HTTP/CLI server that gives an AI application long-term memory: use it over its HTTP API, or as an [MCP](#mcp) server for Claude, Claude Code and other MCP clients. You send it free-form text, and it turns that text into a knowledge graph. Later you ask it questions in natural language and it answers from what it stored, citing the facts it used.

## How it works

- **Remember**: an LLM reads the text and extracts *entities* (people, organizations, places, ...) and *edges* (relations such as `works_at` between two entities). Entities are deduplicated, and each edge and entity is anchored to the artifact (the original text) it was inferred from. Following [Graphiti](https://github.com/getzep/graphiti), each text is stored as a timestamped *artifact*, of kind *episode* (Graphiti-style, anchored in time) or *knowledge* (the default, not strictly episodic), and every edge is a bi-temporal fact that records when it was true.
- **Query**: the query is used to find relevant entities in the graph, by keywords and by the similarity of their embeddings; the surrounding subgraph of live facts is expanded by one hop, the chunks of long texts that are close to the question are added as passages, and an LLM answers using only that context. The response includes the evidence (entities, edges and passages) behind the answer.
- **Storage**: SQLite (a single file, the default) or PostgreSQL; see [Database](#database).

## API

| Endpoint | Purpose | Docs |
| -------- | ------- | ---- |
| `POST /v1/gb/remember` | Extract a temporal knowledge graph from text and store it; or, with `image`, read an image (OCR and theme) and store the extraction | [docs/remember/remember.md](docs/remember/remember.md), [docs/artifacts.md](docs/artifacts.md), [docs/temporal/temporal.md](docs/temporal/temporal.md), [docs/edge-events.md](docs/edge-events.md), [docs/images.md](docs/images.md), [docs/chunking.md](docs/chunking.md), [docs/web-search.md](docs/web-search.md), [docs/geo.md](docs/geo.md), [docs/pipeline.md](docs/pipeline.md) |
| `POST /v1/gb/timeseries`, `GET /v1/gb/timeseries`, `GET /v1/gb/timeseries/{id}` | Store timeseries in a dataset and anchor them to artifacts, entities and facts; list and read them. A `remember` request can also supply them, fetch them from the providers, or derive `series_observation` artifacts from them (`timeseries`) | [docs/timeseries.md](docs/timeseries.md) |
| `POST /v1/gb/query` | Answer a question from the graph, with evidence | [docs/query/query.md](docs/query/query.md), [docs/pipeline.md](docs/pipeline.md) |
| `POST /v1/gb/datasets`, `GET /v1/gb/datasets`, `DELETE /v1/gb/datasets/{name}` | Create, list and (soft) delete datasets | [docs/datasets.md](docs/datasets.md) |
| `GET /v1/gb/datasets/{name}/graph` | Export a dataset's whole graph as JSON | [docs/graph.md](docs/graph.md) |
| `GET /v1/gb/datasets/{name}/artifacts/{id}/graph` | Export the graph of one artifact (its entities and edges) as JSON | [docs/graph.md](docs/graph.md#graph-of-one-artifact) |
| `GET /v1/gb/datasets/{name}/classes?n=N` | Top N classes of the artifact graphs of a dataset, with counts | [docs/datasets.md](docs/datasets.md) |
| `GET /v1/gb/datasets/{name}/git` | Export a dataset as a git repository (one commit per `remember` call) | [docs/git-export.md](docs/git-export.md) |
| `POST /v1/gb/ontologies`, `PUT /v1/gb/ontologies/{name}`, `GET /v1/gb/ontologies`, `GET /v1/gb/ontologies/{name}`, `GET /v1/gb/ontologies/{name}/events` | Store an ontology (YAML or JSON) under a name, save a new version of it, list and read them, and see what grounding made of the graphs of `remember` calls | [docs/ontologies/ontologies.md](docs/ontologies/ontologies.md) |
| `POST /v1/gb/research`, `GET /v1/gb/research`, `GET /v1/gb/research/{id}`, `GET /v1/gb/research/agents` | Start a deep-research agent on a topic (it searches the web, reads pages and works with your knowledge base with `remember`/`query` in the background, and ends with a report), list the agents (the active ones only, if asked), read one with the states it went through, and list the agent definitions (TOML or JSON files in `agent_defs/` next to the binary: prompt, skills, search and knowledge settings, cost caps, sub-agent roles; pick one with `agent`); also `research_start`, `research_list` and `research_get` over MCP and `gligabao research` | [docs/agents/research.md](docs/agents/research.md), [docs/agents/agent-defs.md](docs/agents/agent-defs.md), [docs/web-providers.md](docs/web-providers.md) |
| `/v1/gb/mcp` | [MCP](https://modelcontextprotocol.io) server (streamable HTTP) with `remember` and `query` as tools; off by default (`mcp = true` / `serve --mcp`), no authentication | [docs/mcp.md](docs/mcp.md) |
| `GET /health` | Health check | |
| `GET /v1/gb/status` | Status: version, commit hash, database and ML sidecar state (`503` if the database does not answer) | |
| `GET /version` | Version (and git commit) of the running binary | [Versioning](#versioning) |

## CLI

Besides `serve` and `version`, the `gligabao` binary has commands that use the API, so an agent can use gligabao without HTTP calls: `remember`, `query` (with `--evidence-only` to only retrieve), `dataset ls|create|rm|graph|git`, `research start|ls|get` (deep-research agents), `api` (any other endpoint), `status` and `stop`. They talk to a **local daemon** (`serve` on `127.0.0.1`, without authentication), started in the background by the first command if none is running, with `local_user` as the default user; `--server URL` targets another server. Without a `gligabao.toml` in the current directory the daemon keeps its config, database and log in `~/.gligabao`. Output is JSON on stdout, errors are JSON on stderr, and the exit codes say what failed. Details: [docs/cli.md](docs/cli.md).

## Datasets

Memory is organized in datasets: a hard container for everything stored (artifacts, entities, edges). Every dataset has an owner, a `user_id`, which covers everything in it; all endpoints of users take the user from the `gb-user-id` header (never from the body or the query string), and dataset names are unique per user. `remember` and `query` take an optional `"dataset"` name, default `main`. Datasets are isolated: the same entity in two datasets is two separate nodes, and a query only sees its own dataset's graph. Deleting a dataset is soft (`deleted = true`) and also removes its embeddings: `remember` embeds the entities and edges it stores into vector namespaces of the dataset, one vector dataset per purpose (`dataset-<id>-entities`, `dataset-<id>-edges`, `dataset-<id>-chunks`); a vector dataset is a chromem collection or a Pinecone namespace. Details: [docs/datasets.md](docs/datasets.md), [docs/identity.md](docs/identity.md), [docs/vectors.md](docs/vectors.md).

## Ontologies

An ontology describes the concepts of a domain: its classes, the relations between them and their properties, written in a small YAML or JSON language (not OWL). `POST /v1/gb/ontologies` (header `gb-user-id: u1`) with `{"name": "market", "content": "classes:\n  Market: {}\n..."}` stores one under a name (unique per user), as its version 1; `PUT /v1/gb/ontologies/{name}` saves the next version (the old documents are kept), and `GET` lists and reads them. An invalid ontology is a `400` that lists its problems. Instead of `content`, `file` names a document of the directories listed in `ontology_dirs` of the config file (nothing is scanned or loaded at startup). With `"ontology_grounding": true`, `remember` grounds the graph it extracts against your ontologies: every entity and edge is checked against the classes, relations, domains, ranges and properties and tagged with what it matched (`annotate`, the default, keeps everything and flags the rest; `strict` drops what does not conform), the response has a summary, and `GET /v1/gb/ontologies/{name}/events` shows what happened to each node and edge. `query` does not use ontologies yet. [`build/ontology/market.yaml`](build/ontology/market.yaml) is a basic ontology of markets with the 20 most important concepts and their relations. Details: [docs/ontologies/ontologies.md](docs/ontologies/ontologies.md).

## Remember

`POST /v1/gb/remember` (header `gb-user-id: u1`) with `{"text": "Alice works at Acme and lives in Paris."}` stores the text as an artifact and adds the facts it states to the graph, with the time they became true. An optional `kind` (`knowledge`, the default, or `episode`) says what sort of artifact it is. An optional `reference_time` (RFC 3339, default now) says when the text was written, so relative dates in it can be resolved. An optional `session_id` (any string you choose) ties the artifact, and the entities and facts extracted from it, to the user/agent session it came from (see [Sessions](#sessions)).

1. **Extract**: the text is sent to an LLM (Anthropic, default `claude-haiku-5-5`; see [Models per stage](#models-per-stage)), which returns JSON listing entities (`name`, `type`, `description`) and edges (`source`, `target`, `relation`, `description`, `valid_at`, `invalid_at`).
2. **Normalize**: entity types are lowercased (empty becomes `other`), and relations are lowercased with spaces replaced by `_`.
3. **Reconcile**: new edges are compared with stored live edges that touch the same entities (see [Temporal facts](#temporal-facts)).
4. **Store**: in one transaction, the raw text goes into `gb_artifacts`, entities are upserted into `gb_entities` and linked to the artifact in `gb_entity_artifacts` (an entity is shared by every artifact that mentions it), and edges are inserted into `gb_edges` (each with the `artifact_id` that created it, and linked in `gb_edge_artifacts`; a repeated fact adds the new artifact to the stored edge's links instead of being inserted again).

Images: `POST /v1/gb/remember` (header `gb-user-id: u1`) with `{"image": "<base64 JPEG, PNG, GIF or WebP>"}` runs a separate image pipeline instead: a vision LLM (default `claude-haiku-5-5`) reads the text in the image (its title and text blocks) and classifies the whole image by a theme (`plot`, `graph`, `chart`, `table`, `document`, ...). The image file is kept in an image directory next to the database (`serve --image-dir`), tracked by `gb_image_artifacts` (metadata and path, never the bytes), and what was read goes into `gb_image_extractions` and `gb_image_text_blocks`; the model also describes the image, and that description is remembered as text, so the graph of the image (entities and edges) is stored and returned as `artifact_id`, `entities` and `edges`. An image the dataset already holds (same SHA-256) is not read again: its stored result is returned with `"cached": true`. Details: [docs/images.md](docs/images.md).

Deduplication:
- Entities are unique on (normalized name, type). Re-submitting one only updates its description if the new one is non-empty.
- A new edge that repeats a stored fact that is still true (same source, target, relation) is merged instead of inserted.
- An edge that mentions an entity the LLM didn't list creates that entity with type `other`.
- Sending the same text twice adds a second artifact but no duplicate entities or edges.

A text of more than one chunk (1024 tokens by default) is a document: it is stored as an artifact, split into overlapping chunks at paragraph boundaries that are child artifacts of it, and each chunk is extracted, stored and embedded (into a dedicated chunk vector collection) individually. Details: [docs/chunking.md](docs/chunking.md).

The response returns the `artifact_id` and `kind`, the entities, the `edges` (with their temporal fields) and `invalidated_edges`. If any LLM call fails or its output is unusable, the request returns 502 and nothing is stored. Details: [docs/remember/remember.md](docs/remember/remember.md), [docs/artifacts.md](docs/artifacts.md).

### Web search

`POST /v1/gb/remember` with `"web_search": true` also searches the web for the latest world events about the key entities of the text (the ones in the most facts, at most 3), with Anthropic's cloud-based web search tool, so it is only available when an Anthropic API key is supplied (else `503`). Each result is stored as an artifact of its own, of kind `web_search`, that saves the query that was issued and whose parent is the artifact the entity came from; the entities and facts found in it are extracted and stored in the graph like any other. It is opt-in per call, runs after the text is stored and never fails the request, and every search costs a fee on top of the tokens. Details: [docs/web-search.md](docs/web-search.md).

### Models per stage

Geo: with `geo = true` (or `serve --geo`) `remember` also finds the entities that are places (a city, a country, a region, a landmark) with an LLM, asks a geo resolver (OpenStreetMap's Nominatim by default; an embedding program can supply its own) for their coordinates, and stores them in `gb_entity_geo`, keyed by the entity. It is opt-in, runs after the text is stored and never fails the request. `query` uses it too, only when the request asks (`geo_nearby: true` or `geo_radius_km`): it finds the places of the question, stores those the resolver finds, and gives the geo entities within a radius of them (default 50 km, `geo_radius_km` in the config, or in the request) to the LLM that answers. Details: [docs/geo.md](docs/geo.md).

Timeseries: `POST /v1/gb/remember` takes an optional `timeseries` (`{"series": [{"key": "AAPL.close", "points": [["2025-01-31T00:00:00Z", 222.0]], "anchors": [{"entity": {"name": "Apple", "type": "organization"}}]}]}`) and stores the series next to the text, anchored to the artifact it creates and to the entities and facts its anchors select. The entities do not exist when the request is made, so an anchor names the entity it expects and is looked up once the text has been extracted and stored; a series that cannot be anchored stores nothing. `POST /v1/gb/timeseries` anchors series to what is already stored (by ID or selector). Points are kept apart from the graph (`gb_series`, `gb_series_points`, `gb_series_anchors`) and every series has stats computed in Go (min, max, change, trend, largest move). The caller supplies the series, or the server fetches them: a program embedding gligabao registers timeseries **providers** (a natural-language description of when each applies, plus a Go callback that fetches), and `timeseries.fetch` in a `remember` request lets an LLM decide which provider is used for which entity (a stock price series for a public company, say). With `timeseries.observations`, `remember` also derives a `series_observation` artifact from each series it stored: a text generated in Go from the series' stats, extracted into the graph like any text, so what a series says becomes facts (fact → observation artifact → series → anchoring artifact). `query` does not use series yet. Details: [docs/timeseries.md](docs/timeseries.md), [docs/timeseries-design.md](docs/timeseries-design.md).

Each LLM-invoking stage of `remember` can run on its own model. `POST /v1/gb/remember` takes an optional `models` object with the stages `extract_graph` (the entities and edges), `resolve_edges` (the duplicate/contradiction check), `web_search` (the [web search](docs/web-search.md)), `resolve_series` (the choice of [timeseries providers](docs/timeseries.md#providers)), `detect_geo` (the choice of the [places](docs/geo.md) among the entities) and `extract_image` (the image pipeline): `{"text": "...", "models": {"extract_graph": "claude-sonnet-4-5", "resolve_edges": "claude-haiku-5-5"}}`. It can be given with every call. A stage you leave out uses the default model, so you can change one stage and keep the others. The model that runs `extract_graph` is what is recorded as the `model_id` of the entities and edges it yields (the extracted knowledge). The evals take the same choice: `models` in a case of an eval, or `go run ./internal/evals/knowledge/cmd -models extract_graph=...,resolve_edges=...`. Details: [docs/remember/remember.md](docs/remember/remember.md#choosing-the-model-of-each-stage), [docs/evals.md](docs/evals/knowledge.md#models).

## Sessions

`remember` and `query` take an optional `session_id`, a label for one user/agent run. `remember` stores it on the artifact (`gb_artifacts.session_id`) and records it against every entity and edge the artifact yields in `gb_entity_sessions` and `gb_edge_sessions`, **also when the entity or fact already existed** and no new row was written for it, so the sessions an entity or fact was discovered in are all kept. `query` echoes it and puts it in its trajectory and monitoring event, so a query can be connected to the artifacts of its session; it does not change the answer. A session has no state of its own (no cache, no expiry). Details: [docs/sessions.md](docs/sessions.md); what a Cognee-style session memory would add, and why it is not included: [docs/not-included.md](docs/not-included.md).

## Temporal facts

Graphiti's bi-temporal model. Every input is an **artifact** (`gb_artifacts`, with a `kind`): the raw text, `valid_at` (when it was written or observed, the `reference_time`) and `created_at` (ingestion time). The facts extracted from it are **edges** (`gb_edges`), each with:

- **Event time** (`valid_at`, `invalid_at`): when the fact became true and stopped being true in the world. `valid_at` inherits the artifact's time unless the text says otherwise; `invalid_at` is null while the fact is still true.
- **System time** (`created_at`, `expired_at`): when gligabao learned the fact, and when newer knowledge superseded it.

When a new fact contradicts a stored one, the older fact is closed (`invalid_at` = start of the new fact, `expired_at` = now) instead of being deleted, so history is preserved. If the news is about an earlier time than what is already known, the new fact is the one that gets closed. Example: "Alice works at Acme" (2023) followed by "Alice started working at Globex" (2024-03-01) leaves the Acme edge with `invalid_at` = 2024-03-01 and a new live edge for Globex.

`remember` makes 1 LLM call, or 2 when there are stored facts to compare against (each on its [own model](#models-per-stage), if the call chose them). `query` shows each edge's validity to the LLM, so it can distinguish current from past facts. Details: [docs/temporal/temporal.md](docs/temporal/temporal.md).

## Query

`POST /v1/gb/query` (header `gb-user-id: u1`) with `{"query": "Where does Alice work?"}` answers from the graph and returns the evidence it used.

1. **Retrieve**: the query is split into terms (stopwords and very short words are dropped). Entities are scored by keyword match against names (including whole-name matches such as "New York") and descriptions. The top 10 become *seeds*. The question is also embedded and searched in the entity, edge, chunk and summary vector indexes (cosine similarity of at least 0.75): similar entities join the seeds, similar facts are added with their entities, and the chunks of long texts that are close to the question become *passages*. If there are no seeds and no similar facts, the 25 most recently updated entities are used so vague questions still work.
2. **Expand**: every live edge touching a seed is added (newest first, up to 100) along with the entity at its other end, giving a one-hop subgraph. A fact that newer knowledge superseded is never retrieved.
3. **Answer**: the subgraph and the passages (the best three with the text of the chunk) are rendered as text with IDs and sent to the LLM with the question. The model is told to answer only from them and to return JSON with the `answer` plus the IDs of the entities, edges and passages it used.
4. **Verify evidence**: cited IDs are checked against what was actually sent, so hallucinated IDs are dropped. The endpoints of every cited edge are included, and each edge carries its `artifact_id` so a fact can be traced to the original text.

If there is nothing to answer from (no entity, fact or passage), a fixed "I don't have any information" answer is returned without calling the LLM. If the graph lacks the needed information, the answer says so. Details: [docs/query/query.md](docs/query/query.md).

## Graph export

`GET /v1/gb/datasets/{name}/graph` (header `gb-user-id: u1`) returns the whole graph of a dataset as JSON: `dataset`, `entities` (`id`, `name`, `type`, `description`) and `edges` (`id`, `source_id`, `target_id`, `source`, `target`, `relation`, `description`, `artifact_id` and the bi-temporal fields). Edges reference entities by `source_id`/`target_id`. Superseded edges are included, with `invalid_at`/`expired_at` set, so the output is the full history, not just current facts. It makes no LLM call. An empty dataset returns empty lists; an unknown or deleted dataset returns 404. Details: [docs/graph.md](docs/graph.md).

`GET /v1/gb/datasets/{name}/git` (header `gb-user-id: u1`) returns the dataset as a bare git repository in a `tar.gz`: one commit per `remember` call, dated when the call was made, with the texts, entities and facts as files; a later call that contradicts a fact edits its file, so `git log -p edges/` is the history of the facts; the graph classes are in the artifacts' front matter and the remember and query run logs are JSON files under `runs/` (each query is a commit). The same dataset gives the same commit IDs. `gligabao dataset git NAME [DIR]` unpacks it. Details: [docs/git-export.md](docs/git-export.md).

## Database

The main database is SQLite (default, one file) or PostgreSQL, chosen with `db_backend` in the config:

```toml
db_backend = "postgres"
postgres_dsn = "postgres://user:password@localhost:5432/gligabao?sslmode=disable"   # or the POSTGRES_DSN env var
```

The schema is created on startup. SQLite takes its file from `serve --db` (default `build/gligabao.db`). All SQL lives in the backend packages, each with its own schema and dialect; the rest of the code calls the routing functions, which dispatch to the backend in use. Datasets and the LLM call log are in `go/internal/db/relational` (`sqlite`, `postgres`); the knowledge graph (artifacts, entities, edges) is in `go/internal/db/graph` (currently `sqlite` and `postgres` tables in the same database; dedicated graph databases are meant to be added there). Tests run against SQLite, and also against PostgreSQL when `POSTGRES_TEST_DSN` is set (each test gets a temporary schema):

```sh
POSTGRES_TEST_DSN='postgres://user:pw@localhost:5432/gb?sslmode=disable' ./run_tests.sh
```

## Getting started

```sh
./run_build.sh                      # builds build/gligabao, build/gligabao_agent (the deep-research agent with the knowledge base in process, see docs/deep-research-agent.md), build/gligabao_worker (one remember or query pipeline per process, no server: see docs/worker_binary.md), and build/gligabao_agent_linux_amd64 (the same, for Linux containers: what runs a research in Modal, see docs/agents/research.md)
export ANTHROPIC_API_KEY=...        # required for remember/query
./build/gligabao serve                # listens on :7878 by default
./build/gligabao query "..."          # CLI: starts a local daemon if none runs, see below
./run_tests.sh                      # runs all tests
```

The Python ML sidecar (`ml_sidecar/`, a FastAPI service) is the only thing the server talks to for training and datasets, and it proxies those calls to its backend, Modal (the server never calls Modal itself; the ML sidecar needs `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`). It is packaged in the server's container image (no image of its own, for now). In training mode the server starts a local one itself when nothing answers at `ml_sidecar_url` (`ml_sidecar_autostart`, on by default) and forwards its stdout/stderr to its own (`ml_sidecar_forward_logs`, on by default). The ML sidecar also manages the Modal app's lifecycle (list the active apps of this system; per app deploy with a live log, cancel, stop, list the volumes), from the admin UI's training view, without the `modal` CLI. Details: [docs/ml_sidecar.md](docs/training/ml_sidecar.md), [docs/modal.md](docs/training/modal.md). A trained model can be checked from the admin UI in two ways, both judged by an LLM batch by batch: an **eval** (the **Eval** button, or `./run_evals.sh -t training`): it is asked the cases of an eval, questions it never saw, to see how well it generalizes ([docs/training/EVALS.md](docs/evals/training.md), [go/internal/evals/training](go/internal/evals/README.md)); and a **training data audit** (the **Audit** button): it is asked the questions of its own training dataset, to see that the training took ([docs/training/audit.md](docs/training/audit.md)).

To run the server and the ML sidecar together on one Docker network: `export ANTHROPIC_API_KEY=...; docker compose up --build` (see `docker-compose.yml`).

Configuration is read from `build/gligabao.toml` (override with `--config`). It sets `port` (and `host`, the address to listen on, default every interface; `serve --host`), and optionally `anthropic_api_key`, `openai_api_key` and `pinecone_api_key`, which default to the `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` and `PINECONE_API_KEY` environment variables. `db_backend` picks the main database, `"sqlite"` (default) or `"postgres"` with `postgres_dsn` (see [Database](#database)). `vector_store` picks where embeddings are stored (`go/internal/db/vector`, isolated by dataset, one per index: entities, edges, chunks, summaries): `"chromem"` (default; [chromem-go](https://github.com/philippgille/chromem-go), a pure-Go embedded vector database stored in a directory next to the main DB, override with `serve --vector-dir <path>`) `"pinecone"` (hosted, independent of chromem) or `"s3vectors"` (an Amazon S3 vector bucket, see [docs/s3-vectors.md](docs/s3-vectors.md)). `embedding_dimensions` (default 1536) is the vector size, and `openai_api_key` is what `remember` uses to compute the embeddings and `query` to embed the question, which it searches in the vector indexes (it is required: without it the server does not start); the chromem store fixes it when its directory is created and a Pinecone index must match it. Details: [docs/vectors.md](docs/vectors.md). For Pinecone, set `pinecone_index_host` (default: `PINECONE_INDEX_HOST`), the data-plane host of the index. A `[prices."<model-prefix>"]` table (`input`, `output`, optional `cache_write`/`cache_read`, USD per 1M tokens) overrides or extends the built-in model prices used to compute the cost of each LLM call; the longest matching prefix wins. Every model invocation (LLM call, embedding request, web search, Jev classification) is a row of the `gb_inferences` table, with the model, the thinking level, the tokens and the cost (see [docs/inferences.md](docs/inferences.md)). `chunk_size` (default 1024 tokens) and `chunk_overlap_percent` (default 20) control the [chunking](docs/chunking.md) of long texts. `jev_api_key` (default: `JEV_API_KEY`) enables Jev, TypeSafe's system 1 model (`jev_base_url` and `jev_model` are optional overrides); when a key is set, `remember` first classifies the text as simple/medium/complex in the number of entities it will yield and logs it with Jev's confidence and the call's latency (see [docs/remember/remember.md](docs/remember/remember.md)).

### MCP

With `serve --mcp` (or `mcp = true` in the config; default `false`) the server also serves `remember` and `query` (and the three tools of the [research agents](docs/agents/research.md)) as tools of an MCP (Model Context Protocol) server at `/v1/gb/mcp` (streamable HTTP, built on [`modelcontextprotocol/go-sdk`](https://github.com/modelcontextprotocol/go-sdk)), so MCP clients such as Claude Desktop or Claude Code can use gligabao as a memory: `claude mcp add --transport http gligabao http://localhost:7878/v1/gb/mcp`. The tools run the same handlers as the REST endpoints. There is **no authentication** yet (callers choose the `user_id` argument of the tools, and the `Auth` hook does not cover this endpoint), so enable it only on a trusted network. Details: [docs/mcp.md](docs/mcp.md).

### Evals

The user evals are always on: the server serves `/v1/gb/evals` (an eval is a JSON file of the user, in the meta bucket with `evals_s3_bucket` or in a local directory; its runs are executed in the server, with limits on their number and cost, see the `evals_*` settings of `gligabao.toml`). The regular endpoints never generate trajectories; the eval runs record theirs as an [ATIF](https://github.com/laude-institute/harbor) trajectory, stored as JSON in `evals_trajectory_dir` (default: an `atif/` directory next to the SQLite file) or in the ATIF bucket. Details: [docs/evals/user-evals.md](docs/evals/user-evals.md) and [docs/evals/knowledge.md](docs/evals/knowledge.md). The `eval` setting and `serve --eval` / `--eval-db` were removed: a config file that still sets `eval` or `eval_db` fails to load. `go run ./internal/evals/knowledge/cmd` runs the knowledge evals of a developer's file on a database of its own (`-user` is required; `-atif <dir>` also keeps the trajectories as files).

### Training mode

With `serve --training` (or `training = true` in the config; default `false`) the server registers the training endpoints under `/v1/gb/training/` (jobs, models of every type, datasets, evals, audits, the progress feed, and with sargo the GCNII* routes under `/v1/gb/training/gcnii/`) and starts the training monitor. They are not registered otherwise, which suits deployments that do not train. Like the other routes of users they are authenticated: an API key with the `Auth` hook, or the `gb-user-id` header without it (the admin UI sends the fixed user `admin`). Everything but the datasets is per user: jobs, models, deployments, inferences, evals, audits and the progress feed of one user are invisible to the others. `./run_server_local.sh` and the knowledge eval runner turn it on.

### Admin UI

`admin_ui/` holds a small admin panel (TypeScript, SCSS, HTML). `./run_build.sh` builds it (needs node/npm) and embeds its `dist` (copied to `go/adminui/dist`) into the binary with `go:embed`; pass `--no-admin-ui` (or `BUILD_ADMIN_UI=false`) to skip it. With `admin_ui = true` in the config (or `serve --admin-ui`; default `false`) the server serves it at `/v1/gb/admin/`. Its **research** view lists the [research agents](docs/agents/research.md#admin-ui): how many work now, a stop button for each active one, the ones that ended, their sub-agents, the errors of the failed ones and what each put in the knowledge base, and you can start an agent from it. The **evals** view opens a case modal for each case (checks, LLM commentary, graph and temporal plot, re-run with other models and thinking levels, see [docs/evals/experiments.md](docs/evals/experiments.md#admin-ui)), and the **bookmarks** view keeps the eval cases and runs you bookmarked ([docs/pipeline.md](docs/pipeline.md#bookmarks)). If the assets were not embedded, the server logs a warning and does not register the handlers.

A program that embeds gligabao can extend the admin UI with its own views (a button in the nav on the left) and with buttons, modals and blocks inside the existing views, with plain JavaScript and no build step: `ServeOptions.AdminExtensions`, see [docs/admin-extensions.md](docs/admin-extensions.md).

## Go client

`clients/go` is a small Go client for the HTTP API (its own module, `github.com/deepblue-phoenix/gligabao/clients/go`, package `gligabao`, standard library only). `Client.Remember` and `Client.Query` wrap `POST /v1/gb/remember` and `POST /v1/gb/query` with typed requests and responses:

```go
gb := gligabao.NewFromEnv() // GLIGABAO_URL (default http://127.0.0.1:7878), GLIGABAO_API_KEY, GLIGABAO_USER
// or: gligabao.New("http://127.0.0.1:7878", gligabao.WithAPIKey(key), gligabao.WithUserID("u1"))

res, err := gb.Remember(ctx, gligabao.RememberRequest{Text: "Alice works at Acme.", Kind: "episode"})
ans, err := gb.Query(ctx, gligabao.QueryRequest{Query: "Where does Alice work?"})
```

A server with the [`Auth` hook](docs/hooks.md#auth) maps the API key (`Authorization: Bearer`) to the user; a server without it needs `WithUserID`, which is sent in the `gb-user-id` header of every call (`gligabao.UserIDHeader`). A non-2xx answer is a `*gligabao.Error` (`Status`, `Message`; `Status` 0 if the server cannot be reached). Fields the request structs do not model go in `Extra`, and the whole JSON answer is in `Raw`. Tests: `cd clients/go && go test ./...`. See [clients/go/README.md](clients/go/README.md).

## Embedding in Go programs

gligabao is also a Go library. All server code is under `go/internal/` (not importable); the public API is the root package `github.com/deepblue-phoenix/gligabao`, which the CLI (`go/cmd/gligabao`, the public `cli` package) itself uses, so embedded and standalone behave the same. A program that wants the CLI too (all of `gligabao serve`'s flags) builds it with `cli.New` from `github.com/deepblue-phoenix/gligabao/cli` and adds only its own flags and `ServeOptions`; see `gligabao_int/gligabao_int`.

```go
import "github.com/deepblue-phoenix/gligabao"

cfg, err := gligabao.LoadConfig("gligabao.toml") // or gligabao.DefaultConfig()
if err != nil { /* ... */ }
err = gligabao.Serve(ctx, cfg, gligabao.ServeOptions{DBPath: "data/gligabao.db"})
```

- `Config` / `Price`: the configuration described above; `DefaultConfig()` takes API keys from the environment, and fields can be set in code instead of a TOML file.
- `ServeOptions`: `DBPath` (default `build/gligabao.db`), `VectorDir` (the chromem directory; default: next to `DBPath`, as `<name>.vectors`) `ImageDir` (the image files; default: next to `DBPath`, as `<name>.images`) and `TrainingDatasetDirs` (the training datasets directories, searched in order: one subdirectory per dataset with a `dataset.toml` manifest, see [docs/training/datasets.md](docs/training/datasets.md); the datasets uploaded in the admin UI are saved in the first; default: the config file's `datasets_training_dirs`, else a `datasets_training` directory next to `DBPath`, `build/datasets_training`), the equivalents of `serve --db` / `--vector-dir` / `--image-dir` / `--training-dataset-dir` (repeatable); `TrainingEvalDirs` are the directories of the evals of trained models (one JSON file per eval; default: `evals_training_dirs` of the config file, else `evals_training` next to `DBPath`, i.e. `build/evals_training`), `serve --training-eval-dir`; `OntologyDirs` are the directories ontology files are loaded from by name through the ontologies API (`ontology_dirs` in the config file, `serve --ontology-dir`; default none, see [docs/ontologies/ontologies.md](docs/ontologies/ontologies.md)); `TrainedModelDeployDir` is the directory trained models' files are fetched to for a deployment (one subdirectory per job, never deleted by gligabao; default: `trained_models` next to `DBPath`, i.e. `build/trained_models`), `serve --trained-model-deploy-dir`; the config file's `trained_model_deploy_dir` sets it too (the flag or option overrides it).
- `ServeOptions.TimeseriesProviders`: the [timeseries providers](docs/timeseries.md#providers) `remember` can fetch from. Each is a `gligabao.TimeseriesProvider{Name, Description, QueryFormat, Fetch}`: `Description` says in natural language when the provider should be used (an LLM reads it to pick providers for entities), `Fetch` is your callback that returns the series.
- `ServeOptions.Hooks`: callbacks gligabao invokes, today the system-event hook (called after every `remember`, `query` and timeseries request, with counts and timings, for logging and metrics). `ServeOptions.TrainedModelInferenceHooks` are hooks that run the prompts of the trained models they target (by name) instead of the ML sidecar (Modal). `ServeOptions.TrainedModelDeployers` are hooks that deploy a trained model (gligabao fetches its files to a local directory and calls the deployer with it; `POST /v1/gb/training/models/{id}/deployments`; see [docs/model-deploying.md](docs/model-deploying.md)). `ServeOptions.GraphEmbedder` is the graph embedding hook, called with the graph of every `remember` once it is fully constructed and with the graph context of every `query` (**for now its embeddings are discarded: they must be stored in the vector store**, see [docs/hooks.md](docs/hooks.md#graph-embedder)). `ServeOptions.ClassifyingTrainingHook` is the classifying training hook: `POST /v1/gb/datasets/{name}/training` gives it the whole dataset (every artifact and its graph) and it returns the training dataset, possibly a filtered subset, with a class for each graph (see [docs/hooks.md](docs/hooks.md#classifying-training-hook)). All the hooks available to embedding programs are documented in [docs/hooks.md](docs/hooks.md).
- `ServeOptions.AdminExtensions`: extensions of the admin UI, each a `gligabao.AdminExtension{Name, Assets, Handler}`: browser files (an `index.js` ES module that adds views and buttons/blocks to the admin page) and an optional HTTP handler of its own. See [docs/admin-extensions.md](docs/admin-extensions.md).
- `Serve(ctx, cfg, opts)` blocks until `ctx` is cancelled or SIGINT/SIGTERM arrives, then shuts down gracefully. A nil `cfg` means `DefaultConfig()`.
- `Mount(ctx, cfg, opts, gligabao.MountOptions{Mux: mux})`: see [Mounting on your own HTTP server](#mounting-on-your-own-http-server).

### Mounting on your own HTTP server

`Serve` starts gligabao's own HTTP server on the config's `port`. A program that already runs an HTTP server (a gloflow `gf_solo`, say) can instead have gligabao register its handlers on the program's `*http.ServeMux` and serve them on its own port, with no second server and no second port:

```go
mux := http.NewServeMux() // the host's mux, with the host's own routes
release, err := gligabao.Mount(ctx, cfg, gligabao.ServeOptions{DBPath: "data/gligabao.db"}, gligabao.MountOptions{
    Mux: mux,
    Wrap: func(next http.Handler) http.Handler { return requireAuth(next) }, // optional
})
if err != nil { /* ... */ }
defer release()
// ... http.ListenAndServe(":8080", mux), and call release after the host's server has shut down
```

- Same `Config` and `ServeOptions` as `Serve` (providers, deployers, hooks, admin extensions, directories, ...). Everything is set up by `Mount` itself (databases, ML sidecar check, remember manager, ...) and it returns once the handlers are registered, so call it **before** the host starts serving. It does not block and does not handle SIGINT/SIGTERM: the host owns the process.
- All routes are registered as one subtree, `gligabao.MountPrefix` (`/v1/gb/`): the API and, when the config enables them, the admin UI (`/v1/gb/admin/`) and the eval and training endpoints. They are registered per method (`GET /v1/gb/`, `POST /v1/gb/`, ...), so they do not conflict with a host's `GET /`. The host must not have routes of its own under `/v1/gb/` (`Mount` returns an error, not a panic, if it has).
- gligabao's own `/`, `/health` and `/version` are **not** registered, they belong to the host (an unknown path under `/v1/gb/` is a plain `404`). The config's `port` is not used.
- `release` stops the remember manager and closes the databases. It is idempotent, and is also called when `ctx` is cancelled. Call it after the host's server has shut down; after it the mounted routes answer `503`. The `Hooks` and `App` of `ServeOptions` are installed until then.
- `MountOptions.Wrap` wraps the whole handler before it is registered. **gligabao has no access control of its own** (standalone it is meant to be on a private port), and mounted on a public server its API and admin UI are as public as that server: use `Wrap` to put the host's authentication in front of them.
- Not changed: `Serve`, the `gligabao` CLI and the standalone `gligabao_int` run as before, on their own port. `gligabao_int/gligabao_int_embed` has `EmbedMount`, the counterpart of its `Embed` that mounts instead of listening.

gligabao needs no CGO, so the embedding program can be built with `CGO_ENABLED=0` (see [Building](#building)). A working example with a cobra `serve` command is in the sibling `gligabao_int` project, which uses `replace github.com/deepblue-phoenix/gligabao => ../gligabao` during local development.

## License

See [LICENSE](LICENSE).

## Building

The build logic is in `ops/build.py` and runs natively on Linux, macOS and Windows (`python ops/build.py all`, no bash needed; the `run_build*.sh` scripts are wrappers), see [docs/build.md](docs/build.md). gligabao is pure Go and builds with `CGO_ENABLED=0`: SQLite uses the `modernc.org/sqlite` driver and the default vector store is [chromem-go](https://github.com/philippgille/chromem-go), so no C compiler is needed. `./run_build.sh` builds `build/gligabao` and `build/gligabao_agent` (the [deep-research agent](docs/deep-research-agent.md#the-standalone-binary-gligabao_agent) as a minimal binary for Lambdas and the like: it runs the research manager and opens the databases in process, with no server, API, training or evals; [`gligabao_worker`](docs/worker_binary.md) is its sibling that runs one `remember` or `query` pipeline per process and exits), `./run_tests.sh` runs the tests, and `docker build .` (or `./run_build_container.sh`) builds a static binary in a container; the Dockerfile builds with `CGO_ENABLED=0`. The Docker image also includes the code sandbox (a venv with [Pydantic Monty](docs/agents/monty-code-execution.md) in `/opt/monty`), which only agents with `[code] enabled` use; a bare-metal install needs `pip install pydantic-monty` and `monty_python` / `monty_bin` in `gligabao.toml` for those agents. The Go code is the module `github.com/deepblue-phoenix/gligabao/go` in `go/` (the repo also holds Rust, Python and TypeScript code); a `go.work` at the root makes `go build ./go/cmd/gligabao` / `go test ./go/...` work from the root, and plain `go build ./cmd/gligabao` / `go test ./...` from `go/`. `./run_pypi.sh` (a wrapper of `ops/pypi.py`, which also runs natively on Windows) builds and uploads the PyPI packages `gligabao` (the Python client), `gligabao-server` (the binary and `gligabao.toml`, one wheel per platform; no sidecar) and `gligabao-sargo` (the sargo graph models GCNII*, GATII* and GraphGPS as a Rust extension called in process, no HTTP and no JSON; Linux and macOS), see [docs/pypi.md](docs/pypi.md) and [docs/sargo-python.md](docs/sargo-python.md).

## Versioning

The version is in [`VERSION`](VERSION) (semantic version) and the history in [`CHANGELOG.md`](CHANGELOG.md) ([Keep a Changelog](https://keepachangelog.com/) format). The version is stamped into the binary at build time (`-ldflags -X`, see `ops/build.py`; an unstamped `go run`/`go test` build reports `local`), so a deployed binary always knows it: `gligabao --version`, `gligabao version` and `GET /version` (JSON, includes the git commit stamped by `go build`). Programs embedding gligabao get `gligabao.Version()` and can pass their own version in `ServeOptions.App`. Every change bumps `VERSION` and adds a changelog entry; `go test` fails if the two disagree. The rules for people and coding agents are in [AGENTS.md](AGENTS.md).
