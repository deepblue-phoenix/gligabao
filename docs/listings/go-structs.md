# Go structs

> **Note:** keep this file up to date. Whenever a Go struct is added, renamed or removed (in any non-test `.go` file, including unexported and function-local structs), update the list here.

## Structs

>>> ROOT

| Struct                                                    | Description                                                                                                            |
| --------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| `gligabao.App`                                            | describes the embedding program so the server can report its version alongside gligabao's.                             |
| `gligabao.ServeOptions`                                   | holds the serve settings that are not part of the Config file, such as paths and embedder-supplied providers.          |
| `monitoring.Hooks`                                        | holds the optional callbacks an embedding program supplies to observe system events.                                   |

>>> AGENT

| Struct                                                    | Description                                                                                                            |
| --------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| `go/internal/agent.Agent`                                    | is a model with tools and a system prompt, and the limits of its loop.                                                 |
| `go/internal/agent.Observer`                                 | receives the progress of a Run: the optional functions called before and after every model call and tool run.          |
| `go/internal/agent.Result`                                   | is the outcome of a Run: the answer, the steps, tool calls, tokens and cost.                                           |
| `go/internal/agent.Tool`                                     | is something the model can call: its name, description, input schema and function.                                     |
| `go/internal/agent.loop`                                     | is the whole state of one Run: its settings, the conversation and the totals, shared with no other Run.                |
| `go/internal/agent.usage`                                    | is what the tools of a step spent on their own (the model calls they make).                                            |
| `go/internal/agent.usageKey`                                 | is the context key of the usage a tool reports.                                                                        |

>>> AGENT_RESEARCH

| Struct                                                    | Description                                                                                                            |
| --------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| `go/internal/agent_research.Error`                           | is a failure of a research operation, with the HTTP status it maps to.                                                 |
| `go/internal/agent_research.ListOptions`                     | selects the runs List returns (active only, a status, a parent, a limit).                                                        |
| `go/internal/agent_research.Manager`                         | starts research agents in the background, and lists and reads their runs.                                              |
| `go/internal/agent/agent_memory.Memory`                            | (`agent_research.Memory` is an alias) is what the agents need for their knowledge base: the remember manager, the database, the LLM and the options of remember and query. |
| `go/internal/agent_research.Ops`                             | is what the Manager needs of the database: the functions that store and read the runs and their states.                |
| `go/internal/agent_research.Options`                         | is what a research is started with (topic, max steps, model, dataset): the body of POST /v1/gb/research.                        |
| `go/internal/agent_research.family`                          | is the workers of one supervisor, in the order they were started.             |
| `go/internal/agent_research.knowledge`                       | is the knowledge base of one research run: the user's dataset, with the session of the run.                            |
| `go/internal/agent_research.member`                          | is a worker as its supervisor knows it (id, name, how it ended).                                        |
| `go/internal/agent_research.outcome`                         | is how a run ended (status, report, error).                                                                            |
| `go/internal/agent_research.stopCause`                       | is the cause of the cancelled context of an agent that Stop stopped; its workers see it too.                        |
| `go/internal/agent_research.researcher`                      | holds all the state of one research agent, used only by the goroutine of that agent.                                   |
| `go/internal/agent_research.workerPool`                      | is the investigate.Workers of one supervisor: it runs a worker (a sub-agent run) for each question it is given.        |
| `go/internal/agent_research.tree`                            | counts the workers started and the money spent in the whole of one research.                                                            |
| `go/internal/agent_research/core.Run`                        | is one execution of the research agent on a topic.                                                                     |
| `go/internal/agent_research/core.RunFilter`                  | selects runs; an empty field matches all.                                                                              |
| `go/internal/agent_research/core.State`                      | is one stage of the work of a run, as the agent entered it.                                                            |
| `go/internal/agent_research/db.Store`                        | is the functions of a backend as a value, so either backend can be given to the code that runs the agents.             |
| `go/internal/agent_research/db.Usage`                        | is what a run has spent so far: its progress counters.                                                                 |

>>> AI

| Struct                                                    | Description                                                                                                            |
| --------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| `go/internal/llm.Client`                                      | calls the Anthropic LLM API with the configured key, model and price table.                                            |
| `go/internal/llm.APIError`                                    | is an error answer of the Anthropic API (status, type, message).                                                       |
| `go/internal/llm.EmbedUsage`                                  | records the token usage and cost of an embeddings request.                                                             |
| `go/internal/llm.Embedder`                                    | computes text embeddings using the OpenAI embeddings API.                                                              |
| `go/internal/llm.Image`                                       | is an image (media type and data) attached to a Message.                                                               |
| `go/internal/llm.outputConfig`                                | is the effort of the adaptive thinking of a request.                                                                   |
| `go/internal/llm.thinkMode`                                   | is how a request asks for thinking: a token budget, adaptive thinking steered by an effort, or none.                   |
| `go/internal/llm.Message`                                     | is a single conversation turn with a role, content and optional images.                                                |
| `go/internal/llm.ModelInfo`                                   | describes a model (name, provider, kind) that gligabao actively supports.                                              |
| `go/internal/llm.Price`                                       | holds a model's price in USD per 1M tokens, including cache and long-context rates.                                    |
| `go/internal/llm.PriceTable`                                  | looks up model prices by the longest key that prefixes a response model name.                                          |
| `go/internal/llm.RawResponse`                                 | is the response to a Raw call: the content blocks as the API sent them (so they can go back to the model unchanged), the tokens and the cost. |
| `go/internal/llm.Request`                                     | describes a single LLM call, with zero values falling back to client defaults.                                         |
| `go/internal/llm.Response`                                    | is the result of an LLM call with its text, model, token usage and cost.                                               |
| `go/internal/llm.Usage`                                       | is the token usage (input, output, cache write and cache read) of one call.                                            |
| `go/internal/llm.WebSearchRequest`                            | asks the model to research a prompt using the web search tool.                                                         |
| `go/internal/llm.WebSearchResponse`                           | is the result of a web search with its text, queries, sources and usage.                                               |
| `go/internal/llm.WebSource`                                   | is a web page that backs the answer of a web search.                                                                   |
| `go/internal/llm.apiError`                                    | decodes the error object of an Anthropic API response.                                                                 |
| `go/internal/llm.apiRequest`                                  | is the JSON request body sent to the Anthropic messages API.                                                           |
| `go/internal/llm.apiResponse`                                 | is the JSON response body decoded from the Anthropic messages API.                                                     |
| `go/internal/llm.contentBlock`                                | is one content block (text or image) of an Anthropic API message.                                                      |
| `go/internal/llm.embedRequest`                                | is the JSON request body sent to the OpenAI embeddings API.                                                            |
| `go/internal/llm.embedResponse`                               | is the JSON response body decoded from the OpenAI embeddings API.                                                      |
| `go/internal/llm.imageSource`                                 | is the base64 image source of an image content block.                                                                  |
| `go/internal/llm.openAIError`                                 | decodes the error object of an OpenAI API response.                                                                    |
| `go/internal/llm.thinking`                                    | is the extended-thinking setting (type and token budget) of an API request.                                            |
| `go/internal/llm.webSearchAPIResponse`                        | is the JSON response body of a web search call to the Anthropic API.                                                   |
| `go/internal/llm.webSearchBlock`                              | reads the parts of a web search content block whatever its type.                                                       |
| `go/internal/atif/atifstore.FS`                            | stores ATIF trajectories as files in a directory.                                                                      |
| `go/internal/atif/atifstore.S3`                            | stores ATIF trajectories in an S3 bucket, one directory per user.                                                      |
| `go/internal/atif.Agent`                                  | describes the agent that produced an ATIF trajectory.                                                                  |
| `go/internal/atif.Builder`                                | records an ATIF trajectory step by step and is safe for concurrent use.                                                |
| `go/internal/atif.FinalMetrics`                           | holds the token, cost and step totals over a whole trajectory.                                                         |
| `go/internal/atif.Metrics`                                | holds the LLM usage of one agent step.                                                                                 |
| `go/internal/atif.Observation`                            | holds the results of a step's tool calls.                                                                              |
| `go/internal/atif.ObservationResult`                      | is the result of one tool call, linked to its call ID.                                                                 |
| `go/internal/atif.Step`                                   | is one turn of the trajectory with its message, tool calls, observation and metrics.                                   |
| `go/internal/atif.ToolCall`                               | is a function the agent invoked, with its arguments.                                                                   |
| `go/internal/atif.Trajectory`                             | is a complete ATIF document holding the agent, its steps and the final metrics.                                        |

>>> API

| Struct                                                    | Description                                                                                                            |
| --------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| `go/internal/api/admin.Counts`                               | is the number of artifacts, entities and edges.                                                                        |
| `go/internal/api/admin.DatasetWebSummary`                    | counts what the web searches of one dataset hold.                                                                      |
| `go/internal/api/admin.EvalTotals`                           | holds the case counts over all experiments.                                                                            |
| `go/internal/api/admin.InferenceBreakdown`                   | holds the inference totals sharing one value of a dimension such as stage or model.                                    |
| `go/internal/api/admin.InferenceSums`                        | holds the totals (count, tokens, cost) of a set of inferences.                                                         |
| `go/internal/api/admin.Latency`                              | summarizes the durations of web search calls (average, median and maximum).                                            |
| `go/internal/api/admin.Named`                                | is a database shown in the admin UI under a name such as "standard" or "eval".                                         |
| `go/internal/api/admin.ProvenanceAgent`                      | is an agent whose session is in the provenance of a research agent.                                                    |
| `go/internal/api/admin.ProvenanceArtifact`                   | is an artifact that an agent's session stored (a text, a chunk, a web search result).                                  |
| `go/internal/api/admin.ProvenanceDataset`                    | is a dataset that holds something an agent stored, with how much.                                                      |
| `go/internal/api/admin.ProvenanceEdge`                       | is a fact that an agent's session discovered.                                                                          |
| `go/internal/api/admin.ProvenanceEntity`                     | is an entity that an agent's session discovered.                                                                       |
| `go/internal/api/admin.RememberRunCounts`                    | counts remember runs overall and per status.                                                                           |
| `go/internal/api/admin.ResearchAgent`                        | is a research run as the admin UI shows it: the run and what is derived from it.                                       |
| `go/internal/api/admin.ResearchCounts`                       | is how many research agents there are with each status; it is never filtered.                                          |
| `go/internal/api/admin.WebEdge`                              | is a fact that a web search result yielded.                                                                            |
| `go/internal/api/admin.WebEntity`                            | is an entity that a web search result yielded.                                                                         |
| `go/internal/api/admin.WebSearch`                            | is one web search made by remember for a key entity of a text.                                                         |
| `go/internal/api/admin.WebSearchTotals`                      | holds the totals over web searches read from trajectories.                                                             |
| `go/internal/api/admin.caseHistory`                          | is the progression of one eval case over the runs of an experiment.                                                    |
| `go/internal/api/admin.casePoint`                            | is one plotted result of a case in its history, one dot per run.                                                       |
| `go/internal/api/admin.caseRunWebSearches`                   | holds the web searches of one case result of a run.                                                                    |
| `go/internal/api/admin.commentaryRequest`                    | is the optional body of the request for a commentary on a case run.                                                    |
| `go/internal/api/admin.datasetView`                          | is a dataset with its counts as listed in the admin UI.                                                                |
| `go/internal/api/admin.evalCaseDebugResponse`                | is the answer of the debug view of a case run: checks, input, expectations, commentaries and reruns.                   |
| `go/internal/api/admin.evalOverview`                         | is the admin UI's eval overview with totals and experiments.                                                           |
| `go/internal/api/admin.evalRerunInfo`                        | is the part of the debug view about reruns: what can be picked.                                                        |
| `go/internal/api/admin.experimentDetail`                     | is an experiment with its runs for the admin detail view.                                                              |
| `go/internal/api/admin.experimentView`                       | is an experiment with its counts as listed in the admin UI.                                                            |
| `go/internal/api/admin.imageDisk`                            | describes the image store next to what the database tracks.                                                            |
| `go/internal/api/admin.imagesView`                           | is the admin UI's image statistics together with the disk state.                                                       |
| `go/internal/api/admin.inferencesResponse`                   | is the admin API response listing inferences with breakdowns and pagination.                                           |
| `go/internal/api/admin.lookup`                               | holds the entities, edges and artifacts that the anchors of one dataset point to.                                      |
| `go/internal/api/admin.overview`                             | is the admin UI's overview of datasets and totals.                                                                     |
| `go/internal/api/admin.queryRunResponse`                     | is the admin API response with one query run and its stage names.                                                      |
| `go/internal/api/admin.rememberRunResponse`                  | is the admin API response with one remember run and its stage names.                                                   |
| `go/internal/api/admin.rememberRunsResponse`                 | is the admin API response listing remember runs with counts and pagination.                                            |
| `go/internal/api/admin.rerunListItem`                        | is one rerun in the list of the reruns of a case run.                                                                  |
| `go/internal/api/admin.rerunRequest`                         | is the body of the request that reruns a case run with other models.                                                   |
| `go/internal/api/admin.rerunStarted`                         | is the answer of the request that reruns a case run.                                                                   |
| `go/internal/api/admin.rerunView`                            | says of a case run that it is a rerun: the case run it repeated and the models and levels it was given.                |
| `go/internal/api/admin.researchGetResponse`                  | is the admin API response with one research agent, its states, parent and sub-agents.                                  |
| `go/internal/api/admin.researchListResponse`                 | is the admin API response listing research agents with the counts by status.                                           |
| `go/internal/api/admin.researchProvenanceResponse`           | is the admin API response with what a research agent put in the knowledge base.                                        |
| `go/internal/api/admin.researchTemporalResponse`             | is the admin API response with the temporal changes of the session of a research agent.                                |
| `go/internal/api/admin.tsAnchor`                             | is one anchor of a series with a label for its target.                                                                 |
| `go/internal/api/admin.tsEntity`                             | is an entity a series belongs to and how it is related.                                                                |
| `go/internal/api/admin.tsSeries`                             | is a series with its metadata, anchors and entities as shown in the admin UI.                                          |
| `go/internal/api/admin.webDataset`                           | is a dataset with web searches as listed in the web search stats.                                                      |
| `go/internal/api/admin.webSearchStats`                       | is the answer of the web search statistics endpoint.                                                                   |
| `go/internal/api/datasets.createRequest`                     | is the request body for creating a dataset.                                                                            |
| `go/internal/api/datasets.trainingRequest`                   | is the request body for asking the classifying training hook for the training dataset of a dataset.                    |
| `go/internal/api/datasets.trainingResponse`                  | is the summary of the training dataset the classifying training hook made.                                             |
| `go/internal/api/mcp.QueryInput`                             | is the input of the query tool: the body of POST /v1/gb/query.                                                         |
| `go/internal/api/mcp.RememberInput`                          | is the input of the remember tool: the text-only subset of the body of POST /v1/gb/remember.                           |
| `go/internal/api/mcp.ResearchGetInput`                       | is the input of the research_get tool: the parameters of GET /v1/gb/research/{id}.                                     |
| `go/internal/api/mcp.ResearchListInput`                      | is the input of the research_list tool: the query of GET /v1/gb/research.                                              |
| `go/internal/api/mcp.ResearchStartInput`                     | is the input of the research_start tool: the body of POST /v1/gb/research.                                             |
| `go/internal/api/mcp.options`                                | holds the handlers of the research tools of the MCP server, if any.                                                    |
| `go/internal/api/mcp.recorder`                               | is an http.ResponseWriter that keeps the response in memory.                                                           |
| `go/internal/api/ontologies.loadRequest`                     | is the request body for creating or updating an ontology (content, spec or file).                                      |
| `go/internal/api/ontologies.problemsResponse`                | is the 400 body of an ontology with problems: the error and the list of problems.                                      |
| `go/internal/api/query.queryRequest`                         | is the request body for a query call.                                                                                  |
| `go/internal/api/remember.fetchRequest`                      | is the timeseries fetch part of a remember request.                                                                    |
| `go/internal/api/remember.rememberRequest`                   | is the request body for a remember call.                                                                               |
| `go/internal/api/remember.timeseriesRequest`                 | is the timeseries part of a remember request.                                                                          |
| `go/internal/api/research.startRequest`                      | is the request body for starting a research agent.                                                                     |
| `go/internal/api/timeseries.anchorView`                      | is the API view of a series anchor.                                                                                    |
| `go/internal/api/timeseries.attachRequest`                   | is the request body for attaching a series to a dataset.                                                               |
| `go/internal/api/timeseries.seriesView`                      | is the API view of a series and its point count.                                                                       |
| `go/internal/api/training.EvalManager`                       | starts trained-model evals in the background, one at a time per model.                                                 |
| `go/internal/api/training.runManager`                        | provides the shared endpoints for the runs of one kind (an eval).                                                      |

>>> CHUNK

| Struct                                                    | Description                                                                                                            |
| --------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| `go/internal/memory/memory_chunk.Chunk`                      | is one piece of a text with its token count and offsets.                                                               |
| `go/internal/memory/memory_chunk.Config`                     | sets how a text is chunked (size, overlap and tokenizer).                                                              |
| `go/internal/memory/memory_chunk.Estimator`                  | is the default pure-Go tokenizer that estimates BPE token counts.                                                      |
| `go/internal/memory/memory_chunk.span`                       | is a byte range of the text.                                                                                           |
| `go/internal/memory/memory_chunk.splitter`                   | holds the state while splitting a text into chunks.                                                                    |
| `go/internal/memory/memory_chunk.unit`                       | is a trimmed span of text that fits within one chunk.                                                                  |

>>> DB

| Struct                                                    | Description                                                                                                            |
| --------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| `go/internal/db.Config`                                      | selects and locates the databases to open.                                                                             |
| `go/internal/db.DB`                                          | holds the open relational, graph and vector clients and the shared settings.                                           |
| `go/internal/db/graph/model.Artifact`                        | is a piece of ingested data (text plus timing) that entities and edges are anchored to.                                |
| `go/internal/db/graph/model.Counts`                          | is the number of rows of each kind a dataset holds.                                                                    |
| `go/internal/db/graph/model.Edge`                            | is a fact relating two entities, with its bi-temporal validity.                                                        |
| `go/internal/db/graph/model.EdgeArtifact`                    | links an edge to an artifact it was inferred from.                                                                     |
| `go/internal/db/graph/model.EdgeSession`                     | links an edge to a session it was inferred from.                                                                       |
| `go/internal/db/graph/model.Entity`                          | is a thing mentioned in the text such as a person, place or concept.                                                   |
| `go/internal/db/graph/model.EntityArtifact`                  | links an entity to an artifact that mentions it.                                                                       |
| `go/internal/db/graph/model.EntityGeo`                       | is the stored geo metadata of an entity that is a place.                                                               |
| `go/internal/db/graph/model.EntitySession`                   | links an entity to a session in which it was mentioned.                                                                |
| `go/internal/db/graph/model.EvidenceEdge`                    | is a graph edge cited by an answer.                                                                                    |
| `go/internal/db/graph/model.EvidenceEntity`                  | is a graph entity cited by an answer.                                                                                  |
| `go/internal/db/graph/model.GeoPending`                      | is a stored place waiting for the geo manager, as the sweeper reads it.                                                |
| `go/internal/db/graph/model.Grounding`                       | is what grounding made of a node or an edge: the class it resolved to, the ontology version and whether it is valid.   |
| `go/internal/db/graph/model.ImageArtifact`                   | is a stored image's metadata and the location of its file.                                                             |
| `go/internal/db/graph/model.ImageExtraction`                 | is a stored LLM extraction of an image with its text blocks.                                                           |
| `go/internal/db/graph/model.ImageGroup`                      | counts images or extractions sharing a media type or theme, with their total size.                                     |
| `go/internal/db/graph/model.ImageStats`                      | summarizes all image artifacts and extractions of a database.                                                          |
| `go/internal/db/graph/model.ImageTextBlock`                  | is one region of text found in an image.                                                                               |
| `go/internal/db/graph/model.NewChunkArtifact`                | is a chunk artifact to insert as a child of its parent artifact.                                                       |
| `go/internal/db/graph/model.NewChunkSummaryArtifact`         | is a chunk summary artifact to insert as a child of its chunk.                                                         |
| `go/internal/db/graph/model.NewEdge`                         | is an edge to insert between two entity IDs.                                                                           |
| `go/internal/db/graph/model.NewEntityGeo`                    | is the geo metadata to store for an entity.                                                                            |
| `go/internal/db/graph/model.NewGeoPending`                   | is a place waiting for the geo manager, to record.                                                                     |
| `go/internal/db/graph/model.NewImage`                        | is an image artifact with its first extraction, stored in one transaction.                                             |
| `go/internal/db/graph/model.NewImageExtraction`              | is what an LLM read from an image, ready to store.                                                                     |
| `go/internal/db/graph/model.NewSeries`                       | is a series to insert or whose metadata to update.                                                                     |
| `go/internal/db/graph/model.NewSeriesAnchor`                 | links a series to an artifact, entity or edge.                                                                         |
| `go/internal/db/graph/model.NewSeriesObservationArtifact`    | is a series observation artifact to insert under the artifact that anchors the series.                                 |
| `go/internal/db/graph/model.NewWebSearchArtifact`            | is a web search result artifact to insert under the artifact the searched entity came from.                            |
| `go/internal/db/graph/model.OntologyEvent`                   | is what grounding one node or edge of a remember call made of it (a row of gb_ontology_events).                        |
| `go/internal/db/graph/model.OntologyEventFilter`             | selects the grounding events of an ontology (artifact, outcome, limit).                                                |
| `go/internal/db/graph/model.Series`                          | is a stored series without its points.                                                                                 |
| `go/internal/db/graph/model.SeriesAnchor`                    | is a stored link between a series and its target.                                                                      |
| `go/internal/db/graph/model.SeriesPoint`                     | is one value of a series at a time.                                                                                    |
| `go/internal/db/graph/model.SessionEdge`                     | is an edge with its dataset and the sessions (of those asked for) it was discovered in.                                |
| `go/internal/db/graph/model.SessionEntity`                   | is an entity with its dataset and the sessions (of those asked for) it was discovered in.                              |
| `go/internal/db/graph/postgres.Tx`                           | is a PostgreSQL graph transaction implementing model.Tx.                                                               |
| `go/internal/db/graph/sqlite.Tx`                             | is a SQLite graph transaction implementing model.Tx.                                                                   |
| `go/internal/db/relational/model.Dataset`                    | describes a dataset.                                                                                                   |
| `go/internal/db/relational/model.Inference`                  | is one recorded invocation of a model (LLM call, embedding, web search or Jev classification) with its usage and cost. |
| `go/internal/db/relational/model.InferenceFilter`            | selects inferences by type, stage, model and reasoning level.                                                          |
| `go/internal/db/relational/model.InferenceGroup`             | sums the inferences sharing a type, stage, model and thinking level.                                                   |
| `go/internal/db/relational/model.InferenceStat`              | sums the recorded inferences of one type.                                                                              |
| `go/internal/db/relational/model.Model`                      | is an AI model record that graph entities and edges reference.                                                         |
| `go/internal/db/relational/model.Ontology`                   | is a stored ontology: its metadata, spec and version.                                                                  |
| `go/internal/db/relational/model.RememberRun`                | is the record of one execution of the remember pipeline, stage by stage.                                               |
| `go/internal/db/relational/model.RememberRunFilter`          | selects remember runs by user, dataset and status.                                                                     |
| `go/internal/db/relational/model.RememberStage`              | records how one stage of a remember run went.                                                                          |
| `go/internal/db/relational/model.RememberStageDef`           | describes a stage of the remember pipeline.                                                                            |
| `go/internal/db/relational/postgres.rememberCol`             | describes a column of the remember runs table and whether it is jsonb.                                                 |
| `go/internal/db/relational/postgres.stageRow`                | holds the columns of one remember stage as scanned from PostgreSQL.                                                    |
| `go/internal/db/relational/sqlite.stageRow`                  | holds the columns of one remember stage as scanned from SQLite.                                                        |
| `go/internal/db/vector.Chromem`                              | is a vector Store backed by the pure-Go chromem-go database.                                                           |
| `go/internal/db/vector.Match`                                | is a similarity search result.                                                                                         |
| `go/internal/db/vector.Pinecone`                             | is a vector Store backed by a Pinecone index via its REST API.                                                         |
| `go/internal/db/vector.QueryOptions`                         | tunes a similarity search (top-k, filter, values).                                                                     |
| `go/internal/db/vector.S3Vectors`                            | is a vector Store backed by Amazon S3 Vectors (one index per dataset).                                                 |
| `go/internal/db/vector.S3VectorsConfig`                      | configures the S3 Vectors store (bucket, region, prefix, dimensions).                                                  |
| `go/internal/db/vector.Stats`                                | describes the vectors of one dataset.                                                                                  |
| `go/internal/db/vector.Vector`                               | is an embedding with an ID and optional metadata.                                                                      |
| `go/internal/db/vector.pcDeleteRequest`                      | is the Pinecone delete request body.                                                                                   |
| `go/internal/db/vector.pcQueryRequest`                       | is the Pinecone query request body.                                                                                    |
| `go/internal/db/vector.pcQueryResponse`                      | is the Pinecone query response body.                                                                                   |
| `go/internal/db/vector.pcUpsertRequest`                      | is the Pinecone upsert request body.                                                                                   |
| `go/internal/db/vector.pcVector`                             | is a vector as sent to or read from Pinecone.                                                                          |
| `go/internal/db/vector.pineconeError`                        | decodes the error body of a Pinecone response.                                                                         |

>>> EVALS

| Struct                                                    | Description                                                                                                            |
| --------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |

>>> GEO

| Struct                                                    | Description                                                                                                            |
| --------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| `go/internal/memory/memory_geo.Func`                         | adapts a function to a Resolver.                                                                                       |
| `go/internal/memory/memory_geo.Job`                          | is one place that remember wants the geo manager to resolve, without waiting for the answer.                           |
| `go/internal/memory/memory_geo.Manager`                      | is the geo manager: one goroutine that asks the resolver for one place at a time, the query queue before the remember queue. |
| `go/internal/memory/memory_geo.ManagerOption`                | customizes NewManager.                                                                                                 |
| `go/internal/memory/memory_geo.NominatimOptions`             | configures the Nominatim resolver.                                                                                     |
| `go/internal/memory/memory_geo.Outcome`                      | is the answer to a Job.                                                                                                |
| `go/internal/memory/memory_geo.Place`                        | is a place a Resolver found.                                                                                           |
| `go/internal/memory/memory_geo.Queue`                        | is the part of the Manager that remember uses.                                                                         |
| `go/internal/memory/memory_geo.Query`                        | is what a Resolver is asked for.                                                                                       |
| `go/internal/memory/memory_geo.cacheEntry`                   | is a cached answer of a Resolver.                                                                                      |
| `go/internal/memory/memory_geo.cached`                       | is a Resolver that remembers the answers of another one.                                                               |
| `go/internal/memory/memory_geo.nominatim`                    | is the Resolver of OpenStreetMap's Nominatim.                                                                          |
| `go/internal/memory/memory_geo.nominatimResult`              | is one element of Nominatim's search answer.                                                                           |

>>> MEMORY

| Struct                                                      | Description                                                                                                            |
| ----------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| `go/internal/memory.DatasetVectorStats`                        | is the state of all the vector indexes of a dataset.                                                                   |
| `go/internal/memory.GraphExport`                               | is a whole dataset graph with its entities and edges.                                                                  |
| `go/internal/memory.IndexStats`                                | is the state of one vector index of a dataset.                                                                         |
| `go/internal/memory/memory_core.ArtifactGraph`                 | is the graph that comes with one artifact of a knowledge dataset.                                                      |
| `go/internal/memory/memory_core.CallOptions`                   | holds the settings of one memory call, from which each pipeline reads what it uses.                                    |
| `go/internal/memory/memory_core.Fact`                          | is the memory layer's view of an edge: a statement with the time it held and its source.                               |
| `go/internal/memory/memory_core.FetchEntity`                   | is the entity a series is fetched for.                                                                                 |
| `go/internal/memory/memory_core.KnowledgeDataset`              | is the artifacts of a dataset and the graphs that come with them, as the classifying training hook gets them.          |
| `go/internal/memory/memory_core.SeriesAnchor`                  | says what a caller-supplied series is anchored to.                                                                     |
| `go/internal/memory/memory_core.SeriesData`                    | is a series returned by a provider.                                                                                    |
| `go/internal/memory/memory_core.SeriesEdge`                    | selects a fact by its endpoint names and relation.                                                                     |
| `go/internal/memory/memory_core.SeriesEntity`                  | selects an entity by name and optionally type.                                                                         |
| `go/internal/memory/memory_core.SeriesFetch`                   | asks Remember to fetch series from registered providers for the entities of a text.                                    |
| `go/internal/memory/memory_core.SeriesFetchRequest`            | is what a provider's fetch callback is asked for.                                                                      |
| `go/internal/memory/memory_core.SeriesPoint`                   | is one value at a time, serialized as a [timestamp, value] pair.                                                       |
| `go/internal/memory/memory_core.SeriesProvider`                | is a registered source of timeseries.                                                                                  |
| `go/internal/memory/memory_core.SeriesSpec`                    | is a timeseries the caller supplies with its points and anchors.                                                       |
| `go/internal/memory/memory_core.ToolTiming`                    | records the model, timing and tokens of a traced step.                                                                 |
| `go/internal/memory/memory_core.Trace`                         | records one Remember, Query or image call as an ATIF trajectory.                                                       |
| `go/internal/memory/memory_core.TrainingDataset`               | is a knowledge dataset (whole or a filtered subset) with the class of each of its graphs.                              |
| `go/internal/memory/memory_core.modelLLM`                      | wraps an LLM to use a stage's model and reasoning level.                                                               |
| `go/internal/memory/memory_core.recordingLLM`                  | wraps an LLM and stores an inference record for every successful call.                                                 |
| `go/internal/memory/memory_core.stageKey`                      | is the context key under which the current pipeline stage is stored.                                                   |
| `go/internal/memory/memory_core.tracingLLM`                    | wraps an LLM and records each call's input and output in the trace.                                                    |
| `go/internal/memory/memory_image.ImageExtraction`              | is what the LLM read from an image.                                                                                    |
| `go/internal/memory/memory_image.ImageResult`                  | summarizes what RememberImage stored.                                                                                  |
| `go/internal/memory/memory_ontology.cached`                    | is the compiled form of one stored ontology at one version.                                                            |
| `go/internal/memory/memory_ontology.prepared`                  | is a parsed and validated ontology document ready to be stored.                                                        |
| `go/internal/memory/memory_ontology.CompiledOntologyStore`     | holds an atomic pointer to the compiled ontology of each (user, ontology), swapped when it is saved.                   |
| `go/internal/memory/memory_ontology/ontospec.AnnotateSummary`  | is the grounding summary of annotate mode.                                                                             |
| `go/internal/memory/memory_ontology/ontospec.ClassCount`       | is how many items resolved to a class or relation.                                                                     |
| `go/internal/memory/memory_ontology/ontospec.ClassDef`         | is a class of an ontology: parents, description, properties and aliases.                                               |
| `go/internal/memory/memory_ontology/ontospec.Counts`           | is how many nodes or edges there were and what became of them.                                                         |
| `go/internal/memory/memory_ontology/ontospec.GroundingSummary` | is what both grounding modes report: mode, ontologies and counts.                                                      |
| `go/internal/memory/memory_ontology/ontospec.InvalidError`     | is the error of a spec with problems; it wraps ErrInvalid.                                                             |
| `go/internal/memory/memory_ontology/ontospec.Issue`            | is one thing wrong with the properties of a node or an edge.                                                           |
| `go/internal/memory/memory_ontology/ontospec.Item`             | is the grounding of one node or edge: outcome, reason and detail.                                                      |
| `go/internal/memory/memory_ontology/ontospec.Link`             | is an edge of an extraction as grounding sees it.                                                                      |
| `go/internal/memory/memory_ontology/ontospec.Node`             | is an entity of an extraction as grounding sees it.                                                                    |
| `go/internal/memory/memory_ontology/ontospec.Part`             | is one ontology to compile, with its Ref.                                                                              |
| `go/internal/memory/memory_ontology/ontospec.Problem`          | is one thing wrong with an ontology spec, with its path.                                                               |
| `go/internal/memory/memory_ontology/ontospec.PropertyDef`      | is a property of an ontology class or relation: type, enum, pattern, required.                                         |
| `go/internal/memory/memory_ontology/ontospec.ReasonCount`      | is how many items have a reason code.                                                                                  |
| `go/internal/memory/memory_ontology/ontospec.Ref`              | says which stored ontology, and which version of it, defines a class or relation.                                      |
| `go/internal/memory/memory_ontology/ontospec.CompiledOntology` | is a compiled (and merged) ontology: hierarchy, alias lookup, validators, extraction schema.                           |
| `go/internal/memory/memory_ontology/ontospec.RelationDef`      | is a relation of an ontology: domain, range, temporal flag, properties and aliases.                                    |
| `go/internal/memory/memory_ontology/ontospec.Spec`             | is an ontology in the YAML/JSON DSL: classes and relations.                                                            |
| `go/internal/memory/memory_ontology/ontospec.StrictSummary`    | is the grounding summary of strict mode, with the dropped ratio.                                                       |
| `go/internal/memory/memory_ontology/ontospec.classInfo`        | is a class of a CompiledOntology with its own and inherited properties.                                                |
| `go/internal/memory/memory_ontology/ontospec.names`            | is a name with its aliases, for collision checks.                                                                      |
| `go/internal/memory/memory_ontology/ontospec.propInfo`         | is a property of a CompiledOntology with its compiled pattern.                                                         |
| `go/internal/memory/memory_ontology/ontospec.relationInfo`     | is a relation of a CompiledOntology with its domain, range and properties.                                             |
| `go/internal/memory/memory_query.Evidence`                     | lists the entities and edges an answer is based on.                                                                    |
| `go/internal/memory/memory_query.QueryPlace`                   | is a place the question of a query mentions (text, kind, query for a geo resolver).                                    |
| `go/internal/memory/memory_query.QueryResult`                  | is the answer to a query together with its supporting evidence.                                                        |
| `go/internal/memory/memory_query.graphContext`                 | is the subgraph handed to the query LLM.                                                                               |
| `go/internal/memory/memory_query.queryContext`                 | is everything the query LLM is given: the memory, the current time and the question.                                   |
| `go/internal/memory/memory_query.queryOutput`                  | is the structured answer the query LLM returns.                                                                        |
| `go/internal/memory/memory_remember.ChunkResult`               | is the result for one chunk of a chunked text, itself an artifact.                                                     |
| `go/internal/memory/memory_remember.Extraction`                | is the structured entities and edges extracted from a block of text.                                                   |
| `go/internal/memory/memory_remember.GeoResult`                 | is the outcome of the geo lookup for one entity of a Remember call that the LLM judged to be a place.                  |
| `go/internal/memory/memory_remember.Manager`                   | is the goroutine that runs queued remember pipeline requests.                                                          |
| `go/internal/memory/memory_remember.Outcome`                   | is what a run of Remember returned, a result or an error.                                                              |
| `go/internal/memory/memory_remember.QueueHooks`                | holds the enqueue and dequeue callbacks of the manager's queue.                                                        |
| `go/internal/memory/memory_remember.Request`                   | asks the manager for one run of Remember.                                                                              |
| `go/internal/memory/memory_remember.Result`                    | summarizes what was stored by Remember.                                                                                |
| `go/internal/memory/memory_remember.SeriesFetchResult`         | is the outcome of fetching series from one provider for one entity.                                                    |
| `go/internal/memory/memory_remember.SeriesObservationResult`   | is the observation made of one series in a Remember call.                                                              |
| `go/internal/memory/memory_remember.SummaryResult`             | is a stored chunk summary, an artifact of its own.                                                                     |
| `go/internal/memory/memory_remember.WebSearchResult`           | is the web search made for one key entity of a Remember call.                                                          |
| `go/internal/memory/memory_remember.candidates`                | holds the stored facts a Remember call compares new facts with, and how they were found.                               |
| `go/internal/memory/memory_remember.chunkPart`                 | says that a stored text is a chunk of a longer one.                                                                    |
| `go/internal/memory/memory_remember.chunkSummary`              | is the summary of a chunk before it is stored.                                                                         |
| `go/internal/memory/memory_remember.chunkVector`               | is a chunk whose text is embedded together with entities and edges.                                                    |
| `go/internal/memory/memory_remember.geoPlace`                  | is the LLM's decision that an entity is a place.                                                                       |
| `go/internal/memory/memory_remember.groundCall`                | is the ontology grounding of one Remember call: the compiled ontology and the mode.                                    |
| `go/internal/memory/memory_remember.grounding`                 | is what the ground_graph stage made of one extraction, written as events by store.                                     |
| `go/internal/memory/memory_remember.job`                       | holds what one Remember call shares between the steps it runs on each text.                                            |
| `go/internal/memory/memory_remember.keyEntity`                 | is an entity of the call that may be searched for on the web.                                                          |
| `go/internal/memory/memory_remember.merger`                    | accumulates the results of a text's chunks into the text's result.                                                     |
| `go/internal/memory/memory_remember.observable`                | is a stored series that an observation may be made of.                                                                 |
| `go/internal/memory/memory_remember.observationPart`           | says that a stored text is the observation of a series.                                                                |
| `go/internal/memory/memory_remember.pendingVectors`            | holds embeddings computed before a transaction commits and written after it.                                           |
| `go/internal/memory/memory_remember.queued`                    | is a queued remember run identified by its run ID and context.                                                         |
| `go/internal/memory/memory_remember.runLog`                    | is the log of one Remember call.                                                                                       |
| `go/internal/memory/memory_remember.runState`                  | is the state shared by the views of a run log.                                                                         |
| `go/internal/memory/memory_remember.seriesAssignment`          | is the LLM's decision to fetch from a provider for an entity.                                                          |
| `go/internal/memory/memory_remember.seriesFetched`             | is the outcome of one series fetch callback.                                                                           |
| `go/internal/memory/memory_remember.similarEntity`             | is a stored entity found by similarity for an endpoint of a new fact.                                                  |
| `go/internal/memory/memory_remember.summaryVector`             | is a chunk summary whose text is embedded next to its chunk's.                                                         |
| `go/internal/memory/memory_remember.webPart`                   | says that a stored text is the result of a web search.                                                                 |
| `go/internal/memory/memory_remember.webSearched`               | is the outcome of the search tool call for one entity.                                                                 |
| `go/internal/memory/memory_temporal.Candidates`                | are the stored facts a Remember call compares its new facts with, and how they were found.                             |
| `go/internal/memory/memory_temporal.Contradiction`             | says that an existing edge can't hold together with a new edge.                                                        |
| `go/internal/memory/memory_temporal.EdgePlan`                  | is the outcome of comparing new edges against existing ones.                                                           |
| `go/internal/memory/memory_temporal.pair`                      | pairs a new edge with the existing edge it is compared to.                                                             |
| `go/internal/memory/memory_timeseries.AnchorResult`            | is one stored series anchor.                                                                                           |
| `go/internal/memory/memory_timeseries.Move`                    | is a change between two consecutive points of a series.                                                                |
| `go/internal/memory/memory_timeseries.Observed`                | describes the series an observation is about.                                                                          |
| `go/internal/memory/memory_timeseries.Result`                  | is one stored series.                                                                                                  |
| `go/internal/memory/memory_timeseries.Stats`                   | summarizes the points of a series, computed in Go and stored as JSON.                                                  |

>>> SARGO

| Struct                                                    | Description                                                                                                            |
| --------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| `go/internal/sargo.APIError`                                 | is an error reply from the sargo server, with its HTTP status and message.                                             |
| `go/internal/sargo.Client`                                   | talks to one sargo server (the model request router in rust/sargo); safe for concurrent use.                           |
| `go/internal/sargo.ContentBlock`                             | is a piece of a message: text, a tool call of the model or the result of a tool.                                       |
| `go/internal/sargo.ErrorResponse`                            | is the body of every error reply of sargo.                                                                             |
| `go/internal/sargo.HealthResponse`                           | is the reply of GET /health of sargo.                                                                                  |
| `go/internal/sargo.Message`                                  | is one turn of the conversation sent to sargo (role and content blocks).                                               |
| `go/internal/sargo.Request`                                  | is one provider-neutral model inference sent to sargo (POST /v1/infer).                                                |
| `go/internal/sargo.Response`                                 | is the reply of sargo to an inference: the answer blocks, the stop reason and the usage.                               |
| `go/internal/sargo.Tool`                                     | is a tool the model may call: its name, description and input schema.                                                  |
| `go/internal/sargo.Usage`                                    | is the token usage (input and output) of a sargo call.                                                                 |

>>> SYS

| Struct                                                    | Description                                                                                                            |
| --------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| `go/internal/sys/buildinfo.Component`                        | is the version information of one program or library.                                                                  |
| `go/internal/sys/config.Config`                              | holds the application configuration, from the TOML file and environment.                                               |
| `go/internal/sys/config.Price`                               | is a model's price in USD per 1M tokens as set in the configuration.                                                   |
| `go/internal/sys/jev.Answer`                                 | is the answer to one Jev question, with fields depending on its type.                                                  |
| `go/internal/sys/jev.Call`                                   | is the timing of one Jev call.                                                                                         |
| `go/internal/sys/jev.Classification`                         | is Jev's judgment of a text.                                                                                           |
| `go/internal/sys/jev.Client`                                 | calls the Jev API.                                                                                                     |
| `go/internal/sys/jev.Question`                               | is a typed question about the state sent to Jev.                                                                       |
| `go/internal/sys/jev.Response`                               | is the result of a Jev evaluation.                                                                                     |
| `go/internal/sys/server.Options`                             | configures the HTTP server.                                                                                            |
| `go/internal/sys/server.EvalRerunEnv`                        | is what the server hands the eval rerunner: plain values and its interfaces, so the rerunner's package need not be imported. |
| `go/internal/sys/ml_sidecar.Client`                             | calls the training ML sidecar's HTTP API.                                                                                 |
| `go/internal/sys/ml_sidecar.HealthResponse`                     | is the body of the ML sidecar's health endpoint.                                                                          |
| `go/internal/sys/ml_sidecar.InferError`                         | is the error of a generation that failed on the ML sidecar.                                                               |
| `go/internal/sys/ml_sidecar.InferRequest`                       | is the body of the ML sidecar's infer request.                                                                            |
| `go/internal/sys/ml_sidecar.InferResponse`                      | is the ML sidecar's answer to an infer request.                                                                           |
| `go/internal/sys/ml_sidecar.StartTrainingJobRequest`            | is the body of the ML sidecar's training job start request.                                                               |
| `go/internal/sys/ml_sidecar.StatusError`                        | is the error for an ML sidecar response with a non-200 status.                                                             |
| `go/internal/sys/ml_sidecar.TrainedModelFile`                   | is one file of a trained model's weights.                                                                              |
| `go/internal/sys/ml_sidecar.TrainedModelInfo`                   | describes the weights a completed training job saved.                                                                  |
| `go/internal/sys/ml_sidecar.TrainingEvent`                      | is one status or progress event of a training job.                                                                     |
| `go/internal/sys/ml_sidecar.TrainingJob`                        | is a training job started on the ML sidecar.                                                                              |

>>> TRAINING

| Struct                                                    | Description                                                                                                            |
| --------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| `go/internal/training.DatasetInfo`                           | is a training dataset as the API shows it, combining its record and manifest.                                          |
| `go/internal/training.DatasetProblem`                        | is a dataset subdirectory that has a manifest but is not usable.                                                       |
| `go/internal/training.Dirs`                                  | are the directories the training endpoints keep files in: datasets, evals and deployed models.                         |
| `go/internal/training.Error`                                 | is a failure of a training operation with its kind.                                                                    |
| `go/internal/training.DeployRequest`                         | is what the caller of DeployModel chooses: the deployer's name and its options.                                        |
| `go/internal/training.DeployTrainedModelRequest`             | is what a trained model deployer is asked to deploy: the model, its local directory and the options.                   |
| `go/internal/training.DeployTrainedModelResult`              | is what a trained model deployer reports: a reference to what it made and details.                                     |
| `go/internal/training.deployUpdates`                         | records the progress messages of one deployment.                                                                           |
| `go/internal/training.FeedEvent`                             | is an ML sidecar event tagged with its run and job as the admin UI receives it.                                            |
| `go/internal/training.FileStats`                             | describes a data file's size, hash and record count.                                                                   |
| `go/internal/training.InferRequest`                          | is a prompt for a trained model.                                                                                       |
| `go/internal/training.InferResult`                           | is a trained model's answer and the ID of the stored request.                                                          |
| `go/internal/training.LocalDataset`                          | is a dataset found in the training datasets directory.                                                                 |
| `go/internal/training.Manifest`                              | is the content of a dataset.toml manifest.                                                                             |
| `go/internal/training.Monitor`                               | follows training jobs and fans their events out to subscribers.                                                        |
| `go/internal/training.Preview`                               | is the beginning of a dataset's data file.                                                                             |
| `go/internal/training.RunEvent`                              | is one event of the feed of an eval run.                                                                   |
| `go/internal/training.RunManager`                            | starts runs of one kind in the background, one at a time per trained model.                                            |
| `go/internal/training.RunOps`                                | holds the storage functions that store and read the runs (of the evals).                                                   |
| `go/internal/training.RunOptions`                            | holds the fields of the request body that starts a run.                                                                |
| `go/internal/training.RunParams`                             | holds the settings a run was started with.                                                                             |
| `go/internal/training.RunSpec`                               | is a run ready to start with its model, config and examples.                                                           |
| `go/internal/training.RunStream`                             | is the live feed of one running run, with its watchers and pending answers.                                            |
| `go/internal/training.RunWatch`                              | is a run and its cases so far, plus a live event feed.                                                                 |
| `go/internal/training.StartJobRequest`                       | is what the caller of StartJob chooses for a training job.                                                             |
| `go/internal/training.Subscription`                          | is a subscriber to the monitor's events, delivered on a channel.                                                       |
| `go/internal/training.TrainedModelDeployer`                  | is a named hook, registered by the embedding program, that deploys trained models.                                      |
| `go/internal/training.runningRun`                            | tracks a running run's ID and cancel function.                                                                         |
| `go/internal/training/db/model.TrainedModel`                 | is the record of the weights a completed training job produced.                                                        |
| `go/internal/training/db/model.TrainedModelDeployment`           | is one stored deployment of a trained model through a deployer.                                                           |
| `go/internal/training/db/model.TrainedModelDeploymentUpdate`     | is one progress message a deployer (or gligabao) reported while a deployment ran.                                        |
| `go/internal/training/db/model.TrainedModelFile`             | is one file of a trained model's weights.                                                                              |
| `go/internal/training/db/model.TrainedModelInference`        | is one stored request to run a prompt through a trained model.                                                         |
| `go/internal/training/db/model.TrainingDataset`              | is the record of a training dataset's JSONL file and its manifest.                                                     |
| `go/internal/training/db/model.TrainingJobEvent`             | is one event of a training job as reported by the ML sidecar.                                                             |
| `go/internal/training/db/model.TrainingJobRun`               | is one training job started on the ML sidecar, updated as its progress arrives.                                           |
| `go/internal/training/db/model.TrainingJobRunUpdate`         | is a partial update of a training job run where only set fields are written.                                           |

>>> TRAINING_AUDIT

| Struct                                                    | Description                                                                                                            |
| --------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| `go/internal/training_audits.Config`                         | holds the settings of the engine that runs an audit (batch size, judge model, callbacks).                              |
| `go/internal/training_audits.Dataset`                        | is a training dataset read for an audit, with its examples and digest.                                                 |
| `go/internal/training_audits.Error`                          | is a failure of an audit operation with a Kind the HTTP handlers map to a status.                                      |
| `go/internal/training_audits.Event`                          | is one event of the live feed of a running audit.                                                                      |
| `go/internal/training_audits.Example`                        | is one record of a training dataset: a question and the answer the model was trained to give.                          |
| `go/internal/training_audits.Feed`                           | is the live feed of one running audit, with its watchers and pending answers.                                          |
| `go/internal/training_audits.Generation`                     | is the model's answer to one question, with its token counts.                                                          |
| `go/internal/training_audits.Manager`                        | starts training data audits in the background, one at a time per trained model.                                        |
| `go/internal/training_audits.Options`                        | holds the fields of the request body that starts an audit.                                                             |
| `go/internal/training_audits.Ops`                            | is the database backend the audit manager works over.                                                                  |
| `go/internal/training_audits.Progress`                       | is the state of a running audit after a judge batch.                                                                   |
| `go/internal/training_audits.RunParams`                      | holds the settings an audit was started with.                                                                          |
| `go/internal/training_audits.Watch`                          | is an audit and its case runs so far, plus a live event feed.                                                          |
| `go/internal/training_audits.judgeCase`                      | is one question/answer pair sent to the judge.                                                                         |
| `go/internal/training_audits.runningAudit`                   | tracks a running audit's ID and cancel function.                                                                       |
| `go/internal/training_audits.verdict`                        | is the judge's score and reason for one case.                                                                          |
| `go/internal/training_audits/api.Handlers`                   | are the HTTP endpoints of the training audits.                                                                         |
| `go/internal/training_audits/audittest.Judge`                | is a fake judge for the audit tests.                                                                                   |
| `go/internal/training_audits/audittest.MLSidecar`              | is a fake ML sidecar for the audit tests.                                                                                 |
| `go/internal/training_audits/core.AuditCaseRun`              | is one dataset example of an audit, asked and judged.                                                                  |
| `go/internal/training_audits/core.AuditRun`                  | is one audit of a trained model over one dataset.                                                                      |
| `go/internal/training_audits/core.AuditStats`                | holds the statistics of an audit as a whole (judged, correct, tokens).                                                 |
| `go/internal/training_audits/core.Counts`                    | counts the case runs of a run by status.                                                                               |
| `go/internal/training_audits/core.Timing`                    | holds the creation, start and end times of a run.                                                                      |
| `go/internal/training_audits/db.Store`                       | holds the functions of a database backend as one value.                                                                |
