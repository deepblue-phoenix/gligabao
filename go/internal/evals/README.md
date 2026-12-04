# Evals (`go/internal/evals`)

The evals system: the data model, its storage and the runners. It replaced the old `go/internal/evals` (removed in 0.88.0); its tables are `gb_*`.

**Terms.** An **eval** is a named set of **cases** of one **type** (`knowledge`, `training`). Evals and cases are *definitions* (`EvalDef`, `CaseDef`: stored in the database, reusable); running them makes *runs* (`EvalRun`, `CaseRun`: append-only history). An **experiment** groups evals that are run together (`ExperimentDef`, run as an `ExperimentRun`). The whole vocabulary and the rules of the model are in [`core/doc.go`](core/doc.go).

| Package | What it is |
|---|---|
| [`core`](core) | the data model: plain structs |
| [`db`](db) | the schema and the functions that write and read the records, for SQLite (`db/sqlite`) and PostgreSQL (`db/postgres`); `db.Store` holds the functions of a backend as a value |
| [`evalfile`](evalfile) | reading the evals from their JSON files |
| [`runner`](runner) | what every type shares in running: `UpsertEvalDef` (puts an eval of the files in the database as defs), `EnsureExperiment`, and the recorders of the runs (`RunEval`, `EvalRecorder`, `ExperimentRecorder`) |
| [`knowledge`](knowledge) | the executor of the knowledge evals, its command (`knowledge/cmd`), and the rerun of a case with other models from the admin UI (`Rerunner`) |
| [`training`](training) | the executor of the training evals (the engine and the judge), and its command (`training/cmd`) |

The root package has `Open(backend, *sql.DB)`, which applies the schema (`go/internal/db/dbfull.Open` calls it, so every database of the server and of the runners has the tables; `go/internal/db.Open` alone creates only the knowledge base tables), and `StoreFor(backend)`.

## How an eval runs

1. The evals are read from their files (`build/evals_knowledge/*.json`, `build/evals_training/*.json`; `{name, description?, cases}`; case names are unique within an eval; two evals may use the same one, and a name given alone on the command line that more than one eval has needs the eval named too).
2. `runner.UpsertEvalDef` puts each one in the database: the eval def is created (or updated), and a case def with the metadata of its type for each case (created, rewritten if the file changed, ordered as the file). Cases that were dropped from a file stay in the database (they may have runs), after the others.
3. `runner.RunEval` records an eval run (`running`) and gives an `EvalRecorder` to the executor of the type. The executor runs the cases and records each as a case run with its metadata; the eval run (its `Counts`, cost and metadata) is rewritten as the cases finish, so a run that is going shows its progress. The run ends `completed`, `errored` (the executor could not go on: the model or the judge is down) or `cancelled` (Ctrl-C). A case that fails is an `errored` case run and the run goes on.
4. An experiment run (knowledge: `-experiment`; if not given, named after the eval picked with `-eval`, else with the start time) sums the counts and the cost of its eval runs.

A case run's `Status` says whether it ran to the end and its `Verdict` (`pass` or `fail`) how it went: knowledge passes when every check holds; training when the judge's score is at least `core.TrainingPassScore` (4 of 5).

## Running

`./run_evals.sh` runs either kind (it starts the ML sidecar for the training one if needed):

```
./run_evals.sh [-e eval] [-v] [case ...]              # knowledge: go run ./internal/evals/knowledge/cmd
./run_evals.sh -t training -model ID [-e eval] [-v]   # training:  go run ./internal/evals/training/cmd
```

- **knowledge** needs `ANTHROPIC_API_KEY` and `OPENAI_API_KEY` (the embeddings: remember indexes what it stores and query searches it; the runner does not start without it). It runs each case in process, through the same `remember.Remember` and `query.Run` the HTTP handlers call (no HTTP in between), as the user of `-user` (required), in the eval database (`-db`, default `build/gligabao-eval.db`, never reset; every run of a case has an eval dataset of its own, `r<eval run id>-<case>`). Flags: `-user`, `-config` (default `build/gligabao.toml`, whose `evals_knowledge_dirs` lists the eval directories), `-evals` (repeatable; overrides the config), `-eval`, `-experiment`, `-experiment-desc`, `-models`, `-reasoning`, `-geo` (default on: the eval server has a geo resolver, Nominatim), `-atif`, `-db`, `-v`, `-list-evals`, and for interactive debugging `-commentary` / `-commentary-model` (when a case fails, offer an LLM diagnosis from the failure and the ATIF trajectories; off by default, needs a terminal; see [docs/evals/knowledge.md](../../docs/evals/knowledge.md#eval-commentary-debugging-a-failed-case)). The exit status is 1 if any case did not pass.
- **training** asks a trained model (through the ML sidecar) the questions of an eval and has the LLM judge grade the answers in batches; the run is stored in the database that holds the trained models (`-db`, default `build/gligabao.db`). Flags: `-model`, `-list-models`, `-eval`, `-experiment` (the run is a run of that experiment; default: one named with the start time; `""` for none), `-experiment-desc`, `-config` (its `evals_training_dirs` lists the eval directories), `-evals` (repeatable; overrides the config), `-batch-size`, `-judge-model`, `-max-tokens`, `-temperature`, `-ml-sidecar`, `-db`, `-v`, `-list-evals`. The exit status is 1 if any case is not correct or errored.

Tests (`go test ./internal/evals/...`) use fake LLMs, models and judges, and a temporary SQLite database; the PostgreSQL tests of `db/postgres` run when `POSTGRES_TEST_DSN` is set.

## The server

The admin UI's evals views (`go/internal/api/admin`) and the evals of trained models (`training.Manager` and its handlers in `training/api`, the **Eval** button) read and write these tables.
