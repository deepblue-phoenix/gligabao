# Instructions for coding agents / LLMs

**Layout: the Go code lives in `go/`** (the Go module `github.com/deepblue-phoenix/gligabao/go`; `go.work` at the root lets `go ... ./go/...` run from the root). The other languages have their own directories (`rust/`, `ml_sidecar/`, `clients/`, `admin_ui/`); every `go` command in scripts runs with `go/` as module root. `go/adminui/dist` and `go/sargoembed/bin` are build outputs embedded by Go; `go/sargoembed/config.toml` is a copy of `rust/sargo/config.toml` (a test checks they are equal).

**All new code must be written in the functional-programming style.** Use pure functions, immutable data, and explicit data transformations; avoid mutable shared state, hidden side effects, and imperative loops where a functional form fits. This is mandatory, not a preference.

**Structure code as a little bit of an Erlang programmer too.** Think in small, isolated units that own their state and communicate only through explicit messages (plain data), never by reaching into each other's memory. Dispatch on tagged values with pattern matching on function heads (e.g. `{ok, Value}` / `{error, Reason}`, or the language's closest equivalent), keep each function's clauses total and explicit about the cases it handles. Let failures be visible: prefer to fail fast with a clear reason and recover at a supervising boundary, over defensive code that hides errors or silently continues with bad state. Keep processes/services small and restartable, with state passed in and returned rather than mutated in place.

**Go structs are declared at the top of the file.** In every Go file, put the `type` declarations of structs before the functions, methods and other declarations, so a reader sees the data shapes first.

**Struct literals are pretty printed.** When constructing a struct, write every key/value on its own line, never the whole struct on one line. One-line struct construction is hard to read.

**Function definitions with 2 or more arguments, and function calls with 3 or more arguments, are split per argument.** Keep the first argument on the line of the name, then put each following argument on its own line, indented one level deeper than the line the definition or call starts on. The closing `)` goes after the last argument. This makes the argument list easy to scan at a glance. Calls with 1 or 2 arguments stay on one line.

```go
func newRun(ctx context.Context,
	db *sql.DB,
	userID string) (*Run, error) {

	run, err := store.CreateRun(ctx,
		db,
		userID)
}
```

## Build pipeline: must run natively on every platform

**The build pipeline (`ops/build.py`, and the PyPI packaging `ops/pypi.py`) must run on each platform where the building is done: Linux, macOS and Windows.** A user on Windows must be able to run it on their Windows machine and get the full gligabao package for Windows (`gligabao.exe`, the agent and worker `.exe`, the admin UI, and sargo embedded with `--sargo`); the same holds for macOS and Linux. Rules:

- All build logic (npm, cargo, go, pip/twine, file copies, cleanup) lives in `ops/` (`build.py`, `pypi.py`, the wheel hook `pypi_wheel_platform_tag_hook.py`), written in portable Python (standard library only, `pathlib`/`shutil`/`subprocess` with argument lists; no `sh`, `find`, `cp`, `rm`, `sed`, no shell syntax, no hard-coded `/` paths or executable names without the `.exe` suffix on Windows).
- The shell scripts (`run_build.sh`, ...) are only convenience wrappers for Linux/macOS (and Git Bash). Never put build logic in them: a Windows user without bash must be able to do everything with `python ops/build.py ...` (`py ops/build.py ...`).
- Each platform has its own pipeline function (`build_linux`, `build_macos`, `build_windows`); a change to one must keep the other two working. Anything platform-specific (toolchain, target triple, flags, file suffix) goes in that platform's function or in a pure helper keyed by the target OS.
- Anything that cannot be cross-built (sargo: Rust needs a native toolchain per OS) must fail early with a clear message that says on which OS to run the build, never produce a wrong binary.
- When a build change is made, check it still holds for all three platforms (read the code path of each; run the one you have), and keep `ops/build.py --help` and the README build section accurate.

## Versioning and changelog (required for every change)

This repo is versioned on its own (separately from `../gligabao_int`). The version lives in two files at the repo root:
`VERSION` and `CHANGELOG.md`.

**`VERSION` is repo-wide, not Go-specific.** It describes the whole repo (server, agent, worker, clients, packages), so it stays in the repo root, never in a subdirectory such as `go/`, even though the Go binaries report it. `go:embed` cannot reach outside `go/`, so the build stamps it with `-ldflags -X` (`ops/build.py`, `Dockerfile`; variable `buildinfo.stamped` in `go/internal/sys/buildinfo`); an unstamped build reports `local`. Any new build path that makes a Go binary must stamp it too. Do not create a second copy of it elsewhere, and do not treat it as belonging to the Go module.

- `VERSION`: the current semantic version, one line, no `v` prefix (e.g. `0.2.0`).
- `CHANGELOG.md`: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) format, newest entry first.

With every change that is committed (code, config defaults, API, schema, build; not pure typo fixes in comments):

1. Pick the new version (semver; while `0.x`): **minor** for new features, behaviour changes or anything breaking
   (API, DB schema, config, CLI flags); **patch** for bug fixes, refactors, docs and tests. Use `1.0.0` only when the user says so.
2. Write the new `VERSION` (at the repo root).
3. Add a new section at the top of `CHANGELOG.md`, directly under the intro: `## [x.y.z] - YYYY-MM-DD` with
   `### Added` / `### Changed` / `### Fixed` / `### Removed` subsections as needed. Describe what changed for a
   user/operator in plain words (not the commit message). Never edit or reorder older entries.
4. Run `./run_tests.sh`: `TestVersionMatchesChangelog` fails if `VERSION` is not semver or is not the newest changelog entry.

If several changes land in one working session before a commit, use one version bump for the whole commit.
Do not add an `[Unreleased]` section: the top entry must always match `VERSION`.

A built binary reports the version via `gligabao --version`, `gligabao version` and `GET /version`.

## Naming of errors

A variable, argument or struct field of type `error` is named `err` or ends with `Err` (`parseErr`, `closeErr`, `causeErr`),
never `e`, `perr`, `err1`, `boom`, etc. Package-level sentinel errors keep the Go prefix (`ErrNotFound`, `errBadName`).

## Naming of Go test files

Every Go test file is named `t_<name>_test.go` (the `t_` prefix groups the test files together in directory listings). Keep the `_test.go` suffix, which `go test` needs. Never use a `_` prefix (`_<name>_test.go`): Go ignores files starting with `_`, so those tests silently never run.

## GBerror: tracked errors

`go/internal/sys/errors` has `GBerror`, the unified error for failures that must be tracked: it holds the package, function and stack trace where it happened, an `Op` (symbolic name of the failed operation, one word or several separated by `.`, e.g. `remember.extract`) and a small `Meta` map (unique failure parameters and arguments that help debugging; keep it small). `errors.New(ctx, sink, op, cause, meta)` creates it and stores it in the table `gb_errors` (`errors.SinkFor`; the table is created by `errors.Init`, which `db.Open` calls, so every main cmd has it).

**Create a GBerror only for the most important errors, the ones that are key to be tracked** (a failure of a core pipeline, data loss or corruption, something an operator must see later). Do not use it for ordinary, expected or easily recovered errors (validation, not found, user mistakes, retries that succeed); those stay plain `error`s wrapped with `fmt.Errorf("...: %w", err)`.

## Manifest of every knowledge eval

Every eval file in `build/evals_knowledge/` (`<name>.json`) must have a manifest next to it, `build/evals_knowledge/<name>.md`
(the loaders only read `*.json`, so the manifest is ignored by them). The manifest explains how the eval was generated, so that more
generations (new cases, a variant, a regeneration) are as reproducible as possible. Create it with every new synthetic eval, and update
it when the eval changes (new cases, new rules). Use `build/evals_knowledge/temporal.md` as the template.

It has these headers, in this order:

- `# Manifest: <name>`, then the standard fields as a list: **Name** (the eval and its file), **Creation date** (`YYYY-MM-DD`, with the commit if known), **Summary** (what the eval covers, in a few lines).
- `## Eval dataset generation skill` (the main section): the goal, how it was generated (who/what generated it, the prompts or process, the rules every case follows, naming), the format, how to add or regenerate cases, and the known limits.

Only `temporal` has a manifest for now; add the others when they are next touched (do not backfill them without being asked).

## Roadmap

Anything related to the project roadmap (planned features, plans, priorities, status, design notes for future work) lives in
`docs/roadmap/`. The main list of features/plans is `docs/roadmap/ROADMAP.md`; put any supporting or more detailed roadmap
documents in the same directory and link them from `ROADMAP.md`. Do not scatter roadmap items elsewhere (README, other docs, etc.).
Create `docs/roadmap/ROADMAP.md` if it does not exist yet.

## Database schema files

The database schema is SQL, not Go strings: one `sql/schema.sql` per backend package (`sqlite/` and `postgres/` of `go/internal/db/relational`, `go/internal/db/graph`, `go/internal/training/db`, `go/internal/evals/db`, `go/internal/training_audits/db`, `go/internal/agent_research/db`), kept in a `sql/` subdir of that package (`sql/` holds only `.sql` files, the Go files stay next to it), embedded with `go:embed` (the Go file next to it only runs it). Rules:

- `sql/schema*.sql` is the **final state** of the tables for a new database (idempotent: `CREATE ... IF NOT EXISTS`, in dependency order); other tools read these files (e.g. the schema diagram tool of `../gligabao_int/tools/schema_diagram`, which globs `**/sql/schema*.sql`), so a new table goes into them, not into Go code. Changes needed for an older database go into `sql/upgrade_*.sql` (or the `Upgrade` of the package) and **also** into `sql/schema*.sql`.
- `sql/optional_*.sql` is DDL that is not applied on every start (the geo index).
- Write plain SQL (no Go `Sprintf` placeholders or string splicing, except the one documented in `sql/optional_geo_index.sql` of PostgreSQL); the SQLite and PostgreSQL files of a feature define the same tables, the SQLite one holding the comments that say what the columns mean.
- Keep `docs/listings/db-tables.md` up to date with every table change.

## Leftover tasks (record scoped-out work)

A task often changes some code while related parts are intentionally left unchanged, so the task stays scoped and does not grow too big. That is fine, but the unfinished part must not get lost. Every such set of left-over sub-changes is recorded as a file in the `leftover_tasks/` directory at the repo root, so that an agent can later be pointed at that directory and pick the work up independently.

**When to record:** at the end of a task, if you knowingly left related code, docs, config, schema or tests unchanged that still need changing, or if a known gap or unfinished follow-up remains. Do not record things that are unrelated to the task, or vague ideas nobody asked for.

**Format:**

- One file per set of left-over sub-changes (one unfinished task per file). Name: `leftover_tasks/<YYYY-MM-DD>-<short-kebab-slug>.md`. If the name is taken, choose another slug.
- Each file is self-contained: an agent with no other context must be able to pick it up. Headers, in this order:
  - `# <Title>`: imperative, short (e.g. `Migrate the audit table to the new schema in the sqlite backend`).
  - `**Date**` (`YYYY-MM-DD`), `**Version**` (the `VERSION` it was left at, if the repo is versioned), `**Status**` (`open`).
  - `## Context`: what the finished task changed (files, functions, paths, tables, configs) and why the related parts were left out (the scope reason).
  - `## Remaining work`: a concrete checklist of what still has to change, with file paths and symbols, and the expected end state.
  - `## How to pick it up`: pointers to the relevant code, commands to run (tests, builds), dependencies on other leftover tasks, risks and gotchas, and how to tell it is done.
- Be complete but short: a few paragraphs and checklists. Do not paste large diffs.
- Commit the leftover file in the same commit as the change that left the work undone.

**Managing leftover tasks:**

- When a later task completes a leftover task fully, delete its file in that commit (git history keeps the record, and the commit or changelog entry should mention it). When it is completed partly, update `Remaining work` to what is still open and add a dated line under `## Progress`.
- When a change makes a leftover task obsolete, delete its file in that commit and say so in the changelog if the repo has one.
- Do not edit leftover files that the current task does not complete or obsolete.
- Leftover tasks are unfinished parts of changes, not roadmap items or changelog entries. Do not put them in `CHANGELOG.md`, the README, or the roadmap directory.
- When asked to work on the leftover tasks (or pointed at a file in `leftover_tasks/`), read the file(s), then do the work as a normal task, including the versioning and changelog rules above.
