# Temporal facts

gligabao follows the bi-temporal model of [Graphiti](https://github.com/getzep/graphiti).

Code: `go/internal/memory/memory_remember` (`Extract`, `Remember`, `Store`), `go/internal/memory/memory_temporal` (reconciliation: `ResolveEdges`, `LoadCandidates`, `StoreEdges`, `FixSpan`), `go/internal/db/graph/{sqlite,postgres}/sql/schema.sql` (tables). What a call did to each fact is logged in [edge-events.md](../edge-events.md).

## Artifacts

See [artifacts.md](../artifacts.md) for the full picture. Every input to `POST /v1/gb/remember` is stored as an **artifact** (a `gb_artifacts` row), a piece of data ingested to be remembered. The request's `kind` field picks the kind: `knowledge` (the default; knowledge that is not strictly episodic) or `episode` (a Graphiti-style episode, anchored in time). The kind is stored but does not change extraction or reconciliation yet: both kinds get the same bi-temporal treatment.

| Column | Meaning |
| ------ | ------- |
| `kind` | `knowledge` (default) or `episode` |
| `text` | The raw input |
| `valid_at` | Event time: when the text was written or observed. This is the request's `reference_time` (default: now). Relative dates in the text are resolved against it. |
| `created_at` | System time: when it was ingested |

## Facts (edges)

Entities (`Alice`, `Acme`) are connected by **edges** (`Alice --works_at--> Acme`), each one a fact with a sentence `description` ("Alice works at Acme.") and two timelines:

| Timeline | Columns | Meaning |
| -------- | ------- | ------- |
| Event time (the world) | `valid_at`, `invalid_at` | When the fact became true / stopped being true. `invalid_at` is `NULL` while the fact is still true. |
| System time (our knowledge) | `created_at`, `expired_at` | When we learned about it / when newer knowledge superseded it. `NULL` `expired_at` means the fact is live. |

Each edge also has `artifact_id`, the artifact it was extracted from. Every artifact that states the edge is also recorded in `gb_edge_artifacts`, and entities are linked to artifacts in `gb_entity_artifacts` (see [remember/remember.md](../remember/remember.md#schema)).

All timestamps are RFC 3339 UTC strings (`2006-01-02T15:04:05Z`).

`valid_at` is always set: it is the date the text states, or the artifact's `valid_at` when the text gives none ("Alice works at Acme", "Alice started working at Globex"). `invalid_at` is only set when the text says the fact ended ("Alice left Acme in June 2024"). Partial dates use their earliest instant (a month becomes the 1st, a year becomes 1 January). Unparseable dates count as missing. If the text gives an end but the start is not before it (for example a start defaulted to the reference time, which is later), the end is kept and `valid_at` is set equal to `invalid_at`: an empty span meaning "start unknown, ended then". The special cases (ended facts, moves, planned changes, duplicates, earlier information) are listed in [temporal-edge-cases.md](temporal-edge-cases.md).

There is no uniqueness on (source, target, relation): a fact can end and later become true again, which is a new row.

## Pipeline

Run by `memory.Remember`:

1. **Extract** (`Extract`, 1 LLM call): the model receives the reference time and the text and returns entities and edges with `description`, `valid_at` and `invalid_at`.
2. **Find candidates** (`memory_temporal.LoadCandidates`): live (not expired) stored edges that touch at least one entity named in the new edges matched by normalized name and, when vectors are on, by similarity of the entity embeddings (aliases), merged by edge ID, newest first, at most 50. See [remember/remember.md](../remember/remember.md#candidate-facts-load_candidates).
3. **Resolve** (`memory_temporal.ResolveEdges`):
   - *Exact repeats* (same normalized source, target and relation as a candidate that has no `invalid_at`) are detected in Go, with no LLM call.
   - The rest are sent to a second LLM call together with the candidates. It returns `duplicates` (same fact, different wording) and `contradictions` (an existing fact can't be true at the same time as a new one). IDs and indexes that weren't in the prompt are dropped.
   - If there are no candidates or nothing is left after the exact-repeat check, this call is skipped.
4. **Store** (`Store`), in one transaction: the artifact, entities, entity-artifact links and edges are written.
   - Duplicates are not inserted again; the existing edge just gets an `invalid_at` if the text says it ended.
   - New edges are inserted with `created_at` = now.
   - Contradictions are applied with the invalidation rule below.

### Invalidation rule

For a new fact N contradicting an existing live fact O (N's start is its `valid_at`):

- If O already ended at or before N's start, or N ended at or before O's start: the periods don't overlap, nothing changes.
- If O started at or before N's start: O is closed with `invalid_at` = N's start and `expired_at` = now.
- If O started after N's start (we received information about an earlier time than what we already know): N is the superseded one, closed with `invalid_at` = O's start and `expired_at` = now.

The closed edge's ID is reported in `invalidated_edges`.

Example: "Alice works at Acme" (artifact at 2023-01-01), then "Alice started working at Globex" (artifact at 2024-03-01):

| id | fact | valid_at | invalid_at | expired_at |
| -- | ---- | -------- | ---------- | ---------- |
| 1 | Alice works at Acme. | 2023-01-01 | 2024-03-01 | (time of the second `remember`) |
| 2 | Alice works at Globex. | 2024-03-01 | | |

## What a call did to the facts

`gb_edges` only holds the final state of a fact. To see how one `remember` call changed it, `memory_temporal.StoreEdges` also appends to the **edge event log**, `gb_edge_events`, in the same transaction: one row for each fact the call created, confirmed, ended, invalidated or superseded, with the fact's `invalid_at` before and after. The table, the events and how to read them are in [edge-events.md](../edge-events.md); the admin UI plots them ([remember/remember.md](../remember/remember.md#admin-ui)).

## Query

`query` sends every retrieved edge to the LLM with its `valid_at` and `invalid_at` plus the current time, but only live ones: an edge that newer knowledge superseded (it has an `expired_at`, as the closed Acme edge of the example above) is never retrieved, so "Where does Alice work now?" is answered from the Globex edge and a question about the past can no longer be answered from the superseded Acme edge. An edge that has an `invalid_at` but no `expired_at` (a fact that is known to have ended) is still sent, and can answer history questions. The model is told that edges without `invalid_at` are still true. Details: [query/query.md](../query/query.md#facts-over-time-and-history). Evidence edges carry the temporal fields too.

## Errors and cost

- Any failing LLM step (extraction, resolve) returns `502` and stores nothing.
- `remember` makes 1 LLM call, or 2 when there are stored facts to compare against.

## Edge cases

The date rules for special cases (a fact with an end but no start, moves and replacements, planned changes, ended versus superseded facts, what `query` sees) are in one place: [temporal-edge-cases.md](temporal-edge-cases.md).

## Limitations

- Contradiction detection is limited to live edges sharing an entity with the new edges, and to the 50 newest.
- A duplicate edge is merged into the stored one; the additional artifact it was seen in is recorded in `gb_edge_artifacts`, but the stored edge keeps its own `artifact_id`, `created_at` and `valid_at`.
- Dates have no precision field: a month-only date is stored as its first instant.
- Timestamps have one-second resolution.
