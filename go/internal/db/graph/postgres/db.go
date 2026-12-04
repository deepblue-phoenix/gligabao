// Package postgres stores the knowledge graph (artifacts, entities, edges) in PostgreSQL tables and runs every SQL
// statement for it. The functions here are reached through the routing functions of package graph and mirror those
// of package sqlite, in the PostgreSQL dialect ($n placeholders, RETURNING, native types).
//
// The tables live in the same database as the relational data (they reference its datasets), so this package
// works on the *sql.DB opened by internal/db/relational/postgres.
package postgres

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/deepblue-phoenix/gligabao/go/internal/db/graph/model"
	rpostgres "github.com/deepblue-phoenix/gligabao/go/internal/db/relational/postgres"
)

//---------------------------------------------------------------------------------------------

// Open applies the graph schema to d, a database opened by relational/postgres.Open.
func Open(d *sql.DB) error {
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	return initSchema(ctx, d)
}

// args collects query parameters and hands out their $n placeholders.
type args []any

func (a *args) add(v any) string {
	*a = append(*a, v)
	return fmt.Sprintf("$%d", len(*a))
}

type scanner interface{ Scan(dest ...any) error }

// nullIfZero is NULL for a zero ID (no such row): how an unrecorded inference is stored.
func nullIfZero(id int64) any {
	if id == 0 {
		return nil
	}
	return id
}

// nullIfEmpty is how an unknown model is stored: NULL, since model_id references gb_models.
func nullIfEmpty(s string) any {
	if s == "" {
		return nil
	}
	return s
}

func utc(n sql.NullTime) *time.Time {
	if !n.Valid {
		return nil
	}
	t := n.Time.UTC()
	return &t
}

//---------------------------------------------------------------------------------------------
// Edges

const edgeColumns = `
	e.id, s.name, t.name, e.relation, e.description,
	e.valid_at, e.invalid_at, e.created_at, e.expired_at, COALESCE(e.model_id, '')`
const edgeFrom = `
	FROM gb_edges e
	JOIN gb_entities s ON s.id = e.source_id
	JOIN gb_entities t ON t.id = e.target_id`

func scanEdge(r scanner) (model.Edge, error) {
	var e model.Edge
	var valid, invalid, created, expired sql.NullTime
	if err := r.Scan(&e.ID,
		&e.Source,
		&e.Target,
		&e.Relation,
		&e.Description,
		&valid,
		&invalid,
		&created,
		&expired,
		&e.ModelID); err != nil {
		return e, err
	}
	e.ValidAt, e.InvalidAt, e.CreatedAt, e.ExpiredAt = utc(valid), utc(invalid), utc(created), utc(expired)
	return e, nil
}

func collectEdges(rows *sql.Rows) ([]model.Edge, error) {
	var out []model.Edge
	for rows.Next() {
		e, err := scanEdge(rows)
		if err != nil {
			return nil, err
		}
		out = append(out, e)
	}
	return out, rows.Err()
}

// LoadCandidateEdges returns live (not expired) edges of the dataset touching at least one entity whose name_key
// is in keys, newest first, at most limit.
func LoadCandidateEdges(ctx context.Context,
	d *sql.DB,
	dsID int64,
	keys []string,
	limit int) ([]model.Edge, error) {
	if len(keys) == 0 {
		return nil, nil
	}
	rows, err := d.QueryContext(ctx,
		`
		SELECT `+edgeColumns+edgeFrom+`
		WHERE e.dataset_id = $1
			AND e.expired_at IS NULL
			AND (s.name_key = ANY($2) OR t.name_key = ANY($2))
		ORDER BY e.id DESC
		LIMIT $3`,
		dsID,
		keys,
		limit)
	if err != nil {
		return nil, fmt.Errorf("load edge candidates: %w", err)
	}
	defer rows.Close()
	return collectEdges(rows)
}

// ListEdges returns every edge of userID's live dataset called name, by ID (expired ones included).
func ListEdges(ctx context.Context,
	d *sql.DB,
	userID,
	name string) ([]model.Edge, error) {
	rows, err := d.QueryContext(ctx,
		`
		SELECT `+edgeColumns+edgeFrom+`
		JOIN gb_datasets ds ON ds.id = e.dataset_id
		WHERE ds.user_id = $1 AND ds.name = $2 AND NOT ds.deleted
		ORDER BY e.id`,
		userID,
		name)
	if err != nil {
		return nil, fmt.Errorf("list edges: %w", err)
	}
	defer rows.Close()
	return collectEdges(rows)
}

// ListEdgesOfDataset returns every edge of the dataset dsID, by ID (expired ones included).
func ListEdgesOfDataset(ctx context.Context,
	d *sql.DB,
	dsID int64) ([]model.Edge, error) {
	rows, err := d.QueryContext(ctx,
		`
		SELECT `+edgeColumns+edgeFrom+`
		WHERE e.dataset_id = $1
		ORDER BY e.id`,
		dsID)
	if err != nil {
		return nil, fmt.Errorf("list edges of dataset: %w", err)
	}
	defer rows.Close()
	return collectEdges(rows)
}

//---------------------------------------------------------------------------------------------
// Query retrieval

// FallbackSeedEntities returns the IDs of the most recently updated entities of the dataset.
func FallbackSeedEntities(ctx context.Context,
	d *sql.DB,
	dsID int64,
	limit int) ([]int64, error) {
	rows, err := d.QueryContext(ctx,
		`
		SELECT id
		FROM gb_entities
		WHERE dataset_id = $1
		ORDER BY updated_at DESC, id DESC
		LIMIT $2`,
		dsID,
		limit)
	if err != nil {
		return nil, err
	}
	return scanIDs(rows)
}

// MatchEntities returns the IDs of the best entities whose name or description mention the query terms.
// queryKey is the normalized (lowercased) query; tokens are its distinct terms.
func MatchEntities(ctx context.Context,
	d *sql.DB,
	dsID int64,
	queryKey string,
	tokens []string,
	limit int) ([]int64, error) {
	var a args
	ds := a.add(dsID)
	// Score: 5 if the full entity name appears in the query; per token, 3 for a name hit and 1 for a description hit.
	qk := a.add(queryKey)
	conds := []string{"strpos(" + qk + "::text, name_key) > 0"}
	score := []string{"(CASE WHEN strpos(" + qk + "::text, name_key) > 0 THEN 5 ELSE 0 END)"}
	for _, t := range tokens {
		p := a.add(t)
		conds = append(conds,
			"strpos(name_key, "+p+"::text) > 0",
			"strpos(lower(description), "+p+"::text) > 0")
		score = append(score,
			"(CASE WHEN strpos(name_key, "+p+"::text) > 0 THEN 3 ELSE 0 END)",
			"(CASE WHEN strpos(lower(description), "+p+"::text) > 0 THEN 1 ELSE 0 END)")
	}
	lim := a.add(limit)
	rows, err := d.QueryContext(ctx,
		`
		SELECT id
		FROM gb_entities
		WHERE dataset_id = `+ds+`
			AND (
				`+strings.Join(conds, "\n\t\t\t\tOR ")+`
			)
		ORDER BY
			(
				`+strings.Join(score, "\n\t\t\t\t+ ")+`
			) DESC,
			updated_at DESC,
			id DESC
		LIMIT `+lim,
		[]any(a)...)
	if err != nil {
		return nil, err
	}
	return scanIDs(rows)
}

// evidenceEdgeColumns and evidenceEdgeFrom are the columns and the joins of the queries that return EvidenceEdges.
const evidenceEdgeColumns = `
			e.id, e.source_id, e.target_id, s.name, t.name, e.relation, e.description, e.artifact_id,
			e.valid_at, e.invalid_at, e.created_at, e.expired_at, COALESCE(e.model_id, '')`

const evidenceEdgeFrom = `
		FROM gb_edges e
		JOIN gb_entities s ON s.id = e.source_id
		JOIN gb_entities t ON t.id = e.target_id`

// EdgesAround returns the live edges (not expired, i.e. not superseded) of the dataset that start or end at one of the entity IDs, newest first.
func EdgesAround(ctx context.Context,
	d *sql.DB,
	dsID int64,
	entityIDs []int64,
	limit int) ([]model.EvidenceEdge, error) {
	rows, err := d.QueryContext(ctx,
		`
		SELECT`+evidenceEdgeColumns+evidenceEdgeFrom+`
		WHERE e.dataset_id = $1
			AND e.expired_at IS NULL
			AND (e.source_id = ANY($2) OR e.target_id = ANY($2))
		ORDER BY e.id DESC
		LIMIT $3`,
		dsID,
		entityIDs,
		limit)
	if err != nil {
		return nil, err
	}
	return scanEvidenceEdges(rows)
}

// EdgesByID returns the live edges (not expired, i.e. not superseded) of the dataset with the given IDs, by ID. IDs that are not
// live edges of the dataset are left out.
func EdgesByID(ctx context.Context,
	d *sql.DB,
	dsID int64,
	ids []int64) ([]model.EvidenceEdge, error) {
	rows, err := d.QueryContext(ctx,
		`
		SELECT`+evidenceEdgeColumns+evidenceEdgeFrom+`
		WHERE e.dataset_id = $1 AND e.expired_at IS NULL AND e.id = ANY($2)
		ORDER BY e.id`,
		dsID,
		ids)
	if err != nil {
		return nil, err
	}
	return scanEvidenceEdges(rows)
}

func scanEvidenceEdges(rows *sql.Rows) ([]model.EvidenceEdge, error) {
	defer rows.Close()
	var out []model.EvidenceEdge
	for rows.Next() {
		var e model.EvidenceEdge
		var mem sql.NullInt64
		var valid, invalid, created, expired sql.NullTime
		if err := rows.Scan(&e.ID,
			&e.SourceID,
			&e.TargetID,
			&e.Source,
			&e.Target,
			&e.Relation,
			&e.Description,
			&mem,
			&valid,
			&invalid,
			&created,
			&expired,
			&e.ModelID); err != nil {
			return nil, err
		}
		e.ValidAt, e.InvalidAt, e.CreatedAt, e.ExpiredAt = utc(valid), utc(invalid), utc(created), utc(expired)
		if mem.Valid {
			e.ArtifactID = &mem.Int64
		}
		out = append(out, e)
	}
	return out, rows.Err()
}

// EntitiesByID returns the entities with the given IDs.
func EntitiesByID(ctx context.Context,
	d *sql.DB,
	ids []int64) ([]model.EvidenceEntity, error) {
	rows, err := d.QueryContext(ctx,
		`
		SELECT id, name, type, description, COALESCE(model_id, '')
		FROM gb_entities
		WHERE id = ANY($1)`,
		ids)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []model.EvidenceEntity
	for rows.Next() {
		var e model.EvidenceEntity
		if err := rows.Scan(&e.ID,
			&e.Name,
			&e.Type,
			&e.Description,
			&e.ModelID); err != nil {
			return nil, err
		}
		out = append(out, e)
	}
	return out, rows.Err()
}

func scanIDs(rows *sql.Rows) ([]int64, error) {
	defer rows.Close()
	var ids []int64
	for rows.Next() {
		var id int64
		if err := rows.Scan(&id); err != nil {
			return nil, err
		}
		ids = append(ids, id)
	}
	return ids, rows.Err()
}

//---------------------------------------------------------------------------------------------
// Inspection (read-only summaries of what is stored; used to verify behaviour, e.g. in tests)

// DatasetCounts returns the number of artifacts (and of those that are chunks), entities and edges in the dataset.
func DatasetCounts(ctx context.Context,
	d *sql.DB,
	dsID int64) (model.Counts, error) {
	var c model.Counts
	err := d.QueryRowContext(ctx,
		`
		SELECT
			(SELECT COUNT(*) FROM gb_artifacts WHERE dataset_id = $1),
			(SELECT COUNT(*) FROM gb_entities WHERE dataset_id = $1),
			(SELECT COUNT(*) FROM gb_edges WHERE dataset_id = $1),
			(SELECT COUNT(*) FROM gb_artifacts WHERE dataset_id = $1 AND chunk_index IS NOT NULL),
			(SELECT COUNT(*) FROM gb_artifacts WHERE dataset_id = $1 AND kind = 'chunk_summary')`,
		dsID).Scan(&c.Artifacts,
		&c.Entities,
		&c.Edges,
		&c.Chunks,
		&c.Summaries)
	return c, err
}

// DatasetStats returns the graph and artifact summary of the dataset (see model.Stats): counts, artifacts per kind and the depth of the
// artifact hierarchy (parent_id), root = 1.
func DatasetStats(ctx context.Context,
	d *sql.DB,
	dsID int64) (model.Stats, error) {
	var st model.Stats
	if err := d.QueryRowContext(ctx,
		`
		SELECT
			(SELECT COUNT(*) FROM gb_entities WHERE dataset_id = $1),
			(SELECT COUNT(*) FROM gb_edges WHERE dataset_id = $1),
			(SELECT COUNT(*) FROM gb_edges WHERE dataset_id = $1 AND expired_at IS NULL AND invalid_at IS NULL),
			(SELECT COUNT(DISTINCT type) FROM gb_entities WHERE dataset_id = $1),
			(SELECT COUNT(DISTINCT relation) FROM gb_edges WHERE dataset_id = $1),
			(SELECT COUNT(*) FROM gb_artifacts WHERE dataset_id = $1),
			(SELECT COUNT(*) FROM gb_artifacts WHERE dataset_id = $1 AND parent_id IS NULL),
			(SELECT COUNT(*) FROM gb_artifacts WHERE dataset_id = $1 AND chunk_index IS NOT NULL),
			(SELECT COUNT(*) FROM gb_artifacts WHERE dataset_id = $1 AND kind = 'chunk_summary')`,
		dsID).Scan(&st.Graph.Entities,
		&st.Graph.Edges,
		&st.Graph.CurrentEdges,
		&st.Graph.EntityTypes,
		&st.Graph.Relations,
		&st.Artifacts.Total,
		&st.Artifacts.Roots,
		&st.Artifacts.Chunks,
		&st.Artifacts.Summaries); err != nil {
		return model.Stats{}, fmt.Errorf("dataset stats: %w", err)
	}
	st.Graph.ExpiredEdges = st.Graph.Edges - st.Graph.CurrentEdges
	rows, err := d.QueryContext(ctx,
		`
		SELECT kind, COUNT(*) AS n FROM gb_artifacts
		WHERE dataset_id = $1
		GROUP BY kind
		ORDER BY n DESC, kind`,
		dsID)
	if err != nil {
		return model.Stats{}, fmt.Errorf("dataset stats kinds: %w", err)
	}
	defer rows.Close()
	st.Artifacts.ByKind = []model.KindCount{}
	for rows.Next() {
		var k model.KindCount
		if err := rows.Scan(&k.Kind, &k.Count); err != nil {
			return model.Stats{}, err
		}
		st.Artifacts.ByKind = append(st.Artifacts.ByKind, k)
	}
	if err := rows.Err(); err != nil {
		return model.Stats{}, err
	}
	if err := d.QueryRowContext(ctx,
		`
		WITH RECURSIVE tree(id, depth) AS (
			SELECT id, 1 FROM gb_artifacts WHERE dataset_id = $1 AND parent_id IS NULL
			UNION ALL
			SELECT a.id, tree.depth + 1 FROM gb_artifacts a JOIN tree ON a.parent_id = tree.id
		)
		SELECT COALESCE(MAX(depth), 0), COALESCE(AVG(depth), 0)::float8 FROM tree`,
		dsID).Scan(&st.Artifacts.MaxDepth,
		&st.Artifacts.AvgDepth); err != nil {
		return model.Stats{}, fmt.Errorf("dataset stats depth: %w", err)
	}
	return st, nil
}

const artifactColumns = `
		a.id, a.dataset_id, a.kind, a.text, COALESCE(a.session_id, ''), a.valid_at, a.created_at,
			COALESCE(a.parent_id, 0), COALESCE(a.chunk_index, 0), COALESCE(a.start_offset, 0), COALESCE(a.end_offset, 0), COALESCE(a.tokens, 0), COALESCE(a.query, ''), COALESCE(a.series_id, 0),
			COALESCE(a.inference_id, 0)`

// ListArtifacts returns the artifacts of the dataset by ID.
func ListArtifacts(ctx context.Context,
	d *sql.DB,
	dsID int64) ([]model.Artifact, error) {
	rows, err := d.QueryContext(ctx,
		`
		SELECT`+artifactColumns+`
		FROM gb_artifacts a
		WHERE a.dataset_id = $1
		ORDER BY a.id`,
		dsID)
	if err != nil {
		return nil, err
	}
	return scanArtifacts(rows)
}

// ArtifactsByID returns the artifacts of the dataset with the given IDs, by ID. IDs that are not artifacts of the dataset are left out.
func ArtifactsByID(ctx context.Context,
	d *sql.DB,
	dsID int64,
	ids []int64) ([]model.Artifact, error) {
	rows, err := d.QueryContext(ctx,
		`
		SELECT`+artifactColumns+`
		FROM gb_artifacts a
		WHERE a.dataset_id = $1 AND a.id = ANY($2)
		ORDER BY a.id`,
		dsID,
		ids)
	if err != nil {
		return nil, err
	}
	return scanArtifacts(rows)
}

func scanArtifacts(rows *sql.Rows) ([]model.Artifact, error) {
	defer rows.Close()
	var out []model.Artifact
	for rows.Next() {
		var m model.Artifact
		var valid, created time.Time
		if err := rows.Scan(&m.ID,
			&m.DatasetID,
			&m.Kind,
			&m.Text,
			&m.SessionID,
			&valid,
			&created,
			&m.ParentID,
			&m.ChunkIndex,
			&m.StartOffset,
			&m.EndOffset,
			&m.Tokens,
			&m.Query,
			&m.SeriesID,
			&m.InferenceID); err != nil {
			return nil, err
		}
		m.ValidAt, m.CreatedAt = valid.UTC(), created.UTC()
		out = append(out, m)
	}
	return out, rows.Err()
}

// ListEdgeEvents returns the edge events of the artifact and of its descendants (the artifacts that hang off it through
// parent_id, at any depth), oldest first, each with its edge.
func ListEdgeEvents(ctx context.Context,
	d *sql.DB,
	artifactID int64) ([]model.EdgeEvent, error) {
	rows, err := d.QueryContext(ctx,
		`
		WITH RECURSIVE tree(id) AS (
			SELECT id FROM gb_artifacts WHERE id = $1
			UNION
			SELECT a.id FROM gb_artifacts a JOIN tree ON a.parent_id = tree.id
		)
		SELECT ev.id, ev.dataset_id, ev.edge_id, COALESCE(ev.artifact_id, 0), ev.event, ev.invalid_at_before, ev.invalid_at_after,
			COALESCE(ev.caused_by_edge_id, 0), ev.created_at, `+edgeColumns+`
		FROM gb_edge_events ev
		JOIN gb_edges e ON e.id = ev.edge_id
		JOIN gb_entities s ON s.id = e.source_id
		JOIN gb_entities t ON t.id = e.target_id
		WHERE ev.artifact_id IN (SELECT id FROM tree)
		ORDER BY ev.id`,
		artifactID)
	if err != nil {
		return nil, fmt.Errorf("list edge events: %w", err)
	}
	defer rows.Close()
	out := []model.EdgeEvent{}
	for rows.Next() {
		var ev model.EdgeEvent
		var e model.Edge
		var before, after, valid, invalid, ecreated, expired sql.NullTime
		var created time.Time
		if err := rows.Scan(&ev.ID,
			&ev.DatasetID,
			&ev.EdgeID,
			&ev.ArtifactID,
			&ev.Event,
			&before,
			&after,
			&ev.CausedByEdgeID,
			&created,
			&e.ID,
			&e.Source,
			&e.Target,
			&e.Relation,
			&e.Description,
			&valid,
			&invalid,
			&ecreated,
			&expired,
			&e.ModelID); err != nil {
			return nil, err
		}
		ev.InvalidAtBefore, ev.InvalidAtAfter, ev.CreatedAt = utc(before), utc(after), created.UTC()
		e.ValidAt, e.InvalidAt, e.CreatedAt, e.ExpiredAt = utc(valid), utc(invalid), utc(ecreated), utc(expired)
		ev.Edge = &e
		out = append(out, ev)
	}
	return out, rows.Err()
}

// ListEdgeArtifacts returns the edge-to-artifact links of the dataset, by edge ID then artifact ID.
func ListEdgeArtifacts(ctx context.Context,
	d *sql.DB,
	dsID int64) ([]model.EdgeArtifact, error) {
	rows, err := d.QueryContext(ctx,
		`
		SELECT ea.edge_id, ea.artifact_id
		FROM gb_edge_artifacts ea
		JOIN gb_edges e ON e.id = ea.edge_id
		WHERE e.dataset_id = $1
		ORDER BY ea.edge_id, ea.artifact_id`,
		dsID)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []model.EdgeArtifact
	for rows.Next() {
		var l model.EdgeArtifact
		if err := rows.Scan(&l.EdgeID, &l.ArtifactID); err != nil {
			return nil, err
		}
		out = append(out, l)
	}
	return out, rows.Err()
}

// ListEntityArtifacts returns the entity-to-artifact links of the dataset, by entity ID then artifact ID.
func ListEntityArtifacts(ctx context.Context,
	d *sql.DB,
	dsID int64) ([]model.EntityArtifact, error) {
	rows, err := d.QueryContext(ctx,
		`
		SELECT ea.entity_id, ea.artifact_id
		FROM gb_entity_artifacts ea
		JOIN gb_entities e ON e.id = ea.entity_id
		WHERE e.dataset_id = $1
		ORDER BY ea.entity_id, ea.artifact_id`,
		dsID)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []model.EntityArtifact
	for rows.Next() {
		var l model.EntityArtifact
		if err := rows.Scan(&l.EntityID, &l.ArtifactID); err != nil {
			return nil, err
		}
		out = append(out, l)
	}
	return out, rows.Err()
}

// ListEntitySessions returns the entity-to-session links of the dataset, by entity ID then session ID.
func ListEntitySessions(ctx context.Context,
	d *sql.DB,
	dsID int64) ([]model.EntitySession, error) {
	rows, err := d.QueryContext(ctx,
		`
		SELECT es.entity_id, es.session_id
		FROM gb_entity_sessions es
		JOIN gb_entities e ON e.id = es.entity_id
		WHERE e.dataset_id = $1
		ORDER BY es.entity_id, es.session_id`,
		dsID)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []model.EntitySession
	for rows.Next() {
		var l model.EntitySession
		if err := rows.Scan(&l.EntityID, &l.SessionID); err != nil {
			return nil, err
		}
		out = append(out, l)
	}
	return out, rows.Err()
}

// ListEdgeSessions returns the edge-to-session links of the dataset, by edge ID then session ID.
func ListEdgeSessions(ctx context.Context,
	d *sql.DB,
	dsID int64) ([]model.EdgeSession, error) {
	rows, err := d.QueryContext(ctx,
		`
		SELECT es.edge_id, es.session_id
		FROM gb_edge_sessions es
		JOIN gb_edges e ON e.id = es.edge_id
		WHERE e.dataset_id = $1
		ORDER BY es.edge_id, es.session_id`,
		dsID)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []model.EdgeSession
	for rows.Next() {
		var l model.EdgeSession
		if err := rows.Scan(&l.EdgeID, &l.SessionID); err != nil {
			return nil, err
		}
		out = append(out, l)
	}
	return out, rows.Err()
}

// ArtifactEntities returns the entities linked to the artifact (gb_entity_artifacts) and, with withChunks, to its chunks
// (the artifacts whose parent it is and that have a chunk_index), by ID. An entity linked to several of them is returned once.
func ArtifactEntities(ctx context.Context,
	d *sql.DB,
	dsID,
	artifactID int64,
	withChunks bool) ([]model.EvidenceEntity, error) {
	rows, err := d.QueryContext(ctx,
		`
		SELECT en.id, en.name, en.type, en.description, COALESCE(en.model_id, ''),
			en.ontology_version, en.ontology_class, en.ontology_valid, en.origin_type
		FROM gb_entities en
		WHERE en.dataset_id = $1 AND en.id IN (
			SELECT ea.entity_id
			FROM gb_entity_artifacts ea
			JOIN gb_artifacts a ON a.id = ea.artifact_id
			WHERE a.dataset_id = $1 AND (a.id = $2 OR ($3 AND a.parent_id = $2 AND a.chunk_index IS NOT NULL)))
		ORDER BY en.id`,
		dsID,
		artifactID,
		withChunks)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []model.EvidenceEntity
	for rows.Next() {
		var e model.EvidenceEntity
		var version sql.NullInt64
		var class, origin sql.NullString
		var valid sql.NullBool
		if err := rows.Scan(&e.ID,
			&e.Name,
			&e.Type,
			&e.Description,
			&e.ModelID,
			&version,
			&class,
			&valid,
			&origin); err != nil {
			return nil, err
		}
		if version.Valid || class.Valid || valid.Valid || origin.Valid {
			e.Ontology = &model.Grounding{
				Class:      class.String,
				Version:    int(version.Int64),
				Valid:      valid.Bool,
				OriginType: origin.String,
			}
		}
		out = append(out, e)
	}
	return out, rows.Err()
}

// ArtifactEdges returns the edges (expired ones included) linked to the artifact (gb_edge_artifacts: the ones it created and
// the ones it restated) and, with withChunks, to its chunks, by ID. An edge linked to several of them is returned once.
func ArtifactEdges(ctx context.Context,
	d *sql.DB,
	dsID,
	artifactID int64,
	withChunks bool) ([]model.EvidenceEdge, error) {
	rows, err := d.QueryContext(ctx,
		`
		SELECT`+evidenceEdgeColumns+evidenceEdgeFrom+`
		WHERE e.dataset_id = $1 AND e.id IN (
			SELECT ea.edge_id
			FROM gb_edge_artifacts ea
			JOIN gb_artifacts a ON a.id = ea.artifact_id
			WHERE a.dataset_id = $1 AND (a.id = $2 OR ($3 AND a.parent_id = $2 AND a.chunk_index IS NOT NULL)))
		ORDER BY e.id`,
		dsID,
		artifactID,
		withChunks)
	if err != nil {
		return nil, err
	}
	return scanEvidenceEdges(rows)
}

// ListEntities returns the entities of the dataset by ID.
func ListEntities(ctx context.Context,
	d *sql.DB,
	dsID int64) ([]model.EvidenceEntity, error) {
	rows, err := d.QueryContext(ctx,
		`
		SELECT id, name, type, description, COALESCE(model_id, '')
		FROM gb_entities
		WHERE dataset_id = $1
		ORDER BY id`,
		dsID)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []model.EvidenceEntity
	for rows.Next() {
		var e model.EvidenceEntity
		if err := rows.Scan(&e.ID,
			&e.Name,
			&e.Type,
			&e.Description,
			&e.ModelID); err != nil {
			return nil, err
		}
		out = append(out, e)
	}
	return out, rows.Err()
}

// ListGraphEdges returns every edge of the dataset (expired ones included) with its endpoint IDs and names, by ID.
func ListGraphEdges(ctx context.Context,
	d *sql.DB,
	dsID int64) ([]model.EvidenceEdge, error) {
	rows, err := d.QueryContext(ctx,
		`
		SELECT
			e.id, e.source_id, e.target_id, s.name, t.name, e.relation, e.description, e.artifact_id,
			e.valid_at, e.invalid_at, e.created_at, e.expired_at, COALESCE(e.model_id, '')
		FROM gb_edges e
		JOIN gb_entities s ON s.id = e.source_id
		JOIN gb_entities t ON t.id = e.target_id
		WHERE e.dataset_id = $1
		ORDER BY e.id`,
		dsID)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []model.EvidenceEdge
	for rows.Next() {
		var e model.EvidenceEdge
		var mem sql.NullInt64
		var valid, invalid, created, expired sql.NullTime
		if err := rows.Scan(&e.ID,
			&e.SourceID,
			&e.TargetID,
			&e.Source,
			&e.Target,
			&e.Relation,
			&e.Description,
			&mem,
			&valid,
			&invalid,
			&created,
			&expired,
			&e.ModelID); err != nil {
			return nil, err
		}
		e.ValidAt, e.InvalidAt, e.CreatedAt, e.ExpiredAt = utc(valid), utc(invalid), utc(created), utc(expired)
		if mem.Valid {
			e.ArtifactID = &mem.Int64
		}
		out = append(out, e)
	}
	return out, rows.Err()
}

// CountCrossDatasetEdges returns the number of edges whose dataset differs from that of one of their endpoints
// (always 0 unless datasets leak into each other).
func CountCrossDatasetEdges(ctx context.Context,
	d *sql.DB) (int, error) {
	var n int
	err := d.QueryRowContext(ctx, `
		SELECT COUNT(*)
		FROM gb_edges e
		JOIN gb_entities s ON s.id = e.source_id
		JOIN gb_entities t ON t.id = e.target_id
		WHERE e.dataset_id <> s.dataset_id
			OR e.dataset_id <> t.dataset_id`).Scan(&n)
	return n, err
}

//---------------------------------------------------------------------------------------------
// Transactions

// Tx is a PostgreSQL transaction; it implements model.Tx.
type Tx struct{ tx *sql.Tx }

var _ model.Tx = (*Tx)(nil)

// Begin starts a transaction.
func Begin(ctx context.Context,
	d *sql.DB) (*Tx, error) {
	tx, err := d.BeginTx(ctx, nil)
	if err != nil {
		return nil, err
	}
	return &Tx{tx}, nil
}

func (t *Tx) Commit() error   { return t.tx.Commit() }
func (t *Tx) Rollback() error { return t.tx.Rollback() }

func (t *Tx) InsertArtifact(ctx context.Context,
	dsID int64,
	kind,
	text,
	sessionID string,
	validAt,
	createdAt time.Time) (int64, error) {
	var id int64
	err := t.tx.QueryRowContext(ctx,
		`
		INSERT INTO gb_artifacts (dataset_id, kind, text, session_id, valid_at, created_at)
		VALUES ($1, $2, $3, $4, $5, $6)
		RETURNING id`,
		dsID,
		kind,
		text,
		nullIfEmpty(sessionID),
		validAt.UTC(),
		createdAt.UTC()).Scan(&id)
	if err != nil {
		return 0, fmt.Errorf("insert artifact: %w", err)
	}
	return id, nil
}

func (t *Tx) InsertChunkArtifact(ctx context.Context,
	c model.NewChunkArtifact) (int64, error) {
	var id int64
	err := t.tx.QueryRowContext(ctx,
		`
		INSERT INTO gb_artifacts (dataset_id, kind, text, session_id, parent_id, chunk_index, start_offset, end_offset, tokens, valid_at, created_at)
		VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
		RETURNING id`,
		c.DatasetID,
		c.Kind,
		c.Text,
		nullIfEmpty(c.SessionID),
		c.ParentID,
		c.ChunkIndex,
		c.StartOffset,
		c.EndOffset,
		c.Tokens,
		c.ValidAt.UTC(),
		c.CreatedAt.UTC()).Scan(&id)
	if err != nil {
		return 0, fmt.Errorf("insert chunk %d of artifact %d: %w",
			c.ChunkIndex,
			c.ParentID,
			err)
	}
	return id, nil
}

func (t *Tx) InsertWebSearchArtifact(ctx context.Context,
	w model.NewWebSearchArtifact) (int64, error) {
	var id int64
	err := t.tx.QueryRowContext(ctx,
		`
		INSERT INTO gb_artifacts (dataset_id, kind, text, session_id, parent_id, query, valid_at, created_at)
		VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
		RETURNING id`,
		w.DatasetID,
		model.ArtifactWebSearch,
		w.Text,
		nullIfEmpty(w.SessionID),
		w.ParentID,
		w.Query,
		w.ValidAt.UTC(),
		w.CreatedAt.UTC()).Scan(&id)
	if err != nil {
		return 0, fmt.Errorf("insert web search of artifact %d: %w",
			w.ParentID,
			err)
	}
	return id, nil
}

func (t *Tx) InsertChunkSummaryArtifact(ctx context.Context,
	s model.NewChunkSummaryArtifact) (int64, error) {
	var id int64
	err := t.tx.QueryRowContext(ctx,
		`
		INSERT INTO gb_artifacts (dataset_id, kind, text, session_id, parent_id, inference_id, valid_at, created_at)
		VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
		RETURNING id`,
		s.DatasetID,
		model.ArtifactChunkSummary,
		s.Text,
		nullIfEmpty(s.SessionID),
		s.ParentID,
		nullIfZero(s.InferenceID),
		s.ValidAt.UTC(),
		s.CreatedAt.UTC()).Scan(&id)
	if err != nil {
		return 0, fmt.Errorf("insert summary of chunk %d: %w",
			s.ParentID,
			err)
	}
	return id, nil
}

func (t *Tx) InsertSeriesObservationArtifact(ctx context.Context,
	o model.NewSeriesObservationArtifact) (int64, error) {
	var id int64
	err := t.tx.QueryRowContext(ctx,
		`
		INSERT INTO gb_artifacts (dataset_id, kind, text, session_id, parent_id, query, series_id, valid_at, created_at)
		VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
		RETURNING id`,
		o.DatasetID,
		model.ArtifactSeriesObservation,
		o.Text,
		nullIfEmpty(o.SessionID),
		o.ParentID,
		o.Query,
		o.SeriesID,
		o.ValidAt.UTC(),
		o.CreatedAt.UTC()).Scan(&id)
	if err != nil {
		return 0, fmt.Errorf("insert observation of series %d: %w",
			o.SeriesID,
			err)
	}
	return id, nil
}

func (t *Tx) LinkEdge(ctx context.Context,
	edgeID,
	artifactID int64) error {
	if _, err := t.tx.ExecContext(ctx,
		`
		INSERT INTO gb_edge_artifacts (edge_id, artifact_id)
		VALUES ($1, $2)
		ON CONFLICT (edge_id, artifact_id) DO NOTHING`,
		edgeID,
		artifactID); err != nil {
		return fmt.Errorf("link edge %d to artifact %d: %w",
			edgeID,
			artifactID,
			err)
	}
	return nil
}

func (t *Tx) LinkEntity(ctx context.Context,
	entityID,
	artifactID int64) error {
	if _, err := t.tx.ExecContext(ctx,
		`
		INSERT INTO gb_entity_artifacts (entity_id, artifact_id)
		VALUES ($1, $2)
		ON CONFLICT (entity_id, artifact_id) DO NOTHING`,
		entityID,
		artifactID); err != nil {
		return fmt.Errorf("link entity %d to artifact %d: %w",
			entityID,
			artifactID,
			err)
	}
	return nil
}

func (t *Tx) LinkEdgeSession(ctx context.Context,
	edgeID int64,
	sessionID string) error {
	if _, err := t.tx.ExecContext(ctx,
		`
		INSERT INTO gb_edge_sessions (edge_id, session_id)
		VALUES ($1, $2)
		ON CONFLICT (edge_id, session_id) DO NOTHING`,
		edgeID,
		sessionID); err != nil {
		return fmt.Errorf("link edge %d to session %q: %w",
			edgeID,
			sessionID,
			err)
	}
	return nil
}

func (t *Tx) LinkEntitySession(ctx context.Context,
	entityID int64,
	sessionID string) error {
	if _, err := t.tx.ExecContext(ctx,
		`
		INSERT INTO gb_entity_sessions (entity_id, session_id)
		VALUES ($1, $2)
		ON CONFLICT (entity_id, session_id) DO NOTHING`,
		entityID,
		sessionID); err != nil {
		return fmt.Errorf("link entity %d to session %q: %w",
			entityID,
			sessionID,
			err)
	}
	return nil
}

func (t *Tx) UpsertEntity(ctx context.Context,
	dsID int64,
	e model.Entity,
	nameKey string) (int64, error) {
	var id int64
	ontVersion, ontClass, ontValid, ontOriginType := groundingColumns(e.Ontology)
	err := t.tx.QueryRowContext(ctx,
		`
		INSERT INTO gb_entities (dataset_id, name, name_key, type, description, model_id, ontology_version, ontology_class, ontology_valid, origin_type)
		VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
		ON CONFLICT (dataset_id, name_key, type) DO UPDATE SET
			-- a mention that was grounded replaces the grounding of the stored row; one that was not leaves it
			ontology_version = COALESCE(EXCLUDED.ontology_version, gb_entities.ontology_version),
			ontology_class   = CASE WHEN EXCLUDED.ontology_version IS NOT NULL THEN EXCLUDED.ontology_class ELSE gb_entities.ontology_class END,
			ontology_valid   = COALESCE(EXCLUDED.ontology_valid, gb_entities.ontology_valid),
			origin_type  = COALESCE(EXCLUDED.origin_type, gb_entities.origin_type),
			-- model_id follows the description: it is the model that wrote the stored state.
			model_id    = CASE
				WHEN EXCLUDED.description <> '' OR gb_entities.model_id IS NULL THEN EXCLUDED.model_id
				ELSE gb_entities.model_id
			END,
			description = CASE
				WHEN EXCLUDED.description <> '' THEN EXCLUDED.description
				ELSE gb_entities.description
			END,
			updated_at  = `+rpostgres.SQLNow+`
		RETURNING id`,
		dsID,
		e.Name,
		nameKey,
		e.Type,
		e.Description,
		nullIfEmpty(e.ModelID),
		ontVersion,
		ontClass,
		ontValid,
		ontOriginType).Scan(&id)
	if err != nil {
		return 0, fmt.Errorf("upsert entity %q: %w",
			e.Name,
			err)
	}
	return id, nil
}

func (t *Tx) FindEntityID(ctx context.Context,
	dsID int64,
	nameKey string) (int64, error) {
	var id int64
	err := t.tx.QueryRowContext(ctx,
		`
		SELECT id
		FROM gb_entities
		WHERE dataset_id = $1 AND name_key = $2
		ORDER BY id
		LIMIT 1`,
		dsID,
		nameKey).Scan(&id)
	if errors.Is(err, sql.ErrNoRows) {
		return 0, model.ErrNotFound
	}
	return id, err
}

func (t *Tx) GetEntity(ctx context.Context,
	dsID,
	id int64) (*model.EvidenceEntity, error) {
	e := &model.EvidenceEntity{}
	err := t.tx.QueryRowContext(ctx,
		`
		SELECT id, name, type, description, COALESCE(model_id, '')
		FROM gb_entities
		WHERE dataset_id = $1 AND id = $2`,
		dsID,
		id).Scan(&e.ID,
		&e.Name,
		&e.Type,
		&e.Description,
		&e.ModelID)
	if errors.Is(err, sql.ErrNoRows) {
		return nil, model.ErrNotFound
	}
	if err != nil {
		return nil, fmt.Errorf("get entity %d: %w",
			id,
			err)
	}
	return e, nil
}

func (t *Tx) InsertEdge(ctx context.Context,
	e model.NewEdge) (int64, error) {
	ontVersion, ontClass, ontValid, ontOriginType := groundingColumns(e.Ontology)
	var invalid any
	if e.InvalidAt != nil {
		invalid = e.InvalidAt.UTC()
	}
	var id int64
	err := t.tx.QueryRowContext(ctx,
		`
		INSERT INTO gb_edges (dataset_id, source_id, target_id, relation, description, valid_at, invalid_at, created_at, artifact_id, model_id,
			ontology_version, ontology_class, ontology_valid, origin_type)
		VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14)
		RETURNING id`,
		e.DatasetID,
		e.SourceID,
		e.TargetID,
		e.Relation,
		e.Description,
		e.ValidAt.UTC(),
		invalid,
		e.CreatedAt.UTC(),
		e.ArtifactID,
		nullIfEmpty(e.ModelID),
		ontVersion,
		ontClass,
		ontValid,
		ontOriginType).Scan(&id)
	if err != nil {
		return 0, fmt.Errorf("insert edge: %w", err)
	}
	return id, nil
}

func (t *Tx) MergeDuplicateEdge(ctx context.Context,
	dsID,
	id int64,
	invalidAt *time.Time) error {
	var invalid any
	if invalidAt != nil {
		invalid = invalidAt.UTC()
	}
	if _, err := t.tx.ExecContext(ctx,
		`
		UPDATE gb_edges
		SET invalid_at = COALESCE(invalid_at, $1::timestamptz)
		WHERE id = $2 AND dataset_id = $3`,
		invalid,
		id,
		dsID); err != nil {
		return fmt.Errorf("merge duplicate edge: %w", err)
	}
	return nil
}

func (t *Tx) InsertEdgeEvent(ctx context.Context,
	e model.EdgeEvent) error {
	var before, after any
	if e.InvalidAtBefore != nil {
		before = e.InvalidAtBefore.UTC()
	}
	if e.InvalidAtAfter != nil {
		after = e.InvalidAtAfter.UTC()
	}
	if _, err := t.tx.ExecContext(ctx,
		`
		INSERT INTO gb_edge_events (dataset_id, edge_id, artifact_id, event, invalid_at_before, invalid_at_after, caused_by_edge_id, created_at)
		VALUES ($1, $2, $3, $4, $5, $6, $7, $8)`,
		e.DatasetID,
		e.EdgeID,
		nullIfZero(e.ArtifactID),
		e.Event,
		before,
		after,
		nullIfZero(e.CausedByEdgeID),
		e.CreatedAt.UTC()); err != nil {
		return fmt.Errorf("insert edge event: %w", err)
	}
	return nil
}

func (t *Tx) GetEdge(ctx context.Context,
	dsID,
	id int64) (*model.Edge, error) {
	e, err := scanEdge(t.tx.QueryRowContext(ctx,
		`
		SELECT `+edgeColumns+edgeFrom+`
		WHERE e.id = $1 AND e.dataset_id = $2`,
		id,
		dsID))
	if errors.Is(err, sql.ErrNoRows) {
		return nil, fmt.Errorf("load edge %d: %w",
			id,
			model.ErrNotFound)
	}
	if err != nil {
		return nil, fmt.Errorf("load edge %d: %w",
			id,
			err)
	}
	return &e, nil
}

func (t *Tx) InvalidateEdge(ctx context.Context,
	id int64,
	invalidAt,
	expiredAt time.Time) error {
	if _, err := t.tx.ExecContext(ctx,
		`
		UPDATE gb_edges
		SET invalid_at = $1, expired_at = $2
		WHERE id = $3`,
		invalidAt.UTC(),
		expiredAt.UTC(),
		id); err != nil {
		return fmt.Errorf("invalidate edge: %w", err)
	}
	return nil
}
