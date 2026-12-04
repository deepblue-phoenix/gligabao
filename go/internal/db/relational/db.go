// Package relational opens the database selected in the config and routes every database operation to the backend
// subpackage in use (sqlite or postgres). It covers datasets, ontologies, the inferences (gb_inferences) and remember runs; graph operations are in
// internal/db/graph, eval operations in internal/evals/db and the training data (jobs, trained models, datasets) in
// internal/training/db. All SQL lives in the backends (internal/db/relational/sqlite, internal/db/relational/postgres);
// other packages only call the functions here and never write SQL. Each backend owns its schema, its SQL dialect
// and its timestamp storage format.
package relational

import (
	"context"
	"database/sql"
	"fmt"
	"sync/atomic"

	"github.com/deepblue-phoenix/gligabao/go/internal/db/relational/model"
	"github.com/deepblue-phoenix/gligabao/go/internal/db/relational/postgres"
	"github.com/deepblue-phoenix/gligabao/go/internal/db/relational/sqlite"
	"github.com/deepblue-phoenix/gligabao/go/internal/sys/config"
)

// Types shared with the backends (see package model).
type (
	Dataset             = model.Dataset
	Model               = model.Model
	Inference           = model.Inference
	InferenceStat       = model.InferenceStat
	InferenceFilter     = model.InferenceFilter
	InferenceGroup      = model.InferenceGroup
	Ontology            = model.Ontology
	RememberRun         = model.RememberRun
	RememberStage       = model.RememberStage
	RememberStageDef    = model.RememberStageDef
	RememberRunFilter   = model.RememberRunFilter
	RememberStageOutput = model.RememberStageOutput
	QueryRun            = model.QueryRun
	QueryStage          = model.QueryStage
	QueryStageDef       = model.QueryStageDef
	QueryRunFilter      = model.QueryRunFilter
)

// Statuses of a remember run and of its stages, and the stages (see model.RememberStages and gb_remember_runs).
const (
	RememberNotStarted = model.RememberNotStarted
	RememberStarted    = model.RememberStarted
	RememberSucceeded  = model.RememberSucceeded
	RememberFailed     = model.RememberFailed
	RememberSkipped    = model.RememberSkipped

	RememberStageClassifyComplexity = model.RememberStageClassifyComplexity
	RememberStageChunkText          = model.RememberStageChunkText
	RememberStageExtractGraph       = model.RememberStageExtractGraph
	RememberStageSummarizeChunk     = model.RememberStageSummarizeChunk
	RememberStageGroundGraph        = model.RememberStageGroundGraph
	RememberStageLoadCandidates     = model.RememberStageLoadCandidates
	RememberStageResolveEdges       = model.RememberStageResolveEdges
	RememberStageStore              = model.RememberStageStore
	RememberStageStoreSeries        = model.RememberStageStoreSeries
	RememberStageClassifyGraph      = model.RememberStageClassifyGraph
	RememberStageWebSearch          = model.RememberStageWebSearch
	RememberStageFetchSeries        = model.RememberStageFetchSeries
	RememberStageResolveGeo         = model.RememberStageResolveGeo
	RememberStageObserveSeries      = model.RememberStageObserveSeries
)

// RememberStages lists the stages of the remember pipeline, in order.
var RememberStages = model.RememberStages

// RememberStageDefOf returns the definition of the stage called name.
var RememberStageDefOf = model.RememberStageDefOf

// NewRememberRun returns a run that has just started, with all its stages not started.
var NewRememberRun = model.NewRememberRun

// The stages of the query pipeline (see model.QueryStages and gb_query_runs).
const (
	QueryStageRetrieveGraph = model.QueryStageRetrieveGraph
	QueryStageDetectGeo     = model.QueryStageDetectGeo
	QueryStageNearbyGeo     = model.QueryStageNearbyGeo
	QueryStageQuery         = model.QueryStageQuery
)

// QueryStages lists the stages of the query pipeline, in order.
var QueryStages = model.QueryStages

// NewQueryRun returns a query run that has just started, with all its stages not started.
var NewQueryRun = model.NewQueryRun

// The kinds of a dataset (gb_datasets.kind): the regular ones and the datasets of eval runs.
const (
	KindData = model.KindData
	KindEval = model.KindEval
)

// Errors returned by the functions below.
var (
	ErrNotFound = model.ErrNotFound
	ErrExists   = model.ErrExists
)

//---------------------------------------------------------------------------------------------

// active is the backend selected by the last successful Open.
var active atomic.Value // string

func backend() string {
	if b, _ := active.Load().(string); b != "" {
		return b
	}
	return config.DBBackendSQLite
}

func unsupported() error { return fmt.Errorf("unknown db backend %q", backend()) }

// Open opens the database of the given backend (config.DBBackendSQLite or config.DBBackendPostgres; empty means
// sqlite), applies its schema, and makes it the backend all other functions of this package route to.
// For sqlite, dsn is the database file path; for postgres it is a connection URL.
func Open(backendName,
	dsn string) (*sql.DB, error) {
	if backendName == "" {
		backendName = config.DBBackendSQLite
	}
	var (
		d   *sql.DB
		err error
	)
	switch backendName {
	case config.DBBackendSQLite:
		d, err = sqlite.Open(dsn)
	case config.DBBackendPostgres:
		d, err = postgres.Open(dsn)
	default:
		return nil, fmt.Errorf("unknown db backend %q", backendName)
	}
	if err != nil {
		return nil, err
	}
	active.Store(backendName)
	return d, nil
}

//---------------------------------------------------------------------------------------------
// Datasets

// CreateDataset creates a dataset owned by userID (inputs already validated). It returns ErrExists if the user
// already has a live dataset with that name.
func CreateDataset(ctx context.Context,
	d *sql.DB,
	userID,
	name,
	description string,
	tags []string) (*Dataset, error) {
	switch backend() {
	case config.DBBackendSQLite:
		return sqlite.CreateDataset(ctx,
			d,
			userID,
			name,
			description,
			tags)
	case config.DBBackendPostgres:
		return postgres.CreateDataset(ctx,
			d,
			userID,
			name,
			description,
			tags)
	}
	return nil, unsupported()
}

// ListDatasets returns userID's regular datasets (kind 'data') oldest first; deleted ones only if includeDeleted.
func ListDatasets(ctx context.Context,
	d *sql.DB,
	userID string,
	includeDeleted bool) ([]Dataset, error) {
	switch backend() {
	case config.DBBackendSQLite:
		return sqlite.ListDatasets(ctx,
			d,
			userID,
			includeDeleted)
	case config.DBBackendPostgres:
		return postgres.ListDatasets(ctx,
			d,
			userID,
			includeDeleted)
	}
	return nil, unsupported()
}

// ListAllDatasets returns the regular datasets (kind 'data') of all users, oldest first; deleted ones only if includeDeleted.
// It is meant for admin tooling; the user-facing API only ever lists a single user's datasets.
func ListAllDatasets(ctx context.Context,
	d *sql.DB,
	includeDeleted bool) ([]Dataset, error) {
	switch backend() {
	case config.DBBackendSQLite:
		return sqlite.ListAllDatasets(ctx,
			d,
			includeDeleted)
	case config.DBBackendPostgres:
		return postgres.ListAllDatasets(ctx,
			d,
			includeDeleted)
	}
	return nil, unsupported()
}

// DeleteDataset soft-deletes userID's live dataset called name. It returns ErrNotFound if there is none.
func DeleteDataset(ctx context.Context,
	d *sql.DB,
	userID,
	name string) error {
	switch backend() {
	case config.DBBackendSQLite:
		return sqlite.DeleteDataset(ctx,
			d,
			userID,
			name)
	case config.DBBackendPostgres:
		return postgres.DeleteDataset(ctx,
			d,
			userID,
			name)
	}
	return unsupported()
}

// DatasetID returns the ID of userID's live dataset called name, or ErrNotFound.
func DatasetID(ctx context.Context,
	d *sql.DB,
	userID,
	name string) (int64, error) {
	switch backend() {
	case config.DBBackendSQLite:
		return sqlite.DatasetID(ctx,
			d,
			userID,
			name)
	case config.DBBackendPostgres:
		return postgres.DatasetID(ctx,
			d,
			userID,
			name)
	}
	return 0, unsupported()
}

// EnsureDataset returns the ID of userID's live dataset called name, creating it first if needed.
func EnsureDataset(ctx context.Context,
	d *sql.DB,
	userID,
	name string) (int64, error) {
	switch backend() {
	case config.DBBackendSQLite:
		return sqlite.EnsureDataset(ctx,
			d,
			userID,
			name)
	case config.DBBackendPostgres:
		return postgres.EnsureDataset(ctx,
			d,
			userID,
			name)
	}
	return 0, unsupported()
}

// CreateEvalDataset creates a dataset of kind 'eval' that belongs to the eval run evalRunID (eval datasets are hidden from every other
// dataset function of this package). It returns ErrExists if the user has a live eval dataset with that name.
func CreateEvalDataset(ctx context.Context,
	d *sql.DB,
	userID,
	name string,
	evalRunID int64) (*Dataset, error) {
	switch backend() {
	case config.DBBackendSQLite:
		return sqlite.CreateEvalDataset(ctx,
			d,
			userID,
			name,
			evalRunID)
	case config.DBBackendPostgres:
		return postgres.CreateEvalDataset(ctx,
			d,
			userID,
			name,
			evalRunID)
	}
	return nil, unsupported()
}

// ListAllDatasetsAnyKind is ListAllDatasets over the datasets of both kinds (regular and eval), for the admin and the vector accounting.
func ListAllDatasetsAnyKind(ctx context.Context,
	d *sql.DB,
	includeDeleted bool) ([]Dataset, error) {
	switch backend() {
	case config.DBBackendSQLite:
		return sqlite.ListAllDatasetsAnyKind(ctx,
			d,
			includeDeleted)
	case config.DBBackendPostgres:
		return postgres.ListAllDatasetsAnyKind(ctx,
			d,
			includeDeleted)
	}
	return nil, unsupported()
}

// ListEvalDatasets returns the live eval datasets of userID that belong to the eval run evalRunID, oldest first.
func ListEvalDatasets(ctx context.Context,
	d *sql.DB,
	userID string,
	evalRunID int64) ([]Dataset, error) {
	switch backend() {
	case config.DBBackendSQLite:
		return sqlite.ListEvalDatasets(ctx,
			d,
			userID,
			evalRunID)
	case config.DBBackendPostgres:
		return postgres.ListEvalDatasets(ctx,
			d,
			userID,
			evalRunID)
	}
	return nil, unsupported()
}

// DeleteEvalDatasets soft-deletes the live eval datasets of userID that belong to the eval run evalRunID, and returns their ids.
func DeleteEvalDatasets(ctx context.Context,
	d *sql.DB,
	userID string,
	evalRunID int64) ([]int64, error) {
	switch backend() {
	case config.DBBackendSQLite:
		return sqlite.DeleteEvalDatasets(ctx,
			d,
			userID,
			evalRunID)
	case config.DBBackendPostgres:
		return postgres.DeleteEvalDatasets(ctx,
			d,
			userID,
			evalRunID)
	}
	return nil, unsupported()
}

// EvalDatasetID returns the ID of userID's live eval dataset called name of the eval run evalRunID, or ErrNotFound.
func EvalDatasetID(ctx context.Context,
	d *sql.DB,
	userID,
	name string,
	evalRunID int64) (int64, error) {
	switch backend() {
	case config.DBBackendSQLite:
		return sqlite.EvalDatasetID(ctx,
			d,
			userID,
			name,
			evalRunID)
	case config.DBBackendPostgres:
		return postgres.EvalDatasetID(ctx,
			d,
			userID,
			name,
			evalRunID)
	}
	return 0, unsupported()
}

// EnsureEvalDataset returns the ID of userID's live eval dataset called name of the eval run evalRunID, creating it first if needed.
func EnsureEvalDataset(ctx context.Context,
	d *sql.DB,
	userID,
	name string,
	evalRunID int64) (int64, error) {
	switch backend() {
	case config.DBBackendSQLite:
		return sqlite.EnsureEvalDataset(ctx,
			d,
			userID,
			name,
			evalRunID)
	case config.DBBackendPostgres:
		return postgres.EnsureEvalDataset(ctx,
			d,
			userID,
			name,
			evalRunID)
	}
	return 0, unsupported()
}

//---------------------------------------------------------------------------------------------
// Ontologies (the spec, its version and its history; see package memory_ontology)

// CreateOntology stores an ontology as its version 1, with its document (o.Content) in the history (o.ID, o.Version and the times are
// ignored and filled in the result).
// It returns ErrExists if the user already has an ontology with that name.
func CreateOntology(ctx context.Context,
	d *sql.DB,
	o Ontology) (*Ontology, error) {
	switch backend() {
	case config.DBBackendSQLite:
		return sqlite.CreateOntology(ctx,
			d,
			o)
	case config.DBBackendPostgres:
		return postgres.CreateOntology(ctx,
			d,
			o)
	}
	return nil, unsupported()
}

// GetOntology returns userID's ontology called name, or ErrNotFound.
func GetOntology(ctx context.Context,
	d *sql.DB,
	userID,
	name string) (*Ontology, error) {
	switch backend() {
	case config.DBBackendSQLite:
		return sqlite.GetOntology(ctx,
			d,
			userID,
			name)
	case config.DBBackendPostgres:
		return postgres.GetOntology(ctx,
			d,
			userID,
			name)
	}
	return nil, unsupported()
}

// UpdateOntology saves a new version of the ontology o.ID: the description, format, hash, counts, spec and document are those of o, the
// version is incremented and the document goes to the history; the owner, name and creation time never change. It returns the stored
// row, or ErrNotFound.
func UpdateOntology(ctx context.Context,
	d *sql.DB,
	o Ontology) (*Ontology, error) {
	switch backend() {
	case config.DBBackendSQLite:
		return sqlite.UpdateOntology(ctx,
			d,
			o)
	case config.DBBackendPostgres:
		return postgres.UpdateOntology(ctx,
			d,
			o)
	}
	return nil, unsupported()
}

// ListOntologies returns userID's ontologies, oldest first.
func ListOntologies(ctx context.Context,
	d *sql.DB,
	userID string) ([]Ontology, error) {
	switch backend() {
	case config.DBBackendSQLite:
		return sqlite.ListOntologies(ctx,
			d,
			userID)
	case config.DBBackendPostgres:
		return postgres.ListOntologies(ctx,
			d,
			userID)
	}
	return nil, unsupported()
}

// ListAllOntologies returns the ontologies of every user, oldest first, with their specs.
func ListAllOntologies(ctx context.Context,
	d *sql.DB) ([]Ontology, error) {
	switch backend() {
	case config.DBBackendSQLite:
		return sqlite.ListAllOntologies(ctx,
			d)
	case config.DBBackendPostgres:
		return postgres.ListAllOntologies(ctx,
			d)
	}
	return nil, unsupported()
}

// DeleteOntology removes an ontology, its history and its grounding events.
func DeleteOntology(ctx context.Context,
	d *sql.DB,
	id int64) error {
	switch backend() {
	case config.DBBackendSQLite:
		return sqlite.DeleteOntology(ctx,
			d,
			id)
	case config.DBBackendPostgres:
		return postgres.DeleteOntology(ctx,
			d,
			id)
	}
	return unsupported()
}
