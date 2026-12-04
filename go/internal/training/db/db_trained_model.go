package db

import (
	"context"
	"database/sql"

	"github.com/deepblue-phoenix/gligabao/go/internal/sys/config"
	"github.com/deepblue-phoenix/gligabao/go/internal/training/db/postgres"
	"github.com/deepblue-phoenix/gligabao/go/internal/training/db/sqlite"
)

//---------------------------------------------------------------------------------------------
// Trained models (the gb_trained_models table, see sqlite/sql/schema.sql)

// RecordTrainedModel stores the model a completed training job saved, and returns its ID and whether it is new: a model
// of a job (JobID) that already has one is left as it is (the job's completed event was replayed) and its ID is returned.
// m.ID and m.CreatedAt are ignored; an empty Name becomes one made from the settings (DefaultTrainedModelName).
func RecordTrainedModel(ctx context.Context,
	d *sql.DB,
	m TrainedModel) (int64, bool, error) {
	m = m.WithDefaults()
	if m.Name == "" {
		m.Name = DefaultTrainedModelName(m)
	}
	switch backend() {
	case config.DBBackendSQLite:
		return sqlite.InsertTrainedModel(ctx,
			d,
			m)
	case config.DBBackendPostgres:
		return postgres.InsertTrainedModel(ctx,
			d,
			m)
	}
	return 0, false, unsupported()
}

// GetTrainedModel returns the trained model with that ID, or ErrNotFound.
func GetTrainedModel(ctx context.Context,
	d *sql.DB,
	id int64) (*TrainedModel, error) {
	switch backend() {
	case config.DBBackendSQLite:
		return sqlite.GetTrainedModel(ctx,
			d,
			id)
	case config.DBBackendPostgres:
		return postgres.GetTrainedModel(ctx,
			d,
			id)
	}
	return nil, unsupported()
}

// ListTrainedModels returns the newest trained models first, at most limit of them (all for limit <= 0).
func ListTrainedModels(ctx context.Context,
	d *sql.DB,
	limit int) ([]TrainedModel, error) {
	switch backend() {
	case config.DBBackendSQLite:
		return sqlite.ListTrainedModels(ctx,
			d,
			limit)
	case config.DBBackendPostgres:
		return postgres.ListTrainedModels(ctx,
			d,
			limit)
	}
	return nil, unsupported()
}

// ListUserTrainedModels returns the trained models of one type (ModelTypeGCNII, ...; every type for "") that belong to the user, newest first, at
// most limit of them (all for limit <= 0).
func ListUserTrainedModels(ctx context.Context,
	d *sql.DB,
	modelType,
	userID string,
	limit int) ([]TrainedModel, error) {
	switch backend() {
	case config.DBBackendSQLite:
		return sqlite.ListUserTrainedModels(ctx,
			d,
			modelType,
			userID,
			limit)
	case config.DBBackendPostgres:
		return postgres.ListUserTrainedModels(ctx,
			d,
			modelType,
			userID,
			limit)
	}
	return nil, unsupported()
}
