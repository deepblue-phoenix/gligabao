package db

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"time"

	"github.com/deepblue-phoenix/gligabao/go/internal/evals/core"
)

// ErrNotFound means the record asked for (or to be updated) does not exist.
var ErrNotFound = errors.New("evals: not found")

// ErrInvalidOwner means the owner (user id) is empty. An empty owner is an error, never "all users".
var ErrInvalidOwner = errors.New("evals: invalid owner")

// CheckOwner returns ErrInvalidOwner if userID is empty.
func CheckOwner(userID string) error {
	if userID == "" {
		return ErrInvalidOwner
	}
	return nil
}

// Execer is what *sql.DB and *sql.Tx share for running statements; the functions of the backends take it, so they can run in a
// transaction.
type Execer interface {
	ExecContext(ctx context.Context,
		query string,
		args ...any) (sql.Result, error)
	QueryContext(ctx context.Context,
		query string,
		args ...any) (*sql.Rows, error)
	QueryRowContext(ctx context.Context,
		query string,
		args ...any) *sql.Row
}

// Store is the functions of a backend as a value, so that the code that runs evals can be given either backend (sqlite.Store or
// postgres.Store) without knowing which. The functions are those of the backend packages, documented there. The ones that take
// a Meta are for every Type: they pick the table by the Meta's type.
type Store struct {
	// Definitions.
	CreateEvalDef func(ctx context.Context,
		q Execer,
		d *core.EvalDef) error
	UpdateEvalDef func(ctx context.Context,
		q Execer,
		d *core.EvalDef) error
	GetEvalDefByName func(ctx context.Context,
		q Execer,
		userID string,
		name string) (*core.EvalDef, error)
	CreateCaseDef func(ctx context.Context,
		q Execer,
		d *core.CaseDef) error
	UpdateCaseDef func(ctx context.Context,
		q Execer,
		d *core.CaseDef) error
	CreateCaseDefMeta func(ctx context.Context,
		q Execer,
		m core.CaseDefMeta) error
	UpdateCaseDefMeta func(ctx context.Context,
		q Execer,
		m core.CaseDefMeta) error
	CreateExperimentDef func(ctx context.Context,
		q Execer,
		d *core.ExperimentDef) error
	// CreateExperimentDefEval links an eval to an experiment, at a position (from 0) in the order the evals run.
	CreateExperimentDefEval func(ctx context.Context,
		q Execer,
		experimentDefID core.ExperimentDefID,
		evalDefID core.EvalDefID,
		position int) error
	GetExperimentDefByName func(ctx context.Context,
		q Execer,
		userID string,
		name string) (*core.ExperimentDef, error)

	// Runs.
	CreateExperimentRun func(ctx context.Context,
		q Execer,
		r *core.ExperimentRun) error
	UpdateExperimentRun func(ctx context.Context,
		q Execer,
		r *core.ExperimentRun) error
	CreateEvalRun func(ctx context.Context,
		q Execer,
		r *core.EvalRun) error
	UpdateEvalRun func(ctx context.Context,
		q Execer,
		r *core.EvalRun) error
	CreateEvalRunMeta func(ctx context.Context,
		q Execer,
		m core.EvalRunMeta) error
	UpdateEvalRunMeta func(ctx context.Context,
		q Execer,
		m core.EvalRunMeta) error
	CreateCaseRun func(ctx context.Context,
		q Execer,
		r *core.CaseRun) error
	UpdateCaseRun func(ctx context.Context,
		q Execer,
		r *core.CaseRun) error
	// CreateCaseRunMeta stores the metadata of a case run (a knowledge one with its Trajectories).
	CreateCaseRunMeta func(ctx context.Context,
		q Execer,
		m core.CaseRunMeta) error

	// Reads of the defs and the runs (see Reads, written once for both backends).
	ListExperimentDefs func(ctx context.Context,
		q Execer,
		userID string) ([]core.ExperimentDef, error)
	GetExperimentDef func(ctx context.Context,
		q Execer,
		userID string,
		id core.ExperimentDefID) (*core.ExperimentDef, error)
	GetEvalDef func(ctx context.Context,
		q Execer,
		userID string,
		id core.EvalDefID) (*core.EvalDef, error)
	ListCaseDefs func(ctx context.Context,
		q Execer,
		userID string,
		evalDefID core.EvalDefID) ([]core.CaseDef, error)
	ListExperimentCases func(ctx context.Context,
		q Execer,
		userID string,
		experimentDefID core.ExperimentDefID) ([]core.CaseRef, error)
	ListExperimentRuns func(ctx context.Context,
		q Execer,
		userID string,
		defID core.ExperimentDefID) ([]core.ExperimentRun, error)
	GetExperimentRun func(ctx context.Context,
		q Execer,
		userID string,
		id core.ExperimentRunID) (*core.ExperimentRun, error)
	GetEvalRun func(ctx context.Context,
		q Execer,
		userID string,
		id core.EvalRunID) (*core.EvalRun, error)
	ListEvalRunsOfExperimentRun func(ctx context.Context,
		q Execer,
		userID string,
		id core.ExperimentRunID) ([]core.EvalRun, error)
	ListEvalRunsOfExperiment func(ctx context.Context,
		q Execer,
		userID string,
		defID core.ExperimentDefID) ([]core.EvalRun, error)
	ListTrainingEvalRuns func(ctx context.Context,
		q Execer,
		trainedModelID int64,
		limit int) ([]core.EvalRun, error)
	ListCaseRuns func(ctx context.Context,
		q Execer,
		userID string,
		evalRunID core.EvalRunID) ([]core.CaseRun, error)
	GetCaseRun func(ctx context.Context,
		q Execer,
		userID string,
		id core.CaseRunID) (*core.CaseRun, error)
	FindKnowledgeTrajectory func(ctx context.Context,
		q Execer,
		userID string,
		trajectoryID string) (*TrajectoryRef, error)
	ListCaseHistory func(ctx context.Context,
		q Execer,
		userID string,
		defID core.ExperimentDefID,
		eval,
		name string) ([]CaseHistoryEntry, error)
	FailRunning func(ctx context.Context,
		q Execer,
		typ core.Type,
		reason string,
		at time.Time) (int64, error)

	// Reads of the user API, and the run bookkeeping (see reads_user.go).
	ListEvalDefs func(ctx context.Context,
		q Execer,
		userID string) ([]core.EvalDef, error)
	ListEvalRunsOfDef func(ctx context.Context,
		q Execer,
		userID string,
		defID core.EvalDefID,
		limit int) ([]core.EvalRun, error)
	CountActiveEvalRuns func(ctx context.Context,
		q Execer,
		userID string) (int, error)
	SumCostSince func(ctx context.Context,
		q Execer,
		userID string,
		since time.Time) (float64, error)
	ListCaseHistoryOfEval func(ctx context.Context,
		q Execer,
		userID string,
		defID core.EvalDefID,
		caseName string) ([]CaseHistoryEntry, error)
	DeleteEvalDef func(ctx context.Context,
		q Execer,
		userID string,
		defID core.EvalDefID) ([]core.EvalRunID, error)
	// DeleteEvalRun deletes an eval run of the owner with its case runs (ErrNotFound if it is not the owner's).
	DeleteEvalRun func(ctx context.Context,
		q Execer,
		userID string,
		runID core.EvalRunID) error
	ClaimRun func(ctx context.Context,
		q Execer,
		runID core.EvalRunID,
		runnerID string,
		at time.Time) error
	Heartbeat func(ctx context.Context,
		q Execer,
		runID core.EvalRunID,
		at time.Time) (bool, error)
	RequestCancel func(ctx context.Context,
		q Execer,
		userID string,
		runID core.EvalRunID) error
	FailStale func(ctx context.Context,
		q Execer,
		typ core.Type,
		cutoff time.Time,
		reason string,
		at time.Time) (int64, error)

	// ListRunsWithEvalDatasetsBefore is for the retention sweep of the run manager (every user).
	ListRunsWithEvalDatasetsBefore func(ctx context.Context,
		q Execer,
		cutoff time.Time,
		limit int) ([]RunRef, error)

	// Admin reads: every user, with an optional owner filter. Only internal/api/admin uses them.
	AdminListEvalDefs func(ctx context.Context,
		q Execer,
		f AdminFilter) ([]core.EvalDef, error)
	AdminListEvalRuns func(ctx context.Context,
		q Execer,
		f AdminFilter,
		limit int) ([]core.EvalRun, error)

	AdminOwnerOf func(ctx context.Context,
		q Execer,
		kind AdminKind,
		id int64) (string, error)
	AdminTrajectoryOwner func(ctx context.Context,
		q Execer,
		trajectoryID string) (string, error)

	// Commentaries on failed case runs (see core.CaseCommentary).
	CreateCaseCommentary func(ctx context.Context,
		q Execer,
		userID string,
		c *core.CaseCommentary) error
	ListCaseCommentaries func(ctx context.Context,
		q Execer,
		userID string,
		caseRunID core.CaseRunID) ([]core.CaseCommentary, error)

	// Bookmarks of eval results at any level (see core.EvalBookmark).
	CreateEvalBookmark func(ctx context.Context,
		q Execer,
		userID string,
		b *core.EvalBookmark) error
	ListEvalBookmarks func(ctx context.Context,
		q Execer,
		userID string) ([]core.EvalBookmark, error)
	DeleteEvalBookmark func(ctx context.Context,
		q Execer,
		userID string,
		id int64) error

	// Synthetic evals (see core.SynthDef): the definition with its versions, the generations and where the cases come from.
	ListSynthDefs func(ctx context.Context,
		q Execer,
		userID string) ([]core.SynthDef, error)
	GetSynthDef func(ctx context.Context,
		q Execer,
		userID string,
		evalDefID core.EvalDefID) (*core.SynthDef, error)
	CreateSynthDef func(ctx context.Context,
		q Execer,
		userID string,
		d *core.SynthDef) error
	// UpdateSynthDef changes the settings; a change that differs from the current ones adds 1 to the version.
	UpdateSynthDef func(ctx context.Context,
		q Execer,
		userID string,
		evalDefID core.EvalDefID,
		s core.SynthSettings) (*core.SynthDef, error)
	ListSynthVersions func(ctx context.Context,
		q Execer,
		userID string,
		evalDefID core.EvalDefID) ([]core.SynthVersion, error)
	// CreateSynthGeneration returns core.ErrSynthConflict if a generation of the eval is active.
	CreateSynthGeneration func(ctx context.Context,
		q Execer,
		userID string,
		g *core.SynthGeneration) error
	UpdateSynthGeneration func(ctx context.Context,
		q Execer,
		userID string,
		g *core.SynthGeneration) error
	ListSynthGenerations func(ctx context.Context,
		q Execer,
		userID string,
		evalDefID core.EvalDefID,
		limit int) ([]core.SynthGeneration, error)
	GetSynthGeneration func(ctx context.Context,
		q Execer,
		userID string,
		id core.SynthGenerationID) (*core.SynthGeneration, error)
	FailStaleSynthGenerations func(ctx context.Context,
		q Execer,
		cutoff time.Time,
		reason string,
		at time.Time) (int64, error)
	ListSynthCases func(ctx context.Context,
		q Execer,
		userID string,
		evalDefID core.EvalDefID) ([]core.SynthCase, error)
	SetSynthCases func(ctx context.Context,
		q Execer,
		userID string,
		evalDefID core.EvalDefID,
		cases []core.SynthCase) error
}

// JSON marshals v as the text of a JSON column. A nil value (nil slice, nil map, nil pointer) is empty, which is the text the
// column holds for "nothing" (for example "[]" for a list, "{}" for an object).
func JSON(v any,
	empty string) (string, error) {
	b, err := json.Marshal(v)
	if err != nil {
		return "", fmt.Errorf("marshal json: %w", err)
	}
	if string(b) == "null" {
		return empty, nil
	}
	return string(b), nil
}

// Unmarshal reads the text of a JSON column into v; an empty text leaves v as it is.
func Unmarshal(text []byte,
	v any) error {
	if len(text) == 0 {
		return nil
	}
	if err := json.Unmarshal(text, v); err != nil {
		return fmt.Errorf("unmarshal json: %w", err)
	}
	return nil
}

// Affected returns ErrNotFound (wrapped with what) if res says that no row was changed.
func Affected(res sql.Result,
	what string) error {
	n, err := res.RowsAffected()
	if err != nil {
		return fmt.Errorf("%s: %w",
			what,
			err)
	}
	if n == 0 {
		return fmt.Errorf("%s: %w",
			what,
			ErrNotFound)
	}
	return nil
}
