package sqlite

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/deepblue-phoenix/gligabao/go/internal/agent_research/core"
	"github.com/deepblue-phoenix/gligabao/go/internal/agent_research/db"
)

// Store holds the functions of this package, for code that works with either backend (db.Store).
var Store = db.Store{
	CreateRun:   CreateRun,
	EnterState:  EnterState,
	CloseState:  CloseState,
	UpdateUsage: UpdateUsage,
	SetPhase:    SetPhase,
	FinishRun:   FinishRun,
	FailActive:  FailActive,
	GetRun:      GetRun,
	ListRuns:    ListRuns,
	ListStates:  ListStates,
	CountRuns:   CountRuns,
	ChildCounts: ChildCounts,
}

// timeLayout is the storage format of a time: UTC RFC 3339 with milliseconds, always the same width, so that the text sorts like the
// time. (A state lasts from a few milliseconds to a minute; whole seconds would hide the steps.)
const timeLayout = "2006-01-02T15:04:05.000Z07:00"

// now is the current time in the precision of the storage.
func now() time.Time { return time.Now().UTC().Truncate(time.Millisecond) }

func text(t time.Time) string { return t.UTC().Truncate(time.Millisecond).Format(timeLayout) }

func textPtr(t *time.Time) any {
	if t == nil {
		return nil
	}
	return text(*t)
}

func parseTime(s string) (time.Time, error) {
	t, err := time.Parse(time.RFC3339Nano, s)
	if err != nil {
		return time.Time{}, fmt.Errorf("parse time %q: %w",
			s,
			err)
	}
	return t.UTC(), nil
}

func parseTimePtr(s sql.NullString) (*time.Time, error) {
	if !s.Valid {
		return nil, nil
	}
	t, err := parseTime(s.String)
	if err != nil {
		return nil, err
	}
	return &t, nil
}

// scanner is what *sql.Row and *sql.Rows share.
type scanner interface{ Scan(dest ...any) error }

// CreateRun inserts r into gb_agent_research_runs and sets its ID, CreatedAt, and Status (core.StatusRunning if empty). It adds no
// state: see EnterState.
func CreateRun(ctx context.Context,
	q db.Execer,
	r *core.Run) error {
	if r.Status == "" {
		r.Status = core.StatusRunning
	}
	if r.Runner == "" {
		r.Runner = core.RunnerLocal
	}
	if r.CreatedAt.IsZero() {
		r.CreatedAt = now()
	}
	r.CreatedAt = r.CreatedAt.UTC().Truncate(time.Millisecond)
	if r.NotesID == "" {
		notesID, err := core.NewNotesID()
		if err != nil {
			return fmt.Errorf("create agent research run: %w", err)
		}
		r.NotesID = notesID
	}
	var id int64
	if err := q.QueryRowContext(ctx,
		`
		INSERT INTO gb_agent_research_runs (user_id, parent_id, name, reason, topic, status, state, model, max_steps, runner, agent_name, agent_version, agent_hash, notes_id, phase, stop_reason,
			steps, tool_calls, input_tokens, output_tokens, search_tokens, cost_usd, error, created_at, finished_at)
		VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
		RETURNING id`,
		r.UserID,
		r.ParentID,
		r.Name,
		r.Reason,
		r.Topic,
		string(r.Status),
		r.State,
		r.Model,
		r.MaxSteps,
		r.Runner,
		r.AgentName,
		r.AgentVersion,
		r.AgentHash,
		r.NotesID,
		r.Phase,
		r.StopReason,
		r.Steps,
		r.ToolCalls,
		r.InputTokens,
		r.OutputTokens,
		r.SearchTokens,
		r.CostUSD,
		r.Error,
		text(r.CreatedAt),
		textPtr(r.FinishedAt)).Scan(&id); err != nil {
		return fmt.Errorf("create agent research run: %w", err)
	}
	r.ID = id
	return nil
}

// EnterState records that the run runID moves to state: it ends the state the run is in (the one without a finished_at), adds the
// new state to gb_agent_research_states, numbered after the last, and sets the run's state. It returns the new state. Run it in a
// transaction to make the three writes one: with a *sql.DB they are three statements.
func EnterState(ctx context.Context,
	q db.Execer,
	runID int64,
	state string,
	step int,
	detail string) (*core.State, error) {
	at := now()
	if _, err := q.ExecContext(ctx,
		`UPDATE gb_agent_research_states SET finished_at = ? WHERE run_id = ? AND finished_at IS NULL`,
		text(at),
		runID); err != nil {
		return nil, fmt.Errorf("enter state %q of agent research run %d: %w",
			state,
			runID,
			err)
	}
	s := &core.State{
		RunID:     runID,
		State:     state,
		Step:      step,
		Detail:    detail,
		StartedAt: at,
	}
	if err := q.QueryRowContext(ctx,
		`
		INSERT INTO gb_agent_research_states (run_id, seq, state, step, detail, started_at)
		VALUES (?, (SELECT COALESCE(MAX(seq), 0) + 1 FROM gb_agent_research_states WHERE run_id = ?), ?, ?, ?, ?)
		RETURNING id, seq`,
		runID,
		runID,
		state,
		step,
		detail,
		text(at)).Scan(&s.ID, &s.Seq); err != nil {
		return nil, fmt.Errorf("enter state %q of agent research run %d: %w",
			state,
			runID,
			err)
	}
	if _, err := q.ExecContext(ctx,
		`UPDATE gb_agent_research_runs SET state = ? WHERE id = ?`,
		state,
		runID); err != nil {
		return nil, fmt.Errorf("enter state %q of agent research run %d: %w",
			state,
			runID,
			err)
	}
	return s, nil
}

// CloseState ends the state stateID (sets its finished_at, if it has none) and its error ("" if it did not fail). It does not
// change the run's state: the next EnterState does.
func CloseState(ctx context.Context,
	q db.Execer,
	stateID int64,
	errText string,
	tokens int) error {
	res, err := q.ExecContext(ctx,
		`UPDATE gb_agent_research_states SET finished_at = ?, error = ?, tokens = ? WHERE id = ? AND finished_at IS NULL`,
		text(now()),
		errText,
		tokens,
		stateID)
	if err != nil {
		return fmt.Errorf("close agent research state %d: %w",
			stateID,
			err)
	}
	if n, _ := res.RowsAffected(); n == 0 {
		var one int
		if err := q.QueryRowContext(ctx,
			`SELECT 1 FROM gb_agent_research_states WHERE id = ?`,
			stateID).Scan(&one); errors.Is(err, sql.ErrNoRows) {
			return db.ErrNotFound
		}
	}
	return nil
}

// UpdateUsage writes the counters of a run that is going (see db.Usage).
func UpdateUsage(ctx context.Context,
	q db.Execer,
	runID int64,
	u db.Usage) error {
	res, err := q.ExecContext(ctx,
		`
		UPDATE gb_agent_research_runs SET steps = ?, tool_calls = ?, input_tokens = ?, output_tokens = ?, search_tokens = ?, cost_usd = ? WHERE id = ?`,
		u.Steps,
		u.ToolCalls,
		u.InputTokens,
		u.OutputTokens,
		u.SearchTokens,
		u.CostUSD,
		runID)
	if err != nil {
		return fmt.Errorf("update usage of agent research run %d: %w",
			runID,
			err)
	}
	if n, _ := res.RowsAffected(); n == 0 {
		return db.ErrNotFound
	}
	return nil
}

// SetPhase writes the phase and the stop reason of an investigative run (see core.Run); db.ErrNotFound if there is no such run.
func SetPhase(ctx context.Context,
	q db.Execer,
	runID int64,
	phase,
	stopReason string) error {
	res, err := q.ExecContext(ctx,
		`UPDATE gb_agent_research_runs SET phase = ?, stop_reason = ? WHERE id = ?`,
		phase,
		stopReason,
		runID)
	if err != nil {
		return fmt.Errorf("set phase of agent research run %d: %w",
			runID,
			err)
	}
	if n, _ := res.RowsAffected(); n == 0 {
		return db.ErrNotFound
	}
	return nil
}

// FinishRun ends a running run: its status (completed, failed or stopped), error and finished_at (now), and stores its report and the summary of
// the report in gb_agent_research_reports (no row for an empty report; summary may be empty); it ends the state the
// run is in (with the error, if it has none of its own) and adds the terminal state (completed or failed, with the error). It
// returns false, and writes nothing, if the run was finished already; db.ErrNotFound if there is no such run. Run it in a
// transaction to make the writes one.
func FinishRun(ctx context.Context,
	q db.Execer,
	id int64,
	status core.Status,
	report,
	summary,
	errText string) (bool, error) {
	if status.Active() || status == "" {
		return false, fmt.Errorf("finish agent research run %d: status %q is not a final one",
			id,
			status)
	}
	at := text(now())
	res, err := q.ExecContext(ctx,
		`
		UPDATE gb_agent_research_runs SET status = ?, state = ?, error = ?, finished_at = ?
		WHERE id = ? AND status = 'running'`,
		string(status),
		string(status),
		errText,
		at,
		id)
	if err != nil {
		return false, fmt.Errorf("finish agent research run %d: %w",
			id,
			err)
	}
	if n, _ := res.RowsAffected(); n == 0 {
		var one int
		if err := q.QueryRowContext(ctx,
			`SELECT 1 FROM gb_agent_research_runs WHERE id = ?`,
			id).Scan(&one); errors.Is(err, sql.ErrNoRows) {
			return false, db.ErrNotFound
		}
		return false, nil
	}
	if report != "" {
		if _, err := q.ExecContext(ctx,
			`INSERT INTO gb_agent_research_reports (run_id, report, summary, created_at) VALUES (?, ?, ?, ?)`,
			id,
			report,
			summary,
			at); err != nil {
			return false, fmt.Errorf("store the report of agent research run %d: %w",
				id,
				err)
		}
	}
	if _, err := q.ExecContext(ctx,
		`
		UPDATE gb_agent_research_states SET finished_at = ?, error = CASE WHEN error = '' THEN ? ELSE error END
		WHERE run_id = ? AND finished_at IS NULL`,
		at,
		errText,
		id); err != nil {
		return false, fmt.Errorf("finish agent research run %d: %w",
			id,
			err)
	}
	if _, err := q.ExecContext(ctx,
		`
		INSERT INTO gb_agent_research_states (run_id, seq, state, step, detail, error, started_at, finished_at)
		VALUES (?, (SELECT COALESCE(MAX(seq), 0) + 1 FROM gb_agent_research_states WHERE run_id = ?), ?, 0, '', ?, ?, ?)`,
		id,
		id,
		string(status),
		errText,
		at,
		at); err != nil {
		return false, fmt.Errorf("finish agent research run %d: %w",
			id,
			err)
	}
	return true, nil
}

// FailActive ends every running run as failed, with the reason as its error (the ones a restart of the server interrupted), and
// returns how many there were.
func FailActive(ctx context.Context,
	q db.Execer,
	reason string) (int64, error) {
	rows, err := q.QueryContext(ctx, `SELECT id FROM gb_agent_research_runs WHERE status = 'running' ORDER BY id`)
	if err != nil {
		return 0, fmt.Errorf("fail active agent research runs: %w", err)
	}
	var ids []int64
	for rows.Next() {
		var id int64
		if err := rows.Scan(&id); err != nil {
			rows.Close()
			return 0, fmt.Errorf("fail active agent research runs: %w", err)
		}
		ids = append(ids, id)
	}
	if err := rows.Err(); err != nil {
		rows.Close()
		return 0, fmt.Errorf("fail active agent research runs: %w", err)
	}
	rows.Close()
	var n int64
	for _, id := range ids {
		ok, err := FinishRun(ctx,
			q,
			id,
			core.StatusFailed,
			"",
			"",
			reason)
		if err != nil {
			return n, err
		}
		if ok {
			n++
		}
	}
	return n, nil
}

// runColumns are the columns of a run as scanRun reads them, and runFrom its source: the report and its summary are in their own table
// (gb_agent_research_reports), which a run that has no report lacks.
const runColumns = `r.id, r.user_id, r.parent_id, r.name, r.reason, r.topic, r.status, r.state, r.model, r.max_steps, r.runner, r.agent_name, r.agent_version, r.agent_hash, r.notes_id, r.phase, r.stop_reason, r.steps, r.tool_calls, r.input_tokens, r.output_tokens, r.search_tokens, r.cost_usd,
	COALESCE(p.report, ''), COALESCE(p.summary, ''), r.error, r.created_at, r.finished_at`

const runFrom = `gb_agent_research_runs r LEFT JOIN gb_agent_research_reports p ON p.run_id = r.id`

func scanRun(s scanner) (*core.Run, error) {
	var r core.Run
	var status, created string
	var finished sql.NullString
	var parent sql.NullInt64
	if err := s.Scan(&r.ID,
		&r.UserID,
		&parent,
		&r.Name,
		&r.Reason,
		&r.Topic,
		&status,
		&r.State,
		&r.Model,
		&r.MaxSteps,
		&r.Runner,
		&r.AgentName,
		&r.AgentVersion,
		&r.AgentHash,
		&r.NotesID,
		&r.Phase,
		&r.StopReason,
		&r.Steps,
		&r.ToolCalls,
		&r.InputTokens,
		&r.OutputTokens,
		&r.SearchTokens,
		&r.CostUSD,
		&r.Report,
		&r.Summary,
		&r.Error,
		&created,
		&finished); err != nil {
		return nil, err
	}
	r.Status = core.Status(status)
	if parent.Valid {
		r.ParentID = &parent.Int64
	}
	var err error
	if r.CreatedAt, err = parseTime(created); err != nil {
		return nil, err
	}
	if r.FinishedAt, err = parseTimePtr(finished); err != nil {
		return nil, err
	}
	return &r, nil
}

// GetRun returns the run with that ID, without its States (see ListStates), or db.ErrNotFound.
func GetRun(ctx context.Context,
	q db.Execer,
	id int64) (*core.Run, error) {
	r, err := scanRun(q.QueryRowContext(ctx,
		`SELECT `+runColumns+` FROM `+runFrom+` WHERE r.id = ?`,
		id))
	if errors.Is(err, sql.ErrNoRows) {
		return nil, db.ErrNotFound
	}
	if err != nil {
		return nil, fmt.Errorf("get agent research run %d: %w",
			id,
			err)
	}
	return r, nil
}

// where is the WHERE clause (with its leading space; "" for no condition) and arguments of a filter.
func where(f core.RunFilter) (string, []any) {
	var conds []string
	var args []any
	if f.UserID != "" {
		conds = append(conds, `user_id = ?`)
		args = append(args, f.UserID)
	}
	if f.ParentID != nil {
		conds = append(conds, `parent_id = ?`)
		args = append(args, *f.ParentID)
	}
	if f.RootsOnly {
		conds = append(conds, `parent_id IS NULL`)
	}
	if len(f.Statuses) > 0 {
		marks := make([]string, len(f.Statuses))
		for i, st := range f.Statuses {
			marks[i] = "?"
			args = append(args, string(st))
		}
		conds = append(conds, `status IN (`+strings.Join(marks, ", ")+`)`)
	}
	if len(conds) == 0 {
		return "", nil
	}
	return ` WHERE ` + strings.Join(conds, ` AND `), args
}

// CountRuns returns the number of runs that match f.
func CountRuns(ctx context.Context,
	q db.Execer,
	f core.RunFilter) (int, error) {
	w, args := where(f)
	var n int
	if err := q.QueryRowContext(ctx,
		`SELECT COUNT(*) FROM gb_agent_research_runs`+w,
		args...).Scan(&n); err != nil {
		return 0, fmt.Errorf("count agent research runs: %w", err)
	}
	return n, nil
}

// ChildCounts returns the number of sub-agents of each of the runs ids (runs with none are left out of the map).
func ChildCounts(ctx context.Context,
	q db.Execer,
	ids []int64) (map[int64]int, error) {
	out := map[int64]int{}
	if len(ids) == 0 {
		return out, nil
	}
	marks := strings.TrimSuffix(strings.Repeat("?, ", len(ids)), ", ")
	args := make([]any, len(ids))
	for i, id := range ids {
		args[i] = id
	}
	rows, err := q.QueryContext(ctx,
		`SELECT parent_id, COUNT(*) FROM gb_agent_research_runs WHERE parent_id IN (`+marks+`) GROUP BY parent_id`,
		args...)
	if err != nil {
		return nil, fmt.Errorf("count the sub-agents of agent research runs: %w", err)
	}
	defer rows.Close()
	for rows.Next() {
		var id int64
		var n int
		if err := rows.Scan(&id, &n); err != nil {
			return nil, fmt.Errorf("count the sub-agents of agent research runs: %w", err)
		}
		out[id] = n
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("count the sub-agents of agent research runs: %w", err)
	}
	return out, nil
}

// ListRuns returns the runs that match f, newest first, at most limit of them (all for limit <= 0), without their States.
func ListRuns(ctx context.Context,
	q db.Execer,
	f core.RunFilter,
	limit int) ([]core.Run, error) {
	w, args := where(f)
	query := `SELECT ` + runColumns + ` FROM ` + runFrom + w + ` ORDER BY r.id DESC`
	if limit > 0 {
		query += ` LIMIT ?`
		args = append(args, limit)
	}
	rows, err := q.QueryContext(ctx,
		query,
		args...)
	if err != nil {
		return nil, fmt.Errorf("list agent research runs: %w", err)
	}
	defer rows.Close()
	out := []core.Run{}
	for rows.Next() {
		r, err := scanRun(rows)
		if err != nil {
			return nil, fmt.Errorf("list agent research runs: %w", err)
		}
		out = append(out, *r)
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("list agent research runs: %w", err)
	}
	return out, nil
}

// ListStates returns the states of the run, in the order they were entered. It is empty, not an error, for a run without states or
// one that does not exist.
func ListStates(ctx context.Context,
	q db.Execer,
	runID int64) ([]core.State, error) {
	rows, err := q.QueryContext(ctx,
		`
		SELECT id, run_id, seq, state, step, detail, error, tokens, started_at, finished_at
		FROM gb_agent_research_states WHERE run_id = ? ORDER BY seq`,
		runID)
	if err != nil {
		return nil, fmt.Errorf("list states of agent research run %d: %w",
			runID,
			err)
	}
	defer rows.Close()
	out := []core.State{}
	for rows.Next() {
		var s core.State
		var started string
		var finished sql.NullString
		if err := rows.Scan(&s.ID,
			&s.RunID,
			&s.Seq,
			&s.State,
			&s.Step,
			&s.Detail,
			&s.Error,
			&s.Tokens,
			&started,
			&finished); err != nil {
			return nil, fmt.Errorf("list states of agent research run %d: %w",
				runID,
				err)
		}
		if s.StartedAt, err = parseTime(started); err != nil {
			return nil, fmt.Errorf("list states of agent research run %d: %w",
				runID,
				err)
		}
		if s.FinishedAt, err = parseTimePtr(finished); err != nil {
			return nil, fmt.Errorf("list states of agent research run %d: %w",
				runID,
				err)
		}
		out = append(out, s)
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("list states of agent research run %d: %w",
			runID,
			err)
	}
	return out, nil
}
