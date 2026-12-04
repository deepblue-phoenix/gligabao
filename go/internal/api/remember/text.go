package remember

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/deepblue-phoenix/gligabao/go/internal/db/relational"
	"github.com/deepblue-phoenix/gligabao/go/internal/llm"
	"github.com/deepblue-phoenix/gligabao/go/internal/memory/memory_code"
	"github.com/deepblue-phoenix/gligabao/go/internal/memory/memory_core"
	"github.com/deepblue-phoenix/gligabao/go/internal/memory/memory_remember"
	"github.com/deepblue-phoenix/gligabao/go/internal/memory/memory_timeseries"
	"github.com/deepblue-phoenix/gligabao/go/internal/sys/jev"
	"github.com/deepblue-phoenix/gligabao/go/monitoring"
	log "github.com/sirupsen/logrus"
)

// The typed layer of remembering a text: Remember takes a Request (the same struct the JSON body of POST /v1/gb/remember decodes
// into) and does everything between the request and the pipeline: it validates the request, assembles the options of the call, runs
// it on the remember manager and records the monitoring events. The HTTP handler is a decoding of the body and a mapping of the
// errors of Remember to status codes; the evals call Remember directly, with no HTTP in between.

// DefaultCodeDataset is the dataset a remember of code goes to when the request names none.
const DefaultCodeDataset = "code"

// StageClassifyLanguage is the stage recorded for the Jev call that tells the language of the code of a remember.
const StageClassifyLanguage = "classify_language"

// InvalidError is the error of a request that is not valid (the handler answers 400): Err says what is wrong.
type InvalidError struct {
	Err error
}

func (e *InvalidError) Error() string { return e.Err.Error() }

func (e *InvalidError) Unwrap() error { return e.Err }

// UnavailableError is the error of a request that needs something this server does not have (the handler answers 503), e.g. web
// search or timeseries providers.
type UnavailableError struct {
	Err error
}

func (e *UnavailableError) Error() string { return e.Err.Error() }

func (e *UnavailableError) Unwrap() error { return e.Err }

// ErrNotQueued is the error of a run that the remember manager did not accept (the handler answers 503). The error returned wraps
// the reason too, which the handler does not tell.
var ErrNotQueued = errors.New("remember is not available")

// invalid wraps err as an *InvalidError.
func invalid(err error) error { return &InvalidError{Err: err} }

// prepared is a remember request that was validated, as the manager takes it.
type prepared struct {
	req       memory_remember.Request
	sessionID string
	// codeName is the file name of a remember of code (the one given, or the default of the detected language); "" for any other content.
	codeName string
	// codeLang and codeDetected are the language of a remember of code and how it was found (memory_code.Detected*).
	codeLang, codeDetected string
}

// Remember stores the text of req as userID: it validates req, sends it to the remember manager mgr, which runs the pipeline, and
// waits for the run to end. d is the database the ontologies of a grounding request are read from. opts are the options of every
// call (see api.RememberOptions); memory_core.WithEval turns on the ATIF trajectory of the call, in the result, and makes
// classify_graph default to off, because the trajectories and costs of an eval must not change under an eval that did not ask for it.
//
// The errors: *InvalidError (the request is not valid), *UnavailableError (it needs something this server does not have),
// ErrNotQueued (the manager did not take it), memory_timeseries.ErrAnchor (a series could not be anchored; nothing was stored), or
// the error of the pipeline. An image is not remembered here (see Handler).
func Remember(ctx context.Context,
	mgr *memory_remember.Manager,
	d *sql.DB,
	userID string,
	req Request,
	opts []memory_core.Option) (*memory_remember.Result, error) {
	p, err := prepare(ctx,
		d,
		userID,
		req,
		opts)
	if err != nil {
		return nil, err
	}
	start := time.Now()
	// Send the request to the remember manager, which answers at once with the ID of the run; then block on the outcome
	// channel, which the manager sends the result to when the run is over.
	outcome := make(chan memory_remember.Outcome, 1)
	p.req.Ctx, p.req.Outcome = ctx, outcome
	runID, err := mgr.Submit(p.req)
	if err != nil {
		log.WithError(err).WithFields(log.Fields{"user_id": userID, "dataset": req.Dataset}).Error("remember not queued")
		return nil, fmt.Errorf("%w: %v",
			ErrNotQueued,
			err)
	}
	out := <-outcome
	res, err := out.Result, out.Err
	if errors.Is(err, memory_timeseries.ErrAnchor) { // nothing was stored
		return nil, err
	}
	if err != nil {
		log.WithError(err).WithFields(log.Fields{
			"user_id":         userID,
			"dataset":         req.Dataset,
			"session_id":      p.sessionID,
			"remember_run_id": runID,
		}).Error("remember failed")
		monitoring.EmitSystemEvent(ctx,
			"remember.failed",
			monitoring.Event{
				"user_id":         userID,
				"dataset":         req.Dataset,
				"session_id":      p.sessionID,
				"remember_run_id": runID,
				"text_bytes":      len(p.req.Text),
				"duration_ms":     time.Since(start).Milliseconds(),
				"error":           err.Error(),
			})
		return nil, err
	}
	log.WithFields(log.Fields{
		"user_id":             res.UserID,
		"dataset":             res.Dataset,
		"artifact_id":         res.ArtifactID,
		"session_id":          res.SessionID,
		"kind":                res.Kind,
		"chunks":              len(res.Chunks),
		"entities":            len(res.Entities),
		"edges":               len(res.Edges),
		"web_searches":        len(res.WebSearches),
		"series":              len(res.Series),
		"series_fetches":      len(res.SeriesFetches),
		"series_observations": len(res.SeriesObservations),
		"duration_ms":         time.Since(start).Milliseconds(),
	}).Debug("remember completed")
	monitoring.EmitSystemEvent(ctx,
		"remember.completed",
		monitoring.Event{
			"user_id":             res.UserID,
			"dataset":             res.Dataset,
			"artifact_id":         res.ArtifactID,
			"session_id":          res.SessionID,
			"kind":                res.Kind,
			"text_bytes":          len(p.req.Text),
			"chunks":              len(res.Chunks),
			"entities":            len(res.Entities),
			"edges":               len(res.Edges),
			"invalidated_edges":   len(res.InvalidatedEdges),
			"web_searches":        len(res.WebSearches),
			"series":              len(res.Series),
			"series_fetches":      len(res.SeriesFetches),
			"series_observations": len(res.SeriesObservations),
			"duration_ms":         time.Since(start).Milliseconds(),
		})
	if p.codeName != "" {
		info, err := memory_code.Describe(p.codeLang,
			p.codeDetected,
			p.req.Text)
		if err != nil {
			return nil, fmt.Errorf("memory: code info: %w", err)
		}
		res.Code = &info
	}
	return res, nil
}

// prepare validates the request for a text and turns it into the manager's request, with the options of the call. The checks run in a
// fixed order, so the first problem is the one reported. Its errors are those of Remember before the run.
func prepare(ctx context.Context,
	d *sql.DB,
	userID string,
	req Request,
	opts []memory_core.Option) (prepared, error) {
	text := strings.TrimSpace(req.Text)
	if text == "" {
		return prepared{}, invalid(errors.New("text is required"))
	}
	if len(text) > maxRememberBytes {
		return prepared{}, invalid(errors.New("text is larger than 1 MiB"))
	}
	var ref time.Time
	if req.ReferenceTime != "" {
		var err error
		if ref, err = relational.ParseTimeStrict(req.ReferenceTime); err != nil {
			return prepared{}, invalid(errors.New("reference_time must be RFC 3339, e.g. 2025-01-31T09:00:00Z"))
		}
	}
	if _, err := memory_core.ResolveUserID(userID); err != nil {
		return prepared{}, invalid(err)
	}
	contentType, err := memory_core.ResolveContentType(req.ContentType)
	if err != nil {
		return prepared{}, invalid(err)
	}
	// code goes into the dataset "code" unless the request names one, so it stays apart from the other knowledge
	if contentType == memory_core.ContentCode && strings.TrimSpace(req.Dataset) == "" {
		req.Dataset = DefaultCodeDataset
	}
	if _, err := memory_core.ResolveDatasetName(req.Dataset); err != nil {
		return prepared{}, invalid(err)
	}
	if _, err := memory_remember.ResolveKind(req.Kind); err != nil {
		return prepared{}, invalid(err)
	}
	sessionID, err := memory_core.ResolveSessionID(req.SessionID)
	if err != nil {
		return prepared{}, invalid(err)
	}
	graphIndex, err := resolveGraphIndex(req.GraphIndex, opts)
	if err != nil {
		return prepared{}, invalid(err)
	}
	filename, err := resolveFilename(req.Filename,
		contentType)
	if err != nil {
		return prepared{}, invalid(err)
	}
	codeName, codeLang, codeDetected := "", "", ""
	if contentType == memory_core.ContentCode {
		// the language comes only from the code (Jev, or a guess without it), never from the file name of the request; the name is the
		// default of the language
		codeLang, codeDetected, err = detectCodeLanguage(ctx,
			d,
			userID,
			text,
			memory_core.NewCallOptions(opts).Jev)
		if err != nil {
			return prepared{}, err
		}
		name, err := memory_code.Resolve(codeLang)
		if err != nil {
			return prepared{}, invalid(err)
		}
		filename, codeName = name, name
	}
	models, err := memory_core.ResolveModels(req.Models)
	if err != nil {
		return prepared{}, invalid(err)
	}
	reasoning, err := memory_core.ResolveReasoning(req.Reasoning)
	if err != nil {
		return prepared{}, invalid(err)
	}
	call := memory_core.NewCallOptions(opts)
	// On by default, except on a call made with WithEval, whose trajectories and costs must not change under an eval that did not ask for it.
	classifyGraph := req.ClassifyGraph != nil && *req.ClassifyGraph || req.ClassifyGraph == nil && !call.Eval
	graphClasses, err := resolveGraphClasses(classifyGraph, req.GraphClasses)
	if err != nil {
		return prepared{}, invalid(err)
	}
	groundOpts, err := resolveGrounding(ctx,
		d,
		userID,
		req)
	if err != nil {
		return prepared{}, invalid(err)
	}
	if req.WebSearch && call.WebSearcher == nil {
		return prepared{}, &UnavailableError{Err: memory_core.ErrWebSearchUnavailable}
	}
	series, fetch, observe, err := resolveTimeseries(req.Timeseries, call.SeriesProviders)
	if errors.Is(err, memory_core.ErrSeriesProvidersUnavailable) {
		return prepared{}, &UnavailableError{Err: err}
	}
	if err != nil {
		return prepared{}, invalid(err)
	}
	return prepared{
		req: memory_remember.Request{
			UserID:  userID,
			Dataset: req.Dataset,
			Kind:    req.Kind,
			Text:    text,
			Ref:     ref,
			Opts: append(append(opts[:len(opts):len(opts)], groundOpts...),
				memory_core.WithSessionID(sessionID),
				memory_core.WithGraphIndex(graphIndex),
				memory_core.WithContentType(contentType),
				memory_core.WithFilename(filename),
				memory_core.WithModels(models),
				memory_core.WithReasoning(reasoning),
				memory_core.WithWebSearch(req.WebSearch),
				memory_core.WithGeoSync(req.GeoSync),
				memory_core.WithClassifyGraph(classifyGraph, graphClasses),
				memory_core.WithSeries(series),
				memory_core.WithSeriesFetch(fetch),
				memory_core.WithSeriesObservations(observe)),
		},
		sessionID:    sessionID,
		codeName:     codeName,
		codeLang:     codeLang,
		codeDetected: codeDetected,
	}, nil
}

// detectCodeLanguage is the language of the code of a remember and how it was found. With Jev a small snippet of the code is classified
// (the call is recorded as an inference, stage classify_language); a Jev failure is an UnavailableError (the language is not guessed
// behind its back). Without Jev the guess of memory_code.DetectContent is used.
func detectCodeLanguage(ctx context.Context,
	d *sql.DB,
	userID,
	text string,
	jv memory_core.Classifier) (lang,
	detected string,
	err error) {
	if jv == nil {
		return memory_code.DetectContent(text), memory_code.DetectedContent, nil
	}
	cl, call, err := jv.ClassifyLanguage(ctx, text)
	fields := log.Fields{"stage": StageClassifyLanguage, "user_id": userID, "latency_ms": call.Latency.Milliseconds()}
	run := relational.Inference{
		Type:      memory_remember.CallRemember,
		Stage:     StageClassifyLanguage,
		Provider:  jev.Provider,
		Reasoning: llm.ReasoningNone,
	}
	if err == nil {
		run.Model, run.InputTokens, run.OutputTokens = cl.Model, cl.InputTokens, cl.OutputTokens
	}
	if _, recordErr := memory_core.RecordRun(context.WithoutCancel(ctx),
		d,
		run); recordErr != nil {
		log.WithError(recordErr).WithFields(fields).Error("record jev inference")
	}
	if err != nil {
		log.WithError(err).WithFields(fields).Warn("jev: classify language failed")
		return "", "", &UnavailableError{Err: fmt.Errorf("language detection of the code failed: %w", err)}
	}
	fields["language"], fields["confidence"], fields["model"] = cl.Language, cl.Confidence, cl.Model
	log.WithFields(fields).Info("jev: remember code language")
	return cl.Language, memory_code.DetectedJev, nil
}
