package memory_core

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/deepblue-phoenix/gligabao/go/internal/atif"
	"github.com/deepblue-phoenix/gligabao/go/internal/atif/atifstore"
	"github.com/deepblue-phoenix/gligabao/go/internal/db/imagestore"
	"github.com/deepblue-phoenix/gligabao/go/internal/db/vector"
	"github.com/deepblue-phoenix/gligabao/go/internal/llm"
	"github.com/deepblue-phoenix/gligabao/go/internal/memory/memory_chunk"
	"github.com/deepblue-phoenix/gligabao/go/internal/memory/memory_geo"
	gberrors "github.com/deepblue-phoenix/gligabao/go/internal/sys/errors"
	"github.com/deepblue-phoenix/gligabao/go/internal/sys/jev"

	log "github.com/sirupsen/logrus"
)

// CallOptions are the settings of one call, built from Options by NewCallOptions. Each pipeline reads the fields
// it uses and ignores the others.
type CallOptions struct {
	Eval bool
	Dir  string // the trajectory directory
	// TrajectoryStore, when not nil (atifstore.Default, the S3 store of the server), stores the trajectories instead of Dir.
	TrajectoryStore atifstore.Store

	ImageDir   string           // the image directory; "" means the default of package memory_image (ignored if ImageStore is set)
	ImageStore imagestore.Store // where the image files are kept; nil means the file system store of ImageDir

	Vectors  vector.Store // the vector store of the text pipeline
	Embedder Embedder

	// Jev is the system 1 model, set by WithJev; nil (the default) disables every step that needs it.
	Jev Classifier

	// WebSearcher is what runs web searches, set by WithWebSearcher; nil (the default) means web search is not
	// available (no Anthropic API key). WebSearch is the per-call request for it, set by WithWebSearch.
	WebSearcher WebSearcher
	WebSearch   bool

	Trace *Trace // set by Remember for the Store it calls; nil otherwise

	// Chunking says when and how Remember splits a long text into chunks (see package memory_chunk): a text of more than
	// Chunking.Size tokens is. The default is chunk.DefaultConfig().
	Chunking memory_chunk.Config

	// SessionID is the user/agent session the call belongs to ("" for none), set by WithSessionID. Remember and
	// RememberImage attach it to what they store; Query only records it (it never changes the answer).
	SessionID string

	// Models is the model of each LLM stage of Remember and RememberImage, set by WithModels; a stage not in it uses the
	// default model. See ModelLLM.
	Models Models

	// Reasoning is the reasoning level of each stage that takes one (see ReasoningStages, StageQuery), set by WithReasoning;
	// a stage not in it runs with its default (see DefaultReasoning).
	Reasoning Reasoning

	// Series are the timeseries to anchor to what Remember stores, set by WithSeries (see docs/timeseries.md).
	Series []SeriesSpec

	// SeriesProviders are the registered timeseries providers, set by WithSeriesProviders; SeriesFetch is the per-call
	// request to fetch series from them, set by WithSeriesFetch (nil: nothing is fetched).
	SeriesProviders []SeriesProvider
	SeriesFetch     *SeriesFetch
	// SeriesObservations says Remember derives a series_observation artifact from each series it stores, set by
	// WithSeriesObservations.
	SeriesObservations bool

	// GeoResolver is what finds the coordinates of the entities that are places, set by WithGeoResolver; nil (the default)
	// means Remember does not look at places at all, and Query does not look for the places a question mentions.
	GeoResolver memory_geo.Resolver
	// GeoQueue is where Remember puts the places it found to be resolved without waiting (the geo manager); set by WithGeoResolver
	// when the resolver is a memory_geo.Queue, nil otherwise.
	GeoQueue memory_geo.Queue
	// GeoSync makes Remember wait until the places of the call are resolved and stored, set by WithGeoSync; false (the default)
	// leaves the resolving to the geo manager. It only matters with a GeoQueue.
	GeoSync bool
	// GeoDeferred makes Remember find the places and record them as pending (gb_geo_pending) without a resolver: another process (the
	// server's geo sweeper) resolves them. Set by WithGeoDeferred; the worker uses it, as it has no geo manager.
	GeoDeferred bool
	// GeoNearby turns the proximity search of Query on, set by WithGeoNearby; false (the default) leaves it off.
	GeoNearby bool
	// GeoRadiusKm is the radius of the proximity search of Query, set by WithGeoRadius; 0 means DefaultGeoRadiusKm.
	GeoRadiusKm float64
	// EvidenceOnly makes Query only retrieve, set by WithEvidenceOnly; false (the default) leaves the answer to the LLM.
	EvidenceOnly bool

	// GraphEmbedder is the graph embedder hook, set by WithGraphEmbedder; nil (the default) leaves it off. Remember calls it once the graph
	// of the text is fully constructed and Query once it has fetched the graph context of the question.
	// IMPORTANT: the embeddings it returns are not stored yet, they must go to the vector store (see graph_embedder.go).
	GraphEmbedder GraphEmbedder
	// GraphExtractor is the graph extractor hook, set by WithGraphExtractor; nil (the default) leaves it off. The extract_graph stage of Remember
	// calls it before the LLM; unless it passes, the LLM does not extract (see graph_extractor.go).
	GraphExtractor GraphExtractor
	// ContentType is the kind of content of the call (ContentText, ContentCode), set by WithContentType; "" is ContentText. The hook gets it.
	ContentType string
	// Filename is the name of the file the text comes from (WithFilename); "" if none. For code it picks the language.
	Filename string
	// GraphExtractImage is the image of a ContentImage call, set by WithGraphExtractImage; nil otherwise.
	GraphExtractImage *GraphExtractImage
	// GraphIndex is the name of the graph embedding index the call is for, set by WithGraphIndex; "" names none. The hook gets it.
	GraphIndex string

	// ClassifyGraph says Remember classifies the graph of each artifact it stores with an LLM (the classify_graph stage), set by
	// WithClassifyGraph; GraphClasses, if not empty, are the only classes it may choose from (else it chooses freely).
	ClassifyGraph bool
	// OntologyGrounding says Remember grounds the graph it extracts against ontologies (the ground_graph stage), set by
	// WithOntologyGrounding; Ontologies are the names of the ontologies to use (all of the user's if empty) and OntologyMode is
	// ontospec.ModeAnnotate or ontospec.ModeStrict.
	OntologyGrounding bool
	Ontologies        []string
	OntologyMode      string
	GraphClasses      []string

	// RememberRunID is the run log row (gb_remember_runs) Remember adopts instead of creating one, set by
	// WithRememberRunID; 0 means Remember creates its own. The remember manager sets it: it creates the row when a
	// request is queued, so that the caller has the ID right away.
	RememberRunID int64

	// Progress, if set by WithProgress, is told of each step the call takes (see ProgressEvent). It may be called from
	// several goroutines and must not block for long.
	Progress func(ProgressEvent)

	// ErrSink stores the GBerrors that Remember and Query create for their key failures (a failed pipeline, a failed commit,
	// vectors that could not be written), set by WithErrSink; nil (the default) stores none (the errors are still returned).
	ErrSink gberrors.Sink
}

// ProgressEvent is one step of a call that is in progress: what the pipeline is doing, for a client that watches it.
type ProgressEvent struct {
	Step    string         `json:"step"`              // e.g. "extract_image", "extract_graph"
	Status  string         `json:"status"`            // "started", "succeeded", "failed", "skipped" or "info"
	Message string         `json:"message,omitempty"` // human readable
	Data    map[string]any `json:"data,omitempty"`
	At      time.Time      `json:"at"`
}

// Trace records one Remember/Query/RememberImage call as an ATIF trajectory. A nil *Trace (eval not requested) is
// valid and records nothing, so callers need no checks.
type Trace struct {
	b     *atif.Builder
	dir   string
	store atifstore.Store // nil: the directory dir
	user  string          // whose directory the trajectory goes to in a store with one per user

	mu       sync.Mutex
	warnings []string
}

// ToolTiming is what TimedTool records about a step besides its arguments and result: which model ran it, when it
// started and how long it took, and its tokens (0 if unknown; the cost is not known for models outside the price table).
type ToolTiming struct {
	Model, Provider  string
	Started          time.Time
	Latency          time.Duration
	PromptTokens     int
	CompletionTokens int
	CostUSD          float64
}

// tracingLLM records each LLM call: the system prompt and input messages, then the model's output with its metrics.
type tracingLLM struct {
	LLM
	b *atif.Builder
	t *Trace
}

// TrajectoryDir is where Remember, Query and RememberImage store their ATIF trajectories (one pretty-printed JSON
// file per call, named <trajectory_id>.json). It is read on every call; set it once at startup, or override it per
// call with WithTrajectoryDir.
var TrajectoryDir = "build/atif"

const agentVersion = "0.1"

//---------------------------------------------------------------------------------------------

// Embedder turns texts into embeddings (see llm.Embedder), one per text and in the same order, and reports the usage.
type Embedder interface {
	EmbedBatchUsage(ctx context.Context,
		texts []string) ([][]float32, *llm.EmbedUsage, error)
}

// Classifier is Jev (see package jev), the system 1 model, as far as the pipelines need it. *jev.Client implements it.
type Classifier interface {
	// Classify judges how many entities a text will yield. The jev.Call is valid even when the error is not nil.
	Classify(ctx context.Context,
		text string) (*jev.Classification, jev.Call, error)
	// ClassifyLanguage tells the programming language of a snippet of code (or jev.Unsupported). The jev.Call is valid even when the
	// error is not nil.
	ClassifyLanguage(ctx context.Context,
		code string) (*jev.LanguageClassification, jev.Call, error)
}

// Option customizes a single Remember, Query or RememberImage call. Without WithEval no trajectory is generated.
type Option func(*CallOptions)

// NewCallOptions applies opts on top of the defaults.
func NewCallOptions(opts []Option) CallOptions {
	o := CallOptions{
		Dir:             TrajectoryDir,
		TrajectoryStore: atifstore.Default,
		Chunking:        memory_chunk.DefaultConfig(),
	}
	for _, f := range opts {
		f(&o)
	}
	return o
}

// WithEval makes the call generate an ATIF trajectory: it is stored in TrajectoryDir and returned, with its ID, in
// the result (TrajectoryID, Trajectory). Without it nothing is generated. It is meant for evals; only the
// eval HTTP endpoints set it.
func WithEval() Option { return func(o *CallOptions) { o.Eval = true } }

// WithSessionID attaches the call to a user/agent session, so that what comes from the same session can be
// connected. Remember and Store attach it to the artifact and record it against every entity and edge the artifact
// yields (see gb_entity_sessions, gb_edge_sessions), RememberImage to the image artifact; Query only carries it
// into its result and trajectory, and its answer does not depend on it. The ID is used as given: validate it with
// ResolveSessionID first. Empty means no session.
func WithSessionID(id string) Option { return func(o *CallOptions) { o.SessionID = id } }

// WithRememberRunID makes Remember log the call in the existing run log row with that ID (created when the request was
// queued, see memory_remember.Manager) instead of creating one. Without it (or with 0) Remember creates the row itself.
func WithRememberRunID(id int64) Option { return func(o *CallOptions) { o.RememberRunID = id } }

// WithProgress makes the call report its steps to f as it goes (RememberImage and the stages of the text pipeline it runs).
func WithProgress(f func(ProgressEvent)) Option { return func(o *CallOptions) { o.Progress = f } }

// Report tells the Progress function of the options (if any) of a step.
func (o CallOptions) Report(step, status, message string, data map[string]any) {
	if o.Progress != nil {
		o.Progress(ProgressEvent{Step: step, Status: status, Message: message, Data: data, At: time.Now().UTC()})
	}
}

// WithErrSink sets where the GBerrors of the call are stored (see CallOptions.ErrSink).
func WithErrSink(s gberrors.Sink) Option { return func(o *CallOptions) { o.ErrSink = s } }

// WithSeries makes Remember (and Store) store the timeseries and anchor them: to the artifact the call creates, and to
// the entities and edges the anchors select once the text was stored. They are validated with ResolveSeries (which
// Remember also does, before any LLM call).
func WithSeries(s []SeriesSpec) Option { return func(o *CallOptions) { o.Series = s } }

// WithChunking sets the chunk size (in tokens) and overlap that Remember uses for a text larger than one chunk. See
// chunk.Config; an invalid one makes Remember fail. The default is chunk.DefaultConfig().
func WithChunking(c memory_chunk.Config) Option { return func(o *CallOptions) { o.Chunking = c } }

// WithJev enables the steps of Remember that run on Jev (the complexity classification of the incoming text). A nil c
// (Jev not configured) disables them. Jev is not a per-stage model: it is not part of Models.
func WithJev(c Classifier) Option { return func(o *CallOptions) { o.Jev = c } }

// WithGeoResolver makes Remember find the places among the entities it extracts (an LLM decides which are a city, a
// country, a region or any other place) and ask r for their coordinates, which are stored in gb_entity_geo (see
// package memory_geo). A nil r (the default) leaves it off. Like the web search it runs after the text is stored, and its
// failure never fails the call. It is the one switch of geo: Query also finds the places a question mentions when it is set, asks r
// for the coordinates of those that are not entities of the dataset (and stores them), and gives the geo entities near them to the
// LLM that answers, but only when the call asks for it (see WithGeoNearby and WithGeoRadius).
//
// When r is also a memory_geo.Queue (the geo manager of the server), Remember does not wait for the resolver: it records the places it
// found as pending and queues them, and the manager stores the coordinates later (unless WithGeoSync is set), and Query's requests to
// r are the high priority queue of the manager.
func WithGeoResolver(r memory_geo.Resolver) Option {
	return func(o *CallOptions) {
		o.GeoResolver = r
		o.GeoQueue = nil
		if q, ok := r.(memory_geo.Queue); ok {
			o.GeoQueue = q
		}
	}
}

// WithGeoSync makes Remember wait, before it returns, until the places it found are resolved and stored (default false: the geo manager
// resolves them later, and Remember only returns the places it found, as pending). It is for the callers that read the coordinates
// right after (the evals). It has no effect without a geo manager (a plain resolver always resolves before Remember returns).
func WithGeoSync(on bool) Option { return func(o *CallOptions) { o.GeoSync = on } }

// WithGeoDeferred makes Remember find the places among its entities and record them as pending (gb_geo_pending), without a resolver
// to ask: the sweeper of a server (which has the geo manager) resolves them later. It is for a process that has no manager. Ignored
// when the call also has a geo resolver.
func WithGeoDeferred(on bool) Option { return func(o *CallOptions) { o.GeoDeferred = on } }

// GeoOn says whether Remember looks for places: with a geo resolver, or deferred.
func (o CallOptions) GeoOn() bool { return o.GeoResolver != nil || o.GeoDeferred }

// WithWebSearcher makes web search available to Remember: ws runs the searches of the calls that ask for them (see
// WithWebSearch). It does not turn web search on by itself. A nil ws (no Anthropic API key) leaves it unavailable.
func WithWebSearcher(ws WebSearcher) Option { return func(o *CallOptions) { o.WebSearcher = ws } }

// WithWebSearch sets whether this Remember call searches the web for its key entities (default false). Remember
// returns ErrWebSearchUnavailable if it is true and there is no searcher (WithWebSearcher).
func WithWebSearch(on bool) Option { return func(o *CallOptions) { o.WebSearch = on } }

// ErrWebSearchUnavailable means a call asked for a web search but none is configured: web search needs the Anthropic API
// key.
var ErrWebSearchUnavailable = errors.New("web search is not available: it needs an Anthropic API key (ANTHROPIC_API_KEY)")

// WithTrace makes Store record its steps (the embedding) into tr, the trace of the enclosing Remember.
func WithTrace(tr *Trace) Option { return func(o *CallOptions) { o.Trace = tr } }

// WithTrajectoryDir overrides TrajectoryDir for this call.
func WithTrajectoryDir(dir string) Option { return func(o *CallOptions) { o.Dir = dir } }

// WithTrajectoryStore stores the trajectory of this call in s (instead of the directory or atifstore.Default).
func WithTrajectoryStore(s atifstore.Store) Option {
	return func(o *CallOptions) { o.TrajectoryStore = s }
}

//---------------------------------------------------------------------------------------------

// Warn records something the operator should know about the call although it succeeded (e.g. a model that did not take the
// thinking level asked for). The warnings are kept in the "warnings" of the trajectory's extra, once each. A nil Trace ignores it.
func (t *Trace) Warn(msg string) {
	if t == nil || msg == "" {
		return
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	for _, w := range t.warnings {
		if w == msg {
			return
		}
	}
	t.warnings = append(t.warnings, msg)
}

// StartTrace returns nil unless o asks for eval. user is the user the call is for: the trajectory goes to the directory of that user
// in a store that has one (S3).
func StartTrace(kind,
	user string,
	o CallOptions) *Trace {
	if !o.Eval {
		return nil
	}
	t := &Trace{
		b: atif.NewBuilder(atif.Agent{
			Name:    "gligabao-" + kind,
			Version: agentVersion,
		}),
		dir:   o.Dir,
		store: o.TrajectoryStore,
		user:  user,
	}
	if o.SessionID != "" { // the trajectories of one session share the session ID
		t.b.SetSessionID(o.SessionID)
	}
	return t
}

// Wrap returns llm with every call recorded as steps of the trajectory.
func (t *Trace) Wrap(llm LLM) LLM {
	if t == nil {
		return llm
	}
	return &tracingLLM{
		LLM: llm,
		b:   t.b,
		t:   t,
	}
}

func (t *Trace) User(message string) {
	if t != nil {
		t.b.User(message)
	}
}

func (t *Trace) Agent(message string) {
	if t != nil {
		t.b.Agent(atif.Step{
			Message: message,
		})
	}
}

func (t *Trace) Input(v map[string]any) {
	if t != nil {
		t.b.SetExtra("input", v)
	}
}

// Finish stores the trajectory and returns it (nil if there is no trace). A failed call is stored too (with the
// error in the notes), but the caller only sees the trajectory of a successful one. Failing to store the
// trajectory never fails the call.
func (t *Trace) Finish(callErr error) *atif.Trajectory {
	if t == nil {
		return nil
	}
	if callErr != nil {
		t.b.SetNotes("failed: " + callErr.Error())
	}
	t.mu.Lock()
	if len(t.warnings) > 0 {
		t.b.SetExtra("warnings", slices.Clone(t.warnings))
	}
	t.mu.Unlock()
	traj := t.b.Build()
	if path, err := t.storeFor().Put(context.Background(),
		t.user,
		traj); err != nil {
		log.WithError(err).WithField("trajectory_id", traj.TrajectoryID).Error("store ATIF trajectory")
	} else {
		log.WithFields(log.Fields{"trajectory_id": traj.TrajectoryID, "path": path}).Debug("ATIF trajectory stored")
	}
	return traj
}

// storeFor is where the trajectory goes: the configured store, or the directory.
func (t *Trace) storeFor() atifstore.Store {
	if t.store != nil {
		return t.store
	}
	return atifstore.FS{Dir: t.dir}
}

// Tool records a tool step whose arguments and result are summarized from Go values.
func (t *Trace) Tool(message,
	name string,
	args map[string]any,
	result any) {
	if t == nil {
		return
	}
	res, ok := result.(string)
	if !ok {
		b, _ := json.Marshal(result)
		res = string(b)
	}
	t.b.Tool(message,
		name,
		args,
		res)
}

// EmbedStep records an embedding request as a tool step with its tokens and cost, so they count in the
// trajectory's totals. res gets the usage added.
func (t *Trace) EmbedStep(message,
	name string,
	args,
	res map[string]any,
	usage *llm.EmbedUsage) {
	if t == nil {
		return
	}
	step := atif.Step{
		Message: message,
	}
	if usage != nil {
		step.ModelName = usage.Model
		step.Metrics = &atif.Metrics{
			PromptTokens: usage.InputTokens,
			CostUSD:      usage.CostUSD,
		}
		step.Extra = map[string]any{"provider": usage.Provider}
		res["input_tokens"] = usage.InputTokens
	}
	b, _ := json.Marshal(res)
	t.b.ToolStep(step,
		name,
		args,
		string(b))
}

// TimedTool is Tool for a step that took measurable time (a call to a model other than the LLM client's): the step's
// timestamp is the start of the call, and its extra holds latency_ms, started_at and the provider, so latency can be
// compared across runs.
func (t *Trace) TimedTool(message,
	name string,
	args map[string]any,
	result any,
	tm ToolTiming) {
	if t == nil {
		return
	}
	res, ok := result.(string)
	if !ok {
		b, _ := json.Marshal(result)
		res = string(b)
	}
	step := atif.Step{
		Message:   message,
		ModelName: tm.Model,
		Extra: map[string]any{
			"provider":   tm.Provider,
			"latency_ms": float64(tm.Latency.Microseconds()) / 1000,
		},
	}
	if !tm.Started.IsZero() {
		step.Timestamp = tm.Started.UTC().Format(time.RFC3339Nano)
		step.Extra["started_at"] = step.Timestamp
	}
	if tm.PromptTokens > 0 || tm.CompletionTokens > 0 || tm.CostUSD > 0 {
		step.Metrics = &atif.Metrics{
			PromptTokens:     tm.PromptTokens,
			CompletionTokens: tm.CompletionTokens,
			CostUSD:          tm.CostUSD,
		}
	}
	t.b.ToolStep(step,
		name,
		args,
		res)
}

//---------------------------------------------------------------------------------------------

// describeImages is how the images of a message appear in a trajectory: their bytes are not kept.
func describeImages(images []llm.Image) string {
	var sb strings.Builder
	for _, im := range images {
		fmt.Fprintf(&sb,
			"[image: %s, %d bytes]\n",
			im.MediaType,
			len(im.Data))
	}
	return sb.String()
}

func (l *tracingLLM) Complete(ctx context.Context,
	req llm.Request) (*llm.Response, error) {
	if req.System != "" {
		l.b.System(req.System)
	}
	for _, m := range req.Messages {
		if m.Role == llm.RoleAssistant {
			l.b.Agent(atif.Step{
				Message: m.Content,
			})
			continue
		}
		l.b.User(describeImages(m.Images) + m.Content)
	}
	resp, err := l.LLM.Complete(ctx, req)
	if err != nil {
		return nil, err
	}
	extra := map[string]any{"provider": resp.Provider, "stop_reason": resp.StopReason}
	if resp.Warning != "" {
		extra["warning"] = resp.Warning
		l.t.Warn(resp.Warning)
	}
	l.b.Agent(atif.Step{
		ModelName: resp.Model,
		Message:   resp.Text,
		Metrics: &atif.Metrics{
			PromptTokens:     resp.InputTokens,
			CompletionTokens: resp.OutputTokens,
			CostUSD:          resp.CostUSD,
		},
		Extra: extra,
	})
	return resp, nil
}
