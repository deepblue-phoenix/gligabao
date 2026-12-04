package knowledge_test

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/deepblue-phoenix/gligabao/go/internal/db"
	"github.com/deepblue-phoenix/gligabao/go/internal/db/dbfull"
	"github.com/deepblue-phoenix/gligabao/go/internal/db/relational"
	"github.com/deepblue-phoenix/gligabao/go/internal/evals"
	"github.com/deepblue-phoenix/gligabao/go/internal/evals/core"
	evalsdb "github.com/deepblue-phoenix/gligabao/go/internal/evals/db"
	"github.com/deepblue-phoenix/gligabao/go/internal/evals/knowledge"
	"github.com/deepblue-phoenix/gligabao/go/internal/evals/runner"
	"github.com/deepblue-phoenix/gligabao/go/internal/llm"
	"github.com/deepblue-phoenix/gligabao/go/internal/memory"
	"github.com/deepblue-phoenix/gligabao/go/internal/memory/memory_core"
	"github.com/deepblue-phoenix/gligabao/go/internal/memory/memory_geo"
	"github.com/deepblue-phoenix/gligabao/go/internal/sys/server"
)

// testEvalsDir is the directory of the evals of the repository (relative to this package).
const testOwner = "eval"

const testEvalsDir = "../../../../build/evals_knowledge"

// scriptedLLM answers by what the prompt asks for: the query prompt gets an answer, anything else an extraction.
type scriptedLLM struct {
	answer string
	mu     sync.Mutex
	levels []string // the Reasoning of each request, in order
	models []string // the Model of each request, in order
}

func (l *scriptedLLM) Complete(_ context.Context,
	req llm.Request) (*llm.Response, error) {
	l.mu.Lock()
	l.levels = append(l.levels, req.Reasoning)
	l.models = append(l.models, req.Model)
	l.mu.Unlock()
	out := `{"entities":[{"name":"Alice","type":"person"}],"edges":[]}`
	if len(req.Messages) > 0 && strings.Contains(req.Messages[len(req.Messages)-1].Content, "<graph>") {
		out = `{"answer":"` + l.answer + `","entities":[1],"edges":[]}`
	}
	return &llm.Response{
		Text:         out,
		StopReason:   "end_turn",
		Provider:     llm.ProviderAnthropic,
		Model:        "m",
		InputTokens:  10,
		OutputTokens: 5,
		CostUSD:      0.01,
	}, nil
}

// fakeEmbedder embeds every text as the first unit vector of dims dimensions (the size of the vector store of the database), with
// no tokens and no cost. The server of a case needs an embedder: remember embeds what it stores and query the question.
type fakeEmbedder struct{ dims int }

func (f fakeEmbedder) EmbedBatchUsage(_ context.Context,
	texts []string) ([][]float32, *llm.EmbedUsage, error) {
	out := make([][]float32, len(texts))
	for i := range out {
		out[i] = make([]float32, f.dims)
		out[i][0] = 1
	}
	return out, &llm.EmbedUsage{
		Provider: llm.ProviderOpenAI,
		Model:    "test-embed",
	}, nil
}

// geoLLM is scriptedLLM for a text about Alice living in Paris: it extracts both and says that Paris is a city.
type geoLLM struct{ scriptedLLM }

func (l *geoLLM) Complete(ctx context.Context,
	req llm.Request) (*llm.Response, error) {
	var out string
	switch {
	case strings.Contains(req.System, "geographic places"): // remember: which entities are places
		out = `{"places":[{"entity":0,"kind":"city","query":"Paris, France"}]}`
	case strings.Contains(req.System, "places that a question mentions"):
		out = `{"places":[]}`
	case len(req.Messages) > 0 && strings.Contains(req.Messages[len(req.Messages)-1].Content, "<graph>"):
	default: // extraction
		out = `{"entities":[{"name":"Alice","type":"person"},{"name":"Paris","type":"location"}],"edges":[{"source":"Alice","target":"Paris","relation":"lives_in","description":"Alice lives in Paris"}]}`
	}
	if out == "" {
		return l.scriptedLLM.Complete(ctx, req)
	}
	return &llm.Response{
		Text:         out,
		StopReason:   "end_turn",
		Provider:     llm.ProviderAnthropic,
		Model:        "m",
		InputTokens:  10,
		OutputTokens: 5,
		CostUSD:      0.01,
	}, nil
}

// env is an eval database with a runner on it, and the executor over it.
type env struct {
	t      *testing.T
	db     *db.DB
	r      *runner.Runner
	x      *knowledge.Executor
	atif   string
	lm     *scriptedLLM
	output strings.Builder
}

func newEnv(t *testing.T,
	answer string) *env {
	t.Helper()
	dir := t.TempDir()
	atif := filepath.Join(dir, "atif")
	memory_core.TrajectoryDir = atif
	database, err := dbfull.Open(db.Config{
		SQLitePath: filepath.Join(dir, "eval.db"),
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { database.Close() })
	store, err := evals.StoreFor(database.Backend)
	if err != nil {
		t.Fatal(err)
	}
	e := &env{
		t:    t,
		db:   database,
		r:    runner.New(database.Relational, store),
		atif: atif,
		lm: &scriptedLLM{
			answer: answer,
		},
	}
	e.x = &knowledge.Executor{
		Owner: testOwner,
		DB:    database,
		LLM:   e.lm,
		Embedder: fakeEmbedder{
			dims: database.EmbeddingDimensions,
		},
		TrajectoryDir: atif,
		Out:           &e.output,
	}
	return e
}

// run syncs the eval and runs it once on its own.
func (e *env) run(ev knowledge.Eval) (*core.EvalRun, *core.EvalDef) {
	e.t.Helper()
	ctx := context.Background()
	def, err := e.r.UpsertEvalDef(ctx,
		"eval",
		knowledge.Spec(ev))
	if err != nil {
		e.t.Fatal(err)
	}
	run, err := e.r.RunEval(ctx,
		def,
		e.x,
		runner.EvalOptions{
			Meta: &core.KnowledgeEvalRunMeta{},
		})
	if err != nil {
		e.t.Fatal(err)
	}
	return run, def
}

func kcase(name,
	text,
	query string,
	contains ...string) core.KnowledgeCase {
	c := core.KnowledgeCase{
		Name: name,
	}
	c.Remember = []core.KnowledgeArtifact{{
		Text: text,
	}}
	c.Query, c.ExpectContains = query, contains
	return c
}

func count(t *testing.T,
	d *sql.DB,
	query string,
	args ...any) (n int) {
	t.Helper()
	if err := d.QueryRow(query, args...).Scan(&n); err != nil {
		t.Fatalf("%s: %v",
			query,
			err)
	}
	return n
}

// TestExecutor runs two cases, one passing and one failing its expected answer, and checks what the eval run holds.
func TestExecutor(t *testing.T) {
	e := newEnv(t, "Alice.")
	bad := kcase("bad",
		"Alice is here.",
		"Who?",
		"Bob")
	bad.Remember = append(bad.Remember, core.KnowledgeArtifact{
		Text: "Alice again.",
	})
	run, def := e.run(knowledge.Eval{
		Name: "s",
		Cases: []core.KnowledgeCase{kcase("good",
			"Alice is here.",
			"Who?",
			"alice"), bad},
	})

	if want := (core.Counts{
		Total:     2,
		Completed: 2,
		Passed:    1,
		Failed:    1,
	}); run.Counts != want || run.Status != core.StatusCompleted {
		t.Fatalf("eval run: %+v", run)
	}
	if run.CostUSD <= 0 {
		t.Errorf("cost %v", run.CostUSD)
	}
	d := e.db.Relational
	var runID = run.ID
	if n := count(t,
		d,
		`SELECT COUNT(*) FROM gb_case_runs c JOIN gb_case_defs cd ON cd.id = c.def_id
		WHERE c.eval_run_id = ? AND ((cd.name = 'good' AND c.verdict = 'pass') OR (cd.name = 'bad' AND c.verdict = 'fail')) AND c.status = 'completed' AND c.finished_at IS NOT NULL`,
		runID); n != 2 {
		t.Errorf("case runs with their verdicts: %d", n)
	}
	// good: 2 trajectories (remember, query), 1 check passed; bad: 3 trajectories, 1 problem.
	for name, want := range map[string][3]int{"good": {2, 1, 0}, "bad": {3, 0, 1}} {
		var id int64
		if err := d.QueryRow(`SELECT c.id FROM gb_case_runs c JOIN gb_case_defs cd ON cd.id = c.def_id WHERE c.eval_run_id = ? AND cd.name = ?`,
			runID,
			name).Scan(&id); err != nil {
			t.Fatal(err)
		}
		var passed, problems, answer string
		var steps int
		if err := d.QueryRow(`SELECT passed_checks, problems, answer, steps FROM gb_case_runs_meta_knowledge WHERE case_run_id = ?`, id).Scan(&passed,
			&problems,
			&answer,
			&steps); err != nil {
			t.Fatal(err)
		}
		trajectories := count(t,
			d,
			`SELECT COUNT(*) FROM gb_case_runs_meta_knowledge_trajectories WHERE case_run_id = ?`,
			id)
		if trajectories != want[0] || strings.Count(passed, `","`)+btoi(passed != "[]") != want[1] || strings.Count(problems, `","`)+btoi(problems != "[]") != want[2] || answer != "Alice." || steps == 0 {
			t.Errorf("%s: trajectories %d, passed %s, problems %s, answer %q, steps %d",
				name,
				trajectories,
				passed,
				problems,
				answer,
				steps)
		}
	}
	// The trajectories are files, the first of a case is the remember and the last the query.
	rows, err := d.Query(`SELECT path, kind, seq FROM gb_case_runs_meta_knowledge_trajectories ORDER BY case_run_id, seq`)
	if err != nil {
		t.Fatal(err)
	}
	defer rows.Close()
	for rows.Next() {
		var path, kind string
		var seq int
		if err := rows.Scan(&path,
			&kind,
			&seq); err != nil {
			t.Fatal(err)
		}
		if _, err := os.Stat(path); err != nil || (kind != "remember" && kind != "query") {
			t.Errorf("trajectory %s %s %d: %v",
				path,
				kind,
				seq,
				err)
		}
	}
	// The eval run's metadata sums the cases.
	if n := count(t,
		d,
		`SELECT COUNT(*) FROM gb_eval_runs_meta_knowledge WHERE eval_run_id = ? AND remember_calls = 3 AND query_calls = 2 AND checks_passed = 1 AND checks_failed = 1 AND steps > 0 AND remember_cost_usd > 0 AND query_cost_usd > 0`,
		runID); n != 1 {
		t.Errorf("eval run meta: %d", n)
	}
	// The graph of a case is in its dataset.
	var datasetID int64
	if err := d.QueryRow(`SELECT m.dataset_id FROM gb_case_runs_meta_knowledge m JOIN gb_case_runs c ON c.id = m.case_run_id
		JOIN gb_case_defs cd ON cd.id = c.def_id WHERE cd.name = 'good' AND c.eval_run_id = ?`, runID).Scan(&datasetID); err != nil {
		t.Fatal(err)
	}
	all, err := relational.ListAllDatasetsAnyKind(context.Background(),
		d,
		false)
	if err != nil {
		t.Fatal(err)
	}
	var ds *relational.Dataset
	for i := range all {
		if all[i].ID == datasetID {
			ds = &all[i]
		}
	}
	if ds == nil || ds.Name != knowledge.DatasetName("good", run.ID) {
		t.Fatalf("dataset %d: %+v",
			datasetID,
			ds)
	}
	if g, err := memory.ExportDatasetGraph(context.Background(),
		d,
		ds); err != nil || len(g.Entities) == 0 {
		t.Fatalf("graph: %+v %v",
			g,
			err)
	}
	if out := e.output.String(); !strings.Contains(out, "PASS good") || !strings.Contains(out, "FAIL bad") || !strings.Contains(out, `answer does not contain "Bob"`) {
		t.Errorf("output: %s", out)
	}
	_ = def
}

func btoi(b bool) int {
	if b {
		return 1
	}
	return 0
}

// TestRunsAreIsolatedAndKept runs the same eval twice in the same eval database: the second run does not wipe the first one's
// datasets, and each run works in datasets of its own.
func TestRunsAreIsolatedAndKept(t *testing.T) {
	e := newEnv(t, "Alice.")
	ev := knowledge.Eval{
		Name: "s",
		Cases: []core.KnowledgeCase{kcase("c",
			"Alice is here.",
			"Who?",
			"alice")},
	}
	r1, _ := e.run(ev)
	r2, _ := e.run(ev)
	if r1.ID == r2.ID || r1.Counts.Passed != 1 || r2.Counts.Passed != 1 {
		t.Fatalf("runs: %+v %+v",
			r1,
			r2)
	}
	for _, id := range []core.EvalRunID{r1.ID, r2.ID} {
		name := knowledge.DatasetName("c", id)
		if _, err := relational.EvalDatasetID(context.Background(),
			e.db.Relational,
			testOwner,
			name,
			int64(id)); err != nil {
			t.Fatalf("dataset %q of run %d: %v",
				name,
				id,
				err)
		}
	}
	// The def is the same one for both runs.
	if n := count(t,
		e.db.Relational,
		`SELECT COUNT(DISTINCT def_id) FROM gb_case_runs`); n != 1 {
		t.Errorf("case defs run: %d", n)
	}
}

// TestExpectGeo runs a case with expect_geo against an executor with a geo resolver: the places the LLM finds are stored with the
// resolver's coordinates, and the check passes or fails on them. Without a resolver the case errors.
func TestExpectGeo(t *testing.T) {
	paris := func(lat,
		lon float64) memory_geo.Resolver {
		return memory_geo.Func{
			ResolverName: "fake",
			Fn: func(_ context.Context,
				q memory_geo.Query) (*memory_geo.Place, error) {
				return &memory_geo.Place{
					Latitude:    lat,
					Longitude:   lon,
					Kind:        memory_geo.KindCity,
					DisplayName: "Paris, France",
					Country:     "France",
					CountryCode: "fr",
					Provider:    "fake",
				}, nil
			},
		}
	}
	f := func(v float64) *float64 { return &v }
	c := kcase("where",
		"Alice lives in Paris.",
		"Where does Alice live?",
		"Paris")
	c.ExpectGeo = []core.KnowledgeExpectGeo{
		{
			Entity:      "paris",
			Kind:        "city",
			CountryCode: "FR",
			Latitude:    f(48.86),
			Longitude:   f(2.35),
			RadiusKm:    30,
		},
		{
			Entity: "Alice",
		}, // a person: not stored as a place
	}
	run := func(r memory_geo.Resolver) (*core.EvalRun, *env) {
		e := newEnv(t, "Paris.")
		e.x.LLM, e.x.Geo = &geoLLM{scriptedLLM{
			answer: "Paris.",
		}}, r
		run, _ := e.run(knowledge.Eval{
			Name:  "g",
			Cases: []core.KnowledgeCase{c},
		})
		return run, e
	}

	run1, e := run(paris(48.8566, 2.3522))
	if want := (core.Counts{
		Total:     1,
		Completed: 1,
		Failed:    1,
	}); run1.Counts != want {
		t.Fatalf("counts: %+v", run1.Counts)
	}
	var passed, problems string
	if err := e.db.Relational.QueryRow(`SELECT passed_checks, problems FROM gb_case_runs_meta_knowledge`).Scan(&passed, &problems); err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"place paris: stored as a place", "place paris: kind = city", "place paris: country = FR"} {
		if !strings.Contains(passed, want) {
			t.Errorf("passed checks lack %q: %s",
				want,
				passed)
		}
	}
	if !strings.Contains(problems, "place Alice: not stored as a place") || strings.Contains(problems, "place paris") {
		t.Errorf("problems: %s", problems)
	}

	// The resolver puts Paris on the wrong continent: the coordinates check fails.
	_, e = run(paris(-33.87, 151.21))
	if err := e.db.Relational.QueryRow(`SELECT problems FROM gb_case_runs_meta_knowledge`).Scan(&problems); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(problems, "place paris: at (-33.8700, 151.2100)") {
		t.Errorf("problems: %s", problems)
	}

	// Geo off: the case cannot pass, so it errors instead of failing every check.
	run3, _ := run(nil)
	if run3.Counts.Errored != 1 {
		t.Errorf("without a resolver: %+v", run3.Counts)
	}
}

func TestDatasetName(t *testing.T) {
	for name, want := range map[string]string{
		"remember_query":        "r7-remember_query",
		"job change (v2)":       "r7-job_change__v2_",
		"-lead":                 "r7-_lead",
		strings.Repeat("a", 80): "r7-" + strings.Repeat("a", 61),
	} {
		got := knowledge.DatasetName(name, 7)
		if got != want || len(got) > 64 {
			t.Errorf("DatasetName(%q) = %q, want %q",
				name,
				got,
				want)
		}
	}
}

// TestCaseReasoning checks that the runner's reasoning is the level of each stage, and that a case's own win, stage by stage.
func TestCaseReasoning(t *testing.T) {
	defaults, err := knowledge.ParseReasoning("extract_graph=low, query=High")
	if err != nil {
		t.Fatal(err)
	}
	for _, bad := range []string{"bogus=low", "extract_graph=max", "extract_graph", "web_search=low"} {
		if _, err := knowledge.ParseReasoning(bad); err == nil {
			t.Errorf("%q accepted", bad)
		}
	}
	if m, err := knowledge.ParseReasoning(""); m != nil || err != nil {
		t.Errorf("empty: %v, %v",
			m,
			err)
	}

	e := newEnv(t, "Alice.")
	levels := func(c core.KnowledgeCase,
		reasoning map[string]string) (got []string, run *core.EvalRun) {
		e.lm.levels, e.x.Reasoning = nil, reasoning
		run, _ = e.run(knowledge.Eval{
			Name:  "s",
			Cases: []core.KnowledgeCase{c},
		})
		return e.lm.levels, run
	}
	base := kcase("r1",
		"Alice is here.",
		"Who?",
		"alice")
	if got, run := levels(base, defaults); run.Counts.Passed != 1 || fmt.Sprint(got) != "[low high]" { // extract, then answer
		t.Errorf("run levels: %v %+v",
			got,
			run.Counts)
	}
	over := kcase("r2",
		"Alice is here.",
		"Who?",
		"alice")
	over.Reasoning = map[string]string{"extract_graph": "none", "query": "medium"}
	if got, run := levels(over, defaults); run.Counts.Passed != 1 || fmt.Sprint(got) != "[none medium]" {
		t.Errorf("case levels: %v %+v",
			got,
			run.Counts)
	}
	part := kcase("r3",
		"Alice is here.",
		"Who?",
		"alice")
	part.Reasoning = map[string]string{"extract_graph": "medium"}
	if got, run := levels(part, defaults); run.Counts.Passed != 1 || fmt.Sprint(got) != "[medium high]" {
		t.Errorf("partial case levels: %v %+v",
			got,
			run.Counts)
	}
	if got, run := levels(kcase("r4",
		"Alice is here.",
		"Who?",
		"alice"), nil); run.Counts.Passed != 1 || fmt.Sprint(got) != "[none none]" {
		t.Errorf("default levels: %v %+v",
			got,
			run.Counts)
	}
}

// TestCaseModels checks that the runner's models are the model of each stage of remember and of the query, and that a case's own
// win, stage by stage.
func TestCaseModels(t *testing.T) {
	defaults, err := knowledge.ParseModels("extract_graph=ex, query=ans")
	if err != nil || defaults["extract_graph"] != "ex" || defaults["query"] != "ans" {
		t.Fatalf("%v, %v",
			defaults,
			err)
	}
	for _, bad := range []string{"bogus=x", "extract_graph", "query=a b"} {
		if _, err := knowledge.ParseModels(bad); err == nil {
			t.Errorf("%q accepted", bad)
		}
	}
	if m, err := knowledge.ParseModels("detect_geo=g, web_search=w"); err != nil || len(m) != 2 { // a stage of both pipelines, and a remember one
		t.Errorf("%v, %v",
			m,
			err)
	}
	if m, err := knowledge.ParseModels(""); m != nil || err != nil {
		t.Errorf("empty: %v, %v",
			m,
			err)
	}

	e := newEnv(t, "Alice.")
	models := func(c core.KnowledgeCase,
		m map[string]string) []string {
		e.lm.models, e.x.Models = nil, m
		if run, _ := e.run(knowledge.Eval{
			Name:  "m",
			Cases: []core.KnowledgeCase{c},
		}); run.Counts.Passed != 1 {
			t.Fatalf("%s: %+v",
				c.Name,
				run.Counts)
		}
		return e.lm.models
	}
	if got := models(kcase("m1",
		"Alice is here.",
		"Who?",
		"alice"), defaults); fmt.Sprint(got) != "[ex ans]" { // extract, then answer
		t.Errorf("run models: %v", got)
	}
	over := kcase("m2",
		"Alice is here.",
		"Who?",
		"alice")
	over.Models = map[string]string{"query": "mine"}
	if got := models(over, defaults); fmt.Sprint(got) != "[ex mine]" {
		t.Errorf("case models: %v", got)
	}
	if got := models(kcase("m3",
		"Alice is here.",
		"Who?",
		"alice"), nil); fmt.Sprint(got) != "[ ]" {
		t.Errorf("default models: %q", got)
	}
}

// TestErroredCase checks that a case that cannot run is an errored case run with the reason, and the next case still runs.
func TestErroredCase(t *testing.T) {
	e := newEnv(t, "Alice.")
	bad := kcase("bad",
		"Alice is here.",
		"Who?",
		"alice")
	bad.Reasoning = map[string]string{"nope": "low"}
	missing := kcase("missing",
		"",
		"Who?",
		"alice")
	missing.Remember = []core.KnowledgeArtifact{{
		TextFile: "no-such-file.txt",
	}}
	run, _ := e.run(knowledge.Eval{
		Name: "s",
		Cases: []core.KnowledgeCase{bad, missing, kcase("ok",
			"Alice is here.",
			"Who?",
			"alice")},
	})
	if want := (core.Counts{
		Total:     3,
		Completed: 1,
		Errored:   2,
		Passed:    1,
	}); run.Counts != want || run.Status != core.StatusCompleted {
		t.Fatalf("eval run: %+v", run)
	}
	if n := count(t,
		e.db.Relational,
		`SELECT COUNT(*) FROM gb_case_runs WHERE eval_run_id = ? AND status = 'errored' AND verdict = '' AND error <> ''`,
		run.ID); n != 2 {
		t.Errorf("errored case runs: %d", n)
	}
	if out := e.output.String(); !strings.Contains(out, "FAIL bad: reasoning") || !strings.Contains(out, "FAIL missing") {
		t.Errorf("output: %s", out)
	}
}

// cancelOnCall cancels a context when the LLM is first called.
type cancelOnCall struct {
	memory_core.LLM
	cancel context.CancelFunc
}

func (c cancelOnCall) Complete(ctx context.Context,
	req llm.Request) (*llm.Response, error) {
	c.cancel()
	return c.LLM.Complete(ctx, req)
}

// TestCancelled checks that a run whose context ends is cancelled: the case that was running is a cancelled case run, and the
// case that was not reached has none (it is pending).
func TestCancelled(t *testing.T) {
	e := newEnv(t, "Alice.")
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	e.x.LLM = cancelOnCall{
		LLM:    e.lm,
		cancel: cancel,
	}
	ev := knowledge.Eval{
		Name: "s",
		Cases: []core.KnowledgeCase{kcase("a",
			"Alice is here.",
			"Who?",
			"alice"), kcase("b",
			"Alice is here.",
			"Who?",
			"alice")},
	}
	def, err := e.r.UpsertEvalDef(ctx,
		"eval",
		knowledge.Spec(ev))
	if err != nil {
		t.Fatal(err)
	}
	run, err := e.r.RunEval(ctx,
		def,
		e.x,
		runner.EvalOptions{
			Meta: &core.KnowledgeEvalRunMeta{},
		})
	if err == nil || run == nil || run.Status != core.StatusCancelled || run.Counts.Cancelled != 1 || run.Counts.Pending != 1 || run.FinishedAt == nil {
		t.Errorf("cancelled run: %+v %v",
			run,
			err)
	}
	if n := count(t,
		e.db.Relational,
		`SELECT COUNT(*) FROM gb_case_runs WHERE eval_run_id = ? AND status = 'cancelled'`,
		run.ID); n != 1 {
		t.Errorf("cancelled case runs: %d", n)
	}
}

func TestLoadEvals(t *testing.T) {
	evals, err := knowledge.LoadEvals(testEvalsDir)
	if err != nil || len(evals) == 0 {
		t.Fatalf("%v, %v",
			evals,
			err)
	}
	// Every case of the evals sets the reasoning of every stage, and of the query, explicitly to none, so a run does not depend
	// on the server's defaults and is the baseline for comparing levels.
	for _, ev := range evals {
		if ev.Name == "" || len(ev.Cases) == 0 {
			t.Errorf("eval %+v", ev)
		}
		for _, c := range ev.Cases {
			for _, stage := range knowledge.ReasoningStages() {
				if c.Reasoning[stage] != "none" {
					t.Errorf("%s/%s: reasoning[%s] = %q, want none",
						ev.Name,
						c.Name,
						stage,
						c.Reasoning[stage])
				}
			}
		}
		// The spec can be put in a database.
		if spec := knowledge.Spec(ev); len(spec.Cases) != len(ev.Cases) || spec.Type != core.TypeKnowledge {
			t.Errorf("spec of %s: %+v",
				ev.Name,
				spec)
		}
	}
	// A selection of one eval and one case.
	sel, err := knowledge.SelectEvals(evals,
		evals[0].Name,
		[]string{evals[0].Cases[0].Name})
	if err != nil || len(sel) != 1 || len(sel[0].Cases) != 1 {
		t.Errorf("SelectEvals: %+v %v",
			sel,
			err)
	}
}

func TestTextFileErrors(t *testing.T) {
	dir := t.TempDir()
	write := func(body string) {
		if err := os.WriteFile(filepath.Join(dir, "s.json"),
			[]byte(body),
			0o644); err != nil {
			t.Fatal(err)
		}
	}
	write(`{"name":"s","cases":[{"name":"a","remember":[{"text_file":"missing.txt"}]}]}`)
	if _, err := knowledge.LoadEvals(dir); err == nil {
		t.Fatal("missing text_file accepted")
	}
	write(`{"name":"s","cases":[{"name":"a","remember":[{"text":"x","text_file":"s.json"}]}]}`)
	if _, err := knowledge.LoadEvals(dir); err == nil {
		t.Fatal("text and text_file accepted")
	}
	write(`{"name":"s","cases":[{"name":"a","remember":[{"text_file":"s.json"}]}]}`)
	if _, err := knowledge.LoadEvals(dir); err != nil {
		t.Fatalf("a text_file that exists: %v", err)
	}
}

// TestTextAsList checks that the "text" of a remember entry is a string or a list of strings (joined with a space), and that
// anything else is refused.
func TestTextAsList(t *testing.T) {
	dir := t.TempDir()
	load := func(text string) ([]knowledge.Eval, error) {
		body := `{"name":"s","cases":[{"name":"a","remember":[{"text":` + text + `,"reference_time":"2024-01-01T00:00:00Z"}]}]}`
		if err := os.WriteFile(filepath.Join(dir, "s.json"),
			[]byte(body),
			0o644); err != nil {
			t.Fatal(err)
		}
		return knowledge.LoadEvals(dir)
	}
	for text, want := range map[string]string{`"one two"`: "one two", `["one", "two", "three"]`: "one two three", `[]`: "", `["only"]`: "only"} {
		evals, err := load(text)
		if err != nil {
			t.Fatalf("%s: %v",
				text,
				err)
		}
		m := evals[0].Cases[0].Remember[0]
		if m.Text != want || m.ReferenceTime != "2024-01-01T00:00:00Z" {
			t.Errorf("%s: got %+v, want text %q",
				text,
				m,
				want)
		}
	}
	for _, text := range []string{`5`, `[1]`, `{"a":1}`} {
		if _, err := load(text); err == nil {
			t.Errorf("%s accepted", text)
		}
	}
}

// commentaryLLM records the requests it gets and answers with a fixed commentary.
type commentaryLLM struct {
	mu   sync.Mutex
	reqs []llm.Request
}

func (l *commentaryLLM) Complete(_ context.Context,
	req llm.Request) (*llm.Response, error) {
	l.mu.Lock()
	l.reqs = append(l.reqs, req)
	l.mu.Unlock()
	return &llm.Response{
		Text:         "Cause: the extractor missed Bob.",
		Model:        req.Model,
		InputTokens:  1000,
		OutputTokens: 200,
		CostUSD:      0.002,
	}, nil
}

// TestCommentary checks the eval commentary: it is offered only for a case that fails, nothing is sent to the LLM unless the
// person says yes, and the commentary (made of the failure and the trajectories) is printed under the failure log before the
// person's confirmation is waited for.
func TestCommentary(t *testing.T) {
	failing := kcase("fails",
		"Alice is here.",
		"Who?",
		"bob")
	passing := kcase("passes",
		"Alice is here.",
		"Who?",
		"alice")
	errored := kcase("errors",
		"Alice is here.",
		"Who?",
		"alice")
	errored.Reasoning = map[string]string{"nope": "low"}
	ev := knowledge.Eval{
		Name:  "s",
		Cases: []core.KnowledgeCase{passing, failing, errored},
	}

	t.Run("yes", func(t *testing.T) {
		e := newEnv(t, "Alice")
		cl := &commentaryLLM{}
		// Failing case: y, then Enter after the commentary; the errored case: "x" (not an answer), n.
		e.x.Commentary = &knowledge.Commentary{
			LLM: cl,
			In:  strings.NewReader("y\n\nx\nn\n"),
		}
		e.run(ev)
		if len(cl.reqs) != 1 {
			t.Fatalf("LLM calls: %d, want 1 (only the failing case, answered y)", len(cl.reqs))
		}
		req := cl.reqs[0]
		if req.Model != "claude-sonnet-5-5" {
			t.Errorf("model: %q", req.Model)
		}
		prompt := req.Messages[0].Content
		for _, want := range []string{"Eval case: fails", `answer does not contain "bob"`, "ATIF trajectory 2 of 2", "gligabao-query", "Alice is here."} {
			if !strings.Contains(prompt, want) {
				t.Errorf("prompt lacks %q:\n%s",
					want,
					prompt)
			}
		}
		out := e.output.String()
		fail := strings.Index(out, "FAIL fails")
		prompted := strings.Index(out, "Run commentary on this failure? [y/N]")
		text := strings.Index(out, "Cause: the extractor missed Bob.")
		enter := strings.Index(out, "Press Enter to continue")
		if !(fail >= 0 && fail < prompted && prompted < text && text < enter) {
			t.Errorf("order in output (fail, prompt, text, enter) = %d, %d, %d, %d:\n%s",
				fail,
				prompted,
				text,
				enter,
				out)
		}
		if want := "tokens: 1000 in, 200 out; cost $0.002000; commentary total this run: $0.002000 (1)"; !strings.Contains(out, want) {
			t.Errorf("no cost line %q in: %s",
				want,
				out)
		}
		if n, usd := e.x.Commentary.Total(); n != 1 || usd != 0.002 {
			t.Errorf("total: %d, %v",
				n,
				usd)
		}
		if strings.Count(out, "Run commentary on this failure?") != 3 || !strings.Contains(out, "please answer y or n") {
			t.Errorf("prompts: %s", out)
		}
		if strings.Contains(out, "PASS passes") && strings.Index(out, "PASS passes") > prompted {
			t.Errorf("the passing case ran after the prompt of the failing one: %s", out)
		}
	})

	t.Run("no", func(t *testing.T) {
		e := newEnv(t, "Alice")
		cl := &commentaryLLM{}
		e.x.Commentary = &knowledge.Commentary{
			LLM: cl,
			In:  strings.NewReader("n\n\n"),
		}
		e.run(ev)
		if len(cl.reqs) != 0 || strings.Contains(e.output.String(), "Press Enter") {
			t.Errorf("declined: %d LLM calls, output: %s",
				len(cl.reqs),
				e.output.String())
		}
	})

	t.Run("off", func(t *testing.T) {
		e := newEnv(t, "Alice")
		e.run(ev)
		if strings.Contains(e.output.String(), "commentary") {
			t.Errorf("commentary is off but the output mentions it: %s", e.output.String())
		}
	})

	t.Run("input ends", func(t *testing.T) {
		e := newEnv(t, "Alice")
		cl := &commentaryLLM{}
		e.x.Commentary = &knowledge.Commentary{
			LLM: cl,
			In:  strings.NewReader(""),
		}
		e.run(ev) // EOF counts as no, and the run goes on
		if len(cl.reqs) != 0 {
			t.Errorf("LLM calls: %d", len(cl.reqs))
		}
	})
}

// TestPipelineModels checks that one model per pipeline becomes the model of every LLM stage of that pipeline, and that an empty
// one leaves its pipeline alone.
func TestPipelineModels(t *testing.T) {
	rem, q, err := knowledge.PipelineModels("big", "")
	if err != nil || len(q) != 0 || rem["extract_graph"] != "big" || rem["resolve_edges"] != "big" || rem["detect_geo"] != "big" || rem["web_search"] != "big" ||
		rem["extract_image"] != "" || rem["query"] != "" {
		t.Errorf("remember only: %v, %v, %v",
			rem,
			q,
			err)
	}
	rem, q, err = knowledge.PipelineModels("", " other ")
	if err != nil || len(rem) != 0 || q["query"] != "other" || q["detect_geo"] != "other" || len(q) != 2 {
		t.Errorf("query only: %v, %v, %v",
			rem,
			q,
			err)
	}
	if rem, q, err = knowledge.PipelineModels("", ""); rem != nil || q != nil || err != nil {
		t.Errorf("none: %v, %v, %v",
			rem,
			q,
			err)
	}
	if _, _, err = knowledge.PipelineModels("a b", ""); err == nil {
		t.Error("a model name with a space was accepted")
	}
}

// TestPipelineReasoning checks that one level per pipeline becomes the level of every stage of that pipeline that thinks, that "none"
// is a level of its own, and that an empty one leaves its pipeline alone.
func TestPipelineReasoning(t *testing.T) {
	rem, q, err := knowledge.PipelineReasoning("high", "")
	if err != nil || len(q) != 0 || rem["extract_graph"] != "high" || rem["resolve_edges"] != "high" || rem["detect_geo"] != "high" ||
		rem["extract_image"] != "" || rem["query"] != "" {
		t.Errorf("remember only: %v, %v, %v",
			rem,
			q,
			err)
	}
	rem, q, err = knowledge.PipelineReasoning("", " None ")
	if err != nil || len(rem) != 0 || q["query"] != "none" || q["detect_geo"] != "none" || len(q) != 2 {
		t.Errorf("query only: %v, %v, %v",
			rem,
			q,
			err)
	}
	if rem, q, err = knowledge.PipelineReasoning("", ""); rem != nil || q != nil || err != nil {
		t.Errorf("none: %v, %v, %v",
			rem,
			q,
			err)
	}
	if _, _, err = knowledge.PipelineReasoning("extreme", ""); !errors.Is(err, memory_core.ErrInvalidReasoning) {
		t.Errorf("an unknown level: %v", err)
	}
}

// TestRerunner checks the rerun of a failed case with other models: it is a run of its own in the experiment run of the case run
// (which then counts it and its cost), made from the same input, with the chosen model for every stage of each pipeline over the
// models the run had; and what cannot be rerun is refused.
func TestRerunner(t *testing.T) {
	ctx := context.Background()
	e := newEnv(t, "Alice.") // the original run answers Alice, so "bob" is not in the answer
	e.x.Models = map[string]string{"extract_graph": "base-extract"}
	ev := knowledge.Eval{
		Name: "rr",
		Cases: []core.KnowledgeCase{kcase("c1",
			"Alice is here.",
			"Who?",
			"bob")},
	}
	def, err := e.r.UpsertEvalDef(ctx,
		"eval",
		knowledge.Spec(ev))
	if err != nil {
		t.Fatal(err)
	}
	xdef, err := e.r.EnsureExperiment(ctx,
		"eval",
		"rerun-exp",
		"",
		[]core.EvalDefID{def.ID})
	if err != nil {
		t.Fatal(err)
	}
	xr, err := e.r.StartExperimentRun(ctx,
		xdef,
		core.Params{"models": map[string]string{"extract_graph": "base-extract"}})
	if err != nil {
		t.Fatal(err)
	}
	run, err := e.r.RunEval(ctx,
		def,
		e.x,
		runner.EvalOptions{
			ExperimentRunID: &xr.Run().ID,
			Params:          core.Params{"models": map[string]string{"extract_graph": "base-extract"}},
			Meta:            &core.KnowledgeEvalRunMeta{},
		})
	if err != nil || run.Counts.Failed != 1 {
		t.Fatalf("the original run: %v %+v",
			err,
			run)
	}
	cases, err := e.r.Store.ListCaseRuns(ctx,
		e.r.DB,
		"eval",
		run.ID)
	if err != nil || len(cases) != 1 {
		t.Fatalf("case runs: %v %v",
			cases,
			err)
	}
	orig := cases[0]
	newRerunner := func(lm memory_core.LLM) *knowledge.Rerunner {
		return knowledge.NewRerunnerWith(server.EvalEnv{
			Ctx: ctx,
			DB:  e.db,
			LLM: lm,
			Embedder: fakeEmbedder{
				dims: e.db.EmbeddingDimensions,
			},
			Prices: llm.NewPriceTable(nil),
		},
			knowledge.RerunnerOptions{})
	}
	if knowledge.NewRerunnerWith(server.EvalEnv{
		Ctx: ctx,
		DB:  e.db,
	},
		knowledge.RerunnerOptions{}) != nil {
		t.Error("a rerunner without an LLM")
	}

	// While the experiment run is going, nothing is added to it.
	rr := newRerunner(&scriptedLLM{
		answer: "Bob.",
	})
	if _, err := rr.Rerun(ctx,
		testOwner,
		orig.ID,
		core.RerunOptions{
			RememberModel: "claude-opus-5-5",
		}); !errors.Is(err, core.ErrRerunRefused) {
		t.Errorf("rerun in a running experiment run: %v", err)
	}
	if err := xr.Add(ctx, run); err != nil {
		t.Fatal(err)
	}
	if err := xr.Finish(ctx, nil); err != nil {
		t.Fatal(err)
	}
	for _, bad := range []struct {
		id   core.CaseRunID
		opts core.RerunOptions
		want error
	}{
		{999999, core.RerunOptions{}, evalsdb.ErrNotFound},
		{orig.ID, core.RerunOptions{
			RememberModel: "a b",
		}, memory_core.ErrInvalidModels},
		{orig.ID, core.RerunOptions{
			QueryReasoning: "extreme",
		}, memory_core.ErrInvalidReasoning},
	} {
		if _, err := rr.Rerun(ctx,
			testOwner,
			bad.id,
			bad.opts); !errors.Is(err, bad.want) {
			t.Errorf("rerun %+v: %v, want %v",
				bad,
				err,
				bad.want)
		}
	}

	lm := &scriptedLLM{
		answer: "Bob.",
	}
	rr = newRerunner(lm)
	id, err := rr.Rerun(ctx,
		testOwner,
		orig.ID,
		core.RerunOptions{
			RememberModel:     "claude-opus-5-5",
			QueryModel:        "claude-sonnet-5-5",
			RememberReasoning: "High",
			QueryReasoning:    "low",
		})
	if err != nil || id == 0 || id == orig.ID {
		t.Fatalf("rerun: %v, %v",
			id,
			err)
	}
	rr.Wait()

	re, err := e.r.Store.GetCaseRun(ctx,
		e.r.DB,
		"eval",
		id)
	if err != nil {
		t.Fatal(err)
	}
	if re.Status != core.StatusCompleted || re.Verdict != core.VerdictPass || re.DefID != orig.DefID || re.EvalRunID == run.ID {
		t.Errorf("the rerun's case run: %+v", re)
	}
	if m, ok := re.Meta.(*core.KnowledgeCaseRunMeta); !ok || m.Answer != "Bob." || len(m.Trajectories) != 2 || m.DatasetID == nil {
		t.Errorf("the rerun's meta: %+v", re.Meta)
	}
	rer, err := e.r.Store.GetEvalRun(ctx,
		e.r.DB,
		"eval",
		re.EvalRunID)
	if err != nil {
		t.Fatal(err)
	}
	if rer.ExperimentRunID == nil || *rer.ExperimentRunID != xr.Run().ID || rer.Status != core.StatusCompleted || rer.Counts.Total != 1 || rer.Counts.Passed != 1 {
		t.Errorf("the rerun's eval run: %+v", rer)
	}
	if rer.Params[core.ParamRerunOf] != float64(orig.ID) || rer.Params[core.ParamRememberModel] != "claude-opus-5-5" || rer.Params[core.ParamQueryModel] != "claude-sonnet-5-5" ||
		rer.Params[core.ParamRememberReasoning] != "high" || rer.Params[core.ParamQueryReasoning] != "low" {
		t.Errorf("the rerun's params: %v", rer.Params)
	}
	// Every remember stage that ran got the remember model over the run's own base model; the query got the query model (its detection
	// of the places of the question, then its answer).
	if fmt.Sprint(lm.models) != "[claude-opus-5-5 claude-sonnet-5-5 claude-sonnet-5-5]" {
		t.Errorf("models of the rerun's calls: %v", lm.models)
	}
	if fmt.Sprint(lm.levels) != "[high low low]" {
		t.Errorf("reasoning levels of the rerun's calls: %v", lm.levels)
	}
	xrun, err := e.r.Store.GetExperimentRun(ctx,
		e.r.DB,
		"eval",
		xr.Run().ID)
	if err != nil {
		t.Fatal(err)
	}
	if xrun.Counts.Total != 2 || xrun.Counts.Passed != 1 || xrun.Counts.Failed != 1 || xrun.CostUSD <= run.CostUSD || xrun.Status != core.StatusCompleted {
		t.Errorf("the experiment run after the rerun: %+v", xrun)
	}
	evalRuns, err := e.r.Store.ListEvalRunsOfExperimentRun(ctx,
		e.r.DB,
		"eval",
		xr.Run().ID)
	if err != nil || len(evalRuns) != 2 {
		t.Errorf("eval runs of the experiment run: %d, %v",
			len(evalRuns),
			err)
	}
	if o, err := e.r.Store.GetCaseRun(ctx,
		e.r.DB,
		"eval",
		orig.ID); err != nil || o.Verdict != core.VerdictFail {
		t.Errorf("the original case run changed: %+v, %v",
			o,
			err)
	}

	// With neither model given the stages keep the models of the run; and a rerun of a rerun repeats the same case.
	llm2 := &scriptedLLM{
		answer: "Bob.",
	}
	rr = newRerunner(llm2)
	id2, err := rr.Rerun(ctx,
		testOwner,
		id,
		core.RerunOptions{})
	if err != nil {
		t.Fatal(err)
	}
	rr.Wait()
	if fmt.Sprint(llm2.models) != "[base-extract  ]" {
		t.Errorf("models of the second rerun: %v", llm2.models)
	}
	if re2, err := e.r.Store.GetCaseRun(ctx,
		e.r.DB,
		"eval",
		id2); err != nil || re2.Verdict != core.VerdictPass || re2.DefID != orig.DefID {
		t.Errorf("rerun of a rerun: %+v, %v",
			re2,
			err)
	}
}
