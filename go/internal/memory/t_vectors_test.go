package memory_test

import (
	"context"
	"database/sql"
	"strings"
	"testing"

	"github.com/deepblue-phoenix/gligabao/go/internal/db/relational"
	"github.com/deepblue-phoenix/gligabao/go/internal/db/relational/dbtest"
	"github.com/deepblue-phoenix/gligabao/go/internal/db/vector"
	"github.com/deepblue-phoenix/gligabao/go/internal/llm"
	"github.com/deepblue-phoenix/gligabao/go/internal/memory"
	"github.com/deepblue-phoenix/gligabao/go/internal/memory/memory_core"
	"github.com/deepblue-phoenix/gligabao/go/internal/memory/memory_dataset"
	"github.com/deepblue-phoenix/gligabao/go/internal/memory/memory_remember"
)

// fakeEmbedder embeds every text as [len, 1].
type fakeEmbedder struct{ texts []string }

// aliasLLM extracts "Alicia lives in Berlin": an alias of the stored Alice, and a fact about no stored entity.
type aliasLLM struct{}

type extractLLM struct{}

func (extractLLM) Complete(context.Context,
	llm.Request) (*llm.Response, error) {
	return &llm.Response{
		StopReason: "end_turn",
		Text: `{"entities":[{"name":"Alice","type":"person","description":"engineer"},{"name":"Acme","type":"organization"}],
	"edges":[{"source":"Alice","target":"Acme","relation":"works at"},{"source":"Alice","target":"Paris","relation":"lives in"}]}`,
	}, nil
}

func (f *fakeEmbedder) EmbedBatchUsage(_ context.Context,
	texts []string) ([][]float32, *llm.EmbedUsage, error) {
	f.texts = append(f.texts, texts...)
	out := make([][]float32, len(texts))
	for i, t := range texts {
		out[i] = []float32{float32(len(t)), 1}
	}
	return out, &llm.EmbedUsage{
		Provider:    llm.ProviderOpenAI,
		Model:       "m",
		InputTokens: len(texts),
	}, nil
}

func TestRememberEmbedsEntities(t *testing.T) { dbtest.Run(t, testRememberEmbedsEntities) }

func testRememberEmbedsEntities(t *testing.T,
	d *sql.DB) {
	ctx := context.Background()
	vs, err := vector.NewChromem(":memory:", 2)
	if err != nil {
		t.Fatal(err)
	}
	emb := &fakeEmbedder{}
	opt := memory.WithVectors(vs, emb)

	res, err := memory_remember.Remember(ctx,
		d,
		extractLLM{},
		"u1",
		"work",
		"",
		"Alice works at Acme.",
		relational.Now(),
		opt)
	if err != nil {
		t.Fatal(err)
	}
	// Entities: Alice, Acme, and Paris (created from an edge). Edges: the two facts.
	if res.EmbeddedEntities != 3 || res.EmbeddedEdges != 2 || len(emb.texts) != 5 {
		t.Fatalf("embedded %d entities, %d edges, texts %q",
			res.EmbeddedEntities,
			res.EmbeddedEdges,
			emb.texts)
	}
	if !strings.Contains(strings.Join(emb.texts, "|"), "Alice (person): engineer") {
		t.Errorf("texts = %q", emb.texts)
	}
	dsID, err := relational.DatasetID(ctx,
		d,
		"u1",
		"work")
	if err != nil {
		t.Fatal(err)
	}
	//------------------
	// MEMORY DATASET
	got, err := vs.Query(ctx,
		memory_dataset.EntityDataset(dsID),
		[]float32{1, 1},
		vector.QueryOptions{
			TopK: 10,
		})
	//------------------
	if err != nil || len(got) != 3 {
		t.Fatalf("matches = %v, %v",
			got,
			err)
	}
	for _, m := range got {
		if m.Metadata["kind"] != memory.VectorKindEntity || m.Metadata["name"] == "" {
			t.Errorf("metadata = %v", m.Metadata)
		}
	}
	// The edges are in an index of their own, not mixed with the entities.
	//------------------
	// MEMORY DATASET
	if memory_dataset.EntityDataset(dsID) == memory_dataset.EdgeDataset(dsID) || !strings.HasSuffix(memory_dataset.EntityDataset(dsID), "-entities") ||
		!strings.HasSuffix(memory_dataset.EdgeDataset(dsID), "-edges") {
		t.Errorf("vector datasets: %q, %q",
			memory_dataset.EntityDataset(dsID),
			memory_dataset.EdgeDataset(dsID))
	}
	edgeMatches, err := vs.Query(ctx,
		memory_dataset.EdgeDataset(dsID),
		[]float32{1, 1},
		vector.QueryOptions{
			TopK: 10,
		})
	//------------------
	if err != nil || len(edgeMatches) != 2 {
		t.Fatalf("edge matches = %v, %v",
			edgeMatches,
			err)
	}
	for _, m := range edgeMatches {
		if m.Metadata["kind"] != memory.VectorKindEdge || m.Metadata["relation"] == "" {
			t.Errorf("edge metadata = %v", m.Metadata)
		}
	}

	// Remembering again overwrites the same vectors, and another dataset gets its own vector dataset.
	if _, err := memory_remember.Remember(ctx,
		d,
		extractLLM{},
		"u1",
		"work",
		"",
		"again",
		relational.Now(),
		opt); err != nil {
		t.Fatal(err)
	}
	//------------------
	// MEMORY DATASET
	if got, _ := vs.Query(ctx,
		memory_dataset.EntityDataset(dsID),
		[]float32{1, 1},
		vector.QueryOptions{
			TopK: 10,
		}); len(got) != 3 {
		t.Errorf("after second remember: %d vectors, want 3", len(got))
	}
	if got, _ := vs.Query(ctx,
		memory_dataset.EdgeDataset(dsID),
		[]float32{1, 1},
		vector.QueryOptions{
			TopK: 10,
		}); len(got) != 2 {
		t.Errorf("after second remember: %d edge vectors, want 2 (the repeated facts are the same edges)", len(got))
	}
	//------------------
	if _, err := memory_remember.Remember(ctx,
		d,
		extractLLM{},
		"u1",
		"other",
		"",
		"x",
		relational.Now(),
		opt); err != nil {
		t.Fatal(err)
	}
	otherID, _ := relational.DatasetID(ctx,
		d,
		"u1",
		"other")
	//------------------
	// MEMORY DATASET
	if got, _ := vs.Query(ctx,
		memory_dataset.EntityDataset(otherID),
		[]float32{1, 1},
		vector.QueryOptions{
			TopK: 10,
		}); len(got) != 3 {
		t.Errorf("other dataset: %d vectors, want 3", len(got))
	}
	//------------------

	// Without WithVectors nothing is embedded.
	n := len(emb.texts)
	if _, err := memory_remember.Remember(ctx,
		d,
		extractLLM{},
		"u1",
		"work",
		"",
		"plain",
		relational.Now()); err != nil {
		t.Fatal(err)
	}
	if len(emb.texts) != n {
		t.Error("embedded without WithVectors")
	}
}

func TestRememberTracesEmbedding(t *testing.T) { dbtest.Run(t, testRememberTracesEmbedding) }

func testRememberTracesEmbedding(t *testing.T,
	d *sql.DB) {
	vs, err := vector.NewChromem(":memory:", 2)
	if err != nil {
		t.Fatal(err)
	}
	res, err := memory_remember.Remember(context.Background(),
		d,
		extractLLM{},
		"u1",
		"work",
		"",
		"Alice works at Acme.",
		relational.Now(),
		memory.WithVectors(vs, &fakeEmbedder{}),
		memory_core.WithEval(),
		memory_core.WithTrajectoryDir(t.TempDir()))
	if err != nil {
		t.Fatal(err)
	}
	var names []string
	for _, s := range res.Trajectory.Steps {
		for _, c := range s.ToolCalls {
			names = append(names, c.FunctionName)
		}
		if len(s.ToolCalls) == 1 && s.ToolCalls[0].FunctionName == "embed" {
			if s.Metrics == nil || s.Metrics.PromptTokens != 5 || s.ModelName != "m" {
				t.Errorf("embed step metrics = %+v, model %q",
					s.Metrics,
					s.ModelName)
			}
		}
	}
	if got := strings.Join(names, ","); got != "extract_graph,find_candidates_by_name,load_candidates,embed,store_artifact" {
		t.Errorf("tool steps = %s", got)
	}
}

func (aliasLLM) Complete(context.Context,
	llm.Request) (*llm.Response, error) {
	return &llm.Response{
		StopReason: "end_turn",
		Text: `{"entities":[{"name":"Alicia","type":"person"}],
	"edges":[{"source":"Alicia","target":"Berlin","relation":"lives in"}]}`,
	}, nil
}

func TestCandidatesBySimilarity(t *testing.T) { dbtest.Run(t, testCandidatesBySimilarity) }

func testCandidatesBySimilarity(t *testing.T,
	d *sql.DB) {
	ctx := context.Background()
	vs, err := vector.NewChromem(":memory:", 2)
	if err != nil {
		t.Fatal(err)
	}
	opts := []memory_core.Option{memory.WithVectors(vs, &fakeEmbedder{}), memory_core.WithEval(), memory_core.WithTrajectoryDir(t.TempDir())}
	if _, err := memory_remember.Remember(ctx,
		d,
		extractLLM{},
		"u1",
		"work",
		"",
		"Alice works at Acme.",
		relational.Now(),
		opts...); err != nil {
		t.Fatal(err)
	}

	// Names alone find nothing for Alicia / Berlin; the similar stored entities bring in their facts.
	res, err := memory_remember.Remember(ctx,
		d,
		aliasLLM{},
		"u1",
		"work",
		"",
		"Alicia lives in Berlin.",
		relational.Now(),
		opts...)
	if err != nil {
		t.Fatal(err)
	}
	var search, load bool
	for _, s := range res.Trajectory.Steps {
		for _, c := range s.ToolCalls {
			switch c.FunctionName {
			case "search_similar_entities":
				search = s.Metrics != nil && s.Metrics.PromptTokens > 0
			case "load_candidates":
				load = strings.Contains(s.Observation.Results[0].Content, `"found_by":"similar"`)
			}
		}
	}
	if !search || !load {
		t.Errorf("search step with metrics = %v, candidates found by similarity = %v",
			search,
			load)
	}

	// Without vectors the same call (on a dataset with the same facts) has no search step and no candidates.
	if _, err := memory_remember.Remember(ctx,
		d,
		extractLLM{},
		"u1",
		"plain",
		"",
		"Alice works at Acme.",
		relational.Now()); err != nil {
		t.Fatal(err)
	}
	res, err = memory_remember.Remember(ctx,
		d,
		aliasLLM{},
		"u1",
		"plain",
		"",
		"Alicia lives in Berlin.",
		relational.Now(),
		memory_core.WithEval(),
		memory_core.WithTrajectoryDir(t.TempDir()))
	if err != nil {
		t.Fatal(err)
	}
	for _, s := range res.Trajectory.Steps {
		for _, c := range s.ToolCalls {
			if c.FunctionName == "search_similar_entities" {
				t.Error("searched without vectors")
			}
			if c.FunctionName == "load_candidates" && strings.Contains(s.Observation.Results[0].Content, `"found_by"`) {
				t.Errorf("candidates without a name match: %s", s.Observation.Results[0].Content)
			}
		}
	}
}
