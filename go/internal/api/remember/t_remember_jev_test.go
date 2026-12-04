package remember

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/deepblue-phoenix/gligabao/go/internal/db/relational/dbtest"
	"github.com/deepblue-phoenix/gligabao/go/internal/memory/memory_core"
	"github.com/deepblue-phoenix/gligabao/go/internal/sys/jev"

	"github.com/deepblue-phoenix/gligabao/go/internal/sys/httputil/httputiltest"
)

type fakeJev struct {
	err   error
	lang  string
	calls int
}

func (f *fakeJev) Classify(context.Context,
	string) (*jev.Classification, jev.Call, error) {
	f.calls++
	call := jev.Call{
		Started: time.Now(),
		Latency: 12 * time.Millisecond,
	}
	if f.err != nil {
		return nil, call, f.err
	}
	return &jev.Classification{
		Complexity:   jev.Medium,
		Confidence:   0.7,
		Model:        "jev-1",
		InputTokens:  30,
		OutputTokens: 5,
		Call:         call,
	}, call, nil
}

func (f *fakeJev) ClassifyLanguage(context.Context,
	string) (*jev.LanguageClassification, jev.Call, error) {
	f.calls++
	call := jev.Call{
		Started: time.Now(),
		Latency: 3 * time.Millisecond,
	}
	if f.err != nil {
		return nil, call, f.err
	}
	return &jev.LanguageClassification{
		Language:   f.lang,
		Confidence: 0.9,
		Model:      "jev-1",
		Call:       call,
	}, call, nil
}

func TestRememberJev(t *testing.T) { dbtest.Run(t, testRememberJev) }

// testRememberJev: with Jev configured the classify_complexity step runs first and its latency is in the trajectory; a
// Jev failure never fails remember; without Jev there is no step.
func testRememberJev(t *testing.T,
	d *sql.DB) {
	llm := fakeLLM{`{"entities":[{"name":"Alice","type":"person"}],"edges":[]}`}
	body := `{"user_id":"u1","text":"Alice works at Acme."}`

	run := func(jv memory_core.Classifier) (steps []map[string]any) {
		t.Helper()
		var opts []memory_core.Option
		if jv != nil {
			opts = append(opts, memory_core.WithJev(jv))
		}
		rec := httptest.NewRecorder()
		testEvalHandler(t,
			d,
			llm,
			opts...).ServeHTTP(rec, httputiltest.NewRequest("POST",
			"/v1/gb/eval/remember",
			strings.NewReader(body)))
		if rec.Code != 200 {
			t.Fatalf("status %d: %s",
				rec.Code,
				rec.Body)
		}
		var out struct {
			Trajectory struct {
				Steps []map[string]any `json:"steps"`
			} `json:"trajectory"`
		}
		if err := json.Unmarshal(rec.Body.Bytes(), &out); err != nil {
			t.Fatal(err)
		}
		return out.Trajectory.Steps
	}
	find := func(steps []map[string]any) map[string]any {
		for _, s := range steps {
			if tc, ok := s["tool_calls"].([]any); ok && len(tc) > 0 && tc[0].(map[string]any)["function_name"] == "classify_complexity" {
				return s
			}
		}
		return nil
	}

	if find(run(nil)) != nil {
		t.Error("classify_complexity ran without Jev")
	}

	fj := &fakeJev{}
	s := find(run(fj))
	if s == nil || fj.calls != 1 {
		t.Fatalf("step = %v, calls = %d",
			s,
			fj.calls)
	}
	extra := s["extra"].(map[string]any)
	if extra["latency_ms"].(float64) != 12 || extra["provider"] != "jev" || s["model_name"] != "jev-1" {
		t.Errorf("step = %v", s)
	}
	res := s["observation"].(map[string]any)["results"].([]any)[0].(map[string]any)["content"].(string)
	if !strings.Contains(res, `"complexity":"medium"`) || !strings.Contains(res, `"confidence":0.7`) {
		t.Errorf("result = %s", res)
	}

	s = find(run(&fakeJev{
		err: errors.New("down"),
	}))
	if s == nil || !strings.Contains(s["observation"].(map[string]any)["results"].([]any)[0].(map[string]any)["content"].(string), "down") {
		t.Errorf("failed step = %v", s)
	}
}

func TestDetectCodeLanguage(t *testing.T) { dbtest.Run(t, testDetectCodeLanguage) }

// testDetectCodeLanguage: with Jev the language is its class and the call is recorded; the "unsupported" class is rejected as an invalid
// request; a Jev failure is an UnavailableError; without Jev the content guess is used.
func testDetectCodeLanguage(t *testing.T,
	d *sql.DB) {
	ctx := context.Background()
	goCode := "func main() {}\n"

	fj := &fakeJev{lang: jev.LangGo}
	lang, how, err := detectCodeLanguage(ctx, d, "u1", goCode, fj)
	if err != nil || lang != "go" || how != "jev" || fj.calls != 1 {
		t.Fatalf("jev: %q %q %v calls=%d", lang, how, err, fj.calls)
	}
	lang, how, err = detectCodeLanguage(ctx, d, "u1", goCode, nil)
	if err != nil || lang != "go" || how != "content" {
		t.Fatalf("no jev: %q %q %v", lang, how, err)
	}
	var unavailable *UnavailableError
	if _, _, err = detectCodeLanguage(ctx, d, "u1", goCode, &fakeJev{err: errors.New("down")}); !errors.As(err, &unavailable) {
		t.Fatalf("want UnavailableError, got %v", err)
	}
	// "unsupported" comes back as a language, and prepare turns it into an invalid request via memory_code.Resolve
	if lang, _, err = detectCodeLanguage(ctx, d, "u1", "fn main() {}", &fakeJev{lang: jev.Unsupported}); err != nil || lang != jev.Unsupported {
		t.Fatalf("unsupported: %q %v", lang, err)
	}
}
