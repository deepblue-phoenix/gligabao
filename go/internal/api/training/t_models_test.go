package training_test

import (
	"context"
	"crypto/sha256"
	"database/sql"
	"encoding/hex"
	"encoding/json"
	"errors"
	"github.com/deepblue-phoenix/gligabao/go/internal/sys/httputil"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/deepblue-phoenix/gligabao/go/gbruntime"
	"github.com/deepblue-phoenix/gligabao/go/internal/api/training"
	"github.com/deepblue-phoenix/gligabao/go/internal/db/relational/dbtest"
	"github.com/deepblue-phoenix/gligabao/go/internal/sys/ml_sidecar"
	core "github.com/deepblue-phoenix/gligabao/go/internal/training"
	trainingdb "github.com/deepblue-phoenix/gligabao/go/internal/training/db"
	"github.com/deepblue-phoenix/gligabao/go/monitoring"
)

func TestTrainedModelEndpoints(t *testing.T) { dbtest.Run(t, testTrainedModelEndpoints) }

func testTrainedModelEndpoints(t *testing.T,
	d *sql.DB) {
	ctx := context.Background()
	for _, m := range []trainingdb.TrainedModel{
		{
			JobID:         "j1",
			ModelSize:     "4b",
			NumTrainSteps: 10,
			Path:          "trained/j1",
		},
		{
			JobID:         "j2",
			ModelSize:     "12b",
			NumTrainSteps: 20,
			Path:          "trained/j2",
			Dataset:       "mine.jsonl",
		},
	} {
		if _, _, err := trainingdb.RecordTrainedModel(ctx,
			d,
			withUser(m)); err != nil {
			t.Fatal(err)
		}
	}
	get := func(h http.HandlerFunc,
		url,
		path string) *httptest.ResponseRecorder {
		rec := httptest.NewRecorder()
		req := userReq("GET",
			url,
			nil)
		if path != "" {
			req.SetPathValue("id", path)
		}
		h(rec, req)
		return rec
	}

	rec := get(training.ListModelsOf(d),
		"/x",
		"")
	var list struct{ Models []trainingdb.TrainedModel }
	if err := json.Unmarshal(rec.Body.Bytes(), &list); err != nil || rec.Code != 200 || len(list.Models) != 2 ||
		list.Models[0].JobID != "j2" || list.Models[1].JobID != "j1" || list.Models[0].Files == nil {
		t.Fatalf("list: %d %s",
			rec.Code,
			rec.Body)
	}
	if err := json.Unmarshal(get(training.ListModelsOf(d),
		"/x?limit=1",
		"").Body.Bytes(), &list); err != nil || len(list.Models) != 1 {
		t.Fatalf("limit: %+v", list)
	}
	for url, want := range map[string]int{"/x?limit=0": 400, "/x?limit=a": 400} {
		if rec := get(training.ListModelsOf(d),
			url,
			""); rec.Code != want {
			t.Fatalf("%s: %d",
				url,
				rec.Code)
		}
	}
	rec = get(training.GetModelOf(d),
		"/x",
		"2")
	var m trainingdb.TrainedModel
	if err := json.Unmarshal(rec.Body.Bytes(), &m); err != nil || m.JobID != "j2" || m.Dataset != "mine.jsonl" {
		t.Fatalf("get: %d %s",
			rec.Code,
			rec.Body)
	}
	for id, want := range map[string]int{"99": 404, "0": 400, "x": 400} {
		if rec := get(training.GetModelOf(d),
			"/x",
			id); rec.Code != want {
			t.Fatalf("get %s: %d",
				id,
				rec.Code)
		}
	}
}

func TestInferWithAnInferenceHook(t *testing.T) { dbtest.Run(t, testInferWithAnInferenceHook) }

func testInferWithAnInferenceHook(t *testing.T,
	d *sql.DB) {
	ctx := context.Background()
	for _, m := range []trainingdb.TrainedModel{
		{
			JobID:         "j1",
			Name:          "hooked",
			ModelSize:     "4b",
			NumTrainSteps: 1,
			Path:          "trained/j1",
		},
		{
			JobID:         "j2",
			Name:          "plain",
			ModelSize:     "4b",
			NumTrainSteps: 1,
			Path:          "trained/j2",
		},
	} {
		if _, _, err := trainingdb.RecordTrainedModel(ctx,
			d,
			withUser(m)); err != nil {
			t.Fatal(err)
		}
	}
	var seen core.InferTrainedModelRequest
	hooks := []core.TrainedModelInferenceHook{{
		Name:        "ext",
		Model:       "hooked",
		Description: "d",
		Infer: func(_ context.Context,
			req core.InferTrainedModelRequest) (core.InferTrainedModelResult, error) {
			seen = req
			if req.Prompt == "fail" {
				return core.InferTrainedModelResult{}, errors.New("upstream down")
			}
			return core.InferTrainedModelResult{
				Response:     "from hook",
				InputTokens:  5,
				OutputTokens: 2,
			}, nil
		},
	}}
	sc := &fakeMLSidecar{
		inferResp: ml_sidecar.InferResponse{
			Response: "from ML sidecar",
		},
	}
	post := func(sc core.Inferer,
		modelID,
		body string) *httptest.ResponseRecorder {
		rec := httptest.NewRecorder()
		req := userReq("POST",
			"/x",
			strings.NewReader(body))
		req.SetPathValue("id", modelID)
		training.InferOf(d, core.NewInferRouter(sc, hooks))(rec, req)
		return rec
	}
	var out struct {
		Response string `json:"response"`
		Hook     string `json:"hook"`
		InTok    int    `json:"input_tokens"`
	}

	// the hooked model runs on the hook, without an ML sidecar too
	for _, s := range []core.Inferer{sc, nil} {
		rec := post(s,
			"1",
			`{"prompt": "hi", "max_tokens": 9, "temperature": 0.5}`)
		if err := json.Unmarshal(rec.Body.Bytes(), &out); err != nil || rec.Code != 200 || out.Response != "from hook" || out.Hook != "ext" || out.InTok != 5 {
			t.Fatalf("hooked: %d %s",
				rec.Code,
				rec.Body)
		}
	}
	if seen.Model.Name != "hooked" || seen.Prompt != "hi" || seen.MaxTokens != 9 || seen.Temperature == nil || *seen.Temperature != 0.5 {
		t.Fatalf("hook request: %+v", seen)
	}
	if len(sc.infers) != 0 {
		t.Fatalf("the ML sidecar was called: %+v", sc.infers)
	}
	// a model without a hook still runs on the ML sidecar
	rec := post(sc,
		"2",
		`{"prompt": "hi"}`)
	if err := json.Unmarshal(rec.Body.Bytes(), &out); err != nil || rec.Code != 200 || out.Response != "from ML sidecar" || out.Hook != "" || len(sc.infers) != 1 {
		t.Fatalf("plain: %d %s",
			rec.Code,
			rec.Body)
	}
	if rec := post(nil,
		"2",
		`{"prompt": "hi"}`); rec.Code != http.StatusServiceUnavailable {
		t.Fatalf("plain without ML sidecar: %d", rec.Code)
	}
	// a failing hook answers 502 with its message, and the request is stored as failed
	if rec := post(sc,
		"1",
		`{"prompt": "fail"}`); rec.Code != http.StatusBadGateway || !strings.Contains(rec.Body.String(), "upstream down") {
		t.Fatalf("failing hook: %d %s",
			rec.Code,
			rec.Body)
	}
	list, err := trainingdb.ListTrainedModelInferences(ctx,
		d,
		1,
		0)
	if err != nil || len(list) != 3 || list[0].Status != trainingdb.TrainedModelInferenceFailed || !strings.Contains(list[0].Error, "upstream down") || list[2].Response != "from hook" {
		t.Fatalf("stored: %+v %v",
			list,
			err)
	}

	rec = httptest.NewRecorder()
	training.ListInferenceHooksOf(hooks)(rec, userReq("GET",
		"/x",
		nil))
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), `"model":"hooked"`) || !strings.Contains(rec.Body.String(), `"name":"ext"`) {
		t.Fatalf("list hooks: %d %s",
			rec.Code,
			rec.Body)
	}
}

func TestInferWithATrainedModel(t *testing.T) { dbtest.Run(t, testInferWithATrainedModel) }

func testInferWithATrainedModel(t *testing.T,
	d *sql.DB) {
	ctx := context.Background()
	id, _, err := trainingdb.RecordTrainedModel(ctx,
		d,
		trainingdb.TrainedModel{
			UserID:        testUser,
			JobID:         "j2",
			ModelSize:     "12b",
			NumTrainSteps: 20,
			Path:          "trained/j2",
		})
	if err != nil {
		t.Fatal(err)
	}
	sc := &fakeMLSidecar{
		inferResp: ml_sidecar.InferResponse{
			Response:     "hello",
			InputTokens:  7,
			OutputTokens: 3,
		},
	}
	post := func(sc core.Inferer,
		modelID,
		body string) *httptest.ResponseRecorder {
		rec := httptest.NewRecorder()
		req := userReq("POST",
			"/x",
			strings.NewReader(body))
		req.SetPathValue("id", modelID)
		training.InferOf(d, core.NewInferRouter(sc, nil))(rec, req)
		return rec
	}

	rec := post(sc,
		"1",
		`{"prompt": "hi", "max_tokens": 50, "temperature": 0.2}`)
	if rec.Code != 200 || id != 1 {
		t.Fatalf("infer: %d %s",
			rec.Code,
			rec.Body)
	}
	var out struct {
		ID       int    `json:"id"`
		ModelID  int64  `json:"model_id"`
		Response string `json:"response"`
		InTok    int    `json:"input_tokens"`
		OutTok   int    `json:"output_tokens"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &out); err != nil || out.ModelID != 1 || out.Response != "hello" || out.InTok != 7 || out.OutTok != 3 {
		t.Fatalf("response: %s", rec.Body)
	}
	// The weights and size to load come from the model's record, not from the client.
	if len(sc.infers) != 1 || sc.infers[0].ModelPath != "trained/j2" || sc.infers[0].ModelSize != "12b" || sc.infers[0].Prompt != "hi" ||
		sc.infers[0].MaxTokens != 50 || sc.infers[0].Temperature == nil || *sc.infers[0].Temperature != 0.2 {
		t.Fatalf("ml_sidecar request: %+v", sc.infers)
	}

	for name, c := range map[string]struct {
		id, body string
		want     int
	}{
		"unknown model": {"9", `{"prompt":"hi"}`, 404},
		"bad id":        {"x", `{"prompt":"hi"}`, 400},
		"no prompt":     {"1", `{}`, 400},
		"bad json":      {"1", `{`, 400},
		"max tokens":    {"1", `{"prompt":"hi","max_tokens":999999}`, 400},
		"temperature":   {"1", `{"prompt":"hi","temperature":0}`, 400},
	} {
		if rec := post(sc,
			c.id,
			c.body); rec.Code != c.want {
			t.Fatalf("%s: %d %s",
				name,
				rec.Code,
				rec.Body)
		}
	}
	if rec := post(nil,
		"1",
		`{"prompt":"hi"}`); rec.Code != http.StatusServiceUnavailable {
		t.Fatalf("no ML sidecar: %d", rec.Code)
	}
	sc.inferErr = &ml_sidecar.InferError{
		Message: "No trained model at 'trained/j2'",
	}
	if rec := post(sc,
		"1",
		`{"prompt":"hi"}`); rec.Code != http.StatusBadGateway || !strings.Contains(rec.Body.String(), "No trained model") {
		t.Fatalf("generation failed: %d %s",
			rec.Code,
			rec.Body)
	}
	sc.inferErr = errors.New("connection refused")
	if rec := post(sc,
		"1",
		`{"prompt":"hi"}`); rec.Code != http.StatusBadGateway || strings.Contains(rec.Body.String(), "refused") {
		t.Fatalf("ml_sidecar down: %d %s",
			rec.Code,
			rec.Body)
	}

	// Every request that reached the ML sidecar is stored, with its outcome.
	list, err := trainingdb.ListTrainedModelInferences(ctx,
		d,
		1,
		0)
	if err != nil || len(list) != 3 {
		t.Fatalf("stored requests: %+v %v",
			list,
			err)
	}
	if r := list[2]; r.Status != trainingdb.TrainedModelInferenceCompleted || r.Response != "hello" || r.Prompt != "hi" || r.ModelPath != "trained/j2" ||
		r.ModelSize != "12b" || r.MaxTokens != 50 || r.Temperature == nil || *r.Temperature != 0.2 || r.ID != int64(out.ID) {
		t.Fatalf("completed request: %+v", r)
	}
	if r := list[1]; r.Status != trainingdb.TrainedModelInferenceFailed || !strings.Contains(r.Error, "No trained model") || r.Response != "" {
		t.Fatalf("failed request: %+v", r)
	}
	if r := list[0]; r.Status != trainingdb.TrainedModelInferenceFailed || !strings.Contains(r.Error, "refused") {
		t.Fatalf("ml_sidecar down request: %+v", r)
	}
	rec = httptest.NewRecorder()
	req := userReq("GET",
		"/x?limit=2",
		nil)
	req.SetPathValue("id", "1")
	training.ListInferencesOf(d)(rec, req)
	var listed struct {
		Inferences []trainingdb.TrainedModelInference `json:"inferences"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &listed); err != nil || rec.Code != 200 || len(listed.Inferences) != 2 || listed.Inferences[0].ID != list[0].ID {
		t.Fatalf("list inferences: %d %s",
			rec.Code,
			rec.Body)
	}
	rec = httptest.NewRecorder()
	req = userReq("GET",
		"/x",
		nil)
	req.SetPathValue("id", "9")
	training.ListInferencesOf(d)(rec, req)
	if rec.Code != 404 {
		t.Fatalf("list inferences of unknown model: %d", rec.Code)
	}
}

type fakeFetcher struct{ files map[string]string }

func (f fakeFetcher) DownloadModelFile(ctx context.Context,
	modelPath,
	file string,
	w io.Writer) (int64, error) {
	content, ok := f.files[modelPath+"/"+file]
	if !ok {
		return 0, errors.New("no such file")
	}
	n, err := io.WriteString(w, content)
	return int64(n), err
}

func TestDeployATrainedModel(t *testing.T) { dbtest.Run(t, testDeployATrainedModel) }

func testDeployATrainedModel(t *testing.T,
	d *sql.DB) {
	ctx := context.Background()
	sum := sha256.Sum256([]byte("weights"))
	if _, _, err := trainingdb.RecordTrainedModel(ctx,
		d,
		trainingdb.TrainedModel{
			UserID:        testUser,
			JobID:         "job1",
			ModelSize:     "4b",
			NumTrainSteps: 1,
			Path:          "trained/job1",
			Files: []trainingdb.TrainedModelFile{{
				Path:      "adapter_model.safetensors",
				SizeBytes: 7,
				SHA256:    hex.EncodeToString(sum[:]),
			}},
		}); err != nil {
		t.Fatal(err)
	}
	root := t.TempDir()
	var got []core.DeployTrainedModelRequest
	var failErr error
	deployers := []core.TrainedModelDeployer{
		{
			Name: "copy",
			Deploy: func(ctx context.Context,
				req core.DeployTrainedModelRequest) (core.DeployTrainedModelResult, error) {
				got = append(got, req)
				req.Update("copying the files")
				req.Update("  ")                                           // blank: ignored
				req.Update(strings.Repeat("x", 2*core.MaxDeployUpdateLen)) // too long: cut
				if failErr != nil {
					return core.DeployTrainedModelResult{}, failErr
				}
				if _, err := os.Stat(filepath.Join(req.Dir, "adapter_model.safetensors")); err != nil {
					return core.DeployTrainedModelResult{}, err
				}
				return core.DeployTrainedModelResult{
					Ref:     "ref-" + req.Model.JobID,
					Details: map[string]any{"files": 1},
				}, nil
			},
		},
		{
			Name: "panics",
			Deploy: func(context.Context,
				core.DeployTrainedModelRequest) (core.DeployTrainedModelResult, error) {
				panic("kaboom")
			},
		},
	}
	fetcher := fakeFetcher{
		files: map[string]string{"trained/job1/adapter_model.safetensors": "weights"},
	}
	var events []string
	monitoring.SetHooks([]monitoring.Hooks{{
		SystemEvent: func(_ context.Context,
			_ *gbruntime.Runtime,
			typ string,
			_ monitoring.Event) {
			events = append(events, typ)
		},
	}})
	defer monitoring.SetHooks(nil)

	post := func(f core.ModelFileFetcher,
		modelID,
		body string) *httptest.ResponseRecorder {
		rec := httptest.NewRecorder()
		req := userReq("POST",
			"/x",
			strings.NewReader(body))
		req.SetPathValue("id", modelID)
		training.DeployOf(d,
			f,
			deployers,
			root)(rec, req)
		return rec
	}

	rec := post(fetcher,
		"1",
		`{"deployer":"copy","options":{"name":"x"}}`)
	var out trainingdb.TrainedModelDeployment
	if err := json.Unmarshal(rec.Body.Bytes(), &out); err != nil || rec.Code != 200 {
		t.Fatalf("deploy: %d %s",
			rec.Code,
			rec.Body)
	}
	wantDir := filepath.Join(root, "job1")
	if out.Status != trainingdb.TrainedModelDeploymentCompleted || out.Ref != "ref-job1" || out.Deployer != "copy" || out.TrainedModelID != 1 ||
		out.Dir != wantDir || string(out.Details) != `{"files":1}` || string(out.Options) != `{"name":"x"}` || out.CompletedAt == nil {
		t.Fatalf("deploy record: %+v", out)
	}
	if len(got) != 1 || got[0].DeployID != out.ID || got[0].Dir != wantDir || got[0].Model.JobID != "job1" || got[0].Options["name"] != "x" {
		t.Fatalf("deployer request: %+v", got)
	}
	// the progress messages: the deployer's own, between the ones of gligabao
	var msgs []string
	for _, u := range out.Updates {
		if u.Time.IsZero() {
			t.Fatalf("update without a time: %+v", out.Updates)
		}
		msgs = append(msgs, u.Message)
	}
	if len(msgs) != 5 || !strings.HasPrefix(msgs[0], "Fetching") || !strings.HasPrefix(msgs[1], "Files ready") || msgs[2] != "copying the files" ||
		len([]rune(msgs[3])) != core.MaxDeployUpdateLen || msgs[4] != "Completed" {
		t.Fatalf("updates: %q", msgs)
	}
	// the files are left in place for later
	if b, err := os.ReadFile(filepath.Join(wantDir, "adapter_model.safetensors")); err != nil || string(b) != "weights" {
		t.Fatalf("fetched file: %q %v",
			b,
			err)
	}

	for name, c := range map[string]struct {
		f        core.ModelFileFetcher
		id, body string
		want     int
	}{
		"unknown model":    {fetcher, "9", `{"deployer":"copy"}`, 404},
		"bad id":           {fetcher, "x", `{"deployer":"copy"}`, 400},
		"no deployer":      {fetcher, "1", `{}`, 400},
		"unknown deployer": {fetcher, "1", `{"deployer":"nope"}`, 400},
		"bad json":         {fetcher, "1", `{`, 400},
		"no ML sidecar":    {nil, "1", `{"deployer":"copy"}`, 503},
	} {
		if rec := post(c.f,
			c.id,
			c.body); rec.Code != c.want {
			t.Fatalf("%s: %d %s",
				name,
				rec.Code,
				rec.Body)
		}
	}
	// requests that never reached the deployer are not recorded
	if list, err := trainingdb.ListTrainedModelDeployments(ctx,
		d,
		1,
		0); err != nil || len(list) != 1 {
		t.Fatalf("stored deployments: %+v %v",
			list,
			err)
	}

	// the deployer failing, panicking, and the files not being fetchable: 502, recorded as failed
	failErr = errors.New("upload refused")
	if rec := post(fetcher,
		"1",
		`{"deployer":"copy"}`); rec.Code != http.StatusBadGateway || !strings.Contains(rec.Body.String(), "upload refused") {
		t.Fatalf("deployer error: %d %s",
			rec.Code,
			rec.Body)
	}
	if rec := post(fetcher,
		"1",
		`{"deployer":"panics"}`); rec.Code != http.StatusBadGateway || !strings.Contains(rec.Body.String(), "kaboom") {
		t.Fatalf("deployer panic: %d %s",
			rec.Code,
			rec.Body)
	}
	os.RemoveAll(wantDir) // so the files have to be fetched again, which the fetcher cannot do
	if rec := post(fakeFetcher{},
		"1",
		`{"deployer":"copy"}`); rec.Code != http.StatusBadGateway || !strings.Contains(rec.Body.String(), "fetching") {
		t.Fatalf("fetch error: %d %s",
			rec.Code,
			rec.Body)
	}

	list, err := trainingdb.ListTrainedModelDeployments(ctx,
		d,
		1,
		0)
	if err != nil || len(list) != 4 {
		t.Fatalf("stored deployments: %+v %v",
			list,
			err)
	}
	if e := list[0]; e.Status != trainingdb.TrainedModelDeploymentFailed || !strings.Contains(e.Error, "fetching") || e.Dir != "" {
		t.Fatalf("fetch failure record: %+v", e)
	}
	if e := list[1]; e.Status != trainingdb.TrainedModelDeploymentFailed || !strings.Contains(e.Error, "kaboom") || e.Dir == "" {
		t.Fatalf("panic record: %+v", e)
	}
	if e := list[2]; e.Status != trainingdb.TrainedModelDeploymentFailed || !strings.Contains(e.Error, "upload refused") {
		t.Fatalf("failure record: %+v", e)
	}
	wantEvents := []string{"training.model_deploy.completed", "training.model_deploy.failed", "training.model_deploy.failed", "training.model_deploy.failed"}
	if strings.Join(events, ",") != strings.Join(wantEvents, ",") {
		t.Fatalf("system events: %v", events)
	}

	rec = httptest.NewRecorder()
	req := userReq("GET",
		"/x?limit=2",
		nil)
	req.SetPathValue("id", "1")
	training.ListDeploymentsOf(d)(rec, req)
	var listed struct {
		Deployments []trainingdb.TrainedModelDeployment `json:"deployments"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &listed); err != nil || rec.Code != 200 || len(listed.Deployments) != 2 || listed.Deployments[0].ID != list[0].ID {
		t.Fatalf("list deployments: %d %s",
			rec.Code,
			rec.Body)
	}
	rec = httptest.NewRecorder()
	req = userReq("GET",
		"/x",
		nil)
	req.SetPathValue("id", "9")
	training.ListDeploymentsOf(d)(rec, req)
	if rec.Code != 404 {
		t.Fatalf("list deployments of unknown model: %d", rec.Code)
	}
}

func TestListDeployers(t *testing.T) {
	list := func(deployers []core.TrainedModelDeployer) string {
		rec := httptest.NewRecorder()
		training.ListDeployersOf(deployers)(rec, userReq("GET",
			"/x",
			nil))
		if rec.Code != 200 {
			t.Fatalf("status %d", rec.Code)
		}
		return strings.TrimSpace(rec.Body.String())
	}
	if got := list(nil); got != `{"deployers":[]}` {
		t.Fatalf("none: %s", got)
	}
	if got := list([]core.TrainedModelDeployer{{
		Name:        "a",
		Description: "does a",
	}, {
		Name: "b",
	}}); got != `{"deployers":[{"name":"a","description":"does a"},{"name":"b","description":""}]}` {
		t.Fatalf("two: %s", got)
	}
}

// While a deployment runs, the progress messages of its deployer are listed with it; once it ends they are only in the answer
// of the request that ran it (they are not stored).
func TestDeployProgressIsLive(t *testing.T) { dbtest.Run(t, testDeployProgressIsLive) }

func testDeployProgressIsLive(t *testing.T,
	d *sql.DB) {
	ctx := context.Background()
	if _, _, err := trainingdb.RecordTrainedModel(ctx,
		d,
		trainingdb.TrainedModel{
			UserID:        testUser,
			JobID:         "job1",
			ModelSize:     "4b",
			NumTrainSteps: 1,
			Path:          "trained/job1",
			Files: []trainingdb.TrainedModelFile{{
				Path:      "f",
				SizeBytes: 1,
			}},
		}); err != nil {
		t.Fatal(err)
	}
	reported, release := make(chan struct{}), make(chan struct{})
	deployers := []core.TrainedModelDeployer{{
		Name: "slow",
		Deploy: func(ctx context.Context,
			req core.DeployTrainedModelRequest) (core.DeployTrainedModelResult, error) {
			req.Update("halfway")
			close(reported)
			<-release
			return core.DeployTrainedModelResult{
				Ref: "r",
			}, nil
		},
	}}
	fetcher := fakeFetcher{
		files: map[string]string{"trained/job1/f": "x"},
	}
	m, err := trainingdb.GetTrainedModel(ctx,
		d,
		1)
	if err != nil {
		t.Fatal(err)
	}
	done := make(chan *trainingdb.TrainedModelDeployment, 1)
	go func() {
		out, err := core.DeployModel(ctx,
			d,
			fetcher,
			deployers,
			t.TempDir(),
			m,
			core.DeployRequest{
				Deployer: "slow",
			})
		if err != nil {
			t.Error(err)
		}
		done <- out
	}()
	<-reported
	list, err := core.ListDeployments(ctx,
		d,
		1,
		0)
	if err != nil || len(list) != 1 || list[0].Status != trainingdb.TrainedModelDeploymentRunning {
		t.Fatalf("running deployment: %+v %v",
			list,
			err)
	}
	var msgs []string
	for _, u := range list[0].Updates {
		msgs = append(msgs, u.Message)
	}
	if len(msgs) != 3 || msgs[2] != "halfway" {
		t.Fatalf("live updates: %q", msgs)
	}
	close(release)
	if out := <-done; out == nil || len(out.Updates) != 4 {
		t.Fatalf("answer of the request: %+v", out)
	}
	list, _ = core.ListDeployments(ctx,
		d,
		1,
		0)
	if len(list) != 1 || list[0].Status != trainingdb.TrainedModelDeploymentCompleted || list[0].Updates == nil || len(list[0].Updates) != 0 {
		t.Fatalf("finished deploy: %+v", list)
	}
}

// testUser is the user the tests act as: the owner of the jobs and models they record.
const testUser = "u1"

// userReq is httptest.NewRequest for a request of testUser.
func userReq(method,
	target string,
	body io.Reader) *http.Request {
	req := httptest.NewRequest(method, target, body)
	req.Header.Set(httputil.UserIDHeader, testUser)
	return req
}

// withUser is m owned by testUser.
func withUser(m trainingdb.TrainedModel) trainingdb.TrainedModel {
	m.UserID = testUser
	return m
}
