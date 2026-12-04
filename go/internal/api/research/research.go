// Package research contains the HTTP handlers of the research agents (package agent_research): start a deep-research agent on a topic,
// list the agents (the active ones only, if asked) and read one with the states it went through (see docs/agents/research.md).
package research

import (
	"encoding/json"
	"errors"
	"net/http"
	"strconv"

	"github.com/deepblue-phoenix/gligabao/go/internal/agent_research"
	"github.com/deepblue-phoenix/gligabao/go/internal/memory/memory_core"
	"github.com/deepblue-phoenix/gligabao/go/internal/sys/httputil"
)

const maxBodyBytes = 64 << 10 // 64 KiB

type startRequest struct {
	agent_research.Options
}

// writeErr answers with the status of the Kind of err (500 for any other error).
func writeErr(w http.ResponseWriter,
	err error) {
	var e *agent_research.Error
	if !errors.As(err, &e) {
		httputil.Error(w,
			http.StatusInternalServerError,
			"internal error")
		return
	}
	status := http.StatusInternalServerError
	switch e.Kind {
	case agent_research.KindInvalid:
		status = http.StatusBadRequest
	case agent_research.KindNotFound:
		status = http.StatusNotFound
	case agent_research.KindConflict:
		status = http.StatusConflict
	case agent_research.KindUnavailable:
		status = http.StatusServiceUnavailable
	}
	httputil.Error(w,
		status,
		e.Msg)
}

// user validates the user of a request (see httputil.UserID), answering 400 itself if it is not valid.
func user(w http.ResponseWriter,
	userID string) (string, bool) {
	userID, err := memory_core.ResolveUserID(userID)
	if err != nil {
		httputil.Error(w,
			http.StatusBadRequest,
			err.Error())
		return "", false
	}
	return userID, true
}

// Start serves POST /v1/gb/research with the JSON body {"topic": "", "max_steps": 20, "model": ""}
// (agent_research.Options; the user is the gb-user-id header): it starts a deep-research agent on the topic and answers 202 with the run
// (core.Run, status "running", state "starting"); the agent works in the background (see Get and List), searching the web and
// reading pages, and ends with a report.
//   - topic: what to research (required, at most 2000 characters)
//   - max_steps: the most model calls the agent makes, the last of which writes the report (default: the agent's, 20 for the default one; at most 40)
//   - model: the model it runs on, one that supports Anthropic's web search tool (default: the model of the agent, else the server's default)
//   - agent, agent_version: the agent definition to run (see Agents; default "default"), and a constraint on its version
//   - search_provider, fetch_provider: the service that runs the web_search tool ("anthropic") and the fetch_url tool ("local") of the agents; empty is the
//     server's default (research_search_provider, research_fetch_provider of the config), else those; a provider that is not available is a 400
//   - max_cost_usd: a cap on what the whole research may spend, sub-agents included (it lowers the caps of the agent and the server)
//
// 400 for a bad body, 409 when the user has 3 agents working already, 503 without an Anthropic API key.
func Start(m *agent_research.Manager) http.HandlerFunc {
	return func(w http.ResponseWriter,
		r *http.Request) {
		var req startRequest
		if err := json.NewDecoder(http.MaxBytesReader(w,
			r.Body,
			maxBodyBytes)).Decode(&req); err != nil {
			httputil.Error(w,
				http.StatusBadRequest,
				"invalid JSON body: "+err.Error())
			return
		}
		userID, ok := user(w, httputil.UserID(r))
		if !ok {
			return
		}
		run, err := m.Start(r.Context(),
			userID,
			req.Options)
		if err != nil {
			writeErr(w, err)
			return
		}
		httputil.WriteJSON(w,
			http.StatusAccepted,
			run)
	}
}

// Agents serves GET /v1/gb/research/agents: {"agents": [...]}, the agent definitions a research can run (the "agent" of the start
// request): name, version, description, the hash of the content, the file it came from, and its main settings (see agent_research.AgentInfo).
func Agents(m *agent_research.Manager) http.HandlerFunc {
	return func(w http.ResponseWriter,
		r *http.Request) {
		httputil.WriteJSON(w,
			http.StatusOK,
			map[string]any{"agents": m.Agents()})
	}
}

// List serves GET /v1/gb/research[?active=true][&status=running|completed|failed][&parent_id=<run id>][&limit=<n>]: {"runs": [...]}, the
// agents of the user (core.Run, without their states), newest first, at most limit (default 50, at most 500). With active=true only
// the agents that are working now; with status those with that status (not together with active); with parent_id only the
// sub-agents (workers of the investigative loop) that the run with that id started. Sub-agents are agents like any other and are in the list (with parent_id and name set).
func List(m *agent_research.Manager) http.HandlerFunc {
	return func(w http.ResponseWriter,
		r *http.Request) {
		q := r.URL.Query()
		userID, ok := user(w, httputil.UserID(r))
		if !ok {
			return
		}
		opts := agent_research.ListOptions{
			Status: q.Get("status"),
		}
		if s := q.Get("active"); s != "" {
			active, err := strconv.ParseBool(s)
			if err != nil {
				httputil.Error(w,
					http.StatusBadRequest,
					"active must be true or false")
				return
			}
			opts.Active = active
		}
		if s := q.Get("parent_id"); s != "" {
			n, err := strconv.ParseInt(s,
				10,
				64)
			if err != nil || n < 1 {
				httputil.Error(w,
					http.StatusBadRequest,
					"parent_id must be a positive integer")
				return
			}
			opts.ParentID = n
		}
		if s := q.Get("limit"); s != "" {
			n, err := strconv.Atoi(s)
			if err != nil || n < 1 {
				httputil.Error(w,
					http.StatusBadRequest,
					"limit must be a positive integer")
				return
			}
			opts.Limit = n
		}
		runs, err := m.List(r.Context(),
			userID,
			opts)
		if err != nil {
			writeErr(w, err)
			return
		}
		httputil.WriteJSON(w,
			http.StatusOK,
			map[string]any{"runs": runs})
	}
}

// Get serves GET /v1/gb/research/{id}: the agent (core.Run) with its states, in the order it entered them, to follow what
// it does. The report is in it once the status is "completed". 404 for an unknown id, or the one of another user's agent.
func Get(m *agent_research.Manager) http.HandlerFunc {
	return func(w http.ResponseWriter,
		r *http.Request) {
		userID, ok := user(w, httputil.UserID(r))
		if !ok {
			return
		}
		id, err := strconv.ParseInt(r.PathValue("id"),
			10,
			64)
		if err != nil || id < 1 {
			httputil.Error(w,
				http.StatusBadRequest,
				"id must be a positive integer")
			return
		}
		run, err := m.Get(r.Context(),
			userID,
			id)
		if err != nil {
			writeErr(w, err)
			return
		}
		httputil.WriteJSON(w,
			http.StatusOK,
			run)
	}
}

// researchStoppedBy is what the runs stopped by their owner through the API say.
const researchStoppedBy = "the user"

// Stop serves POST /v1/gb/research/{id}/stop: stops the agent of the user that is working (its sub-agents too), see
// agent_research.Manager.Stop, and answers with the agent (core.Run) as it is then (status "stopped"). 404 for an unknown id, or the one
// of another user's agent (only the admin route stops those), 409 if the agent has ended already.
func Stop(m *agent_research.Manager) http.HandlerFunc {
	return func(w http.ResponseWriter,
		r *http.Request) {
		userID, ok := user(w, httputil.UserID(r))
		if !ok {
			return
		}
		id, err := strconv.ParseInt(r.PathValue("id"),
			10,
			64)
		if err != nil || id < 1 {
			httputil.Error(w,
				http.StatusBadRequest,
				"id must be a positive integer")
			return
		}
		run, err := m.Stop(r.Context(),
			userID,
			id,
			researchStoppedBy)
		if err != nil {
			writeErr(w, err)
			return
		}
		httputil.WriteJSON(w,
			http.StatusOK,
			run)
	}
}
