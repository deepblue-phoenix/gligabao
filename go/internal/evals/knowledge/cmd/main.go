// Command knowledge runs the knowledge evals end to end against the real LLM.
//
// Each eval in the *.json files of the eval directories (evals_knowledge_dirs of the config file -config, build/gligabao.toml by default; or
// -evals, repeatable, which wins; build/evals_knowledge if neither is set; an eval of an earlier directory hides one of the same name in a
// later one) is a JSON object with a "name" and a list of "cases". The evals are put in the
// eval database (-db) as eval defs, with a case def for each case (rewritten if the file changed), and run from there. The database is
// never reset: every run of a case has a dataset of its own, named after the case and the eval run (see knowledge.DatasetName), so
// runs do not interfere with each other and the graphs of all runs are kept. The defs, the runs and the datasets belong to the user
// of -user. The cases are run in process, with the functions the remember and query handlers call (remember.Remember, query.Run), with
// no HTTP in between: remember (once per text, in order), then query. These return the ATIF trajectory of every call along with its result.
//
// Usage: go run ./internal/evals/knowledge/cmd -user name [-v] [-config file] [-evals dir ...] [-eval name] [case-name ...]   (requires ANTHROPIC_API_KEY)
// With -eval, only the cases of that eval run; -list-evals prints the available evals and exits.
// With -v, every LLM call's input and output is printed.
// With -atif dir, the trajectories are stored there as JSON (default: an "atif" directory next to the -db file, since the case runs
// reference them).
//
// With -commentary (for a person at a terminal; off by default, so automated runs never wait for input), a case that fails prompts
// "Run commentary on this failure? [y/N]"; on y the failure and the case's ATIF trajectories are sent to an LLM (-commentary-model,
// default claude-sonnet-5-5), whose diagnosis is printed under the failure log, and the run waits for Enter before going on.
//
// Every eval is an eval run, and every invocation is a run of an experiment (-experiment; -experiment "" runs the evals on their own,
// without one), all stored in the eval database. Without -experiment the experiment is named after the eval when -eval picks one
// (a targeted run), else with the timestamp of the start (so it is unique); see runner.ExperimentName. The exit status is 1 if any case did not pass.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"time"

	"github.com/deepblue-phoenix/gligabao/go/internal/db"
	"github.com/deepblue-phoenix/gligabao/go/internal/db/dbfull"
	"github.com/deepblue-phoenix/gligabao/go/internal/evals"
	"github.com/deepblue-phoenix/gligabao/go/internal/evals/ansi"
	"github.com/deepblue-phoenix/gligabao/go/internal/evals/core"
	"github.com/deepblue-phoenix/gligabao/go/internal/evals/evalfile"
	"github.com/deepblue-phoenix/gligabao/go/internal/evals/knowledge"
	"github.com/deepblue-phoenix/gligabao/go/internal/evals/runner"
	"github.com/deepblue-phoenix/gligabao/go/internal/llm"
	"github.com/deepblue-phoenix/gligabao/go/internal/memory/memory_core"
	"github.com/deepblue-phoenix/gligabao/go/internal/memory/memory_geo"
	"github.com/deepblue-phoenix/gligabao/go/internal/sys/config"
)

func main() {
	if err := mainErr(); err != nil {
		fmt.Fprintln(os.Stderr,
			"error:",
			err)
		os.Exit(2)
	}
}

func mainErr() error {
	verbose := flag.Bool("v",
		false,
		"print the input and output of every LLM call")
	var evalsFlag evalfile.DirsFlag
	flag.Var(&evalsFlag,
		"evals",
		"directory the evals (*.json) and their corpus files are read from; repeatable, searched in order (default: evals_knowledge_dirs of the config, else "+knowledge.DefaultEvalDir+")")
	configPath := flag.String("config",
		evalfile.DefaultConfigPath,
		"config file whose evals_knowledge_dirs lists the eval directories (relative paths in it are relative to the file)")
	eval := flag.String("eval",
		"",
		"run only the cases of this eval (its name as set in the JSON file; see -list-evals)")
	listEvals := flag.Bool("list-evals",
		false,
		"print the available evals and their cases, then exit")
	atifDir := flag.String("atif",
		"",
		`store every ATIF trajectory as JSON in this directory (default: "atif" next to the -db file)`)
	experiment := flag.String("experiment",
		"",
		`name of the experiment this run belongs to (created if new); "" runs the evals on their own; if not given: the name of the eval when -eval picks one, else the start time`)
	experimentDesc := flag.String("experiment-desc",
		"",
		"description of the experiment, used when it is created")
	evalDBPath := flag.String("db",
		"build/gligabao-eval.db",
		"SQLite file of the eval database: the datasets of the cases, the evals and their runs (never reset; the server does not read it: its evals are in its own database)")
	modelsFlag := flag.String("models",
		"",
		`LLM model per stage, e.g. "extract_graph=claude-sonnet-4-5,query=claude-haiku-5-5" (stages: `+strings.Join(knowledge.ModelStages(), ", ")+`; query is the call that answers the question, and detect_geo applies to remember and query); a stage left out uses the default model; a case's "models" win`)
	reasoningFlag := flag.String("reasoning",
		"",
		`reasoning level per stage, e.g. "extract_graph=low,query=medium" (stages: `+strings.Join(knowledge.ReasoningStages(), ", ")+`; levels: `+strings.Join(llm.ReasoningLevels, ", ")+`); a stage left out uses the server default (none); a case's "reasoning" wins`)
	geoFlag := flag.Bool("geo",
		true,
		"turn geo on in the eval server: remember stores the coordinates of the places it finds, looked up in Nominatim (OpenStreetMap; needs internet, costs one more LLM call per text) and query finds the places of the question; -geo=false turns it off")
	commentary := flag.Bool("commentary",
		false,
		"eval commentary, for interactive runs: when a case fails, ask whether to have an LLM diagnose it from the failure and the ATIF trajectories, print the diagnosis under the failure log and wait for Enter (needs a terminal on stdin)")
	commentaryModel := flag.String("commentary-model",
		knowledge.DefaultCommentaryModel,
		"the model that writes the commentary (-commentary)")
	user := flag.String("user",
		"",
		"the user the evals, their runs and their datasets belong to (required; not \"system\", which is the owner of the training evals)")
	flag.Parse()
	if *user == "" || *user == core.SystemUser {
		return fmt.Errorf("-user is required and must not be %q", core.SystemUser)
	}

	configSet := false
	flag.Visit(func(f *flag.Flag) { configSet = configSet || f.Name == "config" })
	evalsDirs, err := evalfile.ResolveDirs(evalsFlag,
		*configPath,
		configSet,
		func(c *config.Config) []string { return c.EvalsKnowledgeDirs },
		knowledge.DefaultEvalDir)
	if err != nil {
		return err
	}
	loaded, err := knowledge.LoadEvals(evalsDirs...)
	if err != nil {
		return err
	}
	if *listEvals {
		printEvals(os.Stdout, loaded)
		return nil
	}
	selected, err := knowledge.SelectEvals(loaded,
		*eval,
		flag.Args())
	if err != nil {
		return err
	}
	models, err := knowledge.ParseModels(*modelsFlag)
	if err != nil {
		return fmt.Errorf("-models: %w", err)
	}
	reasoning, err := knowledge.ParseReasoning(*reasoningFlag)
	if err != nil {
		return fmt.Errorf("-reasoning: %w", err)
	}
	if *evalDBPath == "" {
		return errors.New("-db must not be empty")
	}
	if *atifDir == "" {
		// The case runs reference the trajectories by ID, so keep their files next to the eval database.
		*atifDir = filepath.Join(filepath.Dir(*evalDBPath), "atif")
	}
	memory_core.TrajectoryDir = *atifDir

	if *commentary {
		if st, err := os.Stdin.Stat(); err != nil || st.Mode()&os.ModeCharDevice == 0 {
			return errors.New("-commentary asks questions and needs a terminal on stdin; do not use it in automated runs")
		}
	}

	key := os.Getenv("ANTHROPIC_API_KEY")
	if key == "" {
		return fmt.Errorf("ANTHROPIC_API_KEY must be set to run evals")
	}
	lm, err := llm.New(key)
	if err != nil {
		return err
	}
	// remember embeds what it stores into the eval database's vector store (see docs/vectors.md) and query embeds the question
	// to search it: the embedder is required.
	emb, err := llm.NewEmbedder(os.Getenv(config.EnvOpenAIKey), llm.WithEmbedDimensions(config.DefaultEmbeddingDimensions))
	if err != nil {
		return fmt.Errorf("OPENAI_API_KEY must be set to run evals: %w", err)
	}

	database, err := dbfull.Open(db.Config{
		SQLitePath: *evalDBPath,
		Geo:        *geoFlag,
	})
	if err != nil {
		return err
	}
	defer database.Close()
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()

	store, err := evals.StoreFor(database.Backend)
	if err != nil {
		return err
	}
	r := runner.New(database.Relational, store)

	// The evals as defs in the database.
	var defs []*core.EvalDef
	var defIDs []core.EvalDefID
	for _, e := range selected {
		def, err := r.UpsertEvalDef(ctx,
			*user,
			knowledge.Spec(e))
		if err != nil {
			return err
		}
		defs, defIDs = append(defs, def), append(defIDs, def.ID)
	}

	params := core.Params{"evals_dirs": evalsDirs, "eval": *eval, "cases": flag.Args(), "atif_dir": *atifDir}
	if len(models) > 0 {
		params["models"] = models
	}
	if len(reasoning) > 0 {
		params["reasoning"] = reasoning
	}
	params["geo"] = *geoFlag
	experimentSet := false
	flag.Visit(func(f *flag.Flag) { experimentSet = experimentSet || f.Name == "experiment" })
	*experiment = runner.ExperimentName(experimentSet,
		*experiment,
		*eval,
		time.Now())
	var xr *runner.ExperimentRecorder
	var xdef *core.ExperimentDef
	if *experiment != "" {
		if xdef, err = r.EnsureExperiment(ctx,
			*user,
			*experiment,
			*experimentDesc,
			defIDs); err != nil {
			return err
		}
		if xr, err = r.StartExperimentRun(ctx,
			xdef,
			params); err != nil {
			return fmt.Errorf("start experiment: %w", err)
		}
	}

	var geoResolver memory_geo.Resolver
	if *geoFlag {
		geoResolver = memory_geo.Default()
	}
	colors := ansi.New(os.Stdout)
	x := &knowledge.Executor{
		Owner:         *user,
		DB:            database,
		LLM:           lm,
		Embedder:      emb,
		WebSearch:     lm,
		Geo:           geoResolver,
		EvalsDirs:     evalsDirs,
		Models:        models,
		Reasoning:     reasoning,
		TrajectoryDir: *atifDir,
		Verbose:       *verbose,
		Out:           os.Stdout,
		Colors:        colors,
	}
	if *commentary {
		x.Commentary = &knowledge.Commentary{
			LLM:   lm,
			Model: *commentaryModel,
			In:    os.Stdin,
		}
	}
	var counts core.Counts
	var runErr error
	for _, def := range defs {
		opts := runner.EvalOptions{
			Params: params,
			Meta:   &core.KnowledgeEvalRunMeta{},
		}
		if xr != nil {
			opts.ExperimentRunID = &xr.Run().ID
		}
		fmt.Printf("--- eval %s (%d cases)\n",
			colors.Yellow(def.Name),
			len(def.Cases))
		run, err := r.RunEval(ctx,
			def,
			x,
			opts)
		if run != nil {
			counts.Passed += run.Counts.Passed
			counts.Failed += run.Counts.Failed
			counts.Errored += run.Counts.Errored
			counts.Cancelled += run.Counts.Cancelled
			counts.Pending += run.Counts.Pending
			counts.Total += run.Counts.Total
			if xr != nil {
				if addErr := xr.Add(context.WithoutCancel(ctx), run); addErr != nil {
					fmt.Fprintf(os.Stderr,
						"warning: record eval %s in experiment %q: %v\n",
						def.Name,
						*experiment,
						addErr)
				}
			}
		}
		if err != nil {
			runErr = err
			break
		}
	}

	failed := counts.Failed + counts.Errored + counts.Cancelled + counts.Pending
	fmt.Printf("---\n%s, %s\n",
		colors.Green(fmt.Sprintf("passed: %d", counts.Passed)),
		colors.Verdict(failed == 0, fmt.Sprintf("failed: %d", failed)))
	if x.Commentary != nil {
		if n, usd := x.Commentary.Total(); n > 0 {
			fmt.Printf("commentary: %d, cost $%.6f (not included in the run's cost)\n",
				n,
				usd)
		}
	}
	if xr != nil {
		if err := xr.Finish(ctx, runErr); err != nil {
			fmt.Fprintf(os.Stderr,
				"warning: %v\n",
				err)
		} else {
			run := xr.Run()
			fmt.Printf("experiment %q run %d: %s, cost $%.6f\n",
				xdef.Name,
				run.ID,
				run.Status,
				run.CostUSD)
		}
	}
	if runErr != nil {
		return runErr
	}
	if failed > 0 {
		os.Exit(1)
	}
	return nil
}

// printEvals prints the evals with their cases, as a table.
func printEvals(w *os.File,
	evals []knowledge.Eval) {
	colors := ansi.New(w)
	width := 0
	for _, e := range evals {
		width = max(width, len(e.Name))
	}
	for _, e := range evals {
		var names []string
		for _, c := range e.Cases {
			names = append(names, c.Name)
		}
		noun := "cases"
		if len(names) == 1 {
			noun = "case "
		}
		fmt.Fprintf(w,
			"  %s  %s  %s\n",
			colors.Yellow(fmt.Sprintf("%-*s",
				width,
				e.Name)),
			colors.Dim(fmt.Sprintf("%2d %s",
				len(names),
				noun)),
			strings.Join(names, ", "))
	}
}
