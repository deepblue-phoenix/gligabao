package memory_remember

import (
	"context"

	"github.com/deepblue-phoenix/gligabao/go/internal/db/relational"
	"github.com/deepblue-phoenix/gligabao/go/internal/llm"
	"github.com/deepblue-phoenix/gligabao/go/internal/memory/memory_chunk"
	"github.com/deepblue-phoenix/gligabao/go/internal/memory/memory_core"
	"github.com/deepblue-phoenix/gligabao/go/internal/sys/jev"

	log "github.com/sirupsen/logrus"
)

// StageClassifyComplexity is the name of the step in the trajectory (and the log) of the Jev classification of the
// incoming text. Unlike the LLM stages of memory_core.Stages it takes no model: it always runs on Jev.
const StageClassifyComplexity = "classify_complexity"

// classifyComplexity is the classify_complexity stage of Remember, the first: Jev, the system 1 model, judges whether the text is simple, medium
// or complex in the number of entities it will yield, a prediction of the compute the later stages will need per entity
// and edge. For now the result is only logged (and recorded in the trajectory, with the latency of the call).
//
// It runs only if Jev is configured (memory_core.WithJev). It is advisory: a failure is logged, recorded in the trajectory and
// returned for the run log, and never fails Remember.
func (j *job) classifyComplexity(ctx context.Context) error {
	text := j.text
	tokens := memory_chunk.EstimateTokens(text)
	args := map[string]any{"text_chars": len(text), "text_tokens": tokens}
	fields := log.Fields{"stage": StageClassifyComplexity, "user_id": j.userID, "dataset": j.dataset, "text_chars": len(text), "text_tokens": tokens}

	cl, call, err := j.co.Jev.Classify(ctx, text)
	fields["latency_ms"] = call.Latency.Milliseconds()
	// The call is an inference whether or not it worked out; a failed one has no usage and no model reported.
	run := relational.Inference{
		Type:      CallRemember,
		Stage:     StageClassifyComplexity,
		Provider:  jev.Provider,
		Reasoning: llm.ReasoningNone,
	}
	if err == nil {
		run.Model, run.InputTokens, run.OutputTokens = cl.Model, cl.InputTokens, cl.OutputTokens
	}
	if _, recordErr := memory_core.RecordRun(context.WithoutCancel(ctx),
		j.d,
		run); recordErr != nil {
		log.WithError(recordErr).WithFields(fields).Error("record jev inference")
	}
	if err != nil {
		log.WithError(err).WithFields(fields).Warn("jev: classify complexity failed")
		j.tr.TimedTool("Jev (system 1) was asked to classify the text as simple, medium or complex in the number of entities it will yield; the call failed.",
			StageClassifyComplexity,
			args,
			map[string]any{"error": err.Error()},
			memory_core.ToolTiming{
				Provider: jev.Provider,
				Started:  call.Started,
				Latency:  call.Latency,
			})
		return err
	}
	fields["complexity"], fields["confidence"], fields["truncated"], fields["model"] = cl.Complexity, cl.Confidence, cl.Truncated, cl.Model
	log.WithFields(fields).Info("jev: remember text complexity")
	classified := map[string]any{"complexity": cl.Complexity, "confidence": cl.Confidence, "probabilities": cl.Probabilities, "truncated": cl.Truncated}
	j.run.Output(StageClassifyComplexity,
		"classify_complexity",
		"",
		map[string]any{"model": cl.Model, "result": classified,
			"text_chars": len(text), "text_tokens": tokens, "latency_ms": call.Latency.Milliseconds()})
	j.tr.TimedTool("Jev (system 1) classified the text as simple, medium or complex in the number of entities it will yield, "+
		"to predict the compute per entity and edge.",
		StageClassifyComplexity,
		args,
		classified,
		memory_core.ToolTiming{
			Model:            cl.Model,
			Provider:         jev.Provider,
			Started:          call.Started,
			Latency:          call.Latency,
			PromptTokens:     cl.InputTokens,
			CompletionTokens: cl.OutputTokens,
		})
	return nil
}
