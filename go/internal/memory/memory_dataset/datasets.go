// Package memory_dataset manages the memory datasets: creating, listing and soft-deleting them, and naming the vector
// store datasets (one per index) that hold their vectors.
package memory_dataset

// Datasets are hard logical containers: every memory, entity and edge belongs to exactly
// one dataset, and the same entity in two datasets is two separate rows. Nothing is ever linked or queried
// across datasets. Deleting a dataset is soft (gb_datasets.deleted = 1): its rows stay, but it can no longer be
// read or written, and its name can be reused by a new, empty dataset.

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"strconv"
	"strings"

	"github.com/deepblue-phoenix/gligabao/go/internal/db/relational"
	"github.com/deepblue-phoenix/gligabao/go/internal/db/vector"
	"github.com/deepblue-phoenix/gligabao/go/internal/memory/memory_core"

	log "github.com/sirupsen/logrus"
)

var ErrDatasetExists = errors.New("dataset already exists")

// Dataset describes a dataset.
type Dataset = relational.Dataset

func normTags(tags []string) []string {
	out := []string{}
	seen := map[string]bool{}
	for _, t := range tags {
		if t = strings.TrimSpace(t); t != "" && !seen[t] {
			seen[t] = true
			out = append(out, t)
		}
	}
	return out
}

//---------------------------------------------------------------------------------------------

// CreateDataset creates a dataset owned by userID. The name is required (no default is applied). It returns
// ErrDatasetExists if a live dataset with that name exists for the user.
func CreateDataset(ctx context.Context,
	d *sql.DB,
	userID,
	name,
	description string,
	tags []string) (*Dataset, error) {
	userID, err := memory_core.ResolveUserID(userID)
	if err != nil {
		return nil, err
	}
	if strings.TrimSpace(name) == "" {
		return nil, fmt.Errorf("%w: name is required", memory_core.ErrInvalidDataset)
	}
	name, err = memory_core.ResolveDatasetName(name)
	if err != nil {
		return nil, err
	}
	ds, err := relational.CreateDataset(ctx,
		d,
		userID,
		name,
		strings.TrimSpace(description),
		normTags(tags))
	if errors.Is(err, relational.ErrExists) {
		return nil, ErrDatasetExists
	}
	return ds, err
}

// ListDatasets returns userID's datasets oldest first; deleted ones only if includeDeleted.
func ListDatasets(ctx context.Context,
	d *sql.DB,
	userID string,
	includeDeleted bool) ([]Dataset, error) {
	userID, err := memory_core.ResolveUserID(userID)
	if err != nil {
		return nil, err
	}
	return relational.ListDatasets(ctx,
		d,
		userID,
		includeDeleted)
}

// VectorIndex is the purpose of a set of vectors of a dataset: what they are embeddings of. Each index of a
// dataset is a dataset of its own in the vector store (see VectorDataset).
type VectorIndex string

// The vector indexes of a gligabao dataset.
const (
	// IndexEntities holds one vector per entity (vector ID EntityVectorID).
	IndexEntities VectorIndex = "entities"
	// IndexEdges holds one vector per edge, embedding the fact's description (vector ID EdgeVectorID).
	IndexEdges VectorIndex = "edges"
	// IndexChunks holds one vector per chunk of a long text, embedding the chunk's text (vector ID ChunkVectorID).
	IndexChunks VectorIndex = "chunks"
	// IndexSummaries holds one vector per chunk summary, embedding the summary's text (vector ID SummaryVectorID).
	IndexSummaries VectorIndex = "summaries"
)

// VectorIndexes lists every vector index a dataset can have.
var VectorIndexes = []VectorIndex{IndexEntities, IndexEdges, IndexChunks, IndexSummaries}

// VectorDataset is the name, in the vector store (package vector), of the dataset that holds one index of a
// gligabao dataset: "dataset-<id>-<index>", e.g. "dataset-7-entities". The vector store isolates vectors by
// dataset: a chromem collection, a Pinecone namespace. A gligabao dataset has one per purpose, and the name says
// which one it is. It is keyed by the gligabao dataset's ID (not its name), so datasets never share vectors, and a
// name reused after a soft delete starts with empty ones.
func VectorDataset(datasetID int64,
	index VectorIndex) string {
	return "dataset-" + strconv.FormatInt(datasetID, 10) + "-" + string(index)
}

// ParseVectorDataset is the inverse of VectorDataset: the ID of the gligabao dataset and the index that a vector store dataset
// name stands for. ok is false for a name that VectorDataset does not make.
func ParseVectorDataset(name string) (datasetID int64, index VectorIndex, ok bool) {
	rest, found := strings.CutPrefix(name, "dataset-")
	if !found {
		return 0, "", false
	}
	idText, indexText, found := strings.Cut(rest, "-")
	if !found {
		return 0, "", false
	}
	id, err := strconv.ParseInt(idText,
		10,
		64)
	if err != nil || id < 0 || strconv.FormatInt(id, 10) != idText {
		return 0, "", false
	}
	for _, idx := range VectorIndexes {
		if string(idx) == indexText {
			return id, idx, true
		}
	}
	return 0, "", false
}

// EntityDataset is the vector store dataset of the entity index of a dataset (VectorDataset with IndexEntities).
func EntityDataset(datasetID int64) string { return VectorDataset(datasetID, IndexEntities) }

// EdgeDataset is the vector store dataset of the edge index of a dataset (VectorDataset with IndexEdges).
func EdgeDataset(datasetID int64) string { return VectorDataset(datasetID, IndexEdges) }

// ChunkDataset is the vector store dataset of the chunk index of a dataset (VectorDataset with IndexChunks).
func ChunkDataset(datasetID int64) string { return VectorDataset(datasetID, IndexChunks) }

// SummaryDataset is the vector store dataset of the chunk summary index of a dataset (VectorDataset with IndexSummaries).
func SummaryDataset(datasetID int64) string { return VectorDataset(datasetID, IndexSummaries) }

// DeleteDataset soft-deletes userID's live regular dataset called name (sets deleted = 1; eval datasets are never reached, see
// DeleteEvalDatasets) and removes the dataset's vectors
// from vectors, which may be nil. The relational rows are kept; the vectors are not, because a deleted dataset can
// never be read again (its name gets a new dataset with a new ID) and they would only occupy memory/storage.
// It returns ErrDatasetNotFound if there is no such dataset.
//
// A failure to remove the vectors does not fail the call (the dataset is deleted either way and the vector datasets are
// unreachable); it is logged.
func DeleteDataset(ctx context.Context,
	d *sql.DB,
	vectors vector.Store,
	userID,
	name string) error {
	userID, err := memory_core.ResolveUserID(userID)
	if err != nil {
		return err
	}
	name, err = memory_core.ResolveDatasetName(name)
	if err != nil {
		return err
	}
	id, err := memory_core.DatasetID(ctx,
		d,
		userID,
		name)
	if err != nil {
		return err
	}
	if err := relational.DeleteDataset(ctx,
		d,
		userID,
		name); errors.Is(err, relational.ErrNotFound) {
		return memory_core.ErrDatasetNotFound
	} else if err != nil {
		return err
	}
	if vectors != nil {
		for _, idx := range VectorIndexes {
			if err := vectors.DeleteAll(ctx, VectorDataset(id, idx)); err != nil {
				log.WithError(err).WithFields(log.Fields{"dataset_id": id, "index": idx}).Error("delete dataset: removing vectors")
			}
		}
	}
	return nil
}

// WithEval returns a context that makes the remember and query pipelines resolve (and create) the datasets of the eval run evalRunID,
// which are of kind 'eval' (hidden from every regular dataset function), instead of the regular ones. Only the eval path sets it.
func WithEval(ctx context.Context,
	evalRunID int64) context.Context {
	return memory_core.WithEvalRun(ctx, evalRunID)
}

// EnsureEvalDataset returns the dataset called name of the eval run evalRunID owned by userID, creating it (kind 'eval') first if needed.
// The name is validated like a regular one.
func EnsureEvalDataset(ctx context.Context,
	d *sql.DB,
	userID,
	name string,
	evalRunID int64) (*Dataset, error) {
	userID, err := memory_core.ResolveUserID(userID)
	if err != nil {
		return nil, err
	}
	if strings.TrimSpace(name) == "" {
		return nil, fmt.Errorf("%w: name is required", memory_core.ErrInvalidDataset)
	}
	name, err = memory_core.ResolveDatasetName(name)
	if err != nil {
		return nil, err
	}
	id, err := relational.EnsureEvalDataset(ctx,
		d,
		userID,
		name,
		evalRunID)
	if err != nil {
		return nil, err
	}
	list, err := relational.ListEvalDatasets(ctx,
		d,
		userID,
		evalRunID)
	if err != nil {
		return nil, err
	}
	for i := range list {
		if list[i].ID == id {
			return &list[i], nil
		}
	}
	return nil, memory_core.ErrDatasetNotFound
}

// DeleteEvalDatasets soft-deletes the eval datasets of the eval run evalRunID owned by userID and removes their vectors from vectors,
// which may be nil (a failure to remove vectors is logged, as in DeleteDataset). It is called when an eval or a run is deleted and by
// the retention sweep. It returns the number of datasets deleted.
func DeleteEvalDatasets(ctx context.Context,
	d *sql.DB,
	vectors vector.Store,
	userID string,
	evalRunID int64) (int, error) {
	userID, err := memory_core.ResolveUserID(userID)
	if err != nil {
		return 0, err
	}
	ids, err := relational.DeleteEvalDatasets(ctx,
		d,
		userID,
		evalRunID)
	if err != nil {
		return 0, err
	}
	if vectors != nil {
		for _, id := range ids {
			for _, idx := range VectorIndexes {
				if err := vectors.DeleteAll(ctx, VectorDataset(id, idx)); err != nil {
					log.WithError(err).WithFields(log.Fields{"dataset_id": id, "index": idx}).Error("delete eval datasets: removing vectors")
				}
			}
		}
	}
	return len(ids), nil
}
