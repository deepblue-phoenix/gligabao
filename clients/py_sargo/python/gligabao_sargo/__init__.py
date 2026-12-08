"""The sargo graph models (GCNII*, GraphGPS), called in process.

    import numpy as np
    from gligabao_sargo import Graph, Sargo

    sargo = Sargo(models_dir="models")
    graphs = [Graph(4, [(0, 1), (1, 2), (2, 3)]), Graph(4, np.array([[0, 1], [1, 2], [2, 3], [0, 3], [0, 2], [1, 3]]))]
    sargo.train("alice", graphs, ["path", "clique"], epochs=30, wait=True)
    print(sargo.infer(graphs[0], user_id="alice").class_name)
    print(sargo.embed(graphs[0], user_id="alice"))   # a float32 numpy array
"""

from ._native import (
    MODELS,
    EnrichLink,
    Enrichment,
    Graph,
    Inference,
    Job,
    LinkEval,
    LinkPrediction,
    LinkScore,
    Metrics,
    NewNode,
    NodeFeatures,
    RandomWalk,
    RunMetrics,
    Qwen3Embedding,
    Sargo,
    TrainStatus,
    node_features,
    random_walk,
)
from .errors import (
    BadRequest,
    ModelNotFound,
    NotConfigured,
    SargoError,
    TrainingConflict,
    TrainingFailed,
)

__all__ = [
    "MODELS",
    "Graph",
    "NewNode",
    "Sargo",
    "Qwen3Embedding",
    "NodeFeatures",
    "node_features",
    "RandomWalk",
    "RunMetrics",
    "random_walk",
    "Inference",
    "Enrichment",
    "EnrichLink",
    "LinkScore",
    "LinkPrediction",
    "Metrics",
    "LinkEval",
    "Job",
    "TrainStatus",
    "SargoError",
    "BadRequest",
    "ModelNotFound",
    "TrainingConflict",
    "NotConfigured",
    "TrainingFailed",
]
