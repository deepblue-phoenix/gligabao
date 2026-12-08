from os import PathLike
from typing import Any, Literal, Sequence, Union, overload

import numpy as np
import numpy.typing as npt

IntArray = Union[Sequence[Sequence[int]], npt.NDArray[np.integer]]
IndexArray = Union[Sequence[int], npt.NDArray[np.integer]]

MODELS: list[str]

class Graph:
    def __init__(self, n: int, edges: IntArray, names: Sequence[str] | None = None, types: Sequence[str] | None = None, base: int | None = None) -> None: ...
    @staticmethod
    def from_edges(edges: IntArray, n: int | None = None, names: Sequence[str] | None = None, types: Sequence[str] | None = None, base: int | None = None) -> Graph: ...
    @property
    def n(self) -> int: ...
    @property
    def n_edges(self) -> int: ...
    @property
    def edges(self) -> npt.NDArray[np.int64]: ...
    @property
    def base(self) -> int | None: ...
    @property
    def names(self) -> list[str]: ...
    @property
    def types(self) -> list[str]: ...
    @property
    def degree(self) -> npt.NDArray[np.int64]: ...
    def __len__(self) -> int: ...

class NewNode:
    def __init__(self, name: str | None = None, type: str | None = None, neighbors: IndexArray | None = None) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def type(self) -> str: ...
    @property
    def neighbors(self) -> list[int]: ...

class RunMetrics:
    """What a call measured with `metrics=True`. FLOPs are estimates from the shapes."""
    @property
    def model(self) -> str: ...
    @property
    def counters(self) -> dict[str, float]: ...
    @property
    def grads(self) -> dict[str, dict[str, float]]: ...
    def to_dict(self) -> dict[str, Any]: ...

class Inference:
    @property
    def metrics(self) -> RunMetrics | None: ...
    @property
    def class_name(self) -> str: ...
    @property
    def class_index(self) -> int: ...
    @property
    def logits(self) -> npt.NDArray[np.float32]: ...
    @property
    def probs(self) -> npt.NDArray[np.float32]: ...
    @property
    def classes(self) -> list[str]: ...
    @property
    def probabilities(self) -> dict[str, float]: ...
    @property
    def nodes(self) -> int: ...
    @property
    def edges(self) -> int: ...

class LinkScore:
    node: int
    name: str | None
    score: float
    connected: bool

class LinkPrediction:
    @property
    def method(self) -> str: ...
    @property
    def node(self) -> int: ...
    @property
    def nodes(self) -> int: ...
    @property
    def indices(self) -> npt.NDArray[np.int64]: ...
    @property
    def scores(self) -> npt.NDArray[np.float32]: ...
    @property
    def connected(self) -> npt.NDArray[np.bool_]: ...
    def entries(self) -> list[LinkScore]: ...
    def __len__(self) -> int: ...
    def __getitem__(self, i: int) -> LinkScore: ...

class Metrics:
    cases: int
    auc: float
    mrr: float
    hits_at_10: float

class LinkEval:
    cases: int
    cosine: Metrics
    head: Metrics | None

class EnrichLink:
    concept: int
    ontology: int
    score: float
    name: str | None
    ontology_name: str | None

class Enrichment:
    method: str
    concepts: int
    ontology: int
    links: list[EnrichLink]
    def __len__(self) -> int: ...

class Job:
    state: str
    task: str
    graphs: int
    validation_graphs: int
    classes: list[str]
    epochs: int
    encoder: str | None
    from_current: bool | None
    started_unix: int
    finished_unix: int | None
    error: str | None
    accuracy: float | None
    loss: float | None
    val_accuracy: float | None
    val_loss: float | None
    link_loss: float | None
    link_eval: LinkEval | None
    val_link_eval: LinkEval | None
    link_eval_error: str | None
    metrics: RunMetrics | None

class TrainStatus:
    user_id: str
    trained: bool
    job: Job | None
    epoch: int | None
    epoch_loss: float | None
    epoch_losses: list[float] | None

class Sargo:
    def __init__(
        self,
        config: str | PathLike[str] | None = None,
        *,
        config_toml: str | None = None,
        models_dir: str | PathLike[str] | None = None,
        weights: str | PathLike[str] | None = None,
        classes: Sequence[str] | None = None,
    ) -> None: ...
    def classes(self, user_id: str | None = None) -> list[str]: ...
    def has_model(self, user_id: str) -> bool: ...
    def infer(self, graph: Graph, *, user_id: str | None = None, classes: Sequence[str] | None = None, metrics: bool = False) -> Inference: ...
    @overload
    def embed(self, graph: Graph, *, user_id: str | None = None, normalize: bool = False, metrics: Literal[False] = False) -> npt.NDArray[np.float32]: ...
    @overload
    def embed(self, graph: Graph, *, user_id: str | None = None, normalize: bool = False, metrics: Literal[True]) -> tuple[npt.NDArray[np.float32], RunMetrics | None]: ...
    def link(
        self, graph: Graph, node: NewNode | None = None, *, user_id: str | None = None, top_k: int | None = None, method: str | None = None
    ) -> LinkPrediction: ...
    def link_eval(self, graphs: Sequence[Graph], *, user_id: str | None = None, nodes: int = 5, reveal: float = 0.5, seed: int = 1) -> LinkEval: ...
    def train(
        self,
        user_id: str,
        graphs: Sequence[Graph],
        labels: Sequence[str],
        *,
        validation: Sequence[Graph] | None = None,
        validation_labels: Sequence[str] | None = None,
        model: str | None = None,
        epochs: int | None = None,
        lr: float | None = None,
        batch: int | None = None,
        hidden: int | None = None,
        depth: int | None = None,
        seed: int | None = None,
        metrics: bool = False,
        wait: bool = False,
    ) -> Job: ...
    def train_link(
        self,
        user_id: str,
        graphs: Sequence[Graph],
        *,
        labels: Sequence[str] | None = None,
        validation: Sequence[Graph] | None = None,
        validation_labels: Sequence[str] | None = None,
        model: str | None = None,
        epochs: int | None = None,
        lr: float | None = None,
        batch: int | None = None,
        hidden: int | None = None,
        depth: int | None = None,
        seed: int | None = None,
        metrics: bool = False,
        holdout: float = 0.2,
        encoder: str | None = None,
        class_weight: float = 0.0,
        init: bool | None = None,
        wait: bool = False,
    ) -> Job: ...
    def enrich(
        self, graph: Graph, ontology: Graph, *, user_id: str | None = None, top_k: int = 3, threshold: float = 0.0, method: str | None = None
    ) -> Enrichment: ...
    def enrich_eval(self, graphs: Sequence[Graph], *, user_id: str | None = None) -> LinkEval: ...
    def train_enrich(
        self,
        user_id: str,
        graphs: Sequence[Graph],
        *,
        validation: Sequence[Graph] | None = None,
        model: str | None = None,
        epochs: int | None = None,
        lr: float | None = None,
        batch: int | None = None,
        hidden: int | None = None,
        depth: int | None = None,
        seed: int | None = None,
        metrics: bool = False,
        wait: bool = False,
    ) -> Job: ...
    def train_status(self, user_id: str) -> TrainStatus: ...
    def train_cancel(self, user_id: str) -> TrainStatus: ...
    def wait(self, user_id: str, timeout: float | None = None) -> TrainStatus: ...

class NodeFeatures:
    @property
    def vocab(self) -> list[str]: ...
    @property
    def width(self) -> int: ...
    @property
    def row_names(self) -> list[str]: ...
    @property
    def x(self) -> list[npt.NDArray[np.float32]]: ...

def node_features(graphs: Graph | Sequence[Graph], *, vocab: Sequence[str] | None = None, max_types: int = 32) -> NodeFeatures: ...

class RandomWalk:
    @property
    def adjacency(self) -> npt.NDArray[np.float32]: ...
    @property
    def transition(self) -> npt.NDArray[np.float32]: ...
    @property
    def returns(self) -> npt.NDArray[np.float32]: ...
    @property
    def rwse(self) -> npt.NDArray[np.float32]: ...
    @property
    def steps(self) -> int: ...

def random_walk(graph: Graph) -> RandomWalk: ...

class Qwen3Embedding:
    def __init__(self, model: str, tokenizer: str, max_tokens: int = 512) -> None: ...
    def embed(self, text: str, dim: int | None = None) -> npt.NDArray[np.float32]: ...
