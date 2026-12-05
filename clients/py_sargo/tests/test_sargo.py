import threading

import numpy as np
import pytest

import gligabao_sargo as gs
from gligabao_sargo import Graph, NewNode, Sargo


def path(n):
    return Graph(n, [(i, i + 1) for i in range(n - 1)])


def clique(n):
    return Graph(n, [(i, j) for i in range(n) for j in range(i + 1, n)])


def dataset():
    graphs = [g(n) for n in range(4, 9) for g in (path, clique)]
    labels = [c for _ in range(4, 9) for c in ("path", "clique")]
    return graphs, labels


FAST = dict(epochs=4, hidden=4, depth=2, seed=1)


@pytest.fixture
def sargo(tmp_path):
    return Sargo(models_dir=tmp_path / "models")


def test_graph_takes_lists_and_arrays():
    a = Graph(3, [(0, 1), (1, 2)])
    b = Graph(3, np.array([[0, 1], [1, 2]], dtype=np.int32))
    c = Graph(3, ((0, 1), (2, 1)))
    assert a.edges.tolist() == b.edges.tolist() == c.edges.tolist() == [[0, 1], [1, 2]]
    assert (a.n, a.n_edges, len(a)) == (3, 2, 3)
    assert a.degree.tolist() == [1, 2, 1]
    assert Graph(2, []).edges.shape == (0, 2)
    assert Graph(2, np.zeros((0, 2), dtype=np.int64)).n_edges == 0
    assert Graph.from_edges([(0, 4)]).n == 5
    g = Graph(2, [(0, 1)], names=["x", "y"], types=["a", "b"])
    assert (g.names, g.types) == (["x", "y"], ["a", "b"])


def test_graph_rejects_bad_input():
    with pytest.raises(gs.BadRequest):
        Graph(2, [(0, 5)])
    with pytest.raises(ValueError):
        Graph(3, [(0, 1, 2)])
    with pytest.raises(ValueError):
        Graph(3, [(0.5, 1.5)])
    with pytest.raises(ValueError):
        Graph(3, [(-1, 1)])
    with pytest.raises(ValueError):
        Graph(3, [(0, 1)], names=["only one"])


def test_not_configured_without_models():
    s = Sargo()
    with pytest.raises(gs.NotConfigured) as e:
        s.infer(path(3))
    assert e.value.status == 503
    with pytest.raises(gs.NotConfigured):
        s.train("u", [path(3)], ["a"])
    assert s.has_model("u") is False


@pytest.mark.parametrize("model", gs.MODELS)
def test_train_infer_embed_link_for_every_model(sargo, model):
    graphs, labels = dataset()
    assert not sargo.has_model("alice")
    with pytest.raises(gs.ModelNotFound):
        sargo.infer(graphs[0], user_id="alice")
    job = sargo.train("alice", graphs, labels, model=model, wait=True, **FAST)
    assert job.state == "done" and job.task == "classify"
    assert job.graphs == len(graphs) and job.classes == ["clique", "path"]
    assert 0.0 <= job.accuracy <= 1.0 and job.loss > 0 and job.val_accuracy is None
    assert sargo.has_model("alice") and sargo.classes("alice") == ["clique", "path"]

    res = sargo.infer(path(5), user_id="alice")
    assert res.class_name in ("path", "clique") and res.class_index in (0, 1)
    assert res.probs.dtype == np.float32 and res.probs.shape == (2,)
    assert abs(float(res.probs.sum()) - 1.0) < 1e-5
    assert set(res.probabilities) == {"clique", "path"} and res.classes == ["clique", "path"]
    assert (res.nodes, res.edges) == (5, 4)
    assert sargo.infer(path(5), user_id="alice", classes=["x", "y"]).class_name in ("x", "y")

    e = sargo.embed(path(5), user_id="alice")
    assert e.dtype == np.float32 and e.shape == (4,)
    assert abs(np.linalg.norm(sargo.embed(path(5), user_id="alice", normalize=True)) - 1) < 1e-4

    cluster = Graph(5, [(0, 1), (1, 2), (2, 3), (3, 4), (0, 2), (1, 3)])
    pred = sargo.link(cluster, NewNode(neighbors=np.array([1])), user_id="alice")
    assert pred.method == "cosine" and len(pred) == 5 and pred.node == 5
    assert pred.scores.dtype == np.float32 and (np.diff(pred.scores) <= 0).all()
    assert pred.connected.sum() == 1 and pred.indices.shape == (5,)
    assert pred[0].score == pred.scores[0] and pred[-1].node == pred.indices[-1]
    assert len(sargo.link(cluster, user_id="alice", top_k=2)) == 2
    with pytest.raises(gs.BadRequest):
        sargo.link(cluster, user_id="alice", method="head")
    with pytest.raises(gs.BadRequest):
        sargo.link(cluster, user_id="alice", method="nope")
    with pytest.raises(gs.BadRequest):
        sargo.link(cluster, NewNode(neighbors=[99]), user_id="alice")
    with pytest.raises(gs.BadRequest):
        sargo.link(cluster, user_id="alice", top_k=0)


def test_validation_and_errors(sargo):
    graphs, labels = dataset()
    job = sargo.train("v", graphs[:8], labels[:8], validation=graphs[8:], validation_labels=labels[8:], wait=True, **FAST)
    assert job.validation_graphs == 2 and job.val_accuracy is not None and job.val_loss is not None
    with pytest.raises(gs.BadRequest):
        sargo.train("v", graphs, labels[:-1])
    with pytest.raises(gs.BadRequest):
        sargo.train("v", graphs, labels, epochs=0)
    with pytest.raises(gs.BadRequest):
        sargo.train("v", graphs, labels, model="transformer")
    with pytest.raises(gs.BadRequest):
        sargo.train("", graphs, labels)
    with pytest.raises(gs.BadRequest):
        sargo.train("v", [], [])


def test_link_training_keeps_the_classifier(sargo):
    graphs, labels = dataset()
    sargo.train("bob", graphs, labels, wait=True, **FAST)
    before = sargo.infer(graphs[0], user_id="bob").logits
    cluster = Graph(6, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (0, 2), (1, 3), (2, 4), (3, 5)])
    job = sargo.train_link("bob", [cluster] * 4, wait=True, epochs=3, seed=1)
    assert job.state == "done" and job.task == "link" and job.encoder == "frozen" and job.from_current is True
    assert job.link_eval.head is not None and 0 <= job.link_eval.head.auc <= 1
    assert job.link_eval.cosine.cases > 0
    assert np.array_equal(sargo.infer(graphs[0], user_id="bob").logits, before)
    assert sargo.link(cluster, NewNode(neighbors=[1]), user_id="bob").method == "head"
    ev = sargo.link_eval([cluster, cluster], user_id="bob")
    assert ev.head is not None and ev.cosine.cases == ev.cases
    # from scratch: the encoder must be trained
    with pytest.raises(gs.BadRequest):
        sargo.train_link("new", [cluster], init=False, encoder="frozen")
    with pytest.raises(gs.BadRequest):
        sargo.train_link("new", [cluster], encoder="frozen", class_weight=1.0)
    with pytest.raises(gs.ModelNotFound):
        sargo.train_link("new", [cluster])
    job = sargo.train_link("new", [cluster] * 3, init=False, wait=True, epochs=2, hidden=4, depth=2, seed=1)
    assert job.encoder == "train" and job.from_current is False and job.state == "done"
    with pytest.raises(gs.BadRequest):
        sargo.train_link("new", [cluster] * 3, init=False, class_weight=1.0)  # needs labels


def test_status_and_cancel(sargo):
    graphs, labels = dataset()
    assert sargo.train_status("c").job is None and sargo.train_status("c").trained is False
    with pytest.raises(gs.TrainingConflict):
        sargo.train_cancel("c")
    job = sargo.train("c", graphs, labels, epochs=100000, hidden=4, depth=2, seed=1)
    assert job.state == "running"
    with pytest.raises(gs.TrainingConflict):
        sargo.train("c", graphs, labels, **FAST)
    sargo.train_cancel("c")
    status = sargo.wait("c", timeout=60)
    assert status.job.state == "cancelled" and status.trained is False
    assert status.epoch_losses is not None
    # an ended job can be trained again, and the status reports the new one
    sargo.train("c", graphs, labels, wait=True, **FAST)
    st = sargo.train_status("c")
    assert st.trained and st.job.state == "done" and len(st.epoch_losses) == 4


def test_models_persist_across_instances(tmp_path):
    graphs, labels = dataset()
    a = Sargo(models_dir=tmp_path)
    a.train("p", graphs, labels, wait=True, **FAST)
    expected = a.embed(graphs[0], user_id="p")
    b = Sargo(models_dir=tmp_path)
    assert b.has_model("p") and b.classes("p") == ["clique", "path"]
    assert np.array_equal(b.embed(graphs[0], user_id="p"), expected)
    assert not b.has_model("someone else")


def test_global_model_from_weights_and_config(tmp_path):
    graphs, labels = dataset()
    s = Sargo(models_dir=tmp_path / "m")
    s.train("u", graphs, labels, wait=True, **FAST)
    (weights,) = (tmp_path / "m").glob("*/model.weights")
    g = Sargo(weights=weights, classes=["clique", "path"])
    assert g.infer(path(5)).class_name == s.infer(path(5), user_id="u").class_name
    cfg = tmp_path / "config.toml"
    cfg.write_text(f'[gcnii]\nweights = "{weights}"\nclasses = ["x", "y"]\nmodels_dir = "{tmp_path / "m"}"\n')
    c = Sargo(cfg)
    assert c.infer(path(5)).class_name in ("x", "y") and c.has_model("u")
    over = Sargo(cfg, classes=["a", "b"])
    assert over.infer(path(5)).class_name in ("a", "b")
    text = Sargo(config_toml=f'[gcnii]\nweights = "{weights}"\n')
    assert text.classes() == []
    with pytest.raises(gs.BadRequest):
        Sargo(cfg, config_toml="")
    with pytest.raises(gs.BadRequest):
        Sargo(tmp_path / "missing.toml")
    with pytest.raises(gs.BadRequest):
        Sargo(config_toml="[nope]\n")


def test_concurrent_calls_from_threads(sargo):
    graphs, labels = dataset()
    sargo.train("t", graphs, labels, wait=True, **FAST)
    expected = sargo.infer(graphs[1], user_id="t").logits
    errors = []

    def work():
        try:
            for _ in range(50):
                assert np.array_equal(sargo.infer(graphs[1], user_id="t").logits, expected)
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=work) for _ in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert errors == []


def test_users_do_not_share_models(sargo):
    graphs, labels = dataset()
    sargo.train("one", graphs, labels, wait=True, **FAST)
    assert sargo.has_model("one") and not sargo.has_model("two")
    with pytest.raises(gs.ModelNotFound):
        sargo.embed(graphs[0], user_id="two")
