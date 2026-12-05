# gligabao-sargo

The graph models of sargo (GCNII*, GATII* and GraphGPS) called **in process** from Python: the Rust code is loaded into the Python
interpreter as an extension module, so there is no server, no HTTP and no JSON. Graphs go in as Python lists or numpy arrays, results
come out as Python objects and numpy arrays.

```sh
pip install gligabao-sargo
```

```python
import numpy as np
from gligabao_sargo import Graph, Sargo

sargo = Sargo(models_dir="models")          # one trained model per user id, kept in this directory

path = Graph(4, [(0, 1), (1, 2), (2, 3)])
clique = Graph(4, np.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]]), types=["a", "a", "b", "b"])

sargo.train("alice", [path, clique] * 4, ["path", "clique"] * 4, model="gatii", epochs=30, wait=True)

res = sargo.infer(path, user_id="alice")
print(res.class_name, res.probs)            # a float32 numpy array
print(sargo.embed(path, user_id="alice"))   # a float32 numpy array
```

See `docs/sargo-python.md` of gligabao for the whole API.
