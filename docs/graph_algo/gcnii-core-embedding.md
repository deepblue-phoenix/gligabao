# Embedding graph-core: a guide

For whoever puts [graph-core](gcnii-core.md) into a program of their own: firmware, a kernel, a game, a service that must not allocate, or a C program. [gcnii-core.md](gcnii-core.md) is the reference (files, API, memory sizes); this page is about *how to embed it*, which constraints it has and **why they are there on purpose**. The first embedder is [sargo](../../rust/sargo/README.md) (the server in the gligabao binary); its way of using the crate is the worked example of a hosted embedder, below.

## The contract in one paragraph

The crate computes; the caller owns everything else. It gets slices and returns numbers: it allocates nothing, keeps nothing between calls, reads no file, knows no strings, and starts no thread. So it needs `core` and nothing from an OS, and the caller decides where every byte lives (a stack array, a `static`, a C buffer, a `Vec`).

## Constraints, and why they are decisions

| Constraint | Why it is like this | What the embedder does |
| --- | --- | --- |
| No allocator: the crate never allocates | The target may have none, or may forbid it after boot. Memory use must be known at build time. | Reserve one `f32` work buffer of `workspace_len(..)` floats |
| One work buffer, carved by `Workspace::new` | One buffer is the simplest thing to hand over, from Rust or from C. Splitting it into several parameters would add arguments and ways to get the sizes wrong. | Pass a slice (or pointer and length); the content does not matter |
| A workspace is for **one graph size**: `n` and `nnz` must be equal to the ones it was made with (else `Error::Shape`) | Tensors are `[features][nodes]`, so every offset depends on `n`. Doing "any size up to a maximum" would need strides and padding in every loop. | For a graph of another size make a new `Workspace` from the same buffer (it only splits slices) |
| An inference workspace and a training workspace differ | Training keeps every layer for the backward pass; inference does not need to. This is what makes an inference fit in about `4 * hidden * n` floats whatever the depth. | Ask for `training = false` unless you train. A backward pass on an inference workspace returns `Error::Inference` |
| The graph is a CSR **with the self loops**, built by the caller | Building it needs sorting and de-duplicating, which needs memory or a policy the crate cannot know. The crate gives `normalize` and checks the shape; the caller owns the structure. | Build it with the snippet below, then call `normalize` |
| The parameters and the gradients are one flat `&[f32]` each | One slice is easy to place in flash or RAM and to pass from C, and it is the layout of the weights file, so a file is the parameters (no copy, no mapping table). | Take the ranges from `Dims::w0()`, `w1(l)`, ... when you need a tensor |
| Everything is `f32`, row-major `[features][nodes]` | One type, one layout: no generic code to monomorphize, and the same tensors in the file, in sargo and in the crate. | Convert your data once |
| The crate does not know node type names | Strings need the heap and a policy (unknown types, the vocabulary size). | Map each node's type to an index yourself (`types` = unknown), then `initial_matrix` |
| `libm` is the only dependency | `core` has no `exp`, `ln` or `sqrt` for floats. `libm` is pure Rust and needs no OS. | Nothing; on a chip with no FPU the target's soft-float is used |
| No threads, no global state | Nothing to lock and no hidden memory. The crate is reentrant. | Run two workspaces in parallel if you want, each with its own buffer |
| `Error` for the checkable, panics for the rest | Slice sizes, the CSR and the label are checked once at the entry points. The small helpers (`link::*`, `initial_matrix`) are the inner loops of the callers and are not checked again. | Provide a `#[panic_handler]`; give the helpers correct sizes |
| Only GCNII* and GATII* | The plain GCNII (tied weights) is not implemented in sargo either; one variant fewer is a smaller surface to embed. | |
| No weights file code | Files are an OS thing. The layout is simple enough to read in a few lines. | See "Getting the weights" below |

### What is not checked

The entry points check lengths. They do **not** check what a CSR can still get wrong, so these are the caller's duties:

- every column appears **once per row** (a duplicate gives a wrong Â; the crate only checks that a row has at most `n` entries);
- the row of node `i` contains `i` itself (the self loop), and the matrix is symmetric (`j` in row `i` iff `i` in row `j`): `normalize` takes the length of a row as the degree;
- `type_idx` values are at most `types`, `degree` is the number of neighbours without the self loop;
- through the C ABI, that every pointer is valid for its length (see the `Safety` notes in `common/ffi.rs`) and 4-byte aligned.

## Embedding step by step

1. **Get the weights.** Train with sargo (`sargo gcnii train`, or through gligabao); the file has the model size in its header. Its layout (little-endian): the magic (`GCN*`, `GCNL`, `GAT*`, `GATL`, `GPS*`, `GPSL`: GCNII*, GATII* or GraphGPS, without or with a link head), then four `u32` (`in_features`, `classes`, `hidden`, `depth`), then the node type vocabulary (a `u32` count and, for each type, a `u32` length and its UTF-8 bytes), then the parameters as `f32`, in the flat order of `Dims` (`params_len` of them), then, for `GCNL`, `GATL` and `GPSL`, `hidden + 1` floats of the link head. At build time, a tool (or a few lines of the embedder) turns this into a `static` array of parameters and a table of the type names. Note that the parameters start after the vocabulary, so they are usually not 4-byte aligned in the file: copy them to an aligned array, or read them with `f32::from_le_bytes`.
2. **Pick the model and make `Dims`.** The magic says which model: `GCN*` / `GCNL` is `graph_core::gcnii`, `GAT*` / `GATL` is `graph_core::gatii`, `GPS*` / `GPSL` is `graph_core::graphgps`. Use that module's `Dims`, `workspace_len`, `Workspace` (from C, its `gcnii_*`, `gatii_*` or `graphgps_*` functions; the `Dims` struct is the same four `size_t`: `in_features`, `hidden`, `depth`, `classes`) with the header's four numbers. There is no run-time switch in the crate: an embedder that needs only one model links only that module.
3. **Size the memory.** `workspace_len(&dims, n_max, nnz_max, false)` for the biggest graph you will see (`nnz` = twice the edges plus the nodes). Put that many `f32` in a `static` or on the stack.
4. **Per graph: build the CSR**, call `normalize`, then `Graph::new`. A version with no allocation, for edges that are unique, without self edges (tested in `rust/sargo/graph-core/tests/csr_from_edges.rs`):

```rust
// row_ptr: n + 1, col and val: 2 * edges.len() + n
fn csr(n: usize, edges: &[(u32, u32)], row_ptr: &mut [u32], col: &mut [u32], val: &mut [f32]) {
    row_ptr.fill(0);
    for &(a, b) in edges {
        row_ptr[a as usize + 1] += 1;
        row_ptr[b as usize + 1] += 1;
    }
    for i in 0..n {
        row_ptr[i + 1] += 1; // the self loop
        row_ptr[i + 1] += row_ptr[i];
    }
    col.fill(u32::MAX);
    let mut put = |i: usize, j: u32| {
        let r = row_ptr[i] as usize..row_ptr[i + 1] as usize;
        let slot = col[r.clone()].iter().position(|&c| c == u32::MAX).unwrap();
        col[r.start + slot] = j;
    };
    for i in 0..n {
        put(i, i as u32);
    }
    for &(a, b) in edges {
        put(a as usize, b);
        put(b as usize, a);
    }
    graph_core::common::graph::normalize(row_ptr, col, val);
}
```

5. **Build X** with `initial_matrix(&degree, &type_idx, types, &mut x)`. `degree[i]` is `row_ptr[i + 1] - row_ptr[i] - 1`. The type index is the position of the node's type in the table of step 1, or `types` for a type that is not in it (the model has a row for "unknown type"). The table must be the one of the file: another order gives wrong features without any error.
6. **Run**: `Workspace::new(dims, n, nnz, false, &mut buf)?`, `ws.forward(Input { params: &params, graph: g, x: &x })?`, then `ws.logits()`, `ws.pooled()` (the graph embedding) or `ws.last_h()` (the node embeddings). `argmax` of the logits is the class.
7. **From C**, the same through `gcnii_workspace_len` and `gcnii_forward` (or the `gatii_*` / `graphgps_*` ones) (see [gcnii-core.md](gcnii-core.md)); the CSR and X are built by the C code.
8. **Link a panic handler.** On a bare-metal target, a `no_std` binary must define one (`#[panic_handler]`), and a program that links the crate as a static library must too.

To **train** on the device (rare: it needs the training workspace, `(3 * depth + 6) * hidden * n` floats, and the loop around it): `init_params`, then for each example `example_grads` into a gradient array, add the gradients of a batch, `sgd_step`. The shuffling and batching are yours.

## Sargo as an embedder

Sargo is the reference of a *hosted* embedder: it has an OS, an allocator and a lot of memory, and it needs the whole model (training, per-user models, files, JSON). What it does shows where the line between the crate and the caller is.

**What stays in sargo** (`rust/sargo/src/gcnii/`): the JSON graph document and the strings of the nodes (`graph.rs`); the vocabulary of node types, `TypeVocab`, which maps type names to the indices of `initial_matrix` (`features.rs`); datasets, batching, epochs and the shuffles with `Rng` (`train.rs`, `link_train.rs`, `dataset.rs`); the weights file (`weights.rs`); the models of the users, trained in a background thread and saved to disk (`users.rs`); the statistics of the gradients (`metrics.rs`); L2-normalizing the embeddings for the API (`embed.rs`); the HTTP and the command line.

**What goes through the crate**: every number of the model. Layers, loss, gradients, input features, initial weights, SGD, graph normalization, the link head and the cosine scorer. `model.rs` is the only file that talks to it, and the rest of sargo does not know the crate exists.

**How `model.rs` hands over memory.** For every call it:

1. makes the CSR of the graph from `Graph::rows` (`Csr::of`);
2. joins the parameters (`Vec<Vec<f32>>`, one `Vec` per tensor) into one flat vector;
3. allocates a zeroed work buffer of `workspace_len(..)` floats and makes a `Workspace` of it (small for `logits`, `embed`, `node_embeddings`; the training size for `example_grads`, `forward`, `encode`, `link_grads`);
4. calls the crate, and copies the results out into `Vec`s (the gradients are split back into tensors).

Because the buffers are the caller's, the same crate runs with a `Vec` here and with a static array on a microcontroller, with no change in the crate. `Cache` keeps the training buffer, so the link training can run the head and then `backward_encoder` on the same state.

**Sargo's choices, and what they cost.** These are decisions for simplicity in a hosted program, not requirements of the crate:

- *It allocates for every call, copies the parameters and rebuilds the CSR.* It keeps the existing `Vec<Vec<f32>>` model (one `Vec` per tensor, which the weights file, the per-tensor gradient statistics and the tests use) and one allocation per example is small next to the maths. An embedder that cares reuses one buffer and one flat parameter array, as in the steps above.
- *Training runs one example at a time* and sums the gradients in `Vec`s; the crate does not batch. A host that wants parallelism gives each thread its own workspace and sums the gradients.
- *A graph is rebuilt when a node is added* (link prediction adds a node and runs the model again): a new `n` means a new workspace, which is exactly the constraint of the table.
- *The hidden size and the depth are free* in sargo (defaults 16 and 16). The crate has no maximum; the work buffer and the flash needed are what limit an embedded model.

**What sargo showed about the design.** The flat parameters, the CSR with self loops and `[features][nodes]` tensors came from porting the deepblue engine (same weights files), and they were kept because they are also what a bare-metal embedder wants. Moving the input features, the initial weights, the RNG, the loss and the link head into the crate (they had been in sargo) was the test of "everything the model computes is in the crate": after it, `src/gcnii/` has no model maths left (only data preparation, statistics and the API post-processing).

## Checklist

- [ ] The model module and `Dims` taken from the weights header (the module from its magic).
- [ ] Parameters aligned, in the order of the file, `params_len` of them.
- [ ] Work buffer at least `workspace_len(.., training)` for the biggest graph, 4-byte aligned.
- [ ] CSR with self loops, unique columns, symmetric; `normalize` called; `Graph::new` checked.
- [ ] The table of type names is the one of the file; `degree` has no self loop.
- [ ] A new `Workspace` for every graph size.
- [ ] A `#[panic_handler]` (bare metal); `memcpy` and `memset` available.
- [ ] Built for the target (`cargo build -p graph-core --release --target ...`), and tried on the real thing: speed and code size on a device are not measured by the project.
