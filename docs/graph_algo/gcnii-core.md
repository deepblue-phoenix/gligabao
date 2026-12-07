# graph-core: GCNII*, GATII* and GraphGPS without an OS

`rust/sargo/graph-core/` (Rust name `graph_core`; called `gcnii-core` before 0.262.0) is the crate that holds **all the maths** of the [GCNII*](gcnii.md), [GATII*](gatii.md) and [GraphGPS](graphgps.md) models. It is `#![no_std]`, never allocates, and has one dependency, `libm` (`expf`, `logf`, `sqrtf`, `cosf`, `log1pf`). The goal is to embed the model in environments with no operating system and no allocator (microcontrollers, firmware, kernels), from Rust or from C. [sargo](../../rust/sargo/README.md) uses this crate for everything the model computes, in inference and in training, so the embedded code and the server run the same code.

## What is in the crate

Three independent models, each in its own directory with its own `Dims`, parameter layout, work buffer, passes, C ABI and tests. A model uses `common/` and nothing of the other two; no model calls another and the crate has **no model dispatch**: the caller picks `graph_core::gcnii`, `graph_core::gatii` or `graph_core::graphgps` and uses its `Dims`, `Workspace`, `workspace_len` and `init_params`. A model can be changed, extended or deleted without touching the others. `common/` holds only small pure functions and plain types, and the GCNII* layer kernels that GATII* and GraphGPS also run; code that only one model needs belongs to that model, even if another has a similar copy.

| File | Content |
| --- | --- |
| `lib.rs` | the crate root: the four modules `common`, `gcnii`, `gatii`, `graphgps` |
| `common/graph.rs` | `Graph`, the normalized adjacency in CSR form, and `normalize` |
| `common/features.rs` | `initial_matrix`: the raw node features X |
| `common/rng.rs` | `Rng` (xorshift) |
| `common/math.rs` | `softmax`, `cross_entropy`, `argmax`, `sgd_step`, `ALPHA`, `LAMBDA`, `beta` |
| `common/error.rs` | `Error` |
| `common/input.rs` | the argument groups of the passes: `Input` (parameters, graph, X), `Gradients`, `LinkTask`, `LinkGradients` |
| `common/layer.rs` | the kernels of the GCNII* layer, the pooling and the classification head (`ClsHead`), which GATII* and GraphGPS also run |
| `common/link.rs` | the link head (`LinkHead`), the cosine scorer, and the link loss on embeddings (`Workspace::link_grads` of each model uses it) |
| `common/enrich.rs` | the enrichment task: link examples between the concepts of a graph and an ontology (`example`: hides the grounding edges, positives and negatives) and `score_cross`; see [gcnii-enrich.md](gcnii-enrich.md) |
| `common/buf.rs`, `common/ffi.rs` | carving a work buffer; what the three C ABIs share |
| `gcnii/` | GCNII*: `dims.rs` (size and layout), `init.rs`, `propagate.rs` (`Â h` and its backward), `workspace.rs` (buffers and passes), `ffi.rs`, `tests.rs` |
| `gatii/` | GATII*: the same files plus `attention.rs` (the graph attention, forward and backward); its own tensors are the attention vectors (`Dims::att(l)`) and its own buffers the α weights of the kept layers and the attention scratch |
| `graphgps/` | GraphGPS: `dims.rs` (size, layout, `K`, `heads`, `ffn`), `rwse.rs`, `attention.rs` (global attention, row by row), `block.rs` (LayerNorm and FFN), `ops.rs` (dense kernels), plus the usual files; see [graphgps.md](graphgps.md) |

A change in `common/` changes all three models, so it stays small. The crate used to be called `gcnii-core` (`rust/sargo/gcnii-core`); it is `graph-core` since 0.262.0 and these pages keep their old file names.

Not in the crate, because it needs strings, files or the heap: node type names (sargo maps them to the indices `initial_matrix` takes), the weights file, batching and datasets, the per-user models, JSON, and the statistics of gradients (`rust/sargo/src/gcnii/`).

## Memory: everything is given by the caller

The crate keeps no state and allocates nothing. Every call works on buffers of the caller, plain `f32` slices (a Rust `Vec` or array, a static array, or a C buffer; 4-byte aligned):

- **Parameters**: one flat `&[f32]` of `Dims::params_len()` floats. The tensors are laid out one after the other in the order of the weights file: `w0`, `b0`, `w1` of layers 1..depth, `w2` of layers 1..depth, `wo`, `bo`, and then the tensors of the model: for GATII* the attention vectors `att` of layers 1..depth, for GraphGPS the RWSE MLP and the block of every layer. `Dims::w0()`, `b0()`, `w1(l)`, `w2(l)`, `wo()`, `bo()` give the range of each; `gatii::Dims::att(l)` and `graphgps::rwse_tensors` / `block_tensors` the ones of the model (`l` is 1-based). Each model has its own `Dims` (`in_features`, `hidden`, `depth`, `classes`; there is no field that picks the model). The **gradients** have the same layout.
- **The graph**: `Graph`, in CSR form with the **self loops**: `row_ptr[n + 1]`, `col[nnz]` (`u32`, each column once per row) and `val[nnz]` (Â = D^-1/2 (A+I) D^-1/2, symmetric). `normalize(row_ptr, col, val)` fills `val` from the structure. `Graph::new` checks the CSR.
- **X**: `[in_features][n]`, row-major (every tensor is `[features][nodes]`). `initial_matrix(degree, type_idx, types, x)` fills it: a row of ones, `ln(1 + degree)`, one row per known type, and an "unknown type" row; `in_features = 2 + types + 1`.
- **The work buffer**: one `&mut [f32]` of `workspace_len(&dims, n, nnz, training)` floats. `Workspace::new(dims, n, nnz, training, buf)` carves it up; the content does not matter. A workspace is for one graph size: for the next graph, make a new one from the same buffer (it only splits slices).

`training` decides how much memory a pass needs:

| | Layers kept | Floats (about) |
| --- | --- | --- |
| `training = false` (inference) | 3 H, 1 A, 1 α in rotation | `4 * hidden * n`, whatever the depth |
| `training = true` | every layer, for the backward pass, and the gradient buffers | `(3 * depth + 6) * hidden * n` |

(GATII* adds `nnz` floats per kept layer for the attention weights, and `5 * n` for the attention scratch. GraphGPS keeps more per layer for the block and the attention rows, and one softmax row of `n` floats; its attention never builds an `n × n` matrix, so the memory is `O(n * hidden)` and the time `O(n² * hidden)`; see `graphgps::workspace_len`.) For example `hidden` 16, `depth` 16 and 64 nodes need about 4 KB of work buffer for an inference, plus the parameters, about 35 KB. The parameters are `hidden * (in_features + 1) + 2 * depth * hidden^2 + classes * (hidden + 1)` floats (plus `2 * depth * hidden` for GATII*).

## Use from Rust

```rust
use graph_core::common::{graph::Graph, input::Input};
use graph_core::gcnii::{workspace_len, Dims, Workspace};   // or graph_core::gatii / graph_core::graphgps

let dims = Dims { in_features: 4, hidden: 16, depth: 16, classes: 3 };
// params: [f32; dims.params_len()], row_ptr / col / val: the CSR with the self loops, x: [f32; 4 * n]
let g = Graph::new(&row_ptr, &col, &val)?;
let mut buf = [0.0f32; 4096];                       // >= workspace_len(&dims, g.n, g.nnz(), false)
let mut ws = Workspace::new(dims, g.n, g.nnz(), false, &mut buf)?;
ws.forward(Input { params: &params, graph: g, x: &x })?;
let (logits, embedding) = (ws.logits(), ws.pooled());   // class logits, graph embedding
let nodes = ws.last_h();                                // node embeddings [hidden][n]
```

- `encode` runs the layers and the pooling without the head (the graph embedding); `forward` adds the head (the logits).
- **Training**: with a training workspace, `example_grads(input, label, scale, out)` (`input`: an `Input { params, graph, x }`; `out`: a `Gradients { params, probes }`, the gradients in the layout of the parameters and, optionally, the gradient probes) runs forward, softmax cross-entropy and backward, writes every gradient into `out.params` and returns the loss and whether the class was right. `scale` is `1 / batch size`, so the gradients of the examples of a batch add up. `sgd_step(params, grads, lr)` updates the parameters. `init_params(dims, rng, params)` of the model gives the initial weights.
- **Own head**: write the gradient of the last layer into `grad_h_mut()`, then call `backward_encoder` (it writes the gradients of `w0`, `b0`, `w1`, `w2` and the tensors of the model, and leaves `wo` and `bo`).
- **Link prediction**: `common::link::unit_columns`, `LinkHead::logit` / `probability` and `cosine` score a pair of nodes from the node embeddings (`last_h`); `Workspace::link_grads` trains the link head, and the encoder if asked. See [gcnii-link.md](gcnii-link.md).

Errors (`Error`): `Shape` (a slice has the wrong length, the CSR is not valid, the label is out of range), `Buffer` (the work buffer is shorter than `workspace_len`) and `Inference` (a backward pass on an inference workspace).

## Use from C

Every model exports three functions with plain pointers, named by the model: `gcnii_*` (`gcnii/ffi.rs`), `gatii_*` (`gatii/ffi.rs`) and `graphgps_*` (`graphgps/ffi.rs`). The structure `Dims` is `#[repr(C)]` and the same for all three: four `size_t`, in the order `in_features`, `hidden`, `depth`, `classes` (the function you call is what picks the model). The signatures below are the ones of GCNII*; for the others replace the prefix:

```c
size_t gcnii_workspace_len(const Dims *d, size_t n, size_t nnz, bool training);

// logits[classes] and embedding[hidden] are written; either may be NULL
int gcnii_forward(const Dims *d, const float *params,
                  const uint32_t *row_ptr, size_t n, const uint32_t *col, const float *val,
                  const float *x, float *work, size_t work_len, float *logits, float *embedding);

// `work` made for training; grads[params_len] and the loss are written
int gcnii_example_grads(const Dims *d, const float *params,
                        const uint32_t *row_ptr, size_t n, const uint32_t *col, const float *val,
                        const float *x, float *work, size_t work_len,
                        size_t label, float scale, float *grads, float *loss);
```

They return 0 on success, 1 for a bad shape, 2 when the work buffer is too short, 3 for a backward pass on an inference buffer. The pointers must be valid for the sizes given by `Dims`, `n`, `nnz` (`row_ptr[n]`) and `work_len`; nothing is kept between calls.

## Without an OS

What the crate needs from its environment: nothing but `core`. It links no `alloc` or `std` and no OS symbols; the only undefined symbols of its object code are `memcpy`/`memclr`, the soft-float helpers of the target (where there is no FPU) and `core`'s panic functions. It builds for `thumbv7em-none-eabihf` (Cortex-M4F) and `riscv32imac-unknown-none-elf`:

```
rustup target add thumbv7em-none-eabihf
cargo build -p graph-core --release --target thumbv7em-none-eabihf     # in rust/sargo
```

What the embedder provides:

- **A `#[panic_handler]`** (a `no_std` library cannot). Most entry points return an `Error` for bad input, but the free functions of `common/link.rs` and `common/features.rs` index their slices without checks and the C functions trust their pointers, so a wrong size can panic.
- **4-byte aligned `f32` buffers**, and `memcpy`/`memset` (every bare-metal toolchain has them).
- **Enough memory**: see the table above. A model of the default size (`hidden` 16, `depth` 16) is too big for the smallest microcontrollers; a smaller `hidden` or `depth` is trained with sargo (`sargo gcnii train --hidden --depth`) and its weights file is read by the embedder (the layout of the file: `rust/sargo/src/gcnii/weights.rs`).

Not verified: running on a real device or an emulator, and the speed and the code size there. The tests (`cargo test --workspace` in `rust/sargo`) run on the host: gradients against finite differences for the three models, inference and training buffers giving the same output, the error cases, and the C functions.

For the constraints, why they are there and a step by step guide to embedding it, see [gcnii-core-embedding.md](gcnii-core-embedding.md).

## How sargo uses it

`rust/sargo/src/gcnii/model.rs` is the `Vec` side of the crate (it picks the model from `ModelConfig::kind` and calls the matching module): it makes the CSR of a graph (`Graph::rows`), flattens the parameters, makes a work buffer of `workspace_len`, calls the core and gives the results back as `Vec`s (`GcniiStar::logits`, `embed`, `node_embeddings`, `example_grads`, `link_grads`, `sgd_step`). The weights file keeps the layout of the flat parameters, so a file trained by sargo can be loaded by an embedded program with the same `Dims`.

Metrics (counters, estimated FLOPs, time, gradient statistics; opt-in, never in a loop): see [metrics.md](metrics.md).
