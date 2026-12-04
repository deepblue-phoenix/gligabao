# gcnii-core: GCNII* and GATII* without an OS

`rust/sargo/gcnii-core/` is the crate that holds **all the maths** of the [GCNII*](gcnii.md) and [GATII*](gatii.md) models. It is `#![no_std]`, never allocates, and has one dependency, `libm` (`expf`, `logf`, `sqrtf`, `cosf`, `log1pf`). The goal is to embed the model in environments with no operating system and no allocator (microcontrollers, firmware, kernels), from Rust or from C. [sargo](../../rust/sargo/README.md) uses this crate for everything the model computes, in inference and in training, so the embedded code and the server run the same code.

## What is in the crate

The crate has three parts. `common/` holds what both models share, `gcnii/` and `gatii/` hold what is particular to each. `Dims::attention` picks the model.

| File | Content |
| --- | --- |
| `lib.rs` | the crate root: the module layout and the re-exports (the public API) |
| `common/dims.rs` | `Dims` (model size, `Kind`, the layout of the shared tensors of the flat parameters) |
| `common/workspace.rs` | `Workspace` (forward, backward, `example_grads`, `backward_encoder`), `workspace_len`: the buffers, H0, the layers, the pooling, the head, and the layer loop, which calls the propagation of the model |
| `common/dispatch.rs` | the only file of `common/` that calls `gcnii/` or `gatii/`: the propagation of a layer and its backward, the extra tensors and the extra buffers of the model |
| `common/input.rs` | the argument groups of the passes: `Input` (parameters, graph, X), `Gradients`, `LinkTask`, `LinkGradients` |
| `common/math.rs` | `softmax`, `cross_entropy`, `argmax`, `sgd_step`, `ALPHA`, `LAMBDA`, `beta` |
| `common/error.rs` | `Error` |
| `common/graph.rs` | `Graph`, the normalized adjacency in CSR form, and `normalize` |
| `common/features.rs` | `initial_matrix`: the raw node features X |
| `common/rng.rs` | `Rng` (xorshift) |
| `common/init.rs` | `init_params` (the initial weights): the shared tensors, then the model's own (`gatii::init_attention`) |
| `common/link.rs` | the link head, the cosine scorer, and `Workspace::link_grads` (loss and gradients of the link head, and of the encoder) |
| `common/ffi.rs` | the C ABI: `gcnii_workspace_len`, `gcnii_forward`, `gcnii_example_grads` |
| `gcnii/mod.rs` | GCNII*: the propagation `Â h` and its backward; no tensors of its own |
| `gatii/mod.rs` | GATII*: the attention vectors (`gatii::att`), the α and scratch buffers (`gatii::buffers`), the propagation and its backward, the attention initialisation |
| `gatii/attention.rs` | the graph attention of GATII* (forward and backward), and `Attention`, the input of a layer's attention |
| `tests.rs` | the tests of both models (finite differences, buffers, errors, C ABI) |

Not in the crate, because it needs strings, files or the heap: node type names (sargo maps them to the indices `initial_matrix` takes), the weights file, batching and datasets, the per-user models, JSON, and the statistics of gradients (`rust/sargo/src/gcnii/`).

## Memory: everything is given by the caller

The crate keeps no state and allocates nothing. Every call works on buffers of the caller, plain `f32` slices (a Rust `Vec` or array, a static array, or a C buffer; 4-byte aligned):

- **Parameters**: one flat `&[f32]` of `Dims::params_len()` floats. The tensors are laid out one after the other in the order of the weights file: `w0`, `b0`, `w1` of layers 1..depth, `w2` of layers 1..depth, `wo`, `bo`, and for GATII* the attention vectors `att` of layers 1..depth. `Dims::w0()`, `b0()`, `w1(l)`, `w2(l)`, `wo()`, `bo()` give the range of each, and `gatii::att(&dims, l)` the one of GATII*'s attention vectors (`l` is 1-based). The **gradients** have the same layout.
- **The graph**: `Graph`, in CSR form with the **self loops**: `row_ptr[n + 1]`, `col[nnz]` (`u32`, each column once per row) and `val[nnz]` (Â = D^-1/2 (A+I) D^-1/2, symmetric). `normalize(row_ptr, col, val)` fills `val` from the structure. `Graph::new` checks the CSR.
- **X**: `[in_features][n]`, row-major (every tensor is `[features][nodes]`). `initial_matrix(degree, type_idx, types, x)` fills it: a row of ones, `ln(1 + degree)`, one row per known type, and an "unknown type" row; `in_features = 2 + types + 1`.
- **The work buffer**: one `&mut [f32]` of `workspace_len(&dims, n, nnz, training)` floats. `Workspace::new(dims, n, nnz, training, buf)` carves it up; the content does not matter. A workspace is for one graph size: for the next graph, make a new one from the same buffer (it only splits slices).

`training` decides how much memory a pass needs:

| | Layers kept | Floats (about) |
| --- | --- | --- |
| `training = false` (inference) | 3 H, 1 A, 1 α in rotation | `4 * hidden * n`, whatever the depth |
| `training = true` | every layer, for the backward pass, and the gradient buffers | `(3 * depth + 6) * hidden * n` |

(GATII* adds `nnz` floats per kept layer for the attention weights, and `5 * n` for the attention scratch.) For example `hidden` 16, `depth` 16 and 64 nodes need about 4 KB of work buffer for an inference, plus the parameters, about 35 KB. The parameters are `hidden * (in_features + 1) + 2 * depth * hidden^2 + classes * (hidden + 1)` floats (plus `2 * depth * hidden` for GATII*).

## Use from Rust

```rust
use gcnii_core::{workspace_len, Dims, Graph, Input, Workspace};

let dims = Dims { in_features: 4, hidden: 16, depth: 16, classes: 3, attention: false };
// params: [f32; dims.params_len()], row_ptr / col / val: the CSR with the self loops, x: [f32; 4 * n]
let g = Graph::new(&row_ptr, &col, &val)?;
let mut buf = [0.0f32; 4096];                       // >= workspace_len(&dims, g.n, g.nnz(), false)
let mut ws = Workspace::new(dims, g.n, g.nnz(), false, &mut buf)?;
ws.forward(Input { params: &params, graph: g, x: &x })?;
let (logits, embedding) = (ws.logits(), ws.pooled());   // class logits, graph embedding
let nodes = ws.last_h();                                // node embeddings [hidden][n]
```

- `encode` runs the layers and the pooling without the head (the graph embedding); `forward` adds the head (the logits).
- **Training**: with a training workspace, `example_grads(input, label, scale, out)` (`input`: an `Input { params, graph, x }`; `out`: a `Gradients { params, probes }`, the gradients in the layout of the parameters and, optionally, the gradient probes) runs forward, softmax cross-entropy and backward, writes every gradient into `out.params` and returns the loss and whether the class was right. `scale` is `1 / batch size`, so the gradients of the examples of a batch add up. `sgd_step(params, grads, lr)` updates the parameters. `init_params(dims, rng, params)` gives the initial weights.
- **Own head**: write the gradient of the last layer into `grad_h_mut()`, then call `backward_encoder` (it writes the gradients of `w0`, `b0`, `w1`, `w2` and `att`, and leaves `wo` and `bo`).
- **Link prediction**: `link::unit_columns`, `pair_logit`, `link_probability` and `cosine` score a pair of nodes from the node embeddings (`last_h`); `Workspace::link_grads` trains the link head, and the encoder if asked. See [gcnii-link.md](gcnii-link.md).

Errors (`Error`): `Shape` (a slice has the wrong length, the CSR is not valid, the label is out of range), `Buffer` (the work buffer is shorter than `workspace_len`) and `Inference` (a backward pass on an inference workspace).

## Use from C

`common/ffi.rs` exports three functions with plain pointers (the structure `Dims` is `#[repr(C)]`: four `size_t` and a `bool`, in the order `in_features`, `hidden`, `depth`, `classes`, `attention`):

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
cargo build -p gcnii-core --release --target thumbv7em-none-eabihf     # in rust/sargo
```

What the embedder provides:

- **A `#[panic_handler]`** (a `no_std` library cannot). Most entry points return an `Error` for bad input, but the free functions of `common/link.rs` and `common/features.rs` index their slices without checks and the C functions trust their pointers, so a wrong size can panic.
- **4-byte aligned `f32` buffers**, and `memcpy`/`memset` (every bare-metal toolchain has them).
- **Enough memory**: see the table above. A model of the default size (`hidden` 16, `depth` 16) is too big for the smallest microcontrollers; a smaller `hidden` or `depth` is trained with sargo (`sargo gcnii train --hidden --depth`) and its weights file is read by the embedder (the layout of the file: `rust/sargo/src/gcnii/weights.rs`).

Not verified: running on a real device or an emulator, and the speed and the code size there. The tests (`cargo test --workspace` in `rust/sargo`) run on the host: gradients against finite differences for GCNII* and GATII*, inference and training buffers giving the same output, the error cases, and the C functions.

For the constraints, why they are there and a step by step guide to embedding it, see [gcnii-core-embedding.md](gcnii-core-embedding.md).

## How sargo uses it

`rust/sargo/src/gcnii/model.rs` is the `Vec` side of the crate: it makes the CSR of a graph (`Graph::rows`), flattens the parameters, makes a work buffer of `workspace_len`, calls the core and gives the results back as `Vec`s (`GcniiStar::logits`, `embed`, `node_embeddings`, `example_grads`, `link_grads`, `sgd_step`). The weights file keeps the layout of the flat parameters, so a file trained by sargo can be loaded by an embedded program with the same `Dims`.
