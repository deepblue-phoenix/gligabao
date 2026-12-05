//! sargo: a small model request router. See `router.rs` for the endpoints and README.md for usage.
//!
//! The package is a library (this file, so that other crates can build on it) and the `sargo` binary (`main.rs`).
//!
//! Layout:
//!   api.rs          the typed graph-model API (no JSON, no HTTP): `Gcnii`, the options' defaults
//!   main.rs         the binary: load the config, build the router, start the server
//!   config.rs       config.toml -> `Config` struct, passed to the parts that need it
//!   http_server.rs  HTTP server (std only) behind the `HttpServer` trait  <- swap the server here
//!   http_client.rs  outgoing HTTP calls to the providers                  <- swap the client here
//!   router.rs       request -> provider -> reply
//!   providers/      the providers
//!     mod.rs          the `Provider` trait
//!     anthropic.rs, openai.rs   one provider each (format translation, tool calling)
//!   gcnii/          the GCNII* graph classifier: inference and training (`sargo gcnii ...`, `POST /v1/gcnii/infer`)
//!   types.rs        the neutral request/response structs
//!   json_util.rs, error.rs     small helpers

pub mod api;
pub mod config;
pub mod error;
pub mod gcnii;
pub mod json_util;
pub mod types;

// The HTTP side (the server, the LLM providers and the router over both) is the default feature `server`; a library user of the graph models
// only (the Python binding) builds without it: `default-features = false`.
#[cfg(feature = "server")]
pub mod http_client;
#[cfg(feature = "server")]
pub mod http_server;
#[cfg(feature = "server")]
pub mod providers;
#[cfg(feature = "server")]
pub mod router;
