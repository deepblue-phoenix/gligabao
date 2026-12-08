//! Phase 2 gate: the Rust tokenizer must give token ids bit-exact equal to `oracle.bin` (made by the Hugging Face
//! tokenizer) for every case: the 4 canonical inputs (`cases`) and the token-only cases (`token_cases`).
//!
//! Needs the artifacts (`./run_qwen3_container.sh fetch`, `oracle`), so it is `#[ignore]`d in a plain `cargo test`.
//! Run: `./run_qwen3_container.sh gate 2` (or `cargo test --release -p qwen3-emb --test tokenizer_gate -- --ignored`).

use std::path::PathBuf;

use qwen3_emb::container::Container;

fn artifacts() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("artifacts")
}

/// `(tensor name, case name, text)` of every case in the oracle.
fn all_cases(oracle: &Container) -> Vec<(String, String, String)> {
    let list = |key: &str, prefix: &str| -> Vec<(String, String, String)> {
        oracle.meta[key]
            .as_array()
            .map(|cs| cs.iter().enumerate().map(|(i, c)| (format!("{prefix}{i}.token_ids"), c["name"].as_str().unwrap().to_string(), c["text"].as_str().unwrap().to_string())).collect())
            .unwrap_or_default()
    };
    [list("cases", "case"), list("token_cases", "tok")].concat()
}

#[test]
#[ignore = "needs artifacts/oracle.bin and the model directory"]
fn token_ids_match_the_oracle_bit_exact() {
    let bytes = std::fs::read(artifacts().join("oracle.bin")).expect("artifacts/oracle.bin (run: ./run_qwen3_container.sh oracle)");
    let oracle = Container::parse(&bytes, b"QW3ORACL").unwrap();
    let tokenizer = qwen3_emb::tokenizer::load(&artifacts().join("Qwen3-Embedding-0.6B")).unwrap();
    let cases = all_cases(&oracle);
    assert!(oracle.meta["token_cases"].as_array().is_some_and(|c| c.len() >= 15), "oracle.bin has no token cases (run: ./run_qwen3_container.sh oracle tokens)");

    let failures: Vec<String> = cases
        .iter()
        .filter_map(|(tensor, name, text)| {
            let want = oracle.tensor_u32(tensor).unwrap();
            let got = tokenizer.encode(text).unwrap();
            let first_diff = want.iter().zip(&got).position(|(a, b)| a != b);
            (want != got).then(|| format!("{name}: {} ids expected, {} got, first difference at {first_diff:?}", want.len(), got.len()))
        })
        .collect();
    let total: usize = cases.len();
    println!("tokenizer gate: {}/{total} cases bit-exact", total - failures.len());
    assert!(failures.is_empty(), "token ids differ:\n{}", failures.join("\n"));
}
