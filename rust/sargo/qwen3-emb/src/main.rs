//! CLI of the engine. `qwen3-emb quantize <model.safetensors> <out.bin>` (phase 1), `qwen3-emb tokenize <model dir> <text>` (phase 2).

use std::path::Path;
use std::process::ExitCode;

fn run(args: &[String]) -> Result<(), String> {
    match args {
        [cmd, input, output] if cmd == "quantize" => {
            let entries = qwen3_emb::q8file::quantize_file(Path::new(input), Path::new(output))?;
            let bytes: u64 = entries.iter().map(|e| e.nbytes).sum();
            eprintln!("wrote {output}: {} tensors, {:.1} MB of payload", entries.len(), bytes as f64 / 1e6);
            Ok(())
        }
        [cmd, dir, text] if cmd == "tokenize" => {
            let ids = qwen3_emb::tokenizer::load(Path::new(dir))?.encode(text)?;
            println!("{ids:?}");
            Ok(())
        }
        _ => Err("usage: qwen3-emb quantize <model.safetensors> <qwen3-emb-0.6b-q8.bin>\n       qwen3-emb tokenize <model dir> <text>".to_string()),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}
