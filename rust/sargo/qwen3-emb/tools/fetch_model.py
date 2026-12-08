"""Downloads the pinned revision of Qwen/Qwen3-Embedding-0.6B into artifacts/Qwen3-Embedding-0.6B (idempotent). Not committed."""
from huggingface_hub import snapshot_download

from q3bin import DEFAULT_REVISION, MODEL_DIR, MODEL_REPO

if __name__ == "__main__":
    MODEL_DIR.parent.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(
        MODEL_REPO,
        revision=DEFAULT_REVISION,
        local_dir=MODEL_DIR,
        allow_patterns=["model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "generation_config.json"],
    )
    print(f"model {MODEL_REPO}@{DEFAULT_REVISION} in {path}")
