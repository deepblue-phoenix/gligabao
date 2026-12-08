//! Loads the Qwen3 tokenizer files (`vocab.json`, `merges.txt`, the added tokens of `tokenizer.json`) into the tables of
//! `qwen3_emb_core::tokenizer`, and a convenience `encode` that owns the buffers. No tokenization logic here.

use std::collections::HashMap;
use std::path::Path;

use qwen3_emb_core::tokenizer::{byte_to_unicode, encode, Merge, Special, Tables};
use qwen3_emb_core::EOS_ID;

/// `vocab.json` has the 151,643 base tokens; the added tokens (ids from `BASE_VOCAB`) come from `tokenizer.json`.
pub const BASE_VOCAB: usize = 151_643;

/// Owned tables; `encode` borrows them as `Tables`.
#[derive(Debug, Clone)]
pub struct Tokenizer {
    pub byte_ids: [u32; 256],
    /// Sorted by `(left, right)`.
    pub merges: Vec<Merge>,
    pub specials: Vec<(String, u32)>,
}

fn read(path: &Path) -> Result<String, String> {
    std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))
}

fn parse_vocab(json: &str) -> Result<HashMap<String, u32>, String> {
    let vocab: HashMap<String, u32> = serde_json::from_str(json).map_err(|e| format!("vocab.json: {e}"))?;
    if vocab.len() != BASE_VOCAB {
        return Err(format!("vocab.json has {} tokens, expected {BASE_VOCAB}", vocab.len()));
    }
    match vocab.values().copied().max() {
        Some(max) if max as usize == BASE_VOCAB - 1 => Ok(vocab),
        max => Err(format!("vocab.json ids are not 0..{BASE_VOCAB}: max id {max:?}")),
    }
}

/// One line `"<left> <right>"` of `merges.txt` into `(left id, right id, merged id)`.
fn parse_merge(vocab: &HashMap<String, u32>, line: &str) -> Result<(u32, u32, u32), String> {
    let id = |tok: &str| vocab.get(tok).copied().ok_or_else(|| format!("merges.txt: token {tok:?} is not in the vocabulary (line {line:?})"));
    let (left, right) = line.split_once(' ').ok_or_else(|| format!("merges.txt: bad line {line:?}"))?;
    Ok((id(left)?, id(right)?, id(&format!("{left}{right}"))?))
}

fn parse_merges(vocab: &HashMap<String, u32>, text: &str) -> Result<Vec<Merge>, String> {
    let mut merges = text
        .lines()
        .filter(|l| !l.is_empty() && !l.starts_with("#version"))
        .enumerate()
        .map(|(rank, line)| parse_merge(vocab, line).map(|(left, right, result)| Merge { left, right, rank: rank as u32, result }))
        .collect::<Result<Vec<_>, _>>()?;
    merges.sort_by_key(|m| (m.left, m.right, m.rank));
    // A pair listed twice: the first (lowest rank) wins, as in the reference implementation.
    merges.dedup_by_key(|m| (m.left, m.right));
    Ok(merges)
}

fn parse_specials(tokenizer_json: &str) -> Result<Vec<(String, u32)>, String> {
    let v: serde_json::Value = serde_json::from_str(tokenizer_json).map_err(|e| format!("tokenizer.json: {e}"))?;
    let added = v["added_tokens"].as_array().ok_or("tokenizer.json: no added_tokens")?;
    let specials = added
        .iter()
        .map(|t| match (t["content"].as_str(), t["id"].as_u64()) {
            (Some(content), Some(id)) => Ok((content.to_string(), id as u32)),
            _ => Err(format!("tokenizer.json: bad added token {t}")),
        })
        .collect::<Result<Vec<_>, _>>()?;
    match specials.iter().find(|(c, _)| c == "<|endoftext|>") {
        Some((_, id)) if *id == EOS_ID => Ok(specials),
        other => Err(format!("tokenizer.json: <|endoftext|> is {other:?}, expected id {EOS_ID}")),
    }
}

/// The id of each single byte: the vocab entry of its byte-level character.
fn byte_ids(vocab: &HashMap<String, u32>) -> Result<[u32; 256], String> {
    let ids = (0..=255u8)
        .map(|b| vocab.get(&byte_to_unicode(b).to_string()).copied().ok_or_else(|| format!("vocab.json: no token for byte {b}")))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(ids.try_into().expect("256 ids"))
}

/// Builds the tokenizer from the file contents (pure).
pub fn from_texts(vocab_json: &str,
    merges_txt: &str,
    tokenizer_json: &str) -> Result<Tokenizer, String> {

    let vocab = parse_vocab(vocab_json)?;
    Ok(Tokenizer {
        byte_ids: byte_ids(&vocab)?,
        merges: parse_merges(&vocab, merges_txt)?,
        specials: parse_specials(tokenizer_json)?,
    })
}

/// Loads `vocab.json`, `merges.txt` and `tokenizer.json` from the model directory.
pub fn load(dir: &Path) -> Result<Tokenizer, String> {
    from_texts(&read(&dir.join("vocab.json"))?,
        &read(&dir.join("merges.txt"))?,
        &read(&dir.join("tokenizer.json"))?)
}

impl Tokenizer {
    /// Token ids of `text` followed by `<|endoftext|>`.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        let specials: Vec<Special> = self.specials.iter().map(|(text, id)| Special { text, id: *id }).collect();
        let tables = Tables {
            byte_ids: &self.byte_ids,
            merges: &self.merges,
            specials: &specials,
        };
        // Never more tokens than bytes, plus the EOS.
        let mut out = vec![0u32; text.len() + 1];
        let mut scratch = vec![0u32; text.len()];
        let n = encode(&tables,
            text,
            &mut scratch,
            &mut out).map_err(|e| format!("tokenize: {e:?}"))?;
        out.truncate(n);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vocab(entries: &[(&str, u32)]) -> HashMap<String, u32> {
        entries.iter().map(|(k, v)| (k.to_string(), *v)).collect()
    }

    #[test]
    fn merges_become_sorted_id_triples_and_skip_duplicates() {
        let v = vocab(&[("a", 0), ("b", 1), ("c", 2), ("ab", 3), ("bc", 4), ("abc", 5)]);
        let merges = parse_merges(&v, "#version: 0.2\nb c\na b\nab c\na b\n").unwrap();
        let triples: Vec<_> = merges.iter().map(|m| (m.left, m.right, m.rank, m.result)).collect();
        assert_eq!(triples, [(0, 1, 1, 3), (1, 2, 0, 4), (3, 2, 2, 5)]);
    }

    #[test]
    fn unknown_merge_token_fails() {
        let v = vocab(&[("a", 0), ("b", 1)]);
        assert!(parse_merges(&v, "a b\n").unwrap_err().contains("\"ab\""));
    }

    #[test]
    fn specials_need_the_eos() {
        assert!(parse_specials(r#"{"added_tokens":[{"id":151644,"content":"<|im_start|>"}]}"#).is_err());
        let ok = parse_specials(r#"{"added_tokens":[{"id":151643,"content":"<|endoftext|>"}]}"#).unwrap();
        assert_eq!(ok, [("<|endoftext|>".to_string(), 151_643)]);
    }
}
