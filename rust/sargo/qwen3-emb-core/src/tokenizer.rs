//! Byte-level BPE tokenizer of Qwen3 (`tokenizer.json`), `no_std`, no allocator: the tables are given by the caller, every
//! buffer is a caller slice. Pure functions.
//!
//! Pipeline: split the text on the special (added) tokens, split the rest with the pre-tokenizer (the GPT-4-style regex
//! of `tokenizer.json`, hand-written in [`piece_len`]), map each piece to its bytes, merge the bytes with BPE (lowest rank
//! first), append `<|endoftext|>`.
//!
//! The vocabulary needs no byte-to-Unicode mapping at run time: the tables hold the id of every single byte (`byte_ids`) and
//! every merge already as ids (`left`, `right` -> `result`). [`byte_to_unicode`] is for the loader, which reads the
//! `vocab.json` / `merges.txt` strings.
//!
//! Known limit: the `NFC` normalizer of `tokenizer.json` is not applied (it needs big tables); give NFC text.

use crate::unicode_tables::{LETTER_RANGES, NUMBER_RANGES};
use crate::EOS_ID;

/// One BPE merge: the pair `(left, right)` becomes `result`; `rank` is its line in `merges.txt` (lower merges first).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Merge {
    pub left: u32,
    pub right: u32,
    pub rank: u32,
    pub result: u32,
}

/// A special (added) token: this exact text is one token, whatever surrounds it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Special<'a> {
    pub text: &'a str,
    pub id: u32,
}

/// Everything `encode` needs. `merges` must be sorted by `(left, right)` with no duplicate pair.
#[derive(Clone, Copy, Debug)]
pub struct Tables<'a> {
    /// Token id of each single byte value (the vocab entry of its byte-level character).
    pub byte_ids: &'a [u32; 256],
    pub merges: &'a [Merge],
    pub specials: &'a [Special<'a>],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokError {
    /// `out` cannot hold the ids; `needed` is the size that would have been enough for this input.
    OutputFull { needed: usize },
    /// `scratch` is shorter than the longest piece (in bytes) that the pre-tokenizer produced.
    ScratchTooSmall { needed: usize },
    /// The `width` of `left_pad` is shorter than the sequence.
    WidthTooSmall { len: usize, width: usize },
    /// The output slices of `left_pad` do not have length `width`.
    BadOutputLen,
}

/// The printable character that GPT-2's byte-level BPE uses for byte `b` (printable Latin-1 bytes map to themselves, the
/// others to `U+0100 + k` in order).
pub fn byte_to_unicode(b: u8) -> char {
    let printable = (0x21..=0x7e).contains(&b) || (0xa1..=0xac).contains(&b) || b >= 0xae;
    if printable {
        return b as char;
    }
    // Number of non-printable bytes below `b`.
    let below = (b as u32) - count_printable_below(b);
    char::from_u32(0x100 + below).unwrap_or('\u{fffd}')
}

/// How many bytes of the printable range `lo..=up` are below `x`.
fn printable_below(x: u32, lo: u32, up: u32) -> u32 {
    x.clamp(lo, up + 1) - lo
}

fn count_printable_below(b: u8) -> u32 {
    let x = b as u32;
    printable_below(x, 0x21, 0x7e) + printable_below(x, 0xa1, 0xac) + printable_below(x, 0xae, 0xff)
}

/// Inverse of [`byte_to_unicode`].
pub fn unicode_to_byte(c: char) -> Option<u8> {
    (0..=255u8).find(|b| byte_to_unicode(*b) == c)
}

fn in_ranges(ranges: &[(u32, u32)], c: char) -> bool {
    let cp = c as u32;
    ranges
        .binary_search_by(|&(lo, hi)| {
            if hi < cp {
                core::cmp::Ordering::Less
            } else if lo > cp {
                core::cmp::Ordering::Greater
            } else {
                core::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

/// `\p{L}`
pub fn is_letter(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_alphabetic();
    }
    in_ranges(&LETTER_RANGES, c)
}

/// `\p{N}`
pub fn is_number(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_digit();
    }
    in_ranges(&NUMBER_RANGES, c)
}

/// `\s` (Unicode `White_Space`)
fn is_space(c: char) -> bool {
    c.is_whitespace()
}

fn is_newline(c: char) -> bool {
    c == '\r' || c == '\n'
}

/// Byte length of the longest prefix of `s` whose chars all satisfy `pred`.
fn run_len(s: &str, pred: impl Fn(char) -> bool) -> usize {
    s.char_indices().find(|&(_, c)| !pred(c)).map_or(s.len(), |(i, _)| i)
}

/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)`
fn contraction_len(s: &str) -> Option<usize> {
    let rest = s.strip_prefix('\'')?;
    ["s", "t", "re", "ve", "m", "ll", "d"]
        .iter()
        .find(|suffix| rest.len() >= suffix.len() && rest.as_bytes()[..suffix.len()].eq_ignore_ascii_case(suffix.as_bytes()))
        .map(|suffix| 1 + suffix.len())
}

/// `[^\r\n\p{L}\p{N}]?\p{L}+`
fn letters_len(s: &str) -> Option<usize> {
    let first = s.chars().next()?;
    let lead = if !is_letter(first) && !is_newline(first) && !is_number(first) { first.len_utf8() } else { 0 };
    match run_len(&s[lead..], is_letter) {
        0 => None,
        n => Some(lead + n),
    }
}

/// `\p{N}`
fn number_len(s: &str) -> Option<usize> {
    s.chars().next().filter(|c| is_number(*c)).map(char::len_utf8)
}

/// ` ?[^\s\p{L}\p{N}]+[\r\n]*`
fn punctuation_len(s: &str) -> Option<usize> {
    let lead = if s.starts_with(' ') { 1 } else { 0 };
    let body = run_len(&s[lead..], |c| !is_space(c) && !is_letter(c) && !is_number(c));
    if body == 0 {
        return None;
    }
    let end = lead + body;
    Some(end + run_len(&s[end..], is_newline))
}

/// `\s*[\r\n]+`: the whitespace run, up to and including its last newline char.
fn whitespace_newline_len(s: &str) -> Option<usize> {
    let run = &s[..run_len(s, is_space)];
    run.char_indices().rev().find(|&(_, c)| is_newline(c)).map(|(i, c)| i + c.len_utf8())
}

/// `\s+(?!\S)`: the whitespace run, without its last char when something that is not whitespace follows.
fn whitespace_not_before_text_len(s: &str) -> Option<usize> {
    let run = run_len(s, is_space);
    if run == 0 {
        None
    } else if run == s.len() {
        Some(run)
    } else {
        s[..run].char_indices().next_back().map(|(i, _)| i).filter(|i| *i > 0)
    }
}

/// `\s+`
fn whitespace_len(s: &str) -> Option<usize> {
    Some(run_len(s, is_space)).filter(|n| *n > 0)
}

/// Byte length of the first pre-token of the non-empty `s`: the first alternative of the Qwen3 pattern
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
/// that matches at the start of `s` (regex alternation order, greedy with backtracking as in the regex engine).
pub fn piece_len(s: &str) -> usize {
    contraction_len(s)
        .or_else(|| letters_len(s))
        .or_else(|| number_len(s))
        .or_else(|| punctuation_len(s))
        .or_else(|| whitespace_newline_len(s))
        .or_else(|| whitespace_not_before_text_len(s))
        .or_else(|| whitespace_len(s))
        .unwrap_or_else(|| s.chars().next().map_or(0, char::len_utf8))
}

/// The pre-tokens of `s`, in order.
pub fn pieces(s: &str) -> impl Iterator<Item = &str> {
    let mut rest = s;
    core::iter::from_fn(move || {
        if rest.is_empty() {
            return None;
        }
        let (piece, tail) = rest.split_at(piece_len(rest));
        rest = tail;
        Some(piece)
    })
}

/// The rank and result of merging the pair, if it is a merge.
fn find_merge(merges: &[Merge], left: u32, right: u32) -> Option<&Merge> {
    merges
        .binary_search_by_key(&(left, right), |m| (m.left, m.right))
        .ok()
        .map(|i| &merges[i])
}

/// BPE of the bytes of one piece. `symbols` holds the ids of the single bytes on entry (`n` of them); the merged ids are
/// left at the start of `symbols`, and their count is returned. Each round merges the lowest-rank pair, all its
/// occurrences from left to right (as the Hugging Face implementation does).
fn merge_symbols(merges: &[Merge], symbols: &mut [u32], n: usize) -> usize {
    let mut len = n;
    loop {
        let best = symbols[..len]
            .windows(2)
            .filter_map(|w| find_merge(merges, w[0], w[1]))
            .min_by_key(|m| m.rank)
            .copied();
        let Some(m) = best else { return len };
        let (mut read, mut write) = (0, 0);
        while read < len {
            let hit = read + 1 < len && symbols[read] == m.left && symbols[read + 1] == m.right;
            symbols[write] = if hit { m.result } else { symbols[read] };
            read += if hit { 2 } else { 1 };
            write += 1;
        }
        len = write;
    }
}

/// Tokenizes one pre-token, appending its ids to `out[at..]`; returns the new length.
fn encode_piece(tables: &Tables,
    piece: &str,
    scratch: &mut [u32],
    out: &mut [u32],
    at: usize) -> Result<usize, TokError> {

    let bytes = piece.as_bytes();
    if scratch.len() < bytes.len() {
        return Err(TokError::ScratchTooSmall { needed: bytes.len() });
    }
    scratch.iter_mut().zip(bytes).for_each(|(s, b)| *s = tables.byte_ids[*b as usize]);
    let n = merge_symbols(tables.merges, scratch, bytes.len());
    if out.len() < at + n {
        return Err(TokError::OutputFull { needed: at + n });
    }
    out[at..at + n].copy_from_slice(&scratch[..n]);
    Ok(at + n)
}

/// The earliest special token in `s` (the longest if several start at the same place): `(byte index, special)`.
fn find_special<'a>(specials: &[Special<'a>], s: &str) -> Option<(usize, Special<'a>)> {
    specials
        .iter()
        .filter_map(|sp| s.find(sp.text).map(|i| (i, *sp)))
        .min_by_key(|(i, sp)| (*i, core::cmp::Reverse(sp.text.len())))
}

/// Tokenizes `text` without any final `<|endoftext|>`; ids go to `out[at..]`, the new length is returned.
fn encode_text(tables: &Tables,
    text: &str,
    scratch: &mut [u32],
    out: &mut [u32],
    at: usize) -> Result<usize, TokError> {

    let Some((i, sp)) = find_special(tables.specials, text).filter(|(_, sp)| !sp.text.is_empty()) else {
        return pieces(text).try_fold(at, |at, p| encode_piece(tables, p, scratch, out, at));
    };
    let at = pieces(&text[..i]).try_fold(at, |at, p| encode_piece(tables, p, scratch, out, at))?;
    if out.len() <= at {
        return Err(TokError::OutputFull { needed: at + 1 });
    }
    out[at] = sp.id;
    encode_text(tables, &text[i + sp.text.len()..], scratch, out, at + 1)
}

/// Token ids of `text` followed by `<|endoftext|>` (what the model takes), written to `out`; returns how many.
/// `scratch` must be at least as long as the longest pre-token in bytes (a `text.len()` slice always is enough).
pub fn encode(tables: &Tables,
    text: &str,
    scratch: &mut [u32],
    out: &mut [u32]) -> Result<usize, TokError> {

    let n = encode_text(tables, text, scratch, out, 0)?;
    if out.len() <= n {
        return Err(TokError::OutputFull { needed: n + 1 });
    }
    out[n] = EOS_ID;
    Ok(n + 1)
}

/// Left-pads `ids` to `width` for a batch: `out_ids` gets the pad ids first, then `ids`; `out_mask` is 0 on the padding and
/// 1 on the real tokens. Both outputs must have length `width`.
pub fn left_pad(ids: &[u32],
    width: usize,
    pad_id: u32,
    out_ids: &mut [u32],
    out_mask: &mut [u8]) -> Result<(), TokError> {

    if out_ids.len() != width || out_mask.len() != width {
        return Err(TokError::BadOutputLen);
    }
    if ids.len() > width {
        return Err(TokError::WidthTooSmall { len: ids.len(), width });
    }
    let pad = width - ids.len();
    out_ids[..pad].fill(pad_id);
    out_mask[..pad].fill(0);
    out_ids[pad..].copy_from_slice(ids);
    out_mask[pad..].fill(1);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::vec::Vec;

    fn split(s: &str) -> Vec<&str> {
        pieces(s).collect()
    }

    #[test]
    fn byte_table_matches_gpt2() {
        assert_eq!(byte_to_unicode(b'A'), 'A');
        assert_eq!(byte_to_unicode(b' '), 'Ġ');
        assert_eq!(byte_to_unicode(b'\n'), 'Ċ');
        assert_eq!(byte_to_unicode(0), 'Ā');
        assert_eq!(byte_to_unicode(0x7f), 'ġ');
        assert_eq!(byte_to_unicode(0xa0), 'ł');
        assert_eq!(byte_to_unicode(0xad), 'Ń');
        let all: Vec<char> = (0..=255u8).map(byte_to_unicode).collect();
        assert!((0..=255u8).all(|b| unicode_to_byte(byte_to_unicode(b)) == Some(b)));
        assert_eq!(all.iter().collect::<std::collections::BTreeSet<_>>().len(), 256);
    }

    #[test]
    fn unicode_classes() {
        assert!(is_letter('a') && is_letter('Ж') && is_letter('λ') && is_letter('日') && is_letter('ह'));
        assert!(!is_letter('1') && !is_letter(' ') && !is_letter('\u{93f}') && !is_letter('🌍'));
        assert!(is_number('7') && is_number('٣') && is_number('½') && !is_number('a'));
    }

    #[test]
    fn splits_words_numbers_punctuation() {
        assert_eq!(split("Hello world"), ["Hello", " world"]);
        assert_eq!(split("I'm sure you'LL see"), ["I", "'m", " sure", " you", "'LL", " see"]);
        assert_eq!(split("x=12345"), ["x", "=", "1", "2", "3", "4", "5"]);
        assert_eq!(split("a,b"), ["a", ",b"]);
        assert_eq!(split("Hi!!?\n\nok"), ["Hi", "!!?\n\n", "ok"]);
        assert_eq!(split("(foo)"), ["(foo", ")"]);
        assert_eq!(split("a 🌍!"), ["a", " 🌍!"]);
    }

    #[test]
    fn splits_whitespace() {
        assert_eq!(split("a  b"), ["a", " ", " b"]);
        assert_eq!(split("a   "), ["a", "   "]);
        assert_eq!(split("a \n b"), ["a", " \n", " b"]);
        assert_eq!(split("a\r\n\r\nb"), ["a", "\r\n\r\n", "b"]);
        assert_eq!(split("a\n  \n  b"), ["a", "\n  \n", " ", " b"]);
        assert_eq!(split("\tb"), ["\tb"]);
        assert_eq!(split(" "), [" "]);
        assert_eq!(split("a \u{3000}b"), ["a", " ", "\u{3000}b"]);
        assert_eq!(split(""), Vec::<&str>::new());
    }

    #[test]
    fn splitter_covers_the_whole_text() {
        let s = "Привет, мир! 你好 \t\r\n  12 ½ 'S x_y é\u{301} 🇷🇸  ";
        assert_eq!(split(s).concat(), s);
    }

    // Tiny vocabulary: ids 0..255 are the bytes, then the merges.
    fn byte_ids() -> [u32; 256] {
        core::array::from_fn(|i| i as u32)
    }

    fn merge(left: u32, right: u32, rank: u32, result: u32) -> Merge {
        Merge { left, right, rank, result }
    }

    #[test]
    fn bpe_merges_lowest_rank_first() {
        let (a, b, c) = (b'a' as u32, b'b' as u32, b'c' as u32);
        // rank 0: b+c -> 300; rank 1: a+b -> 301; rank 2: a+300 -> 302 (never reachable after ab merged first? it is: bc wins).
        let mut merges = [merge(b, c, 0, 300), merge(a, b, 1, 301), merge(a, 300, 2, 302)];
        merges.sort_by_key(|m| (m.left, m.right));
        let mut sym = [a, b, c];
        let n = merge_symbols(&merges, &mut sym, 3);
        assert_eq!(&sym[..n], &[302]);
        let mut sym = [a, b, b, c];
        let n = merge_symbols(&merges, &mut sym, 4);
        assert_eq!(&sym[..n], &[301, 300]);
    }

    #[test]
    fn bpe_merges_overlapping_pairs_left_to_right() {
        let a = b'a' as u32;
        let merges = [merge(a, a, 0, 300)];
        let mut sym = [a, a, a];
        assert_eq!(merge_symbols(&merges, &mut sym, 3), 2);
        assert_eq!(&sym[..2], &[300, a]);
    }

    #[test]
    fn encode_appends_eos_and_handles_specials() {
        let ids = byte_ids();
        let merges = [merge(b'h' as u32, b'i' as u32, 0, 300)];
        let specials = [Special { text: "<|x|>", id: 151_650 }];
        let t = Tables { byte_ids: &ids, merges: &merges, specials: &specials };
        let (mut scratch, mut out) = ([0u32; 32], [0u32; 32]);
        let n = encode(&t, "hi<|x|>hi!", &mut scratch, &mut out).unwrap();
        assert_eq!(&out[..n], &[300, 151_650, 300, b'!' as u32, EOS_ID]);
        assert_eq!(encode(&t, "", &mut scratch, &mut out), Ok(1));
        assert_eq!(out[0], EOS_ID);
    }

    #[test]
    fn encode_reports_small_buffers() {
        let ids = byte_ids();
        let t = Tables { byte_ids: &ids, merges: &[], specials: &[] };
        let mut out = [0u32; 3];
        assert_eq!(encode(&t, "abcd", &mut [0u32; 8], &mut out), Err(TokError::OutputFull { needed: 4 }));
        assert_eq!(encode(&t, "abcd", &mut [0u32; 2], &mut [0u32; 8]), Err(TokError::ScratchTooSmall { needed: 4 }));
    }

    #[test]
    fn left_pad_pads_in_front() {
        let (mut ids, mut mask) = ([9u32; 5], [9u8; 5]);
        left_pad(&[1, 2, 3], 5, 7, &mut ids, &mut mask).unwrap();
        assert_eq!((ids, mask), ([7, 7, 1, 2, 3], [0, 0, 1, 1, 1]));
        assert_eq!(left_pad(&[1, 2, 3], 2, 7, &mut ids[..2], &mut mask[..2]), Err(TokError::WidthTooSmall { len: 3, width: 2 }));
        assert_eq!(left_pad(&[1], 5, 7, &mut ids[..2], &mut mask), Err(TokError::BadOutputLen));
    }
}
