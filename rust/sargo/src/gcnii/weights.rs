//! The weights file. The format is the one of the deepblue engine for `gcnii_star` (baby_thinker), so files
//! trained there load here and the other way round.
//!
//! All integers little-endian u32: the magic `GCN*` (4 bytes), the raw feature count (rows of X), classes,
//! hidden, depth; then the node type vocabulary: the number of types and, for each, its byte length and its
//! UTF-8 bytes; then all parameters as little-endian f32, in the order of `GcniiStar::params`.
//! The shape of the parameters is derived from the header.
//!
//! A model with a link head (`GcniiStar::link`) has the magic `GCNL` instead, and `hidden + 1` more f32 after the parameters (the head
//! weights, then its bias): the rest of the file is the same, so a `GCN*` file is still what deepblue writes and reads.
//!
//! A GATII* model (attention) has the magic `GAT*` (`GATL` with a link head): the same layout, and its parameters include the attention vectors
//! (`GcniiStar::params`, at the end), so the file is `depth * 2 * hidden` f32 longer than the GCNII* one.
//!
//! A GraphGPS model has the magic `GPS*` (`GPSL` with a link head): the same header, and its parameters (after the shared ones) are the RWSE
//! MLP and the block of every layer (`GcniiStar::param_names`).

use super::features::TypeVocab;
use super::math::Rng;
use super::model::{GcniiStar, ModelConfig};
use super::engine::Kind;
use std::fs;
use std::path::Path;

/// Never change it, or the weights files stop loading. (The vanilla GCNII of deepblue uses `GCN2`, not supported.)
pub const MAGIC: [u8; 4] = *b"GCN*";

/// The magic of a file that also holds a link head.
pub const MAGIC_LINK: [u8; 4] = *b"GCNL";

/// GATII* (attention) models: the same file with the attention vectors after the parameters; `GATL` also holds a link head.
pub const MAGIC_ATT: [u8; 4] = *b"GAT*";
pub const MAGIC_ATT_LINK: [u8; 4] = *b"GATL";

/// GraphGPS models: the same header, the RWSE MLP and the blocks after the shared parameters; `GPSL` also holds a link head.
pub const MAGIC_GPS: [u8; 4] = *b"GPS*";
pub const MAGIC_GPS_LINK: [u8; 4] = *b"GPSL";

/// The magic of a model: its kind, and whether it holds a link head.
fn magic_of(kind: Kind, link: bool) -> [u8; 4] {
    match (kind, link) {
        (Kind::Gcnii, false) => MAGIC,
        (Kind::Gcnii, true) => MAGIC_LINK,
        (Kind::Gatii, false) => MAGIC_ATT,
        (Kind::Gatii, true) => MAGIC_ATT_LINK,
        (Kind::GraphGps, false) => MAGIC_GPS,
        (Kind::GraphGps, true) => MAGIC_GPS_LINK,
    }
}

/// The kind of a model and whether it holds a link head, from the magic; None for a magic of no model.
fn kind_of(magic: [u8; 4]) -> Option<(Kind, bool)> {
    [Kind::Gcnii, Kind::Gatii, Kind::GraphGps]
        .into_iter()
        .flat_map(|kind| [false, true].map(|link| (kind, link)))
        .find(|&(kind, link)| magic_of(kind, link) == magic)
}

const HEADER_BYTES: usize = 20;

/// The file contents of the model.
pub fn encode(m: &GcniiStar) -> Vec<u8> {
    let ModelConfig {
        classes,
        hidden,
        depth,
        ..
    } = m.cfg;
    let header = [m.vocab.width(), classes, hidden, depth, m.vocab.types().len()]
        .into_iter()
        .flat_map(|v| (v as u32).to_le_bytes());
    let types = m.vocab.types().iter().flat_map(|t| {
        (t.len() as u32)
            .to_le_bytes()
            .into_iter()
            .chain(t.as_bytes().iter().copied())
    });
    let params = m
        .params
        .iter()
        .chain(m.link.iter())
        .flatten()
        .flat_map(|w| w.to_le_bytes());
    magic_of(m.cfg.kind, m.link.is_some())
        .into_iter()
        .chain(header)
        .chain(types)
        .chain(params)
        .collect()
}

pub fn save(m: &GcniiStar, path: &Path) -> Result<(), String> {
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        fs::create_dir_all(dir).map_err(|err| format!("{}: {err}", dir.display()))?;
    }
    fs::write(path, encode(m)).map_err(|err| format!("{}: {err}", path.display()))
}

pub fn load(path: &Path) -> Result<GcniiStar, String> {
    let bytes = fs::read(path).map_err(|err| format!("{}: {err}", path.display()))?;
    decode(&bytes).map_err(|err| format!("{}: {err}", path.display()))
}

/// Parses the contents of a weights file; the model size and the type vocabulary come from its header.
pub fn decode(bytes: &[u8]) -> Result<GcniiStar, String> {
    let (kind, has_link) = match bytes.get(..4).and_then(|m| kind_of([m[0], m[1], m[2], m[3]])) {
        Some(found) if bytes.len() >= HEADER_BYTES + 4 => found,
        _ => return Err("not a GCNII*/GATII*/GraphGPS weights file (magic GCN*, GCNL, GAT*, GATL, GPS* or GPSL)".to_string()),
    };
    let u32_at = |off: usize| -> Result<usize, String> {
        bytes
            .get(off..off + 4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize)
            .ok_or_else(|| "truncated header".to_string())
    };
    let cfg = ModelConfig {
        classes: u32_at(8)?,
        hidden: u32_at(12)?,
        depth: u32_at(16)?,
        kind,
    };
    if cfg.classes < 1 || cfg.hidden < 1 || cfg.depth < 1 {
        return Err(format!("bad header {cfg:?}"));
    }
    let type_count = u32_at(HEADER_BYTES)?;
    let (types, off) = (0..type_count).try_fold(
        (Vec::new(), HEADER_BYTES + 4),
        |(mut types, off), _| -> Result<(Vec<String>, usize), String> {
            let len = u32_at(off)?;
            let raw = bytes
                .get(off + 4..off + 4 + len)
                .ok_or("truncated type vocabulary")?;
            types.push(String::from_utf8(raw.to_vec()).map_err(|_| "type vocabulary is not UTF-8")?);
            Ok((types, off + 4 + len))
        },
    )?;
    let vocab = TypeVocab::new(types);
    if u32_at(4)? != vocab.width() {
        return Err(format!(
            "{} input features, but {} types need {}",
            u32_at(4)?,
            vocab.types().len(),
            vocab.width()
        ));
    }
    // a model only for the shapes; the values are overwritten
    let shaped = GcniiStar::new(cfg, vocab, &mut Rng::new(1));
    let link_len = if has_link { cfg.hidden + 1 } else { 0 };
    let want: usize = shaped.params.iter().map(|p| p.len() * 4).sum::<usize>() + link_len * 4;
    if bytes.len() - off != want {
        return Err(format!(
            "{} bytes of weights, the header {cfg:?} needs {want}",
            bytes.len() - off
        ));
    }
    let values: Vec<f32> = bytes[off..]
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let params = shaped
        .params
        .iter()
        .scan(0usize, |start, p| {
            let slice = values[*start..*start + p.len()].to_vec();
            *start += p.len();
            Some(slice)
        })
        .collect();
    let link = has_link.then(|| values[values.len() - link_len..].to_vec());
    Ok(GcniiStar { params, link, ..shaped })
}

#[cfg(test)]
mod tests {
    use super::super::model::tests::{setup, setup_with};
    use super::*;

    #[test]
    fn roundtrip_gives_the_same_outputs() {
        let (m, g, x) = setup();
        let back = decode(&encode(&m)).unwrap();
        assert_eq!(back.cfg, m.cfg);
        assert_eq!(back.vocab, m.vocab);
        assert_eq!(back.logits(&g, &x), m.logits(&g, &x));
    }

    #[test]
    fn a_link_head_roundtrips_and_a_plain_file_has_none() {
        let (m, g, x) = setup();
        assert!(decode(&encode(&m)).unwrap().link.is_none());
        assert_eq!(&encode(&m)[..4], b"GCN*");
        let with = m.with_new_link_head(&mut Rng::new(5));
        let bytes = encode(&with);
        assert_eq!(&bytes[..4], b"GCNL");
        let back = decode(&bytes).unwrap();
        assert_eq!(back.link, with.link);
        assert_eq!(back.logits(&g, &x), with.logits(&g, &x));
        assert!(decode(&bytes[..bytes.len() - 4]).is_err());
    }

    #[test]
    fn graphgps_roundtrips_with_its_own_magic() {
        let (m, g, x) = setup_with(Kind::GraphGps);
        let plain = encode(&m);
        assert_eq!(&plain[..4], b"GPS*");
        let back = decode(&plain).unwrap();
        assert_eq!(back.cfg, m.cfg);
        assert_eq!(back.logits(&g, &x), m.logits(&g, &x));
        let with = m.with_new_link_head(&mut Rng::new(5));
        let bytes = encode(&with);
        assert_eq!(&bytes[..4], b"GPSL");
        let back = decode(&bytes).unwrap();
        assert_eq!(back.cfg.kind, Kind::GraphGps);
        assert_eq!(back.link, with.link);
    }

    #[test]
    fn wrong_magic_and_truncation_are_errors() {
        let (m, _, _) = setup();
        let mut bytes = encode(&m);
        assert!(decode(&bytes[..bytes.len() - 4]).is_err());
        bytes[3] = b'2';
        assert!(decode(&bytes).is_err());
    }
}
