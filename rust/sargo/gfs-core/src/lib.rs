//! gfs-core: minimal append-only journal format for a graph (nodes, edges, node attributes, embedding vectors, deletes, label updates).
//! `no_std`, no allocator, no dependencies. Format and limits: see `docs/gfs/format.md` and `docs/gfs/limitations.md`.
//!
//! Everything is little endian. A file is a sequence of *commits*; a commit is the blocks it adds, then the directory entries of only
//! those blocks, then a 16 byte footer that links to the previous commit. No directory is ever rewritten, so nothing is left behind:
//!
//! ```text
//! commit  = [block]* [dir entry (32 B)]* footer
//! block   = header (24 B) + count * stride bytes
//! footer  = "GFST" | entry_count u32 | prev_end u64      (prev_end = end offset of the previous commit, 0 for the first)
//! ```
//!
//! A reader needs only byte ranges: the last 16 bytes, then the entries of that commit, then (when needed) the previous commit's footer, and so on.
//! The core does no I/O itself: a local `&[u8]` (e.g. an image received into a RAM buffer) is a valid source.
//!
//! Journal semantics (newest wins): `Del` records tombstone a record of another kind, `SetLabel` records override a node label, and an
//! `Embeddings` block overrides the vectors of the same node ids in older blocks. Attribute rows are plain rows; the caller picks the latest.

#![no_std]
#[cfg(test)]
extern crate std;

pub const MAGIC_BLOCK: [u8; 4] = *b"GFSB";
pub const MAGIC_FOOTER: [u8; 4] = *b"GFST";
pub const VERSION: u8 = 1;
pub const HEADER_LEN: usize = 24;
pub const FOOTER_LEN: usize = 16;
/// Directory entry: block offset u64 + a copy of the block header.
pub const DIR_ENTRY_LEN: usize = 8 + HEADER_LEN;

pub const NODE_STRIDE: u32 = 4; // label u32; node id = record index
pub const EDGE_STRIDE: u32 = 12; // src u32, dst u32, label u32
pub const ATTR_STRIDE: u32 = 16; // node u32, key u32, value u64 (raw bits, meaning decided by the caller)
pub const DEL_STRIDE: u32 = 8; // kind u32, record index u32
pub const SETLABEL_STRIDE: u32 = 8; // node u32, label u32

/// Number of kinds + 1, for arrays indexed by `kind as usize`.
pub const KINDS: usize = 7;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Kind {
    Nodes = 1,
    Edges = 2,
    Attrs = 3,
    /// stride = dim * 4 (f32); record index = node id. A later block overrides the same ids of an earlier one.
    Embeddings = 4,
    /// tombstones: (kind, record index) of Nodes / Edges / Attrs / Embeddings
    Del = 5,
    /// node label updates: (node, label)
    SetLabel = 6,
}

impl Kind {
    pub fn from_u8(v: u8) -> Option<Kind> {
        match v {
            1 => Some(Kind::Nodes),
            2 => Some(Kind::Edges),
            3 => Some(Kind::Attrs),
            4 => Some(Kind::Embeddings),
            5 => Some(Kind::Del),
            6 => Some(Kind::SetLabel),
            _ => None,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// the source failed or is shorter than requested
    Read,
    BadMagic,
    BadVersion,
    BadKind,
    /// caller buffer too small / index outside every block / malformed commit chain
    Range,
    /// the record was tombstoned
    Deleted,
}

/// Anything that can fill `buf` from absolute byte offset `off`: a slice, a file, an S3 ranged GET.
/// Must fill `buf` completely or return an error.
pub trait ReadAt {
    fn read_at(&self, off: u64, buf: &mut [u8]) -> Result<(), Error>;
}

impl ReadAt for &[u8] {
    fn read_at(&self, off: u64, buf: &mut [u8]) -> Result<(), Error> {
        let start = usize::try_from(off).map_err(|_| Error::Read)?;
        let end = start.checked_add(buf.len()).ok_or(Error::Read)?;
        buf.copy_from_slice(self.get(start..end).ok_or(Error::Read)?);
        Ok(())
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Header {
    pub kind: Kind,
    /// index of the first record of this block within its kind
    pub first: u32,
    pub count: u32,
    pub stride: u32,
}

impl Header {
    pub fn payload_len(&self) -> u64 {
        self.count as u64 * self.stride as u64
    }

    pub fn encode(&self) -> [u8; HEADER_LEN] {
        let mut b = [0u8; HEADER_LEN];
        b[0..4].copy_from_slice(&MAGIC_BLOCK);
        b[4] = self.kind as u8;
        b[5] = VERSION;
        b[8..12].copy_from_slice(&self.first.to_le_bytes());
        b[12..16].copy_from_slice(&self.count.to_le_bytes());
        b[16..20].copy_from_slice(&self.stride.to_le_bytes());
        b
    }

    pub fn decode(b: &[u8; HEADER_LEN]) -> Result<Header, Error> {
        if b[0..4] != MAGIC_BLOCK {
            return Err(Error::BadMagic);
        }
        if b[5] != VERSION {
            return Err(Error::BadVersion);
        }
        Ok(Header {
            kind: Kind::from_u8(b[4]).ok_or(Error::BadKind)?,
            first: u32le(b, 8),
            count: u32le(b, 12),
            stride: u32le(b, 16),
        })
    }
}

/// One directory entry: where a block starts, and its header.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DirEntry {
    pub offset: u64,
    pub header: Header,
}

impl DirEntry {
    pub fn encode(&self) -> [u8; DIR_ENTRY_LEN] {
        let mut b = [0u8; DIR_ENTRY_LEN];
        b[0..8].copy_from_slice(&self.offset.to_le_bytes());
        b[8..].copy_from_slice(&self.header.encode());
        b
    }

    pub fn decode(b: &[u8; DIR_ENTRY_LEN]) -> Result<DirEntry, Error> {
        let mut h = [0u8; HEADER_LEN];
        h.copy_from_slice(&b[8..]);
        Ok(DirEntry { offset: u64le(b, 0), header: Header::decode(&h)? })
    }

    /// absolute offset of record `idx` (global index within the kind), if this block holds it
    pub fn record_offset(&self, idx: u32) -> Option<u64> {
        let h = &self.header;
        if idx < h.first || idx - h.first >= h.count {
            return None;
        }
        Some(self.offset + HEADER_LEN as u64 + (idx - h.first) as u64 * h.stride as u64)
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Footer {
    pub entry_count: u32,
    pub prev_end: u64,
}

impl Footer {
    pub fn encode(&self) -> [u8; FOOTER_LEN] {
        let mut b = [0u8; FOOTER_LEN];
        b[0..4].copy_from_slice(&MAGIC_FOOTER);
        b[4..8].copy_from_slice(&self.entry_count.to_le_bytes());
        b[8..16].copy_from_slice(&self.prev_end.to_le_bytes());
        b
    }

    pub fn decode(b: &[u8; FOOTER_LEN]) -> Result<Footer, Error> {
        if b[0..4] != MAGIC_FOOTER {
            return Err(Error::BadMagic);
        }
        Ok(Footer { entry_count: u32le(b, 4), prev_end: u64le(b, 8) })
    }
}

fn u32le(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

fn u64le(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3], b[at + 4], b[at + 5], b[at + 6], b[at + 7]])
}

/// Reader over a `ReadAt` source of known total length. Holds no buffers; every call is a few byte-range reads.
pub struct Reader<R: ReadAt> {
    src: R,
    end: u64,
}

impl<R: ReadAt> Reader<R> {
    /// 1 ranged read of the last 16 bytes (validated).
    pub fn open(src: R, len: u64) -> Result<Self, Error> {
        let r = Reader { src, end: len };
        r.footer(len)?;
        Ok(r)
    }

    fn footer(&self, end: u64) -> Result<Footer, Error> {
        let at = end.checked_sub(FOOTER_LEN as u64).ok_or(Error::Range)?;
        let mut b = [0u8; FOOTER_LEN];
        self.src.read_at(at, &mut b)?;
        Footer::decode(&b)
    }

    /// Visit every directory entry, newest first (last commit first, last entry of a commit first), until `f` returns `Some`.
    /// Cost: 1 read per commit + 1 per visited entry.
    pub fn walk<T>(&self, mut f: impl FnMut(DirEntry) -> Result<Option<T>, Error>) -> Result<Option<T>, Error> {
        let mut end = self.end;
        while end > 0 {
            let ft = self.footer(end)?;
            let entries_end = end - FOOTER_LEN as u64;
            let base = entries_end.checked_sub(ft.entry_count as u64 * DIR_ENTRY_LEN as u64).ok_or(Error::Range)?;
            for i in (0..ft.entry_count as u64).rev() {
                let mut b = [0u8; DIR_ENTRY_LEN];
                self.src.read_at(base + i * DIR_ENTRY_LEN as u64, &mut b)?;
                if let Some(v) = f(DirEntry::decode(&b)?)? {
                    return Ok(Some(v));
                }
            }
            if ft.prev_end >= end {
                return Err(Error::Range);
            }
            end = ft.prev_end;
        }
        Ok(None)
    }

    /// The newest block of `kind` holding record `idx`.
    pub fn locate(&self, kind: Kind, idx: u32) -> Result<DirEntry, Error> {
        self.walk(|e| Ok((e.header.kind == kind && e.record_offset(idx).is_some()).then_some(e)))?.ok_or(Error::Range)
    }

    /// Number of record indexes of `kind` (highest `first + count`). Walks the whole directory.
    pub fn len(&self, kind: Kind) -> Result<u32, Error> {
        let mut n = 0u32;
        self.walk::<()>(|e| {
            if e.header.kind == kind {
                n = n.max(e.header.first + e.header.count);
            }
            Ok(None)
        })?;
        Ok(n)
    }

    /// Raw record `idx` of `kind` (newest block wins; tombstones and label updates NOT applied). `buf` gets the first `stride` bytes; returns the stride.
    pub fn read_record(&self, kind: Kind, idx: u32, buf: &mut [u8]) -> Result<usize, Error> {
        let e = self.locate(kind, idx)?;
        let n = e.header.stride as usize;
        let off = e.record_offset(idx).ok_or(Error::Range)?;
        self.src.read_at(off, buf.get_mut(..n).ok_or(Error::Range)?)?;
        Ok(n)
    }

    /// Visit the records of `kind`, newest first, through a 256 B stack buffer, until `f` returns true. Returns whether it did.
    pub fn scan(&self, kind: Kind, mut f: impl FnMut(&[u8]) -> bool) -> Result<bool, Error> {
        let hit = self.walk(|e| {
            let stride = e.header.stride as usize;
            if e.header.kind != kind {
                return Ok(None);
            }
            if stride == 0 || stride > 256 {
                return Err(Error::Range);
            }
            let per = 256 / stride;
            let mut buf = [0u8; 256];
            let mut remaining = e.header.count as usize;
            while remaining > 0 {
                let n = per.min(remaining);
                let start = remaining - n;
                let off = e.offset + HEADER_LEN as u64 + (start * stride) as u64;
                self.src.read_at(off, &mut buf[..n * stride])?;
                for r in (0..n).rev() {
                    if f(&buf[r * stride..(r + 1) * stride]) {
                        return Ok(Some(()));
                    }
                }
                remaining = start;
            }
            Ok(None)
        })?;
        Ok(hit.is_some())
    }

    /// Was record `idx` of `kind` tombstoned? Scans every Del block.
    pub fn is_deleted(&self, kind: Kind, idx: u32) -> Result<bool, Error> {
        self.scan(Kind::Del, |r| u32le(r, 0) == kind as u32 && u32le(r, 4) == idx)
    }

    /// Latest SetLabel of `node`, if any. Scans every SetLabel block.
    pub fn label_override(&self, node: u32) -> Result<Option<u32>, Error> {
        let mut out = None;
        self.scan(Kind::SetLabel, |r| {
            if u32le(r, 0) == node {
                out = Some(u32le(r, 4));
                true
            } else {
                false
            }
        })?;
        Ok(out)
    }

    fn live(&self, kind: Kind, idx: u32) -> Result<(), Error> {
        if self.is_deleted(kind, idx)? {
            Err(Error::Deleted)
        } else {
            Ok(())
        }
    }

    /// Current label of a node (`Deleted` if tombstoned).
    pub fn node_label(&self, id: u32) -> Result<u32, Error> {
        self.live(Kind::Nodes, id)?;
        if let Some(l) = self.label_override(id)? {
            self.locate(Kind::Nodes, id)?;
            return Ok(l);
        }
        let mut b = [0u8; 4];
        self.read_record(Kind::Nodes, id, &mut b)?;
        Ok(u32le(&b, 0))
    }

    /// `(src, dst, label)`; `Deleted` if tombstoned. Endpoints are not checked.
    pub fn edge(&self, idx: u32) -> Result<(u32, u32, u32), Error> {
        self.live(Kind::Edges, idx)?;
        let mut b = [0u8; 12];
        self.read_record(Kind::Edges, idx, &mut b)?;
        Ok((u32le(&b, 0), u32le(&b, 4), u32le(&b, 8)))
    }

    /// `(node, key, value bits)`; `Deleted` if tombstoned.
    pub fn attr(&self, idx: u32) -> Result<(u32, u32, u64), Error> {
        self.live(Kind::Attrs, idx)?;
        let mut b = [0u8; 16];
        self.read_record(Kind::Attrs, idx, &mut b)?;
        Ok((u32le(&b, 0), u32le(&b, 4), u64le(&b, 8)))
    }

    /// Raw little endian f32 bytes of the newest embedding of node `id` into `buf` (>= dim*4). Returns the byte count.
    pub fn embedding_bytes(&self, id: u32, buf: &mut [u8]) -> Result<usize, Error> {
        self.live(Kind::Embeddings, id)?;
        self.read_record(Kind::Embeddings, id, buf)
    }
}

/// Decode little endian f32 bytes (as returned by `embedding_bytes`) into `out`; returns the number of floats written.
pub fn f32s_from_le(bytes: &[u8], out: &mut [f32]) -> usize {
    let n = core::cmp::min(bytes.len() / 4, out.len());
    for i in 0..n {
        out[i] = f32::from_le_bytes([bytes[4 * i], bytes[4 * i + 1], bytes[4 * i + 2], bytes[4 * i + 3]]);
    }
    n
}
