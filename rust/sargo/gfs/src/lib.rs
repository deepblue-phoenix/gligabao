//! gfs: the std crate used by sargo. Builds gfs files in memory (`Writer`), reads them via `gfs_core::Reader`, and compacts journals (`compact`).
//! Format: `docs/gfs/format.md`. Limits: `docs/gfs/limitations.md`.

pub use gfs_core::{self as core, Error, Kind, ReadAt, Reader};
use gfs_core::{DirEntry, Footer, Header, ATTR_STRIDE, DEL_STRIDE, EDGE_STRIDE, KINDS, NODE_STRIDE, SETLABEL_STRIDE};
use std::collections::BTreeSet;

/// Append-only writer. `add_*`/`delete`/`set_labels` append blocks to `buf`; `commit` appends the entries of those blocks plus a footer.
/// Resuming an existing image only appends. For S3: upload `bytes()[old_len..]` as the tail.
pub struct Writer {
    buf: Vec<u8>,
    pending: Vec<DirEntry>,
    last_end: u64,
    next: [u32; KINDS], // next record index per Kind (index = kind as usize)
}

impl Default for Writer {
    fn default() -> Self {
        Writer { buf: Vec::new(), pending: Vec::new(), last_end: 0, next: [0; KINDS] }
    }
}

impl Writer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Continue an existing committed image.
    pub fn resume(image: Vec<u8>) -> Result<Self, Error> {
        let r = Reader::open(image.as_slice(), image.len() as u64)?;
        let mut next = [0u32; KINDS];
        r.walk::<()>(|e| {
            let k = e.header.kind as usize;
            next[k] = next[k].max(e.header.first + e.header.count);
            Ok(None)
        })?;
        drop(r);
        Ok(Writer { last_end: image.len() as u64, buf: image, pending: Vec::new(), next })
    }

    fn block(&mut self, kind: Kind, first: u32, count: usize, stride: u32, payload: Vec<u8>) -> u32 {
        let header = Header { kind, first, count: count as u32, stride };
        self.pending.push(DirEntry { offset: self.buf.len() as u64, header });
        self.buf.extend_from_slice(&header.encode());
        self.buf.extend_from_slice(&payload);
        self.next[kind as usize] = self.next[kind as usize].max(first + count as u32);
        first
    }

    fn append(&mut self, kind: Kind, count: usize, stride: u32, payload: Vec<u8>) -> u32 {
        self.block(kind, self.next[kind as usize], count, stride, payload)
    }

    /// Returns the id of the first new node (ids are dense).
    pub fn add_nodes(&mut self, labels: &[u32]) -> u32 {
        let p = labels.iter().flat_map(|l| l.to_le_bytes()).collect();
        self.append(Kind::Nodes, labels.len(), NODE_STRIDE, p)
    }

    /// `(src, dst, label)`; returns the index of the first new edge.
    pub fn add_edges(&mut self, edges: &[(u32, u32, u32)]) -> u32 {
        let p = edges.iter().flat_map(|(s, d, l)| [s.to_le_bytes(), d.to_le_bytes(), l.to_le_bytes()].concat()).collect();
        self.append(Kind::Edges, edges.len(), EDGE_STRIDE, p)
    }

    /// `(node, key, value bits)`; returns the index of the first new attribute.
    pub fn add_attrs(&mut self, attrs: &[(u32, u32, u64)]) -> u32 {
        let p = attrs.iter().flat_map(|(n, k, v)| [n.to_le_bytes().to_vec(), k.to_le_bytes().to_vec(), v.to_le_bytes().to_vec()].concat()).collect();
        self.append(Kind::Attrs, attrs.len(), ATTR_STRIDE, p)
    }

    /// Vectors for nodes `first_node..`: `data.len()` must be a multiple of `dim`. `first_node` may be at most the next
    /// unembedded id (no gaps); lower values override the vectors of those nodes (update).
    pub fn add_embeddings(&mut self, first_node: u32, dim: u32, data: &[f32]) -> Result<(), Error> {
        if dim == 0 || data.len() % dim as usize != 0 || first_node > self.next[Kind::Embeddings as usize] {
            return Err(Error::Range);
        }
        let p = data.iter().flat_map(|f| f.to_le_bytes()).collect();
        self.block(Kind::Embeddings, first_node, data.len() / dim as usize, dim * 4, p);
        Ok(())
    }

    /// Tombstone `(kind, record index)` pairs; kind is Nodes, Edges, Attrs or Embeddings.
    pub fn delete(&mut self, targets: &[(Kind, u32)]) -> Result<(), Error> {
        if targets.iter().any(|(k, _)| !matches!(k, Kind::Nodes | Kind::Edges | Kind::Attrs | Kind::Embeddings)) {
            return Err(Error::BadKind);
        }
        let p = targets.iter().flat_map(|(k, i)| [(*k as u32).to_le_bytes(), i.to_le_bytes()].concat()).collect();
        self.append(Kind::Del, targets.len(), DEL_STRIDE, p);
        Ok(())
    }

    /// Update node labels: `(node, new label)`.
    pub fn set_labels(&mut self, updates: &[(u32, u32)]) {
        let p = updates.iter().flat_map(|(n, l)| [n.to_le_bytes(), l.to_le_bytes()].concat()).collect();
        self.append(Kind::SetLabel, updates.len(), SETLABEL_STRIDE, p);
    }

    /// Append the entries of the blocks added since the last commit and the footer. No-op if nothing is pending.
    pub fn commit(&mut self) {
        if self.pending.is_empty() {
            return;
        }
        let footer = Footer { entry_count: self.pending.len() as u32, prev_end: self.last_end };
        self.pending.drain(..).for_each(|e| self.buf.extend_from_slice(&e.encode()));
        self.buf.extend_from_slice(&footer.encode());
        self.last_end = self.buf.len() as u64;
    }

    pub fn bytes(&self) -> &[u8] {
        &self.buf
    }

    pub fn into_bytes(self) -> Vec<u8> {
        self.buf
    }
}

/// Rewrite a journal as a fresh image with one block per kind (embeddings: one per run of equal dim) and one commit.
/// Overrides are folded in (label updates, embedding updates) and duplicate tombstones merged. Record indexes are preserved
/// (edges refer to node ids), so deleted records keep their slot and stay tombstoned; this shrinks the journal, it does not renumber.
pub fn compact(image: &[u8]) -> Result<Vec<u8>, Error> {
    let r = Reader::open(image, image.len() as u64)?;
    let mut w = Writer::new();
    let rec = |kind: Kind, i: u32, n: usize| -> Result<Vec<u8>, Error> {
        let mut b = vec![0u8; n];
        r.read_record(kind, i, &mut b)?;
        Ok(b)
    };
    let u32at = |b: &[u8], at: usize| u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]);
    let u64at = |b: &[u8], at: usize| u64::from_le_bytes(b[at..at + 8].try_into().unwrap());

    let labels = (0..r.len(Kind::Nodes)?)
        .map(|i| Ok(r.label_override(i)?.unwrap_or(u32at(&rec(Kind::Nodes, i, 4)?, 0))))
        .collect::<Result<Vec<u32>, Error>>()?;
    if !labels.is_empty() {
        w.add_nodes(&labels);
    }
    let edges = (0..r.len(Kind::Edges)?)
        .map(|i| rec(Kind::Edges, i, 12).map(|b| (u32at(&b, 0), u32at(&b, 4), u32at(&b, 8))))
        .collect::<Result<Vec<_>, Error>>()?;
    if !edges.is_empty() {
        w.add_edges(&edges);
    }
    let attrs = (0..r.len(Kind::Attrs)?)
        .map(|i| rec(Kind::Attrs, i, 16).map(|b| (u32at(&b, 0), u32at(&b, 4), u64at(&b, 8))))
        .collect::<Result<Vec<_>, Error>>()?;
    if !attrs.is_empty() {
        w.add_attrs(&attrs);
    }

    // embeddings: runs of equal dim
    let mut run: Option<(u32, u32, Vec<f32>)> = None; // (first node, dim, data)
    for id in 0..r.len(Kind::Embeddings)? {
        let stride = r.locate(Kind::Embeddings, id)?.header.stride;
        let mut f = vec![0f32; stride as usize / 4];
        core::f32s_from_le(&rec(Kind::Embeddings, id, stride as usize)?, &mut f);
        run = match run.take() {
            Some((first, dim, mut data)) if dim == stride / 4 => {
                data.extend(f);
                Some((first, dim, data))
            }
            old => {
                if let Some((first, dim, data)) = old {
                    w.add_embeddings(first, dim, &data)?;
                }
                Some((id, stride / 4, f))
            }
        };
    }
    if let Some((first, dim, data)) = run {
        w.add_embeddings(first, dim, &data)?;
    }

    let mut dels = BTreeSet::new();
    r.scan(Kind::Del, |b| {
        dels.insert((u32at(b, 0), u32at(b, 4)));
        false
    })?;
    if !dels.is_empty() {
        let targets = dels.into_iter().map(|(k, i)| Ok((Kind::from_u8(k as u8).ok_or(Error::BadKind)?, i))).collect::<Result<Vec<_>, Error>>()?;
        w.delete(&targets)?;
    }
    w.commit();
    Ok(w.into_bytes())
}
