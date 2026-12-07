# gfs format v1

Little endian. A file is a sequence of **commits**; nothing is ever rewritten or left unused.

```
commit = [block]*  [dir entry, 32 B]*  footer(16 B)
```

- Block header (24 B): `"GFSB"`, kind u8, version u8, 2 reserved, `first` u32 (index of its first record within the kind), `count` u32, `stride` u32, 4 reserved. Payload = `count * stride` bytes.
- Dir entry (32 B): block offset u64 + copy of the block header. A commit lists only its own blocks.
- Footer (16 B): `"GFST"`, entry_count u32, prev_end u64 (end offset of the previous commit, 0 for the first). The entries sit right before the footer.

## Kinds

| kind | name | stride | record |
|---|---|---|---|
| 1 | Nodes | 4 | label u32 (node id = record index) |
| 2 | Edges | 12 | src, dst, label (u32 each) |
| 3 | Attrs | 16 | node u32, key u32, value u64 (raw bits) |
| 4 | Embeddings | dim*4 | f32 vector; record index = node id |
| 5 | Del | 8 | tombstone: kind u32, record index u32 |
| 6 | SetLabel | 8 | node u32, new label u32 |

## Journal semantics (newest wins)

- **Delete**: append a `Del` record. Readers return `Deleted` for that record. Deleting a node does not delete its edges/attrs.
- **Update node label**: append a `SetLabel` record; the latest one wins.
- **Update embedding**: append an `Embeddings` block with `first` <= an existing id; the newest block covering an id wins.
- **Update edge/attr**: delete + add a new one (attribute rows: the caller picks the latest row for a `(node,key)`).
- Record indexes are stable forever; they are never reused.

## Reading by byte range

`GET bytes=-16` gives the last footer; its entries are the range just before it; `prev_end` gives the previous footer, and so on (1 request for the footer, 1 for its entries, per commit visited). Then one range per record. Lookups walk newest to oldest and stop at the first hit.

## Managing the journal

- No directory rewrite and no dead bytes: the footer of every commit is live (it links the chain), and each commit adds exactly its blocks + 32 B per block + 16 B.
- Many small commits make lookups walk many footers. `gfs::compact(image)` rewrites a journal into one commit with one block per kind, folding in label/embedding updates and merging tombstones. Do it when the chain gets long; the result replaces the object.
