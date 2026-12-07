# gfs v1 limitations (by design: absolute minimum)

- **Journal, not in-place.** Deletes and updates are appended records; space is only reclaimed by `gfs::compact`, which rewrites the whole image (offline, not itself append-only).
- **Compaction keeps ids.** Record indexes are stable (edges point at node ids), so compaction does not renumber: tombstoned records keep their slot and their bytes, and stay tombstoned. There is no way to physically drop a node.
- **Cost grows with the chain.** Every lookup walks commits newest to oldest (2 reads per commit + 1 per entry), and `is_deleted`, `label_override`, `len` scan Del/SetLabel blocks or the whole directory. Every read of a node/edge/attr/embedding checks tombstones by scanning all `Del` records (no index). Batch commits and compact.
- **Deleting a node does not cascade** to its edges, attributes or embedding. Edge endpoints are not validated.
- **Updates exist only for node labels and embeddings.** Edges and attributes are updated by delete + add; the "latest row for (node,key)" rule is the caller's.
- **Commit is required.** Blocks without a following `commit` are invisible and make the file unopenable (the tail must be a valid footer; no recovery scan).
- **Local use needs the whole image in memory.** A consumer without remote access must receive the image into a buffer and read it as a slice. Transfer (chunking, ordering, loss, integrity) is outside gfs-core; since there are no checksums, the transport must guarantee a complete, intact image. With no allocator the buffer size is fixed by the caller.
- **S3**: objects are immutable, so "append" means writing a new object (old bytes + tail) or multipart/copy tricks; reading by byte range works as is. No locking, a single writer is assumed.
- **No checksums**, no compression, no encryption. Corrupt data is not detected.
- **32 bit ids and counts**: at most 2^32 nodes, edges, attributes. Offsets are u64.
- **Fixed-size records only** (stride <= 256 B for scanned kinds). No strings or blobs: labels and attribute keys are u32 ids, attribute values are raw u64 bits (int, f64, or an id into an external dictionary the caller keeps). The dictionary is not stored in the file.
- **Nodes carry one label**; edges are directed, with one label, and may be duplicated.
- **No adjacency index.** "Edges of node X" and "attributes of node X" need a scan of the Edges/Attrs blocks.
- **Embeddings** are one vector per node id with no gaps when first written; dims may differ between blocks, not within one; f32 only, no quantization, no nearest neighbour index. Overriding a node with a different dim is allowed but the reader must know the dim.
- **Endianness**: little endian; `f32s_from_le` is portable, no zero-copy cast offered.
- **Single format version**; readers reject other versions.
