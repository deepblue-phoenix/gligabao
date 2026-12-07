use gfs::{compact, Error, Kind, Reader, Writer};

fn emb(r: &Reader<&[u8]>, id: u32) -> [f32; 2] {
    let mut b = [0u8; 8];
    r.embedding_bytes(id, &mut b).unwrap();
    let mut f = [0f32; 2];
    gfs::core::f32s_from_le(&b, &mut f);
    f
}

fn build() -> Vec<u8> {
    let mut w = Writer::new();
    w.add_nodes(&[10, 11, 12]);
    w.add_edges(&[(0, 1, 7), (1, 2, 8)]);
    w.add_attrs(&[(2, 5, 99)]);
    w.add_embeddings(0, 2, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    w.commit();
    w.add_nodes(&[13]);
    w.commit();
    // journal: updates and deletes
    w.set_labels(&[(1, 77)]);
    w.add_embeddings(1, 2, &[9.0, 9.5]).unwrap();
    w.delete(&[(Kind::Edges, 0), (Kind::Nodes, 2), (Kind::Nodes, 2)]).unwrap();
    w.commit();
    w.into_bytes()
}

fn check(img: &[u8]) {
    let r = Reader::open(img, img.len() as u64).unwrap();
    assert_eq!(r.node_label(0).unwrap(), 10);
    assert_eq!(r.node_label(1).unwrap(), 77);
    assert_eq!(r.node_label(3).unwrap(), 13);
    assert_eq!(r.node_label(2), Err(Error::Deleted));
    assert_eq!(r.edge(0), Err(Error::Deleted));
    assert_eq!(r.edge(1).unwrap(), (1, 2, 8));
    assert_eq!(r.attr(0).unwrap(), (2, 5, 99));
    assert_eq!(emb(&r, 0), [1.0, 2.0]);
    assert_eq!(emb(&r, 1), [9.0, 9.5]);
    assert_eq!(emb(&r, 2), [5.0, 6.0]);
    assert!(r.node_label(4).is_err());
}

#[test]
fn journal_semantics() {
    check(&build());
}

#[test]
fn compact_preserves_view_and_shrinks() {
    let img = build();
    let c = compact(&img).unwrap();
    assert!(c.len() < img.len());
    check(&c);
}

#[test]
fn no_dead_bytes_and_resume() {
    let mut w = Writer::new();
    w.add_nodes(&[1]);
    w.commit();
    let l1 = w.bytes().len();
    w.commit(); // nothing pending: no-op
    assert_eq!(w.bytes().len(), l1);
    w.add_nodes(&[2]);
    w.commit();
    // exactly: block (24+4) + one entry (32) + footer (16), nothing else
    assert_eq!(w.bytes().len() - l1, 28 + 32 + 16);

    let img = w.into_bytes();
    // an older commit boundary is still a valid image
    assert_eq!(Reader::open(&img[..l1], l1 as u64).unwrap().node_label(1), Err(Error::Range));
    let mut w2 = Writer::resume(img).unwrap();
    assert_eq!(w2.add_nodes(&[3]), 2);
    w2.commit();
    let b = w2.into_bytes();
    assert_eq!(Reader::open(b.as_slice(), b.len() as u64).unwrap().node_label(2).unwrap(), 3);
}
