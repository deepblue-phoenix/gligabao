#!/usr/bin/env python3
"""Generates report.svg (gfs binary layout and API diagrams). Run: python3 make_report.py"""
from xml.sax.saxutils import escape

W = 1200
H_, E_, F_ = 24, 32, 16  # header, dir entry, footer bytes
COL = dict(nodes="#4f8fd8", edges="#5cb85c", attrs="#f0a030", emb="#9b6bd3", dele="#e05555",
           setl="#27a9a0", entry="#a8a8a8", footer="#333333", hdr="#f2d85a", free="#eeeeee", bad="#ffffff")
KSTRIDE = dict(nodes=4, edges=12, attrs=16, dele=8, setl=8)
out = []


def t(x, y, s, size=12, anchor="start", fill="#222", weight="normal", fam="sans-serif", rot=None):
    r = f' transform="rotate({rot} {x} {y})"' if rot else ""
    out.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" fill="{fill}" font-weight="{weight}" font-family="{fam}"{r}>{escape(str(s))}</text>')


def rect(x, y, w, h, fill, stroke="#222", sw=1, op=1, extra=""):
    out.append(f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="{h}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" opacity="{op}" {extra}/>')


def line(x1, y1, x2, y2, c="#222", sw=1, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    out.append(f'<line x1="{x1:.2f}" y1="{y1}" x2="{x2:.2f}" y2="{y2}" stroke="{c}" stroke-width="{sw}"{d}/>')


def title(y, s, sub=None):
    t(30, y, s, 20, weight="bold")
    if sub:
        for i, l in enumerate(sub if isinstance(sub, list) else [sub]):
            t(30, y + 20 + 16 * i, l, 12, fill="#555")
    return y + 20 + 16 * (len(sub) if isinstance(sub, list) else (1 if sub else 0)) + 14


# ---- segments ------------------------------------------------------------
def block(kind, count, stride, name=None):
    return dict(kind=kind, size=H_ + count * stride, hdr=H_, label=name or f"{kind}×{count}")


def entries(n):
    return dict(kind="entry", size=E_ * n, hdr=0, label=f"{n} entr{'y' if n == 1 else 'ies'}")


def footer(lbl="ftr"):
    return dict(kind="footer", size=F_, hdr=0, label=lbl)


def row(x, y, scale, segs, start=0, old_until=0, h=34, ticks=True, labels=True, tickfmt=str, tick_every=1):
    """segs drawn left to right at `scale` px per byte. Bytes below `old_until` are drawn faded (unchanged)."""
    off = start
    cx = x
    last_tick = -1000
    for i, s in enumerate(segs):
        w = s["size"] * scale
        faded = off + s["size"] <= old_until
        op = 0.38 if faded else 1
        if s.get("hatch"):
            rect(cx, y, w, h, "url(#hatch)", "#b00", 1.5)
        else:
            rect(cx, y, w, h, COL[s["kind"]], "#222", 1, op)
            if s["hdr"]:
                hw = s["hdr"] * scale
                rect(cx, y, hw, h, COL["hdr"], "#222", 1, op)
                if hw > 14:
                    t(cx + hw / 2, y + h / 2 + 4, "H", 11, "middle", weight="bold")
        if labels and s.get("label") and w >= len(s["label"]) * 5.2:
            t(cx + w / 2, y - 5, s["label"], 10, "middle", fill="#333")
        if ticks and cx - last_tick >= 28:
            line(cx, y + h, cx, y + h + 5, "#555")
            t(cx, y + h + 16, tickfmt(off), 9, "middle", fill="#444")
            last_tick = cx
        off += s["size"]
        cx += w
    if ticks and cx - last_tick >= 28:
        line(cx, y + h, cx, y + h + 5, "#555")
        t(cx, y + h + 16, tickfmt(off), 9, "middle", fill="#444")
    return cx


def arrow_back(xfrom, xto, y, depth, c="#b00", label=None):
    out.append(f'<path d="M {xfrom:.1f} {y} V {y + depth} H {xto:.1f} V {y + 2}" fill="none" stroke="{c}" stroke-width="1.3" marker-end="url(#ar)"/>')
    if label:
        t((xfrom + xto) / 2, y + depth - 3, label, 9, "middle", fill=c)


def legend(x, y):
    items = [("block header (24 B)", "hdr"), ("nodes", "nodes"), ("edges", "edges"), ("attrs", "attrs"), ("embeddings", "emb"),
             ("del (tombstones)", "dele"), ("setlabel", "setl"), ("dir entry (32 B)", "entry"), ("footer (16 B)", "footer")]
    cx = x
    for n, k in items:
        rect(cx, y, 14, 14, COL[k])
        t(cx + 19, y + 11, n, 11)
        cx += 28 + len(n) * 6.3
    return y + 28


def fieldmap(x, y, scale, fields, h=40, start=0):
    """fields: (name, nbytes, color). Shows byte offsets."""
    off = start
    cx = x
    for n, nb, c in fields:
        w = nb * scale
        rect(cx, y, w, h, c)
        t(cx + w / 2, y + h / 2 + 4, n, 11, "middle", fill="#fff" if c in (COL["footer"],) else "#111")
        t(cx + 2, y + h + 13, off, 9, fill="#444")
        off += nb
        cx += w
    t(cx, y + h + 13, off, 9, "end", fill="#444")
    return cx


# ---- build ----------------------------------------------------------------
y = 40
t(30, y, "gfs: binary layout and API walkthrough", 28, weight="bold")
t(30, y + 22, "Append-only journal block format (gfs-core) + writer/reader/compact (gfs). All offsets are bytes, little endian.", 13, fill="#555")
y += 58
y = legend(30, y)

# 1 ------------------------------------------------------------------------
y += 16
y = title(y, "1. File structure: commits chained by footers",
          ["A file is a sequence of commits. A commit = the blocks it appends, then the directory entries of only those blocks, then a 16 B footer.",
           "The footer's prev_end points at the end of the previous commit, so the last 16 bytes of the file are always the entry point (one ranged GET bytes=-16)."])
x0 = 30
sc = 2.0
row(x0, y + 22, sc, [block("nodes", 3, 4, "nodes×3"), block("edges", 2, 12, "edges×2"), block("emb", 3, 8, "emb×3 (dim 2)"), entries(3), footer("ftr#1"),
                     block("nodes", 1, 4, "nodes×1"), entries(1), footer("ftr#2")], old_until=0)
arrow_back(x0 + (320 - 8) * sc, x0 + 244 * sc, y + 22 + 34 + 24, 26, label="prev_end=244")
t(x0, y + 22 + 34 + 70, "commit #1: bytes 0..244 (prev_end = 0: none)", 11, fill="#444")
t(x0 + 244 * sc + 20, y + 22 + 34 + 70, "commit #2: bytes 244..320, footer says prev_end = 244", 11, fill="#444")
t(x0, y + 22 + 34 + 90, "Drawn to scale: 2 px per byte. Every byte is live: there is no rewritten directory and no stale trailer anywhere in the file.", 11, fill="#444")
y += 180

# 2 ------------------------------------------------------------------------
y = title(y, "2. Byte-level structures",
          "Widths proportional to bytes (offset numbers below each field).")
t(30, y + 10, "Block header: 24 B", 13, weight="bold")
hdr_f = [("magic 'GFSB'", 4, COL["hdr"]), ("kind", 1, "#f7e98e"), ("ver", 1, "#f7e98e"), ("rsvd", 2, "#ddd"), ("first u32", 4, COL["hdr"]),
         ("count u32", 4, COL["hdr"]), ("stride u32", 4, COL["hdr"]), ("reserved", 4, "#ddd")]
fieldmap(30, y + 20, 45, hdr_f)
y += 90
t(30, y + 10, "Directory entry: 32 B  (block offset u64 + copy of the block header)", 13, weight="bold")
fieldmap(30, y + 20, 34, [("block offset u64", 8, COL["entry"])] + [(n.split(" ")[0] if n.startswith("magic") else n, nb, c) for n, nb, c in hdr_f])
y += 90
t(30, y + 10, "Footer: 16 B  (last 16 bytes of every commit, and of the file)", 13, weight="bold")
fieldmap(30, y + 20, 45, [("magic 'GFST'", 4, COL["footer"]), ("entry_count u32", 4, "#666"), ("prev_end u64 (0 = first commit)", 8, "#888")])
y += 90
t(30, y + 10, "Record layouts (payload of a block = count × stride bytes, no per-record header)", 13, weight="bold")
y += 22
recs = [
    ("Nodes (stride 4):  id = record index", [("label u32", 4, COL["nodes"])]),
    ("Edges (stride 12)", [("src u32", 4, COL["edges"]), ("dst u32", 4, "#7cc87c"), ("label u32", 4, COL["edges"])]),
    ("Attrs (stride 16)", [("node u32", 4, COL["attrs"]), ("key u32", 4, "#f5bd68"), ("value u64 (raw bits)", 8, COL["attrs"])]),
    ("Del (stride 8): tombstone", [("kind u32", 4, COL["dele"]), ("record idx u32", 4, "#ee8888")]),
    ("SetLabel (stride 8)", [("node u32", 4, COL["setl"]), ("new label u32", 4, "#6fcac3")]),
    ("Embeddings (dim×4 B; dim 384 = 1536 B)", [("f32[0]", 4, COL["emb"]), ("f32[1]", 4, "#b896e3"), ("f32[2]", 4, COL["emb"]), ("… f32[383]", 12, "#b896e3")]),
]
for name, f in recs:
    t(30, y + 12, name, 11, fill="#333")
    fieldmap(330, y, 30, f, h=22)
    y += 44

# 3 ------------------------------------------------------------------------
y += 10
y = title(y, "3. Realistic proportions: where the bytes go",
          ["A typical graph commit: 10,000 nodes, 50,000 edges, 30,000 attrs, 10,000 embeddings of dim 384.",
           "Drawn to scale (1100 px = whole file). Metadata (4 headers + 4 entries + footer) is invisible; payload is everything."])
nodes_b, edges_b, attrs_b, emb_b = 10000 * 4, 50000 * 12, 30000 * 16, 10000 * 1536
meta = 4 * H_ + 4 * E_ + F_
total = nodes_b + edges_b + attrs_b + emb_b + meta
sc = 1100 / total
big = [dict(kind="nodes", size=nodes_b + H_, hdr=H_, label=f"nodes 10k: {nodes_b:,} B"), dict(kind="edges", size=edges_b + H_, hdr=H_, label=f"edges 50k: {edges_b:,} B"),
       dict(kind="attrs", size=attrs_b + H_, hdr=H_, label=f"attrs 30k: {attrs_b:,} B"), dict(kind="emb", size=emb_b + H_, hdr=H_, label=f"embeddings 10k × 1536 B: {emb_b:,} B"),
       dict(kind="entry", size=4 * E_ + F_, hdr=0, label="")]
row(30, y + 24, sc, big, tickfmt=lambda v: f"{v:,}", tick_every=1)
pct = lambda b: f"{100 * b / total:.2f}%"
t(30, y + 24 + 34 + 34, f"total {total:,} B   |   nodes {pct(nodes_b)}   edges {pct(edges_b)}   attrs {pct(attrs_b)}   embeddings {pct(emb_b)}   metadata {meta} B = {100 * meta / total:.4f}% (< 0.02 px wide)", 12, fill="#222")
y += 120
t(30, y, "Zoom A: the start of the file, 16 px per byte (bytes 0..64)", 13, weight="bold")
zs = [dict(kind="nodes", size=H_, hdr=H_, label="nodes header"),
      *[dict(kind="nodes", size=4, hdr=0, label=f"n{i}") for i in range(10)]]
row(30, y + 24, 16, zs, ticks=True)
t(30, y + 90, "A 24 B header, then 4 B per node. 1,000 nodes need 24 B of header for 4,000 B of data = 0.6%; edges 0.004%; embeddings 0.0002%.", 11, fill="#444")
y += 120
t(30, y, "Zoom B: block boundary nodes → edges, 18 px per byte", 13, weight="bold")
b0 = nodes_b + H_ - 8
zb = [dict(kind="nodes", size=4, hdr=0, label="n9998"), dict(kind="nodes", size=4, hdr=0, label="n9999"), dict(kind="edges", size=H_, hdr=H_, label="edges header"),
      dict(kind="edges", size=12, hdr=0, label="e0 (12 B)"), dict(kind="edges", size=12, hdr=0, label="e1 (12 B)")]
row(30, y + 24, 18, zb, start=b0, tickfmt=lambda v: f"{v:,}")
t(30, y + 90, "Blocks are packed back to back: the next header starts exactly where the previous payload ends (no padding, no alignment).", 11, fill="#444")
y += 120
t(30, y, "Zoom C: end of the commit, 6 px per byte: last embedding | 4 directory entries (128 B) | footer (16 B)", 13, weight="bold")
zc = [dict(kind="emb", size=24, hdr=0, label="…last 24 B of last vector"), *[dict(kind="entry", size=E_, hdr=0, label=n) for n in ("nodes", "edges", "attrs", "emb")], footer("footer")]
row(30, y + 24, 6, zc, start=total - 24 - 4 * E_ - F_, tickfmt=lambda v: f"{v:,}")
t(30, y + 100, f"each entry = offset + header copy of a block; {4 * E_ + F_} B for the whole directory of a 4-block commit, against {total:,} B of payload.", 11, fill="#444")
y += 140

# 4 ------------------------------------------------------------------------
y = title(y, "4. Overhead vs commit size",
          "Each block adds 24 B header + 32 B entry, each commit 16 B footer (72 B fixed for a one-block commit). Small commits are expensive; batch them.")
cases = [("1 delete (8 B record)", 8), ("1 node (4 B)", 4), ("10 nodes", 40), ("100 nodes", 400), ("1,000 nodes", 4000), ("1 embedding, dim 384", 1536), ("10,000 nodes", 40000),
         ("1,000 embeddings, dim 384", 1536000)]
for name, pay in cases:
    ov = 72 / (72 + pay)
    t(30, y + 14, name, 12)
    rect(260, y, 700, 18, "#eee", "#bbb")
    rect(260, y, max(0.8, 700 * ov), 18, "#e05555", "#a33")
    t(970, y + 14, f"{pay + 72:,} B in file, metadata {100 * ov:.3f}%", 11)
    y += 26
y += 40

# 5 ------------------------------------------------------------------------
y = title(y, "5. API walkthrough on one concrete file (all to scale: 2 px per byte)",
          ["Faded bytes were already there and are never modified. Each state is the whole file after the named calls. Offsets under every segment are absolute byte offsets.",
           "H = 24 B block header (yellow). Red arrows = footer.prev_end links."])
sc = 2.0
x0 = 30
S1 = [block("nodes", 3, 4, "nodes×3"), block("edges", 2, 12, "edges×2"), block("emb", 3, 8, "emb×3")]
C1 = [entries(3), footer("ftr")]
S2 = [block("nodes", 1, 4, "nodes×1")]
C2 = [entries(1), footer("ftr")]
S3 = [block("setl", 1, 8, "setl×1"), block("emb", 1, 8, "emb×1 ovr"), block("dele", 2, 8, "del×2")]
C3 = [entries(3), footer("ftr")]


def state(y, label, calls, segs, old, arrows=(), note=None):
    t(30, y, label, 13, weight="bold")
    for i, c in enumerate(calls):
        t(30, y + 16 + 14 * i, c, 11, fill="#0a4a8a", fam="monospace")
    yy = y + 16 + 14 * len(calls) + 22
    row(x0, yy, sc, segs, old_until=old)
    for a, b, d, lab in arrows:
        arrow_back(x0 + a * sc, x0 + b * sc, yy + 34 + 22, d, label=lab)
    if note:
        t(30, yy + 34 + 22 + (max([a[2] for a in arrows]) if arrows else 0) + 18, note, 11, fill="#444")
    return yy + 34 + 22 + (max([a[2] for a in arrows]) if arrows else 0) + 40


y = state(y, "5a. Writer::new() → add_nodes([10,11,12]) → add_edges([(0,1,7),(1,2,8)]) → add_embeddings(0, dim 2, 3 vectors) → commit()",
          ["w.add_nodes(&[10,11,12]);   // block 0..36   : 24 B header + 3×4 B", "w.add_edges(&[(0,1,7),(1,2,8)]);   // block 36..84 : 24 B header + 2×12 B",
           "w.add_embeddings(0, 2, &[1.,2., 3.,4., 5.,6.]);   // block 84..132: 24 B header + 3×8 B", "w.commit();   // 3 entries (96 B) + footer (16 B): 132..244"],
          S1 + C1, 0, note="Blocks are written at once into the buffer; their 32 B directory entries are kept in memory (pending) until commit() flushes them with the footer. Total: 244 B, of which 72 B headers + 96 B entries + 16 B footer.")
y = state(y, "5b. add_nodes([13]) → commit()   (append only: the first 244 bytes are untouched)",
          ["w.add_nodes(&[13]);   // returns first id 3; block 244..272", "w.commit();   // 1 entry (32 B) + footer (16 B, prev_end = 244): 272..320"],
          S1 + C1 + S2 + C2, 244, arrows=[(320 - 8, 244, 20, "prev_end = 244")],
          note="Cost of the second commit: 28 B block + 32 B entry + 16 B footer = 76 B for one node; nothing from commit #1 was rewritten.")
y = state(y, "5c. Journal: set_labels, add_embeddings (override), delete → commit()",
          ["w.set_labels(&[(1, 77)]);   // 320..352: node 1 now has label 77", "w.add_embeddings(1, 2, &[9., 9.5]);   // 352..384: first=1 ≤ next id ⇒ overrides the vector of node 1",
           "w.delete(&[(Kind::Edges,0), (Kind::Nodes,2)]);   // 384..424: tombstones", "w.commit();   // 3 entries (96 B) + footer: 424..536"],
          S1 + C1 + S2 + C2 + S3 + C3, 320, arrows=[(536 - 8, 320, 20, "prev_end = 320"), (320 - 8, 244, 46, "prev_end = 244")],
          note="Old records are NOT edited: reading node 1 now finds SetLabel(77) (newer than the 3rd record of block 0), edge 0 and node 2 are Deleted, vector 1 comes from the newest embeddings block.")

# before-commit
t(30, y, "5d. What is on disk between add_*() and commit()", 13, weight="bold")
t(30, y + 16, "w.set_labels(...)  without commit(): the block bytes are appended, but the file does not end with a valid footer.", 11, fill="#0a4a8a", fam="monospace")
yy = y + 16 + 28
segs = S1 + C1 + S2 + C2 + S3[:1]
cx = row(x0, yy, sc, segs, old_until=320)
rect(cx, yy, 30, 34, "#fff", "#b00", 1.5, extra='stroke-dasharray="4 3"')
t(cx + 15, yy + 21, "?", 14, "middle", fill="#b00", weight="bold")
t(30, yy + 34 + 34, "no footer at the end ⇒ Reader::open() on this file fails (BadMagic). The committed prefix 0..320 is still a valid image.", 11, fill="#b00")
y = yy + 34 + 70

# read path
y = title(y, "6. Reader: how a lookup walks the chain (file of 5c)",
          ["Reader::open: 1 ranged read of the last 16 B (520..536). walk() goes newest to oldest: per commit 1 footer read + 1 read per visited 32 B entry, stops at the first hit.",
           "node_label(1) makes three passes: tombstone check, SetLabel override, then the node record itself."])
chain = [("commit #3", 244 + 76 - 0 + 0, 0)]
cx0 = 30
cw = 330
cols = [("commit #3", "320..536", "entries: setlabel, emb, del"), ("commit #2", "244..320", "entries: nodes×1"), ("commit #1", "0..244", "entries: nodes, edges, emb")]


def pass_row(y, name, visited, stop_at, note):
    t(30, y + 14, name, 12, weight="bold")
    for i, (cn, rng, ent) in enumerate(cols):
        x = 330 + i * 290
        vis = i <= visited
        rect(x, y, 270, 44, "#dfe9f7" if vis else "#f4f4f4", "#335" if vis else "#bbb", 1.2)
        t(x + 8, y + 16, f"{cn}  ({rng})", 11, weight="bold", fill="#222" if vis else "#999")
        t(x + 8, y + 34, ent, 10, fill="#444" if vis else "#aaa")
        if i == stop_at:
            rect(x, y, 270, 44, "none", "#b00", 2.5)
            t(x + 262, y + 16, "stop", 11, "end", fill="#b00", weight="bold")
        if i > 0:
            pass
    for i in range(2):
        x = 330 + i * 290
        out.append(f'<path d="M {x} {y + 22} L {x - 18} {y + 22}" stroke="#b00" stroke-width="1.5" marker-end="url(#ar)"/>' if False else "")
    t(30, y + 32, note, 10, fill="#555")
    return y + 62


y += 10
t(330 - 4, y, "newest  ←  prev_end links  ←  oldest", 10, fill="#666")
y += 10
y = pass_row(y, "pass 1: is_deleted(Nodes,1)", 2, None, "scans ALL Del blocks (no index): 3 commits")
y = pass_row(y, "pass 2: label_override(1)", 0, 0, "newest SetLabel hit in commit #3 ⇒ 77")
y = pass_row(y, "pass 3: locate(Nodes,1)", 2, 2, "node 1 first lives in commit #1's block (first=0,count=3)")
t(30, y, "Cost grows with the number of commits and tombstones; compaction (section 8) collapses the chain to one commit.", 11, fill="#444")
y += 36

# S3 ranged
y = title(y, "7. Reading from S3 with byte ranges",
          "Same file. The numbers are the actual ranged GETs to open and read edge #1 (is_deleted pass omitted for clarity).")
steps = [("GET bytes=-16   (520..536)", "footer of the last commit: entry_count 3, prev_end 320"),
         ("GET 488..520, 456..488, 424..456", "its 3 entries, newest first (32 B each): del, emb, setlabel: none is an Edges block"),
         ("GET 304..320, then 272..304", "footer of commit #2 (prev_end 244) and its entry: a Nodes block, no hit"),
         ("GET 228..244, then 196..228, 164..196", "footer of commit #1 and its entries newest first: emb, then edges (first 0, count 2) = hit"),
         ("GET 72..84", "the 12-byte record: block @36 + 24 header + 1×12")]
for i, (a, b) in enumerate(steps):
    rect(30, y, 26, 26, "#4f8fd8", "#224")
    t(43, y + 18, i + 1, 14, "middle", fill="#fff", weight="bold")
    t(70, y + 12, a, 12, fam="monospace", weight="bold")
    t(70, y + 26, b, 11, fill="#444")
    y += 40
y += 30

# 8 compact ---------------------------------------------------------------
y = title(y, "8. gfs::compact(image) → fresh image",
          ["Rewrites the journal into ONE commit with one block per kind (embeddings: one per run of equal dim): label updates and embedding overrides folded in, tombstones merged.",
           "Record indexes are preserved (edges refer to node ids), so deleted records keep their slot and stay tombstoned. 536 B → 320 B here."])
t(30, y + 4, "before: 536 B, 3 commits", 12, weight="bold")
row(x0, y + 30, 1.0 * 2, S1 + C1 + S2 + C2 + S3 + C3, ticks=False, labels=False)
y += 90
t(30, y + 4, "after: 320 B, 1 commit", 12, weight="bold")
CS = [block("nodes", 4, 4, "nodes×4"), block("edges", 2, 12, "edges×2"), block("emb", 3, 8, "emb×3"), block("dele", 2, 8, "del×2"), entries(4), footer("ftr")]
row(x0, y + 30, 2.0, CS)
y += 110

# 9 summary ----------------------------------------------------------------
y = title(y, "9. API → bytes cheat sheet")
rows = [("Writer::add_nodes / add_edges / add_attrs", "1 block: 24 + n×stride B (4 / 12 / 16)", "pending entry, invisible until commit"),
        ("Writer::add_embeddings(first, dim, data)", "1 block: 24 + n×dim×4 B", "first < next id ⇒ overrides older vectors"),
        ("Writer::delete(&[(kind, idx)])", "1 Del block: 24 + n×8 B", "tombstones; reads return Deleted"),
        ("Writer::set_labels(&[(node, label)])", "1 SetLabel block: 24 + n×8 B", "latest wins"),
        ("Writer::commit()", "n×32 B entries + 16 B footer", "no-op if nothing pending; makes the blocks visible"),
        ("Writer::resume(image)", "writes nothing", "reads the chain to learn the next record indexes"),
        ("Reader::open / node_label / edge / attr / embedding_bytes", "reads only", "1 footer read + chain walk + 1 record read (+ tombstone scans)"),
        ("gfs::compact(image)", "writes a whole new image", "drops the journal overhead; ids stable")]
rect(30, y, 1140, 24, "#ddd", "#999")
for xx, s in ((38, "API"), (480, "bytes appended / written"), (780, "effect")):
    t(xx, y + 16, s, 12, weight="bold")
y += 24
for i, (a, b, c) in enumerate(rows):
    rect(30, y, 1140, 24, "#fff" if i % 2 else "#f6f6f6", "#ddd")
    t(38, y + 16, a, 11, fam="monospace")
    t(480, y + 16, b, 11)
    t(780, y + 16, c, 11)
    y += 24
y += 30

H = y
head = f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">' + \
       '<defs><marker id="ar" markerWidth="8" markerHeight="8" refX="4" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#b00"/></marker>' + \
       '<pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="6" stroke="#b00" stroke-width="2"/></pattern></defs>' + \
       f'<rect width="{W}" height="{H}" fill="#fff"/>'
open("report.svg", "w").write(head + "\n".join(out) + "</svg>\n")
print("report.svg", W, H)
