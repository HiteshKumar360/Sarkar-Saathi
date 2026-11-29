import os, glob, json, re, sys
from data_source import get_schemes_dir

INDEX_DIR = "index"
MODEL = "BAAI/bge-m3"
CHUNKING = os.environ.get("CHUNKING", "section")   # "section" (default) or "fixed"
CHUNK_CHARS = 900       # fixed chunking: window size
OVERLAP = 150           # fixed chunking: overlap
SECTION_MAX = 1500      # section chunking: longest chunk before it is split on line breaks
NOTE_RE = re.compile(r"\s*(Author|Update) Note")
GENERIC_FOLDERS = {"", "data", "schemes", "govschemes", "snapshots"}

def parse(path):
    """Returns (meta, text). meta is None when the file has no 'Scheme:' header line."""
    with open(path, encoding="utf-8-sig", errors="replace") as f:
        text = f.read()
    folder = os.path.basename(os.path.dirname(path))
    if folder.lower() in GENERIC_FOLDERS:
        folder = ""          # a folder called "data" says nothing about the scheme
    meta = {"scheme": os.path.basename(path)[:-4], "source": "", "category": folder, "also": ""}
    found = False
    for line in text.splitlines()[:10]:
        if line.startswith("Scheme:"):
            meta["scheme"] = line.split(":", 1)[1].strip()
            found = True
        elif line.startswith("Source:"):
            meta["source"] = line.split(":", 1)[1].strip()
        elif line.startswith("Category:"):
            meta["category"] = line.split(":", 1)[1].strip()
        elif line.startswith("Also:"):
            meta["also"] = line.split(":", 1)[1].strip()
    return (meta if found else None), text

# ---------------------------------------------------------------------------
# Chunking method 1: fixed size (the old method, kept for comparison)
# ---------------------------------------------------------------------------
def fixed_chunks(text):
    chunks, start = [], 0
    while start < len(text):
        end = min(start + CHUNK_CHARS, len(text))
        if end < len(text):
            nl = text.rfind("\n", start + CHUNK_CHARS // 2, end)
            if nl != -1:
                end = nl
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = end - OVERLAP
    return chunks

# ---------------------------------------------------------------------------
# Chunking method 2: section-aware
#   - the file is cut into blocks at blank lines
#   - a block that starts with a heading (Benefits, Exclusions, ...) sets the current heading
#   - FAQ pairs (Q: ... A: ...) stay together, with the heading in front
#   - Author/Update Notes stay whole
#   - only blocks longer than SECTION_MAX are split, and only at line breaks
# ---------------------------------------------------------------------------
def _is_heading(line):
    l = line.strip()
    if not l or len(l) > 80:
        return False
    if l.startswith(("-", "•", "*", "Step ", "Q:", "A:", "Method ")):
        return False
    if re.match(r"^\d+[\).]", l):
        return False
    if l.endswith((".", "?", "!", ",", ";", ":")):
        return False
    return True

def _split_long(body, heading):
    if len(body) <= SECTION_MAX:
        return [body]
    pieces, cur = [], ""
    for line in body.split("\n"):
        while len(line) > SECTION_MAX:                 # one very long line
            cut = line.rfind(" ", 0, SECTION_MAX)
            if cut <= 0:
                cut = SECTION_MAX
            if cur:
                pieces.append(cur)
                cur = ""
            pieces.append(line[:cut])
            line = line[cut:].lstrip()
        if cur and len(cur) + 1 + len(line) > SECTION_MAX:
            pieces.append(cur)
            cur = ""
        cur = f"{cur}\n{line}" if cur else line
    if cur:
        pieces.append(cur)
    label = heading or "continued"
    return [pieces[0]] + [f"{label} (continued)\n{p}" for p in pieces[1:]]

def section_chunks(text):
    blocks = [b.strip("\n") for b in re.split(r"\n\s*\n", text) if b.strip()]
    chunks, heading, pending = [], "", ""
    for block in blocks:
        first = block.split("\n", 1)[0].strip()
        if first.startswith("Scheme:"):                # the header block joins the next block
            pending = block
            continue
        note = NOTE_RE.match(block)
        if note:
            heading = f"{note.group(1)} Note"
            body = block
        elif _is_heading(first) and "\n" in block:     # heading with its text
            heading = first
            body = block
        elif _is_heading(first):                       # a lone heading line: carry it forward
            heading = first
            pending = f"{pending}\n\n{block}" if pending else block
            continue
        else:                                          # continuation block (FAQ pair, bullets, ...)
            body = f"{heading}\n{block}" if heading else block
        if pending:
            body = f"{pending}\n\n{body}"
            pending = ""
        chunks.extend(_split_long(body, heading))
    if pending:
        chunks.append(pending)
    return [c.strip() for c in chunks if c.strip()]

def chunk(text):
    return section_chunks(text) if CHUNKING == "section" else fixed_chunks(text)

def embed_text(r):
    label = ", ".join(x for x in (r["category"], r["also"]) if x)
    prefix = f"{r['scheme']} ({label})" if label else r["scheme"]
    return f"{prefix}: {r['text']}"

def build():
    schemes_dir, version = get_schemes_dir()
    paths = sorted(glob.glob(os.path.join(schemes_dir, "**", "*.txt"), recursive=True))
    records, notes, skipped = [], {}, []
    for path in paths:
        meta, text = parse(path)
        if meta is None:
            skipped.append(os.path.relpath(path, schemes_dir))
            continue
        for piece in chunk(text):
            records.append({**meta, "text": piece})
        for block in re.split(r"\n\s*\n", text):
            if NOTE_RE.match(block):
                notes.setdefault(meta["scheme"], []).append(
                    {"scheme": meta["scheme"], "source": meta["source"], "text": block.strip()})
    n_files = len(paths) - len(skipped)
    n_schemes = len(set(r["scheme"] for r in records))
    n_notes = sum(len(v) for v in notes.values())
    print(f"Data: {version}")
    print(f"Chunking: {CHUNKING}")
    print(f"{n_files} scheme files, {len(records)} chunks, {n_schemes} schemes, {n_notes} notes")
    if records:
        lens = [len(r["text"]) for r in records]
        print(f"Chunk length (characters): min {min(lens)}, average {sum(lens) // len(lens)}, max {max(lens)}")
    if skipped:
        print("Skipped (no 'Scheme:' line in the first 10 lines):", skipped)
    if not records:
        print(f"No scheme files found in {schemes_dir}. Check the dataset has .txt files with a 'Scheme:' header.")
        return

    import numpy as np
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(MODEL)
    vecs = model.encode(
        [embed_text(r) for r in records],
        normalize_embeddings=True, batch_size=16, show_progress_bar=True)
    os.makedirs(INDEX_DIR, exist_ok=True)
    # vectors.npy lets the app search with numpy when faiss cannot be loaded (for example blocked by Windows)
    np.save(os.path.join(INDEX_DIR, "vectors.npy"), np.asarray(vecs, dtype="float32"))
    try:
        import faiss
        index = faiss.IndexFlatIP(vecs.shape[1])
        index.add(vecs)
        faiss.write_index(index, os.path.join(INDEX_DIR, "schemes.faiss"))
    except Exception as e:
        print(f"faiss is not available here ({str(e)[:90]}). Saved vectors.npy only: the app will search with numpy.")
    with open(os.path.join(INDEX_DIR, "chunks.json"), "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    with open(os.path.join(INDEX_DIR, "notes.json"), "w", encoding="utf-8") as f:
        json.dump(notes, f, ensure_ascii=False, indent=2)
    with open(os.path.join(INDEX_DIR, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump({"data": version, "chunking": CHUNKING, "files": n_files,
                   "chunks": len(records), "schemes": n_schemes}, f, indent=2)
    print("Index saved in", INDEX_DIR)

def search(query, k=3):
    import numpy as np
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(MODEL)
    with open(os.path.join(INDEX_DIR, "chunks.json"), encoding="utf-8") as f:
        records = json.load(f)
    q = model.encode([query], normalize_embeddings=True)
    vec_path = os.path.join(INDEX_DIR, "vectors.npy")
    if os.path.exists(vec_path):
        s = np.load(vec_path) @ q[0]
        ids = np.argsort(-s)[:k]
        scores = s[ids]
    else:
        import faiss
        index = faiss.read_index(os.path.join(INDEX_DIR, "schemes.faiss"))
        scores, ids = index.search(q, k)
        scores, ids = scores[0], ids[0]
    for sc, i in zip(scores, ids):
        print(f"\n[{sc:.2f}] {records[i]['scheme']} | {records[i]['source']}")
        print(records[i]["text"][:300])

if __name__ == "__main__":
    if len(sys.argv) > 1:
        search(" ".join(sys.argv[1:]))
    else:
        build()