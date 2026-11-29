r"""Converts index\schemes.faiss into index\vectors.npy WITHOUT importing faiss.

Use it when Windows blocks faiss ("An Application Control policy has blocked this file"):
the app can then search with numpy instead, and you do not have to rebuild the index.

    python convert_index.py
"""
import json, os, struct, sys
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
INDEX = os.path.join(ROOT, "index")

def read_flat_index(path):
    """Reads the vectors of a faiss IndexFlat file (what ingest.py writes: IndexFlatIP)."""
    raw = open(path, "rb").read()
    if raw[:4] not in (b"IxFI", b"IxF2", b"IxFl"):
        raise ValueError(f"{path} is not a flat faiss index (starts with {raw[:4]!r}).")
    d = struct.unpack_from("<i", raw, 4)[0]
    n = struct.unpack_from("<q", raw, 8)[0]
    data = raw[45:]                      # 4 fourcc + 4 d + 8 ntotal + 16 padding + 1 trained + 4 metric + 8 size
    if len(data) != n * d * 4:
        raise ValueError(f"Unexpected file layout: {len(data)} data bytes, expected {n * d * 4} for {n} vectors of size {d}. "
                         f"First 48 bytes: {raw[:48].hex()}")
    return np.frombuffer(data, dtype="<f4").reshape(n, d).copy()

def main():
    src = os.path.join(INDEX, "schemes.faiss")
    if not os.path.exists(src):
        sys.exit(f"{src} not found.")
    vecs = read_flat_index(src)
    norms = np.linalg.norm(vecs, axis=1)
    print(f"Read {vecs.shape[0]} vectors of size {vecs.shape[1]}; vector length min {norms.min():.3f}, max {norms.max():.3f} (should be about 1.0)")
    chunks = os.path.join(INDEX, "chunks.json")
    if os.path.exists(chunks):
        n = len(json.load(open(chunks, encoding="utf-8")))
        if n != vecs.shape[0]:
            sys.exit(f"Mismatch: {vecs.shape[0]} vectors but {n} chunks in chunks.json. Rebuild the index.")
        print(f"Matches chunks.json ({n} chunks).")
    out = os.path.join(INDEX, "vectors.npy")
    np.save(out, vecs)
    print(f"Saved {out}")

if __name__ == "__main__":
    main()