r"""Builds index\vectors_api.npy: your scheme chunks embedded with Google's Gemini embeddings API.

Do this once when torch cannot be used on this PC (Windows Smart App Control blocks its files). The app then
searches without torch. It uses the key in .env (LLM_API_KEY, or EMBED_API_KEY if you set one).

    python embed_index.py

Run it again whenever you rebuild the index with  python app\main.py ingest.
"""
import json, os, sys, time

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "app"))
os.environ["EMBED_BACKEND"] = "api"          # before importing rag: no torch, no faiss, no sentence_transformers

def load_env():
    path = os.path.join(ROOT, os.environ.get("ENV_FILE", ".env"))
    try:
        from dotenv import load_dotenv
        load_dotenv(path)
        return
    except ImportError:
        pass
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

def embed_text(r):
    """The same text ingest.py embeds: scheme name, its category, then the chunk."""
    label = ", ".join(x for x in (r.get("category", ""), r.get("also", "")) if x)
    prefix = f"{r['scheme']} ({label})" if label else r["scheme"]
    return f"{prefix}: {r['text']}"

def main():
    load_env()
    import numpy as np
    import rag
    path = os.path.join("index", "chunks.json")
    if not os.path.exists(path):
        sys.exit("index\\chunks.json not found. Build the index first:  python app\\main.py ingest")
    with open(path, encoding="utf-8") as f:
        recs = json.load(f)
    emb = rag._ApiEmbedder()
    print(f"Embedding {len(recs)} chunks with {emb.model} ({emb.dims} dimensions). This takes a few minutes.")
    t0 = time.time()
    vecs = emb.encode([embed_text(r) for r in recs], normalize_embeddings=True, task="document", show_progress_bar=True)
    if vecs.shape != (len(recs), emb.dims):
        sys.exit(f"Unexpected result shape {vecs.shape}.")
    norms = np.linalg.norm(vecs, axis=1)
    np.save(os.path.join("index", "vectors_api.npy"), vecs)
    built_from = ""
    try:
        with open(os.path.join("index", "manifest.json"), encoding="utf-8") as f:
            built_from = json.load(f).get("data", "")
    except (OSError, ValueError):
        pass
    with open(os.path.join("index", "vectors_api.json"), "w", encoding="utf-8") as f:
        json.dump({"model": emb.model, "dims": emb.dims, "chunks": len(recs), "built_from": built_from}, f, indent=2)
    print(f"Saved index\\vectors_api.npy: {vecs.shape[0]} vectors, length min {norms.min():.3f} max {norms.max():.3f}, "
          f"{time.time() - t0:.0f}s.")
    print("Done. Add  EMBED_BACKEND=api  to .env to use it always (the app also switches to it by itself when torch cannot load).")

if __name__ == "__main__":
    main()