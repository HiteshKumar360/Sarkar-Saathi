import os, sys, json, re, time, threading, urllib.request, urllib.error
# torchcodec (audio / video decoding) is not needed here, and Windows may block one of its DLLs ("Bad Image" pop-up).
# Telling Python it is absent stops libraries such as transformers from trying to load it. ALLOW_TORCHCODEC=1 turns this off.
if os.environ.get("ALLOW_TORCHCODEC") != "1":
    for _optional in ("torchcodec", "torchaudio"):
        sys.modules.setdefault(_optional, None)
import numpy as np
# "local": bge-m3 runs on this PC (needs torch).  "api": Google's embeddings API (no torch, nothing for Windows to block).
EMBED_BACKEND = os.environ.get("EMBED_BACKEND", "local").lower()
try:
    if EMBED_BACKEND == "api":
        raise ImportError("not needed with EMBED_BACKEND=api")
    import faiss
except Exception as _faiss_error:      # for example: "An Application Control policy has blocked this file" on Windows
    faiss = None
    if EMBED_BACKEND != "api":
      print(f"Note: faiss cannot be loaded ({str(_faiss_error)[:90]}). Searching with numpy and index/vectors.npy instead.",
          file=sys.stderr)
try:
    if EMBED_BACKEND == "api":
        raise ImportError("not needed with EMBED_BACKEND=api")
    from sentence_transformers import SentenceTransformer, CrossEncoder
except Exception as _st_error:         # for example: Windows blocks one of scikit-learn's files that it imports
    SentenceTransformer = CrossEncoder = None
    if EMBED_BACKEND != "api":
      print(f"Note: sentence_transformers cannot be loaded ({str(_st_error)[:90]}). "
          f"Using transformers + torch directly for embeddings.", file=sys.stderr)

INDEX_DIR = "index"
EMBED_MODEL = "BAAI/bge-m3"
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
LLM_MODEL = "gemma3:4b"   # used only when LLM_API_KEY is not set (local Ollama fallback)
TOP_K = int(os.environ.get("TOP_K", "20"))                  # candidates from FAISS
TOP_N = int(os.environ.get("TOP_N", "5"))                    # chunks sent to the model (try 8 when RERANK is off)
NOTE_SCHEMES = 3   # notes are added for the top 3 schemes found
RERANK = os.environ.get("RERANK", "on").lower() not in ("off", "0", "false", "no")   # off = skip the slow reranker
MIN_SIM = float(os.environ.get("MIN_SIM", "0.40"))               # vector similarity needed to list a scheme when RERANK is off
if CrossEncoder is None and RERANK:
    RERANK = False
    print("Note: the reranker needs sentence_transformers, so RERANK is switched off.", file=sys.stderr)
RERANK_POOL = int(os.environ.get("RERANK_POOL", "40"))           # candidates reranked per scheme search
RERANK_MAX_LEN = int(os.environ.get("RERANK_MAX_LEN", "512"))   # lower (256) = faster reranking
MIN_RELEVANCE = float(os.environ.get("MIN_RELEVANCE", "0.05"))   # reranker score needed to list a scheme

SYSTEM = """You are Sarkari Saathi, an assistant that explains Indian government schemes.
Rules:
1. Answer ONLY from the CONTEXT. Do not use outside knowledge and do not invent numbers, dates or rules.
2. If the answer is not in the CONTEXT, say you do not have that information. (The app adds the official-portal reminder itself, so do not repeat it.)
3. If an "Update Note" in the CONTEXT conflicts with the main text, use the Update Note and mention that the rule was updated.
4. An "Author Note" is a plain-language reading of the scheme's own rules. If it answers the question, follow it exactly.
5. Follow the language instruction given with the question. If there is none, reply in the language of the question (Hindi or Hinglish: Hindi in Devanagari script).
6. Keep the answer short and clear. Use simple steps when explaining how to apply.
7. Pay attention to exceptions. If the text says a group is excluded but names an exception (for example "excluding Class IV employees"), then people in the exception are NOT excluded by that rule. State the exception.
8. Name the scheme you are talking about.
9. If the question asks for an amount, age, limit, percentage, date or count, state the exact figure written in the CONTEXT. Do not answer in general terms when the CONTEXT has the number.
10. Be precise about who does what (who pays, who recovers money, who must apply). Do not swap the roles.
11. Answer only what was asked. Do not add other facts from the CONTEXT, and do not say what a scheme does NOT do or cover unless the CONTEXT says so in words.
12. If the question asks about something the CONTEXT does not state (for example a future year, a future change, or a situation the text does not cover), say clearly that you do not have that information. You may then add what the CONTEXT does say, as a separate sentence that makes clear it is the current rule, not an answer about the future.
13. Do not greet the user. Never write the word CONTEXT in your reply; say "my data" instead. Do not assume anything about the user that is not in the question.
"""

_embedder = _reranker = _index = _records = _notes = None
_catalog = None

def _load_notes():
    """Load Author/Update Notes from index/notes.json."""
    path = os.path.join(INDEX_DIR, "notes.json")

    if not os.path.exists(path):
        print("Warning: notes.json not found. Continuing without notes.")
        return {}

    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)

        if not isinstance(data, dict):
            print("Warning: notes.json must contain a JSON object.")
            return {}

        return data

    except (json.JSONDecodeError, OSError) as e:
        print(f"Warning: Could not load notes.json: {e}")
        return {}

def data_version():
    """Which dataset version the index was built from (for display)."""
    try:
        with open(os.path.join(INDEX_DIR, "manifest.json"), encoding="utf-8") as f:
            return json.load(f).get("data", "unknown")
    except OSError:
        return "unknown"

def scheme_catalog():
    """{category: [scheme names]} read from chunks.json only.
    No models are loaded, so the UI and small talk stay fast."""
    global _catalog
    if _catalog is None:
        try:
            with open(os.path.join(INDEX_DIR, "chunks.json"), encoding="utf-8") as f:
                recs = json.load(f)
        except (OSError, ValueError):
            return {}
        cat = {}
        for r in recs:
            cat.setdefault(r.get("category") or "Other", set()).add(r["scheme"])
        _catalog = {k: sorted(v) for k, v in sorted(cat.items())}
    return _catalog

class _TransformersEmbedder:
    """bge-m3 dense embeddings without sentence_transformers: the [CLS] vector, normalised.
    These are the same vectors that sentence_transformers produced when the index was built."""
    def __init__(self, name, device):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).to(device).eval()

    def encode(self, texts, normalize_embeddings=True, batch_size=16, show_progress_bar=False, **kwargs):
        if isinstance(texts, str):
            texts = [texts]
        out = []
        with self.torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = self.tok(list(texts[i:i + batch_size]), padding=True, truncation=True, max_length=8192,
                                 return_tensors="pt")
                batch = {k: v.to(self.device) for k, v in batch.items()}
                h = self.model(**batch).last_hidden_state[:, 0].float().cpu().numpy()
                out.append(h)
        v = np.vstack(out).astype("float32")
        if normalize_embeddings:
            v = v / np.linalg.norm(v, axis=1, keepdims=True)
        return v

def _make_embedder(device):
    if SentenceTransformer is not None:
        return SentenceTransformer(EMBED_MODEL, device=device)
    return _TransformersEmbedder(EMBED_MODEL, device)

_lock = threading.RLock()

def _device():
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"

def _use_faiss():
    return faiss is not None and os.environ.get("SEARCH_BACKEND", "").lower() != "numpy"

_cards = None

def scheme_cards():
    """{scheme name: {"category", "level" (Central / State), "blurb", "source"}} read from chunks.json only (no models)."""
    global _cards
    if _cards is None:
        try:
            with open(os.path.join(INDEX_DIR, "chunks.json"), encoding="utf-8") as f:
                recs = json.load(f)
        except (OSError, ValueError):
            return {}
        cards = {}
        for rec in recs:
            c = cards.setdefault(rec["scheme"], {"category": (rec.get("category") or "").strip(), "level": "",
                                                 "blurb": "", "source": rec.get("source") or ""})
            text = rec.get("text", "")
            if not text.lstrip().startswith("Scheme:"):
                continue
            head, _, body = text.partition("\n\n")
            for line in head.splitlines():
                if line.lower().startswith("page snapshot date"):
                    c["snapshot"] = line.split(":", 1)[1].strip()
                if line.startswith("State:"):
                    where = line.split(":", 1)[1].strip().lower()
                    c["level"] = "Central" if any(w in where for w in ("centre", "central", "all india")) else "State"
            if not c["blurb"] and body.strip():
                lines = [x.strip() for x in body.strip().splitlines() if x.strip()]
                if lines and len(lines[0]) <= 40 and not lines[0].endswith((".", "!", "?")):
                    lines = lines[1:]                              # skip a heading such as "Details" or "Objective"
                para = " ".join(lines).replace('"', "").replace("\u201c", "").replace("\u201d", "").strip()
                first = re.split(r"(?<=[.!?])\s", para)[0] if para else ""
                c["blurb"] = first if len(first) <= 130 else first[:127].rsplit(" ", 1)[0].rstrip(",;: ") + "\u2026"
        _cards = cards
    return _cards

def data_snapshot():
    """The newest 'Page snapshot date' in the scheme files, as '22 Oct 2026' (empty if there is none)."""
    from datetime import datetime
    best = None
    for c in scheme_cards().values():
        try:
            d = datetime.strptime(c.get("snapshot", ""), "%Y-%m-%d")
        except ValueError:
            continue
        best = d if best is None or d > best else best
    return best.strftime("%d %b %Y") if best else ""

def _load_index():
    """The faiss index, or (when faiss is unavailable or SEARCH_BACKEND=numpy) the plain vector matrix."""
    vec_path = os.path.join(INDEX_DIR, "vectors.npy")
    if _use_faiss():
        try:
            return faiss.read_index(os.path.join(INDEX_DIR, "schemes.faiss"))
        except Exception as e:                       # missing or unreadable faiss file: use the plain vectors if we have them
            if not os.path.exists(vec_path):
                raise
            print(f"Note: could not read schemes.faiss ({str(e)[:80]}). Using index/vectors.npy with numpy.", file=sys.stderr)
    if os.path.exists(vec_path):
        return np.load(vec_path).astype("float32")
    raise RuntimeError("faiss cannot be loaded here and index/vectors.npy does not exist. "
                       "Run:  python convert_index.py   (or rebuild with: python app\\main.py ingest)")

def _top_k(q, k):
    """Best k chunks for a normalised query vector: (similarities, ids), best first."""
    if isinstance(_index, np.ndarray):                    # numpy search: dot product of normalised vectors
        s = _index @ q[0]
        k = min(k, len(s))
        ids = np.argpartition(-s, k - 1)[:k]
        ids = ids[np.argsort(-s[ids])]
        return s[ids], ids
    sims, ids = _index.search(q, k)
    return sims[0], ids[0]

def _api_key():
    return os.environ.get("EMBED_API_KEY") or os.environ.get("LLM_API_KEY")

class _ApiEmbedder:
    """Embeddings from Google's Gemini embeddings API: plain HTTPS, no torch, nothing for Windows to block."""
    def __init__(self, model=None, dims=None):
        self.key = _api_key()
        if not self.key:
            raise RuntimeError("No API key for embeddings: set LLM_API_KEY (a Gemini key) or EMBED_API_KEY in .env")
        self.model = model or os.environ.get("EMBED_MODEL", "gemini-embedding-001")
        self.dims = int(dims or os.environ.get("EMBED_DIMS", "768"))
        self.base = os.environ.get("EMBED_BASE_URL", "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
        self._cache = {}

    def _post(self, payload, tries=8):
        url = f"{self.base}/models/{self.model}:batchEmbedContents"
        data = json.dumps(payload).encode("utf-8")
        last = None
        for attempt in range(tries):
            req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json",
                                                                  "x-goog-api-key": self.key})
            try:
                with urllib.request.urlopen(req, timeout=40) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                body = " ".join(e.read().decode("utf-8", errors="replace")[:300].split())
                last = f"HTTP {e.code}: {body}"
                if e.code in (429, 500, 502, 503, 504):
                    time.sleep(min(60, 3 * (attempt + 1)))          # busy or rate limited: wait and retry
                    continue
                raise RuntimeError(f"Embedding API error ({last})")
            except Exception as e:                                   # network problem or timeout
                last = str(e)
                time.sleep(min(30, 2 * (attempt + 1)))
        raise RuntimeError(f"Embedding API failed after {tries} tries: {last}")

    def encode(self, texts, normalize_embeddings=True, task="query", batch_size=50, show_progress_bar=False, **kwargs):
        """task="query" for a question, task="document" for the chunks that go into the index."""
        if isinstance(texts, str):
            texts = [texts]
        texts = list(texts)
        task_type = "RETRIEVAL_DOCUMENT" if task == "document" else "RETRIEVAL_QUERY"
        out, todo = [None] * len(texts), []
        for i, t in enumerate(texts):
            cached = self._cache.get((task_type, t))
            if cached is not None:
                out[i] = cached
            else:
                todo.append(i)
        for start in range(0, len(todo), batch_size):
            idx = todo[start:start + batch_size]
            reqs = [{"model": f"models/{self.model}", "content": {"parts": [{"text": texts[i]}]},
                     "taskType": task_type, "outputDimensionality": self.dims} for i in idx]
            resp = self._post({"requests": reqs})
            embs = resp.get("embeddings") or []
            if len(embs) != len(idx):
                raise RuntimeError(f"Embedding API returned {len(embs)} vectors for {len(idx)} texts: {str(resp)[:200]}")
            for i, e in zip(idx, embs):
                v = np.asarray(e["values"], dtype="float32")
                if normalize_embeddings:
                    v = v / (np.linalg.norm(v) or 1.0)
                out[i] = v
                if len(self._cache) < 2000:
                    self._cache[(task_type, texts[i])] = v
            if show_progress_bar:
                print(f"  embedded {min(start + batch_size, len(todo))}/{len(todo)}", flush=True)
            if start + batch_size < len(todo):
                time.sleep(float(os.environ.get("EMBED_PAUSE", "1")))
        return np.vstack(out).astype("float32")

def _api_vectors_path():
    return os.path.join(INDEX_DIR, "vectors_api.npy")

def _api_ready():
    return bool(_api_key()) and os.path.exists(_api_vectors_path())

def _load_api_index():
    """(vector matrix, details) built once by embed_index.py."""
    if not os.path.exists(_api_vectors_path()):
        raise RuntimeError("index/vectors_api.npy does not exist. Build it once with:  python embed_index.py")
    meta = {}
    try:
        with open(os.path.join(INDEX_DIR, "vectors_api.json"), encoding="utf-8") as f:
            meta = json.load(f)
    except (OSError, ValueError):
        pass
    return np.load(_api_vectors_path()).astype("float32"), meta

_backend_used = "local"

def _load():
    """Loads the models and index once. Safe to call from a background thread (warm-up) and the main one.
    Uses the local bge-m3 model, or the Gemini embeddings API (EMBED_BACKEND=api, or automatically when the local
    model cannot be loaded and index/vectors_api.npy exists)."""
    global _embedder, _reranker, _index, _records, _notes, _backend_used, RERANK
    with _lock:
        if _index is not None:
            return
        backend, embedder, reranker = EMBED_BACKEND, None, None
        if backend != "api":
            try:
                dev = _device()
                embedder = _make_embedder(dev)
            except Exception as e:
                if not _api_ready():
                    raise
                print(f"Note: the local embedding model cannot be used ({str(e)[:90]}). Using the Gemini embeddings API.",
                      file=sys.stderr)
                backend = "api"
        if backend == "api":
            index, meta = _load_api_index()
            embedder = _ApiEmbedder(meta.get("model"), meta.get("dims"))
            RERANK = False                          # the reranker is a local torch model
        else:
            reranker = CrossEncoder(RERANK_MODEL, max_length=RERANK_MAX_LEN, device=dev) if RERANK else None
            index = _load_index()
        with open(os.path.join(INDEX_DIR, "chunks.json"), encoding="utf-8") as f:
            records = json.load(f)
        notes = _load_notes()
        if isinstance(index, np.ndarray) and len(index) != len(records):
            raise RuntimeError(f"The vector file has {len(index)} rows but chunks.json has {len(records)} chunks. "
                               + ("Run  python embed_index.py  again." if backend == "api" else "Rebuild the index (ingest)."))
        _embedder, _reranker, _records, _notes, _backend_used = embedder, reranker, records, notes, backend
        _index = index                      # set last: other threads only see a fully loaded state

def _timed(label, t0):
    if os.environ.get("DEBUG"):
        print(f"TIMING {label}: {time.time() - t0:.2f}s")

def _search(query, k):
    """Vector search. Returns [(similarity, record), ...] best first."""
    t0 = time.time()
    q = _embedder.encode([query], normalize_embeddings=True)
    sims, ids = _top_k(q, k)
    _timed("embed+search", t0)
    return [(float(s), _records[int(i)]) for s, i in zip(sims, ids) if i != -1]

def _scores(query, found):
    """Relevance score per candidate: reranker score, or the vector similarity when RERANK is off."""
    if not RERANK:
        return [s for s, _ in found]
    t0 = time.time()
    out = list(_reranker.predict([(query, f"{c['scheme']}: {c['text']}") for _, c in found], batch_size=8,
                                 show_progress_bar=False))
    _timed(f"rerank {len(found)} chunks", t0)
    return out

# ---------------------------------------------------------------------------
# Hindi / Hinglish questions: search with an English rewrite
# (bge-m3 matches romanised Hindi like "kisan ko kitna paisa milta hai" much worse than English)
# ---------------------------------------------------------------------------
_HI_STRONG = {"kya", "kitna", "kitni", "kitne", "hai", "hain", "milta", "milti", "milte", "mujhe", "mera", "meri",
              "mere", "kaise", "kaun", "nahi", "nhi", "chahiye", "batao", "bataiye", "paisa", "liye", "mein",
              "hum", "hamara", "hamare", "aap", "aapka"}
_HI_WEAK = {"ka", "ki", "ke", "ko", "se", "bhi"}
_rewrite_cache = {}

def _looks_hindi(q):
    if re.search(r"[\u0900-\u097F]", q):
        return True
    toks = re.sub(r"[^\w\s]", " ", q.lower()).split()
    return any(t in _HI_STRONG for t in toks) or sum(t in _HI_WEAK for t in toks) >= 2

def _english_query(question):
    """English rewrite of a Hindi/Hinglish question, used only for searching. English questions are returned
    unchanged (no extra model call). Set QUERY_REWRITE=off to skip."""
    if os.environ.get("QUERY_REWRITE", "on").lower() in ("off", "0", "false", "no") or not _looks_hindi(question):
        return question
    if question in _rewrite_cache:
        return _rewrite_cache[question]
    try:
        out = call_llm([
            {"role": "system", "content": "You turn questions about Indian government schemes into short, clear "
                                          "English search questions. Keep scheme names and numbers exactly. "
                                          "Output only the English question."},
            {"role": "user", "content": question}], fast=True).strip().strip('"')
        if 0 < len(out) < 300 and "\n" not in out:
            _rewrite_cache[question] = out
            if os.environ.get("DEBUG"):
                print(f"SEARCH QUERY: {question!r} -> {out!r}")
            return out
    except Exception:
        pass
    return question

# ---------------------------------------------------------------------------
# Acronyms and nicknames: "PMSBY", "KCC", "AAN" ... add the full scheme name to the search text.
# Vector search is weak on short acronyms that never appear in the scheme text.
# Sources: the brackets in scheme names, plus hand-written entries in aliases.json (project root).
# ---------------------------------------------------------------------------
_alias_map = None

def _aliases():
    global _alias_map
    if _alias_map is None:
        m = {}
        for names in scheme_catalog().values():
            for n in names:
                for inner in re.findall(r"\(([^)]*)\)", n):
                    for part in inner.split("/"):
                        key = re.sub(r"[^a-z0-9]", "", part.lower())
                        if len(key) >= 3:
                            m[key] = n
        try:
            with open("aliases.json", encoding="utf-8") as f:
                for k, v in json.load(f).items():
                    m[re.sub(r"[^a-z0-9]", "", k.lower())] = v
        except (OSError, ValueError):
            pass
        _alias_map = m
    return _alias_map

def _expand_aliases(query):
    m = _aliases()
    if not m:
        return query
    toks = {re.sub(r"[^a-z0-9]", "", t) for t in query.lower().split()}
    extra = list(dict.fromkeys(m[t] for t in toks if t in m and m[t].lower() not in query.lower()))
    if not extra:
        return query
    out = f"{query} ({'; '.join(extra)})"
    if os.environ.get("DEBUG"):
        print(f"SEARCH QUERY (aliases): {query!r} -> {out!r}")
    return out

_WANTS_FIGURES = re.compile(r"how much|amount|cover|benefit|premium|pension|instal+ment|rs\b|₹|lakh|limit|maximum|"
                            r"minimum|interest|rate|kitna|kitni|kitne|paisa|कितना|कितनी|कितने|राशि|लाभ", re.I)

def retrieve(question):
    _load()
    q_en = _expand_aliases(_english_query(question))
    found = _search(q_en, TOP_K)
    scores = _scores(q_en, found)
    ranked = sorted(zip(scores, [c for _, c in found]), key=lambda x: x[0], reverse=True)[:TOP_N]
    hits = [c for _, c in ranked]

    # Questions about amounts, premiums, limits and so on: the answer lives in the scheme's Benefits section,
    # which plain similarity search can miss. Add the top scheme's Benefits chunk if it is not already there.
    if hits and (_WANTS_FIGURES.search(question) or _WANTS_FIGURES.search(q_en)):
        extra = [c for c in scheme_sections(hits[0]["scheme"], ["Benefits"]) if all(c is not h for h in hits)]
        hits = hits + extra[:1]

    # Author/Update Notes of the top schemes always go to the model, first.
    top_schemes = []
    for c in hits:
        if c["scheme"] not in top_schemes:
            top_schemes.append(c["scheme"])
    notes = []
    for s in top_schemes[:NOTE_SCHEMES]:
        notes.extend(_notes.get(s, []))
    return hits, notes

def _section(raw, name, nxt):
    m = re.search(rf"{name}:\s*(.*?)(?=\n\s*{nxt}:|\Z)", raw, re.S)
    return m.group(1).strip() if m else ""

# ---------------------------------------------------------------------------
# Helpers used by chat.py
# ---------------------------------------------------------------------------
def all_scheme_names():
    _load()
    return sorted({r["scheme"] for r in _records})

def scheme_sections(scheme, prefixes):
    """Chunks of one scheme that start with one of the given headings (needs section chunking)."""
    _load()
    return [r for r in _records
            if r["scheme"] == scheme and any(r["text"].lstrip().startswith(p) for p in prefixes)]

def retrieve_schemes(query, max_schemes=6):
    """Best matching schemes for a query: [(score, best_chunk), ...], one entry per scheme."""
    _load()
    found = _search(_expand_aliases(query), RERANK_POOL)
    if not found:
        return []
    scores = _scores(query, found)
    best = {}
    for sc, (_, c) in zip(scores, found):
        if c["scheme"] not in best or sc > best[c["scheme"]][0]:
            best[c["scheme"]] = (float(sc), c)
    ranked = sorted(best.values(), key=lambda x: x[0], reverse=True)[:max_schemes]
    if os.environ.get("DEBUG"):
        print("SCHEME SCORES:", [(c["scheme"][:30], round(sc, 3)) for sc, c in ranked])
    limit = MIN_RELEVANCE if RERANK else MIN_SIM
    return [(sc, c) for sc, c in ranked if sc >= limit]

_NO_PARAMS = set()   # (model, parameter) pairs this provider rejected (remembered, so no repeat waits)
_EFFORT = {}         # model -> reasoning level that this model accepts

def _effort_for(model):
    """Reasoning level for a model: LLM_REASONING (minimal / low ...), or None when it is empty or 'off'."""
    e = _EFFORT.get(model, os.environ.get("LLM_REASONING"))
    return None if e is None or str(e).strip().lower() in ("", "off", "no", "false", "0") else e

def _llm_kwargs(model=None):
    kw = {"temperature": 0}
    effort = _effort_for(model)
    if effort:
        kw["reasoning_effort"] = effort
    for m, p in _NO_PARAMS:
        if m == model:
            kw.pop(p, None)
    return kw

_NEXT_LEVEL = {"none": "minimal", "minimal": "low", "low": "medium", "medium": "high"}

def _drop_rejected_param(e, model=None):
    """If the error says an optional setting is not allowed for this model, adjust it for that model only.
    A rejected reasoning level moves up one step (minimal -> low -> ...), a rejected temperature is dropped.
    True means: retry at once."""
    msg = _err_text(e).lower()
    if "thinking" in msg or "reasoning" in msg:
        cur = _effort_for(model)
        if cur and cur in _NEXT_LEVEL:
            _EFFORT[model] = _NEXT_LEVEL[cur]
            return True
        if (model, "reasoning_effort") not in _NO_PARAMS:
            _NO_PARAMS.add((model, "reasoning_effort"))
            return True
    if "temperature" in msg and (model, "temperature") not in _NO_PARAMS:
        _NO_PARAMS.add((model, "temperature"))
        return True
    return False

def _err_text(e):
    """The error message plus the body Google returned, which says WHY a request was rejected."""
    msg = str(e)
    try:
        body = e.response.text if getattr(e, "response", None) is not None else ""
    except Exception:
        body = ""
    body = " ".join(body.split())
    if body and body[:60] not in msg:
        msg += " | " + body[:400]
    return msg

def _fallbacks():
    """LLM_API_MODEL_FALLBACK may hold one model or several, separated by commas."""
    return [m.strip() for m in os.environ.get("LLM_API_MODEL_FALLBACK", "").split(",") if m.strip()]

def _busy(e):
    """True for overload / rate-limit style errors, where trying another model can help."""
    m = _err_text(e).lower()
    return any(k in m for k in ("503", "429", "overload", "unavailable", "resource_exhausted", "rate limit",
                                "timeout", "timed out", "connection error", "connection refused", "bad gateway",
                                "error code: 500", "error code: 502", "error code: 504", "internal error"))

def _make_client(key, base_url, timeout):
    from openai import OpenAI
    return OpenAI(api_key=key, base_url=base_url or None, timeout=timeout, max_retries=0)   # we retry ourselves

def _second_provider():
    """A separate provider (for example Groq) used only when every model of the main provider is busy."""
    key, model = os.environ.get("LLM_FALLBACK_API_KEY"), os.environ.get("LLM_FALLBACK_MODEL")
    if key and model:
        return {"key": key, "base_url": os.environ.get("LLM_FALLBACK_BASE_URL"), "model": model}
    return None

def _next_target(model, tried, on_second):
    """After a busy error: the next backup model of this provider, else the second provider; None = nothing left."""
    tried.add(model)
    if not on_second:
        nxt = next((m for m in _fallbacks() if m not in tried), None)
        if nxt:
            return ("model", nxt)
        sp = _second_provider()
        if sp:
            return ("provider", sp)
    return None

def _use_second(sp, timeout):
    """Client and model for the second provider. Its reasoning level comes from LLM_FALLBACK_REASONING (default: none)."""
    _EFFORT.setdefault(sp["model"], os.environ.get("LLM_FALLBACK_REASONING") or None)
    return _make_client(sp["key"], sp["base_url"], timeout), sp["model"]

def call_llm(messages, fast=False):
    """Hosted API if LLM_API_KEY is set (any OpenAI-compatible provider), else local Ollama.
    fast=True uses LLM_API_MODEL_FAST (a cheaper, quicker model) for small jobs such as routing, if it is set."""
    api_key = os.environ.get("LLM_API_KEY")
    if api_key:
        # small jobs (routing, query rewrite) must fail fast: the caller has a fallback
        timeout = float(os.environ.get("LLM_FAST_TIMEOUT", "20")) if fast else float(os.environ.get("LLM_TIMEOUT", "60"))
        tries = (2 if fast else 4) + len(_fallbacks()) + (1 if _second_provider() else 0)
        tried, on_second = set(), False
        client = _make_client(api_key, os.environ.get("LLM_BASE_URL"), timeout)
        model = (os.environ.get("LLM_API_MODEL_FAST") if fast else None) or os.environ["LLM_API_MODEL"]
        last = None
        for attempt in range(tries):
            try:
                r = client.chat.completions.create(model=model, messages=messages, **_llm_kwargs(model))
                if os.environ.get("DEBUG") and getattr(r, "usage", None):
                    print("TOKENS:", r.usage.prompt_tokens, r.usage.completion_tokens)
                return (r.choices[0].message.content or "").strip()
            except Exception as e:
                last = e
                if os.environ.get("DEBUG"):
                    print(f"LLM attempt {attempt + 1} failed ({model}): {_err_text(e)[:500]}")
                if _drop_rejected_param(e, model):
                    continue                          # retry straight away without that parameter
                if _busy(e):
                    nxt = _next_target(model, tried, on_second)
                    if nxt:                           # busy: go straight to the next backup, no waiting
                        if nxt[0] == "model":
                            model = nxt[1]
                        else:
                            client, model = _use_second(nxt[1], timeout)
                            on_second = True
                        continue
                time.sleep(5 * (attempt + 1))         # helps with free-tier rate limits
        raise RuntimeError(f"LLM API failed after {tries} tries: {_err_text(last)}")
    import ollama
    resp = ollama.chat(model=LLM_MODEL, messages=messages, options={"temperature": 0}, keep_alive="30m")
    return resp["message"]["content"].strip()

def stream_llm(messages):
    """Like call_llm, but yields the reply piece by piece as the model writes it."""
    api_key = os.environ.get("LLM_API_KEY")
    if api_key:
        tries = 4 + len(_fallbacks()) + (1 if _second_provider() else 0)
        tried, on_second = set(), False
        timeout = float(os.environ.get("LLM_TIMEOUT", "60"))
        client = _make_client(api_key, os.environ.get("LLM_BASE_URL"), timeout)
        model = os.environ["LLM_API_MODEL"]
        last = None
        for attempt in range(tries):
            started = False
            try:
                stream = client.chat.completions.create(model=model, messages=messages, stream=True,
                                                        **_llm_kwargs(model))
                for part in stream:
                    if not part.choices:
                        continue
                    piece = part.choices[0].delta.content
                    if piece:
                        started = True
                        yield piece
                return
            except Exception as e:
                if started:                      # cannot retry once text has been shown
                    raise RuntimeError(f"The reply was cut off: {e}")
                last = e
                if os.environ.get("DEBUG"):
                    print(f"LLM attempt {attempt + 1} failed ({model}): {_err_text(e)[:500]}")
                if _drop_rejected_param(e, model):
                    continue
                if _busy(e):
                    nxt = _next_target(model, tried, on_second)
                    if nxt:
                        if nxt[0] == "model":
                            model = nxt[1]
                        else:
                            client, model = _use_second(nxt[1], timeout)
                            on_second = True
                        continue
                time.sleep(5 * (attempt + 1))
        raise RuntimeError(f"LLM API failed after {tries} tries: {_err_text(last)}")
    import ollama
    for part in ollama.chat(model=LLM_MODEL, messages=messages, options={"temperature": 0},
                            stream=True, keep_alive="30m"):
        piece = part["message"]["content"]
        if piece:
            yield piece

# ---------------------------------------------------------------------------
# Answering one specific question (used by chat.py for "question" turns)
# ---------------------------------------------------------------------------
def _answer_prepare(question, reply_like=None, lang=None):
    hits, notes = retrieve(question)
    lang_line = ""
    if lang == "hi":
        lang_line = "Reply in Hindi (Devanagari script) only.\n"
    elif lang == "en":
        lang_line = "Reply in English only.\n"
    elif reply_like:
        lang_line = f'The user wrote: "{reply_like}". Reply in the language of that message.\n'
    parts = [f"[{n['scheme']}]\n{n['text']}" for n in notes]
    parts += [f"[{c['scheme']}]\n{c['text']}" for c in hits]
    context = "\n\n---\n\n".join(parts)
    if os.environ.get("DEBUG"):
        print("\n=== CONTEXT SENT TO MODEL ===\n" + context + "\n=== END ===\n")

    instruction = (
        f"CONTEXT:\n{context}\n\nQUESTION: {question}\n{lang_line}\n"
        "Reply in exactly this format:\n"
        "QUOTE: <copy word for word the sentences from the CONTEXT that answer the question>\n"
        "ANSWER: <2-3 lines. The ANSWER must agree with the QUOTE. "
        "If the QUOTE says a person is NOT excluded, say clearly that this person is not excluded by that rule.>"
    )
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": instruction},
    ]
    return messages, hits, notes

def _answer_finish(raw, hits, notes, lang=None):
    if os.environ.get("DEBUG"):
        print("=== RAW MODEL OUTPUT ===\n" + raw + "\n=== END ===\n")

    text = raw.split("ANSWER:", 1)[1].strip() if "ANSWER:" in raw else raw
    text = re.sub(r"\s*(?:Please verify on the official portal|कृपया आधिकारिक पोर्टल पर जाँच लें)[.।]?\s*$", "", text,
                  flags=re.I).strip()

    # Guardrail: with no Author Note available, make sure an "(excluding ...)" part
    # of the quoted rule is not lost from the final answer.
    if not notes:
        quote = _section(raw, "QUOTE", "ANSWER")
        for e in dict.fromkeys(re.findall(r"\((?:excluding|except)[^)]*\)", quote, flags=re.I)):
            inner = e.strip("()").strip()
            if inner.lower()[:20] not in text.lower():
                text += (f"\n\nयोजना के पाठ में अपवाद: {inner}." if lang == "hi"
                         else f"\n\nException in the scheme text: {inner}.")

    text += ("\n\nकृपया आधिकारिक पोर्टल पर जाँच लें।" if lang == "hi"
             else "\n\nPlease verify on the official portal.")

    sources, seen = [], set()
    for c in hits + notes:
        src = c.get("source", "")
        if src and src not in seen:
            seen.add(src)
            sources.append((c["scheme"], src))
    return text, sources

def answer(question, reply_like=None, lang=None):
    messages, hits, notes = _answer_prepare(question, reply_like, lang)
    return _answer_finish(call_llm(messages), hits, notes, lang)

def answer_stream(question, reply_like=None, lang=None):
    """Yields ("token", text) while the ANSWER part is written, then ("done", (text, sources)).
    The QUOTE part is not shown. The final text can add a footer or an exception line."""
    messages, hits, notes = _answer_prepare(question, reply_like, lang)
    raw, shown = "", 0
    for piece in stream_llm(messages):
        raw += piece
        if "ANSWER:" in raw:
            visible = raw.split("ANSWER:", 1)[1].lstrip()
            if len(visible) > shown:
                yield ("token", visible[shown:])
                shown = len(visible)
    yield ("done", _answer_finish(raw, hits, notes, lang))

# ---------------------------------------------------------------------------
# Command line: one question, no chat memory. For the full chat use:  python app\chat.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        print('Usage: python app\\rag.py "your question"   (for the chat with memory: python app\\chat.py)')
        sys.exit(1)
    text, sources = answer(question)
    print("\n" + text + "\n")
    print("Sources:")
    for name, url in sources:
        print(f"- {name}: {url}")