"""Single entry point for Sarkari Saathi.

Put this file in app/ and run it from anywhere:

    python app/main.py ui                      start the web app (Streamlit)
    python app/main.py chat                    chat in the terminal, with memory
    python app/main.py ask "your question"     one question, one answer
    python app/main.py ingest                  build the search index from the scheme files
    python app/main.py search "query"          show the best matching chunks (to test the index)
    python app/main.py status                  check that everything is in place
    python app/main.py llmtest                 test the AI models and API key in .env
    python app/main.py models                  list the models your API key can use
    python app/main.py doctor                  test that every library loads (finds what Windows blocks)
    python app/main.py embedcheck              check that the embedder reproduces the stored index vectors
"""
import os, sys, json, time, argparse, subprocess, runpy

APP_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(APP_DIR)
os.chdir(ROOT)                        # rag.py and ingest.py read "index/" relative to the project root
sys.path.insert(0, APP_DIR)

ENV_PATH = os.path.join(ROOT, ".env")

def load_env():
    """Load ROOT/.env into the environment (values already set are kept)."""
    path = os.path.join(ROOT, os.environ.get("ENV_FILE", ".env"))      # ENV_FILE lets you test another provider
    global ENV_PATH
    ENV_PATH = path
    try:
        from dotenv import load_dotenv
        load_dotenv(path)
        return
    except ImportError:
        pass
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))

def cmd_ui(args):
    ui = os.path.join(ROOT, "ui.py")
    if not os.path.exists(ui):
        sys.exit("ui.py not found in the project root.")
    cmd = [sys.executable, "-m", "streamlit", "run", ui] + args.extra
    return subprocess.call(cmd, cwd=ROOT)

def cmd_chat(args):
    runpy.run_module("chat", run_name="__main__")      # runs the terminal chat in chat.py

def cmd_ask(args):
    import rag
    question = " ".join(args.question).strip()
    if not question:
        sys.exit('Usage: python app/main.py ask "your question"')
    text, sources = rag.answer(question)
    print("\n" + text + "\n")
    print("Sources:")
    for name, url in sources:
        print(f"- {name}: {url}")

def cmd_ingest(args):
    if args.chunking:
        os.environ["CHUNKING"] = args.chunking          # must be set before ingest is imported
    import ingest
    ingest.build()

def cmd_search(args):
    import ingest
    query = " ".join(args.query).strip()
    if not query:
        sys.exit('Usage: python app/main.py search "query"')
    ingest.search(query)

def cmd_llmtest(args):
    """Sends one tiny request to each configured model and prints the result or Google's reason for refusing."""
    key = os.environ.get("LLM_API_KEY")
    if not key:
        print("LLM_API_KEY is not set, so the app would use local Ollama. Add it to .env and try again.")
        return 1
    note = ""
    if key != key.strip() or any(c in key for c in " \"'"):
        note = "  <- contains a space or quote: remove it in .env"
    print(f"API key: {len(key)} characters, starts with {key[:4]!r}{note}")
    import rag
    from openai import OpenAI
    client = OpenAI(api_key=key, base_url=os.environ.get("LLM_BASE_URL") or None, timeout=30, max_retries=0)
    models = [("main", os.environ.get("LLM_API_MODEL")), ("fast", os.environ.get("LLM_API_MODEL_FAST"))]
    backups = rag._fallbacks()
    models += [(f"backup{i + 1}" if len(backups) > 1 else "backup", m) for i, m in enumerate(backups)]
    if not backups:
        models.append(("backup", None))
    sp = rag._second_provider()
    client2 = None
    if sp:
        client2 = OpenAI(api_key=sp["key"], base_url=sp["base_url"] or None, timeout=30, max_retries=0)
        models.append(("second", sp["model"]))
    ok = True
    for label, model in models:
        if not model:
            print(f"{label:6} (not set)")
            continue
        t0 = time.time()
        use = client2 if label == "second" else client
        if label == "second":
            rag._EFFORT.setdefault(model, os.environ.get("LLM_FALLBACK_REASONING") or None)
        for _ in range(3):
            try:
                r = use.chat.completions.create(model=model, messages=[{"role": "user", "content": "Say hi in one word"}],
                                                   **rag._llm_kwargs(model))
                text = (r.choices[0].message.content or "").strip()[:40]
                level = rag._EFFORT.get(model)
                extra = f"  (this model needed reasoning level {level!r}; the app now adjusts it automatically)" if level else ""
                print(f"{label:6} {model}: OK in {time.time() - t0:.1f}s -> {text!r}{extra}")
                break
            except Exception as e:
                if rag._drop_rejected_param(e, model):
                    continue
                ok = False
                print(f"{label:6} {model}: FAILED -> {rag._err_text(e)[:500]}")
                break
    return 0 if ok else 1

def cmd_models(args):
    """Lists the chat models that the provider in .env (or ENV_FILE) says this API key can use."""
    key = os.environ.get("LLM_API_KEY")
    if not key:
        print("LLM_API_KEY is not set.")
        return 1
    from openai import OpenAI
    client = OpenAI(api_key=key, base_url=os.environ.get("LLM_BASE_URL") or None, timeout=30, max_retries=0)
    try:
        ids = sorted(x.id for x in client.models.list())
    except Exception as e:
        import rag
        print("Could not list the models:", rag._err_text(e)[:400])
        return 1
    skip = ("whisper", "tts", "guard", "embed", "orpheus", "playai", "imagen", "veo", "image")
    shown = [i for i in ids if not any(s in i.lower() for s in skip)]
    print(f"Provider: {os.environ.get('LLM_BASE_URL') or 'default URL'}")
    print(f"{len(shown)} chat models available to this key ({len(ids) - len(shown)} speech / safety / other models hidden):")
    for i in shown:
        print("  ", i)
    return 0

def cmd_doctor(args):
    """Imports each library the app needs in a separate process and names the file Windows blocked, if any."""
    import re as _re
    mods = ["numpy", "faiss", "torch", "transformers", "sentence_transformers", "sklearn", "openai", "streamlit"]
    blocked, results = False, {}
    print("Testing each library (torch can take 10 to 20 seconds)...")
    for name in mods:
        t0 = time.time()
        p = subprocess.run([sys.executable, "-c", f"import {name}"], capture_output=True, text=True)
        if p.returncode == 0:
            results[name] = True
            print(f"  {name:22} OK ({time.time() - t0:.1f}s)")
            continue
        results[name] = False
        err = p.stderr
        hit = _re.search(r'Error loading "([^"]+)"', err)
        last = (err.strip().splitlines() or ["(no message)"])[-1]
        print(f"  {name:22} FAILED -> {last[:240]}")
        if hit:
            print(f"  {'':22} blocked file: {hit.group(1)}")
        if "application control" in err.lower() or "4551" in err:
            blocked = True
    print()
    if blocked:
        print("Windows Application Control (Smart App Control or an organisation policy) is blocking a file listed above.")
        print("Fixes: see the steps in the chat, or run the project in Docker / WSL / Google Colab, which Windows does not police.")
    if not results.get("faiss", True) and results.get("numpy", True):
        print("faiss alone failing is fine: run  python convert_index.py  and the app searches with numpy instead.")
    if not results.get("sentence_transformers", True) and results.get("transformers", True) and results.get("torch", True):
        print("sentence_transformers is blocked, but torch and transformers work: the app uses them directly (reranker off).")
        print("Optional: try  pip install --force-reinstall --no-cache-dir scikit-learn  to get sentence_transformers back.")
        needed = ["numpy", "torch", "transformers", "openai"]
    else:
        needed = ["numpy", "torch", "sentence_transformers", "openai"]
    bad = [n for n in needed if not results.get(n, True)]
    print("All needed libraries load." if not bad else f"Still broken: {', '.join(bad)}")
    return 1 if bad else 0

def cmd_embedcheck(args):
    """Checks that the embedder in use reproduces the vectors stored in the index (cosine should be above 0.99)."""
    import numpy as np
    import rag
    rag._load()
    path = os.path.join(ROOT, "index", "chunks.json")
    with open(path, encoding="utf-8") as f:
        recs = json.load(f)
    api = rag._backend_used == "api"
    vec_path = os.path.join(ROOT, "index", "vectors_api.npy" if api else "vectors.npy")
    if os.path.exists(vec_path):
        stored = np.load(vec_path)
        get = lambda i: stored[i]
    else:
        get = lambda i: rag._index.reconstruct(int(i))
    def embed_text(r):
        label = ", ".join(x for x in (r.get("category", ""), r.get("also", "")) if x)
        prefix = f"{r['scheme']} ({label})" if label else r["scheme"]
        return f"{prefix}: {r['text']}"
    ids = sorted({0, len(recs) // 4, len(recs) // 2, 3 * len(recs) // 4, len(recs) - 1})
    texts = [embed_text(recs[i]) for i in ids]
    new = rag._embedder.encode(texts, normalize_embeddings=True, task="document") if api else rag._embedder.encode(texts, normalize_embeddings=True)
    kind = "Gemini embeddings API" if api else ("sentence_transformers" if rag.SentenceTransformer is not None else "transformers fallback")
    print(f"Embedder in use: {kind}")
    worst = 1.0
    for j, i in enumerate(ids):
        c = float(np.dot(new[j], get(i)))
        worst = min(worst, c)
        print(f"  chunk {i:4}: cosine with the stored vector = {c:.4f}")
    if worst > 0.99:
        print("OK: the embedder matches the index.")
        return 0
    print("MISMATCH: the embedder does not reproduce the stored vectors. Do not trust search results until this is fixed.")
    return 1

def cmd_status(args):
    ok = True
    print(f"Project root: {ROOT}")
    # each file must contain what it should: catches a file pasted into the wrong place
    try:
        import faiss  # noqa: F401
        print("  search engine: faiss OK")
    except Exception as e:
        has_vec = os.path.exists(os.path.join(ROOT, "index", "vectors.npy"))
        print(f"  search engine: faiss BLOCKED ({str(e)[:70]})")
        print("    -> numpy fallback ready (index/vectors.npy found)" if has_vec
              else "    -> index/vectors.npy MISSING: run  python convert_index.py")
        ok = ok and has_vec
    backend = os.environ.get("EMBED_BACKEND", "local").lower()
    has_api = os.path.exists(os.path.join(ROOT, "index", "vectors_api.npy"))
    if backend == "api":
        print(f"  embeddings: Gemini API (EMBED_BACKEND=api), API vectors {'found' if has_api else 'MISSING: run  python embed_index.py'}")
        ok = ok and has_api
    else:
        print(f"  embeddings: local bge-m3; API vectors {'found: the app switches to them by itself if torch is blocked' if has_api else 'not built (run  python embed_index.py  so the app survives a torch block)'}")
    # (written as two pieces so that main.py itself never contains the full marker text)
    markers = [("app/main.py", "def cmd_" + "status"), ("app/evaluate.py", "def retrieval_" + "checks"),
               ("app/rag.py", "def scheme_" + "catalog"), ("app/chat.py", "def chat_" + "stream"),
               ("app/ingest.py", "def section_" + "chunks"), ("ui.py", "def page_" + "chat")]
    for rel, marker in markers:
        path = os.path.join(ROOT, *rel.split("/"))
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                good = marker in f.read()
            print(f"  {rel}: {'OK' if good else 'WRONG CONTENT: this file does not look like ' + rel + ' (wrong code pasted in?)'}")
        except OSError:
            print(f"  {rel}: MISSING")
            if rel != "app/evaluate.py":
                ok = False
    print(f"Settings file: {os.path.basename(ENV_PATH)} ({'found' if os.path.exists(ENV_PATH) else 'NOT FOUND, check the name: Windows may add .txt'})")
    for name in ("schemes.faiss", "chunks.json", "notes.json", "manifest.json"):
        path = os.path.join(ROOT, "index", name)
        here = os.path.exists(path)
        ok = ok and (here or name == "notes.json")
        print(f"  index/{name}: {'found' if here else 'MISSING'}")
    try:
        with open(os.path.join(ROOT, "index", "manifest.json"), encoding="utf-8") as f:
            m = json.load(f)
        print(f"  built from: {m.get('data', 'unknown')} | chunking: {m.get('chunking')} | "
              f"{m.get('schemes')} schemes, {m.get('chunks')} chunks")
    except (OSError, ValueError):
        pass
    if os.environ.get("LLM_API_KEY"):
        print(f"LLM: hosted API, model {os.environ.get('LLM_API_MODEL', '(LLM_API_MODEL not set!)')}"
              f", base url {os.environ.get('LLM_BASE_URL') or 'provider default'}")
        ok = ok and bool(os.environ.get("LLM_API_MODEL"))
    else:
        print("LLM: local Ollama (LLM_API_KEY is not set; the model name is in rag.py)")
    fb = os.environ.get("LLM_API_MODEL_FALLBACK")
    if os.environ.get("LLM_API_KEY"):
        print(f"Backup model: {fb or 'not set (add LLM_API_MODEL_FALLBACK to .env to survive 503 / 429 errors)'}")
    if os.environ.get("LLM_API_KEY"):
        sp = os.environ.get("LLM_FALLBACK_MODEL") if os.environ.get("LLM_FALLBACK_API_KEY") else None
        print(f"Second provider: {sp + ' at ' + (os.environ.get('LLM_FALLBACK_BASE_URL') or 'default URL') if sp else 'not set (optional: LLM_FALLBACK_API_KEY, LLM_FALLBACK_BASE_URL, LLM_FALLBACK_MODEL)'}")
    print(f"Search settings: RERANK={os.environ.get('RERANK', 'on (default)')} | TOP_N={os.environ.get('TOP_N', '5 (default)')} "
          f"| QUERY_REWRITE={os.environ.get('QUERY_REWRITE', 'on (default)')} | LLM_REASONING={os.environ.get('LLM_REASONING', 'not set')}")
    print(f"aliases.json: {'found' if os.path.exists(os.path.join(ROOT, 'aliases.json')) else 'missing (optional)'}")
    print(f"ui.py: {'found' if os.path.exists(os.path.join(ROOT, 'ui.py')) else 'MISSING'}")
    print(f".streamlit/config.toml: "
          f"{'found' if os.path.exists(os.path.join(ROOT, '.streamlit', 'config.toml')) else 'MISSING (theme will not load)'}")
    print("\nAll good." if ok else "\nFix the items marked MISSING or not set. If the index is missing, run: "
          "python app/main.py ingest")
    return 0 if ok else 1

def build_parser():
    p = argparse.ArgumentParser(prog="main.py", description="Sarkari Saathi: government scheme assistant")
    sub = p.add_subparsers(dest="command")

    s = sub.add_parser("ui", help="start the web app")
    s.add_argument("extra", nargs=argparse.REMAINDER, help="extra options passed to streamlit")
    s.set_defaults(func=cmd_ui)

    s = sub.add_parser("chat", help="chat in the terminal")
    s.set_defaults(func=cmd_chat)

    s = sub.add_parser("ask", help="ask one question")
    s.add_argument("question", nargs="+")
    s.set_defaults(func=cmd_ask)

    s = sub.add_parser("ingest", help="build the search index")
    s.add_argument("--chunking", choices=["section", "fixed"], help="chunking method (default: section)")
    s.set_defaults(func=cmd_ingest)

    s = sub.add_parser("search", help="test the index with a query")
    s.add_argument("query", nargs="+")
    s.set_defaults(func=cmd_search)

    s = sub.add_parser("embedcheck", help="check that the embedder reproduces the stored index vectors")
    s.set_defaults(func=cmd_embedcheck)

    s = sub.add_parser("doctor", help="test that every library loads (finds what Windows blocks)")
    s.set_defaults(func=cmd_doctor)

    s = sub.add_parser("models", help="list the models your API key can use")
    s.set_defaults(func=cmd_models)

    s = sub.add_parser("llmtest", help="test the AI models in .env (key, main, fast, backup)")
    s.set_defaults(func=cmd_llmtest)

    s = sub.add_parser("status", help="check files and settings")
    s.set_defaults(func=cmd_status)
    return p

def main():
    load_env()
    argv = sys.argv[1:]
    if argv and argv[0] == "ui":                  # everything after "ui" goes straight to streamlit
        return cmd_ui(argparse.Namespace(extra=argv[1:])) or 0
    parser = build_parser()
    args = parser.parse_args()
    if not getattr(args, "func", None):
        parser.print_help()
        return 0
    return args.func(args) or 0

if __name__ == "__main__":
    sys.exit(main())