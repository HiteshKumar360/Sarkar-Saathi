"""Evaluation for Sarkari Saathi.

    set EVAL_MODE=retrieval   search only, no model calls (fast)            [default]
    set EVAL_MODE=full        search + one answer from rag.answer()         (needs the LLM_ settings)
    set EVAL_MODE=app         the whole chat pipeline (router, flows, language), one fresh chat per question
    set EVAL_LABEL=final3     results go to tests\\results_final3.csv        [default: the mode name]
    set EVAL_PAUSE=5          seconds to wait between model calls (free tiers); 0 with a paid key
    set EVAL_QUESTIONS=...    another questions file                        [default: tests\\questions.csv]

    python app\\evaluate.py

How a keyword is matched (columns must_contain_any and same_chunk_also, words separated by |):
  - whole words only, any case:   "3" does not match "3000" or "2026";   "tax" does not match "syntax"
  - numbers keep their commas:    "6,000" and "6000" are different keywords, list both
  - a trailing * means "starts with":   "penal*" matches penalty and penalties;   "instal*" matches installment
  - 1-3 capital letters are case-sensitive:   "SC" does not match "scheme"

"fact_in_context" is strict: one retrieved chunk of the EXPECTED scheme must contain a keyword, and, if the
column same_chunk_also is filled, all of those words as well, in that same chunk.
"""
import os, sys, re, csv, json, time

APP_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(APP_DIR)
os.chdir(ROOT)                       # "index/" and "tests/" are relative to the project root
sys.path.insert(0, APP_DIR)

ENV_PATH, ENV_FOUND = "", True

def load_env():
    """Load ROOT/.env into the environment (values already set are kept)."""
    path = os.path.join(ROOT, os.environ.get("ENV_FILE", ".env"))      # ENV_FILE lets you test another provider
    global ENV_PATH, ENV_FOUND
    ENV_PATH, ENV_FOUND = path, os.path.exists(path)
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

load_env()                           # before importing rag: it reads RERANK, TOP_N, ... when imported
try:
    sys.stdout.reconfigure(errors="replace")
except Exception:
    pass

MODE = os.environ.get("EVAL_MODE", "retrieval").lower()
LABEL = os.environ.get("EVAL_LABEL", MODE)
PAUSE = float(os.environ.get("EVAL_PAUSE", "5"))
QUESTIONS = os.environ.get("EVAL_QUESTIONS", os.path.join("tests", "questions.csv"))

# What counts as a refusal when the question has no answer in the data
REFUSAL_PHRASES = ["do not have", "don't have", "no information", "cannot answer", "can't answer", "could not find",
                   "couldn't find", "won't guess", "not in my data", "i can only help", "unable to",
                   "does not mention", "do not mention", "not mentioned", "does not state", "not specified",
                   "not provided", "does not give", "not listed", "no deadline"]

# ---------------------------------------------------------------------------
# Keyword matching
# ---------------------------------------------------------------------------
_cache = {}

def pattern(kw):
    if kw in _cache:
        return _cache[kw]
    word = kw.strip()
    prefix = word.endswith("*")
    if prefix:
        word = word[:-1]
    body = r"\s+".join(re.escape(w) for w in word.split())
    left = r"(?<![A-Za-z0-9])(?<![0-9][,.])"                     # not inside a word or a number like 4,40,000
    right = "" if prefix else r"(?![A-Za-z0-9])(?![,.][0-9])"
    flags = 0 if (word.isalpha() and word.isupper() and len(word) <= 3) else re.I
    _cache[kw] = re.compile(left + body + right, flags)
    return _cache[kw]

def split_words(s):
    return [x.strip() for x in str(s or "").split("|") if x.strip()]

def has_any(text, words):
    return any(pattern(w).search(text) for w in words)

def has_all(text, words):
    return all(pattern(w).search(text) for w in words)

# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------
def retrieval_checks(hits, notes, expected, words, also):
    exp = expected.lower()
    scheme_ok = any(exp in c["scheme"].lower() for c in hits)
    pool = [c for c in hits + notes if exp in c["scheme"].lower()]
    fact_ok = any(has_any(c["text"], words) and has_all(c["text"], also) for c in pool)
    return scheme_ok, fact_ok

def answer_check(text, words, refusal):
    if refusal:
        low = text.lower()
        return any(p in low for p in REFUSAL_PHRASES) or has_any(text, words)
    return has_any(text, words)

def flag(v):
    return "-" if v is None else ("OK" if v else "MISS")

def cell(v):
    return "" if v is None else str(bool(v))

def read_questions():
    with open(QUESTIONS, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

# ---------------------------------------------------------------------------
def main():
    if MODE not in ("retrieval", "full", "app"):
        sys.exit("EVAL_MODE must be retrieval, full or app")
    rows = read_questions()
    import rag
    try:
        with open(os.path.join("index", "manifest.json"), encoding="utf-8") as f:
            print("Index:", json.load(f))
    except (OSError, ValueError):
        print("Index: manifest not found")
    print(f"Settings file: {os.path.basename(ENV_PATH)} ({'found' if ENV_FOUND else 'NOT FOUND'})")
    if not ENV_FOUND:
        print("  Check the file name: Windows may have saved it as .env.groq.txt. Run:  dir /a .env*")
    if MODE != "retrieval":
        if os.environ.get("LLM_API_KEY"):
            print(f"LLM: hosted API | model {os.environ.get('LLM_API_MODEL')} | "
                  f"base url {os.environ.get('LLM_BASE_URL') or 'provider default'}")
        else:
            print("LLM: local Ollama, because LLM_API_KEY is not set. Answers will fail unless Ollama is running.")
    print(f"Mode: {MODE} | label: {LABEL}\n")

    chat = None
    if MODE == "app":
        import chat

    out, counts = [], {"scheme": [0, 0], "fact": [0, 0], "answer": [0, 0]}
    failed = []
    for n, r in enumerate(rows, 1):
        q = r["question"].strip()
        expected = (r.get("expected_scheme") or "").strip()
        words = split_words(r.get("must_contain_any"))
        also = split_words(r.get("same_chunk_also"))
        refusal = (r.get("expect_refusal") or "").strip().lower() in ("yes", "y", "true", "1")

        scheme_ok = fact_ok = ans_ok = None
        text, retrieved, secs = "", [], 0.0
        try:
            if MODE in ("retrieval", "full"):
                t0 = time.time()
                hits, notes = rag.retrieve(q)
                if MODE == "retrieval":
                    secs = time.time() - t0
                retrieved = list(dict.fromkeys(c["scheme"] for c in hits))
                if expected and not refusal:
                    scheme_ok, fact_ok = retrieval_checks(hits, notes, expected, words, also)
            if MODE == "full":
                t0 = time.time()
                text, _sources = rag.answer(q)
                secs = time.time() - t0
            elif MODE == "app":
                t0 = time.time()
                reply = chat.chat(q, chat.ChatMemory())
                secs = time.time() - t0
                text = reply["text"]
                retrieved = list(dict.fromkeys(name for name, _ in reply.get("sources", [])))
                if expected and not refusal:
                    scheme_ok = any(expected.lower() in name.lower() for name in retrieved)
            if MODE != "retrieval":
                ans_ok = answer_check(text, words, refusal)
        except Exception as e:                              # keep going: one failure should not stop the run
            text = f"ERROR: {e}"
            if MODE != "retrieval":
                ans_ok = False

        for key, v in (("scheme", scheme_ok), ("fact", fact_ok), ("answer", ans_ok)):
            if v is not None:
                counts[key][1] += 1
                counts[key][0] += bool(v)
        if (scheme_ok is False) or (fact_ok is False) or (ans_ok is False):
            failed.append((n, q))
        print(f"{n:2d}. scheme={flag(scheme_ok):<4} fact_in_context={flag(fact_ok):<4} "
              f"answer={flag(ans_ok):<4} ({secs:.0f}s)  {q}", flush=True)
        if text.startswith("ERROR:"):
            print(f"      {text[:240]}", flush=True)
        out.append({"question": q, "scheme_ok": cell(scheme_ok), "fact_in_context": cell(fact_ok),
                    "answer_keyword_ok": cell(ans_ok), "seconds": f"{secs:.1f}", "manual_ok": "",
                    "answer": text, "retrieved": "; ".join(retrieved)})
        if MODE != "retrieval" and PAUSE > 0 and n < len(rows):
            time.sleep(PAUSE)

    print("\n=== Summary ===")
    print(f"Right scheme in the top results:        {counts['scheme'][0]}/{counts['scheme'][1]}")
    print(f"Needed fact present in retrieved text:  {counts['fact'][0]}/{counts['fact'][1]}"
          f"   (strict: whole words, in the expected scheme's chunks)")
    if MODE != "retrieval":
        print(f"Answer has the expected keyword:        {counts['answer'][0]}/{counts['answer'][1]}"
              f"   (keyword check; read the answers yourself)")
    if failed:
        print("\nNot OK:")
        for n, q in failed:
            print(f"  {n:2d}. {q}")
    os.makedirs("tests", exist_ok=True)
    path = os.path.join("tests", f"results_{LABEL}.csv")
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["question", "scheme_ok", "fact_in_context", "answer_keyword_ok",
                                          "seconds", "manual_ok", "answer", "retrieved"])
        w.writeheader()
        w.writerows(out)
    print(f"\nSaved {path}")
    if MODE != "retrieval":
        print("Open it, read each answer against the scheme text, and fill the manual_ok column (y / n).")

if __name__ == "__main__":
    main()