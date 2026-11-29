import os, re, sys, json, difflib
import rag

BOT_NAME = "Sarkari Saathi"
PROFILE_KEYS = ["category", "gender", "age", "state", "education", "course", "income",
                "occupation", "disability", "marital_status", "religion"]
INTENTS = ["discover", "details", "recommend", "apply", "question", "other"]

# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------
class ChatMemory:
    """Short-term memory of one chat. It is kept only in this session."""

    def __init__(self, max_turns=10):
        self.max_turns = max_turns
        self.turns = []          # {"q", "a", "sources", "intent", "note"}
        self.profile = {}        # facts the user told us
        self.name = None
        self.topic = None        # what the user is looking for, e.g. "scholarships for post graduate students"
        self.focus = None        # scheme being discussed
        self.candidates = []     # schemes we offered last
        self.top_pick = None     # the best match named in the last recommendation
        self.force_lang = None   # "en" or "hi" for one turn, set when the user asks to switch language

    def add(self, q, reply):
        self.turns.append({"q": q, "a": reply["text"], "sources": reply.get("sources", []),
                           "intent": reply.get("intent", ""), "note": reply.get("note", "")})
        self.turns = self.turns[-self.max_turns:]

    def update_profile(self, facts):
        for k, v in (facts or {}).items():
            if k in PROFILE_KEYS and v not in (None, "", "null", "unknown", "none"):
                self.profile[k] = str(v).strip()[:60]

    def clear(self):
        self.__init__(self.max_turns)

def profile_text(profile):
    return "; ".join(f"{k}: {v}" for k, v in profile.items()) or "nothing yet"

# ---------------------------------------------------------------------------
# Scheme names without loading the models
# ---------------------------------------------------------------------------
def _all_names():
    """All scheme names. Uses the light catalog (chunks.json only); falls back to rag.all_scheme_names()."""
    try:
        names = sorted({n for v in rag.scheme_catalog().values() for n in v})
        if names:
            return names
    except Exception:
        pass
    return rag.all_scheme_names()

# ---------------------------------------------------------------------------
# Language and small talk (fixed replies, so nothing can be made up)
# ---------------------------------------------------------------------------
HINGLISH = {"namaste", "namaskar", "pranam", "shukriya", "shukria", "dhanyavad", "dhanyawad",
            "dhanyavaad", "kaise", "kaun", "aapka", "aap", "tum", "tumhara", "accha", "acha",
            "theek", "thik", "alvida", "kya"}
ADDRESS = {"sarkari", "saathi", "bot", "ji", "sir", "madam", "friend", "bhai", "dost", "there",
           "all", "everyone", "assistant", "साथी", "सरकारी", "जी"}
GREET_CORE = {"hi", "hello", "hey", "hii", "hiii", "hiiii", "helo", "hlo", "namaste", "namaskar",
              "pranam", "hola", "नमस्ते", "नमस्कार", "हेलो", "हाय", "प्रणाम", "morning", "afternoon",
              "evening", "gm", "सुप्रभात"}
GREET_FILL = {"good"}
THANKS_CORE = {"thanks", "thank", "thankyou", "thx", "tysm", "ty", "thnx", "shukriya", "shukria",
               "dhanyavad", "dhanyawad", "dhanyavaad", "धन्यवाद", "शुक्रिया", "थैंक्यू", "थैंक", "आभार"}
THANKS_FILL = {"you", "so", "much", "very", "a", "lot", "ok", "okay", "great", "really", "again",
               "dear", "bro", "for", "your", "the", "help", "info", "information", "that", "was",
               "helpful", "nice", "good", "bahut", "bohot", "बहुत", "आपका", "sab"}
BYE_CORE = {"bye", "goodbye", "alvida", "tata", "ciao", "byee", "byebye", "अलविदा"}
BYE_FILL = {"ok", "okay", "good", "night", "see", "you", "later", "ya", "take", "care", "for",
            "now", "bye", "फिर", "मिलेंगे"}
HOW_ARE_YOU = {"how are you", "how r u", "how are you doing", "kaise ho", "kaise hain aap",
               "aap kaise hain", "aap kaise ho", "क्या हाल है", "आप कैसे हैं", "कैसे हो",
               "whats up", "what's up", "sup", "wassup", "how do you do"}
WHO_ARE_YOU = {"who are you", "what are you", "what is your name", "whats your name",
               "what's your name", "your name", "tum kaun ho", "aap kaun hain", "aapka naam kya hai",
               "tumhara naam kya hai", "what can you do", "what do you do", "help", "help me",
               "how can you help", "how can you help me", "can you help me", "what can u do",
               "kya kar sakte ho", "aap kya kar sakte hain", "तुम कौन हो", "आप कौन हैं",
               "आपका नाम क्या है", "आप क्या कर सकते हैं", "मदद करो", "मदद"}
ACK = {"ok", "okay", "k", "kk", "fine", "alright", "cool", "nice", "great", "got", "it", "hmm", "hm",
       "accha", "acha", "theek", "thik", "hai", "ji", "gaya", "gya", "ठीक", "अच्छा", "ओके"}

def _tokens(msg):
    return re.sub(r"[^\w\s\u0900-\u097F]", " ", msg.lower()).split()

HINGLISH |= {"hai", "hain", "mujhe", "mera", "meri", "mere", "nahi", "nhi", "chahiye", "batao", "bataiye",
             "bataye", "liye", "mein", "hum", "hamara", "hamare", "karo", "kijiye", "wala", "wali", "kaam"}
HINGLISH_WEAK = {"ka", "ki", "ke", "ko", "se", "bhi"}     # only count when two or more appear

def _is_hindi(msg):
    """Hindi (Devanagari) or Hinglish. Words like KISAN or YOJANA alone do not count: they appear in English text too."""
    if re.search(r"[\u0900-\u097F]", msg):
        return True
    toks = _tokens(msg)
    return any(t in HINGLISH for t in toks) or sum(t in HINGLISH_WEAK for t in toks) >= 2

_LANG_FILLER = {"please", "pls", "plz", "in", "me", "mein", "mai", "main", "only", "reply", "answer", "speak",
                "write", "say", "it", "again", "now", "can", "you", "could", "kindly", "batao", "bataiye",
                "likho", "likhiye", "karo", "kijiye", "bolo", "boliye", "jawab", "do", "dijiye", "the", "to",
                "में", "कृपया", "बताओ", "बताइए", "लिखो", "जवाब", "दो", "दीजिए", "कीजिए", "बोलो", "ही", "सिर्फ", "फिर", "से"}

def language_request(msg):
    """"en" or "hi" when the message only asks to switch the reply language (e.g. "english please"), else None."""
    toks = _tokens(msg.lower().replace("\u093c", ""))
    if not toks or len(toks) > 7:
        return None
    for lang, words in (("en", {"english", "अंग्रेजी"}), ("hi", {"hindi", "हिंदी", "हिन्दी"})):
        if any(t in words for t in toks) and all(t in words or t in _LANG_FILLER for t in toks):
            return lang
    return None

def _reply_hindi(msg, memory=None):
    """Which language to answer in: an explicit request for this turn wins, otherwise the language of the message."""
    forced = getattr(memory, "force_lang", None)
    if forced:
        return forced == "hi"
    return _is_hindi(msg)

SCHEME_WORDS = re.compile(r"\b(schemes?|yojana|yojna|scholarships?|pension|subsid(?:y|ies)|loans?|insurance|grants?|benefits?)\b"
                          r"|योजना", re.I)

def _topic_phrase(a, msg):
    """Short phrase for "I could not find a scheme for ..." (the router's topic, else the question trimmed)."""
    if a.get("topic"):
        return str(a["topic"]).strip()
    q = re.sub(r"[?!.]+$", "", (a.get("query") or msg).strip())
    q = re.sub(r"^(?:(?:are there|is there|do you have|any|which|what|show me|tell me about|tell me)\s+)*"
               r"(?:government\s+)?(?:schemes?|yojanas?)\s*(?:for|about|on|regarding|related to)?\s*", "", q, flags=re.I)
    return q or msg

def extract_name(msg):
    m = re.search(r"\b(?:my name is|my name's|call me|mera naam|mera nam)\s+([A-Za-z\u0900-\u097F]+)",
                  msg, re.I) or re.search(r"(?:मेरा नाम)\s+([\u0900-\u097F]+)", msg)
    if not m:
        return None
    name = m.group(1)
    if name.lower() in {"is", "hai", "he", "h", "the"}:
        return None
    return name.title() if name.isascii() else name

def _with_name(text, name, comma=False):
    return text.replace("{n}", (", " + name if comma else " " + name) if name else "")

def _small_talk_reply(kind, hindi, name):
    n_schemes = 0
    if kind == "who":
        n_schemes = len(_all_names())       # light lookup: does not load the embedding models
    R = {
        "greeting": (
            "Hi{n}! I'm Sarkari Saathi, your guide to Indian government schemes. You can ask me things like "
            "\"Are there any schemes for post graduate students?\" or \"Can a government employee get PM Kisan?\". "
            "I can explain who is eligible, what you get and how to apply. What would you like to know?",
            "नमस्ते{n}! मैं सरकारी साथी हूँ, भारत सरकार की योजनाओं में आपका मार्गदर्शक। आप पूछ सकते हैं, जैसे "
            "\"क्या पोस्ट ग्रेजुएट छात्रों के लिए कोई योजना है?\" मैं बता सकता हूँ कि कौन पात्र है, क्या लाभ मिलता है "
            "और आवेदन कैसे करें। आप क्या जानना चाहेंगे?"),
        "thanks": (
            "You're welcome{n}! If you have any other question about government schemes, just ask.",
            "आपका स्वागत है{n}! सरकारी योजनाओं के बारे में कोई और सवाल हो तो बेझिझक पूछिए।"),
        "bye": (
            "Goodbye{n}! Take care, and come back any time you need help with a scheme.",
            "अलविदा{n}! अपना ध्यान रखिए, योजनाओं से जुड़ी मदद के लिए कभी भी लौट आइए।"),
        "how": (
            "I'm doing well, thank you! How can I help you with government schemes today?",
            "मैं ठीक हूँ, धन्यवाद! आज मैं सरकारी योजनाओं में आपकी क्या मदद कर सकता हूँ?"),
        "who": (
            f"I'm Sarkari Saathi. I answer questions about Indian government schemes using official scheme text "
            f"(I currently know {n_schemes} schemes). I can list schemes for a group of people, suggest the ones that "
            f"fit your details, and guide you through applying. I only use my own data, and if I don't know something "
            f"I will say so instead of guessing.",
            f"मैं सरकारी साथी हूँ। मैं सरकारी योजनाओं के आधिकारिक विवरण से आपके सवालों के जवाब देता हूँ "
            f"(अभी मेरे पास {n_schemes} योजनाओं की जानकारी है)। मैं किसी वर्ग के लिए योजनाएँ बता सकता हूँ, आपकी जानकारी के "
            f"हिसाब से सही योजना सुझा सकता हूँ और आवेदन में मार्गदर्शन कर सकता हूँ। मैं सिर्फ अपने डेटा का उपयोग करता हूँ, "
            f"और कुछ न पता हो तो अंदाज़ा लगाने की जगह साफ़ बता देता हूँ।"),
        "ack": (
            "Sure! Ask me anything else about government schemes whenever you're ready.",
            "ज़रूर! सरकारी योजनाओं के बारे में जब चाहें कुछ भी पूछिए।"),
        "name": (
            "Nice to meet you{n}! What would you like to know about government schemes?",
            "आपसे मिलकर अच्छा लगा{n}! सरकारी योजनाओं के बारे में आप क्या जानना चाहेंगे?"),
    }
    en, hi = R[kind]
    return _with_name(hi if hindi else en, name, comma=(kind in ("thanks", "bye")) and not hindi) \
        if kind not in ("greeting", "name") else _with_name(hi if hindi else en, name)

def quick_reply(msg, memory):
    """Returns (text, kind, rest). text is set for pure small talk; rest is what remains of the message
    after a leading greeting was removed (may be '')."""
    toks = _tokens(msg)
    if not toks:
        return "", "", msg
    hindi = _is_hindi(msg)
    name = extract_name(msg)
    if name:
        memory.name = name
    rest_after_name = re.sub(r"\b(?:my name is|my name's|call me|mera naam|mera nam)\s+\S+\s*(?:hai)?", "",
                             msg, flags=re.I).strip(" ,.!?")
    if name and len(_tokens(rest_after_name)) <= 2:
        return _small_talk_reply("name", hindi, memory.name), "name", ""

    core = [t for t in toks if t not in GREET_CORE and t not in ADDRESS and t not in GREET_FILL]
    if any(t in GREET_CORE for t in toks) and not core:
        return _small_talk_reply("greeting", hindi, memory.name), "greeting", ""
    if any(t in THANKS_CORE for t in toks) and all(t in THANKS_CORE | THANKS_FILL | ADDRESS for t in toks) \
            and len(toks) <= 8:
        return _small_talk_reply("thanks", hindi, memory.name), "thanks", ""
    joined = " ".join(toks)
    if (any(t in BYE_CORE for t in toks) and all(t in BYE_CORE | BYE_FILL | ADDRESS for t in toks)) \
            or joined in {"see you", "see you later", "take care", "good night"}:
        return _small_talk_reply("bye", hindi, memory.name), "bye", ""
    core_text = " ".join(core)
    if core_text in HOW_ARE_YOU:
        return _small_talk_reply("how", hindi, memory.name), "how", ""
    if core_text in WHO_ARE_YOU:
        return _small_talk_reply("who", hindi, memory.name), "who", ""
    if toks and len(toks) <= 3 and all(t in ACK for t in toks):
        return _small_talk_reply("ack", hindi, memory.name), "ack", ""

    # a greeting in front of a real question: "hello, any schemes for students?"
    if toks[0] in GREET_CORE and core:
        rest = re.sub(r"^\s*\S+[\s,.!:-]*", "", msg, count=1)
        return "", "greeting_prefix", rest
    return "", "", msg

# ---------------------------------------------------------------------------
# Understanding the message (one model call; falls back to simple rules)
# ---------------------------------------------------------------------------
def _parse_json(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    raw = re.sub(r",\s*([}\]])", r"\1", m.group(0))
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else None
    except ValueError:
        return None

def _grounded(key, value, msg):
    """Age and income must contain a number the user actually typed (stops the router from guessing)."""
    if key in ("age", "income"):
        nums = re.findall(r"\d+(?:\.\d+)?", str(value))
        return bool(nums) and all(n in msg for n in nums)
    return True

def heuristic_analysis(msg, memory):
    low = msg.lower()
    if re.search(r"\b(apply|application|register|enrol|enroll|documents?|steps?|how do i get)\b", low) \
            or re.search(r"\b(yes|yeah|haan|ha)\b", low) and memory.candidates:
        intent = "apply"
    elif re.search(r"\b(best|suitable|suggest|recommend|which (one|scheme)|choose)\b", low):
        intent = "recommend"
    elif re.search(r"\b(any|which|what|is there|are there|koi)\b.*\b(schemes?|yojana)\b", low) \
            or "schemes for" in low or re.search(r"\byojana\b.*\b(hai|hain)\b", low):
        intent = "discover"
    elif re.search(r"\b(sc|st|obc|ews|general|female|male|woman|man|girl|boy|lakh|income|years? old|age)\b", low) \
            or re.search(r"\d", low):
        intent = "details"
    else:
        intent = "question"
    return {"intent": intent, "profile": {}, "scheme": None, "topic": None, "query": msg}

def _fast_route(msg, memory):
    """Skips the router model call for a short follow-up like "how do I apply?" or "yes" when a scheme is
    already in play and the message names no other scheme. Set FAST_ROUTE=0 to turn this off."""
    if os.environ.get("FAST_ROUTE", "1") == "0":
        return None
    if len(_tokens(msg)) > 6 or not (memory.focus or memory.top_pick or memory.candidates):
        return None
    if mentioned_schemes(msg, _all_names()):
        return None              # the user names a scheme: let the router resolve which one
    a = heuristic_analysis(msg, memory)
    return a if a["intent"] == "apply" else None

def analyze(msg, memory):
    last = memory.turns[-1]["a"][:600] if memory.turns else ""
    prompt = f"""You are the router of a chatbot about Indian government schemes. Read the state and the new user message, then reply with ONE JSON object only (no other text).

Intents:
- discover: asks which schemes exist for a group or need (students, farmers, women, loans, pensions...) without naming one scheme.
- details: gives facts about themselves (category/caste, gender, age, state, course, income, occupation, disability...), usually answering our request for details.
- recommend: asks which scheme is best or suitable for them, or asks us to suggest or choose.
- apply: wants help applying, asks for documents or steps to apply, or says yes to our offer to guide them.
- question: a specific factual question about one scheme (eligibility, amount, age limit, deadline...).
- other: not about government schemes.

State:
Last assistant message: {last or "(none)"}
Schemes we offered: {", ".join(memory.candidates) or "(none)"}
Scheme in focus: {memory.focus or "(none)"}
Topic so far: {memory.topic or "(none)"}
What we know about the user: {profile_text(memory.profile)}

New user message: {msg}

JSON keys:
"intent": one of discover, details, recommend, apply, question, other
"profile": object with ONLY facts the user states in THIS message, using these keys when present: {", ".join(PROFILE_KEYS)}. Use {{}} if none. Never guess.
"scheme": the exact name of the scheme the user means (from "Schemes we offered", the focus scheme, or one the user names); otherwise null
"topic": short English phrase for what the user is looking for overall (keep the earlier topic if the user is still on it); null if unknown
"query": a standalone English search query for this message. Include the scheme name or topic, and any of the user's details that matter for the question."""
    try:
        out = rag.call_llm([{"role": "user", "content": prompt}], fast=True)
    except Exception:
        out = ""
    data = _parse_json(out)
    if not data or data.get("intent") not in INTENTS:
        return heuristic_analysis(msg, memory)
    prof = data.get("profile") if isinstance(data.get("profile"), dict) else {}
    prof = {k: v for k, v in prof.items() if _grounded(k, v, msg)}
    return {"intent": data["intent"], "profile": prof,
            "scheme": data.get("scheme") or None,
            "topic": data.get("topic") or None,
            "query": (data.get("query") or msg).strip() or msg}

# ---------------------------------------------------------------------------
# Building the text the model may use
# ---------------------------------------------------------------------------
def _first(chunks, limit):
    return chunks[0]["text"][:limit] if chunks else ""

def scheme_source(name):
    chunks = rag.scheme_sections(name, ["Scheme:"])
    return chunks[0].get("source", "") if chunks else ""

def build_context(names, mode):
    parts = []
    for s in names:
        head = f"### {s}\nSource: {scheme_source(s)}\n"
        overview = rag.scheme_sections(s, ["Scheme:"])
        benefits = rag.scheme_sections(s, ["Benefits"])
        elig = rag.scheme_sections(s, ["Eligibility", "Exclusions", "Author Note", "Update Note"])
        if mode == "discover":
            body = "\n".join([_first(overview, 900), _first(benefits, 600), _first(elig, 500)])
        elif mode == "recommend":
            body = "\n".join([_first(overview, 500), _first(benefits, 700),
                              "\n".join(c["text"] for c in elig)[:2200]])
        else:   # apply
            apply_c = rag.scheme_sections(s, ["Application Process", "Documents Required", "Apply Now",
                                              "Official References"])
            faq = [c for c in rag.scheme_sections(s, ["Frequently Asked Questions"])
                   if re.search(r"apply|document|claim|report|compensat|loss|damage", c["text"], re.I)][:3]
            body = "\n".join([_first(overview, 400),
                              "\n".join(c["text"] for c in elig)[:900],
                              "\n".join(c["text"] for c in apply_c)[:3500],
                              "\n".join(c["text"] for c in faq)[:1800]])
        parts.append(head + body)
    return "\n\n---\n\n".join(parts)

def guard_urls(text, context, hindi=False):
    """Remove any link that is not in the scheme text we gave the model."""
    missing = "(लिंक मेरे डेटा में नहीं है)" if hindi else "(link not in my data)"
    def fix(m):
        url = m.group(0).rstrip(".,;)")
        return m.group(0) if url in context else missing
    return re.sub(r"https?://\S+", fix, text)

def sources_for(names):
    out, seen = [], set()
    for s in names:
        url = scheme_source(s)
        if url and url not in seen:
            seen.add(url)
            out.append((s, url))
    return out

def lang_rule(msg, memory=None):
    if _reply_hindi(msg, memory):
        return "Write the whole reply in Hindi (Devanagari script)."
    return "Write the whole reply in English. Do not use Hindi words, except scheme names."

COMMON_RULES = """Rules:
- Use ONLY the SCHEME TEXT below. Never use outside knowledge. Never invent scheme names, amounts, dates, links or eligibility rules.
- If something is not in the SCHEME TEXT, say you do not have that detail and point to the scheme's Source link.
- If an Update Note conflicts with other text, follow the Update Note. An Author Note explains the rules in plain words; follow it.
- A phrase like "excluding X" means X is NOT excluded by that rule.
- Be warm, short and clear. No long introductions."""

def _ask_llm(system, user):
    return rag.call_llm([{"role": "system", "content": system}, {"role": "user", "content": user}]).strip()

def _stream_text(system, user, sentinel=None):
    """Streams the model's reply: yields ("token", piece) and returns the whole text.
    If the reply starts with `sentinel` (for example NO_MATCH) nothing is shown to the user."""
    parts, held = [], []
    mode = "pass" if sentinel is None else "hold"
    try:
        for piece in rag.stream_llm([{"role": "system", "content": system},
                                     {"role": "user", "content": user}]):
            parts.append(piece)
            if mode == "pass":
                yield ("token", piece)
            elif mode == "hold":
                held.append(piece)
                so_far = "".join(held)
                if len(so_far.strip()) > len(sentinel):
                    if so_far.strip().startswith(sentinel):
                        mode = "drop"
                    else:
                        mode = "pass"
                        yield ("token", so_far)
    except Exception:
        if not parts:
            raise
        parts.append("\n\n(The reply was cut off. Please ask again.)")
    text = "".join(parts).strip()
    if mode == "hold" and not text.startswith(sentinel):      # short reply that ended before the buffer filled
        yield ("token", "".join(held))
    return text

def not_found_reply(topic, hindi=False):
    if hindi:
        return f"मुझे अपने डेटा में \"{topic}\" के लिए कोई योजना नहीं मिली, इसलिए मैं अंदाज़ा नहीं लगाऊँगा।"
    return f"I could not find a scheme for \"{topic}\" in my data, so I won't guess."

# ---------------------------------------------------------------------------
# The flows
# ---------------------------------------------------------------------------
def do_discover(msg, a, memory):
    query = a["query"] or msg
    yield ("status", "Searching schemes...")
    found = rag.retrieve_schemes(query, max_schemes=6)
    if not found:
        return {"text": not_found_reply(_topic_phrase(a, msg), _reply_hindi(msg, memory)), "sources": [], "intent": "discover"}
    names = [c["scheme"] for _, c in found]
    context = build_context(names, "discover")
    system = f"""You are {BOT_NAME}, a friendly guide to Indian government schemes.
{COMMON_RULES}
Task: the user asked which schemes exist for: {memory.topic or query}.
1. Start with "Yes" if at least one scheme in the SCHEME TEXT clearly applies to the request. A scheme clearly applies only if its own text mentions that group or need. If none clearly applies, reply with exactly NO_MATCH and nothing else.
2. List only the schemes that clearly apply. For each: **Scheme name** - 1 or 2 lines on who it is for and what it gives (amounts only if the text states them).
3. Finish by inviting the user to share details so you can suggest the best match: category (SC/ST/OBC/General/minority), gender, age, state, course and year, family income, and what kind of help they want.
{lang_rule(msg, memory)}"""
    yield ("status", "Writing the answer...")
    raw = yield from _stream_text(system, f"SCHEME TEXT:\n{context}\n\nUSER MESSAGE: {msg}", sentinel="NO_MATCH")
    if raw.strip().startswith("NO_MATCH"):
        return {"text": not_found_reply(_topic_phrase(a, msg), _reply_hindi(msg, memory)), "sources": [], "intent": "discover"}
    text = guard_urls(raw, context, _reply_hindi(msg, memory))
    named = mentioned_schemes(text, names)
    memory.candidates = named + [n for n in names if n not in named]
    memory.top_pick = None
    memory.focus = None
    return {"text": text, "sources": sources_for(named or names), "intent": "discover"}

def do_recommend(msg, a, memory):
    if not memory.candidates and (a.get("topic") or memory.topic):
        # nothing has been offered yet, so this is really "which schemes exist for my need?"
        return (yield from do_discover(msg, a, memory))
    if not memory.topic and not memory.candidates and not memory.profile:
        return {"text": ("Happy to help! What kind of support are you looking for - for example a scholarship, "
                         "loan, pension, insurance, or housing? And who is it for (student, farmer, woman, senior "
                         "citizen...)?"), "sources": [], "intent": "recommend"}
    yield ("status", "Checking which schemes fit you...")
    topic = memory.topic or a.get("topic") or ""
    query = " ".join(x for x in [topic, profile_text(memory.profile) if memory.profile else ""] if x) or a["query"]
    found = rag.retrieve_schemes(query, max_schemes=5)
    names = list(memory.candidates)
    for _, c in found:
        if c["scheme"] not in names:
            names.append(c["scheme"])
    names = names[:7]
    if not names:
        return {"text": not_found_reply(topic or query, _reply_hindi(msg, memory)), "sources": [], "intent": "recommend"}
    context = build_context(names, "recommend")
    system = f"""You are {BOT_NAME}, a friendly guide to Indian government schemes.
{COMMON_RULES}
USER PROFILE (what the user told us in this chat): {profile_text(memory.profile)}
Looking for: {topic or "not stated"}
Task: suggest which schemes in the SCHEME TEXT suit this user.
1. For each scheme that could apply, compare the user's profile with its eligibility text and say one of: "Looks eligible", "Not eligible" (give the reason from the text), or "Can't tell yet" (say exactly which detail is missing). Never assume a detail the user has not given.
2. Put the best 1 to 3 matches first, each with the main benefit and one line of reasoning taken from the text. Skip schemes that clearly do not fit, or mention them in one line.
3. If important details are missing (for example income or category), ask for them at the end.
4. Finish by offering: "Tell me which one you'd like and I'll guide you through the application."
{lang_rule(msg, memory)}"""
    yield ("status", "Writing the answer...")
    raw = yield from _stream_text(system, f"SCHEME TEXT:\n{context}\n\nUSER MESSAGE: {msg}")
    text = guard_urls(raw, context, _reply_hindi(msg, memory))
    named = mentioned_schemes(text, names)
    memory.candidates = named + [n for n in names if n not in named]
    memory.top_pick = named[0] if named else None
    return {"text": text, "sources": sources_for(named or names), "intent": "recommend"}

def _norm(s):
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())

def mentioned_schemes(text, names):
    """Schemes from `names` that the reply names, in the order they first appear."""
    t = _norm(text)
    found = []
    for n in names:
        core = re.sub(r"\s*\(.*?\)\s*", " ", n)
        for form in (_norm(n), _norm(core)):
            pos = t.find(form) if form else -1
            if pos >= 0:
                found.append((pos, n))
                break
    return [n for _, n in sorted(found)]

def match_scheme(name, pool):
    """Find which known scheme a name refers to (names are compared ignoring spaces and punctuation)."""
    n = _norm(name)
    if not n:
        return None
    for p in pool:
        if _norm(p) == n:
            return p
    hits = [p for p in pool if n in _norm(p) or _norm(p) in n]
    if len(hits) == 1:
        return hits[0]
    close = difflib.get_close_matches(n, [_norm(p) for p in pool], n=1, cutoff=0.6)
    if close:
        for p in pool:
            if _norm(p) == close[0]:
                return p
    return None

def resolve_scheme(a, memory, msg):
    """Returns (scheme, assumed). assumed is True when we picked it for the user."""
    pool = _all_names()
    m = match_scheme(a.get("scheme"), pool)
    if m:
        return m, False
    if memory.focus:
        return memory.focus, False
    if len(memory.candidates) == 1:
        return memory.candidates[0], False
    if memory.top_pick:
        return memory.top_pick, True
    if not memory.candidates:
        hits, _ = rag.retrieve(a.get("query") or msg)
        if hits:
            return hits[0]["scheme"], False
    return None, False

def do_apply(msg, a, memory):
    scheme, assumed = resolve_scheme(a, memory, msg)
    if not scheme:
        opts = "\n".join(f"- {n}" for n in memory.candidates) or ""
        ask = ("Which scheme would you like to apply for? " + (f"Here are the ones we talked about:\n{opts}"
               if opts else "Tell me its name and I'll guide you."))
        return {"text": ask, "sources": [], "intent": "apply"}
    memory.focus = scheme
    yield ("status", "Reading the application steps...")
    context = build_context([scheme], "apply")
    system = f"""You are {BOT_NAME}, a friendly guide to Indian government schemes.
{COMMON_RULES}
USER PROFILE (what the user told us in this chat): {profile_text(memory.profile)}
Task: guide the user through applying for "{scheme}".
1. One line: a quick eligibility check against the user's profile, only if the text lets you decide. Otherwise say what you could not check.
2. Documents checklist, taken from the text. If the text lists no documents, say so and tell the user to confirm with the office or portal.
3. Step-by-step application steps, in order, with the website or office named in the text. Mention if there are separate online and offline ways.
4. If the user describes a loss or damage (for example a destroyed crop) and the text covers claims or reporting, put those steps first. If the text says enrolment or a premium is needed for cover, say so clearly.
5. Finish by asking whether they want help with any particular step.
{lang_rule(msg, memory)}"""
    lead = ""
    if assumed:
        lead = (f"आवेदन के लिए मैं \"{scheme}\" के बारे में बता रहा हूँ, जो मेरे सुझावों में सबसे उपयुक्त थी। "
                f"कोई और योजना चाहिए तो बताइए।\n\n" if _reply_hindi(msg, memory) else
                f"I'll guide you for \"{scheme}\", the top match from my suggestions. "
                f"If you'd rather apply for another scheme, just tell me.\n\n")
        yield ("token", lead)
    yield ("status", "Writing the answer...")
    raw = yield from _stream_text(system, f"SCHEME TEXT:\n{context}\n\nUSER MESSAGE: {msg}")
    text = lead + guard_urls(raw, context, _reply_hindi(msg, memory))
    return {"text": text, "sources": sources_for([scheme]), "intent": "apply"}

def do_question(msg, a, memory):
    query = a["query"] or msg
    yield ("status", "Searching the scheme text...")
    text, sources = "", []
    for kind, payload in rag.answer_stream(query, reply_like=msg,
                                                       lang="hi" if _reply_hindi(msg, memory) else "en"):
        if kind == "token":
            yield ("token", payload)
        else:
            text, sources = payload
    if sources:
        memory.focus = sources[0][0]
    return {"text": text, "sources": sources, "intent": "question",
            "note": query if query.strip() != msg.strip() else ""}

OTHER_EN = ("I can only help with Indian government schemes - for example who is eligible, what benefits you get "
            "and how to apply. Is there a scheme, or a need (students, farmers, women, senior citizens...), "
            "I can help you with?")
OTHER_HI = ("मैं सिर्फ भारत सरकार की योजनाओं में मदद कर सकता हूँ - जैसे कौन पात्र है, क्या लाभ मिलता है और आवेदन कैसे करें। "
            "बताइए, किस योजना या ज़रूरत (छात्र, किसान, महिलाएँ, वरिष्ठ नागरिक...) में मदद चाहिए?")
DETAILS_ASK_EN = ("Thanks, I've noted that. What kind of help are you looking for - for example a scholarship, loan, "
                  "pension, insurance or housing?")
DETAILS_ASK_HI = "धन्यवाद, मैंने नोट कर लिया। आप किस तरह की मदद ढूँढ रहे हैं - जैसे स्कॉलरशिप, लोन, पेंशन, बीमा या आवास?"

# ---------------------------------------------------------------------------
# One turn of the chat
# ---------------------------------------------------------------------------
def chat_stream(message, memory):
    """Yields ("status", text) and ("token", text) while working, then ("done", reply).

    The streamed tokens are a preview. Show reply["text"] from the "done" event as the final text,
    because it can differ slightly (a footer, removed links)."""
    msg = message.strip()
    text, kind, rest = quick_reply(msg, memory)
    if text:
        reply = {"text": text, "sources": [], "intent": kind, "note": ""}
        memory.add(msg, reply)
        yield ("done", reply)
        return

    msg_for_flow = msg
    lang = language_request(msg)
    if lang:                                   # "english please" / "hindi mein batao": answer the last question again
        prev = next((t for t in reversed(memory.turns)
                     if t.get("intent") in ("discover", "recommend", "apply", "question")), None)
        if not prev:
            reply = {"text": "Sure, I'll reply in English." if lang == "en" else "ठीक है, मैं हिंदी में जवाब दूँगा।",
                     "sources": [], "intent": "language", "note": ""}
            memory.add(msg, reply)
            yield ("done", reply)
            return
        memory.force_lang = lang
        msg_for_flow = prev["q"]

    try:
        prefix = ""
        if kind == "greeting_prefix":
            msg_for_flow = rest
            prefix = "नमस्ते! " if _reply_hindi(msg_for_flow, memory) else "Hi! "
            yield ("token", prefix)
        hindi = _reply_hindi(msg_for_flow, memory)

        yield ("status", "Understanding your question...")
        a = _fast_route(msg_for_flow, memory) or analyze(msg_for_flow, memory)
        memory.update_profile(a.get("profile"))
        if a.get("topic"):
            memory.topic = a["topic"]
        intent = a["intent"]
        if intent == "details":
            intent = "recommend" if (memory.topic or memory.candidates) else "details"
        if intent == "other" and SCHEME_WORDS.search(msg_for_flow):
            intent = "discover"                # the router sometimes calls "schemes for X" off-topic; search anyway

        if intent == "discover":
            reply = yield from do_discover(msg_for_flow, a, memory)
        elif intent == "recommend":
            reply = yield from do_recommend(msg_for_flow, a, memory)
        elif intent == "apply":
            reply = yield from do_apply(msg_for_flow, a, memory)
        elif intent == "question":
            reply = yield from do_question(msg_for_flow, a, memory)
        elif intent == "details":
            reply = {"text": DETAILS_ASK_HI if hindi else DETAILS_ASK_EN, "sources": [], "intent": "details"}
        else:
            reply = {"text": OTHER_HI if hindi else OTHER_EN, "sources": [], "intent": "other"}
    finally:
        memory.force_lang = None

    reply.setdefault("note", "")
    reply["text"] = prefix + reply["text"]
    memory.add(msg, reply)
    yield ("done", reply)

def chat(message, memory):
    """Same as chat_stream but returns only the final reply."""
    reply = None
    for kind, payload in chat_stream(message, memory):
        if kind == "done":
            reply = payload
    return reply

WELCOME = ("Hi! I'm Sarkari Saathi. Ask me about Indian government schemes - for example "
           "\"Are there any schemes for post graduate students?\" I'll tell you what I find, "
           "and if you share a few details about yourself I can suggest the best ones and guide you to apply.")

if __name__ == "__main__":
    mem = ChatMemory()
    print(WELCOME)
    print("(type 'clear' to forget the chat, 'exit' to stop)")
    while True:
        q = input("\nYou: ").strip()
        if q.lower() in ("exit", "quit"):
            break
        if q.lower() == "clear":
            mem.clear()
            print("(memory cleared)")
            continue
        if not q:
            continue
        streamed, reply = "", None
        for kind, payload in chat_stream(q, mem):
            if kind == "status":
                print(f"  ... {payload}", flush=True)
            elif kind == "token":
                if not streamed:
                    print()
                streamed += payload
                print(payload, end="", flush=True)
            else:
                reply = payload
        if not streamed.strip():
            print("\n" + reply["text"])
        elif reply["text"].startswith(streamed.strip()):
            print(reply["text"][len(streamed.strip()):])
        else:
            print("\n\n(corrected version)\n" + reply["text"])
        if reply.get("note"):
            print(f"\n(understood as: {reply['note']})")
        if reply["sources"]:
            print("\nSources:")
            for n, u in reply["sources"]:
                print(f"- {n}: {u}")
        if os.environ.get("DEBUG"):
            print("[intent:", reply["intent"], "| profile:", mem.profile, "| topic:", mem.topic, "]")