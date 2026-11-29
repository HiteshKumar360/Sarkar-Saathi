import sys, os, re, inspect, base64, html as _html
from datetime import datetime
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "app"))
import streamlit as st
from chat import chat_stream, ChatMemory
from rag import data_version, scheme_catalog
try:
    from rag import scheme_cards
except ImportError:                       # an older rag.py: the pages still work, just without descriptions
    scheme_cards = lambda: {}
st.set_page_config(page_title="Sarkari Saathi", page_icon="🇮🇳", layout="wide", initial_sidebar_state="expanded")

@st.cache_resource(show_spinner=False)
def _warm_up():
    """Load the search models in the background so the first question does not wait for them."""
    import threading, rag
    threading.Thread(target=rag._load, daemon=True).start()
    return True

_warm_up()

def _version():
    try:
        return tuple(int(x) for x in st.__version__.split(".")[:2])
    except Exception:
        return (0, 0)

HAS_KEYS = "key" in inspect.signature(st.container).parameters      # keyed containers need a recent Streamlit
HAS_POPOVER = hasattr(st, "popover")
MATERIAL = _version() >= (1, 38)                                      # :material/icon: in labels

def ico(material, fallback):
    return f":material/{material}:" if MATERIAL else fallback

def kc(name):
    return st.container(key=name) if HAS_KEYS else st.container()

NAV = ["Home", "Scheme Categories", "Saved Schemes", "Help & FAQs"]

# ---------------------------------------------------------------------------
# Content
# ---------------------------------------------------------------------------
GROUPS = [   # key, icon, label, question
    ("farmers", "🚜", "Farmers", "What schemes are available for farmers?"),
    ("students", "🎓", "Students", "Which scholarship schemes are available for students?"),
    ("health", "🏥", "Healthcare", "Which healthcare and health insurance schemes can I use?"),
    ("business", "💼", "Business loans", "What loan schemes are available for starting a small business?"),
    ("women", "👩", "Women", "Which government schemes are available for women?"),
    ("seniors", "👴", "Senior citizens", "Which schemes are available for senior citizens?"),
]
QUICK = [    # key, icon, title, subtitle, question, tint
    ("discover", "🔍", "Discover", "Matching schemes", "Which schemes might be right for me?", "59,130,246"),
    ("elig", "✅", "Check Eligibility", "Who can apply", "Which schemes am I eligible for?", "34,197,94"),
    ("docs", "📄", "Documents", "What you need", "What documents do I need to apply for a scheme?", "139,92,246"),
    ("apply", "⚡", "Apply", "Step by step", "How do I apply for a scheme?", "249,115,22"),
]
CAT_STYLE = {    # part of the data's category name -> title, description, icon, tint
    "farmer": ("Farmers", "Support for farmers, farming and agricultural development.", "🌱", "34,197,94"),
    "agri": ("Farmers", "Support for farmers, farming and agricultural development.", "🌱", "34,197,94"),
    "educat": ("Students", "Scholarships, education and skill development.", "🎓", "59,130,246"),
    "student": ("Students", "Scholarships, education and skill development.", "🎓", "59,130,246"),
    "health": ("Healthcare", "Health coverage and medical assistance.", "🏥", "239,68,68"),
    "women": ("Women", "Support for women's welfare and empowerment.", "👩", "236,72,153"),
    "senior": ("Senior Citizens", "Pensions, healthcare and benefits for senior citizens.", "👴", "245,158,11"),
    "business": ("Business & Entrepreneurs", "Loans, subsidies and support for businesses.", "💼", "139,92,246"),
    "housing": ("Housing", "Housing assistance and home loan schemes.", "🏠", "20,184,166"),
    "social": ("Social Welfare", "Support for vulnerable and marginalized groups.", "🤝", "132,204,22"),
    "insurance": ("Insurance", "Accident, life and crop insurance schemes.", "🛡️", "245,158,11"),
    "employment": ("Employment", "Jobs, wages and skill-linked schemes.", "🛠️", "59,130,246"),
    "finance": ("Banking & Finance", "Savings, pensions and banking schemes.", "🏦", "20,184,166"),
}

def cat_style(key):
    k = (key or "other").strip().lower()
    for part, style in CAT_STYLE.items():
        if part in k:
            return style
    title = re.sub(r"[_-]+", " ", k).title()
    return (title, f"Schemes under {title}.", "📌", "100,116,139")

def ckey(key):
    return re.sub(r"[^a-z0-9]+", "_", (key or "other").lower()).strip("_") or "other"

FAQS = [
    ("How do I check my eligibility for a scheme?", "Tell me your age, occupation, income and state in the chat, or use the Eligibility Filter in the "
     "sidebar. I compare your details with the scheme's own eligibility text and say whether you look eligible, are not eligible, "
     "or which detail is still missing."),
    ("Can I save a scheme for later?", "Yes. Under any answer that names schemes, click “Save these schemes”. They appear on the Saved Schemes page."),
    ("How to apply for a scheme?", "Ask “How do I apply for” followed by the scheme name. I list the documents and steps from the scheme text "
     "and show the official link."),
    ("What documents are required?", "Ask “What documents do I need for” followed by the scheme name. The list comes from the scheme's own text. "
     "If it is not there, I say so."),
    ("Can I get scheme information in my local language?", "English, Hindi and Hinglish work, and I reply in the language you write in. "
     "You can also say “English please” or “Hindi me batao” to switch."),
    ("Where do the answers come from?", "Only from the official scheme text in the loaded dataset. If it is not there, I say so and point you "
     "to the official portal."),
    ("Is my information stored?", "This app does not keep your details after you close the chat. To write answers, what you type is sent to the AI "
     "services this app uses. Use “Clear chat and details” to remove them from this chat."),
    ("Can I rely on the answer for applying?", "Rules change. Check the official portal linked under each answer before you apply."),
]

# ---------------------------------------------------------------------------
# Themes: light (blue) and dark (purple)
# ---------------------------------------------------------------------------
LIGHT = {"bg": "#f5f8ff", "bg2": "#eaf0ff", "sidebar": "#f9fbff", "panel": "#ffffff", "panel2": "#f1f6ff",
         "border": "#d6e2f6", "text": "#0f1b3d", "muted": "#5a6a8e", "accent": "#2563eb",
         "navbg": "#e1eaff", "navborder": "#b9cdf5", "navtext": "#1d4ed8", "navhover": "#eaf0ff",
         "hero": "linear-gradient(120deg,#eaf1ff 0%,#dbe7ff 55%,#cbdcff 100%)", "shadow": "0 6px 20px rgba(37,99,235,.09)",
         "green": "#16a34a", "chip": "#ffffff", "btn": "linear-gradient(135deg,#2563eb,#3b82f6)",
         "navicon": "#27408b", "navicon_on": "#2563eb", "ill1": "#c9d8f6", "ill2": "#a4baeb", "ill3": "#7f9be0", "ill4": "#ffffff"}
DARK = {"bg": "#070d20", "bg2": "#0b1533", "sidebar": "#0a1227", "panel": "#0f1a3a", "panel2": "#142350",
        "border": "rgba(120,152,255,.24)", "text": "#eef2ff", "muted": "#9fb1db", "accent": "#4d8dff",
        "navbg": "#1f5bf2", "navborder": "#4d86ff", "navtext": "#ffffff", "navhover": "rgba(255,255,255,.06)",
        "hero": "linear-gradient(120deg,#0e1b40 0%,#14307c 55%,#1c46bd 100%)", "shadow": "0 8px 26px rgba(0,0,0,.4)",
        "green": "#22c55e", "chip": "#12214c", "btn": "linear-gradient(135deg,#2563eb,#3b82f6)",
        "navicon": "#c3d1ff", "navicon_on": "#ffffff", "ill1": "#a9bcf2", "ill2": "#8aa3e6", "ill3": "#6f8bdc", "ill4": "#3d5fc0"}

STATIC_CSS = """
html, body, .stApp { font-family: 'Inter', 'Noto Sans Devanagari', system-ui, sans-serif; }
.stApp { background: linear-gradient(165deg, var(--bg) 0%, var(--bg2) 100%); }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 3.4rem; padding-bottom: 7rem; max-width: 1200px; }
.stApp p, .stApp li, .stApp label, .stApp summary, .stApp h1, .stApp h2, .stApp h3,
.stApp [data-testid="stWidgetLabel"] p { color: var(--text); }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color: var(--muted); }

/* Streamlit's own top bar */
[data-testid="stToolbar"] button, [data-testid="stAppDeployButton"] button, [data-testid="stMainMenu"] button {
  background: var(--panel) !important; color: var(--text) !important; border: 1px solid var(--border) !important;
  border-radius: 14px !important; }
[data-testid="stToolbar"] svg, [data-testid="stSidebarCollapseButton"] svg, [data-testid="stExpandSidebarButton"] svg {
  color: var(--text) !important; fill: currentColor; }
[data-testid="stToolbar"] button span, [data-testid="stToolbar"] button p { color: var(--text) !important; }

/* buttons */
.stButton, [data-testid="stPopover"] { width: 100%; }
.stButton > button, [data-testid="stPopover"] > button { width: 100%; background: var(--panel); color: var(--text);
  border: 1px solid var(--border); border-radius: 16px; min-height: 2.8rem; box-shadow: var(--shadow);
  transition: border-color .15s, transform .15s; }
.stButton > button:hover, [data-testid="stPopover"] > button:hover { border-color: var(--accent); transform: translateY(-1px); }
.stButton > button:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.stButton > button p, [data-testid="stPopover"] > button p { color: var(--text) !important; font-weight: 500; }
.st-key-gochat button, .st-key-startchat button { background: var(--btn) !important; border: none !important; }
.st-key-gochat button p, .st-key-startchat button p { color: #fff !important; font-weight: 600; }

/* sidebar */
section[data-testid="stSidebar"] { background: var(--sidebar); border-right: 1px solid var(--border); }
.brand { display: flex; align-items: center; gap: .8rem; margin: .3rem 0 1.4rem; }
.logo-s { width: 52px; height: 52px; border-radius: 15px; background: linear-gradient(135deg,#1d6bff,#3b82f6); color: #fff;
  font-weight: 800; font-size: 2rem; display: flex; align-items: center; justify-content: center;
  box-shadow: 0 6px 16px rgba(37,99,235,.35); flex-shrink: 0; }
.brand-name { font-size: 1.3rem; font-weight: 700; color: var(--text); line-height: 1.1; }
.brand-tag { font-size: .82rem; color: var(--muted); line-height: 1.3; }
section[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] { gap: .3rem; }
section[data-testid="stSidebar"] [data-testid="stRadio"] label { padding: .75rem 1rem; border-radius: 16px; width: 100%;
  border: 1px solid transparent; cursor: pointer; }
section[data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background: var(--navhover); }
section[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) { background: var(--navbg); border-color: var(--navborder); }
section[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) p { color: var(--navtext); font-weight: 600; }
[data-testid="stRadio"] label > div:not(:has([data-testid="stMarkdownContainer"])),
[data-testid="stRadio"] label > div:first-child:not(:has(p)) { display: none !important; }
section[data-testid="stSidebar"] [data-testid="stRadio"] label p { display: flex; align-items: center; gap: .85rem;
  font-size: 1.05rem; margin: 0; }
section[data-testid="stSidebar"] [data-testid="stRadio"] label [data-testid="stIconMaterial"] { font-size: 1.6rem !important;
  color: var(--text) !important; opacity: .85; }
section[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) [data-testid="stIconMaterial"] {
  color: var(--navtext) !important; opacity: 1; }
[data-testid="stElementContainer"]:has(> [data-testid="stButton"]), [data-testid="stElementContainer"]:has(> [data-testid="stPopover"]) {
  width: 100% !important; }
[data-testid="stPopover"] > button { justify-content: center; }
.sec2 img, .card-title img { flex-shrink: 0; }
.st-key-know, .st-key-askcard { background: var(--panel); border: 1px solid var(--border); border-radius: 20px;
  padding: 1rem; box-shadow: var(--shadow); }
.card-title { display: flex; align-items: center; gap: .55rem; font-weight: 700; color: var(--text); margin-bottom: .35rem; }
.card-text { font-size: .86rem; color: var(--muted); line-height: 1.45; margin-bottom: .6rem; }
.side-hr { border: none; border-top: 1px solid var(--border); margin: 1rem 0 .6rem; }
[data-testid="stToggle"] label p { color: var(--text); }
.chip { display: inline-block; margin: .15rem .3rem .15rem 0; padding: .2rem .65rem; border-radius: 999px; font-size: .78rem;
  background: var(--panel2); border: 1px solid var(--border); color: var(--text); }
.chip b { color: var(--muted); font-weight: 500; margin-right: .25rem; }

/* navigation (buttons, so there are no radio dots) */
.st-key-nav .stButton > button { justify-content: flex-start; gap: .95rem; min-height: 3.15rem; padding: .55rem 1rem;
  border-radius: 16px; background: transparent; border: 1px solid transparent; box-shadow: none; }
.st-key-nav .stButton > button:hover { background: var(--navhover); transform: none; }
.st-key-nav .stButton > button > div { flex: 1; text-align: left; }
.st-key-nav .stButton > button p { font-size: 1.06rem; font-weight: 500; }
.st-key-nav .stButton > button, .st-key-nav .stButton > button * { text-align: left !important; }
.st-key-nav .stButton > button > * { flex: 0 1 auto !important; width: auto !important; margin: 0 !important;
  justify-content: flex-start !important; }
.st-key-nav .stButton > button [data-testid="stMarkdownContainer"] { flex: 0 1 auto !important; width: auto !important;
  justify-content: flex-start !important; }
.st-key-nav .stButton > button::before { content: ""; width: 1.7rem; height: 1.7rem; flex-shrink: 0; background-size: contain;
  background-repeat: no-repeat; background-position: center; }

/* top bar: light / dark switch */
div.st-key-themebtn[data-testid="stElementContainer"] { position: fixed; top: .6rem; right: 9.8rem; z-index: 1000002; width: auto !important; }
.st-key-themebtn .stButton { width: auto !important; }
.st-key-themebtn button { width: 2.6rem !important; min-width: 2.6rem; height: 2.6rem; min-height: 2.6rem !important; padding: 0 !important;
  border-radius: 50% !important; display: flex !important; align-items: center; justify-content: center;
  border: 1.5px solid var(--accent) !important; }
.st-key-themebtn button > div { display: none !important; }
.st-key-themebtn button::before { content: ""; display: block; width: 1.45rem; height: 1.45rem; background-size: contain;
  background-repeat: no-repeat; background-position: center; margin: 0; }

/* popover trigger, text inputs, pills: follow the theme */
[data-testid="stPopover"] button, [data-testid="stPopoverButton"] { background: var(--panel) !important; color: var(--text) !important;
  border: 1px solid var(--border) !important; border-radius: 16px !important; }
[data-testid="stPopover"] button *, [data-testid="stPopoverButton"] * { color: var(--text) !important; }
[data-testid="stTextInput"] input, [data-testid="stTextInputRootElement"], [data-testid="stNumberInput"] input,
[data-testid="stTextInput"] [data-baseweb="base-input"], [data-testid="stNumberInput"] [data-baseweb="base-input"] {
  background: var(--panel) !important; color: var(--text) !important; }
[data-testid="stTextInputRootElement"] { border: 1px solid var(--border) !important; }
input::placeholder, textarea::placeholder { color: var(--muted) !important; opacity: 1 !important; }
[data-testid="stSelectbox"] [data-baseweb="select"] > div, [data-testid="stSelectbox"] [data-baseweb="select"] div { color: var(--text); }
[data-testid="stBaseButton-pills"], [data-testid="stBaseButton-pillsActive"], [data-testid="stButtonGroup"] button {
  border-radius: 999px !important; padding: .35rem 1rem !important; box-shadow: none !important; }
[data-testid="stBaseButton-pills"], [data-testid="stButtonGroup"] button { background: var(--panel) !important;
  border: 1px solid var(--border) !important; color: var(--text) !important; }
[data-testid="stBaseButton-pills"] *, [data-testid="stButtonGroup"] button * { color: var(--text) !important; }
[data-testid="stBaseButton-pillsActive"] { background: var(--accent) !important; border: 1px solid var(--accent) !important; }
[data-testid="stBaseButton-pillsActive"] * { color: #fff !important; font-weight: 600; }

.st-key-nav .stButton > button [data-testid="stMarkdownContainer"],
.st-key-qa .stButton > button [data-testid="stMarkdownContainer"],
.st-key-browse .stButton > button [data-testid="stMarkdownContainer"] { justify-content: flex-start !important; text-align: left !important; width: 100%; }
.st-key-nav .stButton > button p, .st-key-qa .stButton > button p, .st-key-browse .stButton > button p { text-align: left !important; }

/* home: hero */
.hero2 { display: grid; grid-template-columns: 1.7fr 1fr; gap: 1rem; align-items: center; background: var(--hero);
  border: 1px solid var(--border); border-radius: 28px; padding: 1.8rem 2.2rem 1.4rem; box-shadow: var(--shadow);
  overflow: hidden; margin-bottom: 1.2rem; }
.h-title { font-size: 2.3rem; font-weight: 800; line-height: 1.12; color: var(--text); }
.h-title b { color: var(--accent); font-weight: 800; }
.h-sub { margin: .8rem 0 1rem; font-size: 1.12rem; line-height: 1.5; color: var(--text); opacity: .9; }
.h-pills { display: flex; flex-wrap: wrap; gap: .6rem; }
.h-pills span { white-space: nowrap; display: inline-flex; align-items: center; gap: .5rem; padding: .42rem .95rem .42rem .5rem; border-radius: 999px;
  background: var(--chip); border: 1px solid var(--border); font-weight: 500; color: var(--text); font-size: .95rem; }
.h-pills i { width: 22px; height: 22px; border-radius: 50%; background: var(--green); color: #fff; font-style: normal;
  font-size: .8rem; display: inline-flex; align-items: center; justify-content: center; }
.h-ill img { width: 100%; height: auto; display: block; }
@media (max-width: 820px) { .hero2 { grid-template-columns: 1fr; } .h-title { font-size: 1.9rem; } .h-ill { display: none; } }
.sec2 { display: flex; align-items: center; gap: .6rem; font-size: 1.2rem; font-weight: 700; color: var(--text); margin: 1.3rem 0 .8rem; }
.sec { font-size: .9rem; font-weight: 600; color: var(--muted); margin: 1rem 0 .5rem; }

/* home: quick actions and categories */
.st-key-qa .stButton > button { justify-content: flex-start; gap: .9rem; min-height: 4.6rem; padding: .6rem 1rem; border-radius: 20px; }
.st-key-qa .stButton > button > div { flex: 1; text-align: left; }
.st-key-qa .stButton > button p { font-size: 1.02rem; font-weight: 600; line-height: 1.25; text-align: left; }
.st-key-qa .stButton > button p::after { display: block; font-size: .82rem; font-weight: 400; color: var(--muted); }
.st-key-qa .stButton > button::before { content: ""; width: 2.9rem; height: 2.9rem; flex-shrink: 0; background-repeat: no-repeat; background-position: center; background-size: contain; }
.st-key-qa .stButton > button::after { content: "\\203A"; font-size: 1.8rem; color: var(--text); line-height: 1; }
.st-key-browse .stButton > button { justify-content: flex-start; gap: 1rem; min-height: 4rem; padding: .5rem 1.1rem; border-radius: 999px; }
.st-key-browse .stButton > button > div { flex: 1; text-align: left; }
.st-key-browse .stButton > button p { font-size: 1.05rem; font-weight: 600; text-align: left; }
.st-key-browse .stButton > button::before { content: ""; width: 2.7rem; height: 2.7rem; flex-shrink: 0; background-repeat: no-repeat; background-position: center; background-size: contain; }
.st-key-browse .stButton > button::after { content: "\\203A"; font-size: 1.8rem; color: var(--text); line-height: 1; }

/* chat */
[data-testid="stBottom"] > div { background: linear-gradient(to top, var(--bg) 62%, transparent); }
[data-testid="stChatInput"], [data-testid="stChatInput"] > div, [data-testid="stChatInput"] div[data-baseweb],
[data-testid="stChatInputTextArea"], [data-testid="stChatInput"] textarea { background: var(--panel) !important;
  color: var(--text) !important; caret-color: var(--text); }
[data-testid="stChatInput"] { border: 1px solid var(--border); border-radius: 999px; box-shadow: var(--shadow);
  padding-left: 3.3rem; position: relative; }
[data-testid="stChatInput"] > div { border-radius: 999px; border: none; }
[data-testid="stChatInput"]::before { content: "\\2726"; position: absolute; left: .7rem; top: 50%; transform: translateY(-50%);
  width: 2.4rem; height: 2.4rem; border-radius: 50%; background: var(--navhover); color: var(--accent);
  display: flex; align-items: center; justify-content: center; font-size: 1.2rem; }
[data-testid="stChatInput"] textarea::placeholder { color: var(--muted) !important; opacity: 1; }
[data-testid="stChatInputSubmitButton"] { background: var(--btn) !important; color: #fff !important; border-radius: 50% !important; }
[data-testid="stChatInputSubmitButton"] svg { color: #fff; fill: #fff; }
[data-testid="stChatMessage"] { background: var(--panel); border: 1px solid var(--border); border-radius: 18px;
  padding: 1rem 1.2rem; margin-bottom: .7rem; box-shadow: var(--shadow); }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) { background: var(--panel2); }
.src { display: inline-block; margin: .35rem .4rem 0 0; padding: .25rem .75rem; border-radius: 999px; border: 1px solid var(--border);
  background: var(--panel2); color: var(--accent) !important; font-size: .8rem; text-decoration: none; }
.src:hover { border-color: var(--accent); }
.understood { font-size: .8rem; color: var(--muted); margin-bottom: .4rem; }
.thinking { display: inline-block; padding: .2rem .7rem; border-radius: 999px; font-size: .82rem; color: var(--muted);
  border: 1px dashed var(--border); }

/* inner pages: banner, chips, cards */
.banner { display: flex; align-items: center; justify-content: space-between; gap: 1rem; background: var(--hero);
  border: 1px solid var(--border); border-radius: 26px; padding: 1.2rem 1.8rem; box-shadow: var(--shadow);
  margin-bottom: 1.1rem; overflow: hidden; }
.banner-l { display: flex; align-items: center; gap: 1rem; }
.banner-ico { width: 62px; height: 62px; border-radius: 50%; background: var(--panel); display: flex; align-items: center;
  justify-content: center; font-size: 1.8rem; box-shadow: var(--shadow); flex-shrink: 0; }
.banner-t { font-size: 1.7rem; font-weight: 800; color: var(--text); line-height: 1.15; }
.banner-s { color: var(--text); opacity: .85; margin-top: .2rem; }
.banner-r img { height: 112px; width: auto; display: block; }
@media (max-width: 820px) { .banner-r { display: none; } }
[class*="st-key-chips_"] [role="radiogroup"] { flex-direction: row; flex-wrap: wrap; gap: .5rem; }
[class*="st-key-chips_"] [data-testid="stRadio"] label { width: auto; padding: .35rem 1rem; border-radius: 999px;
  background: var(--panel); border: 1px solid var(--border); cursor: pointer; }
[class*="st-key-chips_"] [data-testid="stRadio"] label:has(input:checked) { background: var(--accent); border-color: var(--accent); }
[class*="st-key-chips_"] [data-testid="stRadio"] label:has(input:checked) p { color: #fff; font-weight: 600; }
[class*="st-key-catc_"] { border-radius: 22px; padding: 1.1rem 1.1rem .8rem; box-shadow: var(--shadow); margin-bottom: .5rem; }
[class*="st-key-catc_"] .stButton { display: flex; justify-content: flex-end; }
[class*="st-key-catc_"] .stButton > button { width: auto; min-height: 2.2rem; border-radius: 999px; padding: .15rem 1.1rem; }
.cc-top { display: flex; gap: .8rem; align-items: flex-start; min-height: 6.2rem; }
.cc-ico { font-size: 2.1rem; line-height: 1; }
.cc-title { font-weight: 700; color: var(--text); font-size: 1.05rem; }
.cc-desc { font-size: .85rem; color: var(--muted); line-height: 1.38; margin-top: .25rem; }
.cc-count { display: inline-block; padding: .2rem .7rem; border-radius: 999px; font-size: .78rem; font-weight: 600; color: var(--text);
  margin-top: .45rem; }
[class*="st-key-sc_"] { background: var(--panel); border: 1px solid var(--border); border-radius: 20px; padding: .9rem 1.1rem;
  margin-bottom: .7rem; box-shadow: var(--shadow); }
.sc { display: flex; gap: 1rem; align-items: center; }
.sc-ico { width: 64px; height: 64px; border-radius: 16px; display: flex; align-items: center; justify-content: center;
  font-size: 1.9rem; flex-shrink: 0; }
.sc-title { font-weight: 700; font-size: 1.08rem; color: var(--text); }
.sc-desc { color: var(--muted); font-size: .9rem; margin: .15rem 0 .45rem; line-height: 1.4; }
.tag { display: inline-block; padding: .12rem .62rem; border-radius: 999px; font-size: .75rem; font-weight: 600; margin-right: .35rem;
  color: var(--text); border: 1px solid transparent; }
.sc-date { font-size: .78rem; color: var(--muted); text-align: right; margin-bottom: .35rem; }
[class*="st-key-sc_"] .stButton > button { min-height: 2.4rem; border-radius: 999px; }
.st-key-morehelp { background: var(--hero); border: 1px solid var(--border); border-radius: 22px; padding: .9rem 1.4rem; margin-top: 1rem; }
.st-key-morehelp .card-title { margin: 0; }

/* inputs, expanders, popovers */
[data-testid="stExpander"] { border: 1px solid var(--border); border-radius: 16px; background: var(--panel); box-shadow: var(--shadow); }
[data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="select"] > div { background: var(--panel) !important;
  border-color: var(--border) !important; }
[data-testid="stTextInput"] [data-baseweb="input"] { border-radius: 999px !important; }
input, textarea { color: var(--text) !important; }
[data-testid="stPopoverBody"], [data-baseweb="popover"] ul, [data-baseweb="menu"] { background: var(--panel) !important; }
[data-baseweb="menu"] li, [data-baseweb="menu"] li span { color: var(--text) !important; }
"""

# small illustrations (inline SVG; colours come from the theme)
HERO_ILLUS = """<svg viewBox="0 0 380 230" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
<g fill="var(--ill4)" opacity=".75"><ellipse cx="86" cy="52" rx="34" ry="13"/><ellipse cx="112" cy="45" rx="22" ry="12"/><ellipse cx="318" cy="70" rx="32" ry="12"/><ellipse cx="338" cy="63" rx="20" ry="11"/></g>
<rect x="30" y="196" width="320" height="10" rx="5" fill="var(--ill2)" opacity=".55"/>
<rect x="64" y="148" width="72" height="50" rx="3" fill="var(--ill1)"/><rect x="244" y="148" width="72" height="50" rx="3" fill="var(--ill1)"/>
<rect x="56" y="140" width="88" height="10" rx="3" fill="var(--ill2)"/><rect x="236" y="140" width="88" height="10" rx="3" fill="var(--ill2)"/>
<rect x="118" y="112" width="144" height="86" rx="3" fill="var(--ill1)"/>
<rect x="108" y="104" width="164" height="12" rx="3" fill="var(--ill2)"/>
<path d="M132 104 Q190 38 248 104 Z" fill="var(--ill3)"/><rect x="187" y="30" width="5" height="26" fill="var(--ill3)"/>
<g fill="var(--ill3)"><rect x="140" y="120" width="14" height="76" rx="2"/><rect x="167" y="120" width="14" height="76" rx="2"/><rect x="199" y="120" width="14" height="76" rx="2"/><rect x="226" y="120" width="14" height="76" rx="2"/></g>
<g fill="var(--ill4)" opacity=".85"><rect x="78" y="158" width="14" height="14" rx="2"/><rect x="104" y="158" width="14" height="14" rx="2"/><rect x="262" y="158" width="14" height="14" rx="2"/><rect x="288" y="158" width="14" height="14" rx="2"/></g>
<rect x="116" y="196" width="148" height="8" rx="2" fill="var(--ill2)"/>
<g><rect x="42" y="176" width="5" height="22" fill="#5aa77a"/><ellipse cx="45" cy="168" rx="21" ry="26" fill="#58c08a"/><rect x="333" y="176" width="5" height="22" fill="#5aa77a"/><ellipse cx="336" cy="168" rx="21" ry="26" fill="#58c08a"/></g>
</svg>"""
SAVED_ILLUS = """<svg viewBox="0 0 230 120" aria-hidden="true"><path d="M168 108c-14-26 8-44 30-38-2 24-12 36-30 38z" fill="#6cc78f"/><path d="M186 108c-4-20 12-30 28-24-4 18-12 26-28 24z" fill="#4fb57a"/>
<rect x="84" y="8" width="70" height="92" rx="11" fill="var(--panel)" stroke="var(--border)" stroke-width="2"/>
<polygon points="119,30 126,47 144,48 130,59 135,77 119,67 103,77 108,59 94,48 112,47" fill="#f5a623"/></svg>"""
HELP_ILLUS = """<svg viewBox="0 0 230 120" aria-hidden="true"><circle cx="66" cy="42" r="28" fill="var(--panel)" stroke="var(--border)" stroke-width="2"/>
<text x="66" y="54" font-size="36" text-anchor="middle" fill="var(--accent)" font-weight="800" font-family="Inter,sans-serif">?</text>
<circle cx="158" cy="50" r="21" fill="#f1c9a5"/><path d="M122 114q8-32 36-32t36 32z" fill="var(--accent)"/>
<path d="M137 48a21 21 0 0 1 42 0" stroke="#27345f" stroke-width="5" fill="none"/><rect x="132" y="45" width="9" height="17" rx="4" fill="#27345f"/><rect x="175" y="45" width="9" height="17" rx="4" fill="#27345f"/></svg>"""
CAT_ILLUS = """<svg viewBox="0 0 440 110" preserveAspectRatio="xMaxYMax meet" aria-hidden="true"><path d="M0 110V72Q70 30 140 62T270 56T440 38V110Z" fill="#a9dc9d"/>
<path d="M0 110V88Q90 62 180 84T340 76T440 72V110Z" fill="#7cc58a"/><g fill="#4fae78"><ellipse cx="90" cy="62" rx="10" ry="14"/><ellipse cx="246" cy="58" rx="9" ry="13"/><ellipse cx="380" cy="52" rx="11" ry="15"/></g>
<g fill="#3d9566"><rect x="89" y="70" width="3" height="10"/><rect x="245" y="66" width="3" height="10"/><rect x="379" y="62" width="3" height="10"/></g></svg>"""
ICON_SVG = {   # flat icons in the mockup's colours; replace any of them by putting assets/icons/<key>.png in the project
 "discover": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 48"><circle cx="24" cy="24" r="23" fill="#e3edff"/><circle cx="22" cy="22" r="10" fill="#f4f8ff" stroke="#2563eb" stroke-width="4.5"/><line x1="30" y1="30" x2="38" y2="38" stroke="#2563eb" stroke-width="5.5" stroke-linecap="round"/></svg>',
 "elig": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 48"><circle cx="24" cy="24" r="22" fill="#22b35a"/><path d="M14 25l7 7 13-15" stroke="#fff" stroke-width="5" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>',
 "docs": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 48"><path d="M11 5h17l9 9v27a3 3 0 0 1-3 3H11a3 3 0 0 1-3-3V8a3 3 0 0 1 3-3z" fill="#8b5cf6"/><path d="M28 5l9 9h-7a2 2 0 0 1-2-2z" fill="#c4b0fb"/><path d="M15 24h18M15 30h18M15 36h11" stroke="#fff" stroke-width="3" stroke-linecap="round"/></svg>',
 "apply": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 48"><path d="M28 3L10 27h11l-4 18 21-27H27z" fill="#f59e0b"/><path d="M28 3L10 27h11z" fill="#fbbf24"/></svg>',
 "farmers": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 48"><rect x="18" y="8" width="12" height="7" rx="2" fill="#66bb6a"/><rect x="14" y="14" width="19" height="17" rx="3" fill="#43a047"/><rect x="31" y="21" width="14" height="10" rx="2" fill="#2e7d32"/><circle cx="17" cy="35" r="9" fill="#2b2b2b"/><circle cx="17" cy="35" r="4.2" fill="#e53935"/><circle cx="39" cy="37" r="6" fill="#2b2b2b"/><circle cx="39" cy="37" r="2.8" fill="#e53935"/></svg>',
 "students": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 48"><path d="M10 25v9c0 3 6 6 14 6s14-3 14-6v-9l-14 7z" fill="#2b7bf0"/><polygon points="24,8 46,19 24,30 2,19" fill="#1e63d8"/><rect x="42" y="20" width="3" height="15" rx="1.5" fill="#f5a623"/></svg>',
 "health": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 48"><rect x="17" y="4" width="14" height="40" rx="5" fill="#e53935"/><rect x="4" y="17" width="40" height="14" rx="5" fill="#e53935"/><rect x="20" y="9" width="8" height="30" rx="3" fill="#ef5350"/></svg>',
 "business": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 48"><path d="M17 17v-4a3 3 0 0 1 3-3h8a3 3 0 0 1 3 3v4" stroke="#6d4129" stroke-width="3.5" fill="none"/><rect x="5" y="16" width="38" height="26" rx="5" fill="#8d5a3b"/><rect x="5" y="26" width="38" height="4" fill="#6d4129"/><rect x="21" y="24" width="6" height="8" rx="1.5" fill="#f5c542"/></svg>',
 "women": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 48"><path d="M12 21C11 9 17 4 24 4s13 5 12 17c0 5-2 9-4 11H16c-2-2-4-6-4-11z" fill="#5b2a86"/><circle cx="24" cy="19" r="9" fill="#f1c9a5"/><path d="M7 47c0-9 8-14 17-14s17 5 17 14z" fill="#8e4bd2"/></svg>',
 "seniors": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 48"><path d="M14 16c0-6 4-9 10-9s10 3 10 9" fill="none" stroke="#cfcfcf" stroke-width="3" stroke-linecap="round"/><circle cx="24" cy="19" r="9" fill="#d9a066"/><path d="M7 47c0-9 8-14 17-14s17 5 17 14z" fill="#f59e0b"/></svg>',
}
BOLT = '<svg viewBox="0 0 24 24" width="24" height="24" aria-hidden="true"><path d="M13 2 4 14h6l-1 8 9-12h-6z" fill="var(--accent)"/></svg>'
GRID = ('<svg viewBox="0 0 24 24" width="24" height="24" aria-hidden="true"><g fill="var(--accent)"><rect x="3" y="3" width="8" height="8" rx="2"/>'
        '<rect x="13" y="3" width="8" height="8" rx="2"/><rect x="3" y="13" width="8" height="8" rx="2"/><rect x="13" y="13" width="8" height="8" rx="2"/></g></svg>')
USER = ('<svg viewBox="0 0 24 24" width="22" height="22" aria-hidden="true"><circle cx="12" cy="8" r="4.2" fill="var(--accent)"/>'
        '<path d="M4 21c0-4.4 3.6-7 8-7s8 2.6 8 7z" fill="var(--accent)"/></svg>')

def nav_svg(kind, c):
    body = {
        "home": f'<path d="M3 11.2 12 3.6l9 7.6V21h-6.2v-6H9.2v6H3z" fill="{c}"/>',
        "grid": f'<g fill="{c}"><rect x="3" y="3" width="8" height="8" rx="2"/><rect x="13" y="3" width="8" height="8" rx="2"/><rect x="3" y="13" width="8" height="8" rx="2"/><rect x="13" y="13" width="8" height="8" rx="2"/></g>',
        "star": f'<polygon points="12,2.5 14.9,8.6 21.5,9.4 16.6,14 17.9,20.6 12,17.3 6.1,20.6 7.4,14 2.5,9.4 9.1,8.6" fill="{c}"/>',
        "help": f'<path d="M8.3 8.9a3.8 3.8 0 1 1 5.7 3.3c-1.3.8-2 1.5-2 2.9" stroke="{c}" stroke-width="2.6" fill="none" stroke-linecap="round"/><circle cx="12" cy="19.2" r="1.6" fill="{c}"/>',
    }[kind]
    return data_uri(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">{body}</svg>')

SUN_SVG = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><circle cx="12" cy="12" r="4.6" fill="#f59e0b"/>'
           '<g stroke="#f59e0b" stroke-width="2.2" stroke-linecap="round"><path d="M12 2.5v2.6M12 18.9v2.6M2.5 12h2.6M18.9 12h2.6M5.3 5.3l1.8 1.8M16.9 16.9l1.8 1.8M5.3 18.7l1.8-1.8M16.9 7.1l1.8-1.8"/></g></svg>')
MOON_SVG = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path d="M20.5 14.6A8.6 8.6 0 0 1 9.4 3.5a8.6 8.6 0 1 0 11.1 11.1z" fill="#d6defe"/></svg>'
BOOKMARK = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path d="M6 3h12a1 1 0 0 1 1 1v17l-7-4.6L5 21V4a1 1 0 0 1 1-1z" fill="var(--accent)"/></svg>'
HELP_ICON = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><circle cx="12" cy="12" r="10.5" fill="var(--accent)"/>'
             '<path d="M8.6 9a3.4 3.4 0 1 1 5.2 2.9c-1.2.8-1.8 1.4-1.8 2.6" stroke="#fff" stroke-width="2.4" fill="none" stroke-linecap="round"/>'
             '<circle cx="12" cy="18" r="1.4" fill="#fff"/></svg>')


def esc(x):
    return _html.escape(str(x), quote=True)

def h(s):
    """Collapse an HTML snippet onto one line so Markdown never treats it as a code block."""
    return " ".join(line.strip() for line in s.strip().splitlines())

def _md(body, unsafe_allow_html=False):
    """Render HTML with st.html when available (reliable for CSS and HTML); plain Markdown otherwise."""
    if unsafe_allow_html and hasattr(st, "html"):
        st.html(body)
    else:
        st.markdown(body, unsafe_allow_html=unsafe_allow_html)

APP_ROOT = os.path.dirname(os.path.abspath(__file__))

def data_uri(svg):
    if "xmlns=" not in svg:
        svg = svg.replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ', 1)
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode("utf-8")).decode()

def paint(svg, pal):
    """Fill in the theme colours: images cannot use CSS variables."""
    for k, v in pal.items():
        svg = svg.replace(f"var(--{k})", v)
    return svg

def asset_uri(name):
    """A picture you put in the project's assets folder (assets/<name>.png, .jpg, .webp or .svg) beats the drawn one."""
    for ext, mime in ((".png", "image/png"), (".jpg", "image/jpeg"), (".jpeg", "image/jpeg"),
                      (".webp", "image/webp"), (".svg", "image/svg+xml")):
        path = os.path.join(APP_ROOT, "assets", *name.split("/")) + ext
        if os.path.exists(path):
            with open(path, "rb") as f:
                return f"data:{mime};base64," + base64.b64encode(f.read()).decode()
    return None

def small(svg, size=24):
    return f'<img alt="" width="{size}" height="{size}" style="display:block" src="{data_uri(paint(svg, PAL))}">'

def art_img(svg, asset=None):
    return f'<img alt="" src="{(asset_uri(asset) if asset else None) or data_uri(paint(svg, PAL))}">'

def btn(target, label, **kw):
    """A button that fills its column (newer Streamlit versions default to a shrink-wrapped one)."""
    try:
        return target.button(label, width="stretch", **kw)
    except TypeError:
        return target.button(label, **kw)

def _css(light, cat_keys):
    v = LIGHT if light else DARK
    root = ":root{" + ";".join(f"--{k}:{val}" for k, val in v.items()) + "}"
    extra = []
    for k, icon, _label, _q in GROUPS:
        uri = asset_uri(f"icons/{k}") or data_uri(ICON_SVG[k])
        extra.append(f'.st-key-b_{k} button::before{{background-image:url("{uri}")}}')
    for k, icon, _title, sub, _q, rgb in QUICK:
        uri = asset_uri(f"icons/{k}") or data_uri(ICON_SVG[k])
        extra.append(f'.st-key-qa_{k} button::before{{background-image:url("{uri}")}}'
                     f'.st-key-qa_{k} button p::after{{content:"{sub}"}}')
    for k in cat_keys:
        rgb = cat_style(k)[3]
        extra.append(f".st-key-catc_{ckey(k)}{{background:linear-gradient(135deg,rgba({rgb},.17),rgba({rgb},.05));"
                     f"border:1px solid rgba({rgb},.38)}}")
    active = NAV.index(st.session_state.page) if st.session_state.page in NAV else 0
    for i, kind in enumerate(("home", "grid", "star", "help")):
        on = i == active
        extra.append(f'.st-key-nav_{i} button::before{{background-image:url("{nav_svg(kind, v["navicon_on"] if on else v["navicon"])}")}}')
        if on:
            extra.append(f'.st-key-nav_{i} button{{background:{v["navbg"]} !important;border-color:{v["navborder"]} !important}}'
                         f'.st-key-nav_{i} button p{{color:{v["navtext"]} !important;font-weight:600}}')
    extra.append(f'.st-key-themebtn button::before{{background-image:url("{data_uri(SUN_SVG if light else MOON_SVG)}")}}')
    css = re.sub(r"\s+", " ", root + STATIC_CSS + "".join(extra))
    _md("<style>@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800"
        "&family=Noto+Sans+Devanagari:wght@400;600&display=swap');" + css + "</style>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# State and callbacks
# ---------------------------------------------------------------------------
if "memory" not in st.session_state:
    st.session_state.memory = ChatMemory()
st.session_state.setdefault("saved", {})
st.session_state.setdefault("page", NAV[0])
st.session_state.setdefault("light", True)
st.session_state.setdefault("cat_view", None)
PAL = LIGHT if st.session_state.light else DARK
memory = st.session_state.memory

catalog = scheme_catalog()
CARDS = scheme_cards()
all_names = sorted({n for names in catalog.values() for n in names})
_css(st.session_state.light, list(catalog.keys()))

def ask(q):
    st.session_state.pending_q = q
    st.session_state.page = NAV[0]

def goto(i):
    st.session_state.page = NAV[i]
    if i == 1:
        st.session_state.cat_view = None

def toggle_theme():
    st.session_state.light = not st.session_state.light

def go_chat():
    st.session_state.page = NAV[0]

def explore(key):
    st.session_state.cat_view = key
    st.session_state.page = NAV[1]

def back_to_categories():
    st.session_state.cat_view = None

def save_sources(sources):
    today = datetime.now().strftime("%d %b %Y")
    for name, url in sources:
        st.session_state.saved.setdefault(name, {"url": url, "date": today})

def unsave(name):
    st.session_state.saved.pop(name, None)

def clear_all():
    st.session_state.memory.clear()

def ask_from_filter():
    s = st.session_state
    who = f"I am a {s.elig_age} year old {s.elig_job.lower()}"
    if s.elig_gender != "Not specified":
        who += f" ({s.elig_gender.lower()})"
    if s.elig_state.strip():
        who += f" from {s.elig_state.strip()}"
    ask(f"{who}, with annual family income {s.elig_income.lower()}. Which government schemes can I apply for?")

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    _logo = asset_uri("logo")
    _logo_html = f'<img alt="" src="{_logo}" style="width:52px;height:52px;border-radius:15px">' if _logo else '<div class="logo-s">S</div>'
    _md(h(f"""<div class="brand">{_logo_html}<div>
        <div class="brand-name">Sarkari Saathi</div>
        <div class="brand-tag">Your Government Schemes Assistant</div></div></div>"""), unsafe_allow_html=True)
    with kc("nav"):
        for _i, _label in enumerate(NAV):
            btn(st, _label, key=f"nav_{_i}", on_click=goto, args=(_i,))
    st.write("")

    if HAS_POPOVER:
        try:
            filter_box = st.popover(f"{ico('filter_alt', '🎯')} Eligibility Filter", width="stretch")
        except TypeError:
            filter_box = st.popover(f"{ico('filter_alt', '🎯')} Eligibility Filter")
    else:
        filter_box = st.expander("🎯 Eligibility Filter")
    with filter_box:
        st.number_input("Age", 5, 100, 25, key="elig_age")
        st.selectbox("Occupation", ["Farmer", "Student", "Salaried employee", "Self-employed or business owner",
                                    "Job seeker", "Homemaker", "Daily wage worker", "Senior citizen"], key="elig_job")
        st.selectbox("Gender", ["Not specified", "Female", "Male", "Other"], key="elig_gender")
        st.text_input("State (optional)", key="elig_state", placeholder="e.g. Madhya Pradesh")
        st.selectbox("Annual family income", ["Below ₹1 lakh", "₹1 to 2.5 lakh", "₹2.5 to 5 lakh", "Above ₹5 lakh"],
                     key="elig_income")
        btn(st, "Find my schemes", on_click=ask_from_filter, key="elig_go")
    st.write("")

    if st.session_state.page == NAV[0]:
        with kc("know"):
            _md(f'<div class="card-title">{small(USER, 22)} What I know about you</div>', unsafe_allow_html=True)
            chips = []
            if memory.name:
                chips.append(("Name", memory.name))
            chips += [(k.replace("_", " ").title(), v) for k, v in memory.profile.items()]
            if memory.topic:
                chips.append(("Looking for", memory.topic))
            if chips:
                _md(h("".join(f'<span class="chip"><b>{esc(k)}</b>{esc(v)}</span>' for k, v in chips)), unsafe_allow_html=True)
            else:
                _md('<div class="card-text">Nothing yet. Tell me your age, job, income or state and I will use it.</div>',
                    unsafe_allow_html=True)
            btn(st, f"{ico('delete', '🗑️')} Clear chat and details", on_click=clear_all, key="clear_all")
    else:
        with kc("askcard"):
            _md('<div class="card-title">✨ Ask me anything!</div><div class="card-text">Get information about schemes, '
                'eligibility and benefits in simple language.</div>', unsafe_allow_html=True)
            btn(st, "Start Chat  →", on_click=go_chat, key="startchat")
    st.write("")
    _md('<hr class="side-hr">', unsafe_allow_html=True)
    st.caption("Data: Government Sources", help=f"Index built from {data_version()}")

# ---------------------------------------------------------------------------
# Shared pieces
# ---------------------------------------------------------------------------
# top bar: light / dark switch (fixed at the top right, next to Streamlit's own Deploy button)
st.button("Theme", key="themebtn", on_click=toggle_theme,
          help="Switch to dark mode" if st.session_state.light else "Switch to light mode")

def render_sources(sources):
    pills = []
    for name, url in sources:
        safe = url if str(url).startswith(("http://", "https://")) else "#"
        pills.append(f'<a class="src" href="{esc(safe)}" target="_blank" rel="noopener">🔗 {esc(name)}</a>')
    _md('<div class="sec">Sources</div>' + "".join(pills), unsafe_allow_html=True)

def show_reply(text, sources, note="", idx=None):
    if note:
        _md(f'<div class="understood">Understood as: {esc(note)}</div>', unsafe_allow_html=True)
    _md(text)
    if sources:
        render_sources(sources)
        if idx is not None:
            btn(st, "⭐ Save these schemes", key=f"save_{idx}", on_click=save_sources, args=(sources,))

def banner(title, subtitle, icon, art):
    if icon.lstrip().startswith("<svg"):
        icon = small(icon, 30)
    if art.lstrip().startswith("<svg"):
        art = art_img(art)
    _md(h(f'<div class="banner"><div class="banner-l"><div class="banner-ico">{icon}</div><div>'
          f'<div class="banner-t">{esc(title)}</div><div class="banner-s">{esc(subtitle)}</div></div></div>'
          f'<div class="banner-r">{art}</div></div>'), unsafe_allow_html=True)

def scheme_row(prefix, i, name, saved_date=None, removable=False):
    info = CARDS.get(name, {})
    title, _desc, emoji, rgb = cat_style(info.get("category"))
    tags = f'<span class="tag" style="background:rgba({rgb},.16);border-color:rgba({rgb},.4)">{esc(title)}</span>'
    level = info.get("level")
    if level:
        lrgb = "34,197,94" if level == "Central" else "59,130,246"
        tags += f'<span class="tag" style="background:rgba({lrgb},.14);border-color:rgba({lrgb},.4)">{esc(level)} Scheme</span>'
    blurb = info.get("blurb") or ""
    with kc(f"sc_{prefix}_{i}"):
        left, right = st.columns([5, 1.5])
        with left:
            _md(h(f'<div class="sc"><div class="sc-ico" style="background:rgba({rgb},.16)">{emoji}</div><div>'
                  f'<div class="sc-title">{esc(name)}</div><div class="sc-desc">{esc(blurb)}</div>{tags}</div></div>'),
                unsafe_allow_html=True)
        with right:
            if saved_date:
                _md(f'<div class="sc-date">🔖 Saved on {esc(saved_date)}</div>', unsafe_allow_html=True)
            btn(st, "View Details  →", key=f"vd_{prefix}_{i}", on_click=ask,
                      args=(f"Tell me about {name}: benefits, eligibility, documents and how to apply.",))
            if removable:
                btn(st, "Remove", key=f"rm_{prefix}_{i}", on_click=unsave, args=(name,))

def chips(name, options):
    """A row of selectable chips (st.pills when available, otherwise a horizontal radio)."""
    if st.session_state.get(name) not in options:
        st.session_state[name] = options[0]
    if hasattr(st, "pills"):
        try:
            st.pills(name, options, selection_mode="single", key=name, label_visibility="collapsed")
        except TypeError:
            st.radio(name, options, horizontal=True, key=name, label_visibility="collapsed")
    else:
        st.radio(name, options, horizontal=True, key=name, label_visibility="collapsed")
    return st.session_state.get(name) if st.session_state.get(name) in options else options[0]

def level_ok(name, level):
    got = CARDS.get(name, {}).get("level", "")
    if level == "All" or not got:
        return True
    return (level == "Central Govt" and got == "Central") or (level == "State Govt" and got == "State")

# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def home_sections():
    n = len(all_names)
    _md(h(f"""<div class="hero2"><div>
        <div class="h-title">Namaste! 🙏<br>I'm your <b>Sarkari Saathi</b></div>
        <div class="h-sub">I help you find, understand and apply for government schemes, in English, Hindi or Hinglish.</div>
        <div class="h-pills"><span><i>✓</i>Ask a question</span><span><i>✓</i>Check eligibility</span><span><i>✓</i>Know what you need</span></div>
        </div><div class="h-ill">{art_img(HERO_ILLUS, "hero")}</div></div>"""), unsafe_allow_html=True)
    if not n:
        st.info("The scheme index was not found. Run  python app\\main.py ingest  first.")

    _md(f'<div class="sec2">{small(BOLT, 24)} Quick Actions</div>', unsafe_allow_html=True)
    with kc("qa"):
        for col, (k, icon, title, _sub, q, _rgb) in zip(st.columns(4), QUICK):
            btn(col, title if HAS_KEYS else f"{icon} {title}", key=f"qa_{k}", on_click=ask, args=(q,))

    _md(f'<div class="sec2">{small(GRID, 24)} Browse by Category</div>', unsafe_allow_html=True)
    with kc("browse"):
        for row in range(0, len(GROUPS), 3):
            for col, (k, icon, label, q) in zip(st.columns(3), GROUPS[row:row + 3]):
                btn(col, label if HAS_KEYS else f"{icon} {label}", key=f"b_{k}", on_click=ask, args=(q,))

def handle(q):
    with st.chat_message("user", avatar="🙂"):
        _md(q)
    with st.chat_message("assistant", avatar="🏛️"):
        status, body = st.empty(), st.empty()
        shown, reply = "", None
        try:
            for kind, payload in chat_stream(q, memory):
                if kind == "status":
                    with status.container():
                        _md(f'<span class="thinking">⏳ {esc(payload)}</span>', unsafe_allow_html=True)
                elif kind == "token":
                    shown += payload
                    status.empty()
                    body.markdown(shown + "▌")
                else:
                    reply = payload
            status.empty()
            body.empty()
        except Exception as e:
            status.empty()
            body.empty()
            if any(k in str(e).lower() for k in ("503", "429", "overload", "unavailable", "rate limit", "timed out", "timeout")):
                st.error("The AI service is busy right now. Please wait a minute and ask again.")
            else:
                st.error(f"Something went wrong: {e}")
            return False
        added = bool(memory.turns) and memory.turns[-1].get("q") == q.strip()
        if reply and not added:
            show_reply(reply["text"], reply["sources"], reply.get("note", ""))
        return added

def page_chat():
    typed = st.chat_input("Type your question, e.g. I am a farmer with 2 acres, which schemes can I apply for?")
    q = typed or st.session_state.pop("pending_q", None)
    if not memory.turns and not q:
        home_sections()
    last = len(memory.turns) - 1
    for i, turn in enumerate(memory.turns):
        with st.chat_message("user", avatar="🙂"):
            _md(turn["q"])
        with st.chat_message("assistant", avatar="🏛️"):
            show_reply(turn["a"], turn["sources"], turn.get("note", ""), idx=i)
        if i == last and not q and turn.get("intent") in ("discover", "recommend") and memory.candidates:
            _md('<div class="sec">Want to apply? Pick one</div>', unsafe_allow_html=True)
            for j, name in enumerate(memory.candidates[:3]):
                q_apply = f"How do I apply for {name}?"
                btn(st, f"📝 {q_apply}", key=f"apply_{i}_{j}", on_click=ask, args=(q_apply,))
    if q and handle(q):
        st.rerun()          # redraw from memory so every reply gets its Save button

def page_categories():
    banner("Scheme Categories", "Explore schemes based on your profile and needs", GRID, CAT_ILLUS)
    if not catalog:
        st.info("No index found yet. Run  python app\\main.py ingest  to build it, then reload this page.")
        return
    left, right = st.columns([3, 2])
    term = left.text_input("Search", placeholder="Search schemes by name or category...", label_visibility="collapsed",
                           key="cat_search").strip().lower()
    with right:
        with kc("chips_level"):
            level = chips("cat_level", ["All", "Central Govt", "State Govt"])
    if term:
        hits = [n for n in all_names if level_ok(n, level) and
                (term in n.lower() or term in cat_style(CARDS.get(n, {}).get("category"))[0].lower())]
        st.caption(f"{len(hits)} schemes match")
        for i, name in enumerate(hits[:40]):
            scheme_row("find", i, name)
        return
    view = st.session_state.cat_view
    if view is not None and view in catalog:
        title = cat_style(view)[0]
        btn(st, "←  All categories", on_click=back_to_categories, key="back_cats")
        names = [n for n in catalog[view] if level_ok(n, level)]
        _md(f'<div class="sec2">{esc(title)} ({len(names)})</div>', unsafe_allow_html=True)
        for i, name in enumerate(names[:60]):
            scheme_row("cat", i, name)
        return
    items = []
    for key, names in catalog.items():
        n = len([x for x in names if level_ok(x, level)])
        if n:
            items.append((key, n))
    if not items:
        st.info("No schemes in this view.")
    for row in range(0, len(items), 4):
        for col, (key, n) in zip(st.columns(4), items[row:row + 4]):
            title, desc, emoji, rgb = cat_style(key)
            with col:
                with kc(f"catc_{ckey(key)}"):
                    _md(h(f'<div class="cc-top"><div class="cc-ico">{emoji}</div><div><div class="cc-title">{esc(title)}</div>'
                          f'<div class="cc-desc">{esc(desc)}</div></div></div>'
                          f'<span class="cc-count" style="background:rgba({rgb},.2)">{n} Scheme{"s" if n != 1 else ""}</span>'),
                        unsafe_allow_html=True)
                    btn(st, "Explore  →", key=f"ex_{ckey(key)}", on_click=explore, args=(key,))

def page_saved():
    saved = {n: (v if isinstance(v, dict) else {"url": v, "date": ""}) for n, v in st.session_state.saved.items()}
    banner("Your Saved Schemes", "Schemes you have saved for later reference", BOOKMARK, SAVED_ILLUS)
    if not saved:
        with kc("morehelp"):
            c1, c2 = st.columns([4, 1])
            c1.markdown("Nothing saved yet. Under any answer that names schemes, click **Save these schemes**.")
            btn(c2, "Go to Chat  →", on_click=go_chat, key="gochat")
        return
    counts = {}
    for name in saved:
        title = cat_style(CARDS.get(name, {}).get("category"))[0]
        counts[title] = counts.get(title, 0) + 1
    options = [f"All ({len(saved)})"] + [f"{t} ({c})" for t, c in counts.items()]
    with kc("chips_saved"):
        pick = chips("saved_filter", options)
    group = None if pick == options[0] else pick.rsplit(" (", 1)[0]
    shown = [n for n in saved if group is None or cat_style(CARDS.get(n, {}).get("category"))[0] == group]
    for i, name in enumerate(shown):
        scheme_row("sv", i, name, saved_date=saved[name]["date"], removable=True)

def page_help():
    banner("Help & FAQs", "Find answers to common questions or get help with using Sarkari Saathi.", HELP_ICON, HELP_ILLUS)
    term = st.text_input("Search", placeholder="Search questions...", label_visibility="collapsed", key="help_search").strip().lower()
    _md('<div class="sec2">✨ Frequently Asked Questions</div>', unsafe_allow_html=True)
    shown = [(q, a) for q, a in FAQS if not term or term in q.lower() or term in a.lower()]
    if not shown:
        st.info("No question matches. Try the chat, it can answer in simple language.")
    for q, a in shown:
        with st.expander(q):
            st.write(a)
    with kc("morehelp"):
        c1, c2 = st.columns([4, 1])
        c1.markdown("**Need more help?**  \nAsk your question in the chat and get instant answers.")
        btn(c2, "Go to Chat  →", on_click=go_chat, key="gochat")

{NAV[0]: page_chat, NAV[1]: page_categories, NAV[2]: page_saved, NAV[3]: page_help}[st.session_state.page]()