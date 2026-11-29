# Sarkari Saathi

**A chatbot that helps people find, understand and apply for Indian government schemes, in English, Hindi and Hinglish.**

Ask a question such as *"Can a Class IV government employee get PM Kisan?"* or tell it about yourself
(*"I am a 30 year old farmer from Punjab"*). Sarkari Saathi searches the official scheme text, answers only from that
text, shows the source link, and says so when it does not know instead of guessing.

> **Not an official government service.** Answers come from a snapshot of scheme pages (October 2026). Rules change,
> so always confirm on the official portal linked under each answer before you apply.

<p align="center">
  <img src="screenshots/01-home-light.png" alt="Sarkari Saathi home screen, light theme" width="92%">
</p>

## Contents

- [Features](#features)
- [Screenshots](#screenshots)
- [How it works](#how-it-works)
- [Quick start](#quick-start)
- [Configuration](#configuration)
- [Commands](#commands)
- [Evaluation](#evaluation)
- [Project structure](#project-structure)
- [Troubleshooting](#troubleshooting)
- [Limitations](#limitations)
- [Privacy](#privacy)

## Features

- **Answers only from the scheme text.** Every answer links to its source. If the data does not contain the answer
  (a future year, a wage rate that is not listed, a scheme that does not exist), the bot says so.
- **Three languages.** Replies in the language you write in: English, Hindi (Devanagari) or Hinglish (Hindi in English
  letters). Say *"English please"* or *"Hindi me batao"* to switch.
- **Remembers the conversation.** Tell it your age, job, income or state once; follow-up questions like
  *"what documents do I need?"* are understood without repeating the scheme name.
- **Handles exceptions in the rules.** For example PM-KISAN excludes government employees *except* Multi Tasking /
  Class IV / Group D staff. Plain-language "Author Notes" and "Update Notes" in the data keep the model from missing
  such exceptions.
- **Helps you decide.** Discovers schemes for a group of people, checks your details against the eligibility text
  (*looks eligible*, *not eligible*, or *which detail is missing*) and walks you through documents and steps.
- **Friendly interface.** Home screen with quick actions, scheme categories, a saved-schemes list, an eligibility
  filter, Help and FAQs, and a light and a dark theme.
- **Robust to outages.** If the main AI model is busy, the app moves to a backup model and then to a second provider.
- **Works on locked-down Windows PCs.** If Smart App Control blocks `torch`, search can run through an embeddings API
  instead (see [Troubleshooting](#troubleshooting)).

## Screenshots

| | |
|---|---|
| <img src="screenshots/02-home-dark.png" alt="Home, dark theme"> **Dark theme** | <img src="screenshots/03-answer-with-sources.png" alt="An answer with sources"> **Answer with sources and exception handling** |
| <img src="screenshots/04-hindi-answer.png" alt="A Hindi answer"> **Hindi reply to a Hinglish question** | <img src="screenshots/05-refusal.png" alt="A refusal"> **Says "not in my data" instead of guessing** |
| <img src="screenshots/06-memory-and-sidebar.png" alt="Conversation memory"> **Remembers what you told it** | <img src="screenshots/07-eligibility-filter.png" alt="Eligibility filter"> **Eligibility filter** |
| <img src="screenshots/08-categories.png" alt="Scheme categories"> **Scheme categories** | <img src="screenshots/09-saved-schemes.png" alt="Saved schemes"> **Saved schemes** |
| <img src="screenshots/10-help-faqs.png" alt="Help and FAQs"> **Help and FAQs** | <img src="screenshots/11-terminal-status.png" alt="Status command"> **`status` checks the whole setup** |

## How it works

```mermaid
flowchart LR
    U[Your question] --> R{"Router (chat.py)"}
    R -->|greeting, thanks| S[Fixed friendly replies]
    R -->|schemes, eligibility, apply, facts| Q[Query rewrite and acronym expansion]
    Q --> E["Embed the question<br/>bge-m3 (local) or Gemini embeddings"]
    E --> V["Vector search<br/>FAISS or numpy"]
    V --> C["Scheme sections +<br/>Author / Update notes"]
    C --> L["AI answer from that text only<br/>Gemini, backup model, Groq"]
    L --> G["Guards: language, links,<br/>refusals"]
    G --> A[Answer + source links]
```

1. **Data.** Scheme pages from [myScheme](https://www.myscheme.gov.in) are stored in the
   [`Hitesh-Ka4/govschemes`](https://huggingface.co/datasets/Hitesh-Ka4/govschemes) dataset (37 schemes in the
   current index), with short plain-language notes added for tricky rules.
2. **Chunking.** Each scheme file is cut by section (Benefits, Eligibility, Exclusions, FAQs, notes), so an answer is
   never split from its heading.
3. **Search.** The question is turned into a vector and compared with all 916 chunks. Hindi and Hinglish questions
   are rewritten into English first. Acronyms such as PMSBY, KCC or AAN add the full scheme name. Questions about
   amounts also pull in the scheme's *Benefits* section.
4. **Answer.** The model is told to use only the retrieved text, to follow the notes, to keep exceptions, and to say
   "I do not have that information" otherwise. Links that are not in the text are removed.
5. **Conversation.** A small router decides whether the message is a discovery, details, recommendation, apply or
   fact question, and keeps your details for the session only.

## Quick start

Requires **Python 3.11**, a free [Gemini API key](https://aistudio.google.com/apikey), and about 3 GB of disk space if
you use the local embedding model.

```bash
# 1. Environment
conda create -n sarkari python=3.11 -y
conda activate sarkari
pip install -r requirements-app.txt

# 2. Settings: copy the template and add your key
copy .env.example .env          # on Linux or macOS: cp .env.example .env

# 3. Check everything
python app/main.py status

# 4. Run
python app/main.py ui
```

Then open <http://localhost:8501>.

**Building the search index** (only needed if `index/` is not already in the repository):

```bash
python app/main.py ingest        # downloads the dataset, chunks it, embeds it with bge-m3 (about 20 minutes on a CPU)
python embed_index.py            # optional: also build the Gemini-embeddings vectors (a few minutes, needs no torch)
```

## Configuration

Settings live in `.env` (never commit it; `.env.example` is the template).

| Setting | Meaning |
|---|---|
| `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_API_MODEL` | Main AI model through any OpenAI-compatible API (Gemini by default) |
| `LLM_API_MODEL_FALLBACK` | One or more backup models of the same provider, separated by commas |
| `LLM_FALLBACK_API_KEY`, `LLM_FALLBACK_BASE_URL`, `LLM_FALLBACK_MODEL` | Optional second provider (for example Groq), used only when the first is busy |
| `LLM_REASONING` | Thinking level sent to the model (`minimal`, `low`, `off` ...); adjusted automatically if a model rejects it |
| `LLM_TIMEOUT` | Seconds to wait for one answer before trying the next backup |
| `EMBED_BACKEND` | `local` (bge-m3 on this PC, default) or `api` (Gemini embeddings, no torch) |
| `RERANK` | `off` (default) skips the slow reranker; `on` uses it for slightly better ordering |
| `TOP_N` | How many chunks are sent to the model (8 works well) |

Model names change often. Check the current IDs in your provider's console (`python app/main.py models` lists them).

## Commands

| Command | What it does |
|---|---|
| `python app/main.py ui` | Start the web app |
| `python app/main.py chat` | Chat in the terminal |
| `python app/main.py ask "question"` | One question, one answer |
| `python app/main.py status` | Check files, settings, models and the search engine |
| `python app/main.py llmtest` | Test the AI key, main, backup and second-provider models |
| `python app/main.py doctor` | Test each library separately (finds what Windows blocks) |
| `python app/main.py embedcheck` | Check the embedder reproduces the stored index vectors |
| `python app/main.py ingest` | Rebuild the search index |
| `python embed_index.py` | Build `index/vectors_api.npy` with the Gemini embeddings API |
| `python app/evaluate.py` | Run the test questions (`EVAL_MODE=retrieval`, `full` or `app`) |

## Evaluation

A test set of **62 questions** (`tests/questions.csv`) covers numbers and limits, eligibility and exceptions, Hindi and
Hinglish questions, acronyms, wrong-premise questions, and questions the data cannot answer.

**Method.** Each question runs through the full chat pipeline. The retrieved schemes are checked automatically, and
**every answer was read by hand against the source scheme file** (`tests/results_manual.csv`). The automatic keyword
check is only a first filter.

| Check | Result |
|---|---|
| Right scheme found (questions that name a scheme) | **55 / 55** |
| Hand-graded answers, main set (42 questions) | **42 / 42** |
| Hand-graded answers, held-out set (20 questions never used for tuning) | **20 / 20** |
| Out-of-scope questions (space travel, the year 2035, a missing wage rate, free flights) | declined or answered "not in my data" |

Typical answer time is 3 to 5 seconds with the Gemini flash-lite model when the service is healthy.

**Read these numbers with care.**
- The sets are small and were written by the developer. The prompts were tuned on the first 42 questions, so only the
  held-out 20 are an unbiased check, and 20 perfect answers only supports "probably above about 85%", not "100%".
- Measured with the local bge-m3 embeddings, reranker off, Gemini `gemini-3.1-flash-lite`. The Gemini-embeddings
  option has not been scored yet.
- A few answers are stronger than the source, for example "eligible" where the source says only "not excluded by
  this rule", and the data itself is a snapshot.

## Project structure

```text
sarkari-saathi/
├── ui.py                  Streamlit app: home, categories, saved schemes, help, light and dark themes
├── app/
│   ├── chat.py            Router, conversation memory, small talk, language switching
│   ├── rag.py             Search, query rewrite, answer generation, AI-provider fallbacks
│   ├── ingest.py          Downloads the dataset, chunks it, builds the index
│   ├── data_source.py     Dataset download
│   ├── evaluate.py        Runs the test questions
│   └── main.py            Command-line entry point (ui, chat, ask, status, doctor ...)
├── index/                 chunks.json, notes.json, manifest.json, schemes.faiss, vectors.npy, vectors_api.npy
├── tests/                 questions.csv, results_manual.csv, results.csv
├── embed_index.py         Builds the Gemini-embeddings vectors
├── convert_index.py       Converts the FAISS index to plain vectors (works without faiss)
├── .streamlit/config.toml Theme settings
├── .env.example           Settings template
├── requirements-app.txt
└── Dockerfile
```

## Troubleshooting

**"An Application Control policy has blocked this file" (Windows).** Smart App Control blocks compiled files it does
not trust, and it may pick `torch`, `faiss`, `scikit-learn` or other Python libraries. Check with
`reg query HKLM\SYSTEM\CurrentControlSet\Control\CI\Policy /v VerifiedAndReputablePolicyState`
(`0x1` means it is on). Fixes, from least to most drastic:

1. Search without torch: `python embed_index.py`, then add `EMBED_BACKEND=api` to `.env`. The app also switches to
   this by itself when the local model cannot load.
2. `python convert_index.py` lets the app search without faiss.
3. Run the project in Docker or WSL.
4. Turn Smart App Control off (Windows Security, App and browser control). This lowers protection on the PC.

**"The AI service is busy."** Google returned 503 or 429. Add a backup model (`LLM_API_MODEL_FALLBACK`) and optionally
a second provider; run `python app/main.py llmtest`.

**Wrong or stale answers after changing the data.** Rebuild with `ingest`, then run `embed_index.py` again.

## Limitations

- The data is a snapshot of 37 schemes (central schemes plus a few state schemes). It is not a complete list of
  government schemes, and rules and amounts change.
- Answers depend on third-party AI services, so quality and speed vary with their load.
- Hindi and Hinglish work well on the tested questions, but the Hindi test set is small.
- It does not check your documents or apply for you; it only explains and links to the official process.

## Privacy

Messages are kept in the browser session only and are cleared with **Clear chat and details**. To write answers, what
you type is sent to the AI services configured in `.env` (Google Gemini; optionally Groq), and to the Gemini
embeddings API if you use it. Do not type passwords, PINs or Aadhaar numbers.

## Acknowledgements

Scheme text comes from the Government of India's [myScheme](https://www.myscheme.gov.in) portal. The plain-language
"Author Notes" in the dataset are interpretations added for this project and are marked as such.