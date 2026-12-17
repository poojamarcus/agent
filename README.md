# Pomfret Assist: an AI support agent for help.pomfret.cloud

A chat application that answers customer questions about **Pomfret Cloud** the way
a support agent would. It uses only the knowledge in the official help centre at
<https://help.pomfret.cloud>, cites the articles each answer came from, and hands
the customer over to human support when the help centre has no answer.

It has a **web chat** (FastAPI + a streaming chat page) and a **terminal chat**.
The answers are written by **Claude** (Anthropic's model `claude-opus-5-5`)
using the *Retrieval-Augmented Generation* (RAG) technique.

---

## 1. What is happening (the idea)

A language model on its own knows nothing about Pomfret's products, prices or
support rules, and if asked it might invent them. RAG fixes that:

```
            ┌──────────────── offline, once ─────────────────┐
help.pomfret.cloud ──crawl──► 37 articles ──chunk──► 513 chunks ──► BM25 search index
            └────────────────────────────────────────────────┘

            ┌──────────────── for every customer message ────┐
 customer question ──search──► top 8 chunks ─┐
                                              ├─► Claude ──stream──► answer with [1][2] citations
 conversation history + support-agent rules ─┘                     + "talk to a human" handoff
            └────────────────────────────────────────────────┘
```

1. **Crawl** (`app/crawler.py`): the help site runs on *Wiki.js*. Its public
   GraphQL API lists every page; the crawler downloads each published page,
   extracts the article from the HTML and converts it to clean Markdown text,
   keeping headings, lists and pricing tables. Empty placeholder pages are skipped.
   Output: `data/pages.json`.
2. **Chunk and index** (`app/knowledge_base.py`): each page is split at its
   headings, so a chunk is one topic, for example a single FAQ question with its
   answer. Long sections are split further. Every chunk keeps its page title, URL
   and heading path. A BM25 keyword index (the ranking used by classic search
   engines) is built in memory at startup, which takes a fraction of a second.
3. **Retrieve**: for each question the 8 best-matching chunks are found.
   Follow-up questions ("and for Premium?") are also searched together with the
   previous question so context carries over.
4. **Generate** (`app/bot.py`): Claude receives
   * a fixed *system prompt* that defines Pomfret Assist: the product list, the
     rules "answer only from the articles, cite them, don't guess, ask when
     unclear", and when to escalate to a human;
   * the conversation so far;
   * the new question with the retrieved articles, numbered `[1]…[8]`.

   The answer is **streamed** word by word to the user. Afterwards the app lists
   only the articles the answer actually cited, and shows a *handoff banner* if
   Claude decided a human is needed.
5. **Serve** (`app/server.py`, `static/`): a FastAPI web server with a chat
   page, plus a terminal client (`app/cli.py`).

## 2. What it uses (and why)

| Part | Technology | Why |
| --- | --- | --- |
| Language model | **Claude Opus 5.5** via the official `anthropic` Python SDK | Strong at grounded, well-cited answers and at following support rules; streaming for fast first words |
| Crawling | `httpx2` + Wiki.js GraphQL + `BeautifulSoup` | GraphQL gives the full page list without guessing links; HTML gives the content |
| Retrieval | **BM25** (pure Python, in `knowledge_base.py`) + synonym expansion + product-name boost | No vector DB, no embedding API, instant startup. Product names (CFleet, eFBL, NVOCC) are exact keywords, which BM25 handles very well |
| Web server | **FastAPI** + Server-Sent Events | Small, async, streams tokens to the browser |
| Front end | Plain HTML/CSS/JS (no build step) | Safe Markdown rendering, citations as links, sources list, dark mode, mobile friendly |
| Tests | `pytest` with a fake Claude client | Runs offline; checks the exact request sent to Claude and how replies are handled |

Claude API features used:

* **Prompt caching**: the system prompt (and in `full` mode the whole knowledge
  base) is marked `cache_control`, so repeated questions reuse it at a fraction
  of the price and with lower latency.
* **Effort control**: `output_config.effort = "medium"`, a good balance of answer
  quality, speed and cost for support chat. Configurable.
* **Server-side refusal fallback** (`fallbacks: "default"`): if a safety
  classifier declines a request, the API retries on a suitable model inside the
  same call. If it is still refused, the user gets a polite message.
* **Append-only history**: Claude's full reply (including its thinking blocks)
  is sent back unchanged on the next turn, as the API expects.

### Two knowledge modes

* `rag` (default): send only the 8 most relevant chunks (~1.5K tokens) with each
  question. Cheapest per question, and it scales to help centres of any size.
* `full`: the help centre is small (~263K characters, about 65K tokens), so it
  can fit entirely in Claude's context. The whole knowledge base goes into the
  cached system prompt, and Claude can connect information across all articles.
  Best quality. The first request writes the cache; later requests within a few
  minutes read it cheaply.

## 3. Setup and run

Requires Python 3.10+.

```bash
cd pomfret-support-bot
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Credentials for Claude.** Either sign in with the Anthropic CLI
(`ant auth login`, which opens a browser and needs no key to copy), or create an
API key at <https://platform.claude.com> and set it:

```bash
export ANTHROPIC_API_KEY=sk-ant-...        # Windows PowerShell: $env:ANTHROPIC_API_KEY="sk-ant-..."
```

Without credentials the app still runs in **offline mode** and shows the matching
help-centre passages instead of a written answer.

**Refresh the knowledge base** (a copy crawled on 2026-12-17 is already in `data/`):

```bash
python -m app.crawler
```

**Web chat:**

```bash
uvicorn app.server:app --port 8000
# open http://localhost:8000
```

**Terminal chat:**

```bash
python -m app.cli                 # add --mode full, --debug (show retrieved chunks), --offline
```

**Tests:**

```bash
python -m pytest -q
```

### Settings (environment variables)

| Variable | Default | Meaning |
| --- | --- | --- |
| `ANTHROPIC_API_KEY` | – | Claude API key (or use `ant auth login`) |
| `POMFRET_BOT_MODE` | `rag` | `rag` or `full` (web server) |
| `POMFRET_BOT_MODEL` | `claude-opus-5-5` | Claude model id |
| `POMFRET_BOT_EFFORT` | `medium` | `low` (faster, cheaper) … `max` |
| `POMFRET_BOT_TOP_K` | `8` | chunks retrieved per question (rag mode) |
| `POMFRET_BOT_MAX_TURNS` | `12` | conversation turns kept per chat |
| `POMFRET_BOT_OFFLINE` | – | `1` forces offline mode |

## 4. API

`POST /api/chat` with `{"session_id": "abc", "message": "How much does CFleet cost?"}`
returns a `text/event-stream` of JSON events:

```
data: {"type":"sources","sources":[{"n":1,"title":"Pomfret CFleet FAQ","url":"…","heading":"…"}, …]}
data: {"type":"text","text":"CFleet has three plans: "}
data: {"type":"text","text":"Standard at $99/month [1] …"}
data: {"type":"done","sources":[…cited only…],"escalate":false}
```

`POST /api/reset` `{"session_id": "abc"}` forgets a conversation, and
`GET /api/health` reports the knowledge-base size, mode, model and online/offline status.

## 5. Project layout

```
app/crawler.py         download + clean the help centre  -> data/pages.json
app/knowledge_base.py  chunking + BM25 search
app/bot.py             support agent: prompt, retrieval, Claude streaming, citations, handoff
app/server.py          FastAPI web server (chat API + page)
app/cli.py             terminal chat
static/                chat page (HTML, CSS, JS)
tests/test_bot.py      18 offline tests
data/pages.json        crawled knowledge base
```

## 6. Limitations and next steps

* Conversations are kept in server memory (lost on restart, single process).
  Use Redis or a database for production and multiple workers.
* Re-run the crawler (for example from a daily scheduled job) to keep answers current.
* "Handoff" points customers to the Support Ticket Portal. Pomfret's portal has no
  public API, so tickets are not created automatically.
* Add authentication and rate limiting before exposing the server publicly,
  because every question costs API tokens.
* For much larger knowledge bases, swap BM25 for hybrid BM25 + embedding search.
