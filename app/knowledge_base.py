"""Step 2 of the pipeline: chunk the crawled pages and search them.

Chunking
    Pages are split on their Markdown headings so that every chunk is one
    topic (an FAQ question with its answer, one section of a user guide).
    Long sections are split again on paragraph boundaries into ~1,200-char
    pieces with a small overlap. Every chunk remembers its page title, URL and
    heading path ("Pomfret CFleet FAQ > How can I install Pomfret CFleet?"),
    which is both shown to the model and indexed for search.

Retrieval
    Okapi BM25, the ranking function behind classic search engines, written
    out in ~40 lines. It needs no API key, no vector database and no GPU,
    starts instantly, and works well on a small, keyword-rich product help
    site (product names like "CFleet", "eFBL", "NVOCC" are exact-match terms
    that keyword search handles better than embeddings do). Title and heading
    words are counted twice so that "CFleet pricing" prefers the CFleet FAQ.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_PAGES = Path(__file__).resolve().parent.parent / "data" / "pages.json"

MAX_CHARS = 1200
OVERLAP_CHARS = 150

STOPWORDS = set("""
a an the and or but if then else of to in on for from by with as at is are was
were be been being it its this that these those i you he she we they me my your
our their them do does did can could should would will shall may might must have
has had not no yes so than too very just also into about over under what which
who whom how when where why there here all any each some such only own same
please pomfret
""".split())
# "pomfret" appears on every page, so it carries no signal.

# Customers and the help pages use different words for the same thing
# ("cost" vs "price"). Query words are expanded with their group's members.
SYNONYM_GROUPS = [
    {"cost", "price", "pricing", "fee", "charge", "plan", "subscription", "month"},
    {"install", "setup", "subscribe", "onboard"},
    {"cancel", "unsubscribe", "terminate"},
    {"refund", "payment", "billing", "invoice"},
    {"login", "signin", "password", "account", "register", "signup"},
    {"ticket", "support", "helpdesk", "issue"},
    {"track", "tracking", "status"},
    {"bl", "bol", "efbl", "lading"},
    {"delete", "remove", "unlist"},
    {"expire", "expiry", "expired", "renew", "renewal"},
]


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    out = []
    for w in words:
        if w in STOPWORDS or len(w) < 2:
            continue
        # very light stemming: plurals / -ing / -ed
        for suf in ("ings", "ing", "ies", "ed", "es", "s"):
            if len(w) > len(suf) + 3 and w.endswith(suf):
                w = w[: -len(suf)] + ("y" if suf == "ies" else "")
                break
        out.append(w)
    return out


@dataclass
class Chunk:
    id: int
    title: str
    url: str
    heading: str  # "Section > Subsection", may be ""
    text: str
    tokens: list[str] = field(default_factory=list, repr=False)

    @property
    def label(self) -> str:
        return f"{self.title} > {self.heading}" if self.heading else self.title


# ------------------------------------------------------------------ chunking

def _split_long(text: str, max_chars: int = MAX_CHARS, overlap: int = OVERLAP_CHARS) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    paras = text.split("\n\n")
    pieces, cur = [], ""
    for p in paras:
        while len(p) > max_chars:  # a single giant paragraph / table
            cut = p.rfind("\n", 0, max_chars)
            cut = cut if cut > max_chars // 2 else max_chars
            if cur:
                pieces.append(cur)
                cur = ""
            pieces.append(p[:cut])
            p = p[cut:].lstrip()
        if cur and len(cur) + len(p) + 2 > max_chars:
            pieces.append(cur)
            tail = cur[-overlap:]
            tail = tail[tail.find(" ") + 1:] if " " in tail else tail
            cur = tail + "\n\n" + p
        else:
            cur = f"{cur}\n\n{p}" if cur else p
    if cur:
        pieces.append(cur)
    return pieces


def chunk_page(page: dict, start_id: int) -> list[Chunk]:
    lines = page["text"].split("\n")
    sections: list[tuple[list[str], list[str]]] = []  # (heading_path, body_lines)
    path: list[tuple[int, str]] = []
    body: list[str] = []

    def flush():
        if any(l.strip() for l in body):
            sections.append(([h for _, h in path], body.copy()))
        body.clear()

    for line in lines:
        m = re.match(r"^(#{1,6})\s+(.*)", line)
        if m:
            flush()
            level, heading = len(m.group(1)), m.group(2).strip()
            path[:] = [(l, h) for l, h in path if l < level] + [(level, heading)]
        else:
            body.append(line)
    flush()

    chunks, cid = [], start_id
    for heads, blines in sections:
        text = "\n".join(blines).strip()
        heading = " > ".join(heads)
        for piece in _split_long(text):
            chunks.append(Chunk(cid, page["title"], page["url"], heading, piece.strip()))
            cid += 1
    return chunks


# ----------------------------------------------------------------- the index

class KnowledgeBase:
    def __init__(self, pages: list[dict], k1: float = 1.5, b: float = 0.75):
        self.pages = pages
        self.chunks: list[Chunk] = []
        for page in pages:
            self.chunks.extend(chunk_page(page, len(self.chunks)))
        self.k1, self.b = k1, b
        # stem the synonym words the same way documents are stemmed
        self._groups = [set(tokenize(" ".join(g))) for g in SYNONYM_GROUPS]
        for c in self.chunks:
            # title + heading count twice: they say what the chunk is about
            c.tokens = tokenize(f"{c.title} {c.heading} " * 2 + c.text)
        # page title + URL path words ("pomfret/lspworld/overview" -> lspworld)
        self.title_tokens = [
            set(tokenize(c.title + " " + re.sub(r"[/_-]", " ", c.url.split("/en/", 1)[-1])))
            - {"faq", "guide", "user", "overview", "product"}
            for c in self.chunks
        ]
        self.tf = [Counter(c.tokens) for c in self.chunks]
        self.avgdl = sum(len(c.tokens) for c in self.chunks) / max(len(self.chunks), 1)
        df = Counter(t for c in self.chunks for t in set(c.tokens))
        n = len(self.chunks)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    @classmethod
    def load(cls, path: Path = DEFAULT_PAGES) -> "KnowledgeBase":
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Build the knowledge base first:  python -m app.crawler"
            )
        return cls(json.loads(path.read_text(encoding="utf-8")))

    def _expand(self, terms: list[str]) -> dict[str, float]:
        """Query term -> weight. Original words weigh 1.0, synonyms 0.5."""
        weights = {t: 1.0 for t in terms}
        for t in terms:
            for group in self._groups:
                if t in group:
                    for syn in group:
                        weights.setdefault(syn, 0.5)
        return weights

    def search(self, query: str, k: int = 6, min_score: float = 0.5) -> list[tuple[Chunk, float]]:
        q = self._expand(tokenize(query))
        if not q:
            return []
        scores = []
        for i, c in enumerate(self.chunks):
            tf, dl, s = self.tf[i], len(c.tokens), 0.0
            for t, w in q.items():
                f = tf.get(t)
                if f:
                    s += w * self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            # a question naming a product ("CFleet", "MyCargo") should prefer
            # that product's own articles over similar text in other products
            s += 2 * sum(self.idf.get(t, 0.0) for t, w in q.items() if w == 1.0 and t in self.title_tokens[i])
            if s >= min_score:
                scores.append((s, i))
        scores.sort(reverse=True)
        return [(self.chunks[i], s) for s, i in scores[:k]]

    def full_text(self) -> str:
        """Every page, for 'full' mode (the whole KB in Claude's context)."""
        return "\n\n".join(
            f'<page title="{p["title"]}" url="{p["url"]}">\n{p["text"]}\n</page>' for p in self.pages
        )

    def stats(self) -> dict:
        return {
            "pages": len(self.pages),
            "chunks": len(self.chunks),
            "chars": sum(len(p["text"]) for p in self.pages),
        }
