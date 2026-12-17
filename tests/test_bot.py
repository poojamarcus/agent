"""Tests that run without network access or an API key.

The Claude call is replaced by a fake client that records the request and
streams a canned reply, so we can check exactly what the bot sends and how it
handles what comes back.
"""

import asyncio
from types import SimpleNamespace

import pytest

from app import bot as botmod
from app.bot import ESCALATE, Conversation, SupportBot, _MarkerFilter
from app.crawler import extract_page, html_to_text
from app.knowledge_base import KnowledgeBase, chunk_page, tokenize

PAGES = [
    {
        "id": 1, "title": "Pomfret CFleet FAQ", "url": "https://help.pomfret.cloud/en/pomfret/cfleet/faq",
        "path": "pomfret/cfleet/faq",
        "text": "## How can I install Pomfret CFleet?\n\nSubscribe on Pomfret cloud.\n\n"
                "| | Standard | Premium |\n| --- | --- | --- |\n| Price | $99/month | $499/month |\n\n"
                "## Can I install CFleet on my system?\n\nNo. CFleet can only be subscribed on Pomfret cloud.",
    },
    {
        "id": 2, "title": "Pomfret Support Plans", "url": "https://help.pomfret.cloud/en/pomfret/support-plans",
        "path": "pomfret/support-plans",
        "text": "# Support plans\n\n## Support Ticket Portal\n\nPriority 1 business critical issue: "
                "Standard 12 hrs, Premium 8 hrs, Exclusive 4 hrs.",
    },
    {
        "id": 3, "title": "Console FAQ", "url": "https://help.pomfret.cloud/en/pomfret/console/faq",
        "path": "pomfret/console/faq",
        "text": "## What to do if I forgot my password?\n\nClick Forgot password on the login page.",
    },
]


@pytest.fixture
def kb():
    return KnowledgeBase(PAGES)


# ------------------------------------------------------------------ crawler

def test_extract_page_reads_wikijs_template():
    html = ('<page title="T" description="Desc &amp; more"></page>'
            '<template slot="contents"><div><h2 class="toc-header"><a class="toc-anchor">¶</a> Title</h2>'
            "<p>Hello&nbsp;world</p><ul><li>one</li><li>two</li></ul></div></template>")
    desc, text = extract_page(html)
    assert desc == "Desc & more"
    assert text == "## Title\n\nHello world\n\n- one\n\n- two"


def test_table_cells_keep_list_items_apart():
    text = html_to_text("<table><tr><td>Features</td><td><ul><li>a</li><li>b</li></ul></td></tr></table>")
    assert "a; b" in text


# ----------------------------------------------------------- knowledge base

def test_chunks_follow_headings(kb):
    labels = [c.label for c in kb.chunks]
    assert "Pomfret CFleet FAQ > Can I install CFleet on my system?" in labels
    assert "Pomfret Support Plans > Support plans > Support Ticket Portal" in labels


def test_long_sections_are_split():
    page = {"title": "T", "url": "u", "text": "## H\n\n" + "\n\n".join(["word " * 100] * 10)}
    chunks = chunk_page(page, 0)
    assert len(chunks) > 1 and all(len(c.text) <= 1400 for c in chunks)


def test_tokenize_drops_stopwords_and_stems():
    assert tokenize("How do I install the plans?") == ["install", "plan"]


@pytest.mark.parametrize("q,expected", [
    ("How much does CFleet cost?", "How can I install Pomfret CFleet?"),
    ("response time for a critical support ticket", "Support Ticket Portal"),
    ("I forgot my password", "What to do if I forgot my password?"),
])
def test_search_finds_the_right_article(kb, q, expected):
    top = kb.search(q, 1)[0][0]
    assert expected in top.heading


def test_search_with_no_match_returns_nothing(kb):
    assert kb.search("zzzz qqqq") == []


# ------------------------------------------------------------ marker filter

def test_marker_filter_hides_token_split_across_chunks():
    f = _MarkerFilter()
    out = "".join(f.feed(p) for p in ["Please contact support.\n<<ESC", "ALA", "TE>>"]) + f.flush()
    assert out == "Please contact support.\n" and f.found


def test_marker_filter_passes_normal_text():
    f = _MarkerFilter()
    out = f.feed("a << b") + f.feed(" c") + f.flush()
    assert out == "a << b c" and not f.found


# -------------------------------------------------------------- fake Claude

class FakeStream:
    def __init__(self, chunks, stop_reason="end_turn"):
        self.chunks, self.stop_reason = chunks, stop_reason

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    @property
    def text_stream(self):
        async def gen():
            for c in self.chunks:
                yield c
        return gen()

    async def get_final_message(self):
        content = [SimpleNamespace(type="text", text="".join(self.chunks))]
        return SimpleNamespace(stop_reason=self.stop_reason, content=content)


class FakeClient:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._stream))

    def _stream(self, **kwargs):
        self.calls.append(kwargs)
        return FakeStream(*self.replies.pop(0))


def run(bot, conv, q):
    async def go():
        return [ev async for ev in bot.answer(conv, q)]
    return asyncio.run(go())


def online_bot(kb, replies, mode="rag"):
    b = SupportBot(kb, mode=mode, offline=True)  # build without a real client...
    b.offline, b.client = False, FakeClient(replies)  # ...then plug in the fake
    return b


def test_online_answer_request_and_stream(kb):
    b = online_bot(kb, [(["CFleet Standard costs ", "$99/month [1]."],)])
    conv = Conversation()
    events = run(b, conv, "How much does CFleet cost?")

    call = b.client.calls[0]
    assert call["model"] == botmod.MODEL == "claude-opus-5-5"
    assert call["output_config"] == {"effort": "medium"}
    assert call["fallbacks"] == "default" and call["betas"] == ["server-side-fallback-2026-07-01"]
    assert call["system"][-1]["cache_control"] == {"type": "ephemeral"}
    assert "Pomfret Assist" in call["system"][0]["text"]
    user = call["messages"][-1]["content"]
    assert "<help_centre_articles>" in user and "$99/month" in user and user.endswith("How much does CFleet cost?")

    types = [e.type for e in events]
    assert types[0] == "sources" and types[-1] == "done"
    assert "".join(e.text for e in events if e.type == "text") == "CFleet Standard costs $99/month [1]."
    done = events[-1]
    assert [s.n for s in done.sources] == [1] and "cfleet" in done.sources[0].url
    assert not done.escalate


def test_history_is_sent_back_and_followups_use_context(kb):
    b = online_bot(kb, [(["Standard is $99/month [1]."],), (["Premium is $499/month [1]."],)])
    conv = Conversation()
    run(b, conv, "How much does CFleet cost?")
    run(b, conv, "and premium?")
    msgs = b.client.calls[1]["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    assert msgs[0]["content"] == b.client.calls[0]["messages"][0]["content"]  # append-only
    assert "$499/month" in msgs[-1]["content"]  # follow-up still retrieved the CFleet table


def test_escalation_token_is_hidden_and_flagged(kb):
    b = online_bot(kb, [(["I can't find that. Please raise a ticket.\n", "<<ESCALATE>>"],)])
    events = run(b, Conversation(), "My invoice is wrong")
    text = "".join(e.text for e in events if e.type == "text")
    assert ESCALATE not in text and events[-1].escalate


def test_refusal_is_replaced_by_polite_message(kb):
    b = online_bot(kb, [([""], "refusal")])
    conv = Conversation()
    events = run(b, conv, "something disallowed")
    assert "can't help with that" in "".join(e.text for e in events if e.type == "text")
    assert isinstance(conv.turns[0]["assistant"], str)


def test_full_mode_puts_whole_kb_in_cached_system_prompt(kb):
    b = online_bot(kb, [(["Use Forgot password [3]."],)], mode="full")
    events = run(b, Conversation(), "I forgot my password")
    call = b.client.calls[0]
    assert "<knowledge_base>" in call["system"][1]["text"]
    assert call["system"][1]["cache_control"] == {"type": "ephemeral"}
    assert call["messages"][-1]["content"] == "I forgot my password"
    assert events[-1].sources[0].title == "Console FAQ"


def test_offline_mode_returns_articles(kb):
    b = SupportBot(kb, offline=True)
    events = run(b, Conversation(), "I forgot my password")
    text = "".join(e.text for e in events if e.type == "text")
    assert "Offline mode" in text and "Forgot password" in text


def test_offline_mode_no_match_escalates(kb):
    events = run(SupportBot(kb, offline=True), Conversation(), "zzzz qqqq")
    assert events[-1].escalate


def test_offline_full_mode_still_searches(kb):
    b = SupportBot(kb, mode="full", offline=True)
    events = run(b, Conversation(), "I forgot my password")
    text = "".join(e.text for e in events if e.type == "text")
    assert "Forgot password" in text
    assert events[-1].sources[0].title == "Console FAQ"
