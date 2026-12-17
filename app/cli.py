"""Chat with Pomfret Assist in the terminal.

    python -m app.cli                 # RAG mode
    python -m app.cli --mode full     # whole knowledge base in context
    python -m app.cli --offline       # no API key: show matching articles
    python -m app.cli --debug         # also print the retrieved articles

Commands inside the chat:  /reset  (new conversation)   /quit
"""

from __future__ import annotations

import argparse
import asyncio
import sys

from .bot import MODEL, Conversation, SupportBot
from .knowledge_base import KnowledgeBase


async def main() -> None:
    ap = argparse.ArgumentParser(description="Pomfret Assist - terminal chat")
    ap.add_argument("--mode", choices=["rag", "full"], default="rag")
    ap.add_argument("--offline", action="store_true", help="never call the Claude API")
    ap.add_argument("--debug", action="store_true", help="show retrieved articles")
    args = ap.parse_args()

    kb = KnowledgeBase.load()
    bot = SupportBot(kb, mode=args.mode, offline=True if args.offline else None)
    conv = Conversation()
    s = kb.stats()
    print(f"Pomfret Assist  |  {s['pages']} help articles, {s['chunks']} chunks  |  "
          f"{'offline' if bot.offline else MODEL}, {args.mode} mode")
    if bot.offline and not args.offline:
        print("No Anthropic credentials found (ANTHROPIC_API_KEY): running in offline mode.")
    print("Ask me anything about Pomfret Cloud.  /reset = new chat, /quit = exit\n")

    while True:
        try:
            q = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not q:
            continue
        if q in ("/quit", "/exit"):
            return
        if q == "/reset":
            conv = Conversation()
            print("(new conversation)\n")
            continue

        print("\nAssist: ", end="", flush=True)
        async for ev in bot.answer(conv, q):
            if ev.type == "sources" and args.debug:
                for src in ev.sources:
                    print(f"\n  [debug] [{src.n}] {src.title} > {src.heading}", end="")
                print("\n\nAssist: ", end="", flush=True)
            elif ev.type == "text":
                print(ev.text, end="", flush=True)
            elif ev.type == "error":
                print(f"[error] {ev.text}", end="")
            elif ev.type == "done":
                if ev.sources:
                    print("\n\nSources:")
                    for src in ev.sources:
                        sec = f" - {src.heading}" if src.heading else ""
                        print(f"  [{src.n}] {src.title}{sec}\n      {src.url}")
                if ev.escalate:
                    print("\n>> Handing over to a human: raise a ticket in the Pomfret Support "
                          "Portal (see https://help.pomfret.cloud/en/pomfret/support-plans)")
        print("\n")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        sys.exit(0)
