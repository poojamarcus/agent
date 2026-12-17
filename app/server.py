"""Step 4: the web app. FastAPI serves the chat page and a streaming chat API.

    POST /api/chat     {"session_id": "...", "message": "..."}
                       -> text/event-stream of JSON events:
                          {"type":"sources","sources":[...]}   articles retrieved
                          {"type":"text","text":"..."}         answer, piece by piece
                          {"type":"done","sources":[...],"escalate":bool}
                          {"type":"error","text":"..."}
    POST /api/reset    {"session_id": "..."}  forget a conversation
    GET  /api/health   knowledge-base size, mode, model, online/offline

Run:  uvicorn app.server:app --port 8000      then open http://localhost:8000
"""

from __future__ import annotations

import json
import os
import time
import uuid
from collections import OrderedDict
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import bot as botmod
from .bot import Conversation, SupportBot
from .knowledge_base import KnowledgeBase

STATIC = Path(__file__).resolve().parent.parent / "static"
MAX_SESSIONS = 500
SESSION_TTL = 60 * 60 * 2  # forget idle conversations after 2 hours

kb = KnowledgeBase.load()
bot = SupportBot(kb, mode=os.getenv("POMFRET_BOT_MODE", "rag"),
                 offline=True if os.getenv("POMFRET_BOT_OFFLINE") == "1" else None)

app = FastAPI(title="Pomfret Assist")
app.mount("/static", StaticFiles(directory=STATIC), name="static")

_sessions: "OrderedDict[str, tuple[Conversation, float]]" = OrderedDict()


def _session(sid: str) -> Conversation:
    now = time.time()
    for k in [k for k, (_, t) in _sessions.items() if now - t > SESSION_TTL]:
        del _sessions[k]
    conv = _sessions.pop(sid, (Conversation(), now))[0]
    _sessions[sid] = (conv, now)
    while len(_sessions) > MAX_SESSIONS:
        _sessions.popitem(last=False)
    return conv


class ChatIn(BaseModel):
    session_id: str = Field(default_factory=lambda: uuid.uuid4().hex, max_length=64)
    message: str = Field(min_length=1, max_length=4000)


class ResetIn(BaseModel):
    session_id: str = Field(max_length=64)


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "knowledge_base": kb.stats(),
        "mode": bot.mode,
        "model": botmod.MODEL,
        "llm": "offline" if bot.offline else "online",
    }


@app.post("/api/chat")
async def chat(body: ChatIn):
    if not body.message.strip():
        raise HTTPException(400, "empty message")
    conv = _session(body.session_id)

    async def events():
        async for ev in bot.answer(conv, body.message):
            payload = {"type": ev.type}
            if ev.text:
                payload["text"] = ev.text
            if ev.type in ("sources", "done"):
                payload["sources"] = [s.as_dict() for s in ev.sources]
            if ev.type == "done":
                payload["escalate"] = ev.escalate
            yield f"data: {json.dumps(payload)}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/reset")
def reset(body: ResetIn):
    _sessions.pop(body.session_id, None)
    return {"ok": True}
