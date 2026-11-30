"""FastAPI service. Run: uvicorn api:app --reload

Endpoints: POST /chat, POST /feedback, GET /metrics, GET /health
"""
import hmac
import json
import logging
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import config
import pipeline
from retriever import Retriever

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

CHAT_LOG = config.LOG_DIR / "chats.jsonl"
FEEDBACK_LOG = config.LOG_DIR / "feedback.jsonl"

_write_lock = threading.Lock()
state: dict = {}


# ---------------------------------------------------------------- storage helpers
def _read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _append(path: Path, record: dict) -> None:
    with _write_lock, path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    return values[round(p * (len(values) - 1))]


# ---------------------------------------------------------------- app setup
@asynccontextmanager
async def lifespan(app: FastAPI):
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    state["retriever"] = Retriever()  # load models and index once, not per request
    state["chat_ids"] = {c["chat_id"] for c in _read(CHAT_LOG)}
    yield


app = FastAPI(title="Support bot", lifespan=lifespan)


def require_key(x_api_key: str | None = Header(default=None)) -> None:
    """No-op unless API_KEY is set, then requires a matching X-API-Key header."""
    if config.API_KEY and not hmac.compare_digest(x_api_key or "", config.API_KEY):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=2000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    history: list[Message] = Field(default_factory=list, max_length=20)


class FeedbackRequest(BaseModel):
    chat_id: str
    rating: Literal["up", "down"]
    comment: str = Field(default="", max_length=1000)


# ---------------------------------------------------------------- endpoints
@app.get("/", include_in_schema=False)
def chat_page():
    return FileResponse(Path(__file__).with_name("chat.html"), media_type="text/html")


@app.get("/health")
def health():
    return {"status": "ok", "chunks": len(state["retriever"].chunks)}


@app.post("/chat", dependencies=[Depends(require_key)])
def chat(req: ChatRequest):
    history = [m.model_dump() for m in req.history]
    result = pipeline.answer(state["retriever"], req.question, history)
    chat_id = uuid.uuid4().hex
    # Note: logs contain user text. Add redaction and a retention policy before real traffic.
    _append(CHAT_LOG, {"chat_id": chat_id, "ts": time.time(), "question": req.question, **result})
    state["chat_ids"].add(chat_id)
    return {"chat_id": chat_id, **result}


@app.post("/feedback", dependencies=[Depends(require_key)])
def feedback(req: FeedbackRequest):
    if req.chat_id not in state["chat_ids"]:
        raise HTTPException(status_code=404, detail="Unknown chat_id")
    _append(FEEDBACK_LOG, {"ts": time.time(), **req.model_dump()})
    return {"ok": True}


@app.get("/metrics", dependencies=[Depends(require_key)])
def metrics():
    """Numbers you can quote: auto-resolve rate, escalation reasons, satisfaction, latency."""
    chats, fb = _read(CHAT_LOG), _read(FEEDBACK_LOG)
    total = len(chats) or 1

    by_action: dict[str, int] = {}
    escalation_reasons: dict[str, int] = {}
    for c in chats:
        by_action[c["action"]] = by_action.get(c["action"], 0) + 1
        if c["action"] == "escalate":
            reason = c.get("reason", "unknown")
            escalation_reasons[reason] = escalation_reasons.get(reason, 0) + 1

    latencies = [c["latency_s"] for c in chats]
    ups = sum(1 for f in fb if f["rating"] == "up")
    downs = [f for f in fb if f["rating"] == "down"]
    question_by_chat = {c["chat_id"]: c["question"] for c in chats}

    return {
        "total_chats": len(chats),
        "auto_resolved_rate": round(by_action.get("answered", 0) / total, 3),
        "escalation_rate": round(by_action.get("escalate", 0) / total, 3),
        "handoff_rate": round(by_action.get("handoff", 0) / total, 3),
        "escalation_reasons": escalation_reasons,
        "thumbs_up_rate": round(ups / len(fb), 3) if fb else None,
        "p50_latency_s": _percentile(latencies, 0.50),
        "p95_latency_s": _percentile(latencies, 0.95),
        # Content gaps: questions with no good match. Add these topics to your docs.
        "kb_gaps": [
            c["question"]
            for c in chats
            if c.get("reason") in {"low_retrieval", "no_answer"}
        ][-20:],
        # Answered but thumbs-down: usually bad chunking or an outdated article.
        "disliked_answers": [
            question_by_chat[f["chat_id"]] for f in downs if f["chat_id"] in question_by_chat
        ][-20:],
    }
