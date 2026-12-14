"""SAMVAAD online server.

    python server.py            ->  http://localhost:8000   (the mic needs localhost or HTTPS)

WS  /ws                  client -> binary 16 kHz mono int16 PCM frames, JSON {"cmd":"config", ...}
                         server -> JSON {"type":"result", ...} (transcript, translation, audio_b64, timings)
POST /api/translate_text {text, src, tgt, mt, tts, speak}   (typed text; also the hook for sign -> speech)
GET  /api/languages      language list + provider choices
"""
import argparse
import asyncio
import json
import time
import uuid
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

import config
from config import LANGS
from metrics import log_jsonl
from pipeline import run_text, run_utterance
from providers import CHOICES
from vad import Segmenter

WEB = Path(__file__).resolve().parent / "web"
app = FastAPI(title="SAMVAAD")
# the sign-language dashboard (another origin/port) calls /api/translate_text
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def _log(row: dict, source: str):
    slim = {k: v for k, v in row.items() if k not in ("audio_b64", "outputs")}
    log_jsonl({"ts": time.time(), "source": source, **slim})


@app.get("/")
async def index():
    return FileResponse(WEB / "index.html")


@app.get("/api/languages")
async def languages():
    return {"languages": {k: {"name": v["name"], "tts": "edge" if v["edge"] else "sarvam"} for k, v in LANGS.items()},
            "providers": CHOICES,
            "defaults": {"asr": config.DEFAULT_ASR, "mt": config.DEFAULT_MT, "tts": config.DEFAULT_TTS}}


class TextReq(BaseModel):
    text: str
    src: str = "en"
    tgt: str = "hi"
    mt: str | None = None
    tts: str | None = None
    speak: bool = True


@app.post("/api/translate_text")
async def translate_text(req: TextReq):
    if req.src not in LANGS or req.tgt not in LANGS:
        return {"error": f"language must be one of {list(LANGS)}"}
    r = await run_text(req.text, req.src, req.tgt, req.mt, req.tts, req.speak)
    _log(r, "text")
    return r


@app.websocket("/ws")
async def ws(sock: WebSocket):
    await sock.accept()
    cfg = {"src": "auto", "tgt": "hi", "asr": config.DEFAULT_ASR, "mt": config.DEFAULT_MT,
           "tts": config.DEFAULT_TTS, "speak": True, "min_silence_ms": 600}
    seg = Segmenter(min_silence_ms=cfg["min_silence_ms"])
    queue: asyncio.Queue = asyncio.Queue()

    async def worker():
        """Utterances are processed strictly in order so translated speech never overlaps."""
        while True:
            pcm, t_end, snap = await queue.get()
            queued_ms = (time.perf_counter() - t_end) * 1000
            res = await run_utterance(pcm, None if snap["src"] == "auto" else snap["src"],
                                      snap["tgt"], snap["asr"], snap["mt"], snap["tts"], snap["speak"])
            tm = res["timings"]
            tm["endpoint_ms"] = snap["min_silence_ms"]        # silence the VAD waits for before it may cut
            tm["queue_ms"] = round(queued_ms, 1)               # waiting behind earlier utterances
            tm["e2e_ms"] = round(tm["endpoint_ms"] + tm["queue_ms"] + tm["total_ms"], 1)
            res.update(type="result", id=uuid.uuid4().hex[:8])
            _log(res, "voice")
            try:
                await sock.send_text(json.dumps(res, ensure_ascii=False))
            except Exception:
                return

    task = asyncio.create_task(worker())
    try:
        while True:
            m = await sock.receive()
            if m["type"] == "websocket.disconnect":
                break
            if m.get("bytes") is not None:
                pcm = np.frombuffer(m["bytes"], dtype=np.int16)
                for utt, t_end in seg.feed(pcm):
                    await sock.send_text(json.dumps({"type": "vad", "state": "utterance", "s": round(len(utt) / 16000, 2)}))
                    queue.put_nowait((utt, t_end, dict(cfg)))
            elif m.get("text"):
                msg = json.loads(m["text"])
                if msg.get("cmd") == "config":
                    cfg.update({k: v for k, v in msg.items() if k in cfg})
                    seg.sil_chunks = max(1, int(cfg["min_silence_ms"] / 32))
                elif msg.get("cmd") == "reset":       # client calls this when it resumes the mic after playback
                    seg.reset()
    except WebSocketDisconnect:
        pass
    finally:
        task.cancel()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")
