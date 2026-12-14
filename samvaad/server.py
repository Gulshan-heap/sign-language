"""SAMVAAD unified server: speech <-> speech translation + sign language -> speech, one process, one page.

    python server.py            ->  http://localhost:8000   (camera / mic need localhost or HTTPS)

Speech
  WS   /ws                   client -> binary 16 kHz mono int16 PCM, JSON {"cmd":"config"|"reset", ...}
                             server -> {"type":"vad"} | {"type":"result"} | {"type":"audio_chunk"} | {"type":"audio_end"}
  POST /api/translate_text   {text, src, tgt, mt, tts, speak}   typed text, and the sign -> speech bridge
  GET  /api/languages        languages + provider choices
  GET  /api/stats            live-usage statistics from results/live_log.jsonl
Sign language (the existing ISL/ASL recogniser, web/live.py, mounted unchanged)
  /sign/                     camera dashboard;  /sign/api/frame, /sign/api/video, /sign/api/info ...
Report
  /figures/*.png             benchmark figures produced by `python -m bench.make_report`
"""
import argparse
import asyncio
import base64
import importlib.util
import json
import os
import statistics
import time
import uuid
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import config
from config import LANGS, RESULTS
from metrics import log_jsonl
from pipeline import run_text, run_utterance
from providers import CHOICES, get_tts
from streaming import can_stream, stream_tts
from vad import Segmenter

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
WEB = HERE / "web"
app = FastAPI(title="SAMVAAD")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
SIGN = {"ok": False, "error": None}


def _log(row: dict, source: str):
    slim = {k: v for k, v in row.items() if k not in ("audio_b64", "outputs")}
    log_jsonl({"ts": time.time(), "source": source, **slim})


@app.get("/")
async def index():
    return FileResponse(WEB / "index.html")


@app.get("/api/languages")
async def languages():
    return {"languages": {k: {"name": v["name"], "tts": "edge" if v["edge"] else "sarvam", "rtl": k == "ur",
                              "core": k in config.CORE} for k, v in LANGS.items()},
            "providers": CHOICES, "sign": SIGN,
            "defaults": {"asr": config.DEFAULT_ASR, "mt": config.DEFAULT_MT, "tts": config.DEFAULT_TTS}}


@app.get("/api/stats")
async def stats():
    """Aggregate of every live request so far (the demo doubles as a measurement)."""
    p = RESULTS / "live_log.jsonl"
    rows = [json.loads(l) for l in open(p, encoding="utf-8")] if p.exists() else []
    ok = [r for r in rows if not r.get("error")]

    def med(key):
        v = [r["timings"][key] for r in ok if isinstance(r.get("timings", {}).get(key), (int, float))]
        return round(statistics.median(v)) if v else None
    by_pair = {}
    for r in ok:
        if isinstance(r.get("tgt"), str):
            by_pair.setdefault(f"{r['src']}→{r['tgt']}", []).append(r["timings"].get("e2e_ms") or r["timings"].get("total_ms"))
    figures = sorted(f.name for f in (RESULTS / "figures").glob("*.png")) if (RESULTS / "figures").exists() else []
    return {"requests": len(rows), "errors": len(rows) - len(ok),
            "fallbacks": sum(len(r.get("fallbacks") or []) for r in rows),
            "by_source": {s: sum(r.get("source") == s for r in rows) for s in ("voice", "text", "sign")},
            "median_ms": {k: med(k) for k in ("asr_ms", "mt_ms", "tts_ms", "tts_ttfb_ms", "first_audio_ms", "e2e_ms")},
            "pairs": {k: {"n": len(v), "median_ms": round(statistics.median([x for x in v if x] or [0]))}
                      for k, v in sorted(by_pair.items(), key=lambda kv: -len(kv[1]))[:12]},
            "figures": figures}


class TextReq(BaseModel):
    text: str
    src: str = "en"
    tgt: str = "hi"
    mt: str | None = None
    tts: str | None = None
    speak: bool = True
    source: str = "text"          # "text" (typed) or "sign" (from the sign-language recogniser)


@app.post("/api/translate_text")
async def translate_text(req: TextReq):
    if req.src not in LANGS or req.tgt not in LANGS:
        return {"error": f"language must be one of {list(LANGS)}"}
    r = await run_text(req.text, req.src, req.tgt, req.mt, req.tts, req.speak)
    _log(r, "sign" if req.source == "sign" else "text")
    return r


@app.websocket("/ws")
async def ws(sock: WebSocket):
    await sock.accept()
    cfg = {"src": "auto", "tgt": "hi", "asr": config.DEFAULT_ASR, "mt": config.DEFAULT_MT,
           "tts": config.DEFAULT_TTS, "speak": True, "min_silence_ms": 800, "stream": True}
    seg = Segmenter(min_silence_ms=cfg["min_silence_ms"])
    queue: asyncio.Queue = asyncio.Queue()

    async def send(obj):
        await sock.send_text(json.dumps(obj, ensure_ascii=False))

    async def worker():
        """Utterances are processed strictly in order so translated speech never overlaps."""
        while True:
            pcm, t_end, snap = await queue.get()
            queued_ms = (time.perf_counter() - t_end) * 1000
            tgt = snap["tgt"]
            streaming = (snap["stream"] and snap["speak"] and isinstance(tgt, str) and can_stream(tgt, snap["tts"]))
            res = await run_utterance(pcm, None if snap["src"] == "auto" else snap["src"], tgt, snap["asr"],
                                      snap["mt"], snap["tts"], snap["speak"] and not streaming)
            tm = res["timings"]
            tm["endpoint_ms"] = snap["min_silence_ms"]        # silence the VAD waits for before it may cut
            tm["queue_ms"] = round(queued_ms, 1)               # waiting behind earlier utterances
            pre = tm["endpoint_ms"] + tm["queue_ms"] + tm.get("asr_ms", 0) + tm.get("mt_ms", 0)
            rid = uuid.uuid4().hex[:8]
            res.update(type="result", id=rid, streaming=bool(streaming and not res.get("error") and res.get("tgt_text")))
            if not res["streaming"]:
                tm["first_audio_ms"] = round(pre + tm.get("tts_ms", 0), 1)    # whole clip must arrive first
                tm["e2e_ms"] = round(tm["endpoint_ms"] + tm["queue_ms"] + tm["total_ms"], 1)
                _log(res, "voice")
                try:
                    await send(res)
                except Exception:
                    return
                continue
            # streaming: show the text now, then forward speech chunk by chunk
            try:
                await send(res)
                s = await stream_tts(sock, rid, res["tgt_text"], tgt)
                if s.get("error") and not s.get("chunks"):         # Edge failed before any audio -> full-clip fallback
                    res.setdefault("fallbacks", []).append({"stage": "tts", "failed": "edge-stream", "error": s["error"]})
                    full = await get_tts("auto").synth(res["tgt_text"], tgt)
                    await send({"type": "audio_full", "id": rid, "audio_mime": full["mime"],
                                "audio_b64": base64.b64encode(full["audio"]).decode()})
                    s = {"ttfb_ms": full["ttfb_ms"], "tts_ms": full["ttfb_ms"]}
                tm["tts_ms"], tm["tts_ttfb_ms"] = s.get("tts_ms"), s.get("ttfb_ms")
                tm["first_audio_ms"] = round(pre + (s.get("ttfb_ms") or 0), 1)
                tm["e2e_ms"] = round(pre + (s.get("tts_ms") or 0), 1)
                await send({"type": "audio_end", "id": rid, "timings": tm, "fallbacks": res.get("fallbacks", []),
                            "error": s.get("error")})
            except Exception:
                return
            finally:
                _log(res, "voice")

    task = asyncio.create_task(worker())
    try:
        while True:
            m = await sock.receive()
            if m["type"] == "websocket.disconnect":
                break
            if m.get("bytes") is not None:
                pcm = np.frombuffer(m["bytes"], dtype=np.int16)
                for utt, t_end in seg.feed(pcm):
                    await send({"type": "vad", "state": "utterance", "s": round(len(utt) / 16000, 2)})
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


# ---------- sign language: mount the existing Flask recogniser (web/live.py) unchanged under /sign ----------
def mount_sign():
    try:
        from a2wsgi import WSGIMiddleware
        os.environ.setdefault("SLR_MODELS", str(REPO / "models"))
        spec = importlib.util.spec_from_file_location("sign_live", REPO / "web" / "live.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)                  # module import runs init(): loads MediaPipe + word models

        @app.get("/sign")
        async def sign_slash():
            return RedirectResponse("/sign/")
        app.mount("/sign", WSGIMiddleware(mod.app))
        SIGN["ok"] = True
    except Exception as e:                            # speech translation keeps working without it
        SIGN["error"] = f"{type(e).__name__}: {e}"
        print("sign-language module disabled:", SIGN["error"])


mount_sign()
(RESULTS / "figures").mkdir(exist_ok=True)
app.mount("/figures", StaticFiles(directory=RESULTS / "figures"), name="figures")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    print(f"SAMVAAD on http://localhost:{a.port}  (sign language: {'on' if SIGN['ok'] else 'off'})")
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")
