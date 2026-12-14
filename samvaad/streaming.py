"""Streaming text-to-speech: send audio to the browser while it is still being synthesised.

Edge-TTS yields MP3 chunks as the service produces them. Instead of waiting for the whole clip (2-4 s) the server
forwards each chunk over the WebSocket and the browser starts playing at the first one (MediaSource API).
Time-to-first-audio is therefore (VAD wait + ASR + MT + first TTS chunk), the number users actually feel.
"""
import base64
import json
import time

import edge_tts

from config import LANGS
from providers.tts import edge_rate, edge_voice


def can_stream(lang: str, tts_name: str) -> bool:
    """Only Edge voices stream; Sarvam Bulbul (Punjabi) returns the whole clip at once."""
    return bool(LANGS[lang]["edge"]) and tts_name in ("auto", "edge")


async def stream_tts(sock, rid: str, text: str, lang: str, gender: str = "female", rate: int = 0) -> dict:
    """Forward Edge-TTS audio chunks to the client as {"type":"audio_chunk"} messages.
    Returns {'ttfb_ms', 'tts_ms', 'chunks'} or {'error', ...}; the caller sends the closing 'audio_end' message."""
    t0, ttfb, n = time.perf_counter(), None, 0
    try:
        async for c in edge_tts.Communicate(text, edge_voice(lang, gender), rate=edge_rate(rate)).stream():
            if c["type"] != "audio":
                continue
            if ttfb is None:
                ttfb = round((time.perf_counter() - t0) * 1000, 1)
            await sock.send_text(json.dumps({"type": "audio_chunk", "id": rid, "seq": n,
                                             "b64": base64.b64encode(c["data"]).decode()}))
            n += 1
        if n == 0:
            raise RuntimeError("Edge-TTS returned no audio")
        out = {"ttfb_ms": ttfb, "tts_ms": round((time.perf_counter() - t0) * 1000, 1), "chunks": n}
    except Exception as e:
        out = {"error": f"{type(e).__name__}: {e}"[:200], "ttfb_ms": ttfb, "chunks": n}
    return out
