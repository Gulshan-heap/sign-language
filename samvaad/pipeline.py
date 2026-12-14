"""The single code path for translation. Used by the live server AND every benchmark script,
so measured latencies are the latencies the demo actually has."""
import asyncio
import base64
import time

import numpy as np

import config
from audio import pcm16_to_wav
from metrics import Stopwatch
from providers import get_asr, get_mt, get_tts
from providers.chain import FALLBACKS
from translit import romanize


def _begin():
    """Install a fresh fallback-event list for this request unless an enclosing request already did."""
    if FALLBACKS.get() is None:
        lst = []
        return lst, FALLBACKS.set(lst)
    return FALLBACKS.get(), None


async def run_text(text: str, src: str, tgt: str, mt: str | None = None, tts: str | None = None,
                   speak: bool = True, voice: dict | None = None) -> dict:
    """Text -> translated text -> speech (also the entry point for sign-language output).
    voice = {"gender": "female"|"male", "rate": percent}."""
    events, token = _begin()
    sw = Stopwatch()
    out = {"src": src, "tgt": tgt, "src_text": text, "mt": mt or config.DEFAULT_MT,
           "tts": tts or config.DEFAULT_TTS, "error": None}
    try:
        if src == tgt:
            out["tgt_text"] = text
            sw.ms["mt_ms"] = 0.0
        else:
            with sw.stage("mt_ms"):
                out["tgt_text"] = await get_mt(out["mt"]).translate(text, src, tgt)
        if speak and out["tgt_text"]:
            with sw.stage("tts_ms"):
                s = await get_tts(out["tts"]).synth(out["tgt_text"], tgt, **(voice or {}))
            out["audio_b64"] = base64.b64encode(s["audio"]).decode()
            out["audio_mime"] = s["mime"]
            sw.ms["tts_ttfb_ms"] = s["ttfb_ms"]
    except Exception as e:  # report to the client, keep the connection alive
        out["error"] = f"{type(e).__name__}: {e}"
    finally:
        if token is not None:
            FALLBACKS.reset(token)
            out["fallbacks"] = events
    out["tgt_roman"] = romanize(out.get("tgt_text", ""), tgt)
    out["timings"] = dict(sw.ms)
    out["timings"]["total_ms"] = round(sum(v for k, v in sw.ms.items() if k in ("mt_ms", "tts_ms")), 1)
    return out


async def run_utterance(pcm: np.ndarray, src: str | None, tgt, asr: str | None = None,
                        mt: str | None = None, tts: str | None = None, speak: bool = True,
                        voice: dict | None = None) -> dict:
    """16 kHz mono int16 audio -> transcript -> translation -> speech.  src=None => auto-detect language.
    tgt may be a list (broadcast): one ASR pass, then MT+TTS for every target concurrently."""
    events, token = _begin()
    sw = Stopwatch()
    asr = asr or config.DEFAULT_ASR
    audio_s = len(pcm) / config.SAMPLE_RATE
    try:
        with sw.stage("asr_ms"):
            r = await get_asr(asr).transcribe(pcm16_to_wav(pcm), src)
        det = r["lang"] or src
        out = {"src": det, "tgt": tgt, "src_text": r["text"], "asr": asr, "asr_provider": r.get("provider", asr),
               "src_roman": romanize(r["text"], det) if det else None,
               "audio_s": round(audio_s, 2), "tgt_text": "", "error": None,
               "mt": mt or config.DEFAULT_MT, "tts": tts or config.DEFAULT_TTS}
        if not r["text"]:
            out["error"] = "no speech recognised"
        elif det is None:
            out["error"] = "could not detect language"
        else:
            t0 = time.perf_counter()
            targets = tgt if isinstance(tgt, list) else [tgt]
            rests = await asyncio.gather(*[run_text(r["text"], det, t, mt, tts, speak, voice) for t in targets])
            rest = rests[0]
            out.update({k: rest[k] for k in rest if k not in ("timings", "src_text", "fallbacks")})
            sw.ms.update(rest["timings"])
            if isinstance(tgt, list):
                out["outputs"] = [{k: x.get(k) for k in ("tgt", "tgt_text", "tgt_roman", "audio_b64", "audio_mime",
                                                          "error", "timings")} for x in rests]
            sw.ms["downstream_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    except Exception as e:
        out = {"src": src, "tgt": tgt, "src_text": "", "tgt_text": "", "asr": asr, "audio_s": round(audio_s, 2),
               "error": f"{type(e).__name__}: {e}"}
    finally:
        if token is not None:
            FALLBACKS.reset(token)
    out["fallbacks"] = events
    t = sw.ms
    t["total_ms"] = round(t.get("asr_ms", 0) + t.get("downstream_ms", 0), 1)
    t["rtf"] = round(t["total_ms"] / 1000 / max(audio_s, 1e-6), 2)   # processing time / audio duration
    out["timings"] = t
    return out
