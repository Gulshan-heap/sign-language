import base64
import time

import config
from config import LANGS
from providers.base import TTS, ProviderError, need_key, request


class EdgeTTS(TTS):
    name = "edge"

    async def synth(self, text, lang):
        import edge_tts
        voice = LANGS[lang]["edge"]
        if not voice:
            raise ProviderError(f"Edge-TTS has no voice for {LANGS[lang]['name']}")
        t0, ttfb, chunks = time.perf_counter(), None, []
        async for c in edge_tts.Communicate(text, voice).stream():
            if c["type"] == "audio":
                if ttfb is None:
                    ttfb = (time.perf_counter() - t0) * 1000
                chunks.append(c["data"])
        if not chunks:
            raise ProviderError("Edge-TTS returned no audio")
        return {"audio": b"".join(chunks), "mime": "audio/mpeg", "ttfb_ms": round(ttfb, 1)}


class SarvamTTS(TTS):
    name = "sarvam"

    async def synth(self, text, lang):
        t0 = time.perf_counter()
        r = await request("POST", "https://api.sarvam.ai/text-to-speech",
                          headers={"api-subscription-key": need_key("SARVAM_API_KEY")},
                          json={"text": text[:2500], "language_code": LANGS[lang]["sarvam"],
                                "model": config.SARVAM_TTS_MODEL, "speaker": LANGS[lang]["speaker"],
                                "output_audio_codec": "mp3", "speech_sample_rate": 22050})
        audio = base64.b64decode(r.json()["audios"][0])
        ms = round((time.perf_counter() - t0) * 1000, 1)
        return {"audio": audio, "mime": "audio/mpeg", "ttfb_ms": ms}  # not streamed: ttfb == total


class AutoTTS(TTS):
    """Edge-TTS where a voice exists, Sarvam Bulbul otherwise (Punjabi); if the first one fails, the other is tried."""
    name = "auto"

    def __init__(self):
        self.edge, self.sarvam = EdgeTTS(), SarvamTTS()

    async def synth(self, text, lang):
        from providers.chain import note
        order = [self.edge, self.sarvam] if LANGS[lang]["edge"] else [self.sarvam]
        if LANGS[lang]["edge"] and LANGS[lang]["speaker"] is None:
            order = [self.edge]                            # e.g. Urdu: no Bulbul voice
        last = None
        for p in order:
            try:
                return await p.synth(text, lang)
            except Exception as e:
                last = e
                note({"stage": "tts", "failed": p.name, "error": f"{type(e).__name__}: {e}"[:160]})
        raise last
