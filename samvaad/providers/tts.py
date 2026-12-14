import base64
import time

import config
from config import LANGS
from providers.base import TTS, ProviderError, need_key, request


def edge_voice(lang: str, gender: str = "female") -> str | None:
    if gender == "male" and lang in config.EDGE_MALE:
        return config.EDGE_MALE[lang]
    return LANGS[lang]["edge"]


def edge_rate(rate: int) -> str:
    """rate in percent (-50 .. +100) -> Edge-TTS prosody string, e.g. '+20%'."""
    return f"{max(-50, min(100, int(rate))):+d}%"


class EdgeTTS(TTS):
    name = "edge"

    async def synth(self, text, lang, gender="female", rate=0):
        import edge_tts
        voice = edge_voice(lang, gender)
        if not voice:
            raise ProviderError(f"Edge-TTS has no voice for {LANGS[lang]['name']}")
        t0, ttfb, chunks = time.perf_counter(), None, []
        async for c in edge_tts.Communicate(text, voice, rate=edge_rate(rate)).stream():
            if c["type"] == "audio":
                if ttfb is None:
                    ttfb = (time.perf_counter() - t0) * 1000
                chunks.append(c["data"])
        if not chunks:
            raise ProviderError("Edge-TTS returned no audio")
        return {"audio": b"".join(chunks), "mime": "audio/mpeg", "ttfb_ms": round(ttfb, 1)}


class SarvamTTS(TTS):
    name = "sarvam"

    async def synth(self, text, lang, gender="female", rate=0):
        speaker = config.SARVAM_MALE if gender == "male" else LANGS[lang]["speaker"]
        if not speaker:
            raise ProviderError(f"Sarvam Bulbul has no voice for {LANGS[lang]['name']}")
        t0 = time.perf_counter()
        r = await request("POST", "https://api.sarvam.ai/text-to-speech",
                          headers={"api-subscription-key": need_key("SARVAM_API_KEY")},
                          json={"text": text[:2500], "language_code": LANGS[lang]["sarvam"],
                                "model": config.SARVAM_TTS_MODEL, "speaker": speaker,
                                "pace": round(max(0.5, min(2.0, 1 + rate / 100)), 2),
                                "output_audio_codec": "mp3", "speech_sample_rate": 22050})
        audio = base64.b64decode(r.json()["audios"][0])
        ms = round((time.perf_counter() - t0) * 1000, 1)
        return {"audio": audio, "mime": "audio/mpeg", "ttfb_ms": ms}  # not streamed: ttfb == total


class AutoTTS(TTS):
    """Edge-TTS where a voice exists, Sarvam Bulbul otherwise (Punjabi); if the first one fails, the other is tried."""
    name = "auto"

    def __init__(self):
        self.edge, self.sarvam = EdgeTTS(), SarvamTTS()

    async def synth(self, text, lang, gender="female", rate=0):
        from providers.chain import note
        order = [self.edge, self.sarvam] if LANGS[lang]["edge"] else [self.sarvam]
        if LANGS[lang]["edge"] and LANGS[lang]["speaker"] is None:
            order = [self.edge]                            # e.g. Urdu: no Bulbul voice
        last = None
        for p in order:
            try:
                return await p.synth(text, lang, gender, rate)
            except Exception as e:
                last = e
                note({"stage": "tts", "failed": p.name, "error": f"{type(e).__name__}: {e}"[:160]})
        raise last
