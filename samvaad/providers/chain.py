"""'auto' providers: per-language routing + automatic fallback.

  ASR  'auto'  -> tries the provider that benchmarked best for that language first (config.ASR_ROUTE, chosen from the
                  E2 results), then the others.
  MT   'auto'  -> sarvam-translate, then sarvam-mayura, then Google (if GOOGLE_API_KEY is set).
Every fallback is recorded (stage, failed provider, error) so the UI and the logs show it happened.
Explicitly naming a provider (e.g. --asr groq in a benchmark) bypasses all of this, so measurements stay pure.
"""
import contextvars

import config
from providers.base import ASR, MT

# per-request list of fallback events; pipeline.py installs a fresh list for every request
FALLBACKS: contextvars.ContextVar = contextvars.ContextVar("fallbacks", default=None)


def note(event: dict):
    lst = FALLBACKS.get()
    if lst is not None:
        lst.append(event)


class RoutedASR(ASR):
    name = "auto"

    def __init__(self, get):
        self.get = get

    def order(self, lang):
        return config.ASR_ROUTE.get(lang) or config.ASR_ROUTE["*"]      # "*" also covers auto-detect (lang=None)

    async def transcribe(self, wav, lang):
        last = None
        for name in self.order(lang):
            try:
                r = await self.get(name).transcribe(wav, lang)
                r["provider"] = name
                return r
            except Exception as e:           # any provider failure -> next provider
                last = e
                note({"stage": "asr", "failed": name, "error": f"{type(e).__name__}: {e}"[:160]})
        raise last


class FallbackMT(MT):
    name = "auto"

    def __init__(self, get):
        self.get = get

    async def translate(self, text, src, tgt):
        last = None
        for name in config.MT_ORDER:
            try:
                return await self.get(name).translate(text, src, tgt)
            except Exception as e:
                last = e
                note({"stage": "mt", "failed": name, "error": f"{type(e).__name__}: {e}"[:160]})
        raise last
