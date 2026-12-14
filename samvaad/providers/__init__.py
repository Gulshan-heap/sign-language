"""Provider registry: names -> instances (created lazily, so a missing key only fails when that provider is used)."""
from providers.asr import GroqWhisper, SarvamSTT
from providers.mt import GoogleMT, SarvamMayuraMT, SarvamMT
from providers.tts import AutoTTS, EdgeTTS, SarvamTTS

_ASR = {"groq": GroqWhisper, "sarvam": SarvamSTT}
_MT = {"sarvam": SarvamMT, "sarvam-mayura": SarvamMayuraMT, "google": GoogleMT}
_TTS = {"auto": AutoTTS, "edge": EdgeTTS, "sarvam": SarvamTTS}
_cache = {}


def _get(table, kind, name):
    if name not in table:
        raise ValueError(f"unknown {kind} provider '{name}'; choose from {list(table)}")
    return _cache.setdefault((kind, name), table[name]())


def get_asr(name): return _get(_ASR, "asr", name)
def get_mt(name): return _get(_MT, "mt", name)
def get_tts(name): return _get(_TTS, "tts", name)


CHOICES = {"asr": list(_ASR), "mt": list(_MT), "tts": list(_TTS)}
