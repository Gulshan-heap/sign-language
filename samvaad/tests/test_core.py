"""Offline unit tests (no network, no API keys).   Run from samvaad/:  python -m pytest -q"""
import asyncio
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
import providers  # noqa: E402
from audio import add_noise, pcm16_to_wav, telephone_band  # noqa: E402
from bench.common import cer, normalize, wer  # noqa: E402
from pipeline import run_text, run_utterance  # noqa: E402
from providers.base import ASR, MT, TTS, ProviderError  # noqa: E402


# ---------- fakes ----------
class FailASR(ASR):
    name = "fail"

    async def transcribe(self, wav, lang):
        raise ProviderError("simulated outage")


class OkASR(ASR):
    name = "ok"

    async def transcribe(self, wav, lang):
        return {"text": "hello world", "lang": lang or "en"}


class FailMT(MT):
    async def translate(self, text, src, tgt):
        raise ProviderError("simulated 402 credits exhausted")


class OkMT(MT):
    async def translate(self, text, src, tgt):
        return f"[{tgt}] {text}"


class OkTTS(TTS):
    async def synth(self, text, lang, gender="female", rate=0):
        return {"audio": b"ID3fake", "mime": "audio/mpeg", "ttfb_ms": 1.0}


@pytest.fixture
def fake_registry(monkeypatch):
    """Point the 'auto' chains at fake providers."""
    table = {("asr", "fail"): FailASR(), ("asr", "ok"): OkASR(),
             ("mt", "failmt"): FailMT(), ("mt", "okmt"): OkMT(), ("tts", "ok"): OkTTS()}
    providers._cache.clear()
    monkeypatch.setitem(providers._ASR, "fail", FailASR)
    monkeypatch.setitem(providers._ASR, "ok", OkASR)
    monkeypatch.setitem(providers._MT, "failmt", FailMT)
    monkeypatch.setitem(providers._MT, "okmt", OkMT)
    monkeypatch.setitem(providers._TTS, "ok", OkTTS)
    monkeypatch.setattr(config, "ASR_ROUTE", {"*": ["fail", "ok"]})
    monkeypatch.setattr(config, "MT_ORDER", ["failmt", "okmt"])
    yield table
    providers._cache.clear()


def run(c):
    return asyncio.run(c)


# ---------- routing + fallback ----------
def test_asr_and_mt_fall_back_and_record_events(fake_registry):
    pcm = np.zeros(16000, dtype=np.int16)
    r = run(run_utterance(pcm, "en", "hi", asr="auto", mt="auto", tts="ok"))
    assert r["error"] is None
    assert r["asr_provider"] == "ok"
    assert r["tgt_text"] == "[hi] hello world"
    stages = [(e["stage"], e["failed"]) for e in r["fallbacks"]]
    assert stages == [("asr", "fail"), ("mt", "failmt")]


def test_fallback_events_do_not_leak_between_requests(fake_registry):
    a = run(run_text("one", "en", "hi", mt="auto", tts="ok"))
    b = run(run_text("two", "en", "hi", mt="okmt", tts="ok"))     # named provider -> no fallback, no events
    assert len(a["fallbacks"]) == 1 and b["fallbacks"] == []


def test_named_provider_disables_fallback(fake_registry):
    r = run(run_text("x", "en", "hi", mt="failmt", tts="ok"))
    assert r["error"] and "simulated" in r["error"]


def test_broadcast_runs_one_asr_and_every_target(fake_registry):
    r = run(run_utterance(np.zeros(8000, np.int16), "en", ["hi", "ta", "ur"], asr="ok", mt="okmt", tts="ok"))
    assert [o["tgt"] for o in r["outputs"]] == ["hi", "ta", "ur"]
    assert all(o["tgt_text"].startswith(f"[{o['tgt']}]") for o in r["outputs"])


def test_same_language_skips_translation(fake_registry):
    r = run(run_text("namaste", "hi", "hi", mt="failmt", tts="ok"))
    assert r["error"] is None and r["tgt_text"] == "namaste" and r["timings"]["mt_ms"] == 0.0


# ---------- metrics ----------
def test_normalize_keeps_indic_vowel_signs():
    # a naive \w regex deletes matras (category Mn/Mc); the normaliser must keep them
    assert normalize("नमस्ते, आप कैसे हैं?") == "नमस्ते आप कैसे हैं"
    assert normalize("ਸਤ ਸ੍ਰੀ ਅਕਾਲ।") == "ਸਤ ਸ੍ਰੀ ਅਕਾਲ"


def test_wer_cer_basic():
    assert wer("the cat sat", "the cat sat") == 0
    assert wer("the cat sat", "the dog sat") == pytest.approx(1 / 3, abs=1e-3)
    assert cer("abcd", "abcf") == pytest.approx(0.25)
    assert wer("", "anything") is None


# ---------- audio ----------
def test_wav_header_and_length():
    wav = pcm16_to_wav(np.zeros(1600, np.int16))
    assert wav[:4] == b"RIFF" and len(wav) == 44 + 3200


def test_add_noise_hits_target_snr():
    rng = np.random.default_rng(1)
    x = (np.sin(np.linspace(0, 2000, 32000)) * 8000).astype(np.int16)
    y = add_noise(x, 10, rng)
    n = y.astype(float) - x.astype(float)
    snr = 10 * np.log10(np.mean(x.astype(float) ** 2) / np.mean(n ** 2))
    assert abs(snr - 10) < 0.5


def test_telephone_band_removes_high_frequencies():
    t = np.arange(16000) / 16000
    x = (np.sin(2 * np.pi * 6000 * t) * 10000).astype(np.int16)      # 6 kHz tone: above the 4 kHz phone limit
    assert np.abs(telephone_band(x)).mean() < 0.3 * np.abs(x).mean()


def test_resample_does_not_alias():
    from audio import resample
    t = np.arange(24000) / 24000
    x = np.sin(2 * np.pi * 10000 * t).astype(np.float32)   # 10 kHz: above the 8 kHz Nyquist of 16 kHz audio
    assert np.abs(resample(x, 24000, 16000)).mean() < 0.05  # must vanish, not fold back to 6 kHz


# ---------- VAD ----------
def test_vad_ignores_silence():
    from vad import Segmenter
    seg = Segmenter()
    assert seg.feed(np.zeros(16000 * 3, np.int16)) == [] and seg.flush() == []


def test_vad_splits_two_sentences_on_cached_speech():
    from vad import Segmenter
    clips = sorted((config.RESULTS / "data" / "fleurs" / "en").glob("*.wav"))
    if len(clips) < 2:
        pytest.skip("no cached FLEURS clips (run any benchmark once)")
    import soundfile as sf
    a, b = (sf.read(c, dtype="int16")[0] for c in clips[:2])
    gap = np.zeros(16000 * 2, np.int16)
    x = np.concatenate([a, gap, b, gap])
    seg = Segmenter(min_silence_ms=1500)   # long setting: E7 shows ~0 % mid-sentence cuts at 1500 ms
    utts = [u for i in range(0, len(x), 1600) for u in seg.feed(x[i:i + 1600])] + seg.flush()
    assert len(utts) == 2
