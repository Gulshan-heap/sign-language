"""E4: TTS intelligibility by round trip.  reference text -> TTS -> ASR -> WER/CER against the same text.
Also records TTS latency (total + first byte), audio duration and synthesis speed.

  python -m bench.eval_tts_roundtrip --n 10 --asr sarvam --tts auto
Writes results/tts.jsonl.  (Use a different ASR than the one under test if you want an independent judge.)
"""
import argparse
import asyncio
import io

import soundfile as sf

import config
from audio import float_to_pcm16, pcm16_to_wav, resample
from bench import data
from bench.common import Store, Throttle, cer, langs_arg, wer
from metrics import Stopwatch
from providers import base, get_asr, get_tts


def to_wav16k(mp3: bytes) -> bytes:
    x, sr = sf.read(io.BytesIO(mp3), dtype="float32", always_2d=True)
    return pcm16_to_wav(float_to_pcm16(resample(x.mean(axis=1), sr, 16000)))


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--langs", default="all")
    ap.add_argument("--asr", default="sarvam")
    ap.add_argument("--tts", default=config.DEFAULT_TTS)
    a = ap.parse_args()
    store, asr, tts = Store("tts.jsonl"), get_asr(a.asr), get_tts(a.tts)
    for lang in langs_arg(a.langs):
        uniq = {}
        for r in data.tsv(lang, "test"):          # FLEURS repeats a sentence once per speaker -> keep each once
            uniq.setdefault(r["id"], r["raw"])
        sents = list(uniq.items())[:a.n]
        for sid, text in sents:
            key = f"{a.tts}|{a.asr}|{lang}|{sid}"
            if store.has(key):
                continue
            sw, r0 = Stopwatch(), base.RETRIES["n"]
            try:
                await Throttle.wait(a.tts)
                with sw.stage("tts_ms"):
                    s = await tts.synth(text, lang)
                wav = to_wav16k(s["audio"])
                dur = (len(wav) - 44) / 2 / 16000
                await Throttle.wait(a.asr)
                hyp = (await asr.transcribe(wav, lang))["text"]
            except Exception as e:
                print(lang, sid, "FAILED:", str(e)[:120])
                continue
            store.add(key, {"tts": a.tts, "asr": a.asr, "lang": lang, "sid": sid, "chars": len(text),
                            "tts_ms": sw.ms["tts_ms"], "tts_ttfb_ms": s["ttfb_ms"], "audio_s": round(dur, 2),
                            "retried": base.RETRIES["n"] - r0, "text": text, "hyp": hyp,
                            "wer": wer(text, hyp), "cer": cer(text, hyp)})
            print(lang, sid, "wer", wer(text, hyp), f"tts {sw.ms['tts_ms']} ms")


if __name__ == "__main__":
    asyncio.run(main())
