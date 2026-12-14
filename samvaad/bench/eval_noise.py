"""E6: ASR robustness. WER vs SNR (white Gaussian noise) and a simulated 8 kHz telephone line.

  python -m bench.eval_noise --langs en,hi --n 8 --asr sarvam
Writes results/noise.jsonl.  Condition 'clean' is the baseline; 'snr20' ... 'snr0' add noise; 'phone' band-limits to 4 kHz.
Each (clip x condition) is one ASR call, so size --n to your quota.
"""
import argparse
import asyncio

import config
from audio import add_noise, pcm16_to_wav, telephone_band
from bench import data
from bench.common import Store, Throttle, cer, langs_arg, wer
from metrics import Stopwatch
from providers import base, get_asr

CONDITIONS = ["clean", "snr20", "snr10", "snr5", "snr0", "phone"]


def apply(pcm, cond):
    if cond == "clean":
        return pcm
    if cond == "phone":
        return telephone_band(pcm)
    return add_noise(pcm, float(cond[3:]))


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--langs", default="en,hi")
    ap.add_argument("--asr", default=config.DEFAULT_ASR)
    ap.add_argument("--conds", default=",".join(CONDITIONS))
    a = ap.parse_args()
    store, asr = Store("noise.jsonl"), get_asr(a.asr)
    for lang in langs_arg(a.langs):
        for clip in data.clips(lang, a.n):
            pcm = data.load_pcm(clip["path"])
            for cond in a.conds.split(","):
                key = f"{a.asr}|{lang}|{clip['file']}|{cond}"
                if store.has(key):
                    continue
                sw, r0 = Stopwatch(), base.RETRIES["n"]
                try:
                    await Throttle.wait(a.asr)
                    with sw.stage("asr_ms"):
                        hyp = (await asr.transcribe(pcm16_to_wav(apply(pcm, cond)), lang))["text"]
                except Exception as e:
                    print(lang, cond, "FAILED:", str(e)[:100])
                    continue
                store.add(key, {"asr": a.asr, "lang": lang, "clip": clip["file"], "cond": cond,
                                "snr": None if cond in ("clean", "phone") else float(cond[3:]),
                                "asr_ms": sw.ms["asr_ms"], "retried": base.RETRIES["n"] - r0,
                                "ref": clip["ref"], "hyp": hyp,
                                "wer": wer(clip["ref"], hyp), "cer": cer(clip["ref"], hyp)})
                print(lang, clip["file"][:8], cond, "wer", wer(clip["ref"], hyp))


if __name__ == "__main__":
    asyncio.run(main())
