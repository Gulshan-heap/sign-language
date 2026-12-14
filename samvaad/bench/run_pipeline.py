"""E1 (stage latency) + E2 (ASR WER/CER) + E5 (end-to-end chrF) in ONE pass over FLEURS clips.

One ASR call per clip feeds every target (broadcast mode), so a free-tier daily quota covers all 3 experiments.

  python -m bench.run_pipeline --n 12                        # en -> 6 Indian langs, and each Indian lang -> en
  python -m bench.run_pipeline --n 5 --langs en,hi           # quick smoke test
  python -m bench.run_pipeline --n 12 --asr sarvam --mt sarvam-mayura --tag sarvam_mayura   # another provider set

Results append to results/pipeline.jsonl (resumable: finished clips are skipped on rerun).
"""
import argparse
import asyncio
import time

import config
from bench import data
from bench.common import LANGS, Store, Throttle, cer, chrf, langs_arg, wer
from pipeline import run_utterance
from providers import base


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12, help="clips per source language")
    ap.add_argument("--langs", default="all")
    ap.add_argument("--asr", default=config.DEFAULT_ASR)
    ap.add_argument("--mt", default=config.DEFAULT_MT)
    ap.add_argument("--tts", default=config.DEFAULT_TTS)
    ap.add_argument("--no-tts", action="store_true", help="skip speech synthesis (ASR+MT only)")
    ap.add_argument("--tag", default="", help="label for this provider combination in the report")
    ap.add_argument("--out", default="pipeline.jsonl")
    a = ap.parse_args()
    langs = langs_arg(a.langs)
    tag = a.tag or f"{a.asr}+{a.mt}+{a.tts}"
    store = Store(a.out)

    for src in langs:
        # English is the pivot: en -> every other language (broadcast), every other language -> en
        targets = [t for t in langs if t != "en"] if src == "en" else (["en"] if "en" in langs else [])
        if not targets:
            continue
        for clip in data.clips(src, a.n):
            key = f"{tag}|{src}|{clip['file']}"
            if store.has(key):
                continue
            pcm = data.load_pcm(clip["path"])
            await Throttle.wait(a.asr)
            r0 = base.RETRIES["n"]
            t0 = time.perf_counter()
            res = await run_utterance(pcm, src, targets, a.asr, a.mt, a.tts, speak=not a.no_tts)
            wall = (time.perf_counter() - t0) * 1000
            retried = base.RETRIES["n"] - r0
            outs = res.get("outputs") or [res]
            rows = []
            for o in outs:
                t = o.get("timings", {})
                ref_tgt = data.reference(o["tgt"], clip["id"]) if o.get("tgt") else None
                rows.append({
                    "tag": tag, "asr": a.asr, "mt": a.mt, "tts": a.tts, "src": src, "tgt": o.get("tgt"),
                    "clip": clip["file"], "sid": clip["id"], "audio_s": clip["dur"],
                    "asr_ms": res["timings"].get("asr_ms"), "mt_ms": t.get("mt_ms"), "tts_ms": t.get("tts_ms"),
                    "tts_ttfb_ms": t.get("tts_ttfb_ms"), "wall_ms": round(wall, 1), "retried": retried,
                    "src_ref": clip["ref"], "src_hyp": res.get("src_text"), "tgt_ref": ref_tgt,
                    "tgt_hyp": o.get("tgt_text"),
                    "wer": wer(clip["ref"], res.get("src_text", "")), "cer": cer(clip["ref"], res.get("src_text", "")),
                    "chrf": chrf(ref_tgt, o.get("tgt_text", "")) if ref_tgt and o.get("tgt_text") else None,
                    "error": res.get("error") or o.get("error"),
                })
            e = res.get("error")
            if e:   # not stored -> a rerun retries this clip
                print(f"{src} {clip['file'][:10]} FAILED, will retry next run: {e[:120]}")
                continue
            # one store key per clip; its rows (one per target) are written together
            for i, row in enumerate(rows):
                store.add(key if i == 0 else f"{key}#{i}", row)
            bad = [o["tgt"] for o in outs if o.get("error")]
            print(f"{src} {clip['file'][:10]} asr={res['timings'].get('asr_ms')}ms wer={rows[0]['wer']}"
                  f"{' target errors: ' + ','.join(bad) if bad else ''}")


if __name__ == "__main__":
    asyncio.run(main())
