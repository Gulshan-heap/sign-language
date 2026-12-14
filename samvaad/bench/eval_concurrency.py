"""E9: how does latency degrade when several users share the pipeline (and the free-tier rate limits)?

  python -m bench.eval_concurrency --sessions 1,3,5,10 --per-session 3
Each simulated session runs `--per-session` English clips sequentially through en -> hi; sessions run in parallel.
Writes results/concurrency.jsonl (one row per request, with the session count it ran under).
"""
import argparse
import asyncio
import time

import config
from bench import data
from bench.common import Store
from pipeline import run_utterance
from providers import base


async def session(sid, clipset, args, rows, n_sessions):
    for c in clipset:
        r0, t0 = base.RETRIES["n"], time.perf_counter()
        res = await run_utterance(data.load_pcm(c["path"]), "en", args.tgt, args.asr, args.mt, args.tts)
        rows.append({"sessions": n_sessions, "session": sid, "clip": c["file"], "asr": args.asr, "mt": args.mt,
                     "tts": args.tts, "wall_ms": round((time.perf_counter() - t0) * 1000, 1),
                     "retried": base.RETRIES["n"] - r0, "ok": not res.get("error"), "error": res.get("error"),
                     **{k: res["timings"].get(k) for k in ("asr_ms", "mt_ms", "tts_ms", "total_ms")}})


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", default="1,3,5,10")
    ap.add_argument("--per-session", type=int, default=3)
    ap.add_argument("--tgt", default="hi")
    ap.add_argument("--asr", default=config.DEFAULT_ASR)
    ap.add_argument("--mt", default=config.DEFAULT_MT)
    ap.add_argument("--tts", default=config.DEFAULT_TTS)
    a = ap.parse_args()
    store = Store("concurrency.jsonl")
    clipset = data.clips("en", a.per_session)
    # warm-up: the first request pays DNS/TLS/connection setup and would inflate the 1-session baseline
    await run_utterance(data.load_pcm(clipset[0]["path"]), "en", a.tgt, a.asr, a.mt, a.tts, speak=False)
    for n in [int(x) for x in a.sessions.split(",")]:
        rows = []
        await asyncio.gather(*[session(i, clipset, a, rows, n) for i in range(n)])
        for i, r in enumerate(rows):
            store.add(f"{time.time()}|{n}|{i}", r)
        ok = [r for r in rows if r["ok"]]
        w = sorted(r["wall_ms"] for r in ok)
        print(f"{n:2d} sessions: {len(ok)}/{len(rows)} ok, median {w[len(w)//2] if w else '-'} ms, "
              f"retries {sum(r['retried'] for r in rows)}")
        await asyncio.sleep(5)


if __name__ == "__main__":
    asyncio.run(main())
