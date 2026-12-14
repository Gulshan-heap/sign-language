"""E3: machine-translation quality + latency on FLORES/FLEURS sentences (text only, no audio, so cheap).

  python -m bench.eval_mt --n 50 --mt sarvam
  python -m bench.eval_mt --n 50 --mt sarvam-mayura
  python -m bench.eval_mt --n 50 --mt google          # needs GOOGLE_API_KEY

Pairs: English <-> each Indian language, plus a few Indic <-> Indic pairs (--extra).
Writes results/mt.jsonl (one row per sentence) and prints corpus BLEU / chrF++ per pair.
"""
import argparse
import asyncio

from bench import data
from bench.common import LANGS, Store, Throttle, chrf, corpus_scores, langs_arg
from metrics import Stopwatch
from providers import base, get_mt

EXTRA = [("hi", "pa"), ("hi", "bn"), ("hi", "ta"), ("bn", "hi"), ("ta", "te"), ("mr", "hi")]


def common_ids(langs, n):
    """First n FLORES sentence ids that have a reference in every requested language."""
    ids = list(dict.fromkeys(r["id"] for r in data.tsv("en", "test")))   # FLEURS repeats a sentence once per speaker
    out = []
    for i in ids:
        if all(data.reference(l, i) for l in langs):
            out.append(i)
        if len(out) >= n:
            break
    return out


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--mt", default="sarvam")
    ap.add_argument("--langs", default="all")
    ap.add_argument("--extra", action="store_true", help="also run the Indic<->Indic pairs")
    a = ap.parse_args()
    langs = langs_arg(a.langs)
    ids = common_ids(langs, a.n)
    print(f"{len(ids)} sentences with references in all of {langs}")
    pairs = [("en", l) for l in langs if l != "en"] + [(l, "en") for l in langs if l != "en"]
    if a.extra:
        pairs += [p for p in EXTRA if p[0] in langs and p[1] in langs]
    store, mt = Store("mt.jsonl"), get_mt(a.mt)
    for src, tgt in pairs:
        refs, hyps = [], []
        for sid in ids:
            key = f"{a.mt}|{src}-{tgt}|{sid}"
            text, ref = data.reference(src, sid), data.reference(tgt, sid)
            if not store.has(key):
                await Throttle.wait(a.mt)
                sw, r0, err = Stopwatch(), base.RETRIES["n"], None
                try:
                    with sw.stage("ms"):
                        hyp = await mt.translate(text, src, tgt)
                except Exception as e:
                    hyp, err = "", f"{type(e).__name__}: {e}"[:200]
                if err:
                    print("  error:", err)
                    continue
                store.add(key, {"mt": a.mt, "src": src, "tgt": tgt, "sid": sid, "chars": len(text),
                                "mt_ms": sw.ms["ms"], "retried": base.RETRIES["n"] - r0,
                                "hyp": hyp, "ref": ref, "chrf": chrf(ref, hyp)})
        import json
        rows = [json.loads(l) for l in open(store.path, encoding="utf-8")]
        rows = [r for r in rows if r["mt"] == a.mt and r["src"] == src and r["tgt"] == tgt and r["sid"] in ids]
        if rows:
            s = corpus_scores([r["ref"] for r in rows], [r["hyp"] for r in rows])
            ms = sorted(r["mt_ms"] for r in rows)
            print(f"{a.mt:14s} {src}->{tgt}: n={len(rows)} BLEU={s['bleu']:6.2f} chrF++={s['chrf2']:6.2f} "
                  f"p50={ms[len(ms)//2]:.0f}ms")


if __name__ == "__main__":
    asyncio.run(main())
