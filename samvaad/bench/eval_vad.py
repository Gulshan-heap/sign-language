"""E7: VAD end-of-speech trade-off. No API calls, runs offline on cached FLEURS clips.

For each min-silence setting: how often is a single sentence cut into several utterances (bad: broken
translations), and how much latency does the setting add (the pipeline cannot start until that much silence
has passed).   python -m bench.eval_vad --n 20
Writes results/vad.jsonl.
"""
import argparse

import numpy as np

from bench import data
from bench.common import Store, langs_arg
from vad import Segmenter

SETTINGS = [200, 300, 400, 600, 800, 1000, 1500]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--langs", default="all")
    a = ap.parse_args()
    store = Store("vad.jsonl")
    tail = np.zeros(16000 * 2, dtype=np.int16)         # 2 s of silence after every sentence
    for lang in langs_arg(a.langs):
        clipset = data.clips(lang, a.n)
        for ms in SETTINGS:
            key = f"{lang}|{ms}"
            if store.has(key):
                continue
            seg, counts = Segmenter(min_silence_ms=ms), []
            for c in clipset:
                x = np.concatenate([data.load_pcm(c["path"]), tail])
                seg.reset()
                utts = []
                for i in range(0, len(x), 1600):
                    utts += seg.feed(x[i:i + 1600])
                utts += seg.flush()
                counts.append(len(utts))
            store.add(key, {"lang": lang, "min_silence_ms": ms, "n": len(clipset),
                            "split_rate": round(float(np.mean([k > 1 for k in counts])), 3),
                            "mean_segments": round(float(np.mean(counts)), 2),
                            "missed_rate": round(float(np.mean([k == 0 for k in counts])), 3),
                            "added_latency_ms": ms})
            print(lang, ms, "ms -> split rate", round(float(np.mean([k > 1 for k in counts])), 2))


if __name__ == "__main__":
    main()
