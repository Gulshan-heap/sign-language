"""Shared helpers for all benchmark scripts: text normalisation, metrics, resumable result store, throttling."""
import asyncio
import json
import os
import sys
import time
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import LANGS, RESULTS  # noqa: E402

# Free tiers are rate limited: minimum seconds between calls per provider (override via env).
MIN_GAP = {"groq": float(os.getenv("GROQ_MIN_INTERVAL", 3.5)), "sarvam": 1.0, "sarvam-mayura": 1.0,
           "google": 0.3, "edge": 0.3, "auto": 0.3}


def normalize(text: str) -> str:
    """Lowercase, NFC, drop punctuation/symbols, collapse spaces. Keeps combining marks (Indic vowel signs)
    - a plain \\w regex would delete them and make Indic WER meaningless."""
    text = unicodedata.normalize("NFC", text or "").lower()
    keep = [c if (unicodedata.category(c)[0] in "LMN" or c.isspace()) else " " for c in text]
    return " ".join("".join(keep).split())


def wer(ref: str, hyp: str) -> float | None:
    import jiwer
    ref, hyp = normalize(ref), normalize(hyp)
    return round(jiwer.wer(ref, hyp), 4) if ref else None


def cer(ref: str, hyp: str) -> float | None:
    import jiwer
    ref, hyp = normalize(ref).replace(" ", ""), normalize(hyp).replace(" ", "")
    return round(jiwer.cer(ref, hyp), 4) if ref else None


def chrf(ref: str, hyp: str) -> float | None:
    """chrF++ (character n-grams + word bigrams), 0-100. Standard for morphologically rich Indic languages."""
    from sacrebleu.metrics import CHRF
    return round(CHRF(word_order=2).sentence_score(hyp or "", [ref]).score, 2) if ref else None


def corpus_scores(refs: list[str], hyps: list[str]) -> dict:
    from sacrebleu.metrics import BLEU, CHRF
    try:
        bleu = BLEU(tokenize="flores200").corpus_score(hyps, [refs]).score     # spBLEU, fair across scripts
    except Exception:
        bleu = BLEU().corpus_score(hyps, [refs]).score
    return {"bleu": round(bleu, 2), "chrf2": round(CHRF(word_order=2).corpus_score(hyps, [refs]).score, 2)}


class Store:
    """Append-only JSONL with resume: rerunning a script skips rows whose key already exists."""

    def __init__(self, name: str):
        self.path = RESULTS / name
        self.keys = set()
        if self.path.exists():
            for line in open(self.path, encoding="utf-8"):
                try:
                    self.keys.add(json.loads(line)["key"])
                except Exception:
                    pass

    def has(self, key) -> bool:
        return key in self.keys

    def add(self, key: str, row: dict):
        row = {"key": key, **row}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.keys.add(key)


class Throttle:
    """Keeps >= MIN_GAP[name] seconds between successive calls to one provider."""
    _last: dict = {}

    @classmethod
    async def wait(cls, name: str):
        gap = MIN_GAP.get(name, 0.5)
        dt = time.monotonic() - cls._last.get(name, 0)
        if dt < gap:
            await asyncio.sleep(gap - dt)
        cls._last[name] = time.monotonic()


def split_pairs(s: str):
    return [tuple(p.split("-")) for p in s.split(",") if p]


def langs_arg(s: str):
    """'all' = the 7 core languages, 'ext' = en + the extended languages, 'every' = all 11, or a comma list."""
    from config import CORE, EXTENDED
    ks = {"all": CORE, "ext": ["en"] + EXTENDED, "every": list(LANGS)}.get(s) or s.split(",")
    bad = [k for k in ks if k not in LANGS]
    if bad:
        raise SystemExit(f"unknown language(s) {bad}; choose from {list(LANGS)}")
    return ks
