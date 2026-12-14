"""FLEURS (google/fleurs) loader without downloading whole archives.

The test tarballs are 250-720 MB each, so we STREAM the tar over HTTP and stop after N utterances.
FLEURS sentences come from FLORES, so the same sentence id exists in every language: `reference(lang, id)`
gives the human reference text in any language (used as MT / end-to-end reference).
"""
import io
import json
import tarfile
from functools import lru_cache

import httpx
import numpy as np
import soundfile as sf

from bench.common import LANGS, RESULTS, normalize  # noqa: F401
from audio import float_to_pcm16, resample

DATA = RESULTS / "data"
HF = "https://huggingface.co/datasets/google/fleurs/resolve/main/data/{cfg}/{path}"


@lru_cache(maxsize=None)
def tsv(lang: str, split: str = "test") -> list[dict]:
    """Rows of a FLEURS tsv: id, file, raw (punctuated) and norm (lowercased, no punctuation) transcription."""
    from huggingface_hub import hf_hub_download
    cfg = LANGS[lang]["fleurs"]
    p = hf_hub_download("google/fleurs", f"data/{cfg}/{split}.tsv", repo_type="dataset")
    out = []
    for line in open(p, encoding="utf-8"):
        c = line.rstrip("\n").split("\t")
        if len(c) >= 4:
            out.append({"id": c[0], "file": c[1], "raw": c[2], "norm": c[3]})
    return out


@lru_cache(maxsize=None)
def _ref_map(lang: str) -> dict:
    m = {}
    for split in ("test", "dev", "train"):
        try:
            for r in tsv(lang, split):
                m.setdefault(r["id"], r["raw"])
        except Exception:
            pass
    return m


def reference(lang: str, sid: str) -> str | None:
    """Reference sentence for FLORES/FLEURS sentence `sid` in `lang` (any split), or None."""
    return _ref_map(lang).get(sid)


class _HTTPFile(io.RawIOBase):
    """Minimal read-only file object over a streaming HTTP response (for tarfile 'r|gz')."""

    def __init__(self, url):
        self.client = httpx.Client(follow_redirects=True, timeout=httpx.Timeout(60, connect=15))
        self.cm = self.client.stream("GET", url)
        self.resp = self.cm.__enter__()
        self.resp.raise_for_status()
        self.it = self.resp.iter_raw(1 << 16)
        self.buf = b""

    def readable(self):
        return True

    def read(self, n=-1):
        while n < 0 or len(self.buf) < n:
            try:
                self.buf += next(self.it)
            except StopIteration:
                break
        if n < 0:
            n = len(self.buf)
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def close(self):
        try:
            self.cm.__exit__(None, None, None)
            self.client.close()
        finally:
            super().close()


def clips(lang: str, n: int, min_s: float = 2.0, max_s: float = 14.0) -> list[dict]:
    """First `n` usable test clips for `lang` -> [{id, lang, path, ref, ref_norm, dur}]. Cached on disk."""
    d = DATA / "fleurs" / lang
    d.mkdir(parents=True, exist_ok=True)
    man = d / "manifest.json"
    have = json.loads(man.read_text(encoding="utf-8")) if man.exists() else []
    if len(have) >= n:
        return have[:n]
    rows = {r["file"]: r for r in tsv(lang, "test")}
    done = {c["file"] for c in have}
    f = _HTTPFile(HF.format(cfg=LANGS[lang]["fleurs"], path="audio/test.tar.gz"))
    try:
        with tarfile.open(fileobj=f, mode="r|gz") as tar:
            for m in tar:
                name = m.name.split("/")[-1]
                if name not in rows or name in done or not m.isfile():
                    continue
                x, sr = sf.read(io.BytesIO(tar.extractfile(m).read()), dtype="float32", always_2d=True)
                x = x.mean(axis=1)
                dur = len(x) / sr
                if not (min_s <= dur <= max_s):
                    continue
                pcm = float_to_pcm16(resample(x, sr, 16000))
                path = d / name
                sf.write(path, pcm, 16000, subtype="PCM_16")
                r = rows[name]
                have.append({"id": r["id"], "file": name, "lang": lang, "path": str(path), "ref": r["raw"],
                             "ref_norm": r["norm"], "dur": round(dur, 2)})
                done.add(name)
                man.write_text(json.dumps(have, ensure_ascii=False, indent=1), encoding="utf-8")
                if len(have) >= n:
                    break
    finally:
        f.close()
    return have[:n]


def load_pcm(path: str) -> np.ndarray:
    x, _ = sf.read(path, dtype="int16")
    return x
