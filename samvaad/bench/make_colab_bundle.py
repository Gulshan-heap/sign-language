"""Package the cached FLEURS clips + reference sentences into results/colab_bundle.zip for the Colab/Kaggle
baseline notebook (E8), so the GPU run uses EXACTLY the same audio and references as the cloud runs.

    python -m bench.run_pipeline --no-tts ...   # or any script that fetches clips; clips(lang, n) caches them
    python -m bench.make_colab_bundle --n 12
"""
import argparse
import json
import zipfile

from bench import data
from bench.common import LANGS, RESULTS
from bench.eval_mt import common_ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12, help="clips per language")
    ap.add_argument("--mt-n", type=int, default=50, help="sentences for the text-only MT test")
    a = ap.parse_args()
    manifest = {l: data.clips(l, a.n) for l in LANGS}
    ids = common_ids(list(LANGS), a.mt_n)
    mt = {"ids": ids, "text": {l: {i: data.reference(l, i) for i in ids} for l in LANGS}}
    # references for end-to-end scoring: every clip's sentence id in every language (None if absent)
    refs = {l: {c["id"]: {t: data.reference(t, c["id"]) for t in LANGS} for c in manifest[l]} for l in LANGS}
    out = RESULTS / "colab_bundle.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False))
        z.writestr("mt_sentences.json", json.dumps(mt, ensure_ascii=False))
        z.writestr("refs.json", json.dumps(refs, ensure_ascii=False))
        z.writestr("langs.json", json.dumps({k: {"flores": v["flores"], "whisper": v["whisper"]}
                                              for k, v in LANGS.items()}))
        for l, cs in manifest.items():
            for c in cs:
                z.write(c["path"], f"audio/{l}/{c['file']}")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
