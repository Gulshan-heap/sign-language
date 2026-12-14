"""Build the Speech -> Sign animation library from public sign-language datasets (keypoints only, no video kept).

ISL  <- INCLUDE (AI4Bharat, Zenodo record 4010759, CC BY 4.0): the dataset our ISL recogniser was trained on.
        Reads only the needed videos out of the 57 GB archive (HTTP range requests), extracts MediaPipe keypoints,
        deletes the video. Needs no account.
ASL  <- Google Isolated Sign Language Recognition (Kaggle competition "asl-signs"): already MediaPipe landmarks.
        Needs a Kaggle API token (kaggle.com -> Settings -> API -> Create New Token -> save as ~/.kaggle/kaggle.json)
        and the competition rules accepted once on https://www.kaggle.com/competitions/asl-signs/rules.

    python tools/build_signlib.py isl            # ~51 videos, a few minutes
    python tools/build_signlib.py asl            # 23 signs
    python tools/build_signlib.py isl --force    # rebuild

Output: samvaad/sign_library/<isl|asl>/<label>__<source>_<id>.npz  (key `kp`, (T, 67, 2) float16, same layout as
own recordings). Team recordings in own_clips/<lang>/train/ take priority over these in the app.
"""
import argparse
import json
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]           # samvaad/
REPO = HERE.parent
sys.path.insert(0, str(REPO))
OUT = HERE / "sign_library"
MIN_HANDS = 0.4                                      # a usable clip shows a hand in >= 40 % of its frames


def labels(lang):
    d = json.loads((REPO / "models" / f"{lang}_words.json").read_text(encoding="utf-8"))
    return d if isinstance(d, list) else d.get("labels") or d.get("words") or list(d)


def hands_mask(kp):
    """frames where at least one hand was detected (left hand 25..45, right hand 46..66)."""
    return np.isfinite(kp[:, 25:67, 0]).any(axis=1)


def trim(kp, pad=3):
    """Cut the idle lead-in/lead-out (hands down) so the animation starts with the sign."""
    m = np.flatnonzero(hands_mask(kp))
    if not len(m):
        return kp
    return kp[max(0, m[0] - pad): m[-1] + pad + 1]


def quality(kp):
    if len(kp) < 6:
        return 0.0
    shoulders = np.isfinite(kp[:, 11:13, 0]).all(axis=1).mean()
    return float(hands_mask(kp).mean() * 0.8 + shoulders * 0.2)


def write_credits():
    OUT.mkdir(exist_ok=True)
    (OUT / "CREDITS.md").write_text(
        "# Sign animation library – data sources\n\n"
        "Only MediaPipe keypoints are stored here (no video).\n\n"
        "* **ISL** – INCLUDE: A Large Scale Dataset for Indian Sign Language Recognition. A. Sridhar, R. G. Ganesan,\n"
        "  P. Kumar, M. Khapra. ACM Multimedia 2020. Zenodo record 4010759, licence CC BY 4.0.\n"
        "* **ASL** – Google – Isolated Sign Language Recognition (Kaggle competition `asl-signs`, 2023), used under\n"
        "  the competition's data terms for non-commercial research/education.\n", encoding="utf-8")


# ----------------------------------------------------------------------------------------------- ISL / INCLUDE
def _isl_part(part, wanted, splits, stride, out_dir, force):
    """Worker: in one Zenodo zip part, extract the best clip for every wanted label found there."""
    from remotezip import RemoteZip

    from scripts.include_extract import ZENODO, slug
    from slr.landmarks import video_to_keypoints
    order = {"test": 0, "val": 1, "train": 2}            # prefer clips the recogniser never trained on
    for attempt in range(4):
        try:
            zf = RemoteZip(f"{ZENODO}/files/{part}/content")
            break
        except Exception:
            time.sleep(5 * (attempt + 1))
    else:
        return part, [], "could not open"
    done = []
    with zf:
        cands = {}
        for name in zf.namelist():
            p = Path(name).parts
            if len(p) >= 2 and (p[-2], p[-1]) in splits and slug(p[-2]) in wanted:
                cands.setdefault(slug(p[-2]), []).append((order[splits[(p[-2], p[-1])]], name))
        for label, lst in cands.items():
            if not force and list(out_dir.glob(f"{label}__include_*.npz")):
                continue
            best = (0.0, None, None)
            for _, name in sorted(lst)[:3]:              # at most 3 downloads per word
                with tempfile.TemporaryDirectory() as td:
                    try:
                        kp = trim(video_to_keypoints(zf.extract(name, td), stride=stride))
                    except Exception:
                        continue                         # the video is deleted with the temp dir either way
                q = quality(kp)
                if q > best[0]:
                    best = (q, kp, name)
                if q >= 0.75:                            # good enough, stop downloading
                    break
            if best[1] is not None and best[0] >= MIN_HANDS:
                for old in out_dir.glob(f"{label}__include_*.npz"):
                    old.unlink()
                np.savez_compressed(out_dir / f"{label}__include_{Path(best[2]).stem}.npz", kp=best[1].astype(np.float16))
                done.append((label, round(best[0], 2), len(best[1])))
    return part, done, None


def build_isl(workers=6, stride=2, force=False):
    from scripts.include_extract import list_parts, load_splits
    from slr.landmarks import MODELS, model_path
    for m in MODELS:
        model_path(m)                                    # MediaPipe models once, before the workers start
    out_dir = OUT / "isl"
    out_dir.mkdir(parents=True, exist_ok=True)
    want = set(labels("isl"))
    have = {p.name.split("__")[0] for p in out_dir.glob("*__include_*.npz")}
    wanted = want if force else want - have
    print(f"ISL: {len(want)} words in the vocabulary, {len(want - wanted)} already built, building {len(wanted)}")
    if not wanted:
        return
    splits, parts, t0 = load_splits(), [k for k, _ in list_parts()], time.time()
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(_isl_part, p, wanted, splits, stride, out_dir, force) for p in parts]
        for f in as_completed(futs):
            part, done, err = f.result()
            if err or done:
                print(f"[{time.time() - t0:5.0f}s] {part}: " + (err or ", ".join(f"{l} (q={q}, {n} frames)" for l, q, n in done)))
    built = {p.name.split("__")[0] for p in out_dir.glob("*.npz")}
    print(f"ISL library: {len(built & want)}/{len(want)} words.  Missing: {sorted(want - built) or 'none'}")


# ----------------------------------------------------------------------------------------------- ASL / Google ISLR
def build_asl(force=False, candidates=4):
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
    except Exception as e:
        raise SystemExit(f"Kaggle API not available ({e}).\nCreate a token: kaggle.com -> Settings -> API -> Create New "
                         "Token, save it as %USERPROFILE%\\.kaggle\\kaggle.json, accept the rules at "
                         "https://www.kaggle.com/competitions/asl-signs/rules, then rerun.")
    import zipfile

    import pandas as pd

    from scripts.asl_words import read_sign_parquet, to_compact
    out_dir = OUT / "asl"
    out_dir.mkdir(parents=True, exist_ok=True)
    want = set(labels("asl"))
    todo = sorted(want if force else want - {p.name.split("__")[0] for p in out_dir.glob("*__gislr_*.npz")})
    print(f"ASL: building {len(todo)} of {len(want)} signs")
    with tempfile.TemporaryDirectory() as td:
        def fetch(name):
            api.competition_download_file("asl-signs", name, path=td, quiet=True)
            f = Path(td) / Path(name).name
            z = Path(str(f) + ".zip")
            if z.exists():                               # Kaggle zips some downloads
                with zipfile.ZipFile(z) as zz:
                    zz.extractall(td)
            return f
        df = pd.read_csv(fetch("train.csv"))
        for label in todo:
            rows = df[df["sign"] == label].sample(frac=1, random_state=0).head(candidates)
            best = (0.0, None, None)
            for _, r in rows.iterrows():
                try:
                    kp = trim(to_compact(read_sign_parquet(fetch(r["path"]))).astype(np.float32))
                except Exception as e:
                    print(f"  {label}: {r['path']} failed ({e})")
                    continue
                q = quality(kp)
                if q > best[0]:
                    best = (q, kp, r["sequence_id"])
            if best[1] is not None and best[0] >= MIN_HANDS:
                for old in out_dir.glob(f"{label}__gislr_*.npz"):
                    old.unlink()
                np.savez_compressed(out_dir / f"{label}__gislr_{best[2]}.npz", kp=best[1].astype(np.float16))
                print(f"  {label}: q={best[0]:.2f}, {len(best[1])} frames")
            else:
                print(f"  {label}: no usable sequence")
    built = {p.name.split("__")[0] for p in out_dir.glob("*.npz")}
    print(f"ASL library: {len(built & want)}/{len(want)} signs")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("lang", choices=["isl", "asl"])
    ap.add_argument("--force", action="store_true", help="rebuild words that already have a clip")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    write_credits()
    build_isl(a.workers, force=a.force) if a.lang == "isl" else build_asl(force=a.force)
