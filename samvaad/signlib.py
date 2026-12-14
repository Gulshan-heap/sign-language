"""Speech/text -> sign language (ISL or ASL): map English words to signs and return keypoint animations.

Clip sources, in priority order (newest file wins inside each source):
  1. own_clips/<lang>/train/<word>__own_*.npz   – recorded by the team (Record button / sign dashboard teach panel)
  2. samvaad/sign_library/<lang>/<word>__*.npz  – built from public datasets by tools/build_signlib.py
                                                   (ISL: INCLUDE, CC BY 4.0;  ASL: Google ISLR)
Keypoints: (frames, 67, 2) = 25 pose points, 21 left-hand, 21 right-hand points, x/y in 0..1, NaN = not detected.
"""
import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
SIGN_LANGS = {"isl": "Indian Sign Language", "asl": "American Sign Language"}
MAX_FRAMES = 90                                       # ~7 s at 12-15 fps: enough for any single sign

# English word/phrase -> candidate labels in priority order; the first that exists in the language's vocabulary wins
ALIASES = {"big": ["biglarge"], "large": ["biglarge"], "good morning": ["goodmorning"], "small": ["smalllittle"],
           "little": ["smalllittle"], "store": ["storeorshop"], "shop": ["storeorshop"], "thank you": ["thankyou"],
           "thanks": ["thankyou"], "train ticket": ["trainticket"], "t-shirt": ["tshirt"], "t shirt": ["tshirt"],
           "cell phone": ["cellphone"], "phone": ["cellphone"], "mobile": ["cellphone"], "you": ["youplural"],
           "me": ["i"], "my": ["i"], "hi": ["hello"],
           "father": ["father", "dad"], "dad": ["dad", "father"], "daddy": ["dad", "father"],
           "mother": ["mom"], "mom": ["mom"], "mum": ["mom"], "mummy": ["mom"],
           "home": ["home", "house"], "house": ["house", "home"], "hungry": ["hungry"], "ill": ["sick"]}


def lib_dirs(lang):
    return [REPO / "own_clips" / lang / "train", HERE / "sign_library" / lang]


@lru_cache(maxsize=None)
def labels(lang):
    d = json.loads((REPO / "models" / f"{lang}_words.json").read_text(encoding="utf-8"))
    return d if isinstance(d, list) else d.get("labels") or d.get("words") or list(d)


def _clip(lang, label):
    """-> (path, source) of the best clip for a label, or (None, None)."""
    for i, d in enumerate(lib_dirs(lang)):
        files = sorted(d.glob(f"{label}__*.npz")) if d.exists() else []
        if files:
            return files[-1], ("recorded" if i == 0 else "dataset")
    return None, None


def status(lang="isl"):
    rows = []
    for l in labels(lang):
        p, src = _clip(lang, l)
        rows.append({"label": l, "count": int(p is not None), "source": src})
    return {"lang": lang, "name": SIGN_LANGS[lang], "labels": rows, "recorded": sum(r["count"] for r in rows),
            "total": len(rows), "dirs": [str(d) for d in lib_dirs(lang)]}


# width/height of the source video, by file-name tag: keypoints are normalised to the frame, so x must be stretched
# back by the aspect ratio before drawing, or a 16:9 dataset clip looks squashed on a 4:3 canvas
SOURCE_ASPECT = {"__include_": 16 / 9, "__own_": 4 / 3, "__gislr_": 1.0}
CANVAS_ASPECT = 4 / 3


def fit(kp: np.ndarray, aspect: float, margin: float = 0.08) -> np.ndarray:
    """Zoom and centre the signer: the bounding box of all points over all frames fills the 4:3 canvas."""
    xy = kp.astype(np.float32).copy()
    xy[..., 0] *= aspect                                     # -> units proportional to pixels
    pts = xy.reshape(-1, 2)
    pts = pts[np.isfinite(pts).all(axis=1)]
    if not len(pts):
        return kp
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    size = np.maximum(hi - lo, 1e-3)
    s = min(CANVAS_ASPECT * (1 - 2 * margin) / size[0], (1 - 2 * margin) / size[1])
    c = (lo + hi) / 2
    xy = (xy - c) * s
    xy[..., 0] = (xy[..., 0] + CANVAS_ASPECT / 2) / CANVAS_ASPECT
    xy[..., 1] = xy[..., 1] + 0.5
    return xy


def frames(label, lang="isl"):
    p, _ = _clip(lang, label)
    if p is None:
        return None
    kp = np.load(p)["kp"].astype(np.float32)
    if len(kp) > MAX_FRAMES:
        kp = kp[np.linspace(0, len(kp) - 1, MAX_FRAMES).round().astype(int)]
    aspect = next((a for tag, a in SOURCE_ASPECT.items() if tag in p.name), 4 / 3)
    kp = fit(kp, aspect)
    return [[None if not np.isfinite(pt).all() else [round(float(pt[0]), 3), round(float(pt[1]), 3)] for pt in f]
            for f in kp]


def _label_for(tok, lang):
    vocab = labels(lang)
    for cand in ALIASES.get(tok, []) + [tok]:
        if cand in vocab:
            return cand
    for cand in (tok[:-1] if tok.endswith("s") else None, tok[:-2] if tok.endswith("es") else None):
        if cand and cand in vocab:                    # birds -> bird
            return cand
    return None


def to_signs(english: str, lang: str = "isl"):
    """English sentence -> [{"word", "label" | None, "frames" | None, "source"}] (two-word phrases first)."""
    toks = re.findall(r"[a-z]+(?:-[a-z]+)?", english.lower())
    out, i = [], 0
    while i < len(toks):
        two = " ".join(toks[i:i + 2]) if i + 1 < len(toks) else None
        lab = None
        if two:
            lab = _label_for(two, lang) or (two.replace(" ", "") if two.replace(" ", "") in labels(lang) else None)
        if lab:
            i += 2
            word = two
        else:
            word, lab = toks[i], _label_for(toks[i], lang)
            i += 1
        _, src = _clip(lang, lab) if lab else (None, None)
        out.append({"word": word, "label": lab, "frames": frames(lab, lang) if lab else None, "source": src})
    return out
