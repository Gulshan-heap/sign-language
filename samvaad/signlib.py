"""Speech/text -> sign language: map words to ISL signs and return recorded keypoint animations.

The library is built from clips the team records with the sign dashboard's "teach" panel (web/live.py
/api/save_clip writes own_clips/isl/train/<word>__own_<ms>.npz, keypoints (frames, 67, 2) = 25 pose points,
21 left-hand, 21 right-hand points, x/y in 0..1, NaN = not detected). The newest clip per word is used.
"""
import json
import re
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
LIB = REPO / "own_clips" / "isl" / "train"
LABELS = json.loads((REPO / "models" / "isl_words.json").read_text(encoding="utf-8"))
LABELS = LABELS if isinstance(LABELS, list) else LABELS.get("words") or LABELS.get("labels") or list(LABELS)

# English word/phrase -> ISL label (labels are joined words in the dataset)
ALIASES = {"big": "biglarge", "large": "biglarge", "good morning": "goodmorning", "small": "smalllittle",
           "little": "smalllittle", "store": "storeorshop", "shop": "storeorshop", "thank you": "thankyou",
           "thanks": "thankyou", "train ticket": "trainticket", "t-shirt": "tshirt", "t shirt": "tshirt",
           "cell phone": "cellphone", "phone": "cellphone", "mobile": "cellphone", "you": "youplural",
           "me": "i", "my": "i", "hi": "hello", "dad": "father", "home": "house"}
MAX_FRAMES = 90                                       # ~7 s at 12-15 fps: enough for any single sign


def _latest(label):
    files = sorted(LIB.glob(f"{label}__own_*.npz")) if LIB.exists() else []
    return files[-1] if files else None


def status():
    rows = [{"label": l, "count": len(list(LIB.glob(f"{l}__own_*.npz"))) if LIB.exists() else 0} for l in LABELS]
    return {"labels": rows, "recorded": sum(r["count"] > 0 for r in rows), "total": len(rows), "dir": str(LIB)}


def frames(label):
    p = _latest(label)
    if p is None:
        return None
    kp = np.load(p)["kp"].astype(np.float32)
    if len(kp) > MAX_FRAMES:
        kp = kp[np.linspace(0, len(kp) - 1, MAX_FRAMES).round().astype(int)]
    return [[None if not np.isfinite(pt).all() else [round(float(pt[0]), 3), round(float(pt[1]), 3)] for pt in f]
            for f in kp]


def _label_for(tok):
    if tok in ALIASES:
        return ALIASES[tok]
    if tok in LABELS:
        return tok
    for cand in (tok[:-1] if tok.endswith("s") else None, tok[:-2] if tok.endswith("es") else None):
        if cand and cand in LABELS:                   # birds -> bird, shoes stays (it is a label itself)
            return cand
    return None


def to_signs(english: str):
    """English sentence -> [{"word", "label" | None, "frames" | None}] (greedy: two-word phrases first)."""
    toks = re.findall(r"[a-z]+(?:-[a-z]+)?", english.lower())
    out, i = [], 0
    while i < len(toks):
        two = " ".join(toks[i:i + 2]) if i + 1 < len(toks) else None
        if two and (two in ALIASES or two.replace(" ", "") in LABELS):
            lab = ALIASES.get(two) or two.replace(" ", "")
            out.append({"word": two, "label": lab, "frames": frames(lab)})
            i += 2
            continue
        lab = _label_for(toks[i])
        out.append({"word": toks[i], "label": lab, "frames": frames(lab) if lab else None})
        i += 1
    return out
