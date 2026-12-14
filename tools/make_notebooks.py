"""Generate the notebooks and the code bundle.

  python tools/make_notebooks.py
-> notebooks/day1_*.ipynb, day2a_asl_words.ipynb, day2b_isl_words.ipynb, dist/slr_code.zip

The notebooks are plain Python: they import the functions from scripts/ and slr/ instead of running shell commands.
"""
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def nb(cells):
    out = []
    for kind, src in cells:
        c = {"cell_type": kind, "metadata": {}, "source": src.strip("\n").splitlines(True)}
        if kind == "code":
            c.update(execution_count=None, outputs=[])
        out.append(c)
    return {"cells": out, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
            "nbformat": 4, "nbformat_minor": 5}


SETUP = ("code", '''
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path.cwd() if (Path.cwd() / "slr").exists() else Path.cwd().parent   # the project folder
sys.path.insert(0, str(ROOT))
os.environ["PYTHONPATH"] = str(ROOT)      # so worker processes can import our code too

MODELS = ROOT / "models"                  # the models we already trained (only read here)
WORK = ROOT / "work"                      # everything this notebook creates goes here, so MODELS is never overwritten
print("project folder:", ROOT)
''')


def architecture_cells(name):
    return [
        ("markdown", "## 0b. The transformer architecture\n"
                     "The class is `WordTransformer` in `slr/word_model.py`. Each of the 32 frames of a sign is one token: "
                     "`Linear` -> + positional embedding -> 3 x `TransformerEncoderLayer` (4 attention heads) -> average over frames -> `Linear` -> word."),
        ("code", f'''
from slr.word_model import load_model

model, labels = load_model(MODELS / "{name}_words.pt")
print(model)
print("parameters:", sum(p.numel() for p in model.parameters()))
'''),
        ("code", '''
import torch

x = torch.zeros(1, 32, 270)               # one sign: 32 frames x 270 features per frame
h = model.inp(x) + model.pos              # every frame embedded to 128 numbers + its position
print("after embedding      :", tuple(h.shape))
h = model.enc(h)                          # 3 self-attention layers: frames look at each other
print("after transformer    :", tuple(h.shape))
print("final scores (words) :", tuple(model(x).shape))
'''),
    ]


DAY1 = nb([
    ("markdown", "# Day 1 - letters + INCLUDE keypoints (CPU only)\n"
                 "Needs the ASL Alphabet images (https://www.kaggle.com/datasets/grassknoted/asl-alphabet) and, optionally, an ISL "
                 "alphabet image dataset. Download them once and point the paths below at them. The training cells are skipped "
                 "when a folder is missing."),
    SETUP,
    ("markdown", "## 0. The letter model we already trained\n"
                 "It is a small neural network (MLP) on the 21 hand landmarks of one image."),
    ("code", '''
from slr.inference import NumpyMLP

asl_letters = NumpyMLP(MODELS / "asl_letters_np.npz")
print(len(asl_letters.classes), "letters:", asl_letters.classes)
'''),
    ("markdown", "## 1. Letters: ~300 images per letter -> hand landmarks -> classifier (minutes on CPU)\n"
                 "Set the two paths to the folders that contain one sub-folder per letter. Leave `ISL_IMAGES = None` if you have no "
                 "ISL letter images."),
    ("code", '''
from scripts.letters import extract_letters, train_letters

ASL_IMAGES = ROOT / "data" / "asl-alphabet"          # <- edit: folder with one sub-folder per letter
ISL_IMAGES = None                                    # e.g. ROOT / "data" / "isl-alphabet"

for lang, images in [("asl", ASL_IMAGES), ("isl", ISL_IMAGES)]:
    if images is None or not Path(images).exists():
        print("skipping", lang, "- image folder not found")
        continue
    extract_letters(images, lang, WORK / "letters", per_class=300, workers=4)
    train_letters(lang, WORK / "letters", WORK / "models")
'''),
    ("markdown", "## 2. INCLUDE-50 keypoints (reads only the 50 signs' videos from each Zenodo part, deletes each video right after)\n"
                 "Needs Internet and `pip install remotezip`. Run the first cell to check that Zenodo answers; the second one is the long one."),
    ("code", '''
from scripts.include_extract import show_parts, extract_include

show_parts()
'''),
    ("code", '''
extract_include(WORK / "include50", workers=8, stride=2)
print({split: len(list((WORK / "include50" / split).glob("*.npz"))) for split in ("train", "val", "test")})
'''),
])

DAY2_ASL = nb([
    ("markdown", "# Day 2 (teammate A) - ASL words. CPU is enough; no Day-1 data needed.\n"
                 "Needs the competition data **Google - Isolated Sign Language Recognition** "
                 "(https://www.kaggle.com/competitions/asl-signs). Download it once and point `ASL_DATA` at the folder that contains "
                 "`train.csv` and `train_landmark_files`. The training cells are skipped when the folder is missing."),
    SETUP,
    ("markdown", "## 0. The word model we already trained\n"
                 "It is a transformer encoder over a 32-frame keypoint sequence (see `slr/word_model.py`). Its words and accuracy:"),
    ("code", '''
info = json.loads((MODELS / "asl_words.json").read_text())
print(len(info["labels"]), "words:", info["labels"])
print("accuracy:", info["metrics"])
'''),
    *architecture_cells("asl"),
    ("markdown", "## 1. Pick the data and the signs"),
    ("code", '''
ASL_DATA = ROOT / "data" / "asl-signs"               # <- edit: folder with train.csv and train_landmark_files/
SIGNS = "hello thankyou please yes no mom dad water eat drink go sleep happy sad like want home cat dog bird red blue green hungry sick".split()
print("data found:", ASL_DATA.exists())
'''),
    ("markdown", "## 2. Convert only these signs to keypoints and train (about 20-40 minutes on CPU)"),
    ("code", '''
from scripts.asl_words import extract_words
from scripts.train_words import train_words

if ASL_DATA.exists():
    extract_words(ASL_DATA, SIGNS, WORK / "asl_words", per_sign=300)
    train_words(WORK / "asl_words", WORK / "models" / "asl_words.pt", epochs=60)
else:
    print("skipping - ASL_DATA folder not found")
'''),
    ("markdown", "## 3. (Optional) pretrained model benchmark - skip unless the team lead asks\n"
                 "Needs a pretrained TFLite ASL model in a folder and `pip install tensorflow`; set `RUN_PRETRAINED = True` and `MODEL_DIR`."),
    ("code", '''
from scripts.asl_words import benchmark_pretrained

RUN_PRETRAINED = False
MODEL_DIR = ROOT / "data" / "sign-language"
if RUN_PRETRAINED:
    benchmark_pretrained(MODEL_DIR, ASL_DATA, SIGNS, WORK / "models" / "asl_pretrained_eval.json", per_sign=20)
'''),
    ("markdown", "## 4. Package the trained model into one zip"),
    ("code", '''
if (WORK / "models").exists():
    print(shutil.make_archive(str(WORK / "asl_models"), "zip", WORK, "models"))
'''),
])

DAY2_ISL = nb([
    ("markdown", "# Day 2 (teammate B) - ISL words (needs the Day-1 INCLUDE-50 keypoints)\n"
                 "Needs the `include50/` folder made by Day 1 (default: `work/include50`). CPU is fine (5-15 minutes); a GPU is "
                 "used automatically if there is one. The training cell is skipped when the folder is missing."),
    SETUP,
    ("markdown", "## 0. The word model we already trained\n"
                 "It is a transformer encoder over a 32-frame keypoint sequence (see `slr/word_model.py`). Its words and accuracy:"),
    ("code", '''
info = json.loads((MODELS / "isl_words.json").read_text())
print(len(info["labels"]), "words:", info["labels"])
print("accuracy:", info["metrics"])
'''),
    *architecture_cells("isl"),
    ("markdown", "## 1. Find the Day-1 keypoints"),
    ("code", '''
INCLUDE_KP = WORK / "include50"                      # <- edit if the Day-1 output is somewhere else
for split in ("train", "val", "test"):
    print(split, len(list((INCLUDE_KP / split).glob("*.npz"))), "files")
'''),
    ("markdown", "## 2. Train (about 5-15 minutes)"),
    ("code", '''
from scripts.train_words import train_words

if (INCLUDE_KP / "train").exists():
    train_words(INCLUDE_KP, WORK / "models" / "isl_words.pt", epochs=150, seeds=3)
else:
    print("skipping - run Day 1 first (no keypoints in", INCLUDE_KP, ")")
'''),
    ("markdown", "## 3. Package the trained model into one zip"),
    ("code", '''
if (WORK / "models").exists():
    print(shutil.make_archive(str(WORK / "isl_models"), "zip", WORK, "models"))
'''),
])


OVERNIGHT_ISL263 = nb([
    ("markdown", "# Overnight: full INCLUDE (263 ISL signs) - extract keypoints + train, unattended\n"
                 "**Setup (once):** inputs: add the `slr-code` dataset · Session options: **Accelerator = None (CPU)** - no GPU quota used; training takes <1 h on CPU - "
                 "**Internet = On**.\n\n"
                 "**Run:** top right **Save Version -> Save & Run All (Commit)**. It runs on Kaggle's servers, so you can close "
                 "the browser and switch off the PC.\n\n"
                 "**Morning:** open the notebook's latest version -> **Output** -> download `isl263_models.zip` (model + metrics) "
                 "and `isl263_keypoints.zip` (keypoints, used to build the 263-sign animation library).\n\n"
                 "Extraction stops starting new videos after `MAX_HOURS` so the run always reaches training before Kaggle's "
                 "session limit (shown in the editor; about 9-12 h). Lower it if your limit is shorter."),
    ("code", '''
# --- find the project code wherever Kaggle mounted it, and copy it next to this notebook ---
import json, os, shutil, sys, time, subprocess
from pathlib import Path

HERE = Path.cwd()
if not (HERE / "slr").exists():
    src = next((p.parent for p in Path("/kaggle/input").rglob("slr/landmarks.py")), None) if Path("/kaggle/input").exists() else None
    if src is None:
        raise SystemExit("slr-code not found: add the slr-code dataset as an input")
    src = src.parent
    for folder in ("slr", "scripts"):
        shutil.copytree(src / folder, HERE / folder, dirs_exist_ok=True)
ROOT, WORK = HERE, HERE / "work"
sys.path.insert(0, str(ROOT)); os.environ["PYTHONPATH"] = str(ROOT)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "remotezip"], check=False)


def mediapipe_works():
    """Run one real frame through our tracker: proves MediaPipe imports AND its models load, before any download."""
    try:
        import numpy as np
        from slr.landmarks import FrameTracker
        FrameTracker()(np.zeros((240, 320, 3), np.uint8))
        return True
    except Exception as e:
        print("MediaPipe check failed:", repr(e)[:300])
        return False


if not mediapipe_works():
    # newest 0.10.x that has a wheel for this Python (an exact pin can fail silently on a newer Kaggle Python)
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "mediapipe<0.11"], capture_output=True, text=True)
    print(r.stdout[-1500:], r.stderr[-1500:])
    import importlib
    importlib.invalidate_caches()
    if not mediapipe_works():
        raise SystemExit("MediaPipe is not working - stopping before any download (see the messages above)")
print("MediaPipe", __import__("mediapipe").__version__, "OK | Python", sys.version.split()[0],
      "| GPU:", __import__("torch").cuda.is_available())
'''),
    ("markdown", "## 1. Keypoints for all 263 signs (the long part)"),
    ("code", '''
MAX_HOURS = 8.0                                     # <- stop starting new videos after this; lower it for a shorter limit
from scripts.include_extract import extract_include

t0 = time.time()
extract_include(WORK / "include_full", workers=8, stride=2, subset="include", max_hours=MAX_HOURS)
counts = {s: len(list((WORK / "include_full" / s).glob("*.npz"))) for s in ("train", "val", "test")}
print("extracted", counts, f"in {(time.time() - t0) / 3600:.1f} h")
'''),
    ("markdown", "## 2. Train the 263-sign model (~30-60 min on CPU, faster on GPU)"),
    ("code", '''
from scripts.train_words import train_words

train_words(WORK / "include_full", WORK / "models" / "isl_words.pt", epochs=150, seeds=2)
print(json.loads((WORK / "models" / "isl_words.json").read_text())["metrics"])
'''),
    ("markdown", "## 3. Package the outputs"),
    ("code", '''
print(shutil.make_archive(str(HERE / "isl263_models"), "zip", WORK, "models"))
print(shutil.make_archive(str(HERE / "isl263_keypoints"), "zip", WORK, "include_full"))
'''),
])


OVERNIGHT_ASL250 = nb([
    ("markdown", "# Overnight: all 250 ASL signs (Google ISLR) - extract + train + animation library, unattended\n"
                 "**Setup (once):** accept the rules at https://www.kaggle.com/competitions/asl-signs/rules · inputs: add the "
                 "`slr-code` dataset **and** the competition **Google - Isolated Sign Language Recognition** "
                 "(Add Input -> Competitions -> asl-signs; attach it, never download it) · Session options: "
                 "**Accelerator = GPU T4** (about 1-2 h of the weekly GPU quota). Internet is not needed.\n\n"
                 "**Run:** **Save Version -> Save & Run All (Commit)**, then you can switch off the PC.\n\n"
                 "**Morning:** Output -> download `asl250_models.zip` (model + metrics) and `asl250_library.zip` "
                 "(one clear recording per sign for the Speech -> Sign animations)."),
    ("code", '''
# --- find the project code (depth-limited: the competition input has ~94,000 files) ---
import json, os, shutil, sys, time
from pathlib import Path

HERE = Path.cwd()
if not (HERE / "slr").exists():
    base = Path("/kaggle/input")
    hits = [p for pat in ("*/slr/landmarks.py", "*/*/slr/landmarks.py", "*/*/*/slr/landmarks.py") for p in base.glob(pat)]
    if not hits:
        raise SystemExit("slr-code not found: add the slr-code dataset as an input")
    src = hits[0].parent.parent
    for folder in ("slr", "scripts"):
        shutil.copytree(src / folder, HERE / folder, dirs_exist_ok=True)
ROOT, WORK = HERE, HERE / "work"
sys.path.insert(0, str(ROOT)); os.environ["PYTHONPATH"] = str(ROOT)

hits = [p.parent for pat in ("*/train.csv", "*/*/train.csv", "*/*/*/train.csv") for p in Path("/kaggle/input").glob(pat)
        if (p.parent / "train_landmark_files").exists()]
if not hits:
    raise SystemExit("asl-signs competition data not found: Add Input -> Competitions -> asl-signs (accept the rules first)")
ASL_DATA = hits[0]
print("code:", ROOT, "| data:", ASL_DATA, "| GPU:", __import__("torch").cuda.is_available())
'''),
    ("markdown", "## 1. Keypoints for all 250 signs (signer-independent train / val / test split)"),
    ("code", '''
import pandas as pd
from scripts.asl_words import extract_words

PER_SIGN = 150                                       # recordings per sign (the dataset has ~380); 150 keeps the run short
SIGNS = sorted(pd.read_csv(ASL_DATA / "train.csv")["sign"].unique())
print(len(SIGNS), "signs")
t0 = time.time()
extract_words(ASL_DATA, SIGNS, WORK / "asl_all", per_sign=PER_SIGN)
print(f"extracted in {(time.time() - t0) / 60:.0f} min")
'''),
    ("markdown", "## 2. Train the 250-sign model"),
    ("code", '''
from scripts.train_words import train_words

train_words(WORK / "asl_all", WORK / "models" / "asl_words.pt", epochs=60, seeds=1)
print(json.loads((WORK / "models" / "asl_words.json").read_text())["metrics"])
'''),
    ("markdown", "## 3. Animation library: the clearest recording of every sign (keypoints only)"),
    ("code", '''
import numpy as np

def hands(kp):
    return np.isfinite(kp[:, 25:67, 0]).any(axis=1)

def quality(kp):
    if len(kp) < 6:
        return 0.0
    return float(hands(kp).mean() * 0.8 + np.isfinite(kp[:, 11:13, 0]).all(axis=1).mean() * 0.2)

def trim(kp, pad=3):
    m = np.flatnonzero(hands(kp))
    return kp if not len(m) else kp[max(0, m[0] - pad): m[-1] + pad + 1]

lib = WORK / "asl_library"
lib.mkdir(parents=True, exist_ok=True)
best = {}
for p in sorted((WORK / "asl_all").glob("*/*.npz")):          # test + val + train, signer-independent anyway
    label, seq = p.stem.split("__")
    kp = trim(np.load(p)["kp"].astype(np.float32))
    q = quality(kp)
    if q > best.get(label, (0.0,))[0]:
        best[label] = (q, kp, seq)
for label, (q, kp, seq) in best.items():
    if q >= 0.4:
        np.savez_compressed(lib / f"{label}__gislr_{seq}.npz", kp=kp.astype(np.float16))
print(len(list(lib.glob("*.npz"))), "signs in the animation library")
'''),
    ("markdown", "## 4. Package the outputs"),
    ("code", '''
print(shutil.make_archive(str(HERE / "asl250_models"), "zip", WORK, "models"))
print(shutil.make_archive(str(HERE / "asl250_library"), "zip", WORK, "asl_library"))
'''),
])


def main():
    (ROOT / "notebooks").mkdir(exist_ok=True)
    for name, book in (("day1_setup_letters_include", DAY1), ("day2a_asl_words", DAY2_ASL), ("day2b_isl_words", DAY2_ISL),
                       ("overnight_isl263", OVERNIGHT_ISL263), ("overnight_asl250", OVERNIGHT_ASL250)):
        (ROOT / "notebooks" / f"{name}.ipynb").write_text(json.dumps(book, indent=1))
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    with zipfile.ZipFile(dist / "slr_code.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for folder in ("slr", "scripts"):
            for p in (ROOT / folder).rglob("*.py"):
                z.write(p, p.relative_to(ROOT))
    print("wrote notebooks/ and dist/slr_code.zip")


if __name__ == "__main__":
    main()
