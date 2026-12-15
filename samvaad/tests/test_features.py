"""Offline tests for romanization and the speech -> sign mapping.   python -m pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import signlib  # noqa: E402
from translit import romanize  # noqa: E402


@pytest.mark.parametrize("lang,text,expected", [
    ("hi", "आप कैसे हैं?", "aap kaise hain?"),
    ("hi", "मैं ट्रेन का टिकट बुक करना चाहता हूँ।", "main tren kaa tikat buk karnaa chaahtaa hoon."),
    ("hi", "कमल", "kamal"),                      # final schwa deleted
    ("hi", "पहुँचने", "pahunchne"),               # medial schwa after a nasalised vowel
    ("hi", "मित्र", "mitra"),                     # ... but kept after a conjunct
    ("hi", "ज़रूरी", "zarooree"),                  # nukta
    ("bn", "আপনি", "aapni"),                      # medial schwa after an initial vowel
    ("pa", "ਪੱਕਾ", "pakkaa"),                     # Gurmukhi addak doubles the next consonant
    ("ta", "வணக்கம்", "vanakkam"),                # Dravidian: no schwa deletion, final anusvara/m
    ("te", "నమస్కారం", "namaskaaram"),
    ("ml", "ഉണ്ട്", "undu"),                       # Malayalam final virama -> u, post-nasal voicing
    ("ta", "நன்றி", "nandri"),                    # Tamil ன்ற
    ("ta", "எப்படி", "eppadi"),                   # Tamil intervocalic voicing
    ("ta", "நீங்கள்", "neengal"),
])
def test_romanize(lang, text, expected):
    assert romanize(text, lang) == expected


def test_romanize_unsupported_scripts():
    assert romanize("آپ کیسے ہیں", "ur") is None and romanize("hello", "en") is None


@pytest.fixture
def fake_lib(tmp_path, monkeypatch):
    monkeypatch.setattr(signlib, "lib_dirs", lambda lang: [tmp_path / "own", tmp_path / "dataset"])
    (tmp_path / "own").mkdir(); (tmp_path / "dataset").mkdir()
    kp = np.full((20, 67, 2), np.nan, np.float16)
    kp[:, 11] = [0.4, 0.5]
    kp[:, 12] = [0.6, 0.5]
    for label in ("hello", "thankyou", "bird"):
        np.savez_compressed(tmp_path / ("own" if label == "hello" else "dataset") / f"{label}__x_1.npz", kp=kp)
    return tmp_path


def test_to_signs_phrases_aliases_and_plurals(fake_lib):
    seq = signlib.to_signs("Hello! Thank you, I like birds and Mondays.")
    got = [(s["word"], s["label"], s["frames"] is not None) for s in seq]
    assert got[:2] == [("hello", "hello", True), ("thank you", "thankyou", True)]
    assert ("i", "i", False) in got                       # in vocabulary, not recorded yet
    assert ("birds", "bird", True) in got                 # plural -> singular sign
    assert ("mondays", "monday", False) in got
    assert ("like", None, False) in got                   # not a sign in the vocabulary


def test_frames_json_safe(fake_lib):
    f = signlib.frames("hello")
    assert len(f) == 20 and len(f[0]) == 67 and f[0][0] is None
    (x1, y1), (x2, y2) = f[0][11], f[0][12]
    assert 0 <= x1 < 0.5 < x2 <= 1 and abs((x1 + x2) / 2 - 0.5) < 0.01 and y1 == y2 == 0.5   # zoomed + centred


def test_status_counts_and_sources(fake_lib):
    s = signlib.status("isl")
    src = {r["label"]: r["source"] for r in s["labels"]}
    assert s["total"] == len(signlib.labels("isl")) and s["recorded"] == 3
    assert src["hello"] == "recorded" and src["bird"] == "dataset" and src["dog"] is None


def test_asl_vocabulary_and_aliases():
    seq = signlib.to_signs("Thank you mother, my father is sick", "asl")
    assert [s["label"] for s in seq] == ["thankyou", "mom", None, "dad", None, "sick"]
    assert signlib.to_signs("father", "isl")[0]["label"] == "father"
