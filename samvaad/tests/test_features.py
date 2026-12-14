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
    monkeypatch.setattr(signlib, "LIB", tmp_path)
    kp = np.full((20, 67, 2), np.nan, np.float16)
    kp[:, 11] = [0.4, 0.5]
    kp[:, 12] = [0.6, 0.5]
    for label in ("hello", "thankyou", "bird"):
        np.savez_compressed(tmp_path / f"{label}__own_1.npz", kp=kp)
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
    assert len(f) == 20 and len(f[0]) == 67 and f[0][0] is None and f[0][11] == [0.4, 0.5]


def test_status_counts(fake_lib):
    s = signlib.status()
    assert s["total"] == 51 and s["recorded"] == 3
