"""Readable romanization of Indic text ("आप कैसे हैं" -> "aap kaise hain"), fully offline.

All Brahmic scripts in Unicode (Devanagari, Bengali, Gurmukhi, Gujarati, Tamil, Telugu, Kannada, Malayalam) share
one layout: the same offset inside each 128-character block is the same letter. So one table romanizes 8 scripts.
On top of the letter mapping we apply *schwa deletion* for Indo-Aryan languages: the inherent 'a' of a consonant is
not pronounced at the end of a word (कमल -> kamal) or between a vowel-consonant and a consonant-vowel
(करना -> karnaa). Without it, the output reads like Sanskrit ("karanaa") instead of everyday Hindi.
Urdu (Perso-Arabic script) is not handled (returns None).
"""
import re

BLOCKS = {"hi": 0x0900, "mr": 0x0900, "bn": 0x0980, "pa": 0x0A00, "gu": 0x0A80, "ta": 0x0B80, "te": 0x0C00,
          "kn": 0x0C80, "ml": 0x0D00}
SCHWA_DELETE = {"hi", "mr", "pa", "gu", "bn"}

VOWELS = {0x05: "a", 0x06: "aa", 0x07: "i", 0x08: "ee", 0x09: "u", 0x0A: "oo", 0x0B: "ri", 0x0C: "lri", 0x0D: "e",
          0x0E: "e", 0x0F: "e", 0x10: "ai", 0x11: "o", 0x12: "o", 0x13: "o", 0x14: "au"}
MATRAS = {0x3E: "aa", 0x3F: "i", 0x40: "ee", 0x41: "u", 0x42: "oo", 0x43: "ri", 0x44: "ri", 0x45: "e", 0x46: "e",
          0x47: "e", 0x48: "ai", 0x49: "o", 0x4A: "o", 0x4B: "o", 0x4C: "au", 0x57: "au", 0x62: "li", 0x63: "li"}
CONS = {0x15: "k", 0x16: "kh", 0x17: "g", 0x18: "gh", 0x19: "ng", 0x1A: "ch", 0x1B: "chh", 0x1C: "j", 0x1D: "jh",
        0x1E: "ny", 0x1F: "t", 0x20: "th", 0x21: "d", 0x22: "dh", 0x23: "n", 0x24: "t", 0x25: "th", 0x26: "d",
        0x27: "dh", 0x28: "n", 0x29: "n", 0x2A: "p", 0x2B: "ph", 0x2C: "b", 0x2D: "bh", 0x2E: "m", 0x2F: "y",
        0x30: "r", 0x31: "r", 0x32: "l", 0x33: "l", 0x34: "zh", 0x35: "v", 0x36: "sh", 0x37: "sh", 0x38: "s",
        0x39: "h",
        # precomposed nukta letters (Devanagari/Gurmukhi): क़ ख़ ग़ ज़ ड़ ढ़ फ़ य़
        0x58: "q", 0x59: "kh", 0x5A: "gh", 0x5B: "z", 0x5C: "r", 0x5D: "rh", 0x5E: "f", 0x5F: "y"}
NUKTA_MAP = {"k": "q", "kh": "kh", "g": "gh", "j": "z", "d": "r", "dh": "rh", "ph": "f", "y": "y"}
VIRAMA, NUKTA, ANUSVARA, CANDRABINDU, VISARGA = 0x4D, 0x3C, 0x02, 0x01, 0x03
TIPPI, ADDAK, IRI, URA = 0x70, 0x71, 0x72, 0x73              # Gurmukhi specials
CHILLU = {0x0D7A: "n", 0x0D7B: "n", 0x0D7C: "r", 0x0D7D: "l", 0x0D7E: "l", 0x0D7F: "k"}   # Malayalam
OTHER = {0x0964: ".", 0x0965: ".", 0x09CE: "t", 0x0B83: "h"}   # danda, Bengali khanda-ta, Tamil aytham


def _units(word, base):
    """Split a word into units: ('C', consonant, vowel|None|'') / ('V', vowel) / ('X', literal).
    vowel None = inherent schwa, '' = killed by virama."""
    out, double_next = [], False
    for ch in word:
        cp = ord(ch)
        off = cp - base
        if cp in CHILLU or cp in OTHER:
            out.append(("X", CHILLU.get(cp) or OTHER[cp]))
        elif not 0 <= off < 0x80:
            out.append(("X", ch))
        elif off in CONS:
            c = CONS[off]
            if double_next:
                c, double_next = c[0] + c, False
            out.append(["C", c, None])
        elif off in VOWELS:
            out.append(("V", VOWELS[off]))
        elif off in MATRAS:
            if out and out[-1][0] == "C" and out[-1][2] is None:
                out[-1][2] = MATRAS[off]
            else:
                out.append(("V", MATRAS[off]))                 # matra on a Gurmukhi vowel bearer (ੲ, ੳ)
        elif off == VIRAMA:
            if out and out[-1][0] == "C":
                out[-1][2] = ""
        elif off == NUKTA:
            if out and out[-1][0] == "C":
                out[-1][1] = NUKTA_MAP.get(out[-1][1], out[-1][1])
        elif off in (ANUSVARA, CANDRABINDU, TIPPI):
            out.append(("N", "n"))
        elif off == VISARGA:
            out.append(("X", "h"))
        elif off == ADDAK:
            double_next = True
        elif off in (IRI, URA):
            pass                                               # vowel bearers: the following matra gives the vowel
        elif 0x66 <= off <= 0x6F:
            out.append(("X", str(off - 0x66)))
    return out


def _romanize_word(word, lang):
    base = BLOCKS[lang]
    u = _units(word, base)
    cons_idx = [i for i, x in enumerate(u) if x[0] == "C"]
    if lang in SCHWA_DELETE and len([x for x in u if x[0] in "CV"]) > 1:
        # final schwa: last consonant without a vowel sign, not the 2nd half of a conjunct (मित्र -> mitra)
        if cons_idx and cons_idx[-1] == len(u) - 1 or (cons_idx and all(x[0] == "N" for x in u[cons_idx[-1] + 1:])):
            i = cons_idx[-1]
            if u[i][2] is None and not (i > 0 and u[i - 1][0] == "C" and u[i - 1][2] == ""):
                u[i][2] = ""
        # medial schwa (V C a C V -> V C C V), scanned right to left
        for k in range(len(cons_idx) - 2, -1, -1):
            i = cons_idx[k]
            if i == 0:                                             # word-initial consonant keeps its vowel
                continue
            prev, nxt = u[i - 1], u[i + 1] if i + 1 < len(u) else None
            if (u[i][2] is None and nxt is not None and nxt[0] == "C" and nxt[2] != ""
                    and ((prev[0] == "C" and prev[2] not in ("", None)) or prev[0] in ("V", "N")
                         or (prev[0] == "C" and prev[2] is None))):
                if prev[0] == "C" and prev[2] == "":                # part of a conjunct before it: keep
                    continue
                u[i][2] = ""
    s = []
    for i, x in enumerate(u):
        if x[0] == "C":
            v = "a" if x[2] is None else x[2]
            s.append(x[1] + v)
        elif x[0] == "N":
            s.append("m" if (lang in ("ta", "te", "kn", "ml") and i == len(u) - 1) else "n")
        else:
            s.append(x[1])
    out = "".join(s)
    if lang == "ml" and u and u[-1][0] == "C" and u[-1][2] == "":
        out += "u"                                             # Malayalam word-final virama is pronounced 'u'
    if lang in ("ta", "ml"):
        # Tamil/Malayalam write one letter for voiced and voiceless stops; pronunciation decides:
        # after a nasal the stop is voiced (ண்ட 'nd', ம்ப 'mb', ங்க 'ng') ...
        out = out.replace("ngk", "ng").replace("nk", "ng").replace("nt", "nd").replace("mp", "mb").replace("nch", "nj")
        if lang == "ta":
            out = out.replace("nr", "ndr")                     # ன்ற: நன்றி -> nandri
            # ... and in Tamil a single stop between vowels is voiced too (எப்படி -> eppadi, பகல் -> pagal)
            out = re.sub(r"(?<=[aeiou])t(?=[aeiou])", "d", out)
            out = re.sub(r"(?<=[aeiou])k(?=[aeiou])", "g", out)
    return out


def romanize(text: str, lang: str) -> str | None:
    if lang not in BLOCKS or not text:
        return None
    parts = re.split(r"(\s+|[,.!?;:।॥\"'()\-])", text)
    return "".join(_romanize_word(p, lang) if p and not p.isspace() else p for p in parts).replace("।", ".")
