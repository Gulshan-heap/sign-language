"""Language registry + defaults. Adding a language = adding one entry here."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

# code -> metadata used by every provider
#   whisper : ISO-639-1 code for Whisper/Groq     sarvam : BCP-47 code for Sarvam APIs
#   gtrans  : Google Translate code               flores : FLORES-200 code (benchmarks)
#   fleurs  : Google FLEURS config name           edge   : Edge-TTS voice (None = not available)
#   speaker : Sarvam Bulbul v3 voice
LANGS = {
    "en": dict(name="English", whisper="en", sarvam="en-IN", gtrans="en", flores="eng_Latn", fleurs="en_us",
               edge="en-IN-NeerjaNeural", speaker="priya"),
    "hi": dict(name="Hindi", whisper="hi", sarvam="hi-IN", gtrans="hi", flores="hin_Deva", fleurs="hi_in",
               edge="hi-IN-SwaraNeural", speaker="priya"),
    "pa": dict(name="Punjabi", whisper="pa", sarvam="pa-IN", gtrans="pa", flores="pan_Guru", fleurs="pa_in",
               edge=None, speaker="priya"),          # no Edge voice exists -> Sarvam Bulbul
    "bn": dict(name="Bengali", whisper="bn", sarvam="bn-IN", gtrans="bn", flores="ben_Beng", fleurs="bn_in",
               edge="bn-IN-TanishaaNeural", speaker="priya"),
    "ta": dict(name="Tamil", whisper="ta", sarvam="ta-IN", gtrans="ta", flores="tam_Taml", fleurs="ta_in",
               edge="ta-IN-PallaviNeural", speaker="priya"),
    "te": dict(name="Telugu", whisper="te", sarvam="te-IN", gtrans="te", flores="tel_Telu", fleurs="te_in",
               edge="te-IN-ShrutiNeural", speaker="priya"),
    "mr": dict(name="Marathi", whisper="mr", sarvam="mr-IN", gtrans="mr", flores="mar_Deva", fleurs="mr_in",
               edge="mr-IN-AarohiNeural", speaker="priya"),
    # ---- extended languages (Edge voices exist; benchmarked on a smaller sample, see --langs ext) ----
    "gu": dict(name="Gujarati", whisper="gu", sarvam="gu-IN", gtrans="gu", flores="guj_Gujr", fleurs="gu_in",
               edge="gu-IN-DhwaniNeural", speaker="priya"),
    "kn": dict(name="Kannada", whisper="kn", sarvam="kn-IN", gtrans="kn", flores="kan_Knda", fleurs="kn_in",
               edge="kn-IN-SapnaNeural", speaker="priya"),
    "ml": dict(name="Malayalam", whisper="ml", sarvam="ml-IN", gtrans="ml", flores="mal_Mlym", fleurs="ml_in",
               edge="ml-IN-SobhanaNeural", speaker="priya"),
    "ur": dict(name="Urdu", whisper="ur", sarvam="ur-IN", gtrans="ur", flores="urd_Arab", fleurs="ur_pk",
               edge="ur-IN-GulNeural", speaker=None),   # Bulbul has no Urdu voice -> Edge only
}
# male voices (the 'edge' / 'speaker' fields above are the female defaults); all names from `edge-tts --list-voices`
EDGE_MALE = {"en": "en-IN-PrabhatNeural", "hi": "hi-IN-MadhurNeural", "bn": "bn-IN-BashkarNeural",
             "ta": "ta-IN-ValluvarNeural", "te": "te-IN-MohanNeural", "mr": "mr-IN-ManoharNeural",
             "gu": "gu-IN-NiranjanNeural", "kn": "kn-IN-GaganNeural", "ml": "ml-IN-MidhunNeural",
             "ur": "ur-IN-SalmanNeural"}
SARVAM_MALE = "rahul"                                   # Bulbul v3 speaker (Punjabi male voice)

CORE = ["en", "hi", "pa", "bn", "ta", "te", "mr"]       # the 7 languages of the main experiments
EXTENDED = [k for k in LANGS if k not in CORE]          # gu, kn, ml, ur

# 'auto' = per-language routing + fallback (providers/chain.py); a named provider disables both (used by benchmarks)
DEFAULT_ASR = os.getenv("SAMVAAD_ASR", "auto")       # auto | sarvam | groq
DEFAULT_MT = os.getenv("SAMVAAD_MT", "auto")         # auto | sarvam | sarvam-mayura | google

# ASR routing, chosen from experiment E2b (same 8 FLEURS clips per language, clean audio):
#   Sarvam WER 4.5-17 % on every Indian language vs Groq Whisper 28-92 %; English: 5.2 % vs 4.5 % but ~6x faster
#   (360 ms vs 2.3 s median). Groq stays as the fallback (free tier: 100 requests/day).
ASR_ROUTE = {"*": ["sarvam", "groq"]}
# translation fallback order (google is skipped automatically if GOOGLE_API_KEY is not set; mymemory needs no key)
MT_ORDER = ["sarvam", "sarvam-mayura", "google", "mymemory"]
DEFAULT_TTS = os.getenv("SAMVAAD_TTS", "auto")       # auto (edge, else sarvam) | edge | sarvam

SAMPLE_RATE = 16000
GROQ_STT_MODEL = os.getenv("GROQ_STT_MODEL", "whisper-large-v3-turbo")
SARVAM_STT_MODEL = os.getenv("SARVAM_STT_MODEL", "saaras:v4")
SARVAM_MT_MODEL = os.getenv("SARVAM_MT_MODEL", "sarvam-translate:v1")
SARVAM_TTS_MODEL = os.getenv("SARVAM_TTS_MODEL", "bulbul:v3")
