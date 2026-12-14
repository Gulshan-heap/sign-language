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
}

DEFAULT_ASR = os.getenv("SAMVAAD_ASR", "groq")       # groq | sarvam
DEFAULT_MT = os.getenv("SAMVAAD_MT", "sarvam")       # sarvam | google
DEFAULT_TTS = os.getenv("SAMVAAD_TTS", "auto")       # auto (edge, else sarvam) | edge | sarvam

SAMPLE_RATE = 16000
GROQ_STT_MODEL = os.getenv("GROQ_STT_MODEL", "whisper-large-v3-turbo")
SARVAM_STT_MODEL = os.getenv("SARVAM_STT_MODEL", "saaras:v4")
SARVAM_MT_MODEL = os.getenv("SARVAM_MT_MODEL", "sarvam-translate:v1")
SARVAM_TTS_MODEL = os.getenv("SARVAM_TTS_MODEL", "bulbul:v3")
